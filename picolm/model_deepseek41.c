/* model_deepseek41.c -- DeepSeek V4.1-Flash forward pass.
 *
 * Architecture: 40 identical MoE layers with:
 *   - Low-rank Q: attn_q_a -> rmsnorm -> attn_q_b -> per-head rmsnorm
 *   - Plain MQA KV, head_dim=512, tail-RoPE (offset=nope)
 *   - Attention sinks (per-head), raw sliding window (128)
 *   - Compressed KV (CSA ratio=2, HCA ratio=1) -- M6
 *   - Lightning indexer -- M6
 *   - mHC with sinkhorn, single-pass lag schedule (V4.1 specific)
 *   - MoE: sqrt-softplus gating, SwiGLU clamp 10, shared expert (ungated)
 *   - Engram/PLE: ngram hash lookup -> gated residual -- M7
 *   - Grouped output proj: wo_a[groups] + wo_b
 *   - De-rope on attention output
 *
 * Reference: ~/llama.cpp/src/models/deepseek41.cpp
 *
 * V4.1 mHC schedule (single-pass, lag by 1 sub-layer):
 *   pre_prev = NULL
 *   for each layer:
 *     attn_mix = hc_mixes(x, hc_attn_*)
 *     cur = pre_prev ? hc_pre(x, pre_prev) : x[stream 0]
 *     ... attn ...
 *     x = hc_post(attn_out, residual, attn_mix.post, attn_mix.comb)
 *     residual = x
 *     ffn_mix = hc_mixes(x, hc_ffn_*)
 *     pre_prev = ffn_mix.pre            <-- save for next layer
 *     cur = hc_pre(x, attn_mix.pre)     <-- use THIS layer's attn pre
 *     ... ffn ...
 *     x = hc_post(ffn_out, residual, ffn_mix.post, ffn_mix.comb)
 *   x = hc_pre(x, pre_prev)            <-- final collapse, no hc_head
 *   rmsnorm + output
 *
 * Reference: ~/llama.cpp/src/models/deepseek41.cpp:860-940
 */
#include "model.h"
#include "model_internal.h"
#include "tensor.h"
#include "quant.h"
#include "tools/q4probe/qprobe.h"
#include <math.h>
#include <string.h>
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>
#include <stdint.h>
#include <time.h>
#ifdef PICOLM_VIZ
#include "viz.h"
#endif

/* Portable substitutes, matching the convention from c3d3d57 / model_qwen4.c:
 * old libm (Tru64 GCC 3.3, DOS, MSVC < 2013) has no isinf()/isfinite(), and
 * <math.h> is not required to define INFINITY. */
#ifndef INFINITY
#define INFINITY (1.0f/0.0f)
#endif
#ifndef NAN
#define NAN (0.0f/0.0f)
#endif
/* x != x is true only for NaN; x - x != 0 is true for NaN and +-Inf. */
#define DSV41_ISINF(x)  (!((x) == (x)) || ((x) - (x)) != 0.0f)

/* Per-phase timing for the batched prefill, enabled with
 * PICOLM_DSV41_PF_PROF=1. Accumulates across layers and prints one table at
 * the end of the outermost call. Cheap enough (a few clock_gettime calls per
 * LAYER, not per token) to leave in. */
typedef struct {
    double hc_mix, hc_pre, qproj, qkv_rope, comp, attn, outproj, hc_post, moe, norm;
    double engram, rope_tab, idx;   /* idx: indexer, a SUBSET of attn */
} dsv41_pf_prof_t;
static dsv41_pf_prof_t g_pf_prof;
static int g_pf_prof_depth = 0;
static int dsv41_pf_prof_on(void) {
    static int v = -1;
    if (v < 0) v = getenv("PICOLM_DSV41_PF_PROF") ? 1 : 0;
    return v;
}
static double dsv41_pf_now(void)
{
#if defined(CLOCK_MONOTONIC)
    struct timespec ts;
    if (clock_gettime(CLOCK_MONOTONIC, &ts) == 0)
        return (double)ts.tv_sec + 1e-9 * (double)ts.tv_nsec;
#endif
    return (double)clock() / (double)CLOCKS_PER_SEC;
}
#define PFP_T(acc, expr) do { \
    const double _t0 = prof ? dsv41_pf_now() : 0.0; \
    expr; \
    if (prof) g_pf_prof.acc += dsv41_pf_now() - _t0; } while (0)


/* ---- Decode-side phase profiler (PICOLM_DSV41_PROF=1) --------------------
 * A separate struct from the prefill one: decode runs once per token, so its
 * phase costs are per-token and mean something different from the prefill's
 * per-chunk totals. */
typedef struct {
    double hc_mix, hc_pre, qproj, qkv_rope, comp, attn, outproj, hcpost, moe, head;
    double rope_tab;  /* per-layer RoPE cos/sin row fill */
    double idx;    /* lightning indexer (subset of attn; subtract to split) */
    double total;
    long   n;
} dsv41_dec_prof_t;
static dsv41_dec_prof_t g_dec_prof;
static int dsv41_dec_prof_on(void) {
    static int v = -1;
    if (v < 0) v = getenv("PICOLM_DSV41_PROF") ? 1 : 0;
    return v;
}
/* Decode-attention dispatch-overhead probe: wall time of the
 * tensor_parallel_for dispatch vs the sum of group-task self times. When
 * the gap is large the pool sync dominates the actual head work.
 * Enabled with the decode profiler (PICOLM_DSV41_PROF=1).
 * Uses PICOLM_ATOMIC_* from quant.h for cross-platform atomics. */
static long long g_attn_wall_ns;   /* dispatch wall, all layers */
static long long g_attn_work_ns;   /* sum of group-task self time */
static long       g_attn_disp_n;   /* dispatch count */
static long       g_attn_task_n;   /* group tasks run */
static long long g_attn_outproj_ns; /* grouped output projection */
static long long g_attn_idx_ns;     /* lightning indexer */

void dsv41_dec_prof_dump(void)
{
    const dsv41_dec_prof_t *p = &g_dec_prof;
    if (!dsv41_dec_prof_on() || p->n <= 0) return;
    const double inv = 1e3 / (double)p->n;   /* seconds -> ms per token */
    const double sum = p->hc_mix + p->hc_pre + p->qproj + p->qkv_rope + p->comp
                     + p->attn + p->outproj + p->hcpost + p->moe + p->head
                     + p->rope_tab;
    fprintf(stderr,
        "[dsv41 decode prof] %ld tokens, %.2f ms/token\n"
        "  hc_mix    %6.3f\n  hc_pre    %6.3f\n  qproj     %6.3f\n"
        "  qkv_rope  %6.3f\n  comp      %6.3f\n  attn      %6.3f (idx %6.3f)\n"
        "  outproj   %6.3f\n  hc_post   %6.3f\n  moe       %6.3f\n"
        "  head      %6.3f\n  rope_tab  %6.3f\n  -------   ------\n  sum       %6.3f\n",
        p->n, sum * inv,
        p->hc_mix*inv, p->hc_pre*inv, p->qproj*inv, p->qkv_rope*inv,
        p->comp*inv, p->attn*inv, p->idx*inv, p->outproj*inv, p->hcpost*inv,
        p->moe*inv, p->head*inv, p->rope_tab*inv, sum*inv);
    fprintf(stderr, "  [fwd total %.3f s over %ld calls (%.3f ms/token), uninstrumented %.3f]\n",
            p->total, p->n, p->total * inv, (p->total - sum) * inv);
    /* attention dispatch overhead: wall of the group-task dispatch vs the
     * sum of group-task self times. A large gap = thread-pool sync cost. */
    const long long wall = PICOLM_ATOMIC_EXCHANGE64(&g_attn_wall_ns, 0LL);
    const long long work = PICOLM_ATOMIC_EXCHANGE64(&g_attn_work_ns, 0LL);
    const long long dn   = PICOLM_ATOMIC_EXCHANGE64(&g_attn_disp_n, 0LL);
    const long long tn   = PICOLM_ATOMIC_EXCHANGE64(&g_attn_task_n, 0LL);
    const long long opj  = PICOLM_ATOMIC_EXCHANGE64(&g_attn_outproj_ns, 0LL);
    const long long idx  = PICOLM_ATOMIC_EXCHANGE64(&g_attn_idx_ns, 0LL);
    fprintf(stderr,
        "  [attn dispatch] %lld dispatches, %lld group tasks: wall %.2f ms/tok"
        " (task-work %.2f summed), outproj %.2f, indexer %.2f ms/tok\n",
        dn, tn, wall * inv / 1e6, work * inv / 1e6,
        opj * inv / 1e6, idx * inv / 1e6);
    memset(&g_dec_prof, 0, sizeof g_dec_prof);
}
#define PDP_T(acc, expr) do { \
    const double _t0 = dprof ? dsv41_pf_now() : 0.0; \
    expr; \
    if (dprof) g_dec_prof.acc += dsv41_pf_now() - _t0; } while (0)
/* Bracketing form of PDP_T for a multi-statement timed region. MSVC has no GNU
 * statement expressions, so `PDP_T(acc, ({ ... }))` does not compile there:
 *     PDP_T_BEGIN(acc);  ...statements...  PDP_T_END(acc);
 * BEGIN declares the timer variable, so a second region for the same
 * accumulator in one scope needs the tagged spelling:
 *     PDP_T_BEGIN_b(tag, acc);  ...  PDP_T_END_b(tag, acc);
 */
#define PDP_T_BEGIN(acc)     const double acc##_t0_ = dprof ? dsv41_pf_now() : 0.0;
#define PDP_T_END(acc)       do { if (dprof) g_dec_prof.acc += dsv41_pf_now() - acc##_t0_; } while (0)
#define PDP_T_BEGIN_b(tag, acc) const double tag##_##acc##_t0_ = dprof ? dsv41_pf_now() : 0.0;
#define PDP_T_END_b(tag, acc)   do { if (dprof) g_dec_prof.acc += dsv41_pf_now() - tag##_##acc##_t0_; } while (0)

/* qprobe: optional dump hook (PICOLM_QPROBE=/path). Zero cost when unset.
 * Same contract as model_qwen4.c: qprobe_layer(l,"in",...) emits the
 * stream-mean of the hc residual BEFORE engram/hc_mix, which is what
 * llama.cpp's t_layer_inp[il] holds for this arch (build_hc_mean). */
extern void qprobe_begin(const char*, const char*, const char*, int, int);
extern void qprobe_layer(int, const char*, const float*, int, int);
extern void qprobe_named(const char*, const float*, int, int);
extern void qprobe_final(const float*, int, int);
extern void qprobe_logits(const float*, int, int);
extern void qprobe_end(void);
extern int  qprobe_enabled(void);
extern int  qprobe_target_pos(void);
static int qp_at(int pos) { return pos == qprobe_target_pos(); }
static const char *qp_arch(const model_t *m) {
    (void)m;
    return m->config.arch_name[0] ? m->config.arch_name : "deepseek41";
}
static const char *qp_prompt(const model_t *m) {
    (void)m;
    { const char *p = getenv("PICOLM_QPROBE_PROMPT"); return p ? p : ""; }
}
/* stream mean of the hc residual x[S][D] -> D, for qprobe only */
static void qp_hc_mean(float *dst, const float *x, int S, int D) {
    for (int i = 0; i < D; i++) {
        float sm = 0.0f;
        for (int s = 0; s < S; s++) sm += x[(size_t)s * D + i];
        dst[i] = sm / (float)S;
    }
}

/* Number of positions the per-layer RoPE tables hold.
 *
 * These used to be a hard 256, and both builders stopped at `p < 256` while
 * dsv41_rope_tail() indexed cos[pos*half + i] with no bound at all. Past
 * position 255 that is an out-of-bounds READ of the scratch arena: the rotation
 * silently becomes whatever floats happen to sit after the table. The model
 * keeps generating grammatical text for a while (the corruption is a smooth
 * rotation of a 64-dim tail and the model is very redundant) and then collapses
 * into word salad -- the signature that made this look like a slow accumulation
 * problem. Size the tables from the context and fill every position used.
 *
 * NOTE: this is invisible to the 5-token oracle gate (all positions < 256), so
 * it can only be caught by generating well past 256 tokens. */
static int dsv41_rope_pos_cap(const model_config_t *c)
{
    int cap = (int)c->max_seq_len;
    if (cap < 256) cap = 256;
    return cap;
}

/* Fill ONE row (position p) of the cos/sin tables. Same arithmetic as the
 * original whole-table loop (theta starts at p and is multiplied by
 * theta_scale per pair -- ggml_rope_cache_init), so every row is bit-identical
 * to what the full-table fill produced. Rows are independent of each other. */
static inline void dsv41_rope_fill_row(float *cos_t, float *sin_t, int p,
                                       int half, float theta_scale)
{
    float theta = (float)p;
    for (int i = 0; i < half; i++) {
        cos_t[(size_t)p * half + i] = cosf(theta);
        sin_t[(size_t)p * half + i] = sinf(theta);
        theta *= theta_scale;
    }
}

static int dsv41_dbg(void)        {static int c=-1;if(c<0)c=getenv("PICOLM_DSV41_DBG")?1:0;return c;}
static int dsv41_noattn(void)     {static int c=-1;if(c<0)c=getenv("PICOLM_DSV41_NOATTN")?1:0;return c;}
static int dsv41_noffn(void)      {static int c=-1;if(c<0)c=getenv("PICOLM_DSV41_NOFFN")?1:0;return c;}
static int dsv41_noengram(void)   {static int c=-1;if(c<0)c=getenv("PICOLM_DSV41_NOENGRAM")?1:0;return c;}
static int dsv41_stop_layer(void) {static int c=-2;if(c<0){const char*e=getenv("PICOLM_STOP_LAYER");c=e?atoi(e):-1;}return c;}

/* PICOLM_DSV41_DUMP="name:il[,name:il...]" (il -1 = any) emits qprobe_named()
 * taps for the listed call sites. This exists because the compressed-KV path
 * cannot be localised by logit correlation: q/kv/comp_latent can all match to
 * 4 decimals while the attention output is 13% off, and the only way to tell
 * "we weight a key the reference masks" from "we compute the same keys
 * differently" is to dump the reference's own masks and keys (qprobe_ref -T)
 * next to ours. Same names, so the two dumps diff directly. */
static int dsv41_tap(const char *name, int il)
{
    static char  spec[512];
    static int   loaded = 0;
    if (!loaded) {
        const char *e = getenv("PICOLM_DSV41_DUMP");
        loaded = 1;
        if (e) snprintf(spec, sizeof spec, "%s", e);
    }
    if (!spec[0]) return 0;
    const size_t nl = strlen(name);
    const char *p = spec;
    while (*p) {
        while (*p == ',' || *p == ' ') p++;
        if (!strncmp(p, name, nl) && (p[nl] == ':' || p[nl] == ',' || p[nl] == '\0')) {
            int want = -1;
            if (p[nl] == ':') want = atoi(p + nl + 1);
            if (want < 0 || want == il) return 1;
        }
        while (*p && *p != ',') p++;
    }
    return 0;
}

/* Emit `v` under "<name>-<il>" when the tap list asks for it. */
static void dsv41_tap_f(const char *name, int il, int pos, const float *v, int n)
{
    if (!qprobe_enabled() || pos != qprobe_target_pos()) return;
    if (!dsv41_tap(name, il)) return;
    char nm[48];
    snprintf(nm, sizeof nm, "%s-%d", name, il);
    qprobe_named(nm, v, n, pos);
}

/* PICOLM_DSV41_MASK_SCAN=N: without changing the attention result, report how
 * many rows the top-k reference mask would have kept and how much probability
 * mass our (unmasked, dense) softmax puts on the rows it would have dropped.
 * A large `kept` there means "our attention result cannot match the reference
 * however exact q/kv/comp are", which is a completely different bug class from
 * a wrong key and must not be conflated with one. */
static int dsv41_mask_scan(void) {
    static int c = -2;
    if (c < 0) { const char *e = getenv("PICOLM_DSV41_MASK_SCAN"); c = e ? atoi(e) : -1; }
    return c;
}

/* NaN check helper */
static int dsv41_noidx(void)      {static int c=-1;if(c<0)c=getenv("PICOLM_DSV41_NOIDX")?1:0;return c;}
static int dsv41_pf_nocomp(void)  {static int c=-1;if(c<0)c=getenv("PICOLM_DSV41_PF_NOCOMP")?1:0;return c;}
/* Decode MoE grouped dispatch (n_batch=1 jobs through tensor_matmul_batch_multi) */
static int dsv41_moe_nb1(void)    {static int c=-1;if(c<0)c=getenv("PICOLM_DSV41_MOE_NB1")?atoi(getenv("PICOLM_DSV41_MOE_NB1")):1;return c;}
#define DSV41_MAX_NUSED 16
static int dsv41_has_nan(void) {static int c=-1;if(c<0)c=getenv("PICOLM_DSV41_NAN_CHECK")?1:0;return c;}
static void dsv41_check_nan(const char *tag, const float *v, int n) {
    if (!dsv41_has_nan()) return;
    for (int i = 0; i < n; i++) {
        if (DSV41_ISINF(v[i]) || isnan(v[i])) {
            fprintf(stderr, "DSV41 NaN/Inf at %s[%d] = %f\n", tag, i, v[i]);
            abort();
        }
    }
}
static void dsv41_check_nan_fmt(const char *tag, int il, const float *v, int n) {
    if (!dsv41_has_nan()) return;
    char buf[128];
    snprintf(buf, sizeof(buf), "%s(il=%d)", tag, il);
    for (int i = 0; i < n; i++) {
        if (DSV41_ISINF(v[i]) || isnan(v[i])) {
            fprintf(stderr, "DSV41 NaN/Inf at %s[%d] = %f\n", buf, i, v[i]);
            abort();
        }
    }
}


/* ================================================================
 * DSV4.1 scratch layout -- ONE source of truth.
 *
 * The forward pass carves a single float arena into ~13 named regions and
 * every one of them is addressed by raw pointer arithmetic. That was the
 * source of a SIGSEGV exactly at the end of the arena: the carve in
 * model_core.c and the pointer walk here disagreed by one word, so `x`
 * landed one float past the end of the buffer and the first
 * `memcpy(x + st*D, ...)` faulted.
 *
 * Rather than fix the arithmetic twice, both sides now go through this
 * struct: dsv41_scratch_size() sizes the arena, dsv41_scratch_bind() hands
 * out the pointers, and dsv41_scratch_selftest() asserts (at first use, in
 * every build) that the walk consumes EXACTLY the size the carve reserved.
 * Adding a region means adding one line here and nothing else.
 *
 * All counts are in FLOATS.
 * ================================================================ */
typedef struct {
    float *hc_scratch;      /* [S*D + (2+S)*S] hc_mixes flat + mix vector   */
    float *mix_pre;         /* [S]  pre-mix weights                          */
    float *mix_post;        /* [S]  post-mix scales                          */
    float *mix_comb;        /* [S*S] sinkhorn combination matrix             */
    float *attn_pre;        /* [S]  THIS layer's attn pre-mix (for its FFN)    */
    float *lag_pre;         /* [S]  previous layer's ffn pre-mix (V4.1 lag)    */
    float *attn_qr;         /* [ql] low-rank Q intermediate                  */
    float *attn_q;          /* [nh*hd]                                       */
    float *attn_kv;         /* [hd]                                          */
    float *attn_head;       /* [nh*hd] per-head attention output             */
    float *attn_woa;        /* [og*ol] grouped output projection             */
    float *attn_mass;       /* [nh*4] softmax mass diag [sink,raw,comp,denom] */
    float *moe;             /* MoE staging (see dsv41_moe_floats())          */
    float *rope_cos;        /* [(rdim/2)*cap], cap from the context         */
    float *rope_sin;        /* [(rdim/2)*cap]                               */
    float *qp;              /* [D] qprobe stream-mean buffer                 */
    float *attn_scores;     /* [nh][dsv41_scores_floats()] per-head scores   */
    float *comp_scratch;    /* compressor: kv_cur[w] sc_cur[w] pooled[hd] ik[] */
    float *engram;          /* engram/PLE staging (dsv41_engram_floats)      */
    size_t total;           /* floats consumed                               */
} dsv41_scratch_t;

/* ================================================================
 * Compressed-KV sizing. Separate from the per-forward scratch because these
 * caches persist across tokens.
 *
 * dsv41_comp_row_wide(c, il) is the row stride of the compressed store that
 * layer il reads: head_dim, plus indexer_head_dim when that layer also owns
 * an indexer (the index K is packed into the same row, as in
 * deepseek41.cpp: [comp | ik] -> cpy_k, 40 + 128 bytes wide for V4.1).
 * ================================================================ */
/* Bind the persistent caches: CSA store, HCA store, then the two compressor
 * ring planes. Returns the floats consumed (must equal
 * dsv41_comp_floats() + dsv41_state_floats()). */
size_t dsv41_cache_bind(const model_config_t *c, run_state_t *s, float *base)
{
    float *p = base;
    s->dsv41_comp_csa = p;
    for (int l = 0; l < c->n_layers; l++)
        if (c->dsv41_compress_ratios[l] == 2 && c->dsv41_kv_src[l] == l)
            p += (size_t)dsv41_comp_cap(c, l) * dsv41_comp_row_wide(c, l);
    s->dsv41_comp_hca = p;
    for (int l = 0; l < c->n_layers; l++)
        if (c->dsv41_compress_ratios[l] > 0 && c->dsv41_compress_ratios[l] != 2 &&
            c->dsv41_kv_src[l] == l)
            p += (size_t)dsv41_comp_cap(c, l) * dsv41_comp_row_wide(c, l);

    s->dsv41_comp_rows = 0;
    const size_t st = dsv41_state_floats(c) / 2;
    s->dsv41_comp_state_kv = p;    p += st;
    s->dsv41_comp_state_score = p; p += st;
    return (size_t)(p - base);
}

/* Per-layer base pointers into the two compressed stores. The store is packed
 * with each owner's own capacity, so consumers must walk the same list. */
static float *dsv41_comp_layer_base(const model_config_t *c, const run_state_t *s, int il)
{
    /* Every consumer reads its kv source's rows. */
    const int src = c->dsv41_kv_src[il];
    if (src < 0) return NULL;
    const int ratio = c->dsv41_compress_ratios[src];
    if (ratio <= 0) return NULL;
    const int csa = (ratio == 2);
    float *p = csa ? s->dsv41_comp_csa : s->dsv41_comp_hca;
    for (int l = 0; l < src; l++) {
        if (c->dsv41_kv_src[l] != l) continue;
        const int r = c->dsv41_compress_ratios[l];
        if (r <= 0) continue;
        if ((r == 2) != csa) continue;
        p += (size_t)dsv41_comp_cap(c, l) * dsv41_comp_row_wide(c, l);
    }
    return p;
}

/* Per-layer compressor rings. Only a layer that owns its KV has them. */
static void dsv41_state_layer_base(const model_config_t *c, const run_state_t *s, int il,
                                   float **kv_out, float **score_out)
{
    *kv_out = NULL; *score_out = NULL;
    if (c->dsv41_kv_src[il] != il) return;
    if (c->dsv41_compress_ratios[il] <= 0) return;
    size_t off = 0;
    for (int l = 0; l < il; l++) {
        if (c->dsv41_kv_src[l] != l) continue;
        const int ratio = c->dsv41_compress_ratios[l];
        if (ratio <= 0) continue;
        const int coff  = (ratio == 4) ? 2 : 1;
        const int rows  = (ratio == 4) ? 2 * ratio : ratio;
        off += (size_t)rows * coff * c->head_dim;
    }
    const int ratio = c->dsv41_compress_ratios[il];
    const int coff  = (ratio == 4) ? 2 : 1;
    const int rows  = (ratio == 4) ? 2 * ratio : ratio;
    (void)rows;
    *kv_out    = s->dsv41_comp_state_kv    + off;
    *score_out = s->dsv41_comp_state_score + off;
    (void)coff;
}

/* MoE staging: logits[ne] + probs[ne] + probs_biased[ne] + sel[nused]
 *              + w[nused] + gate[ff] + up[ff] + mid[ff] + down[D]
 * sel is int-typed but carved as floats; ceil it up to a float boundary. */
static size_t dsv41_moe_floats(const model_config_t *c)
{
    size_t sel = ((size_t)c->n_expert_used * sizeof(int) + sizeof(float) - 1) / sizeof(float);
    return (size_t)c->n_expert * 3 + sel + (size_t)c->n_expert_used
         + (size_t)c->n_ff_exp * 3 + (size_t)c->n_embd;
}

/* Attention score scratch: one slot per raw window row plus one per visible
 * compressed row (a ratio-1 layer with a full context has one row per token). */
static size_t dsv41_scores_floats(const model_config_t *c)
{
    size_t comp = 0;
    for (int il = 0; il < c->n_layers; il++) {
        const int cap = dsv41_comp_cap(c, il);
        if (cap > (int)comp) comp = (size_t)cap;
    }
    return (size_t)c->dsv41_n_swa + comp + 2;
}

/* Compressor + indexer scratch.
 *
 *   [0 .. 2*width)          compressor: kv_cur[width] then sc_cur[width]
 *   [.. + head_dim)         pooled
 *   [.. + idx_dim)          index K
 *   --- then the indexer block, which must NOT overlap the above ---
 *   iq[nh_idx*idx_dim] iw[nh_idx] scores[comp_cap]
 *
 * The indexer block used to start at `comp_cap` into the same buffer, i.e. on
 * top of iq[] for every real layer (comp_cap is ~21 for a context of a few
 * hundred tokens, while iq[] is nh_idx*idx_dim = 4096 floats). The score
 * vector then also overwrote itself as soon as it was written. That produced
 * all-zero indexer scores -- which silently makes the top-k selection keep the
 * FIRST k rows instead of the best ones -- and a corrupted iq during the last
 * heads of the score loop. */
static size_t dsv41_comp_scratch_floats(const model_config_t *c)
{
    size_t w = (size_t)c->head_dim;
    for (int il = 0; il < c->n_layers; il++) {
        const int ratio = c->dsv41_compress_ratios[il];
        if (ratio <= 0) continue;
        const size_t width = (size_t)((ratio == 4 ? 2 : 1) * c->head_dim);
        if (width > w) w = width;
    }
    size_t comp_cap = 0;
    for (int il = 0; il < c->n_layers; il++) {
        const int cap = dsv41_comp_cap(c, il);
        if ((size_t)cap > comp_cap) comp_cap = (size_t)cap;
    }
    return 2 * w + (size_t)c->head_dim + (size_t)c->dsv41_idx_dim + 8
         + (size_t)c->dsv41_idx_nh * (size_t)c->dsv41_idx_dim
         + (size_t)c->dsv41_idx_nh
         + comp_cap;
}

/* Offset of the indexer block inside the compressor scratch region: past the
 * compressor's own kv_cur/sc_cur/pooled/ik. Single source of truth for both
 * the sizer and the walk. */
static size_t dsv41_comp_scratch_head(const model_config_t *c)
{
    size_t w = (size_t)c->head_dim;
    for (int il = 0; il < c->n_layers; il++) {
        const int ratio = c->dsv41_compress_ratios[il];
        if (ratio <= 0) continue;
        const size_t width = (size_t)((ratio == 4 ? 2 : 1) * c->head_dim);
        if (width > w) w = width;
    }
    return 2 * w + (size_t)c->head_dim + (size_t)c->dsv41_idx_dim + 8;
}

/* ================================================================
 * DSV4.1 PREFILL arena -- a second single-source-of-truth layout, exactly
 * like the decode scratch arena above and for the same reason.
 *
 * The prefill pass keeps one row per token instead of one row total, so its
 * shape differs from the decode arena; mixing them into one struct would make
 * both harder to audit. The rule is unchanged: the sizer and the binder are
 * the only two places that know this arithmetic, the carve in model_core.c
 * calls the sizer, and dsv41_pf_selftest() asserts that they agree.
 *
 * Per token (NT = dsv41_pf_max_tokens()):
 *   x[t][S*D]      hc residual streams in, and (re-used) the streams out
 *   res[t][S*D]    residual snapshot taken before each sub-layer's hc_post
 *   cur[t][D]      normed input to the sub-layer
 *   attn[t][D]     attention sub-layer output
 *   qr[t][ql]      q LoRA bottleneck (kept: the indexer needs it)
 *   q[t][nh*hd]    queries, tail-roped
 *   kv[t][hd]      KV, tail-roped (also written to the raw ring)
 *   head[t][nh*hd] per-head attention output (pre grouped output proj)
 *   woa[t][og*ol]  grouped output projection result
 *   ffn[t][D]      MoE + shared expert output
 *   post[t][S], comb[t][S*S]   hc_post scales and combo
 *   apre[t][S]     this layer's attention pre-mix, for its own FFN (lag)
 *   pre_prev[t][S] previous layer's FFN pre-mix (the V4.1 lag)
 * plus shared blocks reused by every token of a layer:
 *   moe, comp (compressor+indexer), scores, gather, rope tables.
 *
 * All counts are in FLOATS.
 * ================================================================ */
static size_t dsv41_pf_eng_floats(const model_config_t *c, int nt);
static size_t dsv41_pf_sel_ints(const model_config_t *c, int nt);

typedef struct {
    int    nt;
    float *x, *res, *cur, *attn, *qr, *q, *kv, *head, *woa, *ffn;
    float *post, *comb, *apre, *pre_prev;
    float *moe, *comp, *scores, *gather, *flat, *mm;
    float *eng;                /* batched Engram staging, see dsv41_pf_eng_floats */
    int   *sel;                /* per-token indexer selections: nt x (3 + cap) ints */
    float *rope_cos, *rope_sin;
    float *soft_mass;          /* [nh*4] softmax mass diag, see the note below */
    int    scores_stride;      /* per-head score slice width */
    size_t total;
} dsv41_pf_arena_t;

/* Tokens one prefill call may batch. 512 matches the GLM-5 arena and
 * llama.cpp's default ubatch; the compressor state and KV ring are indexed by
 * ABSOLUTE position, so a chunk boundary needs no fixup. */
int dsv41_pf_max_tokens(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PICOLM_DSV41_PF_BATCH");
        v = (e && atoi(e) > 0) ? atoi(e) : 512;
        if (v > 4096) v = 4096;
    }
    return v;
}

/* MoE staging for a BATCH: dsv41_moe_floats() sizes one token (the decode
 * path). The batched MoE writes nt rows into gate/up/down, so the prefill
 * arena must scale the token-dependent part by nt. Getting this wrong is not
 * a crash: gb/ub run past the end of the staging block and scribble over the
 * neighbouring regions, which reads as "every batched GEMM is slightly wrong
 * for no reason". */
static size_t dsv41_pf_moe_floats(const model_config_t *c, int nt)
{
    const size_t nu   = (size_t)c->n_expert_used;
    const size_t SFF  = (size_t)(c->n_ff_shexp > 0 ? c->n_ff_shexp : c->n_ff_exp);
    const size_t gw   = (size_t)c->n_ff_exp > SFF ? (size_t)c->n_ff_exp : SFF;
    const size_t NT   = (size_t)nt;
    /* Must mirror dsv41_pf_moe_bind() term for term. */
    return (size_t)c->n_expert * 3
         + ((nu * sizeof(int) + sizeof(float) - 1) / sizeof(float))
         + NT * gw          /* gate */
         + NT * gw          /* up   */
         + NT * (size_t)c->n_embd;   /* down */
}

/* Batch-aware MoE staging view for the prefill path. Mirrors
 * dsv41_moe_scratch_t, except that gate/up/down are nt rows wide. */
typedef struct {
    float *logit, *probs, *pwb;
    int   *sel;
    float *gate, *up, *down;
} dsv41_pf_moe_t;

static void dsv41_pf_moe_bind(const model_config_t *c, float *base, int nt,
                              dsv41_pf_moe_t *M)
{
    const size_t ne = (size_t)c->n_expert, nu = (size_t)c->n_expert_used;
    const size_t ff = (size_t)c->n_ff_exp;
    const size_t SFF = (size_t)(c->n_ff_shexp > 0 ? c->n_ff_shexp : c->n_ff_exp);
    const size_t gw = ff > SFF ? ff : SFF;   /* gate/up rows are the wider of the two */
    const size_t NT = (size_t)nt;
    float *p = base;
    M->logit = p; p += ne;
    M->probs = p; p += ne;
    M->pwb   = p; p += ne;
    M->sel   = (int *)p;
    p += ((nu * sizeof(int) + sizeof(float) - 1) / sizeof(float));
    M->gate  = p; p += NT * gw;
    M->up    = p; p += NT * gw;
    M->down  = p; p += NT * (size_t)c->n_embd;
}

/* Widest flat [S*D] block any token needs (hc_mixes input). */
static size_t dsv41_pf_flat_floats(const model_config_t *c)
{
    return (size_t)c->dsv41_hc * c->n_embd;
}

size_t dsv41_pf_floats(const model_config_t *c, int nt)
{
    const size_t S = (size_t)c->dsv41_hc, D = (size_t)c->n_embd;
    const size_t nh_hd = (size_t)c->n_heads * c->head_dim;
    const size_t NT = (size_t)nt;
    const size_t rope = (size_t)(c->rope_dim / 2) * dsv41_rope_pos_cap(c);
    const size_t ogd = (size_t)(c->n_heads / (c->dsv41_o_groups > 0 ? c->dsv41_o_groups : 1))
                     * c->head_dim;
    /* x + res are 2*S*D; cur + attn + ffn are THREE D-wide rows. */
    return NT * (2*S*D + 3*D + (size_t)c->dsv41_q_lora + nh_hd + (size_t)c->head_dim
                 + nh_hd + ((size_t)c->dsv41_o_groups * c->dsv41_o_lora
                            + (size_t)c->dsv41_o_lora)
                 + S + S*S + 2*S)
         + dsv41_pf_moe_floats(c, nt)
         + dsv41_comp_scratch_floats(c)
         + (size_t)c->n_heads * dsv41_scores_floats(c)   /* per-head scores */
         /* softmax mass diagnostic, [nh][4]. It used to borrow A.mm, which is
          * NT*(2+hc)*hc floats -- 240 at NT=10 against the 256 the head tasks
          * write, so 16 floats landed on A.rope_cos and corrupted the de-rope
          * table for small batches. Large NT hid it completely. */
         + (size_t)c->n_heads * 4
         + NT * ogd                 /* grouped-output gather */
         + NT * dsv41_pf_flat_floats(c)   /* hc_mixes flat */
         + NT * (size_t)(2 + c->dsv41_hc) * c->dsv41_hc  /* hc_mixes mm */
         + dsv41_pf_eng_floats(c, nt)                    /* batched Engram */
         + dsv41_pf_sel_ints(c, nt)                      /* indexer selections (ints) */
         + 2 * rope;
}

static size_t dsv41_pf_bind(const model_config_t *c, float *base, int nt, dsv41_pf_arena_t *A)
{
    const size_t S = (size_t)c->dsv41_hc, D = (size_t)c->n_embd;
    const size_t nh_hd = (size_t)c->n_heads * c->head_dim;
    const size_t NT = (size_t)nt;
    const size_t rope = (size_t)(c->rope_dim / 2) * dsv41_rope_pos_cap(c);
    const size_t ogd = (size_t)(c->n_heads / (c->dsv41_o_groups > 0 ? c->dsv41_o_groups : 1))
                     * c->head_dim;
    const size_t MM = (size_t)(2 + c->dsv41_hc) * c->dsv41_hc;
    float *p = base;
    A->nt = nt;
    A->x        = p; p += NT * S * D;
    A->res      = p; p += NT * S * D;
    A->cur      = p; p += NT * D;
    A->attn     = p; p += NT * D;
    A->qr       = p; p += NT * (size_t)c->dsv41_q_lora;
    A->q        = p; p += NT * nh_hd;
    A->kv       = p; p += NT * (size_t)c->head_dim;
    A->head     = p; p += NT * nh_hd;
    /* woa holds [nt][og][ol] PLUS a [nt][ol] tail used as the per-group GEMM
     * staging area (see dsv41_grouped_out). */
    A->woa      = p; p += NT * ((size_t)c->dsv41_o_groups * c->dsv41_o_lora
                                + (size_t)c->dsv41_o_lora);
    A->ffn      = p; p += NT * D;
    A->post     = p; p += NT * S;
    A->comb     = p; p += NT * S * S;
    A->apre     = p; p += NT * S;
    A->pre_prev = p; p += NT * S;
    A->moe      = p; p += dsv41_pf_moe_floats(c, nt);
    A->comp     = p; p += dsv41_comp_scratch_floats(c);
    A->scores_stride = (int)dsv41_scores_floats(c);
    A->scores   = p; p += (size_t)c->n_heads * dsv41_scores_floats(c);
    A->soft_mass = p; p += (size_t)c->n_heads * 4;
    A->gather   = p; p += NT * ogd;
    A->flat     = p; p += NT * dsv41_pf_flat_floats(c);
    A->mm       = p; p += NT * MM;
    A->eng      = p; p += dsv41_pf_eng_floats(c, nt);
    A->sel      = (int *)p; p += dsv41_pf_sel_ints(c, nt);
    A->rope_cos = p; p += rope;
    A->rope_sin = p; p += rope;
    A->total = (size_t)(p - base);
    return A->total;
}

/* Assert the carve and the walk describe the same arena (same rule as
 * dsv41_scratch_selftest). Runs once per process. */
static void dsv41_pf_selftest(const model_config_t *c, int nt)
{
    static int done = 0;
    if (done) return;
    done = 1;
    dsv41_pf_arena_t probe;
    const size_t want = dsv41_pf_floats(c, nt);
    const size_t got  = dsv41_pf_bind(c, (float *)0, nt, &probe);
    if (want != got) {
        fprintf(stderr,
            "FATAL: DSV41 prefill layout mismatch: carve=%lu floats, walk=%lu "
            "(off by %+ld). dsv41_pf_floats() and dsv41_pf_bind() disagree.\n",
            (unsigned long)want, (unsigned long)got, (long)got - (long)want);
        abort();
    }
}

/* Total floats the arena must hold. Keep in step with dsv41_scratch_bind(). */
size_t dsv41_scratch_size(const model_config_t *c)
{
    const size_t S = (size_t)c->dsv41_hc, D = (size_t)c->n_embd;
    const size_t rope = (size_t)(c->rope_dim / 2) * dsv41_rope_pos_cap(c);
    return S*D + (2 + S)*S          /* hc_mixes                    */
         + S + S + S*S              /* mix_pre/post/comb           */
         + S                        /* attn_pre (this layer)       */
         + S                        /* lag_pre  (previous layer)   */
         + (size_t)c->dsv41_q_lora  /* attn_qr                     */
         + (size_t)c->n_heads * c->head_dim   /* attn_q          */
         + (size_t)c->head_dim                /* attn_kv         */
         + (size_t)c->n_heads * c->head_dim   /* attn_head       */
         + (size_t)c->dsv41_o_groups * c->dsv41_o_lora  /* wo_a   */
         + (size_t)c->n_heads * 4   /* attn softmax-mass diag      */
         + dsv41_moe_floats(c)
         + 2 * rope                 /* rope_cos + rope_sin         */
         + D                        /* qprobe                      */
         /* PER-HEAD score slices. dsv41_attn_scores_one() gives each of
          * n_heads a slice of dsv41_scores_floats() and the head tasks write
          * scores + h*stride, so a single row here let head 63 write 63 rows
          * past the end of the arena -- into whatever the carve put next.
          * It was invisible at small -c (the overrun stayed inside the
          * arena) and at -c >= 2048 it corrupted adjacent state, which is why
          * the symptom was "context size changes the answer, and the answer is
          * not reproducible": the overrun hit different regions depending on
          * where mmap landed. */
         + (size_t)c->n_heads * dsv41_scores_floats(c)
         + dsv41_comp_scratch_floats(c)
         + dsv41_engram_floats(c);
}

/* Bind the pointers. Returns the float count consumed, which
 * dsv41_scratch_selftest() compares against dsv41_scratch_size(). */
static size_t dsv41_scratch_bind(const model_config_t *c, float *base, dsv41_scratch_t *L)
{
    const size_t S = (size_t)c->dsv41_hc, D = (size_t)c->n_embd;
    const size_t rope = (size_t)(c->rope_dim / 2) * dsv41_rope_pos_cap(c);
    float *p = base;

    L->hc_scratch = p; p += S*D + (2 + S)*S;
    L->mix_pre    = p; p += S;
    L->mix_post   = p; p += S;
    L->mix_comb   = p; p += S*S;
    L->attn_pre   = p; p += S;
    L->lag_pre    = p; p += S;
    L->attn_qr    = p; p += (size_t)c->dsv41_q_lora;
    L->attn_q     = p; p += (size_t)c->n_heads * c->head_dim;
    L->attn_kv    = p; p += (size_t)c->head_dim;
    L->attn_head  = p; p += (size_t)c->n_heads * c->head_dim;
    L->attn_woa   = p; p += (size_t)c->dsv41_o_groups * c->dsv41_o_lora;
    L->attn_mass  = p; p += (size_t)c->n_heads * 4;
    L->moe        = p; p += dsv41_moe_floats(c);
    L->rope_cos   = p; p += rope;
    L->rope_sin   = p; p += rope;
    L->qp         = p; p += D;
    /* Per-head slices: must stay in step with dsv41_scratch_size(). */
    L->attn_scores = p; p += (size_t)c->n_heads * dsv41_scores_floats(c);
    L->comp_scratch = p; p += dsv41_comp_scratch_floats(c);
    L->engram = p; p += dsv41_engram_floats(c);

    L->total = (size_t)(p - base);
    return L->total;
}

/* Fail loudly and immediately if the two halves ever drift apart again.
 * Runs once per process (static), so it costs nothing in the hot path. */
static void dsv41_scratch_selftest(const model_config_t *c)
{
    static int done = 0;
    if (done) return;
    done = 1;
    if (getenv("PICOLM_DSV41_LAYOUT")) {
        const size_t S = (size_t)c->dsv41_hc, D = (size_t)c->n_embd;
        fprintf(stderr, "[dsv41 layout] S=%lu D=%lu ql=%d nh=%d hd=%d og=%d ol=%d "
                        "ne=%d nu=%d ff=%d rdim=%d  scratch=%lu floats "
                        "(moe=%lu, S*D=%lu)\n",
                (unsigned long)S, (unsigned long)D, c->dsv41_q_lora, c->n_heads, c->head_dim,
                c->dsv41_o_groups, c->dsv41_o_lora, c->n_expert, c->n_expert_used,
                c->n_ff_exp, c->rope_dim, (unsigned long)dsv41_scratch_size(c),
                (unsigned long)dsv41_moe_floats(c), (unsigned long)(S*D));
    }
    dsv41_scratch_t probe;
    size_t want = dsv41_scratch_size(c);
    size_t got  = dsv41_scratch_bind(c, (float *)0, &probe);  /* pointer math only */
    if (want != got) {
        fprintf(stderr,
            "FATAL: DSV41 scratch layout mismatch: carve=%lu floats, walk=%lu "
            "(off by %+ld). dsv41_scratch_size() and dsv41_scratch_bind() "
            "disagree -- fix both, they must describe the same arena.\n",
            (unsigned long)want, (unsigned long)got, (long)got - (long)want);
        abort();
    }
}

/* MoE staging view: named sub-buffers inside L->moe. Mirrors dsv41_moe_floats(). */
typedef struct {
    float *logit, *probs, *pwb, *w, *gate, *up, *mid, *down;
    int   *sel;
} dsv41_moe_scratch_t;

static void dsv41_moe_bind(const model_config_t *c, float *base, dsv41_moe_scratch_t *M)
{
    const size_t ne = (size_t)c->n_expert, nu = (size_t)c->n_expert_used, ff = (size_t)c->n_ff_exp;
    float *p = base;
    M->logit = p; p += ne;
    M->probs = p; p += ne;
    M->pwb   = p; p += ne;
    M->sel   = (int *)p;
    p += ((nu * sizeof(int) + sizeof(float) - 1) / sizeof(float));
    M->w     = p; p += nu;
    M->gate  = p; p += ff;
    M->up    = p; p += ff;
    M->mid   = p; p += ff;
    M->down  = p; p += (size_t)c->n_embd;
}

/* ---- Tail-RoPE: rotate dims [nope, nope+rope_dim) in place ---- */
static void dsv41_rope_tail(float *x, int n_rows, int row_len,
        int nope, int rope_dim, int pos,
        const float *cos, const float *sin, int inverse)
{
    const int half = rope_dim / 2;
    for (int r = 0; r < n_rows; r++) {
        float *xr = x + r * row_len;
        for (int i = 0; i < half; i++) {
            /* LLAMA_ROPE_TYPE_NORM (llama-model.cpp: llm_arch_rope_type maps
             * DEEPSEEK4/DEEPSEEK41 to NORM, not NEOX): adjacent pairs
             * (nope+2i, nope+2i+1), rotate_pairs(n_dims, 1, ...). Do NOT switch
             * this to the NeoX (i, i+half) pairing -- that is the MLA/GLM layout
             * and silently rotates the wrong dimensions here. */
            int i0 = nope + 2*i, i1 = nope + 2*i + 1;
            if (i1 >= nope + rope_dim) break;
            float t0 = xr[i0], t1 = xr[i1];
            int ci = i + pos * half;
            float c = cos[ci], s = sin[ci] * (inverse ? -1.0f : 1.0f);
            xr[i0] = t0*c - t1*s;
            xr[i1] = t0*s + t1*c;
        }
    }
}

/* Per-head no-weight RMS norm on [n_rows][d] */
static void rmsnorm_noweight_rows(float *x, int n_rows, int d, float eps)
{
    for (int r = 0; r < n_rows; r++) {
        float *xr = x + r * d;
        double ss = 0;
        for (int i = 0; i < d; i++) ss += (double)xr[i] * (double)xr[i];
        float inv = 1.0f / (float)sqrt(ss / d + eps);
        for (int i = 0; i < d; i++) xr[i] *= inv;
    }
}

/* Weighted RMS norm on a single vector */
static void rmsnorm_weighted(float *x, const float *w, int d, float eps)
{
    double ss = 0;
    for (int i = 0; i < d; i++) ss += (double)x[i] * (double)x[i];
    float inv = 1.0f / (float)sqrt(ss / d + eps);
    for (int i = 0; i < d; i++) x[i] *= inv * w[i];
}

/* ---- mHC mixes: compute pre[S], post[S], comb[S*S] ----
 * Formula identical to GLM-5; only the caller's schedule differs. */
/* Sinkhorn for the hc combination matrix.
 *
 * `comb` is the FLAT reference layout: comb[dst + S*src], which is also the
 * layout dsv41_hc_post() reads (`comb[src*S + dst]`). Every step below is a
 * line-by-line transcription of the reference's fused CPU kernel
 * (ggml/src/ggml-cpu/ops.cpp: ggml_compute_forward_dsv4_hc_comb_f32, which is
 * what llama.cpp actually runs -- cparams.fused_dsv4_hc_comb defaults to true,
 * so the decomposed ggml graph in deepseek4.cpp is NOT the path to copy) and of
 * ds4.c:hc_split_sinkhorn_one():
 *
 *   1. for each src: softmax over dst, then c = c*inv_sum + eps
 *   2. norm_cols : for each dst, divide by (eps + sum over src)
 *   3. (iters-1) x { norm_rows: divide by (eps + sum over dst);
 *                    norm_cols: divide by (eps + sum over src) }
 *
 * Reductions seed the accumulator with eps and there is no epsilon added per
 * element. Four things have been wrong here before and each one produced a
 * tiny, plausible-looking error that mHC's 19 passes then amplified:
 *   - eps added to every element as well as to the divisor (uniform shrink),
 *   - the softmax taken over src instead of dst,
 *   - the first normalisation applied on the wrong axis,
 *   - the alternating loop run as (col,row) instead of (row,col) -- which looks
 *     symmetric, is not, and is why the transposed variant below had to go.
 * The transposed variant (indexing c[src + S*dst] with softmax over src) is
 * numerically a different operator: the first pass and the eps placement break
 * the symmetry. */
static void dsv41_hc_sinkhorn(float *comb, int S, int iters, float eps)
{
    int dst, src, it;

    for (src = 0; src < S; src++) {
        float *c = comb + src*S;
        float mx = c[0];
        for (dst = 1; dst < S; dst++) if (c[dst] > mx) mx = c[dst];
        float sm = 0.0f;
        for (dst = 0; dst < S; dst++) { c[dst] = expf(c[dst] - mx); sm += c[dst]; }
        const float inv = 1.0f / sm;
        for (dst = 0; dst < S; dst++) c[dst] = c[dst] * inv + eps;
    }

    /* norm_cols: for each dst, sum over src */
    for (dst = 0; dst < S; dst++) {
        float sm = eps;
        for (src = 0; src < S; src++) sm += comb[dst + src*S];
        const float inv = 1.0f / sm;
        for (src = 0; src < S; src++) comb[dst + src*S] *= inv;
    }

    for (it = 1; it < iters; it++) {
        /* norm_rows: for each src, sum over dst */
        for (src = 0; src < S; src++) {
            float *c = comb + src*S;
            float sm = eps;
            for (dst = 0; dst < S; dst++) sm += c[dst];
            const float inv = 1.0f / sm;
            for (dst = 0; dst < S; dst++) c[dst] *= inv;
        }
        /* norm_cols */
        for (dst = 0; dst < S; dst++) {
            float sm = eps;
            for (src = 0; src < S; src++) sm += comb[dst + src*S];
            const float inv = 1.0f / sm;
            for (src = 0; src < S; src++) comb[dst + src*S] *= inv;
        }
    }
}

/* forward */
static void dsv41_hc_mixes_ex(const model_t *m,
    const void *fn, gguf_type_t fn_type,
    const float *base, const float *scale,
    const float *x, float *out_pre, float *out_post, float *out_comb,
    float *scratch, int il, int pos, const char *side);

static void dsv41_hc_mixes(const model_t *m,
    const void *fn, gguf_type_t fn_type,
    const float *base, const float *scale,
    const float *x, /* [S][D] */
    float *out_pre, float *out_post, float *out_comb,
    float *scratch)
{
    dsv41_hc_mixes_ex(m, fn, fn_type, base, scale, x,
                      out_pre, out_post, out_comb, scratch, -1, -1, "?");
}

/* Same, with the tap identity, so the raw hc_mixes matmul output can be dumped
 * and diffed against the reference's own `hc_mixes` tap. Without this the only
 * observable was the post-affine pre/post/comb, which conflates "the projection
 * is wrong" (rmsnorm or matmul) with "the affine/sinkhorn is wrong" -- and the
 * two have completely different causes. */
static void dsv41_hc_mixes_ex(const model_t *m,
    const void *fn, gguf_type_t fn_type,
    const float *base, const float *scale,
    const float *x, /* [S][D] */
    float *out_pre, float *out_post, float *out_comb,
    float *scratch, int il, int pos, const char *side)
{
    const model_config_t *c = &m->config;
    const int S = c->dsv41_hc, D = c->n_embd, M = (2 + S) * S;
    float *flat = scratch, *mm = scratch + S * D;

    memcpy(flat, x, (size_t)S * D * sizeof(float));
    {
        double ss = 0;
        for (int i = 0; i < S*D; i++) ss += (double)flat[i] * (double)flat[i];
        float inv = 1.0f / (float)sqrt(ss / (double)(S*D) + (double)c->rms_norm_eps);
        for (int i = 0; i < S*D; i++) flat[i] *= inv;
    }
    matmul(mm, flat, fn, D * S, M, fn_type);

    if (dsv41_has_nan()) {
        /* Check flat first (before matmul) */
        for (int i = 0; i < S*D; i++) {
            if (DSV41_ISINF(flat[i]) || isnan(flat[i])) {
                fprintf(stderr, "DSV41 hc_mixes NaN: flat[%d] = %f (before matmul, fn=%p fn_type=%d)\n",
                    i, flat[i], fn, fn_type);
                abort();
            }
        }
        /* Check matmul output */
        for (int i = 0; i < M; i++) {
            if (DSV41_ISINF(mm[i]) || isnan(mm[i])) {
                fprintf(stderr, "DSV41 hc_mixes NaN: mm[%d] = %f (fn=%p fn_type=%d)\n",
                    i, mm[i], fn, fn_type);
                abort();
            }
        }
    }

    for (int i = 0; i < S; i++) {
        float v = mm[i] * scale[0] + base[i];
        out_pre[i] = 1.0f / (1.0f + expf(-v)) + c->dsv41_hc_eps;
    }
    for (int i = 0; i < S; i++) {
        float v = mm[S + i] * scale[1] + base[S + i];
        out_post[i] = 2.0f * (1.0f / (1.0f + expf(-v)));
    }
    for (int i = 0; i < S*S; i++)
        out_comb[i] = mm[2*S + i] * scale[2] + base[2*S + i];

    /* Taps go AFTER the affine: emitted before it they reported the previous
     * call's out_pre/out_post/out_comb (the buffers are shared scratch), which
     * made every mix vector look "one sub-layer ahead" and cost a long detour
     * through the weights. mm[] is written by this call, so it is safe earlier;
     * the derived vectors are not. */
    if (side && side[0] != '?') {
        char nm[48];
        snprintf(nm, sizeof nm, "hc_scale_%s", side);
        dsv41_tap_f(nm, il, pos, scale, 3);
        snprintf(nm, sizeof nm, "hc_base_%s", side);
        dsv41_tap_f(nm, il, pos, base, M);
        snprintf(nm, sizeof nm, "hc_mm_%s", side);
        dsv41_tap_f(nm, il, pos, mm, M);
        snprintf(nm, sizeof nm, "hc_flat_%s", side);
        dsv41_tap_f(nm, il, pos, flat, S * D);
        snprintf(nm, sizeof nm, "hc_pre_%s", side);
        dsv41_tap_f(nm, il, pos, out_pre, S);
        snprintf(nm, sizeof nm, "hc_post_%s", side);
        dsv41_tap_f(nm, il, pos, out_post, S);
        snprintf(nm, sizeof nm, "hc_comb_%s", side);
        dsv41_tap_f(nm, il, pos, out_comb, S * S);
    }

    dsv41_hc_sinkhorn(out_comb, S, c->dsv41_hc_iters, c->dsv41_hc_eps);
}

/* cur[d] = sum_s pre[s] * x[s][d] */
static void dsv41_hc_pre(const float *x, const float *pre, float *cur, int S, int D)
{
    memset(cur, 0, D * sizeof(float));
    for (int s = 0; s < S; s++) {
        const float *xs = x + s * D;
        float w = pre[s];
        for (int d = 0; d < D; d++) cur[d] += w * xs[d];
    }
}

/* out[i][d] = a[d]*post[i] + sum_j comb[j*S+i] * res[j][d] */
static void dsv41_hc_post(const float *a, const float *res,
    const float *post, const float *comb, float *out, int S, int D)
{
    for (int i = 0; i < S; i++) {
        float *oi = out + i * D;
        float pi = post[i];
        for (int d = 0; d < D; d++) oi[d] = a[d] * pi;
        for (int j = 0; j < S; j++) {
            float w = comb[j*S + i];
            const float *rj = res + j * D;
            for (int d = 0; d < D; d++) oi[d] += w * rj[d];
        }
    }
    if (dsv41_has_nan()) {
        for (int i = 0; i < S; i++) {
            if (DSV41_ISINF(post[i]) || isnan(post[i])) {
                fprintf(stderr, "DSV41 hc_post NaN: post[%d] = %f\n", i, post[i]); abort();
            }
        }
        for (int j = 0; j < S; j++) for (int i = 0; i < S; i++) {
            if (DSV41_ISINF(comb[j*S+i]) || isnan(comb[j*S+i])) {
                fprintf(stderr, "DSV41 hc_post NaN: comb[%d*%d+%d] = %f\n", j, S, i, comb[j*S+i]); abort();
            }
        }
        for (int d = 0; d < D; d++) {
            if (DSV41_ISINF(a[d]) || isnan(a[d])) {
                fprintf(stderr, "DSV41 hc_post NaN: a[%d] = %f\n", d, a[d]); abort();
            }
        }
        for (int j = 0; j < S; j++) for (int d = 0; d < D; d++) {
            if (DSV41_ISINF(res[j*D+d]) || isnan(res[j*D+d])) {
                fprintf(stderr, "DSV41 hc_post NaN: res[%d*%d+%d] = %f\n", j, D, d, res[j*D+d]); abort();
            }
        }
    }
}

/* ---- SwiGLU clamp (V4.1: gate upper-clamp, up two-sided-clamp) ---- */
static void dsv41_swiglu_clamp(float *gate, float *up, int n, float lim)
{
    for (int i = 0; i < n; i++) {
        if (gate[i] > lim) gate[i] = lim;
        if (up[i] > lim)   up[i] = lim;
        if (up[i] < -lim)  up[i] = -lim;
    }
}

static float dsv41_sqrt_softplus(float x)
{
    if (x > 20.0f) return sqrtf(x);
    if (x < -20.0f) return 0.0f;
    return sqrtf(log1pf(expf(x)));
}

/* ================================================================
 * Engram / PLE (ds4_engram_hash + deepseek41.cpp build_engram).
 *
 * The n-gram hash for a token is computed from the token AND its last
 * (ngram-1) predecessors. Hashing a token as if it were first in the sequence
 * produces a valid-looking row that is simply the wrong one, so the caller
 * must pass the real history (see dsv41_hist_*).
 *
 *   rows[col] = (rolling % prime[col]) + offset[col]
 *   rolling   = ids[0]*mult[0] ^ ids[1]*mult[1] ^ ...
 *   ids[0]    = token_map[token]; ids[j] = token_map[token at pos-j]
 *   a blocked shift (pos-j < 0, or the id is DEAD) pads with pad_id and every
 *   LONGER shift is padded too (ds4_engram.c:65-72).
 * ================================================================ */
#define DSV41_ENGRAM_DEAD (-1)

static void dsv41_engram_hash(const model_config_t *c, int e,
                              const int *tokens, int n_tok,
                              uint32_t *rows)
{
    const int ngram = c->dsv41_ple_ngram;
    const int heads = c->dsv41_ple_heads;
    const int ncol  = (ngram - 1) * heads;
    const uint64_t *mult = c->dsv41_ple_mult + (size_t)e * ngram;
    const uint32_t *prime = c->dsv41_ple_prime + (size_t)e * ncol;
    const uint32_t *off   = c->dsv41_ple_off   + (size_t)e * ncol;
    const uint32_t pad    = (uint32_t)c->dsv41_engram_token_map[c->dsv41_engram_pad_id];

    uint32_t ids[8];
    int blocked = 0;
    for (int j = 0; j < ngram; j++) {
        if (blocked || j >= n_tok) {
            blocked = 1;
            ids[j] = pad;
            continue;
        }
        const int tok = tokens[j];          /* tokens[0] = current */
        int id = (tok >= 0 && tok < c->dsv41_engram_vocab_size)
               ? (int)c->dsv41_engram_token_map[tok] : DSV41_ENGRAM_DEAD;
        if (id == DSV41_ENGRAM_DEAD) { blocked = 1; ids[j] = pad; }
        else ids[j] = (uint32_t)id;
    }

    uint64_t h = (uint64_t)ids[0] * mult[0];
    for (int j = 1; j < ngram; j++) {
        h ^= (uint64_t)ids[j] * mult[j];
        for (int hd = 0; hd < heads; hd++) {
            const int col = (j - 1) * heads + hd;
            rows[col] = (uint32_t)(h % (uint64_t)prime[col]) + off[col];
        }
    }
}

/* One Engram layer: read the PLE rows, project, gate, add to every HC stream.
 *
 *   kv   = engram_kv @ rows                       [hc*D + D]
 *   key  = kv[0 .. hc*D) as [hc][D]
 *   val  = kv[hc*D ..]                            [D], broadcast to all streams
 *   dot[s] = sum_d  rmsnorm(x[s]) * rmsnorm(key[s]) * engram_gate[d][s] / sqrt(D)
 *   gate_s = sigmoid( copysign(sqrt(max(|dot|,1e-6)), dot) )      (sign(0)=+1)
 *   x[s] += val * gate_s
 *
 * Note the gate is a per-stream SIGMOID OF A SIGNED, SQUARE-ROOTED dot -- not a
 * softmax and not a tanh. The copysign is what keeps the sign of the dot while
 * making its magnitude comparable across streams. */
/* Geometry of one Engram module. Shared by the per-token (decode) and batched
 * (prefill) drivers so that both are guaranteed to read the same shapes. */
typedef struct { int e, ncol, hdim, n_in, kv_out; } dsv41_engram_geom_t;

static int dsv41_engram_geom(const model_t *m, int il, dsv41_engram_geom_t *g)
{
    const model_config_t *c = &m->config;
    const dsv41_layer_weights_t *dlw = &m->weights.dsv41[il];
    int e = -1;
    for (int i = 0; i < c->dsv41_n_ple_layers; i++)
        if (c->dsv41_ple_layers[i] == il) { e = i; break; }
    if (e < 0 || !dlw->engram_kv || !m->weights.dsv41_per_layer_token_embd) return 0;
    g->e      = e;
    g->ncol   = (c->dsv41_ple_ngram - 1) * c->dsv41_ple_heads;
    g->hdim   = c->dsv41_ple_hdim;
    g->n_in   = g->ncol * g->hdim;
    g->kv_out = (c->dsv41_hc + 1) * c->n_embd;
    return 1;
}

/* Hash one token's n-gram and dequantise its PLE rows into rows[n_in].
 * per_layer_token_embd is [ple_hdim, n_rows]; a row index is absolute across
 * all modules (offsets are pre-added). rows_id is [ncol] scratch. */
static void dsv41_engram_gather(const model_t *m, const dsv41_engram_geom_t *g,
                                const int *tokens, int n_tok,
                                uint32_t *rows_id, float *rows)
{
    const model_config_t *c = &m->config;
    dsv41_engram_hash(c, g->e, tokens, n_tok, rows_id);
    const gguf_type_t et = m->weights.type_dsv41_per_layer_token_embd;
    const size_t row_bytes = gguf_type_row_size(et, g->hdim);
    const uint8_t *base = (const uint8_t *)m->weights.dsv41_per_layer_token_embd;
    for (int col = 0; col < g->ncol; col++) {
        const uint8_t *rp = base + (size_t)rows_id[col] * row_bytes;
        dequantize_row_ex(base, rp, rows + (size_t)col * g->hdim, g->hdim, et);
    }
}

/* Everything after the engram_kv projection: per-stream rmsnorm of x and key,
 * the masked dot, the signed-sqrt sigmoid gate, and the add into every stream.
 * kv is [(S+1)*D] = key[S][D] then val[D]; fs is [2*S*D + S] floats of scratch. */
static void dsv41_engram_finish(const model_t *m, int il, const float *kv,
                                float *x, float *fs)
{
    const model_config_t *c = &m->config;
    const dsv41_layer_weights_t *dlw = &m->weights.dsv41[il];
    const int D = c->n_embd, S = c->dsv41_hc;
    const float *key = kv;
    const float *val = kv + (size_t)S * D;
    float *xnorm = fs;                                     /* [S][D] */
    float *knorm = xnorm + (size_t)S * D;                  /* [S][D] */
    float *dot   = knorm + (size_t)S * D;                  /* [S] */

    /* per-stream rmsnorm of x and of key, then the masked dot */
    for (int st = 0; st < S; st++) {
        double sx = 0.0, sk = 0.0;
        for (int d = 0; d < D; d++) {
            sx += (double)x[(size_t)st * D + d] * x[(size_t)st * D + d];
            sk += (double)key[(size_t)st * D + d] * key[(size_t)st * D + d];
        }
        const float ix = 1.0f / (float)sqrt(sx / (double)D + (double)c->rms_norm_eps);
        const float ik = 1.0f / (float)sqrt(sk / (double)D + (double)c->rms_norm_eps);
        for (int d = 0; d < D; d++) {
            xnorm[(size_t)st * D + d] = x[(size_t)st * D + d] * ix;
            knorm[(size_t)st * D + d] = key[(size_t)st * D + d] * ik;
        }
    }
    const float gscale = 1.0f / (float)sqrt((double)D);
    for (int st = 0; st < S; st++) {
        double acc = 0.0;
        for (int d = 0; d < D; d++)
            acc += (double)xnorm[(size_t)st * D + d] * knorm[(size_t)st * D + d]
                 * (double)((const float *)dlw->engram_gate)[(size_t)st * D + d];
        dot[st] = (float)acc * gscale;
    }

    for (int st = 0; st < S; st++) {
        float dv = dot[st];
        const float mag = sqrtf(fmaxf(fabsf(dv), 1e-6f));
        const float sgn = signbit(dv) ? -1.0f : 1.0f;   /* sign(0) = +1, like copysign */
        const float gt = 1.0f / (1.0f + expf(-(mag * sgn)));
        for (int d = 0; d < D; d++) x[(size_t)st * D + d] += val[d] * gt;
    }
}

static void dsv41_engram_apply(const model_t *m, int il, int pos,
                               const int *tokens, int n_tok,
                               float *x, float *scratch)
{
    const dsv41_layer_weights_t *dlw = &m->weights.dsv41[il];
    dsv41_engram_geom_t g;
    if (!dsv41_engram_geom(m, il, &g)) return;

    uint32_t *rows_id = (uint32_t *)scratch;               /* [ncol] */
    float *rows = scratch + 128;                           /* [n_in] */
    float *kv   = rows + g.n_in;                           /* [kv_out] */
    float *fs   = kv + g.kv_out;                           /* finish scratch */

    dsv41_engram_gather(m, &g, tokens, n_tok, rows_id, rows);
    matmul(kv, rows, dlw->engram_kv, g.n_in, g.kv_out, dlw->type_engram_kv);
    dsv41_engram_finish(m, il, kv, x, fs);
    (void)pos;
}

/* Tokens per Engram GEMM in the batched prefill. The projection weight is
 * [n_in x (hc+1)*D] -- on the full model ~4096 x 25600 -- and the per-token
 * path re-streams ALL of it for every prompt token (a GEMV is memory bound).
 * One GEMM over a block of tokens reads it once per block. 128 keeps the
 * staging buffer at ~15 MB on the full model while amortising the weight
 * read 128x. */
#define DSV41_ENG_BATCH 128

static int dsv41_pf_eng_tokens(int nt) { return nt < DSV41_ENG_BATCH ? nt : DSV41_ENG_BATCH; }

static size_t dsv41_pf_eng_floats(const model_config_t *c, int nt)
{
    if (c->dsv41_n_ple_layers <= 0) return 0;
    const size_t ncol = (size_t)(c->dsv41_ple_ngram - 1) * c->dsv41_ple_heads;
    const size_t n_in = ncol * c->dsv41_ple_hdim;
    const size_t kv_out = (size_t)(c->dsv41_hc + 1) * c->n_embd;
    return (size_t)dsv41_pf_eng_tokens(nt) * (n_in + kv_out);
}

/* Batched Engram for one layer. Same arithmetic as running
 * dsv41_engram_apply() on each token in turn (gather and finish are literally
 * the same functions); only the projection changes from nt GEMVs to a few
 * GEMMs. `ring` is the engram history ring (already written for the whole
 * chunk by the caller), `eng` the arena staging block, `scratch` the same
 * A.comp scratch the per-token function uses. */
static int dsv41_engram_apply_batch(const model_t *m, int il,
    const int *tokens, int nt, int start_pos, const int *ring,
    float *x_b, float *scratch, float *eng)
{
    const model_config_t *c = &m->config;
    const dsv41_layer_weights_t *dlw = &m->weights.dsv41[il];
    const int S = c->dsv41_hc, D = c->n_embd, ngram = c->dsv41_ple_ngram;
    dsv41_engram_geom_t g;
    if (!dsv41_engram_geom(m, il, &g)) return 0;

    const int EB = dsv41_pf_eng_tokens(nt);
    float *rows = eng;                                  /* [EB][n_in]   */
    float *kv   = eng + (size_t)EB * g.n_in;            /* [EB][kv_out] */
    uint32_t *rows_id = (uint32_t *)scratch;
    float *fs = scratch + 128 + g.n_in + g.kv_out;

    for (int t0 = 0; t0 < nt; t0 += EB) {
        const int eb = (nt - t0 < EB) ? nt - t0 : EB;
        for (int i = 0; i < eb; i++) {
            const int t = t0 + i;
            int hist[8];
            int nh_ = 0;
            hist[nh_++] = tokens[t];
            for (int b = 1; b < ngram; b++) {
                const int p = start_pos + t - b;
                hist[nh_++] = (p >= 0) ? ring[p % DSV41_HIST_LEN] : -1;
            }
            dsv41_engram_gather(m, &g, hist, nh_, rows_id, rows + (size_t)i * g.n_in);
        }
        /* One column keeps the decode kernel (a 1-column GEMM picks another
         * one, and 1e-7 differences are not free in this model). */
        if (eb == 1) matmul(kv, rows, dlw->engram_kv, g.n_in, g.kv_out, dlw->type_engram_kv);
        else         matmul_batch(kv, rows, eb, dlw->engram_kv, g.n_in, g.kv_out,
                                  dlw->type_engram_kv);
        for (int i = 0; i < eb; i++)
            dsv41_engram_finish(m, il, kv + (size_t)i * g.kv_out,
                                x_b + (size_t)(t0 + i) * S * D, fs);
    }
    return 1;
}

/* Engram scratch: ids[ncol] (as floats) + rows[ncol*hdim] + kv[(hc+1)*D]
 *                   + 2*(hc*D) normalised + dot[hc]. */
size_t dsv41_engram_floats(const model_config_t *c)
{
    const int ncol = (c->dsv41_ple_ngram - 1) * c->dsv41_ple_heads;
    if (ncol <= 0) return 0;
    return 128
         + (size_t)ncol * c->dsv41_ple_hdim
         + (size_t)(c->dsv41_hc + 1) * c->n_embd
         + 2 * (size_t)c->dsv41_hc * c->n_embd
         + (size_t)c->dsv41_hc + 8;
}

/* ---- MoE ---- */
/* Get expert slice from 3D tensor [dim0, dim1, n_expert] */
static const void *get_expert_slice(const void *base, int expert,
                                    int dim0, int dim1, gguf_type_t type)
{
    size_t es = (size_t)dim1 * gguf_type_row_size(type, dim0);
    return (const void *)((const uint8_t *)base + expert * es);
}

static void dsv41_moe_ffn(const model_t *m, const layer_weights_t *lw,
    const float *cur, float *out, int il, float *sc)
{
    const model_config_t *c = &m->config;
    const int D = c->n_embd, ne = c->n_expert, nused = c->n_expert_used,
              ff = c->n_ff_exp;
    float scale = c->glm5_moe_scale; /* expert_weights_scale */
    float clamp_e = c->dsv41_clamp_exp[il];
    float clamp_s = c->dsv41_clamp_shexp[il];

    /* Named sub-buffers inside the single MoE staging region; the carve sizes
     * the whole region in one place (dsv41_moe_floats). */
    dsv41_moe_scratch_t M;
    dsv41_moe_bind(c, sc, &M);
    float *logit = M.logit, *probs = M.probs, *pwb = M.pwb, *w = M.w;
    int   *selp  = M.sel;
    float *gb = M.gate, *ub = M.up, *hi = M.mid, *eo = M.down;
    (void)nused; (void)ff;

    /* Router logits */
    matmul(logit, cur, lw->ffn_gate_inp, D, ne, lw->type_ffn_gate_inp);

    /* sqrt-softplus gating + bias */
    const dsv41_layer_weights_t *dlw = &m->weights.dsv41[il];
    const float *bias = dlw->exp_probs_b;
    for (int e = 0; e < ne; e++) {
        probs[e] = dsv41_sqrt_softplus(logit[e]);
        pwb[e] = probs[e] + (bias ? bias[e] : 0);
    }

    if (dsv41_tap("moelogit", il)) dsv41_tap_f("moelogit", il, qprobe_target_pos(), logit, ne);

    /* Top-K selection.
     *
     * This used a `char vit[ne]` visited array, which is a VLA (no MSVC) and
     * was then replaced by `char vit[256]` + `assert(ne <= 256)` -- which is
     * WORSE: assert() compiles out under NDEBUG (every MSVC release build, and
     * any -DNDEBUG build), and this model has n_expert = 384, so the memset and
     * the writes below ran 128 bytes past a stack buffer. Silent stack
     * corruption that only shows up as a release-build miscompile.
     *
     * The mask is unnecessary: "already selected" is exactly "equal to one of
     * the j < k winners", which the inner loop can test in O(k) against the
     * partial selp[] it is filling. nused is 6, so this costs 15 comparisons
     * and removes both the VLA and the size limit. */
    for (int k = 0; k < nused; k++) {
        float b = -1e30f; int bi = -1;
        for (int e = 0; e < ne; e++) {
            int taken = 0;
            for (int j = 0; j < k; j++) if (selp[j] == e) { taken = 1; break; }
            if (!taken && pwb[e] > b) { b = pwb[e]; bi = e; }
        }
        selp[k] = (bi >= 0) ? bi : 0;
    }

    /* Normalize weights */
    {
        float sw = 0;
        for (int k = 0; k < nused; k++) { w[k] = probs[selp[k]]; sw += w[k]; }
        if (nused > 1) { sw += 1e-20f; for (int k = 0; k < nused; k++) w[k] /= sw; }
        for (int k = 0; k < nused; k++) w[k] *= scale;
    }

    /* Routed experts */
    memset(out, 0, D * sizeof(float));
    if (!lw->ffn_gate_exps || !lw->ffn_up_exps || !lw->ffn_down_exps) {
        fprintf(stderr, "FATAL: layer %d missing MoE tensors: gate_exps=%p up_exps=%p down_exps=%p\n",
                il, (void*)lw->ffn_gate_exps, (void*)lw->ffn_up_exps, (void*)lw->ffn_down_exps);
        abort();
    }

    /* ---- Decode MoE, grouped dispatch (PICOLM_DSV41_MOE_NB1, default on) ----
     *
     * The serial loop below runs 6 experts x 3 matmuls = 18 tensor_matmul()
     * calls per layer = 720 pool dispatches per token, each a [1 x 2304/5120]
     * GEMV split into d/256 = 9-20 row-chunk tasks. On a 24-thread pool that
     * is 720 dispatches at 9-20/24 utilization plus 720 sync cycles; measured
     * MoE bucket 369 ms/token vs a 181-GOPS kernel solo (bench_iq1s_moe) --
     * the experts run at ~half the achievable throughput because most of the
     * pool idles at every dispatch.
     *
     * This path groups the SAME work into TWO dispatches per layer:
     *   1. gate+up of all 6 selected experts (12 jobs, x = cur shared,
     *      n_batch = 1) -- they are independent GEMVs of the same input;
     *   2. down of all 6 (6 jobs, x = the per-expert SwiGLU output).
     * 12-27 tasks per dispatch keeps every thread fed. tensor.c's
     * tensor_matmul_batch_multi() is the machinery; it used to reject
     * n_batch < 2 (prefill-only), which is why decode never used it. The
     * nb=1 gate is now controlled by PICOLM_BMULTI_NB1 (default on), and
     * the bmulti one-time self-check verifies the nb=1 kernel result
     * against matmul_batch for the exact type/shape before the fast path
     * is trusted. Any decline (unknown type, env off, nested dispatch)
     * falls through to the unchanged serial loop. */
    if (dsv41_moe_nb1()) {
        static float *bm_gb, *bm_ub, *bm_hi, *bm_eo;
        static size_t bm_cap;                 /* floats; grown once */
        const size_t need = (size_t)nused * (3 * (size_t)ff + (size_t)D) + 64;
        if (bm_cap < need) {
            free(bm_gb);
            bm_gb = (float *)malloc(need * sizeof(float));
            bm_cap = bm_gb ? need : 0;
            if (!bm_gb) { bm_cap = 0; }
        }
        if (bm_cap >= need) {
            bm_ub = bm_gb + (size_t)nused * ff;
            bm_hi = bm_ub + (size_t)nused * ff;
            bm_eo = bm_hi + (size_t)nused * ff;
            mm_bjob_t jb[2 * DSV41_MAX_NUSED + 8];   /* gate+up then down */
            int nj = 0, ok = 1;
            for (int k = 0; k < nused; k++) {
                const int e = selp[k];
                jb[nj].out = bm_gb + (size_t)k * ff;
                jb[nj].x   = cur;
                jb[nj].W   = get_expert_slice(lw->ffn_gate_exps, e, D, ff, lw->type_ffn_gate_exps);
                jb[nj].n_batch = 1; jb[nj].n = D; jb[nj].d = ff;
                jb[nj].qtype = lw->type_ffn_gate_exps; nj++;
                jb[nj].out = bm_ub + (size_t)k * ff;
                jb[nj].x   = cur;
                jb[nj].W   = get_expert_slice(lw->ffn_up_exps, e, D, ff, lw->type_ffn_up_exps);
                jb[nj].n_batch = 1; jb[nj].n = D; jb[nj].d = ff;
                jb[nj].qtype = lw->type_ffn_up_exps; nj++;
            }
            ok = tensor_matmul_batch_multi(jb, nj) && ok;
            if (ok) {
                for (int k = 0; k < nused; k++) {
                    const float *g = bm_gb + (size_t)k * ff;
                    const float *u = bm_ub + (size_t)k * ff;
                    float *h = bm_hi + (size_t)k * ff;
                    for (int i = 0; i < ff; i++) {
                        float gv = g[i], uv = u[i];
                        if (gv > clamp_e) gv = clamp_e;
                        if (uv > clamp_e) uv = clamp_e;
                        if (uv < -clamp_e) uv = -clamp_e;
                        h[i] = gv / (1.0f + expf(-gv)) * uv;
                    }
                }
                nj = 0;
                for (int k = 0; k < nused; k++) {
                    const int e = selp[k];
                    jb[nj].out = bm_eo + (size_t)k * D;
                    jb[nj].x   = bm_hi + (size_t)k * ff;
                    jb[nj].W   = get_expert_slice(lw->ffn_down_exps, e, ff, D, lw->type_ffn_down_exps);
                    jb[nj].n_batch = 1; jb[nj].n = ff; jb[nj].d = D;
                    jb[nj].qtype = lw->type_ffn_down_exps; nj++;
                }
                ok = tensor_matmul_batch_multi(jb, nj) && ok;
            }
            if (ok) {
                for (int k = 0; k < nused; k++) {
                    const float wk = w[k];
                    const float *eo = bm_eo + (size_t)k * D;
                    for (int d = 0; d < D; d++) out[d] += wk * eo[d];
                }
                if (qp_at(qprobe_target_pos())) {
                    char tn[40]; snprintf(tn, sizeof tn, "ffn_moe_out-%d", il);
                    qprobe_named(tn, out, D, qprobe_target_pos());
                }
                goto moe_routed_done;
            }
            /* bmulti declined: fall through to the serial loop with the
             * buffers untouched (it recomputes everything). */
        }
    }

    for (int k = 0; k < nused; k++) {
        int e = selp[k];
        const float *gwe = get_expert_slice(lw->ffn_gate_exps, e, D, ff, lw->type_ffn_gate_exps);
        const float *uwe = get_expert_slice(lw->ffn_up_exps,   e, D, ff, lw->type_ffn_up_exps);
        const float *dwe = get_expert_slice(lw->ffn_down_exps, e, ff, D, lw->type_ffn_down_exps);
        matmul(gb, cur, gwe, D, ff, lw->type_ffn_gate_exps);
        matmul(ub, cur, uwe, D, ff, lw->type_ffn_up_exps);
        dsv41_swiglu_clamp(gb, ub, ff, clamp_e);
        const float wk = w[k];
        for (int i = 0; i < ff; i++) hi[i] = gb[i] / (1.0f + expf(-gb[i])) * ub[i];
        matmul(eo, hi, dwe, ff, D, lw->type_ffn_down_exps);
        /* Router weight multiplies the DOWN OUTPUT.
         *
         * Verified against llama.cpp by tapping both tensors:
         * t_ffn_moe_down is the UNWEIGHTED per-slot projection and
         * t_ffn_moe_weighted is down*weights. Weighting the SwiGLU input
         * instead (what ds4.c does, and what an earlier version here did)
         * leaves every slot exactly w-times too small -- a clean 0.5x with
         * weights of 0.5, which reads like a scaling bug. */
        if (qp_at(qprobe_target_pos())) {
            char tn[40]; snprintf(tn, sizeof tn, "moedown%d-%d", k, il);
            qprobe_named(tn, eo, D, qprobe_target_pos());
            char tg[40]; snprintf(tg, sizeof tg, "moegate%d-%d", k, il);
            qprobe_named(tg, gb, ff, qprobe_target_pos());
            char tu[40]; snprintf(tu, sizeof tu, "moeup%d-%d", k, il);
            qprobe_named(tu, ub, ff, qprobe_target_pos());
            char tw[40]; snprintf(tw, sizeof tw, "moew%d-%d", k, il);
            float wv = wk; qprobe_named(tw, &wv, 1, qprobe_target_pos());
            char ts[40]; snprintf(ts, sizeof ts, "moesel%d-%d", k, il);
            float sv = (float)e; qprobe_named(ts, &sv, 1, qprobe_target_pos());
        }
        for (int d = 0; d < D; d++) out[d] += wk * eo[d];
    }

moe_routed_done:;
    if (qp_at(qprobe_target_pos())) {
        char tn[32]; snprintf(tn, sizeof tn, "ffn_moe_out-%d", il);
        qprobe_named(tn, out, D, qprobe_target_pos());
    }

    /* Shared expert: ungated, and NOT clamped.
     *
     * deepseek41.cpp builds it with plain build_ffn(... LLM_FFN_SILU,
     * LLM_FFN_PAR), which expands to ggml_swiglu() with no limit -- the
     * swiglu_clamp_exp/shexp keys only reach the *routed* experts via the
     * swiglu_clamp path in build_moe_ffn. Applying the clamp here as well
     * (as an earlier version did) changed the shared expert's contribution. */
    matmul(gb, cur, lw->ffn_gate_shexp, D, ff, lw->type_ffn_gate_shexp);
    matmul(ub, cur, lw->ffn_up_shexp,   D, ff, lw->type_ffn_up_shexp);
    (void)clamp_s;
    for (int i = 0; i < ff; i++) hi[i] = gb[i] / (1.0f + expf(-gb[i])) * ub[i];
    matmul(eo, hi, lw->ffn_down_shexp, ff, D, lw->type_ffn_down_shexp);
    { char tn[32]; snprintf(tn,sizeof tn,"ffn_shexp-%d",il); qprobe_named(tn, eo, D, qprobe_target_pos()); }
    for (int d = 0; d < D; d++) out[d] += eo[d];
}

/* ---- KV Cache (raw sliding window only, for M4 ratio-0) ---- */
typedef struct {
    float *buf;
    int n_swa;
    int head_dim;
    int nlayers;
} dsv41_raw_cache_t;

static void dsv41_raw_store(dsv41_raw_cache_t *c, int il, int pos, const float *k)
{
    int idx = pos % c->n_swa;
    float *dst = c->buf + ((il * c->n_swa + idx) * c->head_dim);
    memcpy(dst, k, c->head_dim * sizeof(float));
}

static const float *dsv41_raw_get(const dsv41_raw_cache_t *c, int il, int pos)
{
    int idx = pos % c->n_swa;
    return c->buf + ((il * c->n_swa + idx) * c->head_dim);
}

/* ================================================================
 * KV compressor (ds4.c compressor_decode_one / compressor_pool_decode_state,
 * deepseek41.cpp build_*_compressed_kv_from_state).
 *
 * Every `ratio` tokens, pool the accumulated (kv, score) rows into ONE
 * compressed row with a per-dimension softmax over the ratio positions, then
 * RMSNorm, then RoPE at the block's FIRST position.
 *
 * Differences from V4 that matter here and are easy to get wrong:
 *   - V4.1 uses ratio 2 (CSA) and 1 (HCA); V4 used 4 and 128.
 *   - `coff` (2 for ratio==4) exists only to carry the *previous* window's
 *     half of V4's overlap compressor. For ratio 2 and 1 it is 1, so
 *     width == head_dim and the state ring is `ratio` rows, not 2*ratio.
 *   - the compressed row is written into the SOURCE layer's store, and the
 *     index K (when this layer owns an indexer) is appended to the same row.
 * ================================================================ */
static void dsv41_comp_pool(float *out, const float *state_kv, const float *state_score,
                            int head_dim, int width, int ratio)
{
    const int coff = (ratio == 4) ? 2 : 1;
    (void)coff;
    for (int j = 0; j < head_dim; j++) {
        float max_s = -INFINITY;
        if (ratio == 4) {
            for (int r = 0; r < ratio; r++) {
                const float sp = state_score[(size_t)r * width + j];
                const float sc = state_score[(size_t)(ratio + r) * width + head_dim + j];
                if (sp > max_s) max_s = sp;
                if (sc > max_s) max_s = sc;
            }
        } else {
            for (int r = 0; r < ratio; r++) {
                const float v = state_score[(size_t)r * width + j];
                if (v > max_s) max_s = v;
            }
        }
        if (!(max_s > -INFINITY / 2)) { out[j] = 0.0f; continue; }

        float denom = 0.0f, sum = 0.0f;
        if (ratio == 4) {
            for (int r = 0; r < ratio; r++) {
                const float wp = expf(state_score[(size_t)r * width + j] - max_s);
                const float wc = expf(state_score[(size_t)(ratio + r) * width + head_dim + j] - max_s);
                denom += wp + wc;
                sum += wp * state_kv[(size_t)r * width + j];
                sum += wc * state_kv[(size_t)(ratio + r) * width + head_dim + j];
            }
        } else {
            for (int r = 0; r < ratio; r++) {
                const float w = expf(state_score[(size_t)r * width + j] - max_s);
                denom += w;
                sum += w * state_kv[(size_t)r * width + j];
            }
        }
        out[j] = denom > 0.0f ? sum / denom : 0.0f;
    }
}

/* One decode step of the compressor for layer `il`.
 *
 * Returns 1 if a compressed row was emitted (and written), 0 otherwise.
 * `cur` is the RMSNorm'd attention input. `state_kv`/`state_score` are this
 * layer's rings; `comp_row` is the destination (row_wide floats). */
static int dsv41_compressor_step(const model_t *m, const dsv41_layer_weights_t *dlw,
                                 int il, int pos, const float *cur,
                                 float *state_kv, float *state_score,
                                 float *comp_row, int comp_pos,
                                 const float *cos_t, const float *sin_t,
                                 float *scratch)
{
    const model_config_t *c = &m->config;
    const int hd    = c->head_dim;
    const int nope  = hd - c->rope_dim;
    const int rdim  = c->rope_dim;
    const int ratio = c->dsv41_compress_ratios[il];
    if (ratio <= 0) return 0;

    /* coff is 2 only for V4's ratio-4 overlap compressor. V4.1 uses ratio 2
     * (CSA) and ratio 1 (HCA), both coff == 1, so width == head_dim and the
     * state ring holds exactly `ratio` rows. */
    const int coff  = (ratio == 4) ? 2 : 1;
    const int width = coff * hd;
    const int pos_mod = pos % ratio;
    const int row     = (ratio == 4) ? ratio + pos_mod : pos_mod;
    const int should  = ((pos + 1) % ratio) == 0;

    float *kv_cur = scratch;
    float *sc_cur = scratch + width;

    matmul(kv_cur, cur, dlw->attn_compressor_kv, c->n_embd, width,
           dlw->type_attn_compressor_kv);
    if (ratio > 1 && dlw->attn_compressor_gate) {
        matmul(sc_cur, cur, dlw->attn_compressor_gate, c->n_embd, width,
               dlw->type_attn_compressor_gate);
    } else {
        /* ratio == 1 has no gate tensor. The reference fills the score block
         * with zeros (ggml_fill(state_kv-shaped, 0.0f)), i.e. a uniform
         * softmax, so a single-position pool averages trivially. */
        memset(sc_cur, 0, (size_t)width * sizeof(float));
    }
    /* NOTE: no APE. attn_compressor_ape exists only for V4 (ratio 4); V4.1
     * does not create the tensor at all (deepseek41.cpp load_arch_tensors),
     * so adding a positional bias here would be wrong. */

    memcpy(state_kv    + (size_t)row * width, kv_cur, (size_t)width * sizeof(float));
    memcpy(state_score + (size_t)row * width, sc_cur, (size_t)width * sizeof(float));
    dsv41_tap_f("comp_state_kv", il, pos, kv_cur, hd);
    dsv41_tap_f("comp_state_score", il, pos, sc_cur, hd);
    if (!should) return 0;

    /* Pool -> RMSNorm -> latent; the index K is derived from the ROPE-FREE
     * latent (deepseek41.cpp:481-486), so it must be computed before the
     * rope below touches comp_row. */
    float *pooled = scratch + 2 * width;
    dsv41_comp_pool(pooled, state_kv, state_score, hd, width, ratio);
    dsv41_tap_f("comp_pooled", il, pos, pooled, hd);

    double ss = 0.0;
    for (int i = 0; i < hd; i++) ss += (double)pooled[i] * (double)pooled[i];
    const float rms = 1.0f / (float)sqrt(ss / (double)hd + (double)c->rms_norm_eps);
    for (int i = 0; i < hd; i++)
        comp_row[i] = pooled[i] * rms * ((const float *)dlw->attn_compressor_norm)[i];
    /* The reference's comp_latent is the normed latent BEFORE rope
     * (deepseek41.cpp:480 cb(comp,"comp_latent") precedes the rope at :487). */
    dsv41_tap_f("comp_latent", il, pos, comp_row, hd);

    if ((c->dsv41_topk_src[il] == il) && dlw->idx_attn_k) {
        float *ik = scratch + 2 * width + hd;      /* [idx_dim] */
        matmul(ik, comp_row, dlw->idx_attn_k, hd, c->dsv41_idx_dim, dlw->type_idx_attn_k);
        rmsnorm_weighted(ik, (const float *)dlw->idx_k_norm, c->dsv41_idx_dim, c->rms_norm_eps);
        /* the indexer rotates only its own tail, at comp_pos like the latent */
        dsv41_rope_tail(ik, 1, c->dsv41_idx_dim,
                        c->dsv41_idx_dim - rdim, rdim, comp_pos, cos_t, sin_t, 0);
        memcpy(comp_row + hd, ik, (size_t)c->dsv41_idx_dim * sizeof(float));
        dsv41_tap_f("indexer_ik", il, pos, ik, c->dsv41_idx_dim);
    }

    dsv41_rope_tail(comp_row, 1, hd, nope, rdim, comp_pos, cos_t, sin_t, 0);

    if (ratio == 4) {                    /* V4-only overlap window shift */
        for (int r = 0; r < ratio; r++) {
            memcpy(state_kv    + (size_t)r * width, state_kv    + (size_t)(ratio + r) * width,
                   (size_t)width * sizeof(float));
            memcpy(state_score + (size_t)r * width, state_score + (size_t)(ratio + r) * width,
                   (size_t)width * sizeof(float));
        }
        for (int r = 0; r < ratio; r++) {
            memcpy(state_kv    + (size_t)(ratio + r) * width, state_kv    + (size_t)r * width,
                   (size_t)width * sizeof(float));
            memcpy(state_score + (size_t)(ratio + r) * width, state_score + (size_t)r * width,
                   (size_t)width * sizeof(float));
        }
    }
    return 1;
}

/* ================================================================
 * Lightning indexer (deepseek41.cpp build_lid_top_k, non-fused branch).
 *
 * Only layers that are their own index source (dsv41_topk_src[il] == il) own
 * the projections; every compressed layer in between reuses the most recent
 * source's decision, which here means "the mask is recomputed by the source
 * layer and stored", so this returns the mask for the source layer only.
 *
 * For the current token:
 *   iq[h]  = indexer_attn_q_b @ qr            [nh_idx][idx_dim]
 *   iq[h]  = rope_tail(iq[h], offset=idx_dim-rope_dim)
 *   iw[h]  = (indexer_proj @ cur)[h] / sqrt(idx_dim * nh_idx)
 *   score[r] = sum_h max(0, iq[h] . idxK[r][h]) * iw[h]     (+ mask)
 *   keep the top `indexer_top_k` rows.
 *
 * Returns NULL when every row is visible (n_comp <= top_k), so the common
 * short-context case costs nothing.
 * ================================================================ */
#define DSV41_IDX_QT_MAX 32768   /* floats: nh_idx * idx_dim of the fast path */
/* Row-block size for the parallel indexer score sweep (decode). 64 rows
 * x 2.5 KB/row = 160 KB of key stream per task -- enough to amortise the
 * dispatch, small enough that 24 threads stay busy down to n_comp ~1500
 * (below that the sweep is serial, as it always was). */
#define DSV41_IDX_ROWS_BLK 64
/* PICOLM_DSV41_IDX_PAR=0 restores the fully serial sweep (bit-identical
 * output either way -- the split only partitions rows, never reorders
 * the per-row arithmetic). */
static int dsv41_idx_par(void)   {static int c=-1;if(c<0)c=getenv("PICOLM_DSV41_IDX_PAR")?atoi(getenv("PICOLM_DSV41_IDX_PAR")):1;return c;}

#if defined(PICOLM_AVX512)
/* NV = nh_idx / 16 zmm registers of per-head accumulators per row. */
static inline PICOLM_ALWAYS_INLINE void dsv41_idx_rows(
    const int NV, const int R, const float *qT, const float *iw,
    const float *comp_row, int row_wide, int hd, int idx_dim, int r0,
    float *scores)
{
    const int nh = NV * 16;
    __m512 acc[4][4];
    const float *ik[4];
    for (int j = 0; j < R; j++) {
        ik[j] = comp_row + (size_t)(r0 + j) * row_wide + hd;
        for (int v = 0; v < NV; v++) acc[j][v] = _mm512_setzero_ps();
    }
    for (int d = 0; d < idx_dim; d++) {
        __m512 qv[4];
        for (int v = 0; v < NV; v++) qv[v] = _mm512_loadu_ps(qT + (size_t)d * nh + v * 16);
        for (int j = 0; j < R; j++) {
            const __m512 kb = _mm512_set1_ps(ik[j][d]);
            /* mul, then add: two roundings, exactly like the scalar `dot += a*b`
             * (NOT an fmadd). */
            for (int v = 0; v < NV; v++)
                acc[j][v] = _mm512_add_ps(acc[j][v], _mm512_mul_ps(qv[v], kb));
        }
    }
    for (int j = 0; j < R; j++) {
        float dots[64];
        for (int v = 0; v < NV; v++) _mm512_storeu_ps(dots + v * 16, acc[j][v]);
        float tot = 0.0f;
        for (int h = 0; h < nh; h++)
            if (dots[h] > 0.0f) tot += dots[h] * iw[h];
        scores[r0 + j] = tot;
    }
}

static void dsv41_idx_scores_avx512(int NV, const float *qT, const float *iw,
    const float *comp_row, int row_wide, int hd, int idx_dim, int n_comp,
    float *scores)
{
    int r = 0;
    if (NV == 1) {
        for (; r + 3 < n_comp; r += 4) dsv41_idx_rows(1, 4, qT, iw, comp_row, row_wide, hd, idx_dim, r, scores);
        for (; r < n_comp; r++)        dsv41_idx_rows(1, 1, qT, iw, comp_row, row_wide, hd, idx_dim, r, scores);
    } else if (NV == 2) {
        for (; r + 3 < n_comp; r += 4) dsv41_idx_rows(2, 4, qT, iw, comp_row, row_wide, hd, idx_dim, r, scores);
        for (; r < n_comp; r++)        dsv41_idx_rows(2, 1, qT, iw, comp_row, row_wide, hd, idx_dim, r, scores);
    } else {
        for (; r + 1 < n_comp; r += 2) dsv41_idx_rows(4, 2, qT, iw, comp_row, row_wide, hd, idx_dim, r, scores);
        for (; r < n_comp; r++)        dsv41_idx_rows(4, 1, qT, iw, comp_row, row_wide, hd, idx_dim, r, scores);
    }
}

/* ---- Parallel row sweep ----
 * The indexer score sweep is O(n_comp) per token per indexer-owner
 * layer and was fully serial: at 8000 positions (n_comp = 4000) it is
 * the single largest growing term in the decode profile (the attention
 * score sweep itself only touches the ~topk unmasked rows). Each row's
 * score is independent and the per-row arithmetic is unchanged (same
 * dsv41_idx_rows blocks, same mul+add order), so splitting rows across
 * the pool is bit-exact vs the serial sweep. The qT transpose, the
 * top-k heap and the mask build stay serial: qT is read-only during
 * the sweep, and the heap is O(n log k) on a 4 KB working set. */
typedef struct {
    int NV, row_wide, hd, idx_dim, n_comp;
    const float *qT, *iw, *comp_row;
    float *scores;
} dsv41_idx_rows_ctx_t;

static void dsv41_idx_rows_task(int blk, void *vctx)
{
    const dsv41_idx_rows_ctx_t *X = (const dsv41_idx_rows_ctx_t *)vctx;
    /* blk indexes DSV41_IDX_ROWS_BLK-row chunks; the chunk keeps the
     * 4-row (NV<4) / 2-row (NV=4) alignment of the serial kernel by
     * rounding the block START down to the kernel's block step. */
    const int step = X->NV == 4 ? 2 : 4;
    int r0 = blk * DSV41_IDX_ROWS_BLK;
    const int r1 = r0 + DSV41_IDX_ROWS_BLK < X->n_comp ? r0 + DSV41_IDX_ROWS_BLK
                                                       : X->n_comp;
    r0 -= r0 % step;                       /* first aligned row >= 0 */
    int r = r0;
    if (X->NV == 1) {
        for (; r + 3 < r1; r += 4) dsv41_idx_rows(1, 4, X->qT, X->iw, X->comp_row, X->row_wide, X->hd, X->idx_dim, r, X->scores);
        for (; r < r1; r++)        dsv41_idx_rows(1, 1, X->qT, X->iw, X->comp_row, X->row_wide, X->hd, X->idx_dim, r, X->scores);
    } else if (X->NV == 2) {
        for (; r + 3 < r1; r += 4) dsv41_idx_rows(2, 4, X->qT, X->iw, X->comp_row, X->row_wide, X->hd, X->idx_dim, r, X->scores);
        for (; r < r1; r++)        dsv41_idx_rows(2, 1, X->qT, X->iw, X->comp_row, X->row_wide, X->hd, X->idx_dim, r, X->scores);
    } else {
        for (; r + 1 < r1; r += 2) dsv41_idx_rows(4, 2, X->qT, X->iw, X->comp_row, X->row_wide, X->hd, X->idx_dim, r, X->scores);
        for (; r < r1; r++)        dsv41_idx_rows(4, 1, X->qT, X->iw, X->comp_row, X->row_wide, X->hd, X->idx_dim, r, X->scores);
    }
}
#endif

/* Total order on (score desc, row asc) as one integer: larger key = better.
 * -0.0 is folded into +0.0 so ties compare like the reference's `>`. */
static inline uint64_t dsv41_topk_key(float sc, int r)
{
    if (sc == 0.0f) sc = 0.0f;
    uint32_t b; memcpy(&b, &sc, sizeof b);
    b = (b & 0x80000000u) ? ~b : (b | 0x80000000u);
    return ((uint64_t)b << 32) | (uint32_t)(0xFFFFFFFFu - (uint32_t)r);
}

static const unsigned char *dsv41_indexer_allowed(
    const model_t *m, const dsv41_layer_weights_t *dlw,
        int il, int pos, int n_comp, const float *comp_row, int row_wide,
        const float *qr, const float *cur,
        const float *cos_t, const float *sin_t,
        float *scratch, float *scores, int prof_decode)
{
    const model_config_t *c = &m->config;
    /* The allow-mask and the top-k heap are shared across calls under the
     * "one forward at a time" rule (the mask is consumed by the head-group
     * dispatch before the next indexer call). They used to be fixed
     * 16384-row arrays with a silent `return NULL` past that -- which
     * disabled the indexer mask entirely for ratio-1 layers once
     * n_comp crossed 16384 (ctx ~16.4k on this model): attention then
     * swept ALL compressed rows instead of the top-k, a 5x prefill
     * cliff and a semantics change. Size them from n_comp instead,
     * growing monotonically; a 1M-context model tops out at 1M bytes
     * of mask and top_k*8 bytes of heap. */
    static unsigned char *mask;
    static uint64_t *heap;
    static int mask_cap, heap_cap;

    if (c->dsv41_topk_src[il] != il) return NULL;      /* consumer layer */
    /* The index K is NOT required here: it is produced (and written into the
     * compressed row) by the KV OWNER, and an index source that is not a KV
     * owner simply reads its source's rows. In the real model that is layers
     * 24/28/32/36, which own indexer.attn_q_b + indexer.proj but not
     * indexer.attn_k (that lives on the kv sources 2/8/14/20). Requiring
     * idx_attn_k here silently disabled the mask on the 16 layers below 36. */
    if (!dlw->idx_attn_q_b || !dlw->idx_proj) return NULL;
    if (n_comp <= 0 || n_comp <= c->dsv41_idx_topk) return NULL;
    if (n_comp > mask_cap) {
        int cap = mask_cap;
        while (cap < n_comp) cap = cap ? cap * 2 : 16384;
        unsigned char *nm = (unsigned char *)realloc(mask, (size_t)cap);
        if (!nm) return NULL;
        mask = nm; mask_cap = cap;
    }
    const int k_top = c->dsv41_idx_topk < n_comp ? c->dsv41_idx_topk : n_comp;
    if (k_top > heap_cap) {
        int cap = heap_cap;
        while (cap < k_top) cap = cap ? cap * 2 : 1024;
        uint64_t *nh2 = (uint64_t *)realloc(heap, (size_t)cap * sizeof *nh2);
        if (!nh2) return NULL;
        heap = nh2; heap_cap = cap;
    }

    const double idx_t0_ = dsv41_dec_prof_on() ? dsv41_pf_now() : 0.0;
    const int nh_idx = c->dsv41_idx_nh, idx_dim = c->dsv41_idx_dim;
    const int rdim = c->rope_dim, hd = c->head_dim;

    float *iq = scratch;                            /* [nh_idx][idx_dim] */
    float *iw = scratch + (size_t)nh_idx * idx_dim;  /* [nh_idx]         */

    /* iq = indexer_attn_q_b @ qr, then tail-rope. qr already carries the
     * attn_q_a_norm gamma, which is exactly what the reference feeds here. */
    matmul(iq, qr, dlw->idx_attn_q_b, c->dsv41_q_lora, nh_idx * idx_dim,
           dlw->type_idx_attn_q_b);
    for (int h = 0; h < nh_idx; h++)
        dsv41_rope_tail(iq + (size_t)h * idx_dim, 1, idx_dim,
                        idx_dim - rdim, rdim, pos, cos_t, sin_t, 0);

    /* iw = (indexer_proj @ cur) / sqrt(idx_dim * nh_idx) */
    matmul(iw, cur, dlw->idx_proj, c->n_embd, nh_idx, dlw->type_idx_proj);
    {
        const float iws = 1.0f / (float)sqrt((double)idx_dim * (double)nh_idx);
        for (int h = 0; h < nh_idx; h++) iw[h] *= iws;
    }

    dsv41_tap_f("idx_iq", il, pos, iq, nh_idx * idx_dim);
    dsv41_tap_f("idx_iw", il, pos, iw, nh_idx);
    /* score[r] = sum_h max(0, iq[h] . idxK[r][h]) * iw[h]
     * idxK[r] is the tail of the compressed row (computed by the compressor). */
#if defined(PICOLM_AVX512)
    /* Fast path. The reference loop is, per (row, head), one sequential
     * `dot += q[d]*k[d]` chain (separate mul and add) over idx_dim, which is a
     * dependent-add chain: ~4 cycles per element, single threaded, n_comp x
     * nh_idx times per token per indexer layer. Vectorise ACROSS the heads
     * instead: one lane per head, so every head still accumulates in exactly
     * the same order with the same two roundings -> bit-identical scores.
     * The key element is a broadcast and the transposed query a plain load.
     * Four rows are in flight at once to cover the add latency. */
    if ((nh_idx == 16 || nh_idx == 32 || nh_idx == 64) &&
        (size_t)nh_idx * (size_t)idx_dim <= DSV41_IDX_QT_MAX) {
        static float qT[DSV41_IDX_QT_MAX];                /* [idx_dim][nh_idx] */
        for (int h = 0; h < nh_idx; h++)
            for (int d = 0; d < idx_dim; d++)
                qT[(size_t)d * nh_idx + h] = iq[(size_t)h * idx_dim + d];
        const int nv = nh_idx == 16 ? 1 : (nh_idx == 32 ? 2 : 4);
        /* Rows are independent and the per-row math is unchanged, so the
         * sweep partitions across the pool bit-exactly. Only worth it
         * once n_comp gives every thread a block; below the threshold the
         * serial loop avoids the dispatch cost. */
        const int nblk = dsv41_idx_par()
            ? (n_comp + DSV41_IDX_ROWS_BLK - 1) / DSV41_IDX_ROWS_BLK : 1;
        if (nblk >= 4) {
            dsv41_idx_rows_ctx_t X = { nv, row_wide, hd, idx_dim, n_comp,
                                       qT, iw, comp_row, scores };
            tensor_parallel_for(nblk, dsv41_idx_rows_task, &X);
        } else if (nv == 1)  dsv41_idx_scores_avx512(1, qT, iw, comp_row, row_wide, hd, idx_dim, n_comp, scores);
        else if (nv == 2)    dsv41_idx_scores_avx512(2, qT, iw, comp_row, row_wide, hd, idx_dim, n_comp, scores);
        else                 dsv41_idx_scores_avx512(4, qT, iw, comp_row, row_wide, hd, idx_dim, n_comp, scores);
    } else
#endif
    for (int r = 0; r < n_comp; r++) {
        /* ONE index key per compressed row, shared by every indexer head.
         *
         * deepseek41.cpp views the key as
         *   ggml_view_4d(comp_all, n_idx_embd, 1, n_comp, n_stream, ..., offset
         *                = row_size(n_embd_head))
         * i.e. [n_idx_embd, 1, n_comp] -- width n_idx_embd, four-dim "head" of
         * 1 -- and then mul_mat() against iq viewed as [n_idx_embd, n_idx_head,
         * tokens]. So each head's query is a [n_idx_embd] vector that is dotted
         * against the SAME key; the key is NOT sliced per head. Advancing the
         * key pointer by h*n_idx_embd instead reads the next row's latency,
         * which produces plausible, well-scaled, wrong scores -- the head-1 dot
         * then has nothing to do with head 1 at all. */
        const float *ik = comp_row + (size_t)r * row_wide + hd;
        float tot = 0.0f;
        for (int h = 0; h < nh_idx; h++) {
            const float *qh = iq + (size_t)h * idx_dim;
            float dot = 0.0f;
            for (int d = 0; d < idx_dim; d++) dot += qh[d] * ik[d];
            if (dot > 0.0f) tot += dot * iw[h];
        }
        scores[r] = tot;
    }
    dsv41_tap_f("idx_score", il, pos, scores, n_comp);
    if (dsv41_tap("idx_k_rows", il)) {
        static float kr_dump[64 * 1024];
        const size_t need = (size_t)n_comp * (size_t)idx_dim;   /* one key per row */
        if (need <= sizeof(kr_dump) / sizeof(float)) {
            for (int r = 0; r < n_comp; r++)
                memcpy(kr_dump + (size_t)r * idx_dim,
                       comp_row + (size_t)r * row_wide + hd,
                       (size_t)idx_dim * sizeof(float));
            dsv41_tap_f("idx_k_rows", il, pos, kr_dump, (int)need);
        }
    }

    /* Top-k over the visible rows, EXACTLY k of them.
     *
     * A binary search on the score threshold looks equivalent and is not: with
     * many equal scores (this indexer produces a lot of exact zeros, see
     * idx_score above) `count(scores >= mid) >= k` can be satisfied by the
     * midpoint of the whole range, so the "threshold" collapses to min(scores)
     * and EVERY row is kept -- i.e. no mask at all, silently. That is the
     * failure mode observed: topk_kept = n_comp for every token. Selection is
     * done directly instead, ties broken by the lower row index, which keeps it
     * deterministic and matches ggml_top_k's behaviour on equal keys. */
    memset(mask, 0, (size_t)n_comp);
    {
        /* Exactly the k best rows by (score desc, row asc): a size-k min-heap
         * over a total-order key instead of k full passes over n_comp
         * (O(n log k) vs O(k n)). The order is total, so the selected set is
         * identical to the repeated-argmax it replaces. */
        const int k = k_top;
        int hn = 0;
        for (int r = 0; r < n_comp; r++) {
            const uint64_t key = dsv41_topk_key(scores[r], r);
            if (hn < k) {                                   /* sift up */
                int i = hn++;
                while (i > 0) {
                    int par = (i - 1) >> 1;
                    if (heap[par] <= key) break;
                    heap[i] = heap[par]; i = par;
                }
                heap[i] = key;
            } else if (key > heap[0]) {                     /* replace root */
                int i = 0;
                for (;;) {
                    int ch = 2 * i + 1;
                    if (ch >= hn) break;
                    if (ch + 1 < hn && heap[ch + 1] < heap[ch]) ch++;
                    if (heap[ch] >= key) break;
                    heap[i] = heap[ch]; i = ch;
                }
                heap[i] = key;
            }
        }
        for (int i = 0; i < hn; i++)
            mask[0xFFFFFFFFu - (uint32_t)(heap[i] & 0xFFFFFFFFu)] = 1;
    }
    if (prof_decode)      g_dec_prof.idx += dsv41_pf_now() - idx_t0_;
    return mask;
}

/* ---- Attention (raw sliding window + compressed rows + sinks) ---- */
/* comp_row: this layer's compressed store, or NULL for a pure raw layer.
 * n_comp visible rows and (optionally) a per-row allow mask from the indexer.
 * row_wide is the compressed row stride (head_dim [+ idx_dim]). */
/* ================================================================
 * Attention scoring/softmax for ONE query position.
 *
 * Factored out of dsv41_attn_decode() so the batched prefill can reuse it
 * verbatim: the projections batch (they are GEMMs over the token axis) but the
 * scoring cannot, because every query sees a different key set -- its own
 * causal prefix, clipped to the 128-token sliding window, plus the compressed
 * rows its own indexer mask allows. Reusing this function rather than
 * re-deriving it is the only way the batched path can be trusted to produce
 * the same attention as the verified per-token one.
 *
 *   q        [nh][hd]  tail-roped queries for this position
 *   qr       [ql]      LoRA bottleneck (the indexer reads it)
 *   cur      [D]       normed attention input (the indexer reads it too)
 *   head_out [nh][hd]  output, PRE de-rope
 * Returns the indexer mask (or NULL when every row is visible).
 * ================================================================ */
/* ---- attention: one head (the body of the per-head loop) ---- */
/* ---- indexer selection shared with consumer layers -------------------------
 * Only the layers listed in indexer.source_layers own indexer projections; every
 * layer in between is a CONSUMER that is meant to reuse the most recent
 * source's top-k decision (see the block comment above the indexer). The
 * source publishes the rows it kept here and consumers rebuild their mask from
 * it, so ALL compressed layers attend to at most topk rows. Without this the
 * 32 consumer layers of the real model attended to every compressed row, i.e.
 * attention cost (prefill AND decode) grew linearly with context.
 *   meta[0] = number of kept rows, or -1 = every row visible (no mask)
 *   meta[1] = owner layer that published it (-1 = nothing yet)
 *   meta[2] = n_comp the selection was made for                              */
typedef struct { int *rows; int *meta; int cap; } dsv41_sel_t;
#define DSV41_SEL_CAP_MAX 4096
static int dsv41_sel_cap(const model_config_t *c)
{
    int k = c->dsv41_idx_topk;
    return k < DSV41_SEL_CAP_MAX ? k : DSV41_SEL_CAP_MAX;
}
/* Arena ints for nt tokens' selections: [3 meta | cap rows] each. Needs the
 * struct's cap helper above; sizer and binder both come through here. */
static size_t dsv41_pf_sel_ints(const model_config_t *c, int nt)
{
    if (c->dsv41_idx_nh <= 0 || c->dsv41_idx_topk <= 0) return 0;
    return (size_t)nt * (size_t)(3 + dsv41_sel_cap(c));
}
static int dsv41_idx_noshare(void)
{ static int c = -1; if (c < 0) c = getenv("PICOLM_DSV41_IDX_NOSHARE") ? 1 : 0; return c; }

typedef struct {
    int nh, hd, ws, pos, base, il, n_comp, row_wide;
    const float *q, *sinks, *comp_row;
    float kq_scale;
    float *head_out, *scores, *soft_mass;
    int scores_stride;
    const dsv41_raw_cache_t *cache;
    const unsigned char *comp_allowed;
    /* Sparse form of comp_allowed: the indexer's selected rows,
     * ascending. When non-NULL the comp sweeps iterate this list
     * instead of scanning all n_comp mask bytes per head group per
     * pass -- at ctx 20k that is 512 visits instead of 20k mask tests
     * plus 20k -INFINITY stores per head, per pass. Rows are ascending,
     * so the visit order (and therefore the fp sums) is identical to
     * the dense sweep. */
    const int *allow_rows;
    int allow_n;
} dsv41_attn_head_ctx_t;

/* ---- Single-pass blocked attention (PICOLM_DSV41_ATTN_1P, default on) -----
 * The two-pass sweep (scores + max, then weighted sum) reads every key row
 * twice, and at long context the compressed rows (2 KB each, up to
 * ctx/ratio of them) no longer fit L2 between the passes -- each pass
 * re-streams them from L3. Streaming the rows ONCE in sub-blocks with an
 * online softmax (running max + rescale, the glm5 split-KV c0a0f81 trade)
 * halves that traffic and keeps each block L1-resident for both the dot
 * and the axpy. Same math up to summation order: outputs match the
 * two-pass path to ~1e-6 relative.
 *
 * The sink keeps its reference semantics: the running max starts at the
 * sink logit, the running sum at 1 (the sink's weight, exp(sink-sink)),
 * the accumulator at 0 (the sink's value is 0).
 *
 * DSV41_ATTN_SB rows per block: hd=512 floats = 2 KB per row, so 32 rows
 * are 64 KB -- L2 is 1 MB per core on this class of machine, and the block
 * competes with the 4 head queries (8 KB) and the accumulators. */
#define DSV41_ATTN_SB 32
static int dsv41_attn_1p(void)
{
    static int v = -1;
    if (v < 0) {
        const char *e = getenv("PICOLM_DSV41_ATTN_1P");
        /* 0 = two-pass (reference, default); 1 = single-pass blocked;
         * 2 = single-pass with SB=1 (block size 1: per-row max fold, the
         *     strictest online-softmax ordering, for A/B debugging).
         *
         * Off by default: mathematically identical to the two-pass (F32
         * oracle agrees to 1e-7 abs, within the c0a0f81 GLM5 ~1e-5
         * summation-order standard), but on IQ1_M the ~1e-7 attention
         * perturbation flips borderline MoE router experts and generation
         * drifts token-for-token. Worth ~9% of the prefill attn bucket
         * (~2% end to end); enable explicitly when wanted. */
        v = e ? (e[0] == '0' ? 0 : e[0] == '2' ? 2 : 1) : 0;
    }
    if (v == 2) return 1;   /* same code path, SB forced to 1 below */
    return v;
}
static int dsv41_attn_sb(void)
{
    /* Called twice per row block inside the sweep loops: resolve the env
     * once instead of a getenv() scan each time. Same result as before. */
    static int cached = 0;
    if (!cached) {
        int sb = DSV41_ATTN_SB;
        const char *e = getenv("PICOLM_DSV41_ATTN_SB");
        if (e) {
            const int t = atoi(e);
            if (t >= 1 && t <= 4096) sb = t;
        }
        cached = dsv41_attn_1p() == 2 ? 1 : sb;
    }
    return cached;
}

/* PICOLM_DSV41_HB=1: dispatch all heads through the per-head task
 * (64-way parallel) instead of the 4-head group task (16-way). See the
 * dispatch note in dsv41_attn_scores_one. */
static int dsv41_attn_hb1(void)
{
    /* Default: 64-way per-head dispatch. Measured on 24 cores (Xeon
     * Silver 4214 x2): prefill attn bucket -17% vs the 4-head group
     * task, decode unchanged. The 4x key-load sharing of the group
     * path loses to the 4x parallelism (64 tasks vs 16 on 24 cores)
     * for latency hiding on the scattered comp-row gathers.
     * PICOLM_DSV41_HB=4 restores the group-task path. Bit-exact:
     * per-head row order is unchanged. */
    const char *e = getenv("PICOLM_DSV41_HB");
    return !(e && atoi(e) == 4);
}

/* ---- 4-head blocked attention -------------------------------------------
 * The KV is MQA: every head dots the SAME key rows. vec_dot_f32_f32 is one
 * dependent FMA chain (4-cycle latency -> ~1/8 of FMA peak) and re-reads each
 * key row once per head. Processing 4 heads per key load gives four
 * independent chains and a quarter of the key traffic. Each head still runs
 * exactly vec_dot_f32_f32's arithmetic (one accumulator, same order, same
 * reduction, same tail), and the axpy is the same per-element fmadd, so the
 * result is BIT-IDENTICAL to the per-head path. Non-AVX-512 builds use the
 * per-head kernels through the same group code. */
#define DSV41_HB 4
static void dsv41_dot4(const float *k, const float *const *q, int n, float *out);
static void dsv41_axpy4(float *const *acc, const float *v, const float *a, int n);

/* ---- single-pass blocked sweep over one row source -----------------------
 * One pass over rows [r0, r1) of the raw window or the compressed store,
 * blocked in DSV41_ATTN_SB-row chunks: score the block into sc[], fold its
 * max into the running per-head max, rescale the accumulators and the
 * running sums if the max moved, then weight-and-accumulate the SAME block
 * while it is still in L1. Rows are read once instead of twice -- see the
 * PICOLM_DSV41_ATTN_1P note above.
 *
 * Row source: is_raw=0 -> comp_row + r*row_wide, scores[base + r], masked by
 * `mask` (indexer comp_allowed; a masked row scores -INF and contributes
 * nothing, exactly as the two-pass path). is_raw=1 -> ring slot ws+r,
 * scores[r]; `mask` ignored. `base` must be the caller's scores offset for
 * comp rows (pos - ws + 1) and the raw sweep must run with r0=0, r1=n_raw.
 *
 * `wsum` accumulates sum(exp(s - m)) in the CURRENT scale; on a max update
 * it is rescaled by exp(m_old - m_new) exactly like the accumulator, so at
 * the end it equals sum(exp(s - m_final)) as the two-pass path reports.
 * Masked rows contribute 0 to both.
 *
 * `sc` may be NULL: the two-pass path needed the score buffer because pass 2
 * re-read it; the single pass consumes each score immediately. It is still
 * written when present so the taps keep working. */
static void dsv41_attn_rows_1p(const dsv41_attn_head_ctx_t *X,
                               const int hb, float **sc4, const float **qh4,
                               float **ho4, float *max_s, double *denom,
                               double *wsum,
                               const int r0, const int r1,
                               const int is_raw, const unsigned char *mask)
{
    const int hd = X->hd;
    const float kq_scale = X->kq_scale;
    const int base = X->base;
    const float *comp_row = X->comp_row;
    const int row_wide = X->row_wide;
    const dsv41_raw_cache_t *cache = X->cache;
    const int il = X->il, ws = X->ws;
    float d4[DSV41_HB];
    /* Sparse comp rows (indexer list mode): visit exactly the allowed
     * rows in ascending order -- the same order as the dense sweep, so
     * the fp sums are identical, minus the masked-row -INF stores.
     * Blocks are runs of CONSECUTIVE LIST entries (the rows themselves
     * may be far apart; only the dot/axpy order must match the dense
     * sweep, which the ascending list guarantees). */
    if (!is_raw && X->allow_rows) {
        const int n = X->allow_n;
        for (int i = 0; i < n; ) {
            const int re = i + dsv41_attn_sb() < n ? i + dsv41_attn_sb() : n;
            float bmax[DSV41_HB];
            for (int j = 0; j < hb; j++) bmax[j] = max_s[j];
            for (int k = i; k < re; k++) {
                const int r = X->allow_rows[k];
                const float *kt = comp_row + (size_t)r * row_wide;
                if (hb == DSV41_HB) dsv41_dot4(kt, qh4, hd, d4);
                else d4[0] = vec_dot_f32_f32(kt, qh4[0], hd);
                for (int j = 0; j < hb; j++) {
                    const float sc_ = d4[j] * kq_scale;
                    sc4[j][base + r] = sc_;
                    if (sc_ > bmax[j]) bmax[j] = sc_;
                }
            }
            for (int j = 0; j < hb; j++) {
                if (bmax[j] > max_s[j]) {
                    const float alpha = expf(max_s[j] - bmax[j]);
                    vec_scale_f32(ho4[j], alpha, hd);
                    denom[j] *= alpha;
                    wsum[j]  *= alpha;
                    max_s[j] = bmax[j];
                }
            }
            for (int k = i; k < re; k++) {
                const int r = X->allow_rows[k];
                const float *kt = comp_row + (size_t)r * row_wide;
                float w[DSV41_HB];
                for (int j = 0; j < hb; j++) {
                    const float s = sc4[j][base + r];
                    w[j] = expf(s - max_s[j]);
                    denom[j] += (double)w[j];
                    wsum[j]  += (double)w[j];
                }
                dsv41_axpy4(ho4, kt, w, hd);
            }
            i = re;
        }
        return;
    }

    for (int r = r0; r < r1; ) {
        const int re = r + dsv41_attn_sb() < r1 ? r + dsv41_attn_sb() : r1;
        /* pass A over the block: scores + block max */
        float bmax[DSV41_HB];
        for (int j = 0; j < hb; j++) bmax[j] = max_s[j];
        for (int i = r; i < re; i++) {
            const int masked = (!is_raw && mask && !mask[i]);
            if (masked) {
                for (int j = 0; j < hb; j++)
                    sc4[j][is_raw ? i : base + i] = -INFINITY;
                continue;
            }
            const float *kt = is_raw ? dsv41_raw_get(cache, il, ws + i)
                                     : comp_row + (size_t)i * row_wide;
            if (hb == DSV41_HB) dsv41_dot4(kt, qh4, hd, d4);
            else d4[0] = vec_dot_f32_f32(kt, qh4[0], hd);
            for (int j = 0; j < hb; j++) {
                const float sc_ = d4[j] * kq_scale;
                sc4[j][is_raw ? i : base + i] = sc_;
                if (sc_ > bmax[j]) bmax[j] = sc_;
            }
        }
        /* fold the block max; rescale accumulators + running sums */
        for (int j = 0; j < hb; j++) {
            if (bmax[j] > max_s[j]) {
                const float alpha = expf(max_s[j] - bmax[j]);
                vec_scale_f32(ho4[j], alpha, hd);
                denom[j] *= alpha;
                wsum[j]  *= alpha;
                max_s[j] = bmax[j];
            }
        }
        /* pass B over the same block: exp + weighted accumulate */
        for (int i = r; i < re; i++) {
            if (!is_raw && mask && !mask[i]) continue;
            const float *kt = is_raw ? dsv41_raw_get(cache, il, ws + i)
                                     : comp_row + (size_t)i * row_wide;
            float w[DSV41_HB];
            for (int j = 0; j < hb; j++) {
                const float s = sc4[j][is_raw ? i : base + i];
                w[j] = expf(s - max_s[j]);
                denom[j] += (double)w[j];
                wsum[j]  += (double)w[j];
            }
            dsv41_axpy4(ho4, kt, w, hd);
        }
        r = re;
    }
}

static void dsv41_attn_head_task(int h, void *vctx)
{
    const dsv41_attn_head_ctx_t *X = (const dsv41_attn_head_ctx_t *)vctx;
    const int hd = X->hd, ws = X->ws, pos = X->pos, base = X->base;
    float *scores = X->scores + (size_t)h * X->scores_stride;
    {
        const float *qh = X->q + (size_t)h * hd;
        float *ho = X->head_out + (size_t)h * hd;
        const float sink = X->sinks[h];
        const int n_comp = X->n_comp, row_wide = X->row_wide;
        const float *comp_row = X->comp_row;
        const unsigned char *comp_allowed = X->comp_allowed;

        if (dsv41_attn_1p()) {
            /* Single-pass blocked sweep: rows read once (see ATTN_1P note). */
            const float *qh1 = X->q + (size_t)h * hd;
            float *ho1 = X->head_out + (size_t)h * hd;
            float *sc1 = scores;
            float max_s = sink;
            double denom = 1.0, wsum_raw = 0.0, wsum_comp = 0.0;
            memset(ho1, 0, (size_t)hd * sizeof(float));
            {
                float *sc4[1] = { sc1 };
                const float *qh4[1] = { qh1 };
                float *ho4[1] = { ho1 };
                float ms[1] = { sink };
                double dn[1] = { 1.0 }, ws_[1] = { 0.0 };
                const int n_raw = pos - ws + 1;
                dsv41_attn_rows_1p(X, 1, sc4, qh4, ho4, ms, dn, ws_,
                                   0, n_raw, 1, NULL);
                wsum_raw = ws_[0];
                dsv41_attn_rows_1p(X, 1, sc4, qh4, ho4, ms, dn, ws_,
                                   0, n_comp, 0, comp_allowed);
                wsum_comp = ws_[0];
                max_s = ms[0]; denom = dn[0];
            }
            const float inv = denom > 0.0 ? (float)(1.0 / denom) : 0.0f;
            vec_scale_f32(ho1, inv, hd);
            X->soft_mass[h * 4 + 0] = (float)expf(sink - max_s);
            X->soft_mass[h * 4 + 1] = (float)wsum_raw;
            X->soft_mass[h * 4 + 2] = (float)wsum_comp;
            X->soft_mass[h * 4 + 3] = (float)denom;
            return;
        }

        /* --- pass 1: max ---
         * The dot is vec_dot_f32_f32 (AVX-512/AVX/NEON), not a scalar loop:
         * head_dim is 512 here, so this dot IS the attention cost. The scalar
         * form was 60% of prefill wall time on the 748B model. */
        float max_s = sink;
        for (int t = ws; t <= pos; t++) {
            const float *kt = dsv41_raw_get(X->cache, X->il, t);
            const float sc_ = vec_dot_f32_f32(kt, qh, hd) * X->kq_scale;
            scores[t - ws] = sc_;
            if (sc_ > max_s) max_s = sc_;
        }
        if (X->allow_rows) {
            /* sparse list: only the indexer-selected rows exist; the
             * -INF stores for masked rows are skipped entirely (pass 2
             * walks the same list and never reads them) */
            const int n = X->allow_n;
            for (int k = 0; k < n; k++) {
                const int r = X->allow_rows[k];
                const float *kr = comp_row + (size_t)r * row_wide;
                const float sc_ = vec_dot_f32_f32(kr, qh, hd) * X->kq_scale;
                scores[base + r] = sc_;
                if (sc_ > max_s) max_s = sc_;
            }
        } else
        for (int r = 0; r < n_comp; r++) {
            if (comp_allowed && !comp_allowed[r]) { scores[base + r] = -INFINITY; continue; }
            const float *kr = comp_row + (size_t)r * row_wide;
            const float sc_ = vec_dot_f32_f32(kr, qh, hd) * X->kq_scale;
            scores[base + r] = sc_;
            if (sc_ > max_s) max_s = sc_;
        }

        /* --- pass 2: weighted sum (sink contributes value 0) ---
         * vec_axpy_f32 so the accumulation vectorises; a scalar `ho[d] += w*kt[d]`
         * loop over 512 floats per (head, key) was the other half of the cost. */
        memset(ho, 0, (size_t)hd * sizeof(float));
        const float wsink = expf(sink - max_s);
        double denom = (double)wsink;
        double wsum_raw = 0.0, wsum_comp = 0.0;
        for (int t = ws; t <= pos; t++) {
            const float w = expf(scores[t - ws] - max_s);
            const float *kt = dsv41_raw_get(X->cache, X->il, t);
            denom += (double)w;
            wsum_raw += (double)w;
            vec_axpy_f32(ho, kt, w, hd);
        }
        if (X->allow_rows) {
            const int n = X->allow_n;
            for (int k = 0; k < n; k++) {
                const int r = X->allow_rows[k];
                const float w = expf(scores[base + r] - max_s);
                const float *kr = comp_row + (size_t)r * row_wide;
                denom += (double)w;
                wsum_comp += (double)w;
                vec_axpy_f32(ho, kr, w, hd);
            }
        } else
        for (int r = 0; r < n_comp; r++) {
            if (scores[base + r] == -INFINITY) continue;
            const float w = expf(scores[base + r] - max_s);
            const float *kr = comp_row + (size_t)r * row_wide;
            denom += (double)w;
            wsum_comp += (double)w;
            vec_axpy_f32(ho, kr, w, hd);
        }
        const float inv = denom > 0.0 ? (float)(1.0 / denom) : 0.0f;
        vec_scale_f32(ho, inv, hd);

        /* softmax diagnostics: one row per head, [sink, raw, comp, denom] */
        X->soft_mass[h * 4 + 0] = wsink;
        X->soft_mass[h * 4 + 1] = (float)wsum_raw;
        X->soft_mass[h * 4 + 2] = (float)wsum_comp;
        X->soft_mass[h * 4 + 3] = (float)denom;
    }
    
}

static void dsv41_dot4(const float *k, const float *const *q, int n, float *out)
{
#if defined(PICOLM_AVX512)
    /* Split-K x2 on the row dimension: 8 independent FMA chains instead of
     * 4. With one accumulator per head the loop is a 4-deep dependent chain
     * set (4-cycle FMA latency): 4 chains issue one FMA/cycle = 50% of the
     * two-FMA ports. A second pair of accumulators over the upper half of
     * the row keeps both ports fed (~2x on the dot). The summation order
     * changes (lo+hi halves summed last), which shifts results by ~1e-7
     * relative -- the same class as the PICOLM_DSV41_ATTN_1P online
     * softmax. MEASURED NEUTRAL on Xeon Silver (122.4 vs 123.5 ms/tok
     * attn bucket at ctx 2000 -- the dots are not FMA-latency-bound), so
     * default OFF to keep the bit-exact order; PICOLM_DSV41_DOT4_SK=1
     * enables it for experiments. */
    static int sk = -1;
    if (sk < 0) {
        const char *e = getenv("PICOLM_DSV41_DOT4_SK");
        sk = (e && e[0] == '1') ? 1 : 0;
    }
    __m512 a0 = _mm512_setzero_ps(), a1 = a0, a2 = a0, a3 = a0;
    if (sk) {
        __m512 b0 = _mm512_setzero_ps(), b1 = a0, b2 = a0, b3 = a0;
        const int h = n >> 1;                       /* split point, 16-aligned */
        int i = 0;
        for (; i + 15 < h; i += 16) {
            const __m512 kv = _mm512_loadu_ps(k + i);
            a0 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[0] + i), a0);
            a1 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[1] + i), a1);
            a2 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[2] + i), a2);
            a3 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[3] + i), a3);
        }
        for (; i + 15 < n; i += 16) {
            const __m512 kv = _mm512_loadu_ps(k + i);
            b0 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[0] + i), b0);
            b1 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[1] + i), b1);
            b2 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[2] + i), b2);
            b3 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[3] + i), b3);
        }
        float s0 = _mm512_reduce_add_ps(_mm512_add_ps(a0, b0));
        float s1 = _mm512_reduce_add_ps(_mm512_add_ps(a1, b1));
        float s2 = _mm512_reduce_add_ps(_mm512_add_ps(a2, b2));
        float s3 = _mm512_reduce_add_ps(_mm512_add_ps(a3, b3));
        for (; i < n; i++) {
            s0 += k[i] * q[0][i]; s1 += k[i] * q[1][i];
            s2 += k[i] * q[2][i]; s3 += k[i] * q[3][i];
        }
        out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
        return;
    }
    {
    int i = 0;
    for (; i + 15 < n; i += 16) {
        const __m512 kv = _mm512_loadu_ps(k + i);
        a0 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[0] + i), a0);
        a1 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[1] + i), a1);
        a2 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[2] + i), a2);
        a3 = _mm512_fmadd_ps(kv, _mm512_loadu_ps(q[3] + i), a3);
    }
    float s0 = _mm512_reduce_add_ps(a0), s1 = _mm512_reduce_add_ps(a1);
    float s2 = _mm512_reduce_add_ps(a2), s3 = _mm512_reduce_add_ps(a3);
    for (; i < n; i++) {
        s0 += k[i] * q[0][i]; s1 += k[i] * q[1][i];
        s2 += k[i] * q[2][i]; s3 += k[i] * q[3][i];
    }
    out[0] = s0; out[1] = s1; out[2] = s2; out[3] = s3;
    }
#else
    for (int j = 0; j < DSV41_HB; j++) out[j] = vec_dot_f32_f32(k, q[j], n);
#endif
}

/* acc[j] += a[j] * v for the 4 heads (same per-element fmadd as vec_axpy_f32). */
static void dsv41_axpy4(float *const *acc, const float *v, const float *a, int n)
{
#if defined(PICOLM_AVX512)
    const __m512 w0 = _mm512_set1_ps(a[0]), w1 = _mm512_set1_ps(a[1]);
    const __m512 w2 = _mm512_set1_ps(a[2]), w3 = _mm512_set1_ps(a[3]);
    int i = 0;
    for (; i + 15 < n; i += 16) {
        const __m512 vv = _mm512_loadu_ps(v + i);
        _mm512_storeu_ps(acc[0] + i, _mm512_fmadd_ps(w0, vv, _mm512_loadu_ps(acc[0] + i)));
        _mm512_storeu_ps(acc[1] + i, _mm512_fmadd_ps(w1, vv, _mm512_loadu_ps(acc[1] + i)));
        _mm512_storeu_ps(acc[2] + i, _mm512_fmadd_ps(w2, vv, _mm512_loadu_ps(acc[2] + i)));
        _mm512_storeu_ps(acc[3] + i, _mm512_fmadd_ps(w3, vv, _mm512_loadu_ps(acc[3] + i)));
    }
    for (; i < n; i++) {
        acc[0][i] += a[0] * v[i]; acc[1][i] += a[1] * v[i];
        acc[2][i] += a[2] * v[i]; acc[3][i] += a[3] * v[i];
    }
#else
    for (int j = 0; j < DSV41_HB; j++) vec_axpy_f32(acc[j], v, a[j], n);
#endif
}

/* One group of DSV41_HB consecutive heads; body mirrors dsv41_attn_head_task. */
static void dsv41_attn_group_task(int g, void *vctx)
{
    const double _t0 = g_attn_task_n >= 0 ? dsv41_pf_now() : 0.0;
    const dsv41_attn_head_ctx_t *X = (const dsv41_attn_head_ctx_t *)vctx;
    const int hd = X->hd, ws = X->ws, pos = X->pos, base = X->base;
    const int n_comp = X->n_comp, row_wide = X->row_wide;
    const float *comp_row = X->comp_row;
    const unsigned char *comp_allowed = X->comp_allowed;
    const int h0 = g * DSV41_HB;
    float *sc[DSV41_HB], *ho[DSV41_HB];
    const float *qh[DSV41_HB];
    float max_s[DSV41_HB], d4[DSV41_HB], w[DSV41_HB];
    double denom[DSV41_HB], wraw[DSV41_HB], wcomp[DSV41_HB];
    float wsink[DSV41_HB];
    for (int j = 0; j < DSV41_HB; j++) {
        const int h = h0 + j;
        sc[j] = X->scores + (size_t)h * X->scores_stride;
        qh[j] = X->q + (size_t)h * hd;
        ho[j] = X->head_out + (size_t)h * hd;
        max_s[j] = X->sinks[h];
    }

    if (dsv41_attn_1p()) {
        /* Single-pass blocked sweep: each key row is read once (score +
         * weighted accumulate in the same DSV41_ATTN_SB-row block), with an
         * online max/sum rescale. See the ATTN_1P note by dsv41_attn_1p(). */
        const int n_raw = pos - ws + 1;
        for (int j = 0; j < DSV41_HB; j++) {
            memset(ho[j], 0, (size_t)hd * sizeof(float));
            denom[j] = 1.0;                  /* the sink: exp(sink - sink) */
            wraw[j] = 0.0; wcomp[j] = 0.0;
        }
        dsv41_attn_rows_1p(X, DSV41_HB, sc, (const float **)qh, ho, max_s,
                           denom, wraw, 0, n_raw, 1, NULL);
        dsv41_attn_rows_1p(X, DSV41_HB, sc, (const float **)qh, ho, max_s,
                           denom, wcomp, 0, n_comp, 0, comp_allowed);
        for (int j = 0; j < DSV41_HB; j++) {
            const int h = h0 + j;
            const float inv = denom[j] > 0.0 ? (float)(1.0 / denom[j]) : 0.0f;
            vec_scale_f32(ho[j], inv, hd);
            X->soft_mass[h * 4 + 0] = (float)expf(X->sinks[h] - max_s[j]);
            X->soft_mass[h * 4 + 1] = (float)wraw[j];
            X->soft_mass[h * 4 + 2] = (float)wcomp[j];
            X->soft_mass[h * 4 + 3] = (float)denom[j];
        }
        return;
    }

    /* pass 1: scores + max */
    for (int t = ws; t <= pos; t++) {
        const float *kt = dsv41_raw_get(X->cache, X->il, t);
        dsv41_dot4(kt, qh, hd, d4);
        for (int j = 0; j < DSV41_HB; j++) {
            const float sc_ = d4[j] * X->kq_scale;
            sc[j][t - ws] = sc_;
            if (sc_ > max_s[j]) max_s[j] = sc_;
        }
    }
    if (X->allow_rows) {
        const int n = X->allow_n;
        for (int k = 0; k < n; k++) {
            const int r = X->allow_rows[k];
            const float *kr = comp_row + (size_t)r * row_wide;
            dsv41_dot4(kr, qh, hd, d4);
            for (int j = 0; j < DSV41_HB; j++) {
                const float sc_ = d4[j] * X->kq_scale;
                sc[j][base + r] = sc_;
                if (sc_ > max_s[j]) max_s[j] = sc_;
            }
        }
    } else
    for (int r = 0; r < n_comp; r++) {
        if (comp_allowed && !comp_allowed[r]) {
            for (int j = 0; j < DSV41_HB; j++) sc[j][base + r] = -INFINITY;
            continue;
        }
        const float *kr = comp_row + (size_t)r * row_wide;
        dsv41_dot4(kr, qh, hd, d4);
        for (int j = 0; j < DSV41_HB; j++) {
            const float sc_ = d4[j] * X->kq_scale;
            sc[j][base + r] = sc_;
            if (sc_ > max_s[j]) max_s[j] = sc_;
        }
    }

    /* pass 2: weighted sum (the sink contributes value 0) */
    for (int j = 0; j < DSV41_HB; j++) {
        memset(ho[j], 0, (size_t)hd * sizeof(float));
        wsink[j] = expf(X->sinks[h0 + j] - max_s[j]);
        denom[j] = (double)wsink[j];
        wraw[j] = 0.0; wcomp[j] = 0.0;
    }
    for (int t = ws; t <= pos; t++) {
        const float *kt = dsv41_raw_get(X->cache, X->il, t);
        for (int j = 0; j < DSV41_HB; j++) {
            w[j] = expf(sc[j][t - ws] - max_s[j]);
            denom[j] += (double)w[j];
            wraw[j]  += (double)w[j];
        }
        dsv41_axpy4(ho, kt, w, hd);
    }
    if (X->allow_rows) {
        const int n = X->allow_n;
        for (int k = 0; k < n; k++) {
            const int r = X->allow_rows[k];
            const float *kr = comp_row + (size_t)r * row_wide;
            for (int j = 0; j < DSV41_HB; j++) {
                w[j] = expf(sc[j][base + r] - max_s[j]);
                denom[j] += (double)w[j];
                wcomp[j] += (double)w[j];
            }
            dsv41_axpy4(ho, kr, w, hd);
        }
    } else
    for (int r = 0; r < n_comp; r++) {
        if (comp_allowed && !comp_allowed[r]) continue;   /* == score -inf */
        const float *kr = comp_row + (size_t)r * row_wide;
        for (int j = 0; j < DSV41_HB; j++) {
            w[j] = expf(sc[j][base + r] - max_s[j]);
            denom[j] += (double)w[j];
            wcomp[j] += (double)w[j];
        }
        dsv41_axpy4(ho, kr, w, hd);
    }
    for (int j = 0; j < DSV41_HB; j++) {
        const int h = h0 + j;
        const float inv = denom[j] > 0.0 ? (float)(1.0 / denom[j]) : 0.0f;
        vec_scale_f32(ho[j], inv, hd);
        X->soft_mass[h * 4 + 0] = wsink[j];
        X->soft_mass[h * 4 + 1] = (float)wraw[j];
        X->soft_mass[h * 4 + 2] = (float)wcomp[j];
        X->soft_mass[h * 4 + 3] = (float)denom[j];
    }
    if (dsv41_dec_prof_on())
        PICOLM_ATOMIC_FETCH_ADD64(&g_attn_work_ns,
                                  (long long)((dsv41_pf_now() - _t0) * 1e9));
    PICOLM_ATOMIC_FETCH_ADD64(&g_attn_task_n, 1);
}

static const unsigned char *dsv41_attn_scores_one(
    const model_t *m, const dsv41_layer_weights_t *dlw, int il, int pos,
    const float *q, const float *qr, const float *cur,
    const dsv41_raw_cache_t *cache,
    const float *comp_row, int n_comp, int row_wide,
    float *head_out, float *indexer_scr, float *scores, int scores_stride,
    float *soft_mass, const float *cos_t, const float *sin_t,
    dsv41_sel_t *sel, int prof_decode)
{
    const model_config_t *c = &m->config;
    const int nh = c->n_heads, hd = c->head_dim;
    /* Attention over [raw window | compressed rows | sink], per head.
     *
     * Two passes (find max, then weighted sum) rather than an online softmax:
     * compressed rows can be MASKED off by the indexer, and a streaming loop
     * would have to carry the mask through every rescale. ds4.c
     * layer_attention_mixed_one has the same shape, and the sink is a virtual
     * key with value 0 (ggml soft_max: max = MAX(max, sink);
     * sum += exp(sink - max)). */
    const unsigned char *comp_allowed = NULL;
    const float *sinks = dlw->attn_sinks;
    const float kq_scale = 1.0f / (float)sqrt((double)hd);
    int ws = pos - c->dsv41_n_swa + 1;
    if (ws < 0) ws = 0;

    /* Lightning indexer: decides which compressed rows this token may see.
     * Needs `qr` (the LoRA bottleneck) and `cur`, exactly as deepseek41.cpp
     * computes iq from qr and iw from cur. The indexer block lives at a FIXED
     * offset inside comp_scratch so the sizing function and this walk cannot
     * drift (see dsv41_comp_scratch_floats). */
    float *idx_scr    = indexer_scr + dsv41_comp_scratch_head(c);
    float *idx_scores = idx_scr + (size_t)c->dsv41_idx_nh * (size_t)c->dsv41_idx_dim
                                + (size_t)c->dsv41_idx_nh;
    if (comp_row && n_comp > 0 && !comp_allowed && !dsv41_noidx()) {
        const int src = c->dsv41_topk_src[il];
        if (src == il) {
            const double _ti = g_pf_prof_depth ? dsv41_pf_now() : 0.0;
            const double _tdec = dsv41_dec_prof_on() ? dsv41_pf_now() : 0.0;
            comp_allowed = dsv41_indexer_allowed(m, dlw, il, pos, n_comp,
                            comp_row, row_wide, qr, cur, cos_t, sin_t,
                            idx_scr, idx_scores, prof_decode);
            if (g_pf_prof_depth) g_pf_prof.idx += dsv41_pf_now() - _ti;
            if (prof_decode)
                PICOLM_ATOMIC_FETCH_ADD64(&g_attn_idx_ns,
                    (long long)((dsv41_pf_now() - _tdec) * 1e9));
            if (sel && !dsv41_idx_noshare()) {           /* publish for consumers */
                int n = 0;
                if (comp_allowed) {
                    for (int r = 0; r < n_comp; r++)
                        if (comp_allowed[r]) {
                            if (n >= sel->cap) { n = -1; break; }
                            sel->rows[n++] = r;
                        }
                } else n = -1;
                sel->meta[0] = n; sel->meta[1] = il; sel->meta[2] = n_comp;
            }
        } else if (sel && !dsv41_idx_noshare() && src >= 0 &&
                   sel->meta[1] == src && sel->meta[2] == n_comp &&
                   sel->meta[0] >= 0) {
            /* consumer: reuse the owner's rows. Grown on demand: a fixed
             * 16384-row mask silently ran UNMASKED (all n_comp rows)
             * past ctx ~16.4k on ratio-1 layers -- the 5x cliff. */
            static unsigned char *cmask;
            static int cmask_cap;
            if (n_comp > cmask_cap) {
                int cap = cmask_cap;
                while (cap < n_comp) cap = cap ? cap * 2 : 16384;
                unsigned char *ncm = (unsigned char *)realloc(cmask, (size_t)cap);
                if (!ncm) { cmask_cap = 0; comp_allowed = NULL; }
                else { cmask = ncm; cmask_cap = cap; }
            }
            if (n_comp <= cmask_cap) {
                memset(cmask, 0, (size_t)n_comp);
                for (int i = 0; i < sel->meta[0]; i++) cmask[sel->rows[i]] = 1;
                comp_allowed = cmask;
            }
        }
    }

    /* Sparse allowed-row list: the publish/reuse handshake above leaves
     * sel->rows holding THIS layer's ascending allowed rows whenever the
     * mask is fresh (owner just built it, or consumer rebuilt it from the
     * owner's list). meta[0] < 0 (publish overflow, noshare, no indexer)
     * falls back to the dense mask / all-rows sweep. */
    const int *allow_rows = NULL;
    int allow_n = 0;
    if (comp_allowed && sel && !dsv41_idx_noshare() &&
        sel->meta[0] > 0 && sel->meta[2] == n_comp) {
        /* The publish (owner) and rebuild (consumer) branches above both
         * leave meta[]/rows[] describing exactly the mask in comp_allowed
         * for this layer's n_comp; anything else (noshare, overflow,
         * indexer off) leaves them stale, and comp_allowed is NULL there
         * or the mask was built fresh with rows unavailable. */
        allow_rows = sel->rows;
        allow_n = sel->meta[0];
    }

    const int base = pos - ws + 1;
    /* Heads are independent: each has its own query, its own slice of `scores`
     * and its own output row. Split them across the pool. `scores` must
     * therefore hold nh * (n_swa + n_comp + 2) floats, not one row -- a shared
     * row would make the heads race (see dsv41_attn_head_ctx). */
    dsv41_attn_head_ctx_t hc;
    hc.nh = nh; hc.hd = hd; hc.ws = ws; hc.pos = pos; hc.base = base;
    hc.q = q; hc.head_out = head_out; hc.sinks = sinks; hc.kq_scale = kq_scale;
    hc.cache = cache; hc.il = il; hc.comp_row = comp_row; hc.n_comp = n_comp;
    hc.row_wide = row_wide; hc.comp_allowed = comp_allowed;
    hc.allow_rows = allow_rows; hc.allow_n = allow_n;
    hc.scores = scores; hc.scores_stride = scores_stride; hc.soft_mass = soft_mass;
    {
        /* Groups of DSV41_HB heads share each key load; leftover heads (nh not
         * a multiple of the block) take the per-head path.
         * PICOLM_DSV41_HB=1 (default) dispatches every head through the per-head task:
         * 64-way parallel instead of 16-way (24 cores -- latency hiding beats
         * key-load sharing once the rows are L2/L3 resident), bit-exact (the
         * per-head row order is unchanged). */
        const int hb1 = dsv41_attn_hb1();
        const int ng = hb1 ? 0 : nh / DSV41_HB;
        const double _dw0 = dsv41_dec_prof_on() ? dsv41_pf_now() : 0.0;
        if (hb1) tensor_parallel_for(nh, dsv41_attn_head_task, &hc);
        else {
            if (ng > 0) tensor_parallel_for(ng, dsv41_attn_group_task, &hc);
            for (int h = ng * DSV41_HB; h < nh; h++) dsv41_attn_head_task(h, &hc);
        }
        if (dsv41_dec_prof_on()) {
            PICOLM_ATOMIC_FETCH_ADD64(&g_attn_wall_ns,
                (long long)((dsv41_pf_now() - _dw0) * 1e9));
            PICOLM_ATOMIC_FETCH_ADD64(&g_attn_disp_n, 1);
        }
    }

    if (dsv41_tap("attn_mass", il))
        dsv41_tap_f("attn_mass", il, pos, soft_mass, nh * 4);
    if (dsv41_tap("attn_comp", il))
        dsv41_tap_f("attn_comp", il, pos, head_out, nh * hd);

    /* Mask scan: purely diagnostic, reports what the mask actually kept. */
    if (dsv41_mask_scan() >= 0 && n_comp > c->dsv41_idx_topk &&
        c->dsv41_topk_src[il] == il && indexer_scr &&
        (dsv41_mask_scan() == 0 || dsv41_mask_scan() == il)) {
        const float *idx_sc = idx_scores;
        fprintf(stderr, "[dsv41 mask] il=%d pos=%d nc=%d topk=%d ",
                il, pos, n_comp, c->dsv41_idx_topk);
        { float mn=INFINITY,mx=-INFINITY,sm=0;
          for (int r=0;r<n_comp;r++){ if(idx_sc[r]<mn)mn=idx_sc[r]; if(idx_sc[r]>mx)mx=idx_sc[r]; sm+=idx_sc[r]; }
          fprintf(stderr, "| idx[mn=%.4f mx=%.4f mean=%.4f] ", mn,mx,sm/n_comp); }
        for (int h = 0; h < nh && h < 4; h++)
            fprintf(stderr, "| h%d sink=%.4f raw=%.4f comp=%.4f ",
                    h, soft_mass[h*4+0], soft_mass[h*4+1], soft_mass[h*4+2]);
        int kept = 0;
        for (int r = 0; r < n_comp; r++) if (!comp_allowed || comp_allowed[r]) kept++;
        fprintf(stderr, "| topk_kept=%d/%d\n", kept, n_comp);
    }
    return comp_allowed;
}


/* Grouped output projection: wo_a per group, then wo_b. Shared by decode and
 * the batched prefill (which passes nt > 1). */
static void dsv41_grouped_out(const dsv41_layer_weights_t *dlw,
    const float *head_b, int nt, int D, int nh, int hd, int og, int ol,
    float *woa_b, float *gather_b, float *out_b)
{
    const int hpg = nh / og;
    const int ogd = hpg * hd;
    const gguf_type_t ta = dlw->type_attn_output_a;
    const size_t arow = gguf_type_row_size(ta, ogd);
    const uint8_t *abase = (const uint8_t *)dlw->attn_output_a;
    for (int g = 0; g < og; g++) {
        const void *wa = abase + (size_t)g * ol * arow;
        if (nt == 1) {
            matmul(woa_b + g*ol, head_b + (size_t)g*hpg*hd, wa, ogd, ol, ta);
        } else {
            /* Token t's group-g input is head_b[t][g*hpg*hd], not contiguous
             * across tokens, so gather into a separate block. The gather buffer
             * must not be woa_b: GEMMing into the same buffer aliases source
             * and destination.
             *
             * The batched GEMM writes [nt][ol] at gather_b (re-used as the
             * per-group output), which is then copied into the TOKEN-major
             * woa_b[t][g*ol .. (g+1)*ol). Writing group-major and passing it
             * straight to the wo_b GEMM reads the wrong columns: that is
             * exactly the bug this comment replaces -- attn_comp matched to
             * 1e-7 while attn_out was 0.00. */
            for (int t = 0; t < nt; t++)
                memcpy(gather_b + (size_t)t*ogd,
                       head_b + (size_t)t*nh*hd + (size_t)g*hpg*hd,
                       (size_t)ogd * sizeof(float));
            /* gather_b is [nt][ogd] (input); woa_b + g*ol is [nt][...]. The
             * batched GEMM needs a contiguous [nt][ol] output, so use a
             * scratch slice of woa_b sized nt*ol: index it as
             * woa_b + nt*og*ol (tail). Simplest correct thing: run the GEMM
             * into woa_b's tail, then scatter into the token-major layout. */
            float *tmp = woa_b + (size_t)nt*og*ol;   /* see dsv41_pf_floats() */
            matmul_batch(tmp, gather_b, nt, wa, ogd, ol, ta);
            for (int t = 0; t < nt; t++)
                memcpy(woa_b + ((size_t)t*og + g)*ol, tmp + (size_t)t*ol,
                       (size_t)ol * sizeof(float));
        }
    }
    const int in = og * ol;
    if (nt == 1) matmul(out_b, woa_b, dlw->attn_output_b, in, D, dlw->type_attn_output_b);
    else matmul_batch(out_b, woa_b, nt, dlw->attn_output_b, in, D,
                      dlw->type_attn_output_b);
}

static void dsv41_attn_decode(const model_t *m, const dsv41_layer_weights_t *dlw,
    const layer_weights_t *lw,
    const dsv41_raw_cache_t *cache, int il, int pos,
    const float *cur, float *out,
    float *sc, const float *cos_t, const float *sin_t,
    const float *comp_row, int comp_cap, int n_comp, int row_wide,
    float *indexer_scr, float *scores, float *soft_mass, float *woa_out)
{
    const model_config_t *c = &m->config;
    const int D = c->n_embd, nh = c->n_heads, hd = c->head_dim;
    const int nope = hd - c->rope_dim, rdim = c->rope_dim;
    const int ql = c->dsv41_q_lora, og = c->dsv41_o_groups, ol = c->dsv41_o_lora;
    const float eps = c->rms_norm_eps;

    float *qr = sc;
    float *q   = qr + ql;
    float *kv  = q + nh * hd;
    float *head_out = kv + hd;
    /* soft_mass is a separate arena region (L->attn_mass), NOT the tail of
     * head_out -- head_out is exactly nh*hd and woa_out is its own buffer. */

    /* q = rmsnorm(wq_a @ cur, attn_q_a_norm) -> wq_b.
     * NOTE the weight: build_norm(qr, layer.attn_q_a_norm, LLM_NORM_RMS) applies
     * the learned gamma. An earlier version computed only the normalisation and
     * dropped attn_q_a_norm entirely, which is silent (it just rescales the
     * bottleneck by a per-channel factor). */
    matmul(qr, cur, dlw->attn_q_a, D, ql, dlw->type_attn_q_a);
    rmsnorm_weighted(qr, dlw->attn_q_a_norm, ql, eps);
    matmul(q, qr, dlw->attn_q_b, ql, nh * hd, dlw->type_attn_q_b);
    /* NO per-head q-norm here. deepseek4.cpp (V4) applies ggml_rms_norm to q
     * after wq_b; deepseek41.cpp (V4.1) does NOT -- it goes straight from the
     * reshape to rope. Copying V4's version silently rescales every query. */

    /* kv = rmsnorm(attn_kv @ cur, attn_kv_a_norm) -- again WITH the gamma. */
    matmul(kv, cur, dlw->attn_kv, D, hd, dlw->type_attn_kv);
    rmsnorm_weighted(kv, dlw->attn_kv_a_norm, hd, eps);

    /* Tail-rope on q and kv */
    dsv41_rope_tail(q, nh, hd, nope, rdim, pos, cos_t, sin_t, 0);
    dsv41_rope_tail(kv, 1, hd, nope, rdim, pos, cos_t, sin_t, 0);
    dsv41_tap_f("q", il, pos, q, nh * hd);
    dsv41_tap_f("kv", il, pos, kv, hd);
    dsv41_tap_f("qr_norm", il, pos, qr, ql);

    /* Store kv in raw cache */
    dsv41_raw_store(cache, il, pos, kv);

    if (dsv41_noattn()) { memset(out, 0, D * sizeof(float)); return; }

    /* Owner -> consumer top-k hand-off for this token. The owner layer always
     * runs before its consumers within a token, so the state needs no reset
     * (each consumer also checks the owner id and n_comp). Shares the "one
     * forward at a time" assumption of the static mask in the indexer. */
    static int dec_sel_rows[DSV41_SEL_CAP_MAX];
    static int dec_sel_meta[3] = { -1, -1, -1 };
    dsv41_sel_t dec_sel = { dec_sel_rows, dec_sel_meta, dsv41_sel_cap(c) };
    dsv41_attn_scores_one(m, dlw, il, pos, q, qr, cur, cache,
        comp_row, n_comp, row_wide, head_out, indexer_scr, scores,
        dsv41_scores_floats(c), soft_mass, cos_t, sin_t, &dec_sel, 1);

    /* De-rope, then the grouped output projection. */
    dsv41_rope_tail(head_out, nh, hd, nope, rdim, pos, cos_t, sin_t, 1);
    {
        const double _t0 = dsv41_dec_prof_on() ? dsv41_pf_now() : 0.0;
        dsv41_grouped_out(dlw, head_out, 1, D, nh, hd, og, ol, woa_out, NULL, out);
        if (dsv41_dec_prof_on())
            PICOLM_ATOMIC_FETCH_ADD64(&g_attn_outproj_ns,
                (long long)((dsv41_pf_now() - _t0) * 1e9));
    }
}

/* ---- Forward: decode (T=1) ---- */
float *model_forward_dsv41(const model_t *m, int token, int pos,
    run_state_t *s, float *logits_out)
{
    const model_config_t *c = &m->config;
    const int D = c->n_embd, S = c->dsv41_hc, nl = c->n_layers;
    const int ql = c->dsv41_q_lora, nh = c->n_heads, hd = c->head_dim;
    const int og = c->dsv41_o_groups, ol = c->dsv41_o_lora;

    if (!s->dsv41_scratch || !s->dsv41_x) {
        fprintf(stderr, "FATAL: DSV41 state not allocated: scratch=%p x=%p\n",
                (void*)s->dsv41_scratch, (void*)s->dsv41_x);
        abort();
    }
    dsv41_scratch_selftest(c);

    const int dprof = dsv41_dec_prof_on();
    const double _t_fwd0 = dprof ? dsv41_pf_now() : 0.0;
    if (dprof) g_dec_prof.n++;

    /* All per-forward scratch comes from one arena, bound here (see the
     * dsv41_scratch_t comment: the carve and the walk used to be written out
     * separately and disagreed by one word). */
    dsv41_scratch_t L;
    dsv41_scratch_bind(c, s->dsv41_scratch, &L);

    float *hc_scratch     = L.hc_scratch;
    float *hc_mix_pre     = L.mix_pre;
    float *hc_mix_post    = L.mix_post;
    float *hc_mix_comb    = L.mix_comb;
    float *saved_attn_pre = L.attn_pre;
    float *lag_pre        = L.lag_pre;
    float *attn_qr        = L.attn_qr;   /* attn_q / attn_kv / attn_head /
                                          * attn_woa are bound inside
                                          * dsv41_attn_decode() from the same
                                          * arena; they are not used here. */
    float *moe_sc         = L.moe;
    float *rope_cos       = L.rope_cos;
    float *rope_sin       = L.rope_sin;
    float *qp_buf         = L.qp;

    /* Bounds check: every region must lie inside the allocation. This is the
     * cheap version of what the selftest does for the SIZE; here it uses the
     * real pointers, so a mis-carved s->dsv41_scratch base is caught too. */
    if (L.total != dsv41_scratch_size(c)) {
        fprintf(stderr, "FATAL: DSV41 scratch bind out of range "
                        "(walk=%lu, size=%lu)\n",
                (unsigned long)L.total, (unsigned long)dsv41_scratch_size(c));
        abort();
    }

    float *x = s->dsv41_x;

    /* Hard check that every fixed arena pointer really lies inside the
     * allocation. The scratch regions are bounded by dsv41_scratch_size(), but
     * dsv41_x / dsv41_kv_raw / cur / ffn_out / attn_out are carved separately
     * in model_core.c and were never range-checked. */
    float *residual = s->dsv41_x + S * D;
    float *cur = s->dsv41_cur;
    float *ffn_out = s->dsv41_ffn_out;
    float *attn_out = s->dsv41_attn_out;

    /* Engram history: the ring holds TOKENS BY POSITION, and the engram step
     * reads positions pos-1..pos-(ngram-1) (stored during earlier calls), so
     * record the current token AFTER the layer loop below. */
    /* Token embedding -> S streams (dequantize if needed) */
    if (token < 0 || token >= (int)c->vocab_size) token = 0;
    {
        gguf_type_t emb_type = m->weights.type_token_embd;
        const void *emb_base = m->weights.token_embd;
        const void *row_ptr = (const uint8_t *)emb_base + (size_t)token * gguf_type_row_size(emb_type, D);
        if (emb_type == GGUF_TYPE_F32) {
            const float *embd_row = (const float *)row_ptr;
            for (int st = 0; st < S; st++)
                memcpy(x + st * D, embd_row, D * sizeof(float));
        } else {
            /* Dequantize the token row on the fly */
            dequantize_row_ex(emb_base, row_ptr, cur, D, emb_type);
            for (int st = 0; st < S; st++)
                memcpy(x + st * D, cur, D * sizeof(float));
        }
    }

    /* qprobe_begin() takes the CAPTURE POSITION, not the current one: with
     * PICOLM_QPROBE_POS unset it resolves -1 to "the position I was handed",
     * so passing `pos` here pinned captures to position 0 of the prompt and
     * every later token was silently dropped. Hand it the target explicitly. */
    qprobe_begin(qp_arch(m), "?", qp_prompt(m), c->vocab_size, qprobe_target_pos());
    if (qp_at(pos)) qprobe_named("embd", x, D, pos);

    /* pre_prev: carries FFN pre-mix across layers (V4.1 lag) */
    /* residual must start as a copy of the embedding streams.
     *
     * It is a SEPARATE [S][D] buffer (s->dsv41_x is 2*S*D), and hc_post() reads
     * it as the previous stage's streams. It was never initialised before the
     * first layer, so layer 0 mixed its attention output into whatever the
     * arena happened to contain -- finite garbage, which is why the model ran,
     * produced well-scaled logits, and was still 5x wrong. */
    memcpy(residual, x, (size_t)S * D * sizeof(float));

    /* pre_prev must be its OWN buffer: it used to alias saved_attn_pre, so the
     * "save this layer's attn pre for its FFN" memcpy destroyed the previous
     * layer's ffn pre before hc_pre could use it. That made every layer
     * collapse its input with the wrong mix vector -- finite, well-scaled,
     * completely wrong (layer output came out 5x too large). */
    float *pre_prev_buf = lag_pre;
    int has_pre_prev = 0;

    /* KV cache setup */
    dsv41_raw_cache_t raw_cache;
    raw_cache.buf = s->dsv41_kv_raw;
    raw_cache.n_swa = c->dsv41_n_swa;
    raw_cache.head_dim = c->head_dim;
    raw_cache.nlayers = c->n_layers;

    for (int il = 0; il < nl; il++) {
#ifdef PICOLM_VIZ
        /* Slot -> logical layer permutation and per-layer skipping (both are
         * toggled from the VNC viewer). Must be read on EVERY iteration: the
         * whole point is that the viewer can reorder/skip layers mid-run. */
        const int l = viz_layer_permute(il);
#else
        const int l = il;
#endif
        if (dsv41_stop_layer() >= 0 && l >= dsv41_stop_layer()) break;

        /* --benchmark / --benchmark-live: bench_emit() needs one pair per
         * layer, or this architecture produces no per-layer output at all
         * (see the contract in model_internal.h). */
        BENCH_LAYER_START();

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            /* Pass through: the residual streams are unchanged, exactly as if
             * the layer had never run. Offsets (`l`) are still advanced by the
             * loop, so the skipped layer's weights are simply not used.
             *
             * `pre_prev` / `has_pre_prev` are deliberately NOT touched: V4.1's
             * attention sub-layer collapses with the previous layer's FFN
             * pre-mix, so leaving them alone makes the next executed layer use
             * the last layer that actually ran, which is the only coherent
             * reading of "this layer did not happen". Note the cheap
             * consequence: a skipped layer also does not advance its own
             * compressor state, so the compressed rows it would have written
             * for subsequent tokens are missing -- fine for a visualization
             * toggle, meaningless for a numerical experiment. */
            BENCH_LAYER_END(l, 0);
            continue;
        }
#endif

        const dsv41_layer_weights_t *dlw = &m->weights.dsv41[l];
        const layer_weights_t *lw = &m->weights.layers[l];
        const int ratio = c->dsv41_compress_ratios[l];

        /* Engram runs at the TOP of its layer, before the residual is
         * snapshotted (deepseek41.cpp:846-850). The n-gram hash needs this
         * token plus its (ngram-1) predecessors, so the caller keeps a
         * history; tokens[0] is the current one. */
        if (c->dsv41_n_ple_layers > 0 && !dsv41_noengram() && s->dsv41_hist) {
            const int ngram = c->dsv41_ple_ngram;
            int hist[8];
            int n = 0;
            hist[n++] = token;
            for (int b = 1; b < ngram; b++) {
                const int p = pos - b;
                hist[n++] = (p >= 0) ? s->dsv41_hist[p % DSV41_HIST_LEN] : -1;
            }
            dsv41_engram_apply(m, l, pos, hist, n, x, L.engram);
            dsv41_tap_f("engram_out", l, pos, x, S * D);
            dsv41_check_nan_fmt("x_after_engram", l, x, S * D);

            /* The reference takes its residual snapshot AFTER Engram:
             *   deepseek41.cpp:851-857
             *     inpL = build_engram(...);
             *     residual = inpL;              <-- HERE
             *     attn_mix = build_hc_mixes(inpL, ...)
             *     inpL = build_hc_post(cur, residual, attn_mix.post, attn_mix.comb)
             * The residual used by THIS layer's attention hc_post therefore
             * already contains the Engram injection. Refreshing it only at the
             * end of each sub-layer (below) leaves it holding the PRE-Engram
             * streams on engram layers, so hc_post mixes the attention output
             * into the wrong residual: streams 0 and 1 come out ~0.9 and ~0.47
             * correlated with the reference while streams 2 and 3 are exact
             * (their comb weight on the changed streams is tiny). The stream
             * MEAN is barely affected, which is why l%d_res_in read 1.00000 and
             * hid this for a whole session. */
            memcpy(residual, x, (size_t)S * D * sizeof(float));
        }

        /* qprobe l%d_res_in: stream mean of the hc residual, captured AFTER
         * engram and BEFORE hc_mix.
         *
         * This is llama.cpp's capture point and the ordering matters: in
         * deepseek41.cpp:857 t_layer_inp[il] = build_hc_mean(inpL) sits
         * immediately after `inpL = build_engram(...)`. Capturing BEFORE engram
         * (which this used to do, with a comment asserting the opposite) makes
         * every engram layer's input differ by exactly the engram injection --
         * layers 1 and 14 here -- and the error then propagates through all
         * following layers, so the whole table reads as "the model diverges
         * everywhere" when the model is what it is and the HARNESS is wrong.
         * Proof: the reference disagrees with ITSELF by cosim 0.7999 between
         * l_out-0's stream mean and l1_res_in, which is the same number the
         * comparator reported for ref-vs-PicoLM. */
        if (qp_at(pos)) {
            qp_hc_mean(qp_buf, x, S, D);
            qprobe_layer(l, "in", qp_buf, D, pos);
        }

        /* === Attention sub-layer === */
        dsv41_check_nan_fmt("x_at_start_of_attn", l, x, S * D);
        /* 1. Compute hc_mixes for attn */
        PDP_T(hc_mix, dsv41_hc_mixes_ex(m, dlw->hc_attn_fn, dlw->type_hc_attn_fn,
            dlw->hc_attn_base, dlw->hc_attn_scale,
            x, hc_mix_pre, hc_mix_post, hc_mix_comb, hc_scratch, l, pos, "attn"));

        /* Save attn_pre for FFN sub-layer (V4.1 LAG) */
        memcpy(saved_attn_pre, hc_mix_pre, S * sizeof(float));

        dsv41_tap_f("hc_attn_mix", l, pos, hc_mix_pre, S);
        dsv41_tap_f("hc_attn_comb", l, pos, hc_mix_comb, S * S);
        /* 2. cur = hc_pre(x, pre_prev) or x[stream 0] for layer 0 */
        PDP_T_BEGIN(hc_pre);
        {
            if (has_pre_prev) {
                dsv41_hc_pre(x, pre_prev_buf, cur, S, D);
            } else {
                memcpy(cur, x, D * sizeof(float)); /* identity: stream 0 */
            }
            /* 3. rmsnorm(cur, attn_norm) */
            rmsnorm_weighted(cur, (const float *)lw->attn_norm, D, c->rms_norm_eps);
        }
        PDP_T_END(hc_pre);
        dsv41_tap_f("attn_norm", l, pos, cur, D);

    /* 4. RoPE tables for this layer */
        PDP_T_BEGIN(rope_tab);
        {
            float fb = ratio != 0 ? c->dsv41_compress_rope_base :
                                         (float)c->rope_freq_base;
            /* ggml: theta starts at `pos` and is MULTIPLIED by
             * theta_scale = freq_base^(-2/n_dims) each step (ggml_rope_cache_init).
             * Writing this as fb / powf(fb, 2i/n) inverts the exponent, which
             * rotates every dimension by the wrong frequency -- the model still
             * produces finite, plausibly-scaled logits, so it is silent. */
            const int half = c->rope_dim / 2;
            const float theta_scale = powf(fb, -2.0f / (float)c->rope_dim);
            const int pcap = dsv41_rope_pos_cap(c);
            /* Decode only ever reads two rows of this table:
             *   row `pos`      q/kv rope, de-rope of head_out, indexer iq
             *   row `comp_pos` the compressor's row rope (pos + 1 - ratio)
             * The table used to be rebuilt for EVERY position 0..pos in EVERY
             * layer of EVERY token: O(pos) cosf/sinf pairs per layer per token,
             * i.e. decode got slower linearly with context (prefill had the
             * same bug and was fixed; decode was not). Fill just the rows that
             * are read; each row is bit-identical to the old full fill.
             * The comp_rows debug tap de-ropes every stored row at r*ratio, so
             * when it is requested, keep the full fill. */
            if (dsv41_tap("comp_rows", l)) {
                for (int p = 0; p <= pos && p < pcap; p++)
                    dsv41_rope_fill_row(rope_cos, rope_sin, p, half, theta_scale);
            } else {
                if (pos < pcap)
                    dsv41_rope_fill_row(rope_cos, rope_sin, pos, half, theta_scale);
                if (ratio > 0) {
                    const int cpos = pos + 1 - ratio;
                    if (cpos >= 0 && cpos != pos && cpos < pcap)
                        dsv41_rope_fill_row(rope_cos, rope_sin, cpos, half, theta_scale);
                }
            }
        }
        PDP_T_END(rope_tab);

        /* 5. Compressor: maybe emit a compressed row for this layer.
         *
         * The row goes into the layer's KV SOURCE store and is written by the
         * source layer only; consumers (layers whose dsv41_kv_src points at an
         * earlier layer) read it back through that same store. On a single
         * device that is just "one buffer per source layer", which is what
         * dsv41_comp_layer_base() walks. */
        if (ratio > 0 && c->dsv41_kv_src[l] == l && !dsv41_pf_nocomp()) {
            float *st_kv = NULL, *st_sc = NULL;
            dsv41_state_layer_base(c, s, l, &st_kv, &st_sc);
            float *store = dsv41_comp_layer_base(c, s, l);
            /* The compressed row index is pos/ratio, NOT a running counter.
             * The reference writes `cache_off + pos/ratio`
             * (llama-kv-cache-dsv4.cpp: plan.state_write_idxs.push_back(...
             * pos/ratio)), so row r covers tokens [r*ratio, r*ratio+ratio-1]
             * and n_visible = (pos+1)/ratio is exactly "rows 0..n-1".
             * A modulo counter over a monotonically increasing index is only
             * the same thing while the counter is driven; it was never
             * incremented here, so EVERY compressed row of a layer landed in
             * row 0 and the previous block was destroyed on the next one. The
             * visible set was then 19 copies of the newest row (plus garbage),
             * which is why attention came out 0.72x the reference's while q,
             * kv and the latent itself all matched to 5 decimals. */
            if (st_kv && st_sc && store) {
                const int cap = dsv41_comp_cap(c, l);
                float *crow = store + (size_t)((pos / ratio) % cap) *
                                       dsv41_comp_row_wide(c, l);
                const int comp_pos = pos + 1 - ratio;
                /* scratch: kv_cur[width] + sc_cur[width] + pooled[hd] + ik[idx] */
                float *csc = L.comp_scratch;
                PDP_T(comp, dsv41_compressor_step(m, dlw, l, pos, cur, st_kv, st_sc, crow,
                                      comp_pos, rope_cos, rope_sin, csc));
            }
        }

        /* 6. Attention: raw window + compressed rows (ratio != 0 layers) */
        {
            const float *comp_row = NULL;
            int comp_cap = 0, n_comp = 0, row_wide = c->head_dim;
            if (ratio > 0) {
                comp_row = dsv41_comp_layer_base(c, s, l);
                comp_cap = dsv41_comp_cap(c, c->dsv41_kv_src[l]);
                /* rows completed before this token: (pos + 1) / ratio */
                n_comp = (pos + 1) / ratio;
                if (n_comp > comp_cap) n_comp = comp_cap;
                row_wide = dsv41_comp_row_wide(c, c->dsv41_kv_src[l]);
            }
            /* Dump the visible compressed store row-by-row (latent only) the way
             * llama.cpp's comp_latent tap does: [hd][1][n_comp]. Verifying one
             * row at a time is the difference between "the latent is right"
             * and "the latent is right but it is in the wrong row". */
            if (comp_row && n_comp > 0 && dsv41_tap("comp_rows", l)) {
                /* llama.cpp's comp_latent is the DE-ROPED latent (cb() fires
                 * before ggml_rope_ext). The store holds roped rows, each
                 * roped at its own block start, so undo that per row before
                 * comparing -- otherwise the dump shows a rotation that grows
                 * with the row index and reads exactly like a compounding bug. */
                static float rows_dump[64 * 1024];
                for (int r = 0; r < n_comp && (size_t)(r + 1) * hd <= sizeof(rows_dump)/sizeof(float); r++) {
                    float *dst = rows_dump + (size_t)r * hd;
                    memcpy(dst, comp_row + (size_t)r * row_wide, (size_t)hd * sizeof(float));
                    dsv41_rope_tail(dst, 1, hd, hd - c->rope_dim, c->rope_dim,
                                    r * ratio, rope_cos, rope_sin, 1);
                }
                dsv41_tap_f("comp_rows", l, pos, rows_dump, n_comp * hd);
            }
            PDP_T(attn, dsv41_attn_decode(m, dlw, lw, &raw_cache, l, pos, cur, attn_out,
                attn_qr, rope_cos, rope_sin,
                comp_row, comp_cap, n_comp, row_wide,
                L.comp_scratch, L.attn_scores, L.attn_mass, L.attn_woa));
        }
        dsv41_check_nan("attn_out", attn_out, D);
        if (qp_at(pos)) {
            /* names match llama.cpp's cb() tags so the dumps line up */
            char tn[32];
            snprintf(tn, sizeof tn, "attn_out-%d", l);
            qprobe_named(tn, attn_out, D, pos);
        }

        /* 6. hc_post: x = hc_post(attn_out, residual, attn_post, attn_comb) */
        PDP_T_BEGIN(hcpost);
        {
            dsv41_tap_f("res_attn", l, pos, residual, S * D);
            dsv41_hc_post(attn_out, residual, hc_mix_post, hc_mix_comb, x, S, D);
            dsv41_check_nan("x_attn_post", x, S * D);
            dsv41_tap_f("x_attn_post", l, pos, x, S * D);
            memcpy(residual, x, S * D * sizeof(float));
        }
        PDP_T_END(hcpost);

        /* === FFN sub-layer === */
        /* 1. Compute hc_mixes for FFN */
        PDP_T(hc_mix, dsv41_hc_mixes_ex(m, dlw->hc_ffn_fn, dlw->type_hc_ffn_fn,
            dlw->hc_ffn_base, dlw->hc_ffn_scale,
            x, hc_mix_pre, hc_mix_post, hc_mix_comb, hc_scratch, l, pos, "ffn"));

        /* Save FFN pre for NEXT layer's attn */
        memcpy(pre_prev_buf, hc_mix_pre, S * sizeof(float));
        has_pre_prev = 1;

        /* 2. cur = hc_pre(x, saved_attn_pre) -- V4.1 LAG */
        PDP_T_BEGIN_b(p2, hc_pre);
        {
            dsv41_hc_pre(x, saved_attn_pre, cur, S, D);
            /* 3. rmsnorm(cur, ffn_norm) */
            rmsnorm_weighted(cur, (const float *)lw->post_attn_norm, D, c->rms_norm_eps);
        }
        PDP_T_END_b(p2, hc_pre);
        dsv41_tap_f("hc_ffn_cur", l, pos, cur, D);
        dsv41_tap_f("ffn_norm", l, pos, cur, D);

        /* 4. MoE */
        if (!dsv41_noffn())
            PDP_T(moe, dsv41_moe_ffn(m, lw, cur, ffn_out, l, moe_sc));
        else
            memset(ffn_out, 0, D * sizeof(float));
        dsv41_check_nan("ffn_out", ffn_out, D);
        if (qp_at(pos)) {
            char tn[32];
            /* llama.cpp's t_ffn_moe_out is the ROUTED sum only (cb(moe_out,...)
             * at deepseek41.cpp:914, before ffn_shexp is added), so emit the
             * same quantity under the same name or the diff is meaningless. */
            snprintf(tn, sizeof tn, "ffn_out-%d", l);
            qprobe_named(tn, ffn_out, D, pos);
        }

        /* 5. hc_post */
        dsv41_check_nan("residual_before_ffn_post", residual, S * D);
        dsv41_check_nan("ffn_out_before_hc_post", ffn_out, D);
        PDP_T_BEGIN_b(s2, hcpost);
        {
            dsv41_hc_post(ffn_out, residual, hc_mix_post, hc_mix_comb, x, S, D);
            dsv41_check_nan("x_ffn_post", x, S * D);
            memcpy(residual, x, S * D * sizeof(float));
        }
        PDP_T_END_b(s2, hcpost);
        dsv41_tap_f("x_ffn_post", l, pos, x, S * D);
        dsv41_tap_f("hc_post_mix", l, pos, hc_mix_post, S);
        dsv41_tap_f("hc_comb", l, pos, hc_mix_comb, S * S);
        dsv41_tap_f("hc_ffn_pre", l, pos, hc_mix_pre, S);

#ifdef PICOLM_VIZ
        /* Push the mean-reduced activation for visualization.
         * DSV4.1 carries S residual streams and viz wants one D-wide vector, so
         * reduce to the stream mean -- the same reduction build_hc_mean() uses,
         * which is also what the qprobe "l%d_res_in" capture reports. Reuse the
         * qprobe buffer: it is idle at this point in the layer. */
        if (viz_active()) {
            qp_hc_mean(qp_buf, x, S, D);
            viz_push_row(l, pos, qp_buf, D);
        }
#endif
        BENCH_LAYER_END(l, 0);
    }

    /* Final collapse: x = hc_pre(x, pre_prev) -- no hc_head in V4.1 */
    if (has_pre_prev)
        dsv41_hc_pre(x, pre_prev_buf, cur, S, D);
    else
        memcpy(cur, x, D * sizeof(float));
    dsv41_check_nan("cur_final", cur, D);

    /* rmsnorm + output */
    rmsnorm_weighted(cur, (const float *)m->weights.output_norm, D, c->rms_norm_eps);
    dsv41_check_nan("cur_normed", cur, D);
    if (qp_at(pos)) qprobe_final(cur, D, pos);
    if (logits_out) {
        PDP_T(head, matmul(logits_out, cur, m->weights.output, D, c->vocab_size,
            m->weights.type_output));
    }
    if (logits_out && qp_at(pos)) qprobe_logits(logits_out, c->vocab_size, pos);
    if (logits_out) qprobe_end();   /* close only when logits were produced */

    if (s->dsv41_hist && pos >= 0) s->dsv41_hist[pos % DSV41_HIST_LEN] = token;
    if (dprof) g_dec_prof.total += dsv41_pf_now() - _t_fwd0;
    return logits_out;
}

/* Prefill: per-token loop (M7: batch this) */
/* Per-token fallback: the verified decode path, one token at a time. This is
 * the reference the batched path is validated against, and the path taken when
 * the batch arena is missing, the chunk is a single token, or the caller asks
 * for it explicitly. */
static float *dsv41_prefill_tokenwise(const model_t *m, const int *tokens,
    int n_tok, int start_pos, float *logits_out, run_state_t *s)
{
    float *last_logits = NULL;
    for (int i = 0; i < n_tok; i++) {
        last_logits = model_forward_dsv41(m, tokens[i], start_pos + i,
            s, (i == n_tok - 1) ? logits_out : NULL);
    }
    return last_logits;
}


/* Emit a batched tensor's row for the qprobe target position, under the same
 * name the per-token path uses, so the two can be diffed directly. */
static void dsv41_pf_tap(const char *name, int il, const float *base, int row,
                         int start_pos, int nt, int n)
{
    if (!qprobe_enabled()) return;
    const int tp = qprobe_target_pos();
    const int t = tp - start_pos;
    if (t < 0 || t >= nt) return;
    char nm[48];
    snprintf(nm, sizeof nm, "%s-%d", name, il);
    qprobe_named(nm, base + (size_t)t*row, n, tp);
}

/* One layer's MoE for a whole batch. Mirrors dsv41_moe_ffn() exactly --
 * sqrt-softplus gating, bias for SELECTION only, renorm with +1e-20 when
 * routing to more than one expert, scale 1.5, the SwiGLU clamp on the ROUTED
 * experts only, the router weight on the DOWN OUTPUT, and an ungated,
 * unclamped shared expert -- but issues one GEMM per (expert, token-block)
 * instead of one GEMV per (expert, token). */
static void dsv41_pf_moe(const model_t *m, const layer_weights_t *lw,
                         const dsv41_layer_weights_t *dlw, int il,
                         const float *cur_b, float *out_b, int nt, float *st,
                         int start_pos_global)
{
    const model_config_t *c = &m->config;
    const int D = c->n_embd, ne = c->n_expert, AK = c->n_expert_used;
    const int ff = c->n_ff_exp, SFF = c->n_ff_shexp > 0 ? c->n_ff_shexp : ff;
    const float scale   = c->glm5_moe_scale;      /* expert_weights_scale */
    const float clamp_e = c->dsv41_clamp_exp[il];
    const float *bias   = dlw->exp_probs_b;

    /* Batch-aware staging layout; see dsv41_pf_moe_floats(). */
    dsv41_pf_moe_t MB;
    dsv41_pf_moe_bind(c, st, nt, &MB);
    float *logit = MB.logit, *probs = MB.probs, *pwb = MB.pwb;
    int   *selp  = MB.sel;
    float *gb = MB.gate, *ub = MB.up, *eo = MB.down;
    (void)selp;

    int   *sel_all = (int   *)malloc((size_t)nt * AK * sizeof(int));
    float *wts_all = (float *)malloc((size_t)nt * AK * sizeof(float));
    int   *count   = (int   *)calloc((size_t)ne, sizeof(int));
    int   *cursor  = (int   *)malloc((size_t)ne * sizeof(int));
    int   *bucket  = (int   *)malloc((size_t)nt * AK * sizeof(int));
    float *slot_out= (float *)calloc((size_t)nt * AK * D, sizeof(float));
    float *xbuf    = (float *)malloc((size_t)nt * D * sizeof(float));
    /* Sized by total SLOTS (== sum of bucket sizes == nt*AK), not by nt: the
     * multi-GEMM path lays every expert's routed tokens out back to back.
     *   gx  gathered input activations for all experts
     *   gu  gate output, then the SwiGLU product (= the down GEMM's input)
     *   gu2 up output
     *   dwn down output
     * Separate panels, so no GEMM ever reads its own output. */
    const size_t slots = (size_t)nt * AK;
    float *gx      = (float *)malloc(slots * D * sizeof(float));
    float *gu      = (float *)malloc(slots * ff * sizeof(float));
    float *gu2     = (float *)malloc(slots * ff * sizeof(float));
    float *dwn     = (float *)malloc(slots * D * sizeof(float));

    if (!sel_all || !wts_all || !count || !cursor || !bucket ||
        !slot_out || !xbuf || !gx || !gu || !gu2 || !dwn) {
        fprintf(stderr, "WARN: DSV41 prefill MoE allocation failed (%d tokens); "
                        "per-token MoE for layer %d\n", nt, il);
        free(sel_all); free(wts_all); free(count); free(cursor); free(bucket);
        free(slot_out); free(xbuf); free(gx); free(gu); free(gu2); free(dwn);
        for (int t = 0; t < nt; t++)
            dsv41_moe_ffn(m, lw, cur_b + (size_t)t*D, out_b + (size_t)t*D, il, st);
        return;
    }

    /* ---- per-token routing (identical arithmetic to the decode path) ---- */
    for (int t = 0; t < nt; t++) {
        const float *cur = cur_b + (size_t)t*D;
        matmul(logit, cur, lw->ffn_gate_inp, D, ne, lw->type_ffn_gate_inp);
        for (int e = 0; e < ne; e++) {
            probs[e] = dsv41_sqrt_softplus(logit[e]);
            pwb[e]   = probs[e] + (bias ? bias[e] : 0.0f);
        }
        if (qprobe_enabled() && start_pos_global + t == qprobe_target_pos() &&
            dsv41_tap("moelogit", il)) {
            char tn[40]; snprintf(tn, sizeof tn, "moelogit-%d", il);
            qprobe_named(tn, logit, ne, qprobe_target_pos());
        }
        for (int k = 0; k < AK; k++) {
            float bv = -1e30f; int bi = -1;
            for (int e = 0; e < ne; e++) {
                int taken = 0;
                for (int j = 0; j < k; j++) if (sel_all[t*AK+j] == e) { taken = 1; break; }
                if (taken) continue;
                if (pwb[e] > bv) { bv = pwb[e]; bi = e; }
            }
            sel_all[t*AK+k] = bi < 0 ? 0 : bi;
        }
        float sw = 0.0f;
        for (int k = 0; k < AK; k++) { wts_all[t*AK+k] = probs[sel_all[t*AK+k]]; sw += wts_all[t*AK+k]; }
        /* The reference renormalises only when it routes to more than one
         * expert (deepseek41.cpp: expert_weights_norm && n_expert_used() > 1). */
        if (AK > 1) { sw += 1e-20f; for (int k = 0; k < AK; k++) wts_all[t*AK+k] /= sw; }
        for (int k = 0; k < AK; k++) {
            wts_all[t*AK+k] *= scale;
            count[sel_all[t*AK+k]]++;
        }
        if (dsv41_tap("moesel", il) || dsv41_tap("moew", il)) {
            for (int k = 0; k < AK; k++) {
                char tn[40];
                snprintf(tn, sizeof tn, "moesel%d-%d", k, il);
                float sv = (float)sel_all[t*AK+k];
                if (qprobe_enabled() && start_pos_global + t == qprobe_target_pos()) {
                    qprobe_named(tn, &sv, 1, qprobe_target_pos());
                    snprintf(tn, sizeof tn, "moew%d-%d", k, il);
                    qprobe_named(tn, &wts_all[t*AK+k], 1, qprobe_target_pos());
                }
            }
        }
    }

    {   /* counting sort of (token, slot) pairs by expert */
        int acc = 0;
        for (int e = 0; e < ne; e++) { cursor[e] = acc; acc += count[e]; }
        memset(count, 0, (size_t)ne * sizeof(int));
        for (int t = 0; t < nt; t++)
            for (int k = 0; k < AK; k++) {
                const int e = sel_all[t*AK+k];
                bucket[cursor[e] + count[e]++] = t*AK + k;
            }
    }

    memset(out_b, 0, (size_t)nt * D * sizeof(float));

    const size_t gstride = (size_t)ff * gguf_type_row_size(lw->type_ffn_gate_exps, D);
    const size_t dstride = (size_t)D  * gguf_type_row_size(lw->type_ffn_down_exps, ff);

    /* ---- routed experts: three pool dispatches per layer ----------------
     *
     * This called matmul_batch() twice (gate, up) and once (down) per expert:
     * 3 x ~186 pool wake/sync cycles per layer, ~22 000 per 468-token chunk.
     * tensor_matmul_batch_multi() runs many independent batched matmuls in ONE
     * dispatch (activations quantised once per job in parallel, then
     * (job, row-chunk) tiles claimed dynamically), so a layer's gate GEMMs are
     * one call, its up GEMMs another, its down GEMMs a third.
     *
     * Preconditions, checked with a full fallback to the per-expert loop:
     *   - every job needs n_batch >= 2 (bmulti refuses 1), so buckets of one
     *     token are excluded from the job list -- NOT a reason to abandon the
     *     layer. With 384 experts and a 468-token chunk there are always a few
     *     (~18 at layer 0); an all-or-nothing test meant the fast path never
     *     ran. They go through the tail loop, which keeps their exact
     *     matmul() kernel (a 1-column GEMM picks a different kernel, and its
     *     1e-7 difference is enough to flip a near-tied token 40 layers later).
     *   - tensor_matmul_batch_multi_ok() for the expert type. IQ1_S, IQ2_XXS,
     *     IQ2_XS and IQ2_S are on the trust list (each verified with
     *     `make check-bmulti-chunk`, 144 cases) and are exactly the types this
     *     model uses; any other type falls back at the old speed.
     *
     * Honest result: this buys ~4% here. The MoE is weight-bandwidth bound
     * (~1.7 GB/s of expert reads, 46 GB per 468-token chunk), not
     * dispatch-overhead bound -- so the change that matters for the MoE is a
     * faster IQ1_S/IQ2_* kernel, not fewer dispatches. Kept because it costs
     * nothing and removes 22 000 sync cycles per chunk. */
    {
        int *ex_e   = (int *)malloc((size_t)ne * sizeof(int));
        int *ex_off = (int *)malloc((size_t)ne * sizeof(int));
        int  n_ex = 0, off = 0, done = 0;
        int  usable = (ex_e && ex_off);
        if (usable) {
            for (int e = 0; e < ne; e++) {
                const int n_e = count[e];
                if (n_e <= 1) continue;          /* bmulti needs >= 2 columns */
                ex_e[n_ex] = e; ex_off[n_ex] = off; n_ex++;
                const int *bk = bucket + cursor[e];
                for (int i = 0; i < n_e; i++)
                    memcpy(gx + (size_t)(off + i)*D, cur_b + (size_t)(bk[i]/AK)*D,
                           (size_t)D * sizeof(float));
                off += n_e;
            }
        }
        if (usable && n_ex > 0 &&
            tensor_matmul_batch_multi_ok(lw->type_ffn_gate_exps, D, ff) &&
            tensor_matmul_batch_multi_ok(lw->type_ffn_down_exps, ff, D)) {
            mm_bjob_t *jb = (mm_bjob_t *)malloc((size_t)n_ex * sizeof(*jb));
            if (jb) {
                int ok = 1;
                /* pass 1: gate -> gu */
                for (int j = 0; j < n_ex; j++) {
                    const int e = ex_e[j];
                    jb[j].out = gu  + (size_t)ex_off[j]*ff;
                    jb[j].x   = gx  + (size_t)ex_off[j]*D;
                    jb[j].W   = (const uint8_t *)lw->ffn_gate_exps + (size_t)e * gstride;
                    jb[j].n_batch = count[e]; jb[j].n = D; jb[j].d = ff;
                    jb[j].qtype = lw->type_ffn_gate_exps;
                }
                if (!tensor_matmul_batch_multi(jb, n_ex)) ok = 0;
                /* pass 2: up -> gu2 */
                if (ok) {
                    for (int j = 0; j < n_ex; j++) {
                        const int e = ex_e[j];
                        jb[j].out = gu2 + (size_t)ex_off[j]*ff;
                        jb[j].x   = gx  + (size_t)ex_off[j]*D;
                        jb[j].W   = (const uint8_t *)lw->ffn_up_exps + (size_t)e * gstride;
                        jb[j].n_batch = count[e]; jb[j].n = D; jb[j].d = ff;
                        jb[j].qtype = lw->type_ffn_up_exps;
                    }
                    if (!tensor_matmul_batch_multi(jb, n_ex)) ok = 0;
                }
                /* SwiGLU in place into gu (gate upper-clamped only, up clamped
                 * on both sides: ggml-cpu swiglu_clamp_f32). gu then becomes the
                 * input of the down projection. */
                if (ok) {
                    for (int j = 0; j < n_ex; j++) {
                        const size_t n = (size_t)count[ex_e[j]] * ff;
                        float *g = gu  + (size_t)ex_off[j]*ff;
                        float *u = gu2 + (size_t)ex_off[j]*ff;
                        for (size_t i = 0; i < n; i++) {
                            float gv = g[i], uv = u[i];
                            if (gv > clamp_e) gv = clamp_e;
                            if (uv > clamp_e) uv = clamp_e;
                            if (uv < -clamp_e) uv = -clamp_e;
                            g[i] = gv / (1.0f + expf(-gv)) * uv;
                        }
                    }
                }
                /* pass 3: down -> dwn */
                if (ok) {
                    for (int j = 0; j < n_ex; j++) {
                        const int e = ex_e[j];
                        jb[j].out = dwn + (size_t)ex_off[j]*D;
                        jb[j].x   = gu  + (size_t)ex_off[j]*ff;
                        jb[j].W   = (const uint8_t *)lw->ffn_down_exps + (size_t)e * dstride;
                        jb[j].n_batch = count[e]; jb[j].n = ff; jb[j].d = D;
                        jb[j].qtype = lw->type_ffn_down_exps;
                    }
                    if (!tensor_matmul_batch_multi(jb, n_ex)) ok = 0;
                }
                if (ok) {
                    for (int j = 0; j < n_ex; j++) {
                        const int e = ex_e[j], n_e = count[e];
                        const int *bk = bucket + cursor[e];
                        for (int i = 0; i < n_e; i++)
                            memcpy(slot_out + (size_t)bk[i]*D,
                                   dwn + (size_t)(ex_off[j] + i)*D,
                                   (size_t)D * sizeof(float));
                    }
                    done = 1;
                }
                free(jb);
            }
        }
        free(ex_e); free(ex_off);

        /* Whatever the multi pass did not handle: every expert when it declined
         * (done == 0, nothing computed yet), else only the single-token buckets.
         * This is the original per-expert loop, unchanged, and it is correct for
         * every quant type and every bucket size. */
        for (int e = 0; e < ne; e++) {
            const int n_e = count[e];
            if (n_e <= 0) continue;
            if (done && n_e >= 2) continue;      /* already computed above */
            const int *bk = bucket + cursor[e];
            for (int i = 0; i < n_e; i++)
                memcpy(xbuf + (size_t)i*D, cur_b + (size_t)(bk[i]/AK)*D,
                       (size_t)D * sizeof(float));

            const void *gw = (const uint8_t *)lw->ffn_gate_exps + (size_t)e * gstride;
            const void *uw = (const uint8_t *)lw->ffn_up_exps   + (size_t)e * gstride;
            const void *dw = (const uint8_t *)lw->ffn_down_exps + (size_t)e * dstride;

            /* A single-token bucket goes through matmul(): matmul_batch() picks a
             * different kernel for one column, and a 1e-7 difference here is
             * enough to flip a near-tied token 40 layers later. Same rule as the
             * GLM-5 batch MoE. */
            if (n_e == 1) {
                matmul(gu,  xbuf, gw, D, ff, lw->type_ffn_gate_exps);
                matmul(gu2, xbuf, uw, D, ff, lw->type_ffn_up_exps);
            } else {
                matmul_batch(gu,  xbuf, n_e, gw, D, ff, lw->type_ffn_gate_exps);
                matmul_batch(gu2, xbuf, n_e, uw, D, ff, lw->type_ffn_up_exps);
            }

            /* SwiGLU with the reference clamp: gate upper-clamped only, up clamped
             * on both sides (ggml-cpu swiglu_clamp_f32). */
            for (int i = 0; i < n_e; i++) {
                float *g = gu  + (size_t)i*ff;
                float *u = gu2 + (size_t)i*ff;
                for (int j = 0; j < ff; j++) {
                    float gv = g[j], uv = u[j];
                    if (gv > clamp_e) gv = clamp_e;
                    if (uv > clamp_e) uv = clamp_e;
                    if (uv < -clamp_e) uv = -clamp_e;
                    g[j] = gv / (1.0f + expf(-gv)) * uv;
                }
            }

            if (n_e == 1) matmul(dwn, gu, dw, ff, D, lw->type_ffn_down_exps);
            else          matmul_batch(dwn, gu, n_e, dw, ff, D, lw->type_ffn_down_exps);

            /* Stash per (token, slot); the reduction below sums in slot order so
             * the result matches the per-token path's accumulation order. */
            for (int i = 0; i < n_e; i++)
                memcpy(slot_out + (size_t)bk[i]*D, dwn + (size_t)i*D,
                       (size_t)D * sizeof(float));
        }
    }

    for (int t = 0; t < nt; t++)
        for (int k = 0; k < AK; k++) {
            const float wk = wts_all[t*AK+k];
            const float *dd = slot_out + ((size_t)t*AK + k)*D;
            float *o = out_b + (size_t)t*D;
            for (int j = 0; j < D; j++) o[j] += wk * dd[j];
        }
    dsv41_pf_tap("ffn_moe_out", il, out_b, D, start_pos_global, nt, D);
    /* (out_b is the routed sum at this point -- the shared expert is added
     * below, exactly as in the decode path.) */

    /* ---- shared expert: ungated and NOT clamped (see dsv41_moe_ffn) ---- */
    if (lw->ffn_gate_shexp) {
        if (nt == 1) {
            matmul(gb, cur_b, lw->ffn_gate_shexp, D, SFF, lw->type_ffn_gate_shexp);
            matmul(ub, cur_b, lw->ffn_up_shexp,   D, SFF, lw->type_ffn_up_shexp);
        } else {
            matmul_batch(gb, cur_b, nt, lw->ffn_gate_shexp, D, SFF, lw->type_ffn_gate_shexp);
            matmul_batch(ub, cur_b, nt, lw->ffn_up_shexp,   D, SFF, lw->type_ffn_up_shexp);
        }
        for (int i = 0; i < nt * SFF; i++)
            gb[i] = gb[i] / (1.0f + expf(-gb[i])) * ub[i];
        if (nt == 1) {
            matmul(eo, gb, lw->ffn_down_shexp, SFF, D, lw->type_ffn_down_shexp);
        } else {
            matmul_batch(eo, gb, nt, lw->ffn_down_shexp, SFF, D, lw->type_ffn_down_shexp);
        }
        dsv41_pf_tap("ffn_shexp", il, eo, D, start_pos_global, nt, D);
        for (int i = 0; i < nt * D; i++) out_b[i] += eo[i];
    }

    free(sel_all); free(wts_all); free(count); free(cursor); free(bucket);
    free(slot_out); free(xbuf); free(gx); free(gu); free(gu2); free(dwn);
}

/* hc_mixes for a whole batch: one matmul_batch on the flattened [nt][S*D]
 * block, then the per-token sinkhorn. The sinkhorn is O(S^2*iters) = 4*4*20
 * per token, so it stays scalar; the 20480-wide projection is the part worth
 * batching, and it is the same arithmetic as dsv41_hc_mixes(). */
static void dsv41_pf_hc_mixes(const model_t *m,
    const void *fn, gguf_type_t fn_type, const float *base, const float *scale,
    const float *x_b, int nt,
    float *pre_b, float *post_b, float *comb_b,
    float *flat_b, float *mm_b)
{
    const model_config_t *c = &m->config;
    const int S = c->dsv41_hc, D = c->n_embd, M = (2 + S) * S;
    const size_t SD = (size_t)S * D;

    /* Fused copy + RMS-normalise, accumulated in DOUBLE.
     *
     * Double is deliberate: the reference sums this in F32 and a float
     * reduction changes comb by ~1e-7, which mHC's 19 sinkhorn passes amplify.
     * vec_dot_f32_f32() therefore cannot be used (it accumulates in F32), but
     * the loop is written 4-way so the multiply vectorises while the adds stay
     * double, instead of the single dependent chain this used to be. Combined
     * with vec_scale_f32 for the scaling this took hc_mix from 2276 to 1168 ms
     * per 468-token chunk. */
    for (int t = 0; t < nt; t++) {
        const float *xs = x_b + (size_t)t*SD;
        float *fl = flat_b + (size_t)t*SD;
        double s0 = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        size_t i = 0;
        for (; i + 3 < SD; i += 4) {
            const float a = xs[i], b = xs[i+1], cc = xs[i+2], d = xs[i+3];
            fl[i] = a; fl[i+1] = b; fl[i+2] = cc; fl[i+3] = d;
            s0 += (double)a * (double)a;
            s1 += (double)b * (double)b;
            s2 += (double)cc * (double)cc;
            s3 += (double)d * (double)d;
        }
        for (; i < SD; i++) { const float a = xs[i]; fl[i] = a; s0 += (double)a * (double)a; }
        const double ss = (s0 + s1) + (s2 + s3);
        const float inv = 1.0f / (float)sqrt(ss / (double)SD + (double)c->rms_norm_eps);
        vec_scale_f32(fl, inv, (int)SD);
    }
    if (nt == 1) matmul(mm_b, flat_b, fn, (int)SD, M, fn_type);
    else         matmul_batch(mm_b, flat_b, nt, fn, (int)SD, M, fn_type);

    for (int t = 0; t < nt; t++) {
        const float *mm = mm_b + (size_t)t*M;
        float *out_pre  = pre_b  + (size_t)t*S;
        float *out_post = post_b + (size_t)t*S;
        float *out_comb = comb_b + (size_t)t*S*S;
        for (int i = 0; i < S; i++) {
            const float v = mm[i] * scale[0] + base[i];
            out_pre[i] = 1.0f / (1.0f + expf(-v)) + c->dsv41_hc_eps;
        }
        for (int i = 0; i < S; i++) {
            const float v = mm[S + i] * scale[1] + base[S + i];
            out_post[i] = 2.0f * (1.0f / (1.0f + expf(-v)));
        }
        for (int i = 0; i < S*S; i++)
            out_comb[i] = mm[2*S + i] * scale[2] + base[2*S + i];

        dsv41_hc_sinkhorn(out_comb, S, c->dsv41_hc_iters, c->dsv41_hc_eps);
    }
}

/* hc_pre for a batch: cur[t] = sum_s pre[t][s] * x[t][s]. */
/* Tokens are independent, so both hc_pre and hc_post split across the pool and
 * their inner loops go through the SIMD helpers. The scalar forms were D=5120
 * dependent float loops per token, unthreaded: hc_pre 769 -> 432 ms and hc_post
 * 1984 -> 635 ms per 468-token chunk. */
typedef struct { const float *x_b, *pre_b; float *cur_b; int S, D; } dsv41_pf_hc_pre_ctx_t;
static void dsv41_pf_hc_pre_task(int t, void *v)
{
    const dsv41_pf_hc_pre_ctx_t *c = (const dsv41_pf_hc_pre_ctx_t *)v;
    const float *xs = c->x_b + (size_t)t*c->S*c->D;
    const float *pr = c->pre_b + (size_t)t*c->S;
    float *cu = c->cur_b + (size_t)t*c->D;
    for (int s = 0; s < c->S; s++) {
        const float g = pr[s];
        const float *src = xs + (size_t)s*c->D;
        if (s == 0) vec_scale_copy_f32(cu, src, g, c->D);
        else        vec_axpy_f32(cu, src, g, c->D);
    }
}
static void dsv41_pf_hc_pre(const float *x_b, const float *pre_b, float *cur_b,
                            int nt, int S, int D)
{
    dsv41_pf_hc_pre_ctx_t c = { x_b, pre_b, cur_b, S, D };
    if (nt >= 4) tensor_parallel_for(nt, dsv41_pf_hc_pre_task, &c);
    else for (int t = 0; t < nt; t++) dsv41_pf_hc_pre_task(t, &c);
}

/* hc_post for a batch: out[t][i] = a[t]*post[t][i] + sum_j comb[j*S+i]*res[t][j]. */
typedef struct { const float *a_b, *res_b, *post_b, *comb_b; float *out_b; int S, D; } dsv41_pf_hc_post_ctx_t;
static void dsv41_pf_hc_post_task(int t, void *v)
{
    const dsv41_pf_hc_post_ctx_t *c = (const dsv41_pf_hc_post_ctx_t *)v;
    const float *av = c->a_b    + (size_t)t*c->D;
    const float *rs = c->res_b  + (size_t)t*c->S*c->D;
    const float *po = c->post_b + (size_t)t*c->S;
    const float *cb = c->comb_b + (size_t)t*c->S*c->S;
    float *o = c->out_b + (size_t)t*c->S*c->D;
    for (int dst = 0; dst < c->S; dst++) {
        float *od = o + (size_t)dst*c->D;
        vec_scale_copy_f32(od, av, po[dst], c->D);
        for (int src = 0; src < c->S; src++)
            vec_axpy_f32(od, rs + (size_t)src*c->D, cb[dst + src*c->S], c->D);
    }
}
static void dsv41_pf_hc_post(const float *a_b, const float *res_b,
                             const float *post_b, const float *comb_b,
                             float *out_b, int nt, int S, int D)
{
    dsv41_pf_hc_post_ctx_t c = { a_b, res_b, post_b, comb_b, out_b, S, D };
    if (nt >= 4) tensor_parallel_for(nt, dsv41_pf_hc_post_task, &c);
    else for (int t = 0; t < nt; t++) dsv41_pf_hc_post_task(t, &c);
}

/* ---- Batched prefill ---------------------------------------------------- */
static float *dsv41_prefill_batched(const model_t *m, const int *tokens,
    int n_tok, int start_pos, float *logits_out, run_state_t *s)
{
    const model_config_t *c = &m->config;
    const int D = c->n_embd, S = c->dsv41_hc, nl = c->n_layers;
    const int ql = c->dsv41_q_lora, nh = c->n_heads, hd = c->head_dim;
    const int og = c->dsv41_o_groups, ol = c->dsv41_o_lora;
    const int rdim = c->rope_dim, nope = hd - rdim;
    const int nt = n_tok;
    const size_t NT = (size_t)nt;
    const int qprobe_pos = qprobe_target_pos();
    const int prof = dsv41_pf_prof_on();
    if (prof && g_pf_prof_depth == 0)
        memset(&g_pf_prof, 0, sizeof g_pf_prof);
    g_pf_prof_depth++;
    const double t_all0 = prof ? dsv41_pf_now() : 0.0;

    dsv41_pf_selftest(c, s->dsv41_pf_nt);
    if (nt > s->dsv41_pf_nt) return NULL;   /* caller must chunk */

    dsv41_pf_arena_t A;
    dsv41_pf_bind(c, s->dsv41_pf, nt, &A);
    if (A.total != dsv41_pf_floats(c, nt)) {
        fprintf(stderr, "FATAL: DSV41 prefill bind out of range (walk=%lu, size=%lu)\n",
                (unsigned long)A.total, (unsigned long)dsv41_pf_floats(c, nt));
        abort();
    }

    const gguf_type_t emb_type = m->weights.type_token_embd;
    const void *emb_base = m->weights.token_embd;
    const size_t emb_row = gguf_type_row_size(emb_type, D);

    /* ---- embed every token into its S streams ---------------------------- */
    for (int t = 0; t < nt; t++) {
        int tk = tokens[t];
        if (tk < 0 || tk >= (int)c->vocab_size) tk = 0;
        const void *row = (const uint8_t *)emb_base + (size_t)tk * emb_row;
        float *dst = A.x + (size_t)t*S*D;
        if (emb_type == GGUF_TYPE_F32) {
            const float *er = (const float *)row;
            for (int st = 0; st < S; st++)
                memcpy(dst + (size_t)st*D, er, (size_t)D * sizeof(float));
        } else {
            dequantize_row_ex(emb_base, row, A.cur + (size_t)t*D, D, emb_type);
            for (int st = 0; st < S; st++)
                memcpy(dst + (size_t)st*D, A.cur + (size_t)t*D, (size_t)D * sizeof(float));
        }
    }

    /* Engram needs the (ngram-1) tokens PRECEDING each position, including
     * across a chunk boundary. The ring is written by the decode path at the
     * END of a token; do the same here, but write the whole chunk up front so
     * that token t can read its own predecessors (which for t>0 are inside
     * this chunk). Positions before start_pos come from the ring, i.e. from
     * the previous chunk. */
    const int ngram = c->dsv41_ple_ngram;
    for (int t = 0; t < nt; t++) {
        const int p = start_pos + t;
        if (s->dsv41_hist && p >= 0) s->dsv41_hist[p % DSV41_HIST_LEN] = tokens[t];
    }

    /* The residual is a copy of the embedding streams before layer 0. */
    memcpy(A.res, A.x, (size_t)nt*S*D * sizeof(float));
    if (qprobe_enabled()) {
        const int tp = qprobe_target_pos(), t = tp - start_pos;
        if (t >= 0 && t < nt) {
            qprobe_begin(qp_arch(m), "?", qp_prompt(m), c->vocab_size, tp);
            qprobe_named("embd", A.x + (size_t)t*S*D, D, tp);
        }
    }

    const dsv41_raw_cache_t raw_cache = {
        s->dsv41_kv_raw, c->dsv41_n_swa, c->head_dim, c->n_layers
    };

    float rope_built_fb = -1.0f;   /* base the A.rope_* tables currently hold */
    const int sel_cap = dsv41_sel_cap(c);
    for (int t = 0; A.sel && t < nt; t++) {                /* nothing published yet */
        int *mt = A.sel + (size_t)t * (3 + sel_cap);
        mt[0] = -1; mt[1] = -1; mt[2] = -1;
    }
    for (int il = 0; il < nl; il++) {
#ifdef PICOLM_VIZ
        /* Slot -> logical layer permutation and per-layer skipping, same as the
         * per-token path. The batched prefill must honour both or the viewer
         * would draw one order while the model computes another. */
        const int l = viz_layer_permute(il);
#else
        const int l = il;
#endif
        if (dsv41_stop_layer() >= 0 && l >= dsv41_stop_layer()) break;
        /* --benchmark: one pair per layer, is_prefill = 1. */
        BENCH_LAYER_START();
#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {           /* pass-through: streams unchanged */
            BENCH_LAYER_END(l, 1);
            continue;
        }
#endif
        const dsv41_layer_weights_t *dlw = &m->weights.dsv41[l];
        const layer_weights_t *lw = &m->weights.layers[l];
        const int ratio = c->dsv41_compress_ratios[l];

        /* RoPE tables for this layer. Compressed layers use the compression
         * base (160000) and NO scaling; the ratio-0 layers use rope_freq_base
         * (10000) with no scaling either. Same formula as the decode path.
         * The table depends only on the base, so it is built once per base per
         * call, not once per layer: it used to cost O(pos_hi) cosf/sinf pairs
         * in EVERY layer of EVERY chunk. Values are identical. */
        {
            const int pos_hi = start_pos + nt - 1;
            const float fb = (ratio != 0) ? c->dsv41_compress_rope_base
                                          : (float)c->rope_freq_base;
            if (fb != rope_built_fb) {
                const double _tr = prof ? dsv41_pf_now() : 0.0;
                const int half = rdim / 2;
                const float theta_scale = powf(fb, -2.0f / (float)rdim);
                const int pcap = dsv41_rope_pos_cap(c);
                for (int p = 0; p <= pos_hi && p < pcap; p++) {
                    float theta = (float)p;
                    for (int i = 0; i < half; i++) {
                        A.rope_cos[p*half + i] = cosf(theta);
                        A.rope_sin[p*half + i] = sinf(theta);
                        theta *= theta_scale;
                    }
                }
                rope_built_fb = fb;
                if (prof) g_pf_prof.rope_tab += dsv41_pf_now() - _tr;
            }
        }

        /* ---- Engram / PLE ------------------------------------------------
         *
         * This was MISSING from the batched prefill entirely: dsv41_engram_apply()
         * was only ever called from the per-token decode path, so layers 1 and 14
         * contributed no engram signal to a prefilled prompt while contributing it
         * during generation. Verified by the logits being bit-identical with and
         * without PICOLM_DSV41_NOENGRAM during prefill.
         *
         * Runs at the TOP of the layer, before the residual is snapshotted, as in
         * deepseek41.cpp:849-852. The n-gram hash needs this token plus its
         * (ngram-1) predecessors, which the caller has already recorded in
         * s->dsv41_hist for the whole chunk. */
        if (c->dsv41_n_ple_layers > 0 && !dsv41_noengram() && s->dsv41_hist) {
            int applied = 0;
            PFP_T(engram, applied = dsv41_engram_apply_batch(m, l, tokens, nt, start_pos,
                    s->dsv41_hist, A.x, A.comp, A.eng));
            /* Same as the per-token path: the reference snapshots `residual`
             * AFTER Engram (deepseek41.cpp:851-857), so this layer's attention
             * hc_post must mix into the post-Engram streams. A.res already
             * equals A.x at the top of every layer (both are set from the
             * previous layer's hc_post), so the copy is only needed when
             * Engram actually changed x. It used to run on EVERY layer. */
            if (applied) memcpy(A.res, A.x, NT*S*D * sizeof(float));
        }

        /* qprobe: the per-layer INPUT capture, AFTER engram and before hc_mix --
         * the same point as the per-token path and as deepseek41.cpp:857. */
        if (qprobe_enabled()) {
            const int tq = qprobe_pos - start_pos;
            if (tq >= 0 && tq < nt) {
                qprobe_begin(qp_arch(m), "?", qp_prompt(m), c->vocab_size, qprobe_pos);
                qp_hc_mean(A.scores, A.x + (size_t)tq*S*D, S, D);
                qprobe_layer(l, "in", A.scores, D, qprobe_pos);
            }
        }

        /* ============ attention sub-layer ============ */

        /* hc_mixes for the attention mix (batched matmul + per-token sinkhorn) */
        float *mix_pre  = A.apre;          /* [nt][S] this layer's attn pre */
        PFP_T(hc_mix, dsv41_pf_hc_mixes(m, dlw->hc_attn_fn, dlw->type_hc_attn_fn,
            dlw->hc_attn_base, dlw->hc_attn_scale,
            A.x, nt, mix_pre, A.post, A.comb, A.flat, A.mm));
        dsv41_pf_tap("hc_attn_mix", l, mix_pre, S, start_pos, nt, S);
        /* NOTE: only the FFN site emits hc_post_mix / hc_comb, matching where
         * the per-token path emits them. Emitting them at the attention site as
         * well makes qcmp.py compare the ATTENTION post-mix against the FFN
         * one (first occurrence wins) and reports a fake 4x divergence. */
        (void)lw;

        /* cur = hc_pre(x, pre_prev), or x[stream 0] on the first layer.
         * NOTE the V4.1 lag: the ATTENTION sub-layer collapses with the
         * PREVIOUS layer's ffn pre-mix (identity copy on layer 0). */
        PFP_T(hc_pre, do {
            if (l == 0) {
                for (int t = 0; t < nt; t++)
                    memcpy(A.cur + (size_t)t*D, A.x + (size_t)t*S*D, (size_t)D * sizeof(float));
            } else {
                dsv41_pf_hc_pre(A.x, A.pre_prev, A.cur, nt, S, D);
            }
            for (int t = 0; t < nt; t++)
                rmsnorm_weighted(A.cur + (size_t)t*D, (const float *)lw->attn_norm, D,
                                 c->rms_norm_eps);
        } while(0));

        /* --- batched projections: qr, q, kv --- */
        PFP_T(qproj, do {
            if (nt == 1) {
                matmul(A.qr, A.cur, dlw->attn_q_a, D, ql, dlw->type_attn_q_a);
            } else {
                matmul_batch(A.qr, A.cur, nt, dlw->attn_q_a, D, ql, dlw->type_attn_q_a);
            }
            for (int t = 0; t < nt; t++)
                rmsnorm_weighted(A.qr + (size_t)t*ql, dlw->attn_q_a_norm, ql, c->rms_norm_eps);
            if (nt == 1) {
                matmul(A.q, A.qr, dlw->attn_q_b, ql, nh*hd, dlw->type_attn_q_b);
                matmul(A.kv, A.cur, dlw->attn_kv, D, hd, dlw->type_attn_kv);
            } else {
                matmul_batch(A.q,  A.qr,  nt, dlw->attn_q_b, ql, nh*hd, dlw->type_attn_q_b);
                matmul_batch(A.kv, A.cur, nt, dlw->attn_kv,  D,  hd,    dlw->type_attn_kv);
            }
            for (int t = 0; t < nt; t++)
                rmsnorm_weighted(A.kv + (size_t)t*hd, dlw->attn_kv_a_norm, hd, c->rms_norm_eps);
        } while(0));

        /* tail-rope q and kv per token (absolute position drives the angle) */
        const double _trope = prof ? dsv41_pf_now() : 0.0;
        for (int t = 0; t < nt; t++) {
            const int p = start_pos + t;
            dsv41_rope_tail(A.q  + (size_t)t*nh*hd, nh, hd, nope, rdim, p,
                            A.rope_cos, A.rope_sin, 0);
            dsv41_rope_tail(A.kv + (size_t)t*hd, 1, hd, nope, rdim, p,
                            A.rope_cos, A.rope_sin, 0);
        }
        if (prof) g_pf_prof.qkv_rope += dsv41_pf_now() - _trope;
        dsv41_pf_tap("q", l, A.q, nh*hd, start_pos, nt, nh*hd);
        dsv41_pf_tap("kv", l, A.kv, hd, start_pos, nt, hd);
        dsv41_pf_tap("qr_norm", l, A.qr, ql, start_pos, nt, ql);
        dsv41_pf_tap("attn_norm", l, A.cur, D, start_pos, nt, D);

        /* --- compressor: batched projections, sequential pool ---------------
         * The wkv/wgate GEMMs are per token and batch cleanly; the state ring
         * and the block pool are advanced by absolute position, so they run
         * once per completed block, in order. */
        const double _tcomp = prof ? dsv41_pf_now() : 0.0;
        if (ratio > 0 && c->dsv41_kv_src[l] == l && !dsv41_pf_nocomp()) {
            float *st_kv = NULL, *st_sc = NULL;
            dsv41_state_layer_base(c, s, l, &st_kv, &st_sc);
            float *store = dsv41_comp_layer_base(c, s, l);
            if (st_kv && st_sc && store) {
                const int cap = dsv41_comp_cap(c, l);
                const int co = (ratio == 4) ? 2 : 1;
                const int width = co * hd;
                /* Reuse A.comp for the per-token (kv,score) staging: it is only
                 * a few thousand floats per token and the pool consumes one
                 * block at a time, so a per-chunk buffer is not warranted. */
                for (int t = 0; t < nt; t++) {
                    const int p = start_pos + t;
                    float *crow = store + (size_t)((p / ratio) % cap) * dsv41_comp_row_wide(c, l);
                    const int comp_pos = p + 1 - ratio;
                    dsv41_compressor_step(m, dlw, l, p, A.cur + (size_t)t*D,
                                          st_kv, st_sc, crow, comp_pos,
                                          A.rope_cos, A.rope_sin, A.comp);
                }
            }
        }

        if (prof) g_pf_prof.comp += dsv41_pf_now() - _tcomp;
        /* --- attention scoring: per token (see dsv41_attn_scores_one) --- */
        const double _tattn = prof ? dsv41_pf_now() : 0.0;
        for (int t = 0; t < nt; t++) {
            const int p = start_pos + t;
            const float *comp_row = NULL;
            int n_comp = 0, row_wide = hd;
            if (ratio > 0 && !dsv41_pf_nocomp()) {
                comp_row = dsv41_comp_layer_base(c, s, l);
                n_comp = (p + 1) / ratio;
                const int ccap = dsv41_comp_cap(c, c->dsv41_kv_src[l]);
                if (n_comp > ccap) n_comp = ccap;
                row_wide = dsv41_comp_row_wide(c, c->dsv41_kv_src[l]);
            }
            /* Store THIS token's key immediately before scoring it, exactly as
             * the per-token path does.
             *
             * The raw window is a RING indexed by pos % n_swa. Storing the
             * whole chunk up front looks equivalent and is not: positions p and
             * p+128 share a slot, so any chunk longer than n_swa (128) has a
             * token whose key is overwritten by a later token in the same chunk
             * BEFORE it is scored. That made the batched prefill diverge from
             * the per-token one as soon as the prompt crossed 128 tokens --
             * silently, since everything below it matched to 1e-7.
             *
             * The compressed stores do not have this problem: a compressed row
             * is written once its whole block is complete, and it is only read
             * by later positions (n_comp = (pos+1)/ratio never includes the
             * block a token belongs to while that block is still filling). */
            dsv41_raw_store((dsv41_raw_cache_t *)&raw_cache, l, p, A.kv + (size_t)t*hd);
            dsv41_sel_t tsel = { NULL, NULL, sel_cap };
            if (A.sel) {
                tsel.meta = A.sel + (size_t)t * (3 + sel_cap);
                tsel.rows = tsel.meta + 3;
            }
            dsv41_attn_scores_one(m, dlw, l, p,
                A.q + (size_t)t*nh*hd, A.qr + (size_t)t*ql, A.cur + (size_t)t*D,
                &raw_cache, comp_row, n_comp, row_wide,
                A.head + (size_t)t*nh*hd, A.comp, A.scores, A.scores_stride,
                A.soft_mass, A.rope_cos, A.rope_sin, A.sel ? &tsel : NULL, 0);
        }

        /* de-rope, then the grouped output projection (batched) */
        for (int t = 0; t < nt; t++)
            dsv41_rope_tail(A.head + (size_t)t*nh*hd, nh, hd, nope, rdim,
                            start_pos + t, A.rope_cos, A.rope_sin, 1);
        if (prof) g_pf_prof.attn += dsv41_pf_now() - _tattn;
        dsv41_pf_tap("attn_comp", l, A.head, nh*hd, start_pos, nt, nh*hd);
        PFP_T(outproj, dsv41_grouped_out(dlw, A.head, nt, D, nh, hd, og, ol, A.woa, A.gather, A.attn));
        dsv41_pf_tap("attn_out", l, A.attn, D, start_pos, nt, D);

        /* x = hc_post(attn_out, residual, attn post, attn comb) */
        PFP_T(hc_post, do {
            dsv41_pf_hc_post(A.attn, A.res, A.post, A.comb, A.x, nt, S, D);
            memcpy(A.res, A.x, NT*S*D * sizeof(float));
        } while(0));

        /* ============ FFN sub-layer ============ */
        /* ffn_mix from the post-attention streams; its pre is the lag vector
         * the NEXT layer's attention sub-layer collapses with. */
        PFP_T(hc_mix, dsv41_pf_hc_mixes(m, dlw->hc_ffn_fn, dlw->type_hc_ffn_fn,
            dlw->hc_ffn_base, dlw->hc_ffn_scale,
            A.x, nt, A.pre_prev, A.post, A.comb, A.flat, A.mm));
        /* Same sites as the per-token path: hc_post_mix/hc_comb are the FFN
         * sub-layer's mix here, and hc_ffn_pre is the *result* of hc_pre. */
        dsv41_pf_tap("hc_post_mix", l, A.post, S, start_pos, nt, S);
        dsv41_pf_tap("hc_comb", l, A.comb, S*S, start_pos, nt, S*S);
        dsv41_pf_tap("hc_ffn_pre", l, A.pre_prev, S, start_pos, nt, S);

        /* cur = hc_pre(x, apre) -- THIS layer's attention pre-mix (V4.1 lag) */
        PFP_T(hc_pre, do {
            dsv41_pf_hc_pre(A.x, A.apre, A.cur, nt, S, D);
            for (int t = 0; t < nt; t++)
                rmsnorm_weighted(A.cur + (size_t)t*D, (const float *)lw->post_attn_norm,
                                 D, c->rms_norm_eps);
        } while(0));

        dsv41_pf_tap("ffn_norm", l, A.cur, D, start_pos, nt, D);
        if (!dsv41_noffn()) {
            PFP_T(moe, dsv41_pf_moe(m, lw, dlw, l, A.cur, A.ffn, nt, A.moe, start_pos));
        } else {
            memset(A.ffn, 0, NT*D * sizeof(float));
        }

        dsv41_pf_tap("ffn_out", l, A.ffn, D, start_pos, nt, D);
        PFP_T(hc_post, do {
            dsv41_pf_hc_post(A.ffn, A.res, A.post, A.comb, A.x, nt, S, D);
            memcpy(A.res, A.x, NT*S*D * sizeof(float));
        } while(0));

#ifdef PICOLM_VIZ
        /* Push the whole batch's mean-reduced activations, one column per
         * token. DSV4.1 has S residual streams and viz wants one D-wide row per
         * token, so reduce to the stream mean -- the same reduction qp_hc_mean()
         * performs on the per-token path (it cannot be called here because it
         * assumes a single token's [S][D] block, while these rows are strided by
         * S*D). A.attn is idle at this point (it held the attention output,
         * already consumed by hc_post above), so reusing it avoids growing the
         * arena by another [nt][D] block. */
        if (viz_active()) {
            const float inv_s = 1.0f / (float)S;
            for (int t = 0; t < nt; t++) {
                const float *xs = A.x + (size_t)t*S*D;
                float *rb = A.attn + (size_t)t*D;
                for (int d = 0; d < D; d++) {
                    float acc = 0.0f;
                    for (int si = 0; si < S; si++) acc += xs[(size_t)si*D + d];
                    rb[d] = acc * inv_s;
                }
            }
            viz_push_batch(l, start_pos, A.attn, nt, D);
        }
#endif
        BENCH_LAYER_END(l, 1);
    }

    /* ---- final collapse + LM head, last token only ---- */
    {
        const int tl = nt - 1;
        float *last = A.cur;
        if (nl > 0 && !(dsv41_stop_layer() >= 0 && 0 >= dsv41_stop_layer())) {
            dsv41_pf_hc_pre(A.x + (size_t)tl*S*D, A.pre_prev + (size_t)tl*S,
                            last, 1, S, D);
        } else {
            memcpy(last, A.x + (size_t)tl*S*D, (size_t)D * sizeof(float));
        }
        rmsnorm_weighted(last, (const float *)m->weights.output_norm, D, c->rms_norm_eps);
        if (logits_out) {
            matmul(logits_out, last, m->weights.output, D, c->vocab_size,
                   m->weights.type_output);
            if (qprobe_enabled()) {
                qprobe_begin(qp_arch(m), "?", qp_prompt(m), c->vocab_size, qprobe_pos);
                qprobe_final(last, D, qprobe_pos);
                qprobe_logits(logits_out, c->vocab_size, qprobe_pos);
                qprobe_end();
            }
        }
        if (prof && --g_pf_prof_depth == 0) {
            const double tot = dsv41_pf_now() - t_all0;
            const dsv41_pf_prof_t *p = &g_pf_prof;
            const double sum = p->hc_mix + p->hc_pre + p->qproj + p->qkv_rope
                             + p->comp + p->attn + p->outproj + p->hc_post + p->moe + p->norm
                             + p->engram + p->rope_tab;
            fprintf(stderr,
                "[dsv41 pf prof] %d tok, %.1f ms  |  hc_mix %.0f  hc_pre+norm %.0f  "
                "qproj %.0f  qkv_rope %.0f  comp %.0f  attn %.0f  outproj %.0f  "
                "hc_post %.0f  moe %.0f  engram %.0f  rope_tab %.0f  [idx %.0f, inside attn]  (sum %.0f, rest %.0f)\n",
                nt, tot*1e3, p->hc_mix*1e3, p->hc_pre*1e3, p->qproj*1e3,
                p->qkv_rope*1e3, p->comp*1e3, p->attn*1e3, p->outproj*1e3,
                p->hc_post*1e3, p->moe*1e3, p->engram*1e3, p->rope_tab*1e3, p->idx*1e3,
                sum*1e3, (tot-sum)*1e3);
        } else if (prof) {
            g_pf_prof_depth--;
        }
        /* NULL means FAILURE to the callers (they fall back to the per-token
         * path). A chunk that is not the last one is called with logits_out ==
         * NULL because no logits are wanted -- returning logits_out here made
         * every such chunk look like a failure, so every full chunk of a long
         * prompt was computed TWICE: batched, then again token by token at
         * decode speed. Success without logits is s->logits (unused). */
        return logits_out ? logits_out : s->logits;
    }
}

float *model_forward_prefill_dsv41(const model_t *m, const int *tokens,
    int n_tok, int start_pos, float *logits_out, run_state_t *s)
{
    if (n_tok <= 0) return s->logits;

    /* Chunk long prompts. The compressor state and the KV ring are indexed by
     * absolute position, so a chunk boundary needs no fixup -- but the engram
     * history ring must be complete for each token's predecessors, and the
     * loop above writes the whole chunk before any token reads it, so a chunk
     * boundary is only safe when the previous chunk was itself written. That
     * holds because chunks run in order. */
    const int maxb = dsv41_pf_max_tokens();
    float *ret = NULL;
    while (n_tok > maxb) {
        ret = dsv41_prefill_batched(m, tokens, maxb, start_pos, NULL, s);
        if (!ret) ret = dsv41_prefill_tokenwise(m, tokens, maxb, start_pos, NULL, s);
        tokens += maxb; start_pos += maxb; n_tok -= maxb;
    }

    static int no_batch = -1;
    if (no_batch < 0) no_batch = getenv("PICOLM_DSV41_NO_BATCH") ? 1 : 0;
    if (no_batch || n_tok == 1 || !s->dsv41_pf || n_tok > s->dsv41_pf_nt) {
        ret = dsv41_prefill_tokenwise(m, tokens, n_tok, start_pos, logits_out, s);
    } else {
        ret = dsv41_prefill_batched(m, tokens, n_tok, start_pos, logits_out, s);
        if (!ret) ret = dsv41_prefill_tokenwise(m, tokens, n_tok, start_pos, logits_out, s);
    }
    return ret;
}
