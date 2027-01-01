#include "model.h"
#include "tensor.h"
#include "quant.h"
#include "model_internal.h"
#ifdef PICOLM_VIZ
#include "viz.h"
#endif
#include <stdio.h>
#include <stdlib.h>
#ifdef PICOLM_GPU
#ifdef PICOLM_CUDA
#include <cuda_profiler_api.h>
#endif
#endif
/* DJGPP: no alloca.h needed, uses __builtin_alloca */
#if !defined(_WIN32) && !defined(__DJGPP__) && !defined(__FreeBSD__)
#include <alloca.h>
#endif
#include <string.h>
#include <math.h>
#include <assert.h>
#include <time.h>   /* clock_gettime / CLOCKS_PER_SEC for ssm_now_ms() */

/* ===========================================================================
 * Persistent SSM prefill scratch pool
 * ---------------------------------------------------------------------------
 * ssm_prefill_layer() used to malloc()/free() a set of n_tokens-scaled
 * work buffers on *every layer of every ubatch* (ssm_buf, vd_buf, pbuf,
 * xb_q8_batch, ...). Qwen3.6-27B prefill runs 48 SSM layers per ubatch, so
 * that is ~2 GB of alloc/free churn per 256-token ubatch -- and worse, once
 * any single request grows past glibc's M_MMAP_THRESHOLD cap (32 MB), glibc
 * stops serving it from the reusable heap and mmap()/munmap()s the whole
 * region on every call, refaulting it from zero pages each time.
 *
 * That cliff is visible in --benchmark-live: raising the ubatch from 256 to
 * 512 pushed ssm_buf from 42 MB to 85 MB, and SSM minor faults per layer went
 * 2,910 -> 34,095 (11.7x for a 2x batch) while SSM layer time went
 * 137 ms -> 314 ms. The SSM layers are the only place this happens: the
 * full-attention path faults *down* per token (28.3 -> 24.1) and scales
 * perfectly linearly (1.98x for 2x tokens).
 *
 * This pool keeps one buffer per logical slot and only re-allocates when a
 * slot needs to grow, so after the first ubatch the pages stay mapped and
 * touched: zero faults, zero allocator traffic. Contents are never assumed
 * to be preserved across calls (every user writes before reading), so the
 * pool is just a size-keyed cache, not a real arena.
 *
 * Sizes are exact-fit: a slot whose cached size is already >= the request is
 * reused as-is. Because n_tokens only takes a handful of distinct values in
 * practice (prompt chunks + the 1-token gen path), this converges
 * immediately.
 * =========================================================================== */
#define SSM_SCRATCH_SLOTS 10

typedef struct {
    void  *ptr;
    size_t cap;   /* bytes currently mapped for this slot */
} ssm_scratch_slot_t;

/* Indexed by the SSM_SCR_* enum below. Never freed: intentionally lives for
 * the process lifetime, like the other model-level scratch buffers. */
static ssm_scratch_slot_t g_ssm_scratch[SSM_SCRATCH_SLOTS];

/* Logical slots. Keep in sync with the uses in ssm_prefill_layer(). */
enum {
    SSM_SCR_VD      = 0,  /* gated-norm scratch, n_tokens * value_dim  */
    SSM_SCR_BUF     = 1,  /* ssm_xb + qkv + z + conv, n_tokens*per_tok */
    SSM_SCR_PBUF    = 2,  /* conv1d ring, (n_state_rows + n_tokens)*conv_dim */
    SSM_SCR_ALPHA   = 3,  /* n_tokens * n_v_heads */
    SSM_SCR_BETA    = 4,  /* n_tokens * n_v_heads */
    SSM_SCR_Q8      = 5,  /* n_tokens * (dim/32) * 34 (Q8_0 x)  */
    SSM_SCR_Q8D     = 6,  /* n_tokens * (dim/32) floats (deltas) */
    SSM_SCR_OUT     = 7,  /* d_state * n_v_heads (per-head ssm output) */
    SSM_SCR_SMOUT   = 8,  /* n_tokens * dim (ssm_out projection result) */
    SSM_SCR_FOGGUF  = 9,  /* n_tokens * value_dim (gated-norm -> ssm_out input) */
};

/* Get a reusable buffer of at least `bytes` for logical slot `slot`.
 * Returns NULL on OOM (callers keep their existing error handling). The
 * returned memory is uninitialised -- every user writes before reading. */
static void *ssm_scratch_get(int slot, size_t bytes) {
    if (slot < 0 || slot >= SSM_SCRATCH_SLOTS || bytes == 0) return NULL;
    ssm_scratch_slot_t *s = &g_ssm_scratch[slot];
    if (s->ptr != NULL && s->cap >= bytes) {
        return s->ptr;
    }
    /* Round up to a 2 MiB granularity so small prompt-length variations
     * (e.g. 511 vs 512) do not each trigger a fresh mapping, and so the
     * mapping is eligible for THP backing. */
    const size_t gran = 2u * 1024u * 1024u;
    size_t want = (bytes + gran - 1) & ~(gran - 1);
    /* malloc, not realloc: growth happens only a couple of times per run
     * (once when the first big ubatch arrives), and realloc would copy the
     * whole old block for no reason -- the contents are dead anyway. */
    void *p = malloc(want);
    if (p == NULL) {
        /* keep the old block if it still fits the request */
        return (s->ptr != NULL && s->cap >= bytes) ? s->ptr : NULL;
    }
    free(s->ptr);
    s->ptr = p;
    s->cap = want;
    /* Touch the first page of each 2 MiB chunk so the mapping is populated
     * up-front rather than faulting in the middle of the conv1d/GEMM loop.
     * This is the whole point of the pool: pay the fault once, not per layer. */
    for (size_t off = 0; off < want; off += 4096u) {
        ((volatile char *)p)[off] = 0;
    }
    return s->ptr;
}

/* Vectorized exp/silu helpers for SSM prefill.
 * Replaces ~600M scalar expf() calls per 771-token prefill on Qwen3.6-27B
 * (steps 4/6/8 in ssm_prefill_layer) with AVX2/FMA 8-lane path. */
#if defined(PICOLM_AVX512) || defined(PICOLM_AVX)
#include <immintrin.h>
#endif
#if defined(PICOLM_HAVE_EXP256)
static inline void ssm_silu_vec(float *x, int size) {
    int i = 0;
    const __m256 one = _mm256_set1_ps(1.0f);
    for (; i + 7 < size; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        __m256 e = picolm_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), v));
        _mm256_storeu_ps(x + i, _mm256_div_ps(v, _mm256_add_ps(one, e)));
    }
    for (; i < size; i++) x[i] = x[i] / (1.0f + expf(-x[i]));
}
static inline void ssm_exp_neg_vec(float *x, int size) {
    /* x[i] = exp(-x[i]) */
    int i = 0;
    for (; i + 7 < size; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        _mm256_storeu_ps(x + i, picolm_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), v)));
    }
    for (; i < size; i++) x[i] = expf(-x[i]);
}
#endif

#ifdef PICOLM_GPU
#include "backend_gpu.h"
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef PICOLM_NEON
#include <arm_neon.h>
#endif

#ifdef PICOLM_VIZ
#include "viz.h"
#endif

/* Benchmark: GPU prefill path needs the same per-layer timing as CPU prefill.
 * The callback and user data are defined in model_core.c. */
extern bench_layer_cb_t g_bench_cb;
extern void *g_bench_user_data;

/* Monotonic milliseconds, private to this translation unit.
 *
 * This used to be `double get_time_ms(void);`, using the definition from
 * picolm.c. That linked fine for the main binary but broke every test target
 * that compiles model_ssm.c without picolm.c -- test_glm5_dsa, for instance --
 * with "undefined reference to get_time_ms". The symbol is only used for the
 * optional profiling below, so it does not justify a cross-TU dependency:
 * define a local copy instead. Keep it `static` and differently named from
 * get_time_ms() so the test files that do define their own get_time_ms() do
 * not collide with this one.
 *
 * Deliberately does NOT use QueryPerformanceCounter on _WIN32: unlike picolm.c,
 * this translation unit does not include <windows.h>, so LARGE_INTEGER and
 * friends are undeclared and the MinGW build fails with "unknown type name
 * 'LARGE_INTEGER'". clock() is monotonic, needs only <time.h>, and is accurate
 * enough for the optional per-step profiling this feeds. */
static double ssm_now_ms(void) {
#if defined(CLOCK_MONOTONIC) && !defined(_WIN32)
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return (double)ts.tv_sec * 1000.0 + (double)ts.tv_nsec / 1e6;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC * 1000.0;
#endif
}

#ifdef PICOLM_GPU
static void _gpu_bench_emit(int l, int is_prefill, double elapsed_ms, long minflt, long majflt) {
    if (!g_bench_cb) return;
    g_bench_cb(l, is_prefill, elapsed_ms, minflt, majflt, g_bench_user_data);
}
#endif

/* SSM verification debug: guarded by compile-time PICOLM_SSM_VERIFY define or runtime env var.
 * When undefined, checks getenv for runtime toggle. */
#ifdef PICOLM_SSM_VERIFY
#define _SSM_DBG 1
#else
#define _SSM_DBG (getenv("PICOLM_SSM_DBG")&&getenv("PICOLM_SSM_DBG")[0]!=0)
#endif


/* ================================================================
 * SSM forward pass helpers (Qwen3.5)
 * ================================================================ */

#ifdef DEBUG_SSM
static void dbg_vec(const char *tag, float *v, int n, int max_print) {
    int p = n < max_print ? n : max_print;
    for (int i = 0; i < p; i++) fprintf(stderr, "%.6f ", v[i]);
    fprintf(stderr, "\n");
}
#endif

/* Qwen3.5 GGUF v-head reordering (all v-head-indexed tensors).
 *
 * The GGUF converter reorders via _reorder_v_heads: a simple transpose.
 *   Sequential: [k0v0, k0v1, k0v2, ..., k1v0, ...]
 *   GGUF:       [v0*k, v1*k, ..., vn_vpk-1*k] for each k group
 *   GGUF_index = v * n_k + k  where  k = h / n_vpk,  v = h % n_vpk
 *
 * This applies uniformly to ALL v-head-indexed tensors:
 *   attn_gate_ssm, attn_qkv V portion, ssm_conv1d V channels,
 *   ssm_alpha, ssm_beta, ssm_out columns, dt_bias, ssm_a.
 */

/* ---- SSM per-head task (threaded state recurrence) ----
 * Each of the n_v_heads has its own independent [d_state x d_state]
 * state block.  tensor_parallel_for dispatches one head per task.
 *
 * Layout note: ssm_state is stored [n_v_heads][d_state][d_state]
 * (row = contracted dim, col = output dim) with the row index being
 * the dimension summed over in sk/output.  This means sk and output
 * scan column-wise against row-major storage (stride d_state per
 * element).  The expert03 insight was that flipping the loop order
 * to row-outer makes all four steps (decay/sk/update/output)
 * contiguous.  However, the state matrix is shared with the
 * batched prefill path which assumes the original layout, so we
 * keep the existing layout here and instead compute the recurrence
 * with row-major access: d1-outer loop, d2-inner, which is still
 * reasonably cache-friendly for d_state=128. */
typedef struct {
    float *state;               /* [n_v_heads][d_state][d_state] */
    const float *q_conv, *k_conv; /* [n_k_heads][d_state], head-major */
    const float *v_conv;         /* [n_v_heads][head_v_dim], head-major */
    const float *gate_exp, *beta; /* [n_v_heads] */
    float *ssm_output;           /* [d_state][n_v_heads], dim-major */
    int d_state, head_v_dim, n_v_heads, repeat;
    int n_k_heads;               /* for the tiled v-head -> k-head pairing */
} ssm_head_ctx_t;

static void ssm_head_task(int h, void *ctxp) {
    ssm_head_ctx_t *ctx = (ssm_head_ctx_t *)ctxp;
    int d_state = ctx->d_state;
    int n_v_heads = ctx->n_v_heads;
    assert(d_state <= 256 && "ssm_head_task: stack scratch too large");
    /* The recurrence runs one independent slot per *value* dimension: the
     * state is [head_v_dim][d_state] with one rank-1 update per slot, so the
     * row count is head_v_dim, not d_state. They are equal for every shipped
     * Qwen (v_head_dim == state_size == 128); the kernel loops below used to
     * step by d_state, which silently skipped (head_v_dim < d_state) or
     * overflowed (head_v_dim > d_state) the state block. */
    const int n_rows = ctx->head_v_dim;

    /* State block stride is head_v_dim * d_state, matching ssm_chunk_head_task
     * (which uses `ctx->state + h * hv * d`). Writing h * d_state * d_state
     * instead is only equivalent while head_v_dim == d_state, which holds for
     * every shipped Qwen (both 128) but would mis-address the state block for
     * any model where they differ. */
    float *st = ctx->state + (size_t)h * (size_t)n_rows * d_state;
    float ge = ctx->gate_exp[h];
    /* v-head -> k-head pairing. Grouped (GQA-style), which is what the
     * reference does: heads [r*g, r*g+g) all read k-head r.
     *
     * notes/picolm/qwen36_architecture.md claims the pairing is "TILED"
     * (h % n_k_heads) and that using h / repeat was the primary Qwen3.6-27B
     * bug. Measurements against the ik oracle (tools/qwen-oracle, identical
     * token ids, logit dump per position) say the opposite: on the real
     * Qwen3.6-27B-Q8_0_R8
     *     h / repeat       cos vs ik >= 0.989 at every position, top-1 matches
     *     h % n_k_heads    cos 0.5..0.8, top-1 wrong from position 4 on
     * so the note is wrong and the grouped formula stays. For Qwen3.6-27B the
     * SSM head counts are n_k_heads = ssm.group_count = 16 and
     * n_v_heads = ssm.time_step_rank = 48, so repeat = 3 and `h / repeat`
     * stays in range (max k-head 15). (attention.head_count = 24 /
     * head_count_kv = 4 are the *full-attention* heads -- not these.)
     *
     * TODO(ssm-vhead-pairing-coverage): that measurement was made on
     * Qwen3.6-27B only (repeat = 3). The pairing rule has NOT been verified on
     * a model with a different repeat ratio -- in particular repeat == 1
     * (n_v_heads == n_k_heads, where grouped and tiled are indistinguishable)
     * and repeat > 3. Since the two formulas disagree exactly when repeat > 1,
     * and Qwen3.5-4B has n_v_heads = 48 / n_k_heads = 16 as well, every model
     * on hand may share the same coincidence. Check against the ik oracle on a
     * Qwen variant with a different group_count before trusting `h / repeat`
     * universally. The related v-head *weight* permutation
     * (qwen35_vhead_gguf, `(h%n_vpk)*n_k + h/n_vpk`) is a separate concern and
     * is applied twice in prefill, composing to the identity -- see the note
     * in ssm_prefill_layer step 9. */
    int kh = h / ctx->repeat;
    const float *qh = ctx->q_conv + (size_t)kh * d_state;
    const float *khv = ctx->k_conv + (size_t)kh * d_state;
    const float *vh = ctx->v_conv + (size_t)h * ctx->head_v_dim;
    float bh = ctx->beta[h];

#ifdef PICOLM_AVX512
    /* ---- AVX-512 vectorized recurrence ----
     * Process 4 rows of the d_state x d_state state matrix simultaneously.
     * Each __m512 holds 16 floats. For d_state=128: 8 vector lanes per row,
     * 4 rows processed at once = 32 vector registers for the matrix.
     *
     * Layout: st[h] is [d_state][d_state] row-major.
     * We process 4 consecutive rows (r, r+1, r+2, r+3) together. */
    {
        int nr = n_rows / 4; /* number of 4-row groups */
        __m512 ge_v = _mm512_set1_ps(ge);
        int d16 = d_state / 16; /* number of 16-float vector lanes per row */

        for (int g = 0; g < nr; g++) {
            int base = g * 4; /* row base in this group */
            /* Load 4 rows x d16 vectors = 4*d128 floats for this group */

            /* Phase 1: Decay + sk computation */
            /* sk[4 rows][16 lanes] = sum over columns: st[4r][c] * k[c] */
            __m512 sk0 = _mm512_setzero_ps(), sk1 = _mm512_setzero_ps();
            __m512 sk2 = _mm512_setzero_ps(), sk3 = _mm512_setzero_ps();

            for (int v = 0; v < d16; v++) {
                int col_base = v * 16;
                /* Load k[col_base..col_base+15] broadcast to decay/multiply */
                __m512 kv = _mm512_loadu_ps(khv + col_base);

                /* Row 0: decay + accumulate sk */
                __m512 r0 = _mm512_loadu_ps(st + base * d_state + col_base);
                r0 = _mm512_mul_ps(r0, ge_v);
                _mm512_storeu_ps(st + base * d_state + col_base, r0);
                sk0 = _mm512_fmadd_ps(r0, kv, sk0);

                /* Row 1 */
                __m512 r1 = _mm512_loadu_ps(st + (base+1) * d_state + col_base);
                r1 = _mm512_mul_ps(r1, ge_v);
                _mm512_storeu_ps(st + (base+1) * d_state + col_base, r1);
                sk1 = _mm512_fmadd_ps(r1, kv, sk1);

                /* Row 2 */
                __m512 r2 = _mm512_loadu_ps(st + (base+2) * d_state + col_base);
                r2 = _mm512_mul_ps(r2, ge_v);
                _mm512_storeu_ps(st + (base+2) * d_state + col_base, r2);
                sk2 = _mm512_fmadd_ps(r2, kv, sk2);

                /* Row 3 */
                __m512 r3 = _mm512_loadu_ps(st + (base+3) * d_state + col_base);
                r3 = _mm512_mul_ps(r3, ge_v);
                _mm512_storeu_ps(st + (base+3) * d_state + col_base, r3);
                sk3 = _mm512_fmadd_ps(r3, kv, sk3);
            }

            /* Horizontal reduce sk (sum across 16 lanes per __m512) */
            float sk0s = _mm512_reduce_add_ps(sk0);
            float sk1s = _mm512_reduce_add_ps(sk1);
            float sk2s = _mm512_reduce_add_ps(sk2);
            float sk3s = _mm512_reduce_add_ps(sk3);

            /* Phase 2: Compute delta = (v - sk) * beta */
            float d0 = (vh[base + 0] - sk0s) * bh;
            float d1 = (vh[base + 1] - sk1s) * bh;
            float d2 = (vh[base + 2] - sk2s) * bh;
            float d3 = (vh[base + 3] - sk3s) * bh;

            __m512 d0v = _mm512_set1_ps(d0);
            __m512 d1v = _mm512_set1_ps(d1);
            __m512 d2v = _mm512_set1_ps(d2);
            __m512 d3v = _mm512_set1_ps(d3);

            /* Phase 3: State update + output computation
             * state[r][c] += k[c] * d[r]  (rank-1 update)
             * output[r] = sum_c state[r][c] * q[c] */
            __m512 out0 = _mm512_setzero_ps(), out1 = _mm512_setzero_ps();
            __m512 out2 = _mm512_setzero_ps(), out3 = _mm512_setzero_ps();

            for (int v = 0; v < d16; v++) {
                int col_base = v * 16;
                __m512 kv = _mm512_loadu_ps(khv + col_base);
                __m512 qv = _mm512_loadu_ps(qh + col_base);

                /* Row 0: update state + accumulate output */
                __m512 r0 = _mm512_loadu_ps(st + base * d_state + col_base);
                r0 = _mm512_fmadd_ps(kv, d0v, r0);
                _mm512_storeu_ps(st + base * d_state + col_base, r0);
                out0 = _mm512_fmadd_ps(r0, qv, out0);

                /* Row 1 */
                __m512 r1 = _mm512_loadu_ps(st + (base+1) * d_state + col_base);
                r1 = _mm512_fmadd_ps(kv, d1v, r1);
                _mm512_storeu_ps(st + (base+1) * d_state + col_base, r1);
                out1 = _mm512_fmadd_ps(r1, qv, out1);

                /* Row 2 */
                __m512 r2 = _mm512_loadu_ps(st + (base+2) * d_state + col_base);
                r2 = _mm512_fmadd_ps(kv, d2v, r2);
                _mm512_storeu_ps(st + (base+2) * d_state + col_base, r2);
                out2 = _mm512_fmadd_ps(r2, qv, out2);

                /* Row 3 */
                __m512 r3 = _mm512_loadu_ps(st + (base+3) * d_state + col_base);
                r3 = _mm512_fmadd_ps(kv, d3v, r3);
                _mm512_storeu_ps(st + (base+3) * d_state + col_base, r3);
                out3 = _mm512_fmadd_ps(r3, qv, out3);
            }

            /* Horizontal reduce output */
            ctx->ssm_output[(size_t)base * n_v_heads + h] = _mm512_reduce_add_ps(out0);
            ctx->ssm_output[(size_t)(base+1) * n_v_heads + h] = _mm512_reduce_add_ps(out1);
            ctx->ssm_output[(size_t)(base+2) * n_v_heads + h] = _mm512_reduce_add_ps(out2);
            ctx->ssm_output[(size_t)(base+3) * n_v_heads + h] = _mm512_reduce_add_ps(out3);
        }
    }
#elif defined(PICOLM_AVX2) || defined(PICOLM_AVX)
    /* ---- AVX2/AVX vectorized recurrence ----
     * Process 4 rows of the d_state x d_state state matrix simultaneously.
     * Each __m256 holds 8 floats. For d_state=128: 16 vector lanes per row,
     * 4 rows processed at once = 64 vector registers for the matrix.
     *
     * Layout: st[h] is [d_state][d_state] row-major.
     * We process 4 consecutive rows (r, r+1, r+2, r+3) together.
     *
     * FMA256 macro: uses _mm256_fmadd_ps when FMA3 is available,
     * falls back to mul+add for AVX-only CPUs without FMA (e.g. Sandy Bridge). */
#ifdef PICOLM_FMA
    #define FMA256(a,b,c) _mm256_fmadd_ps((a),(b),(c))
#else
    #define FMA256(a,b,c) _mm256_add_ps(_mm256_mul_ps((a),(b)),(c))
#endif

    {
        int nr = n_rows / 4; /* number of 4-row groups */
        __m256 ge_v = _mm256_set1_ps(ge);
        int d8 = d_state / 8; /* number of 8-float vector lanes per row */

        for (int g = 0; g < nr; g++) {
            int base = g * 4; /* row base in this group */

            /* Phase 1: Decay + sk computation */
            __m256 sk0 = _mm256_setzero_ps(), sk1 = _mm256_setzero_ps();
            __m256 sk2 = _mm256_setzero_ps(), sk3 = _mm256_setzero_ps();

            for (int v = 0; v < d8; v++) {
                int col_base = v * 8;
                __m256 kv = _mm256_loadu_ps(khv + col_base);

                /* Row 0 */
                __m256 r0 = _mm256_loadu_ps(st + base * d_state + col_base);
                r0 = _mm256_mul_ps(r0, ge_v);
                _mm256_storeu_ps(st + base * d_state + col_base, r0);
                sk0 = FMA256(r0, kv, sk0);

                /* Row 1 */
                __m256 r1 = _mm256_loadu_ps(st + (base+1) * d_state + col_base);
                r1 = _mm256_mul_ps(r1, ge_v);
                _mm256_storeu_ps(st + (base+1) * d_state + col_base, r1);
                sk1 = FMA256(r1, kv, sk1);

                /* Row 2 */
                __m256 r2 = _mm256_loadu_ps(st + (base+2) * d_state + col_base);
                r2 = _mm256_mul_ps(r2, ge_v);
                _mm256_storeu_ps(st + (base+2) * d_state + col_base, r2);
                sk2 = FMA256(r2, kv, sk2);

                /* Row 3 */
                __m256 r3 = _mm256_loadu_ps(st + (base+3) * d_state + col_base);
                r3 = _mm256_mul_ps(r3, ge_v);
                _mm256_storeu_ps(st + (base+3) * d_state + col_base, r3);
                sk3 = FMA256(r3, kv, sk3);
            }

            float sk0s = hreduce256_ps(sk0);
            float sk1s = hreduce256_ps(sk1);
            float sk2s = hreduce256_ps(sk2);
            float sk3s = hreduce256_ps(sk3);

            /* Phase 2: Compute delta = (v - sk) * beta */
            float d0 = (vh[base + 0] - sk0s) * bh;
            float d1 = (vh[base + 1] - sk1s) * bh;
            float d2 = (vh[base + 2] - sk2s) * bh;
            float d3 = (vh[base + 3] - sk3s) * bh;

            __m256 d0v = _mm256_set1_ps(d0);
            __m256 d1v = _mm256_set1_ps(d1);
            __m256 d2v = _mm256_set1_ps(d2);
            __m256 d3v = _mm256_set1_ps(d3);

            /* Phase 3: State update + output computation */
            __m256 out0 = _mm256_setzero_ps(), out1 = _mm256_setzero_ps();
            __m256 out2 = _mm256_setzero_ps(), out3 = _mm256_setzero_ps();

            for (int v = 0; v < d8; v++) {
                int col_base = v * 8;
                __m256 kv = _mm256_loadu_ps(khv + col_base);
                __m256 qv = _mm256_loadu_ps(qh + col_base);

                /* Row 0 */
                __m256 r0 = _mm256_loadu_ps(st + base * d_state + col_base);
                r0 = FMA256(kv, d0v, r0);
                _mm256_storeu_ps(st + base * d_state + col_base, r0);
                out0 = FMA256(r0, qv, out0);

                /* Row 1 */
                __m256 r1 = _mm256_loadu_ps(st + (base+1) * d_state + col_base);
                r1 = FMA256(kv, d1v, r1);
                _mm256_storeu_ps(st + (base+1) * d_state + col_base, r1);
                out1 = FMA256(r1, qv, out1);

                /* Row 2 */
                __m256 r2 = _mm256_loadu_ps(st + (base+2) * d_state + col_base);
                r2 = FMA256(kv, d2v, r2);
                _mm256_storeu_ps(st + (base+2) * d_state + col_base, r2);
                out2 = FMA256(r2, qv, out2);

                /* Row 3 */
                __m256 r3 = _mm256_loadu_ps(st + (base+3) * d_state + col_base);
                r3 = FMA256(kv, d3v, r3);
                _mm256_storeu_ps(st + (base+3) * d_state + col_base, r3);
                out3 = FMA256(r3, qv, out3);
            }

            /* Horizontal reduce output */
            ctx->ssm_output[(size_t)base * n_v_heads + h] = hreduce256_ps(out0);
            ctx->ssm_output[(size_t)(base+1) * n_v_heads + h] = hreduce256_ps(out1);
            ctx->ssm_output[(size_t)(base+2) * n_v_heads + h] = hreduce256_ps(out2);
            ctx->ssm_output[(size_t)(base+3) * n_v_heads + h] = hreduce256_ps(out3);
        }
    }
#elif defined(PICOLM_NEON)
    /* ---- NEON vectorized recurrence ----
     * Process 4 rows of the d_state x d_state state matrix simultaneously.
     * Each float32x4_t holds 4 floats. For d_state=128: 32 vector lanes per row,
     * 4 rows processed at once = 128 vector registers for the matrix.
     *
     * Layout: st[h] is [d_state][d_state] row-major.
     * We process 4 consecutive rows (r, r+1, r+2, r+3) together.
     *
     * NEON always has FP32 FMA via vmlaq_f32. */
    {
        int nr = d_state / 4; /* number of 4-row groups */
        float32x4_t ge_v = vdupq_n_f32(ge);
        int d4 = d_state / 4; /* number of 4-float vector lanes per row */

        for (int g = 0; g < nr; g++) {
            int base = g * 4; /* row base in this group */

            /* Phase 1: Decay + sk computation */
            float32x4_t sk0 = vdupq_n_f32(0);
            float32x4_t sk1 = vdupq_n_f32(0);
            float32x4_t sk2 = vdupq_n_f32(0);
            float32x4_t sk3 = vdupq_n_f32(0);

            for (int v = 0; v < d4; v++) {
                int col_base = v * 4;
                float32x4_t kv = vld1q_f32(khv + col_base);

                /* Row 0 */
                float32x4_t r0 = vld1q_f32(st + base * d_state + col_base);
                r0 = vmulq_f32(r0, ge_v);
                vst1q_f32(st + base * d_state + col_base, r0);
                sk0 = vmlaq_f32(sk0, r0, kv);

                /* Row 1 */
                float32x4_t r1 = vld1q_f32(st + (base+1) * d_state + col_base);
                r1 = vmulq_f32(r1, ge_v);
                vst1q_f32(st + (base+1) * d_state + col_base, r1);
                sk1 = vmlaq_f32(sk1, r1, kv);

                /* Row 2 */
                float32x4_t r2 = vld1q_f32(st + (base+2) * d_state + col_base);
                r2 = vmulq_f32(r2, ge_v);
                vst1q_f32(st + (base+2) * d_state + col_base, r2);
                sk2 = vmlaq_f32(sk2, r2, kv);

                /* Row 3 */
                float32x4_t r3 = vld1q_f32(st + (base+3) * d_state + col_base);
                r3 = vmulq_f32(r3, ge_v);
                vst1q_f32(st + (base+3) * d_state + col_base, r3);
                sk3 = vmlaq_f32(sk3, r3, kv);
            }

            float sk0s = vaddvq_f32_compat(sk0);
            float sk1s = vaddvq_f32_compat(sk1);
            float sk2s = vaddvq_f32_compat(sk2);
            float sk3s = vaddvq_f32_compat(sk3);

            /* Phase 2: Compute delta = (v - sk) * beta */
            float d0 = (vh[base + 0] - sk0s) * bh;
            float d1 = (vh[base + 1] - sk1s) * bh;
            float d2 = (vh[base + 2] - sk2s) * bh;
            float d3 = (vh[base + 3] - sk3s) * bh;

            float32x4_t d0v = vdupq_n_f32(d0);
            float32x4_t d1v = vdupq_n_f32(d1);
            float32x4_t d2v = vdupq_n_f32(d2);
            float32x4_t d3v = vdupq_n_f32(d3);

            /* Phase 3: State update + output computation */
            float32x4_t out0 = vdupq_n_f32(0);
            float32x4_t out1 = vdupq_n_f32(0);
            float32x4_t out2 = vdupq_n_f32(0);
            float32x4_t out3 = vdupq_n_f32(0);

            for (int v = 0; v < d4; v++) {
                int col_base = v * 4;
                float32x4_t kv = vld1q_f32(khv + col_base);
                float32x4_t qv = vld1q_f32(qh + col_base);

                /* Row 0 */
                float32x4_t r0 = vld1q_f32(st + base * d_state + col_base);
                r0 = vmlaq_f32(r0, kv, d0v);
                vst1q_f32(st + base * d_state + col_base, r0);
                out0 = vmlaq_f32(out0, r0, qv);

                /* Row 1 */
                float32x4_t r1 = vld1q_f32(st + (base+1) * d_state + col_base);
                r1 = vmlaq_f32(r1, kv, d1v);
                vst1q_f32(st + (base+1) * d_state + col_base, r1);
                out1 = vmlaq_f32(out1, r1, qv);

                /* Row 2 */
                float32x4_t r2 = vld1q_f32(st + (base+2) * d_state + col_base);
                r2 = vmlaq_f32(r2, kv, d2v);
                vst1q_f32(st + (base+2) * d_state + col_base, r2);
                out2 = vmlaq_f32(out2, r2, qv);

                /* Row 3 */
                float32x4_t r3 = vld1q_f32(st + (base+3) * d_state + col_base);
                r3 = vmlaq_f32(r3, kv, d3v);
                vst1q_f32(st + (base+3) * d_state + col_base, r3);
                out3 = vmlaq_f32(out3, r3, qv);
            }

            /* Horizontal reduce output */
            ctx->ssm_output[(size_t)base * n_v_heads + h] = vaddvq_f32_compat(out0);
            ctx->ssm_output[(size_t)(base+1) * n_v_heads + h] = vaddvq_f32_compat(out1);
            ctx->ssm_output[(size_t)(base+2) * n_v_heads + h] = vaddvq_f32_compat(out2);
            ctx->ssm_output[(size_t)(base+3) * n_v_heads + h] = vaddvq_f32_compat(out3);
        }
    }
#else
    /* ---- Scalar fallback ---- */
    float sk_local[256];
    float d_local[256];

    /* Decay: elementwise */
    for (int i = 0; i < n_rows * d_state; i++) st[i] *= ge;

    /* sk[row] = sum_col state[row][col] * k[col] -- row-major contiguous */
    for (int row = 0; row < n_rows; row++) {
        const float *st_row = st + (size_t)row * d_state;
        float sum = 0.0f;
        for (int col = 0; col < d_state; col++) sum += st_row[col] * khv[col];
        sk_local[row] = sum;
    }
    for (int row = 0; row < n_rows; row++)
        d_local[row] = (vh[row] - sk_local[row]) * bh;

    /* state[row][col] += k[col] * d[row] -- row-major contiguous */
    for (int row = 0; row < n_rows; row++) {
        float dv = d_local[row];
        float *st_row = st + (size_t)row * d_state;
        for (int col = 0; col < d_state; col++) st_row[col] += khv[col] * dv;
    }

    /* output[row] = sum_col state[row][col] * q[col] -- row-major contiguous */
    for (int row = 0; row < n_rows; row++) {
        const float *st_row = st + (size_t)row * d_state;
        float sum = 0.0f;
        for (int col = 0; col < d_state; col++) sum += st_row[col] * qh[col];
        ctx->ssm_output[(size_t)row * n_v_heads + h] = sum;
    }
#endif
}

/* ================================================================
 * AVX-512 micro-kernels for chunked DeltaNet recurrence.
 *
 * These replace the scalar C loops in ssm_chunk_head_task with
 * AVX-512 vectorized GEMM kernels. Each kernel is single-threaded,
 * fixed-shape (d=128, cs<=64), and operates entirely in registers/L1.
 *
 * d=128 = 8 x __m512 (each holds 16 floats).
 * cs=64 max = 4 x __m512.
 *
 * The parallelism comes from the outer tensor_parallel_for across
 * (head, chunk) -- each kernel is called once per v-head per chunk.
 * ================================================================ */

#ifdef PICOLM_AVX512
#include <immintrin.h>

/* Kernel 1: V_eff -- compute S_init @ K^T -> sk[cs][d]
 *
 * sk[i][r] = sum_{c=0}^{d-1} state[r][c] * k[i][c]
 *
 * This is a GEMM: sk = state @ K^T   [d x d] @ [d x cs] -> [d x cs]
 * Transposed view: sk[cs][d] where sk[i] is the i-th row.
 *
 * Kept as the reference formulation; ssm_kernel_veffsq_n below fuses this
 * with ssm_kernel_sq_n, so the AVX-512 build does not call it directly. */
#if !defined(_MSC_VER)
__attribute__((unused))
#endif
static void ssm_kernel_veff_n(
        float *sk,        /* [cs][nr] output */
        const float *state, /* [nr][d] state */
        const float *k,   /* [cs][d] */
        int nr, int d, int cs)
{
    int d16 = d / 16;

    for (int i = 0; i < cs; i++) {
        const float *ki = k + (size_t)i * d;
        float *ski = sk + (size_t)i * nr;

        for (int g = 0; g < nr / 4; g++) {
            int base = g * 4;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();

            for (int v = 0; v < d16; v++) {
                int col = v * 16;
                __m512 kv = _mm512_loadu_ps(ki + col);
                __m512 s0 = _mm512_loadu_ps(state + base * d + col);
                __m512 s1 = _mm512_loadu_ps(state + (base+1) * d + col);
                __m512 s2 = _mm512_loadu_ps(state + (base+2) * d + col);
                __m512 s3 = _mm512_loadu_ps(state + (base+3) * d + col);
                acc0 = _mm512_fmadd_ps(s0, kv, acc0);
                acc1 = _mm512_fmadd_ps(s1, kv, acc1);
                acc2 = _mm512_fmadd_ps(s2, kv, acc2);
                acc3 = _mm512_fmadd_ps(s3, kv, acc3);
            }

            ski[base] = _mm512_reduce_add_ps(acc0);
            ski[base+1] = _mm512_reduce_add_ps(acc1);
            ski[base+2] = _mm512_reduce_add_ps(acc2);
            ski[base+3] = _mm512_reduce_add_ps(acc3);
        }
    }
}

/* Kernel 2: Interaction matrix -- K @ K^T -> M[cs][cs]
 *
 * M[i][j] = (k[i] . k[j]) * decay[i][j]
 *
 * Only lower triangle (j <= i) is computed; upper triangle is zeroed.
 * The decay mask is applied elementwise.
 */
static void ssm_kernel_interaction(
        float *M,          /* [cs][cs] output */
        const float *k,    /* [cs][d] */
        const float *decay, /* [cs][cs] decay mask */
        int d, int cs)
{
    int d16 = d / 16;

    for (int i = 0; i < cs; i++) {
        const float *ki = k + i * d;
        float *Mi = M + i * cs;
        const float *decay_i = decay + i * cs;

        for (int j = 0; j <= i; j++) {
            const float *kj = k + j * d;

            /* Dot product ki . kj using AVX-512 */
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();

            /* Unroll 4 vectors at a time = 64 floats per iteration */
            int v;
            for (v = 0; v + 3 < d16; v += 4) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ki + v * 16),
                                        _mm512_loadu_ps(kj + v * 16), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(ki + (v+1) * 16),
                                        _mm512_loadu_ps(kj + (v+1) * 16), acc1);
                acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(ki + (v+2) * 16),
                                        _mm512_loadu_ps(kj + (v+2) * 16), acc2);
                acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(ki + (v+3) * 16),
                                        _mm512_loadu_ps(kj + (v+3) * 16), acc3);
            }

            /* Handle remaining lanes */
            for (; v < d16; v++) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(ki + v * 16),
                                        _mm512_loadu_ps(kj + v * 16), acc0);
            }

            /* Horizontal reduce all accumulators */
            float dot = _mm512_reduce_add_ps(acc0) + _mm512_reduce_add_ps(acc1)
                      + _mm512_reduce_add_ps(acc2) + _mm512_reduce_add_ps(acc3);

            Mi[j] = dot * decay_i[j];
        }

        /* Zero upper triangle */
        for (int j = i + 1; j < cs; j++) {
            Mi[j] = 0.0f;
        }
    }
}

/* Kernel 3: Output cross-products -- K @ Q^T -> kq[cs][cs]
 *
 * kq[i][j] = (k[j] . q[i]) * decay[i][j]
 *
 * Note: k is indexed by j, q by i. This is effectively K^T @ Q but
 * with indices swapped compared to a standard GEMM.
 */
static void ssm_kernel_output_cross(
        float *kq,         /* [cs][cs] output */
        const float *k,    /* [cs][d] */
        const float *q,    /* [cs][d] */
        const float *decay, /* [cs][cs] */
        int d, int cs)
{
    int d16 = d / 16;

    for (int i = 0; i < cs; i++) {
        const float *qi = q + (size_t)i * d;
        float *kqi = kq + (size_t)i * cs;
        const float *decay_i = decay + (size_t)i * cs;

        for (int j = 0; j <= i; j++) {
            const float *kj = k + j * d;

            /* Dot product kj . qi using AVX-512 */
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();

            int v;
            for (v = 0; v + 3 < d16; v += 4) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(kj + v * 16),
                                        _mm512_loadu_ps(qi + v * 16), acc0);
                acc1 = _mm512_fmadd_ps(_mm512_loadu_ps(kj + (v+1) * 16),
                                        _mm512_loadu_ps(qi + (v+1) * 16), acc1);
                acc2 = _mm512_fmadd_ps(_mm512_loadu_ps(kj + (v+2) * 16),
                                        _mm512_loadu_ps(qi + (v+2) * 16), acc2);
                acc3 = _mm512_fmadd_ps(_mm512_loadu_ps(kj + (v+3) * 16),
                                        _mm512_loadu_ps(qi + (v+3) * 16), acc3);
            }

            for (; v < d16; v++) {
                acc0 = _mm512_fmadd_ps(_mm512_loadu_ps(kj + v * 16),
                                        _mm512_loadu_ps(qi + v * 16), acc0);
            }

            float dot = _mm512_reduce_add_ps(acc0) + _mm512_reduce_add_ps(acc1)
                      + _mm512_reduce_add_ps(acc2) + _mm512_reduce_add_ps(acc3);

            kqi[j] = dot * decay_i[j];
        }

        /* Zero upper triangle */
        for (int j = i + 1; j < cs; j++) {
            kqi[j] = 0.0f;
        }
    }
}

/* Kernel 4: State update -- accumulate decay[j] * outer(V_hat[j], k[j]) -> S_update[d][d]
 *
 * S_update[r][c] = sum_{j=0}^{cs-1} decay_to_end[j] * v_hat[j][r] * k[j][c]
 *
 * This is a weighted sum of rank-1 outer products.
 * Process d x d output tiled in AVX-512 friendly blocks.
 */
static void ssm_kernel_state_update_n(
        float *state,           /* [nr][d] in-place: state *= total_decay, then += update */
        const float *v_hat,     /* [cs][nr] */
        const float *k,         /* [cs][d] */
        const float *decay_to_end, /* [cs] decay from each position to end of chunk */
        float total_decay,
        int nr, int d, int cs)
{
    int d16 = d / 16;

    /* The separate "decay the whole state by total_decay" pass that used to sit
     * here is folded into the accumulate loop below: each accumulator is seeded
     * with (state row * total_decay) as it is loaded. That pass was a full
     * extra read-modify-write of the state block per chunk for no reason. */
    const __m512 td = _mm512_set1_ps(total_decay);

    /* Second: accumulate weighted outer products.
     *
     * S_update[r][c] += sum_j decay_to_end[j] * v_hat[j][r] * k[j][c]
     *
     * Loop order is ROW-GROUP OUTER, j INNER. The previous order had j outer and
     * re-loaded plus re-stored the whole state block once per j, i.e. cs
     * read-modify-writes of the full [nr][d] matrix per chunk: at d=nr=128 and
     * cs=8 that is 1 MB of traffic to produce 128 KB of result. Inverting the
     * loops lets a 4-row slice stay in the 4 zmm accumulators across all cs
     * terms, so each state row is read once and written once per chunk
     * (128 KB instead of 1 MB, an 8x cut) while the k[j] streams past.
     *
     * This is why the kernel measured 43% of the whole recurrence even though
     * its arithmetic is trivial: it was bound by state traffic, not FLOPs.
     *
     * Floating-point accumulation order per output element is UNCHANGED (still
     * j ascending), so results stay bit-identical. */
    int ngrp = nr / 4; /* number of 4-row groups */

    for (int g = 0; g < ngrp; g++) {
        const int base = g * 4;
        float *s0p = state + (size_t)(base + 0) * d;
        float *s1p = state + (size_t)(base + 1) * d;
        float *s2p = state + (size_t)(base + 2) * d;
        float *s3p = state + (size_t)(base + 3) * d;

        for (int v = 0; v < d16; v++) {
            const int col_base = v * 16;

            /* Seed the accumulators with the decayed state rows. */
            __m512 r0 = _mm512_mul_ps(_mm512_loadu_ps(s0p + col_base), td);
            __m512 r1 = _mm512_mul_ps(_mm512_loadu_ps(s1p + col_base), td);
            __m512 r2 = _mm512_mul_ps(_mm512_loadu_ps(s2p + col_base), td);
            __m512 r3 = _mm512_mul_ps(_mm512_loadu_ps(s3p + col_base), td);

            for (int j = 0; j < cs; j++) {
                const float dj = decay_to_end[j];
                if (dj == 0.0f) continue;
                const float *PICOLM_RESTRICT vj = v_hat + (size_t)j * nr;
                const __m512 kv = _mm512_loadu_ps(k + (size_t)j * d + col_base);
                r0 = _mm512_fmadd_ps(kv, _mm512_set1_ps(vj[base + 0] * dj), r0);
                r1 = _mm512_fmadd_ps(kv, _mm512_set1_ps(vj[base + 1] * dj), r1);
                r2 = _mm512_fmadd_ps(kv, _mm512_set1_ps(vj[base + 2] * dj), r2);
                r3 = _mm512_fmadd_ps(kv, _mm512_set1_ps(vj[base + 3] * dj), r3);
            }

            _mm512_storeu_ps(s0p + col_base, r0);
            _mm512_storeu_ps(s1p + col_base, r1);
            _mm512_storeu_ps(s2p + col_base, r2);
            _mm512_storeu_ps(s3p + col_base, r3);
        }
    }
}

/* Kernel 1b: S_init @ q[i] for each of cs positions -> sq[cs][d]
 *
 * sq[i][r] = sum_{c=0}^{d-1} state[r][c] * q[i][c]
 *
 * Same structure as Kernel 1 but with q instead of k.
 *
 * Paired with ssm_kernel_veff_n; ssm_kernel_veffsq_n fuses the two. */
#if !defined(_MSC_VER)
__attribute__((unused))
#endif
static void ssm_kernel_sq_n(
        float *sq,        /* [cs][nr] output */
        const float *state, /* [nr][d] state */
        const float *q,   /* [cs][d] */
        int nr, int d, int cs)
{
    int d16 = d / 16;

    for (int i = 0; i < cs; i++) {
        const float *qi = q + (size_t)i * d;
        float *sqi = sq + (size_t)i * nr;

        for (int g = 0; g < nr / 4; g++) {
            int base = g * 4;
            __m512 acc0 = _mm512_setzero_ps();
            __m512 acc1 = _mm512_setzero_ps();
            __m512 acc2 = _mm512_setzero_ps();
            __m512 acc3 = _mm512_setzero_ps();

            for (int v = 0; v < d16; v++) {
                int col = v * 16;
                __m512 qv = _mm512_loadu_ps(qi + col);
                __m512 s0 = _mm512_loadu_ps(state + base * d + col);
                __m512 s1 = _mm512_loadu_ps(state + (base+1) * d + col);
                __m512 s2 = _mm512_loadu_ps(state + (base+2) * d + col);
                __m512 s3 = _mm512_loadu_ps(state + (base+3) * d + col);
                acc0 = _mm512_fmadd_ps(s0, qv, acc0);
                acc1 = _mm512_fmadd_ps(s1, qv, acc1);
                acc2 = _mm512_fmadd_ps(s2, qv, acc2);
                acc3 = _mm512_fmadd_ps(s3, qv, acc3);
            }

            sqi[base] = _mm512_reduce_add_ps(acc0);
            sqi[base+1] = _mm512_reduce_add_ps(acc1);
            sqi[base+2] = _mm512_reduce_add_ps(acc2);
            sqi[base+3] = _mm512_reduce_add_ps(acc3);
        }
    }
}

/* Fused ssm_kernel_veff_n + ssm_kernel_sq_n: sk = S_init @ K^T and
 * sq = S_init @ Q^T in one pass over the state matrix.
 *
 * The two kernels above are byte-identical apart from reading k vs q, and
 * ssm_chunk_head_task calls them back to back on the same `state` with only
 * cheap scalar work (the V_eff post-processing) in between. Run separately,
 * each one re-streams the whole [nr][d] state block: for Qwen3.6 (nr = d = 128)
 * that is 64 KB read twice per head per chunk. Fusing halves the state
 * traffic and doubles the arithmetic per loaded cache line.
 *
 * sk and sq cannot alias (distinct scratch blocks in ssm_chunk_head_task).
 * Bit-exact with the unfused pair: same accumulation order per output. */
static void ssm_kernel_veffsq_n(
        float *sk,         /* [cs][nr] output, S_init @ K^T */
        float *sq,         /* [cs][nr] output, S_init @ Q^T */
        const float *state, /* [nr][d] state */
        const float *k,    /* [cs][d] */
        const float *q,    /* [cs][d] */
        int nr, int d, int cs)
{
    int d16 = d / 16;

    for (int i = 0; i < cs; i++) {
        const float *ki = k + (size_t)i * d;
        const float *qi = q + (size_t)i * d;
        float *ski = sk + (size_t)i * nr;
        float *sqi = sq + (size_t)i * nr;

        for (int g = 0; g < nr / 4; g++) {
            int base = g * 4;
            __m512 k0 = _mm512_setzero_ps(), k1 = _mm512_setzero_ps();
            __m512 k2 = _mm512_setzero_ps(), k3 = _mm512_setzero_ps();
            __m512 q0 = _mm512_setzero_ps(), q1 = _mm512_setzero_ps();
            __m512 q2 = _mm512_setzero_ps(), q3 = _mm512_setzero_ps();

            for (int v = 0; v < d16; v++) {
                int col = v * 16;
                __m512 kv = _mm512_loadu_ps(ki + col);
                __m512 qv = _mm512_loadu_ps(qi + col);
                /* One load of each of the 4 state rows, used by both dots. */
                __m512 s0 = _mm512_loadu_ps(state + (size_t)(base+0) * d + col);
                __m512 s1 = _mm512_loadu_ps(state + (size_t)(base+1) * d + col);
                __m512 s2 = _mm512_loadu_ps(state + (size_t)(base+2) * d + col);
                __m512 s3 = _mm512_loadu_ps(state + (size_t)(base+3) * d + col);
                k0 = _mm512_fmadd_ps(s0, kv, k0);
                k1 = _mm512_fmadd_ps(s1, kv, k1);
                k2 = _mm512_fmadd_ps(s2, kv, k2);
                k3 = _mm512_fmadd_ps(s3, kv, k3);
                q0 = _mm512_fmadd_ps(s0, qv, q0);
                q1 = _mm512_fmadd_ps(s1, qv, q1);
                q2 = _mm512_fmadd_ps(s2, qv, q2);
                q3 = _mm512_fmadd_ps(s3, qv, q3);
            }

            ski[base+0] = _mm512_reduce_add_ps(k0);
            ski[base+1] = _mm512_reduce_add_ps(k1);
            ski[base+2] = _mm512_reduce_add_ps(k2);
            ski[base+3] = _mm512_reduce_add_ps(k3);
            sqi[base+0] = _mm512_reduce_add_ps(q0);
            sqi[base+1] = _mm512_reduce_add_ps(q1);
            sqi[base+2] = _mm512_reduce_add_ps(q2);
            sqi[base+3] = _mm512_reduce_add_ps(q3);
        }
    }
}
#elif defined(PICOLM_AVX2) || defined(PICOLM_AVX)
#ifdef PICOLM_FMA
    #define FMA256(a,b,c) _mm256_fmadd_ps((a),(b),(c))
#else
    #define FMA256(a,b,c) _mm256_add_ps(_mm256_mul_ps((a),(b)),(c))
#endif

/* Kernel 1: V_eff -- compute S_init @ K^T -> sk[cs][d] */
static void ssm_kernel_veff_n(
        float *sk,        /* [cs][nr] output */
        const float *state, /* [nr][d] state */
        const float *k,   /* [cs][d] */
        int nr, int d, int cs)
{
    int d8 = d / 8;

    for (int i = 0; i < cs; i++) {
        const float *ki = k + (size_t)i * d;
        float *ski = sk + (size_t)i * nr;

        for (int g = 0; g < nr / 4; g++) {
            int base = g * 4;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            for (int v = 0; v < d8; v++) {
                int col = v * 8;
                __m256 kv = _mm256_loadu_ps(ki + col);
                __m256 s0 = _mm256_loadu_ps(state + base * d + col);
                __m256 s1 = _mm256_loadu_ps(state + (base+1) * d + col);
                __m256 s2 = _mm256_loadu_ps(state + (base+2) * d + col);
                __m256 s3 = _mm256_loadu_ps(state + (base+3) * d + col);
                acc0 = FMA256(s0, kv, acc0);
                acc1 = FMA256(s1, kv, acc1);
                acc2 = FMA256(s2, kv, acc2);
                acc3 = FMA256(s3, kv, acc3);
            }

            ski[base] = hreduce256_ps(acc0);
            ski[base+1] = hreduce256_ps(acc1);
            ski[base+2] = hreduce256_ps(acc2);
            ski[base+3] = hreduce256_ps(acc3);
        }
    }
}

/* Kernel 2: Interaction matrix -- K @ K^T -> M[cs][cs] */
static void ssm_kernel_interaction(
        float *M,          /* [cs][cs] output */
        const float *k,    /* [cs][d] */
        const float *decay, /* [cs][cs] decay mask */
        int d, int cs)
{
    int d8 = d / 8;

    for (int i = 0; i < cs; i++) {
        const float *ki = k + i * d;
        float *Mi = M + i * cs;
        const float *decay_i = decay + i * cs;

        for (int j = 0; j <= i; j++) {
            const float *kj = k + j * d;

            /* Dot product ki . kj using AVX2 */
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            int v;
            /* `v` advances 4 vectors per iteration, so acc0..acc3 must take
             * vectors v+0..v+3 (they used to be read as v, v+1, v+2, v+3 --
             * *byte* offsets that alias within the same vector for every
             * iteration, which made the result a weighted blend of the
             * vectors instead of a dot product). */
            for (v = 0; v + 4 <= d8; v += 4) {
                acc0 = FMA256(_mm256_loadu_ps(ki + (v+0) * 8),
                                        _mm256_loadu_ps(kj + (v+0) * 8), acc0);
                acc1 = FMA256(_mm256_loadu_ps(ki + (v+1) * 8),
                                        _mm256_loadu_ps(kj + (v+1) * 8), acc1);
                acc2 = FMA256(_mm256_loadu_ps(ki + (v+2) * 8),
                                        _mm256_loadu_ps(kj + (v+2) * 8), acc2);
                acc3 = FMA256(_mm256_loadu_ps(ki + (v+3) * 8),
                                        _mm256_loadu_ps(kj + (v+3) * 8), acc3);
            }

            for (; v < d8; v++) {
                acc0 = FMA256(_mm256_loadu_ps(ki + v * 8),
                                        _mm256_loadu_ps(kj + v * 8), acc0);
            }

            float dot = hreduce256_ps(acc0) + hreduce256_ps(acc1)
                      + hreduce256_ps(acc2) + hreduce256_ps(acc3);

            Mi[j] = dot * decay_i[j];
        }

        /* Zero upper triangle */
        for (int j = i + 1; j < cs; j++) {
            Mi[j] = 0.0f;
        }
    }
}

/* Kernel 3: Output cross-products -- K @ Q^T -> kq[cs][cs] */
static void ssm_kernel_output_cross(
        float *kq,         /* [cs][cs] output */
        const float *k,    /* [cs][d] */
        const float *q,    /* [cs][d] */
        const float *decay, /* [cs][cs] */
        int d, int cs)
{
    int d8 = d / 8;

    for (int i = 0; i < cs; i++) {
        const float *qi = q + (size_t)i * d;
        float *kqi = kq + (size_t)i * cs;
        const float *decay_i = decay + (size_t)i * cs;

        for (int j = 0; j <= i; j++) {
            /* The row of k is selected by j (the key position); qi is the
             * query. This used to read `k + j * d` while the loop-head
             * `const float *kj = k + j * d;` above was *shadowed* by an
             * identical re-declaration inside the loop body, so it happened
             * to be right. Keep one binding and make the intent explicit. */
            const float *kj = k + (size_t)j * d;
            (void)qi;

            /* Dot product kj . qi using AVX2 */
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            /* NOTE: the loop-head binding used to be
             *     const float *kj = k + j * d;
             * and the body then re-declared `const float *kj = k + j*d;`
             * inside the inner loop -- a self-shadow of identical intent, so
             * the dot product was right but the outer binding was dead.
             * What was actually broken is below: `v` advances 4 vectors per
             * iteration, so the accumulators must be indexed acc0..acc3 for
             * vectors v*4+0..3. It read v, v+1, v+2, v+3 -- i.e. vectors v*4,
             * v*4+1, v*4+2, v*4+3 of *bytes* rather than of vectors, so every
             * accumulator but acc0 re-read data already consumed and each
             * vector pair was counted between 1 and 4 times (a 0.71x scale
             * factor on the score for d=128). The k/q rows are now bound here
             * and the vector index is derived explicitly. */
            int v;
            for (v = 0; v + 4 <= d8; v += 4) {
                acc0 = FMA256(_mm256_loadu_ps(kj + (v+0) * 8),
                                        _mm256_loadu_ps(qi + (v+0) * 8), acc0);
                acc1 = FMA256(_mm256_loadu_ps(kj + (v+1) * 8),
                                        _mm256_loadu_ps(qi + (v+1) * 8), acc1);
                acc2 = FMA256(_mm256_loadu_ps(kj + (v+2) * 8),
                                        _mm256_loadu_ps(qi + (v+2) * 8), acc2);
                acc3 = FMA256(_mm256_loadu_ps(kj + (v+3) * 8),
                                        _mm256_loadu_ps(qi + (v+3) * 8), acc3);
            }

            for (; v < d8; v++) {
                acc0 = FMA256(_mm256_loadu_ps(kj + v * 8),
                                        _mm256_loadu_ps(qi + v * 8), acc0);
            }

            float dot = hreduce256_ps(acc0) + hreduce256_ps(acc1)
                      + hreduce256_ps(acc2) + hreduce256_ps(acc3);

            kqi[j] = dot * decay_i[j];
        }

        /* Zero upper triangle */
        for (int j = i + 1; j < cs; j++) {
            kqi[j] = 0.0f;
        }
    }
}

/* Kernel 4: State update -- accumulate weighted outer products */
static void ssm_kernel_state_update_n(
        float *state,           /* [nr][d] in-place */
        const float *v_hat,     /* [cs][nr] */
        const float *k,         /* [cs][d] */
        const float *decay_to_end, /* [cs] */
        float total_decay,
        int nr, int d, int cs)
{
    int d8 = d / 8;

    /* First: decay the existing state by total_decay */
    __m256 td = _mm256_set1_ps(total_decay);
    for (int r = 0; r < nr; r++) {
        float *sr = state + r * d;
        for (int v = 0; v < d8; v++) {
            __m256 sv = _mm256_loadu_ps(sr + v * 8);
            _mm256_storeu_ps(sr + v * 8, _mm256_mul_ps(sv, td));
        }
    }

    /* Second: accumulate weighted outer products.
     * Process 4 rows at a time for better register utilization. */
    int ngrp = nr / 4;

    for (int j = 0; j < cs; j++) {
        /* v_hat is [cs][nr] -- one rank-1 update slot per *value* dimension --
         * so its per-token stride is nr, not d. Using d here walked past the
         * end of v_hat whenever nr > d (SIGSEGV inside the state update) and
         * read another token's rows when nr < d. */
        const float *vj = v_hat + (size_t)j * nr;
        const float *kj = k + (size_t)j * d;
        float dj = decay_to_end[j];

        if (dj == 0.0f) continue;

        for (int g = 0; g < ngrp; g++) {
            int base = g * 4;
            float vj0 = vj[base];
            float vj1 = vj[base + 1];
            float vj2 = vj[base + 2];
            float vj3 = vj[base + 3];

            __m256 s0 = _mm256_set1_ps(vj0 * dj);
            __m256 s1 = _mm256_set1_ps(vj1 * dj);
            __m256 s2 = _mm256_set1_ps(vj2 * dj);
            __m256 s3 = _mm256_set1_ps(vj3 * dj);

            for (int v = 0; v < d8; v++) {
                int col_base = v * 8;
                __m256 kv = _mm256_loadu_ps(kj + col_base);

                __m256 r0 = _mm256_loadu_ps(state + base * d + col_base);
                __m256 r1 = _mm256_loadu_ps(state + (base+1) * d + col_base);
                __m256 r2 = _mm256_loadu_ps(state + (base+2) * d + col_base);
                __m256 r3 = _mm256_loadu_ps(state + (base+3) * d + col_base);

                _mm256_storeu_ps(state + base * d + col_base, FMA256(kv, s0, r0));
                _mm256_storeu_ps(state + (base+1) * d + col_base, FMA256(kv, s1, r1));
                _mm256_storeu_ps(state + (base+2) * d + col_base, FMA256(kv, s2, r2));
                _mm256_storeu_ps(state + (base+3) * d + col_base, FMA256(kv, s3, r3));
            }
        }
    }
}

/* Kernel 1b: S_init @ Q^T -> sq[cs][d] */
static void ssm_kernel_sq_n(
        float *sq,        /* [cs][nr] output */
        const float *state, /* [nr][d] state */
        const float *q,   /* [cs][d] */
        int nr, int d, int cs)
{
    int d8 = d / 8;

    for (int i = 0; i < cs; i++) {
        const float *qi = q + (size_t)i * d;
        float *sqi = sq + (size_t)i * nr;

        for (int g = 0; g < nr / 4; g++) {
            int base = g * 4;
            __m256 acc0 = _mm256_setzero_ps();
            __m256 acc1 = _mm256_setzero_ps();
            __m256 acc2 = _mm256_setzero_ps();
            __m256 acc3 = _mm256_setzero_ps();

            for (int v = 0; v < d8; v++) {
                int col = v * 8;
                __m256 qv = _mm256_loadu_ps(qi + col);
                __m256 s0 = _mm256_loadu_ps(state + base * d + col);
                __m256 s1 = _mm256_loadu_ps(state + (base+1) * d + col);
                __m256 s2 = _mm256_loadu_ps(state + (base+2) * d + col);
                __m256 s3 = _mm256_loadu_ps(state + (base+3) * d + col);
                acc0 = FMA256(s0, qv, acc0);
                acc1 = FMA256(s1, qv, acc1);
                acc2 = FMA256(s2, qv, acc2);
                acc3 = FMA256(s3, qv, acc3);
            }

            sqi[base] = hreduce256_ps(acc0);
            sqi[base+1] = hreduce256_ps(acc1);
            sqi[base+2] = hreduce256_ps(acc2);
            sqi[base+3] = hreduce256_ps(acc3);
        }
    }
}
#undef FMA256
#endif /* PICOLM_AVX512 || PICOLM_AVX2 || PICOLM_AVX */

/* ================================================================
 * NEON micro-kernels for chunked DeltaNet recurrence.
 *
 * d=128 = 32 x float32x4_t (each holds 4 floats).
 * cs=64 max = 16 x float32x4_t.
 *
 * NEON always has FP32 FMA via vmlaq_f32.
 * ================================================================ */
#ifdef PICOLM_NEON

/* Kernel 1: V_eff -- compute S_init @ K^T -> sk[cs][d] */
static void ssm_kernel_veff_n(
        float *sk,        /* [cs][nr] output */
        const float *state, /* [nr][d] state */
        const float *k,   /* [cs][d] */
        int nr, int d, int cs)
{
    int d4 = d / 4;

    for (int i = 0; i < cs; i++) {
        const float *ki = k + (size_t)i * d;
        float *ski = sk + (size_t)i * nr;

        for (int g = 0; g < nr / 4; g++) {
            int base = g * 4;
            float32x4_t acc0 = vdupq_n_f32(0);
            float32x4_t acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0);
            float32x4_t acc3 = vdupq_n_f32(0);

            for (int v = 0; v < d4; v++) {
                int col = v * 4;
                float32x4_t kv = vld1q_f32(ki + col);
                float32x4_t s0 = vld1q_f32(state + base * d + col);
                float32x4_t s1 = vld1q_f32(state + (base+1) * d + col);
                float32x4_t s2 = vld1q_f32(state + (base+2) * d + col);
                float32x4_t s3 = vld1q_f32(state + (base+3) * d + col);
                acc0 = vmlaq_f32(acc0, s0, kv);
                acc1 = vmlaq_f32(acc1, s1, kv);
                acc2 = vmlaq_f32(acc2, s2, kv);
                acc3 = vmlaq_f32(acc3, s3, kv);
            }

            ski[base] = vaddvq_f32_compat(acc0);
            ski[base+1] = vaddvq_f32_compat(acc1);
            ski[base+2] = vaddvq_f32_compat(acc2);
            ski[base+3] = vaddvq_f32_compat(acc3);
        }
    }
}

/* Kernel 2: Interaction matrix -- K @ K^T -> M[cs][cs] */
static void ssm_kernel_interaction(
        float *M,          /* [cs][cs] output */
        const float *k,    /* [cs][d] */
        const float *decay, /* [cs][cs] decay mask */
        int d, int cs)
{
    int d4 = d / 4;

    for (int i = 0; i < cs; i++) {
        const float *ki = k + i * d;
        float *Mi = M + i * cs;
        const float *decay_i = decay + i * cs;

        for (int j = 0; j <= i; j++) {
            const float *kj = k + j * d;

            /* Dot product ki . kj using NEON - 4 accumulators */
            float32x4_t acc0 = vdupq_n_f32(0);
            float32x4_t acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0);
            float32x4_t acc3 = vdupq_n_f32(0);

            int v;
            for (v = 0; v + 3 < d4; v += 4) {
                acc0 = vmlaq_f32(acc0, vld1q_f32(ki + v * 4), vld1q_f32(kj + v * 4));
                acc1 = vmlaq_f32(acc1, vld1q_f32(ki + (v+1) * 4), vld1q_f32(kj + (v+1) * 4));
                acc2 = vmlaq_f32(acc2, vld1q_f32(ki + (v+2) * 4), vld1q_f32(kj + (v+2) * 4));
                acc3 = vmlaq_f32(acc3, vld1q_f32(ki + (v+3) * 4), vld1q_f32(kj + (v+3) * 4));
            }

            for (; v < d4; v++) {
                acc0 = vmlaq_f32(acc0, vld1q_f32(ki + v * 4), vld1q_f32(kj + v * 4));
            }

            /* Reduce 4 accumulators to one float */
            float32x4_t sum = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
            float dot = vaddvq_f32_compat(sum);

            Mi[j] = dot * decay_i[j];
        }

        /* Zero upper triangle */
        for (int j = i + 1; j < cs; j++) {
            Mi[j] = 0.0f;
        }
    }
}

/* Kernel 3: Output cross-products -- K @ Q^T -> kq[cs][cs] */
static void ssm_kernel_output_cross(
        float *kq,         /* [cs][cs] output */
        const float *k,    /* [cs][d] */
        const float *q,    /* [cs][d] */
        const float *decay, /* [cs][cs] */
        int d, int cs)
{
    int d4 = d / 4;

    for (int i = 0; i < cs; i++) {
        const float *qi = q + (size_t)i * d;
        float *kqi = kq + (size_t)i * cs;
        const float *decay_i = decay + (size_t)i * cs;

        for (int j = 0; j <= i; j++) {
            const float *kj = k + j * d;

            float32x4_t acc0 = vdupq_n_f32(0);
            float32x4_t acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0);
            float32x4_t acc3 = vdupq_n_f32(0);

            int v;
            for (v = 0; v + 3 < d4; v += 4) {
                acc0 = vmlaq_f32(acc0, vld1q_f32(kj + v * 4), vld1q_f32(qi + v * 4));
                acc1 = vmlaq_f32(acc1, vld1q_f32(kj + (v+1) * 4), vld1q_f32(qi + (v+1) * 4));
                acc2 = vmlaq_f32(acc2, vld1q_f32(kj + (v+2) * 4), vld1q_f32(qi + (v+2) * 4));
                acc3 = vmlaq_f32(acc3, vld1q_f32(kj + (v+3) * 4), vld1q_f32(qi + (v+3) * 4));
            }

            for (; v < d4; v++) {
                acc0 = vmlaq_f32(acc0, vld1q_f32(kj + v * 4), vld1q_f32(qi + v * 4));
            }

            float32x4_t sum = vaddq_f32(vaddq_f32(acc0, acc1), vaddq_f32(acc2, acc3));
            float dot = vaddvq_f32_compat(sum);

            kqi[j] = dot * decay_i[j];
        }

        /* Zero upper triangle */
        for (int j = i + 1; j < cs; j++) {
            kqi[j] = 0.0f;
        }
    }
}

/* Kernel 4: State update -- accumulate weighted outer products */
static void ssm_kernel_state_update_n(
        float *state,           /* [nr][d] in-place */
        const float *v_hat,     /* [cs][nr] */
        const float *k,         /* [cs][d] */
        const float *decay_to_end, /* [cs] */
        float total_decay,
        int nr, int d, int cs)
{
    int d4 = d / 4;

    /* First: decay the existing state by total_decay */
    float32x4_t td = vdupq_n_f32(total_decay);
    for (int r = 0; r < nr; r++) {
        float *sr = state + r * d;
        for (int v = 0; v < d4; v++) {
            float32x4_t sv = vld1q_f32(sr + v * 4);
            vst1q_f32(sr + v * 4, vmulq_f32(sv, td));
        }
    }

    /* Second: accumulate weighted outer products.
     * Process 4 rows at a time for better register utilization. */
    int ngrp = nr / 4;

    for (int j = 0; j < cs; j++) {
        /* v_hat is [cs][nr]; per-token stride is nr, not d (see the AVX2 copy). */
        const float *vj = v_hat + (size_t)j * nr;
        const float *kj = k + (size_t)j * d;
        float dj = decay_to_end[j];

        if (dj == 0.0f) continue;

        for (int g = 0; g < ngrp; g++) {
            int base = g * 4;
            float vj0 = vj[base];
            float vj1 = vj[base + 1];
            float vj2 = vj[base + 2];
            float vj3 = vj[base + 3];

            float32x4_t s0 = vdupq_n_f32(vj0 * dj);
            float32x4_t s1 = vdupq_n_f32(vj1 * dj);
            float32x4_t s2 = vdupq_n_f32(vj2 * dj);
            float32x4_t s3 = vdupq_n_f32(vj3 * dj);

            for (int v = 0; v < d4; v++) {
                int col_base = v * 4;
                float32x4_t kv = vld1q_f32(kj + col_base);

                float32x4_t r0 = vld1q_f32(state + base * d + col_base);
                float32x4_t r1 = vld1q_f32(state + (base+1) * d + col_base);
                float32x4_t r2 = vld1q_f32(state + (base+2) * d + col_base);
                float32x4_t r3 = vld1q_f32(state + (base+3) * d + col_base);

                vst1q_f32(state + base * d + col_base, vmlaq_f32(r0, kv, s0));
                vst1q_f32(state + (base+1) * d + col_base, vmlaq_f32(r1, kv, s1));
                vst1q_f32(state + (base+2) * d + col_base, vmlaq_f32(r2, kv, s2));
                vst1q_f32(state + (base+3) * d + col_base, vmlaq_f32(r3, kv, s3));
            }
        }
    }
}

/* Kernel 1b: S_init @ Q^T -> sq[cs][d] */
static void ssm_kernel_sq_n(
        float *sq,        /* [cs][nr] output */
        const float *state, /* [nr][d] state */
        const float *q,   /* [cs][d] */
        int nr, int d, int cs)
{
    int d4 = d / 4;

    for (int i = 0; i < cs; i++) {
        const float *qi = q + (size_t)i * d;
        float *sqi = sq + (size_t)i * nr;

        for (int g = 0; g < nr / 4; g++) {
            int base = g * 4;
            float32x4_t acc0 = vdupq_n_f32(0);
            float32x4_t acc1 = vdupq_n_f32(0);
            float32x4_t acc2 = vdupq_n_f32(0);
            float32x4_t acc3 = vdupq_n_f32(0);

            for (int v = 0; v < d4; v++) {
                int col = v * 4;
                float32x4_t qv = vld1q_f32(qi + col);
                float32x4_t s0 = vld1q_f32(state + base * d + col);
                float32x4_t s1 = vld1q_f32(state + (base+1) * d + col);
                float32x4_t s2 = vld1q_f32(state + (base+2) * d + col);
                float32x4_t s3 = vld1q_f32(state + (base+3) * d + col);
                acc0 = vmlaq_f32(acc0, s0, qv);
                acc1 = vmlaq_f32(acc1, s1, qv);
                acc2 = vmlaq_f32(acc2, s2, qv);
                acc3 = vmlaq_f32(acc3, s3, qv);
            }

            sqi[base] = vaddvq_f32_compat(acc0);
            sqi[base+1] = vaddvq_f32_compat(acc1);
            sqi[base+2] = vaddvq_f32_compat(acc2);
            sqi[base+3] = vaddvq_f32_compat(acc3);
        }
    }
}
#endif /* PICOLM_NEON */

/* ================================================================
 * Scalar fallback for ssm_kernel_veff_n / ssm_kernel_sq_n.
 * Used when no SIMD (AVX/AVX2/AVX512/NEON) is available.
 * Must appear BEFORE the #ifndef PICOLM_AVX512 block below,
 * since that block's ssm_kernel_veffsq_n calls these functions.
 * ================================================================ */
#if !defined(PICOLM_AVX512) && !defined(PICOLM_AVX2) && !defined(PICOLM_AVX) && !defined(PICOLM_NEON)

static void ssm_kernel_veff_n(
        float *sk,        /* [cs][nr] output */
        const float *state, /* [nr][d] state */
        const float *k,   /* [cs][d] */
        int nr, int d, int cs)
{
    for (int i = 0; i < cs; i++) {
        const float *ki = k + (size_t)i * d;
        float *ski = sk + (size_t)i * nr;

        for (int r = 0; r < nr; r++) {
            const float *sr = state + r * d;
            float sum = 0.0f;
            for (int c = 0; c < d; c++) {
                sum += sr[c] * ki[c];
            }
            ski[r] = sum;
        }
    }
}

static void ssm_kernel_sq_n(
        float *sq,        /* [cs][nr] output */
        const float *state, /* [nr][d] state */
        const float *q,   /* [cs][d] */
        int nr, int d, int cs)
{
    for (int i = 0; i < cs; i++) {
        const float *qi = q + (size_t)i * d;
        float *sqi = sq + (size_t)i * nr;

        for (int r = 0; r < nr; r++) {
            const float *sr = state + r * d;
            float sum = 0.0f;
            for (int c = 0; c < d; c++) {
                sum += sr[c] * qi[c];
            }
            sqi[r] = sum;
        }
    }
}

#endif /* scalar fallback */

#ifndef PICOLM_AVX512
/* Portable fallback for the fused veff+sq kernel. Only the AVX-512 path has a
 * real fused implementation (it halves state traffic); on the other ISAs this
 * just calls the two kernels in sequence so ssm_chunk_head_task has a single
 * call site to maintain. */
static void ssm_kernel_veffsq_n(
        float *sk, float *sq, const float *state,
        const float *k, const float *q, int nr, int d, int cs)
{
    ssm_kernel_veff_n(sk, state, k, nr, d, cs);
    ssm_kernel_sq_n(sq, state, q, nr, d, cs);
}
#endif /* !PICOLM_AVX512 */

/* ================================================================
 * Chunked DeltaNet recurrence.
 *
 * Replaces the sequential per-token recurrence with a chunked
 * algorithm that processes CS tokens at a time using triangular
 * matrix operations. This converts O(n_tokens * d_state^2)
 * sequential work into O(n_tokens * d_state^2) parallel work.
 *
 * Per v-head, the recurrence is:
 *   S *= ge[t]          (scalar decay)
 *   sk = S @ k[t]       (d_state vector)
 *   d = (v[t] - sk) * beta[t]  (d_state vector)
 *   S += outer(k[t], d) (rank-1 update)
 *   out = S @ q[t]      (d_state vector)
 *
 * Within a chunk, we unroll this into:
 *   1. Compute cumulative decay D[t] = prod(ge[0..t])
 *   2. Build CS x CS decay mask: decay[i][j] = D[i]/D[j]
 *   3. Compute interaction matrix kb[i][j] = k[i].k[j]*beta[j] * decay
 *   4. Forward-substitute to get V_hat (solved V values)
 *   5. Compute output from initial state + intra-chunk attention
 *   6. Update state for next chunk
 *
 * Each v-head is independent; parallelized via tensor_parallel_for.
 * ================================================================ */

typedef struct {
    int idx;               /* v-head index */
    int d_state;
    int cs;                /* actual chunk size (last chunk may be smaller) */
    int repeat;            /* n_v_heads / n_k_heads */

    /* Input data: Q, K are [CS][d_state] per k-head, V is [CS][d_state] per v-head */
    const float *q;        /* [cs][d_state] for this k-head */
    const float *k;        /* [cs][d_state] for this k-head */
    const float *v;        /* [cs][d_state] for this v-head */
    const float *gate_log; /* [cs] log(gate_exp) for this v-head */
    const float *beta;     /* [cs] beta for this v-head */

    /* State: [d_state][d_state] for this v-head (in/out) */
    float *state;

    /* Output: [cs][d_state] for this v-head */
    float *out;

    int n_k_heads;               /* for the tiled v-head -> k-head pairing */
    int head_v_dim;              /* value-dim rows per v-head (== d_state today) */

    /* Scratch buffer pointer (allocated externally) */
    float *scratch;
} ssm_chunk_head_task_t;

/* Process one v-head's chunked recurrence.
 * Corrected formulation following the DeltaNet chunking derivation:
 *
 * Per-token recurrence:
 *   S *= ge              (scalar decay)
 *   sk[r] = S[r] . k     (d_state vector, one per row)
 *   delta[r] = beta * (v[r] - sk[r])
 *   S += outer(k, delta) (rank-1 update)
 *   out[r] = S[r] . q    (d_state vector output)
 *
 * Chunked formulation (per v-head):
 *   cum_g[t] = sum_{j=0}^{t} log(ge[j])
 *   decay[i][j] = exp(cum_g[i] - cum_g[j]) for i >= j
 *
 *   V_eff[i] = beta[i] * (v[i] - decay[i] * S_init . k[i])
 *   M[i][j] = (k[i] . k[j]) * decay[i][j]   (no beta on k[j])
 *   V_hat[i] = V_eff[i] - beta[i] * sum_{j<i} M[i][j] * V_hat[j]
 *
 *   out[i] = decay[i] * S_init . q[i]
 *          + sum_{j<=i} (k[j] . q[i]) * decay[i][j] * V_hat[j]
 *
 *   S_new = decay[last] * S_init
 *         + sum_j decay[last][j] * outer(V_hat[j], k[j])
 */
static void ssm_chunk_head_task(int h, void *ctxp) {
    ssm_chunk_head_task_t *tasks = (ssm_chunk_head_task_t *)ctxp;
    ssm_chunk_head_task_t *ctx = &tasks[h];
    int d = ctx->d_state;
    int hv = ctx->head_v_dim;
    int cs = ctx->cs;
    int kh = h / ctx->repeat;      /* grouped pairing, see ssm_head_task() */


    /* Point to this head's data within the chunk.
     * v (and its state block / output) is [head_v_dim][d_state]: one
     * independent rank-1 recurrence per *value* dimension. `d` was used for
     * that stride too, which truncated heads whose v_head_dim exceeds the
     * state size; nothing shipped has that shape today (v_head_dim ==
     * state_size == 128 everywhere), but the kernels below already accept an
     * arbitrary row count, so the stride is spelled out. */
    const float *q = ctx->q + (size_t)kh * cs * d;
    const float *k = ctx->k + (size_t)kh * cs * d;
    const float *v = ctx->v + (size_t)h * cs * hv;
    const float *gate_log = ctx->gate_log + h * cs;
    const float *beta = ctx->beta + h * cs;

    float *state = ctx->state + (size_t)h * hv * d;
    /* ctx->out already offset by h*cs*d_state; no additional offset needed */
    float *out = ctx->out;

    /* Allocate scratch from the pre-allocated buffer.
     * We need:
     *   cum_g[cs], q_decay[cs]
     *   decay_mask[cs*cs], M[cs*cs]  (interaction matrix, no beta)
     *   v_eff[cs*d], v_hat[cs*d]
     *   sk[cs*d] (for AVX-512 kernel 1: S_init @ K^T)
     *   sq[cs*d] (for AVX-512 kernel 1b: S_init @ Q^T)
     *   kq[cs*cs] (for AVX-512 kernel 3: K @ Q^T)
     *   decay_to_end[cs] (for kernel 4: state update)
     * Total: 2*cs + 2*cs*cs + 3*cs*d + cs*d + cs*cs + cs floats
     * For CS=64, d=128: ~38KB per head */
    float *sp = ctx->scratch;

    float *cum_g = sp; sp += cs;
    float *q_decay = sp; sp += cs;
    float *decay_mask = sp; sp += cs * cs;
    float *M_mat = sp; sp += cs * cs;
    float *v_eff = sp; sp += cs * hv;
    float *v_hat = sp; sp += cs * hv;

#ifdef PICOLM_AVX512
    float *sk = sp; sp += cs * hv;       /* S_init @ K^T */
    float *sq = sp; sp += cs * hv;       /* S_init @ Q^T */
    float *kq = sp; sp += cs * cs;       /* K @ Q^T */
    float *decay_to_end = sp; sp += cs;  /* decay from each j to end */
#elif defined(PICOLM_AVX2) || defined(PICOLM_AVX) || defined(PICOLM_NEON)
    float *sk = sp; sp += cs * hv;       /* S_init @ K^T */
    float *sq = sp; sp += cs * hv;       /* S_init @ Q^T */
    float *kq = sp; sp += cs * cs;       /* K @ Q^T */
    float *decay_to_end = sp; sp += cs;  /* decay from each j to end */
#else
    (void)sp; /* silence unused warning */
#endif

    /* Step 1: Compute cumulative log-decay and decay from start */
    {
        float cum = 0.0f;
        for (int t = 0; t < cs; t++) {
            cum += gate_log[t];
            cum_g[t] = cum;
            float ex = cum;
            if (ex > 50.0f) ex = 50.0f;
            if (ex < -50.0f) ex = -50.0f;
            q_decay[t] = expf(ex);
        }
    }

    /* Pre-compute decay from each position to end of chunk (for state update) */
#if defined(PICOLM_AVX512) || defined(PICOLM_AVX2) || defined(PICOLM_AVX) || defined(PICOLM_NEON)
    {
        float cum_last = cum_g[cs - 1];
        for (int j = 0; j < cs; j++) {
            float diff = cum_last - cum_g[j];
            if (diff > 50.0f) diff = 50.0f;
            if (diff < -50.0f) diff = -50.0f;
            decay_to_end[j] = expf(diff);
        }
    }
#endif

    /* Build decay mask: decay_mask[i][j] = exp(cum_g[i] - cum_g[j]) for j <= i */
    for (int i = 0; i < cs; i++) {
        for (int j = 0; j <= i; j++) {
            float dm;
            if (i == j) {
                dm = 1.0f;
            } else {
                float diff = cum_g[i] - cum_g[j];
                if (diff > 50.0f) diff = 50.0f;
                if (diff < -50.0f) diff = -50.0f;
                dm = expf(diff);
            }
            decay_mask[i * cs + j] = dm;
        }
        for (int j = i + 1; j < cs; j++) {
            decay_mask[i * cs + j] = 0.0f;
        }
    }

#if defined(PICOLM_AVX512) || defined(PICOLM_AVX2) || defined(PICOLM_AVX) || defined(PICOLM_NEON)
    /* === AVX-512 / AVX2 / NEON micro-kernel path === */

/* Kernel 2: Interaction matrix M = K @ K^T with decay mask */
    ssm_kernel_interaction(M_mat, k, decay_mask, d, cs);

    /* Kernel 1 + 1b: sk = S_init @ K^T and sq = S_init @ Q^T, fused so the
     * state matrix is streamed once instead of twice (see ssm_kernel_veffsq_n).
     * Both outputs are consumed later -- sk in Step 3, sq in Step 5 -- so it is
     * safe to compute sq this early. */
    ssm_kernel_veffsq_n(sk, sq, state, k, q, hv, d, cs);

    /* Step 3 (scalar post-processing): V_eff[i] = beta[i] * (v[i] - decay[i] * sk[i]) */
    for (int i = 0; i < cs; i++) {
        float decay_i = q_decay[i];
        float bt = beta[i];
        const float *vi = v + (size_t)i * hv;
        const float *ski = sk + (size_t)i * hv;
        float *veffi = v_eff + (size_t)i * hv;
        for (int r = 0; r < hv; r++) {
            veffi[r] = bt * (vi[r] - decay_i * ski[r]);
        }
    }

    /* Step 4: Forward substitution (sequential, scalar, cheap) */
    for (int i = 0; i < cs; i++) {
        float bt = beta[i];
        for (int r = 0; r < hv; r++) {
            float sum_mv = 0.0f;
            for (int j = 0; j < i; j++) {
                sum_mv += M_mat[i * cs + j] * v_hat[(size_t)j * hv + r];
            }
            v_hat[(size_t)i * hv + r] = v_eff[(size_t)i * hv + r] - bt * sum_mv;
        }
    }

    /* Kernel 1b: sq = S_init @ Q^T -- computed above, fused into kernel 1. */

    /* Kernel 3: kq = K @ Q^T with decay mask */
    ssm_kernel_output_cross(kq, k, q, decay_mask, d, cs);

    /* Step 5 (scalar assembly): out[i][r] = sq[i][r] * decay[i] + sum_{j<=i} kq[i][j] * v_hat[j][r] */
    for (int i = 0; i < cs; i++) {
        float decay_i = q_decay[i];
        const float *sqi = sq + (size_t)i * hv;
        float *outi = out + (size_t)i * hv;
        const float *kqi = kq + (size_t)i * cs;

        /* Initial state contribution (scaled by decay) */
        for (int r = 0; r < hv; r++) {
            outi[r] = sqi[r] * decay_i;
        }

        /* Intra-chunk contribution */
        for (int j = 0; j <= i; j++) {
            float attn = kqi[j];
            if (attn == 0.0f) continue;
            const float *vht = v_hat + (size_t)j * hv;
            for (int r = 0; r < hv; r++) {
                outi[r] += attn * vht[r];
            }
        }
    }

    /* Kernel 4: State update (in-place: decay + accumulate weighted outer products) */
    {
        float cum_last = cum_g[cs - 1];
        float total_decay;
        {
            float ex = cum_last;
            if (ex > 50.0f) ex = 50.0f;
            if (ex < -50.0f) ex = -50.0f;
            total_decay = expf(ex);
        }
        ssm_kernel_state_update_n(state, v_hat, k, decay_to_end, total_decay, hv, d, cs);
    }
#else
    /* === Scalar path (reference) === */

    /* Step 2: Compute interaction matrix M[i][j] = k_i . k_j * decay (scalar) */
    for (int i = 0; i < cs; i++) {
        const float *ki = k + i * d;
        for (int j = 0; j <= i; j++) {
            float dot = 0.0f;
            const float *kj = k + j * d;
            for (int di = 0; di < d; di++) dot += ki[di] * kj[di];
            M_mat[i * cs + j] = dot * decay_mask[i * cs + j];
        }
        for (int j = i + 1; j < cs; j++) {
            M_mat[i * cs + j] = 0.0f;
        }
    }

    /* Step 3: Compute V_eff[i] = beta[i] * (v[i] - decay[i] * S_init . k[i]) */
    for (int i = 0; i < cs; i++) {
        float decay_i = q_decay[i];
        float bt = beta[i];
        const float *ki = k + (size_t)i * d;
        for (int r = 0; r < hv; r++) {
            float s_dot_k = 0.0f;
            const float *st_row = state + (size_t)r * d;
            for (int c = 0; c < d; c++) s_dot_k += st_row[c] * ki[c];
            v_eff[(size_t)i * hv + r] = bt * (v[(size_t)i * hv + r] - decay_i * s_dot_k);
        }
    }

    /* Step 4: Forward substitution. */
    for (int i = 0; i < cs; i++) {
        float bt = beta[i];
        for (int r = 0; r < hv; r++) {
            float sum_mv = 0.0f;
            for (int j = 0; j < i; j++) {
                sum_mv += M_mat[i * cs + j] * v_hat[(size_t)j * hv + r];
            }
            v_hat[(size_t)i * hv + r] = v_eff[(size_t)i * hv + r] - bt * sum_mv;
        }
    }

    /* Step 5: Compute output. */
    for (int i = 0; i < cs; i++) {
        float decay_i = q_decay[i];
        const float *qi = q + i * d;

        /* Initial state contribution */
        for (int r = 0; r < hv; r++) {
            float s_dot_q = 0.0f;
            const float *st_row = state + (size_t)r * d;
            for (int c = 0; c < d; c++) s_dot_q += st_row[c] * qi[c];
            out[(size_t)i * hv + r] = s_dot_q * decay_i;
        }

        /* Intra-chunk contribution (includes j == i) */
        for (int j = 0; j <= i; j++) {
            float dm = decay_mask[i * cs + j];
            float k_dot_q = 0.0f;
            const float *kj = k + j * d;
            for (int di = 0; di < d; di++) k_dot_q += kj[di] * qi[di];
            float attn = k_dot_q * dm;
            const float *vht = v_hat + (size_t)j * hv;
            float *outi = out + (size_t)i * hv;
            for (int r = 0; r < hv; r++) outi[r] += attn * vht[r];
        }
    }

    /* Step 6: Update state for next chunk. */
    {
        float total_decay;
        {
            float cum = cum_g[cs - 1];
            if (cum > 50.0f) cum = 50.0f;
            if (cum < -50.0f) cum = -50.0f;
            total_decay = expf(cum);
        }

        for (int r = 0; r < hv; r++) {
            for (int c = 0; c < d; c++) {
                float update = 0.0f;
                for (int j = 0; j < cs; j++) {
                    float diff = cum_g[cs - 1] - cum_g[j];
                    float decay_to_end;
                    if (diff > 50.0f) diff = 50.0f;
                    if (diff < -50.0f) diff = -50.0f;
                    decay_to_end = expf(diff);
                    update += v_hat[(size_t)j * hv + r] * k[(size_t)j * d + c] * decay_to_end;
                }
                state[(size_t)r * d + c] = state[(size_t)r * d + c] * total_decay + update;
            }
        }
    }
#endif
}

/* Chunked SSM recurrence: replaces the sequential per-token loop.
 * Processes all n_tokens in chunks of CS, parallelized across v-heads.
 *
 * conv_batch layout: [n_tokens][conv_dim] where conv_dim = 2*qk_dim + value_dim
 *   Within each token: [Q[n_k_heads][d_state] | K[n_k_heads][d_state] | V[n_v_heads][head_v_dim]]
 * alpha_batch: [n_tokens][n_v_heads] gate_log values (log-space: softplus(alpha+dt_w)*a_w)
 * beta_batch:  [n_tokens][n_v_heads] sigmoid(beta) values
 * state:       [n_v_heads][d_state][d_state] recurrent state (updated in-place)
 * xb2_batch:   [n_tokens][value_dim] head-major output [h*head_v_dim + d]
 */
/* Defined further down (near the step profiler); forward-declared here because
 * the expensive helpers below check it for the PICOLM_SSM_SKIP timing probe. */
static int ssm_step_skipped(int idx);
static void ssm_chunked_recurrence(
        const float *conv_batch,
        const float *alpha_batch,
        const float *beta_batch,
        float *state,
        float *xb2_batch,
        int n_tokens, int value_dim,
        int d_state, int n_k_heads, int n_v_heads, int head_v_dim, int repeat,
        int conv_dim, int cs)
{
    /* Timing probe: PICOLM_SSM_SKIP=7 removes the recurrence entirely. */
    if (ssm_step_skipped(7)) return;
    /* cs: chunk size (from model->ssm_chunk_size, default 8, 0=auto)
     *
     * 8 is a measured optimum, not a guess. The chunked recurrence's cost has
     * three terms: a chunk-size-INDEPENDENT one (the veff+sq pass, S_init @ K^T
     * and @ Q^T, ~38 GOP for a 253-token Qwen3.6 prompt), a state-update term
     * that falls as 1/cs (the state is touched once per chunk, not per token),
     * and an intra-chunk term that grows as cs^2 (the interaction/forward-
     * substitution matrices). Measured on Qwen3.6-27B-IQ6_K, 253 tokens:
     *
     *     cs=  1  653-685 ms     state updates dominate
     *     cs=  4  505 ms
     *     cs=  8  491 ms         <- minimum
     *     cs= 16  530 ms
     *     cs= 32  676 ms
     *     cs= 64  816 ms         intra-chunk work dominates
     *     cs=128 1326 ms
     *     cs=256 1872 ms
     *
     * The old default was 64, i.e. ~1.7x slower than necessary and (because the
     * intra-chunk term is an O(cs^2) sum) also the most variance-prone choice.
     * cs=8 is additionally tighter run to run (26.1-26.5 tok/s vs 23.1-25.7).
     * Larger chunks are still worth it when the state is FAT relative to the
     * token count -- for prefill on a model with many v-heads or a big d_state,
     * re-tune rather than assuming 8. */
    if (cs <= 0) cs = 8; /* default */
    if (cs > n_tokens) cs = n_tokens;
    int n_chunks = (n_tokens + cs - 1) / cs;
    if (n_chunks < 1) n_chunks = 1;

    int qk_dim = d_state * n_k_heads;

    /* Compute scratch size per head for ssm_chunk_head_task.
     * Base: cum_g[cs] + q_decay[cs] + decay_mask[cs*cs] + M_mat[cs*cs]
     *       + v_eff[cs*d] + v_hat[cs*d]
     * AVX-512 extras: sk[cs*d] + sq[cs*d] + kq[cs*cs] + decay_to_end[cs]
     * Total: 3*cs + 3*cs*cs + 4*cs*d (for AVX-512)
     * For cs=64, d=128: ~38KB per head */
    size_t scratch_per_head = 3UL * cs + 3UL * cs * cs + 4UL * cs * (size_t)head_v_dim;
    scratch_per_head = (scratch_per_head + 15) & ~15UL;

    /* Allocate task contexts and per-head scratch separately to avoid stride issues */
    ssm_chunk_head_task_t *tasks = (ssm_chunk_head_task_t *)calloc(n_v_heads, sizeof(ssm_chunk_head_task_t));
    float *scratch_pool = (float *)calloc(n_v_heads * scratch_per_head, sizeof(float));
    if (!tasks || !scratch_pool) { fprintf(stderr, "OOM: chunk tasks\n"); exit(1); }
    for (int h = 0; h < n_v_heads; h++) {
        tasks[h].scratch = scratch_pool + (size_t)h * scratch_per_head;
    }

    /* Allocate gather buffers for contiguous chunk data.
     * Layout: [n_heads][cs][d] for Q/K/V, [n_v_heads][cs] for scalars.
     * This matches the access pattern in ssm_chunk_head_task:
     *   q[kh*cs*d + t*d + di], k[kh*cs*d + t*d + di], v[h*cs*d + t*d + di]
     *   gate_log[h*cs + t], beta[h*cs + t] */
    size_t cs_alloc = cs; /* runtime chunk size */
    float *chunk_q = (float *)malloc(cs_alloc * (size_t)n_k_heads * (size_t)d_state * sizeof(float));
    float *chunk_k = (float *)malloc(cs_alloc * (size_t)n_k_heads * (size_t)d_state * sizeof(float));
    float *chunk_v = (float *)malloc(cs_alloc * (size_t)n_v_heads * (size_t)head_v_dim * sizeof(float));
    /* chunk_out holds one [head_v_dim] row per (v-head, token). It used to be
     * sized cs_alloc * n_v_heads * d_state and written with d_state-sized
     * memcpy()s, which is only correct while head_v_dim == d_state. */

    float *chunk_beta = (float *)malloc(cs_alloc * (size_t)n_v_heads * sizeof(float));
    float *gate_log = (float *)malloc(cs_alloc * (size_t)n_v_heads * sizeof(float));
    float *chunk_out = (float *)malloc(cs_alloc * (size_t)n_v_heads * (size_t)head_v_dim * sizeof(float));
    if (!chunk_q || !chunk_k || !chunk_v || !chunk_beta || !gate_log || !chunk_out) {
        fprintf(stderr, "OOM: chunk gather buffers\n"); exit(1);
    }

    /* Process chunk by chunk */
    for (int ci = 0; ci < n_chunks; ci++) {
        int cs_actual = (ci == n_chunks - 1) ? (n_tokens - ci * cs) : cs;
        if (cs_actual <= 0) break;
        int chunk_start = ci * cs;

        /* Gather Q, K, V, beta, gate_log for this chunk.
         * Layout: [n_heads][cs_actual][d] for Q/K/V, [n_v_heads][cs_actual] for scalars. */
        for (int h = 0; h < n_k_heads; h++) {
            for (int t = 0; t < cs_actual; t++) {
                const float *tok = conv_batch + (chunk_start + t) * conv_dim;
                memcpy(chunk_q + (size_t)h * cs_actual * d_state + t * d_state,
                       tok + h * d_state, d_state * sizeof(float));
                memcpy(chunk_k + (size_t)h * cs_actual * d_state + t * d_state,
                       tok + qk_dim + h * d_state, d_state * sizeof(float));
            }
        }
        for (int h = 0; h < n_v_heads; h++) {
            for (int t = 0; t < cs_actual; t++) {
                const float *tok = conv_batch + (chunk_start + t) * conv_dim;
                memcpy(chunk_v + (size_t)h * cs_actual * head_v_dim + t * head_v_dim,
                       tok + 2 * qk_dim + h * head_v_dim, head_v_dim * sizeof(float));
                chunk_beta[h * cs_actual + t] = beta_batch[(chunk_start + t) * n_v_heads + h];
                gate_log[h * cs_actual + t] = alpha_batch[(chunk_start + t) * n_v_heads + h];
            }
        }

        /* Initialize each task */
        for (int h = 0; h < n_v_heads; h++) {
            tasks[h].idx = h;
            tasks[h].d_state = d_state;
            tasks[h].cs = cs_actual;
            tasks[h].repeat = repeat;
            tasks[h].n_k_heads = n_k_heads;
            tasks[h].head_v_dim = head_v_dim;
            /* Now Q/K/V are contiguous [cs_actual][n_heads][d], so we can slice by head */
            tasks[h].q = chunk_q;
            tasks[h].k = chunk_k;
            tasks[h].v = chunk_v;
            tasks[h].gate_log = gate_log;
            tasks[h].beta = chunk_beta;
            tasks[h].state = state;
            /* Output: [cs_actual][d_state] per v-head */
            tasks[h].out = chunk_out + (size_t)h * cs_actual * head_v_dim;
        }

        /* Process all v-heads in parallel */
        tensor_parallel_for(n_v_heads, ssm_chunk_head_task, tasks);

        /* Reshape output from [n_v_heads][cs_actual][d_state] to [cs_actual][value_dim] head-major.
         * chunk_out[h * cs_actual * d_state + t * d_state + r] -> xb2_batch[(chunk_start+t)*value_dim + h*head_v_dim + r] */
        for (int t = 0; t < cs_actual; t++) {
            float *out_tok = xb2_batch + (chunk_start + t) * value_dim;
            for (int h = 0; h < n_v_heads; h++) {
                const float *oh = chunk_out + (size_t)h * cs_actual * head_v_dim + (size_t)t * head_v_dim;
                float *od = out_tok + h * head_v_dim;
                memcpy(od, oh, head_v_dim * sizeof(float));
            }
        }

            }

    free(tasks); free(scratch_pool);
    free(chunk_q); free(chunk_k); free(chunk_v);
    free(chunk_beta); free(gate_log); free(chunk_out);
}

#ifdef PICOLM_GPU
/* Persistent device scratch buffers for ssm_forward()'s device-native
 * vecdot calls (picolm_gpu_ssm_vecdot_dev). The _dev variant needs
 * device-resident x/out pointers -- weights and head_map are already
 * device-resident from model load, but the activation (s->xb) lives
 * on the host and the small per-head output needs a device buffer
 * before D2H back. Sized once from dim/n_v_heads and reused. */
static void *g_ssm_vecdot_x_dev = NULL;
static size_t g_ssm_vecdot_x_bytes = 0;
static void *g_ssm_vecdot_out_dev = NULL;
static size_t g_ssm_vecdot_out_bytes = 0;
static int g_ssm_vecdot_device = -1;

static int ssm_vecdot_dev_scratch_ensure(int device, size_t x_bytes, size_t out_bytes) {
    if (g_ssm_vecdot_device != device) {
        g_ssm_vecdot_x_dev = NULL; g_ssm_vecdot_x_bytes = 0;
        g_ssm_vecdot_out_dev = NULL; g_ssm_vecdot_out_bytes = 0;
        g_ssm_vecdot_device = device;
    }
    if (!g_ssm_vecdot_x_dev || g_ssm_vecdot_x_bytes < x_bytes) {
        g_ssm_vecdot_x_dev = picolm_gpu_alloc_device(x_bytes, device);
        if (!g_ssm_vecdot_x_dev) return 0;
        g_ssm_vecdot_x_bytes = x_bytes;
    }
    if (!g_ssm_vecdot_out_dev || g_ssm_vecdot_out_bytes < out_bytes) {
        g_ssm_vecdot_out_dev = picolm_gpu_alloc_device(out_bytes, device);
        if (!g_ssm_vecdot_out_dev) return 0;
        g_ssm_vecdot_out_bytes = out_bytes;
    }
    return 1;
}

/* Device scratch buffers for batched matmul via picolm_gpu_matmul_dev.
 * Unlike the host-wrapper picolm_gpu_matmul() (called via matmul()/
 * tensor_set_gpu_tensor), which does TWO gpuDeviceSynchronize() calls
 * per Q8_0 matmul (one after quantize-x, one after the matmul kernel),
 * matmul_dev has zero internal syncs. Kernels on the same stream
 * execute in submission order, so two back-to-back matmul_dev calls
 * need only one sync total -- when host code actually reads results.
 * This is ~4x fewer syncs for the attn_qkv+attn_gate_ssm pair (1 vs 4). */
static void *g_ssm_mm_xb_dev = NULL;      static size_t g_ssm_mm_xb_bytes = 0;
static void *g_ssm_mm_qkv_dev = NULL;     static size_t g_ssm_mm_qkv_bytes = 0;
static void *g_ssm_mm_gate_dev = NULL;    static size_t g_ssm_mm_gate_bytes = 0;
static void *g_ssm_mm_outin_dev = NULL;   static size_t g_ssm_mm_outin_bytes = 0;
static void *g_ssm_mm_outres_dev = NULL;  static size_t g_ssm_mm_outres_bytes = 0;
static int g_ssm_mm_device = -1;

static int ssm_mm_alloc(void **buf, size_t *cap, size_t need, int device) {
    if (*buf && *cap >= need) return 1;
    *buf = picolm_gpu_alloc_device(need, device);
    if (!*buf) { *cap = 0; return 0; }
    *cap = need;
    return 1;
}

static int ssm_qkv_gate_dev_scratch_ensure(int device, size_t xb_bytes,
                                            size_t qkv_bytes, size_t gate_bytes) {
    if (g_ssm_mm_device != device) {
        g_ssm_mm_xb_dev = NULL; g_ssm_mm_xb_bytes = 0;
        g_ssm_mm_qkv_dev = NULL; g_ssm_mm_qkv_bytes = 0;
        g_ssm_mm_gate_dev = NULL; g_ssm_mm_gate_bytes = 0;
        g_ssm_mm_outin_dev = NULL; g_ssm_mm_outin_bytes = 0;
        g_ssm_mm_outres_dev = NULL; g_ssm_mm_outres_bytes = 0;
        g_ssm_mm_device = device;
    }
    return ssm_mm_alloc(&g_ssm_mm_xb_dev, &g_ssm_mm_xb_bytes, xb_bytes, device) &&
           ssm_mm_alloc(&g_ssm_mm_qkv_dev, &g_ssm_mm_qkv_bytes, qkv_bytes, device) &&
           ssm_mm_alloc(&g_ssm_mm_gate_dev, &g_ssm_mm_gate_bytes, gate_bytes, device);
}

static int ssm_out_dev_scratch_ensure(int device, size_t in_bytes, size_t out_bytes) {
    if (g_ssm_mm_device != device) {
        g_ssm_mm_xb_dev = NULL; g_ssm_mm_xb_bytes = 0;
        g_ssm_mm_qkv_dev = NULL; g_ssm_mm_qkv_bytes = 0;
        g_ssm_mm_gate_dev = NULL; g_ssm_mm_gate_bytes = 0;
        g_ssm_mm_outin_dev = NULL; g_ssm_mm_outin_bytes = 0;
        g_ssm_mm_outres_dev = NULL; g_ssm_mm_outres_bytes = 0;
        g_ssm_mm_device = device;
    }
    return ssm_mm_alloc(&g_ssm_mm_outin_dev, &g_ssm_mm_outin_bytes, in_bytes, device) &&
           ssm_mm_alloc(&g_ssm_mm_outres_dev, &g_ssm_mm_outres_bytes, out_bytes, device);
}
#endif

void ssm_forward(model_t *m, run_state_t *s, float *x, float *residual,
                        layer_weights_t *lw, int il, int pos, void *gpu_lw) {
#ifndef PICOLM_GPU
    (void)gpu_lw;
    (void)pos;
#endif
    /* PICOLM_PREFILL_CPU / PICOLM_SSM_PREFILL_CPU: suppress all GPU dispatches.
     * Setting gpu_lw to NULL causes all #ifdef PICOLM_GPU blocks
     * below to skip GPU kernels and use CPU fallbacks. */
    if (getenv("PICOLM_PREFILL_CPU") || getenv("PICOLM_SSM_PREFILL_CPU")) {
        gpu_lw = NULL;
        /* Also clear the global gpu_tensor. When SSM hybrid fallback runs
         * inside the GPU ubatch loop, gpu_tensor may still point to a stale
         * tensor from a previous attention layer's matmul, causing matmul_batch()
         * to incorrectly dispatch to GPU with wrong weight dimensions. */
#ifdef PICOLM_GPU
        tensor_set_gpu_tensor(NULL, 0);
#endif
    }

    model_config_t *c = &m->config;
    int dim = c->n_embd;
    int d_conv = c->ssm_d_conv;
    int d_state = c->ssm_d_state;
    int n_k_heads = c->ssm_n_group;
    int n_v_heads = c->ssm_dt_rank;
    int conv_dim = 2 * d_state * n_k_heads + c->ssm_d_inner;
    int head_v_dim = c->ssm_d_inner / n_v_heads;
    float eps = c->rms_norm_eps;
    
    /* Qwen3.5 GGUF v-head reorder parameters (used throughout this function) */
    int n_k = c->ssm_n_group;
    int n_vpk = n_v_heads / n_k;
    int half_vpk = n_vpk / 2;
    int do_remap = !m->from_safetensors && n_k > 0 && n_k < n_v_heads && half_vpk > 0;

    /* Scratch space: dedicated SSM buffer */
    float *tmp = s->ssm_tmp;

    /* 1. RMSNorm (attn_norm) */
    /* Qwen4: the hyper-connection mixer already produced the (normalised)
     * sublayer input; there is no attn_norm tensor. */
    if (s->ssm_no_input_norm) memcpy(s->xb, x, (size_t)dim * sizeof(float));
    else rmsnorm(s->xb, x, s->attn_norm_w[il], dim, eps);
#ifdef DEBUG_SSM
    if (il == 0 && pos == 0) dbg_vec("xb[:8]", s->xb, 8, 8);
#endif
    /* 2. QKV projection: qkv_mixed = matmul(attn_qkv, xb) -> [conv_dim] */
    /* 3. Z gate: z = matmul(attn_gate_ssm, xb) -> [value_dim] */
    /* Batched: both read the same xb, so one H2D, two matmul_dev,
     * one sync, two D2H. Replaces two matmul() calls each doing
     * H2D + 2x sync + D2H (4 syncs total for Q8_0 -> 1 sync). */
    int ssm_qkv_gate_gpu_done = 0;
#ifdef PICOLM_GPU
    if (gpu_lw) {
        gpu_layer_weights_t *gl = (gpu_layer_weights_t *)gpu_lw;
        size_t xb_bytes = (size_t)dim * sizeof(float);
        size_t qkv_bytes = (size_t)conv_dim * sizeof(float);
        size_t gate_bytes = (size_t)c->ssm_d_inner * sizeof(float);
        if (gl->attn_qkv && gl->attn_gate_ssm &&
            ssm_qkv_gate_dev_scratch_ensure(m->gpu.device, xb_bytes, qkv_bytes, gate_bytes) &&
            picolm_gpu_memcpy(g_ssm_mm_xb_dev, s->xb, xb_bytes, 1, m->gpu.device) &&
            picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_qkv,
                                   g_ssm_mm_qkv_dev, g_ssm_mm_xb_dev, 1, m->gpu.device, 0, 0) &&
            picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_gate_ssm,
                                   g_ssm_mm_gate_dev, g_ssm_mm_xb_dev, 1, m->gpu.device, 0, 0) &&
            picolm_gpu_sync(m->gpu.device) &&
            picolm_gpu_memcpy(s->q, g_ssm_mm_qkv_dev, qkv_bytes, -1, m->gpu.device) &&
            picolm_gpu_memcpy(s->xb2, g_ssm_mm_gate_dev, gate_bytes, -1, m->gpu.device)) {
            ssm_qkv_gate_gpu_done = 1;
        }
    }
#endif
    if (!ssm_qkv_gate_gpu_done)
    {
        matmul(s->q, s->xb, lw->attn_qkv, dim, conv_dim, lw->type_attn_qkv);
        matmul(s->xb2, s->xb, lw->attn_gate_ssm, dim, c->ssm_d_inner, lw->type_attn_gate_ssm);
    }
#ifdef DEBUG_SSM
    if (il == 0 && pos == 0) dbg_vec("qkv[:8]", s->q, 8, 8);
#endif
    /* If GGUF reorders v-head rows, convert xb2 from GGUF order to sequential order */
    if (do_remap) {
        float *xb2_tmp = (float *)malloc(c->ssm_d_inner * sizeof(float));
        memcpy(xb2_tmp, s->xb2, c->ssm_d_inner * sizeof(float));
        for (int h = 0; h < n_v_heads; h++) {
            int gh = qwen35_vhead_gguf(h, n_vpk, n_k);
            memcpy(s->xb2 + h * head_v_dim, xb2_tmp + gh * head_v_dim, head_v_dim * sizeof(float));
        }
        free(xb2_tmp);
        if (il == 0 || il == 8 || il == 16 || il == 32 || il == 48 || il == 60) {
            }
    }

    /* 4. Convolution: compute BEFORE shifting conv_state */
    float *conv_state = s->ssm_conv_state[il];
    int state_stride = conv_dim;
    int n_state_rows = d_conv - 1;
    float *conv_output = tmp; /* [conv_dim] */
    float *conv1d_w = s->ssm_conv1d_w[il];
    for (int co = 0; co < conv_dim; co++) {
        float sum = 0.0f;
        for (int d = 0; d < n_state_rows; d++) {
            sum += conv1d_w[d + co * d_conv] * conv_state[d * state_stride + co];
        }
        sum += conv1d_w[(d_conv - 1) + co * d_conv] * s->q[co];
        float v = sum;
        conv_output[co] = v * (1.0f / (1.0f + expf(-v))); /* silu */
    }
#ifdef DEBUG_SSM
    if (il == 0 && pos == 0) dbg_vec("conv_out[:8]", conv_output, 8, 8);
#endif

    /* Shift conv_state left and append new token */
    for (int r = 0; r < n_state_rows - 1; r++) {
        memcpy(conv_state + r * state_stride, conv_state + (r + 1) * state_stride, state_stride * sizeof(float));
    }
    memcpy(conv_state + (n_state_rows - 1) * state_stride, s->q, state_stride * sizeof(float));

    /* 6. Split into Q, K, V from conv_output (contiguous layout)
     * conv_output: [conv_dim] = [q_part + k_part + v_part]
     * Q: [head_k_dim, n_k_heads] stored head-major: [h*d_state + d]
     * K: [head_k_dim, n_k_heads] stored head-major
     * V: [head_v_dim, n_v_heads] stored head-major
     */
    int qk_dim = d_state * n_k_heads;
    float *q_conv = tmp + conv_dim; /* [qk_dim] */
    float *k_conv = tmp + conv_dim + qk_dim; /* [qk_dim] */
    float *v_conv = tmp + conv_dim + 2 * qk_dim; /* [c->ssm_d_inner] */

    memcpy(q_conv, conv_output, qk_dim * sizeof(float));
    memcpy(k_conv, conv_output + qk_dim, qk_dim * sizeof(float));
    memcpy(v_conv, conv_output + 2 * qk_dim, c->ssm_d_inner * sizeof(float));

    /* If GGUF reorders V channels, convert v_conv from GGUF order to sequential order */
    if (do_remap) {
        float *v_conv_tmp = (float *)malloc(c->ssm_d_inner * sizeof(float));
        memcpy(v_conv_tmp, v_conv, c->ssm_d_inner * sizeof(float));
        for (int h = 0; h < n_v_heads; h++) {
            int gh = qwen35_vhead_gguf(h, n_vpk, n_k);
            memcpy(v_conv + h * head_v_dim, v_conv_tmp + gh * head_v_dim, head_v_dim * sizeof(float));
        }
        free(v_conv_tmp);
    }

    /* 7. L2 normalize Q and K per k_head */
    for (int h = 0; h < n_k_heads; h++) {
        float *qh = q_conv + h * d_state;
        float nrm = 0.0f;
        for (int d = 0; d < d_state; d++) nrm += qh[d] * qh[d];
        nrm = 1.0f / sqrtf(nrm + 1e-12f);
        for (int d = 0; d < d_state; d++) qh[d] *= nrm;
    }
    for (int h = 0; h < n_k_heads; h++) {
        float *kh = k_conv + h * d_state;
        float nrm = 0.0f;
        for (int d = 0; d < d_state; d++) nrm += kh[d] * kh[d];
        nrm = 1.0f / sqrtf(nrm + 1e-12f);
        for (int d = 0; d < d_state; d++) kh[d] *= nrm;
    }

    /* 8. Scale Q by 1/sqrt(d_state) */
    float q_scale = 1.0f / sqrtf((float)d_state);
    for (int i = 0; i < qk_dim; i++) q_conv[i] *= q_scale;
#ifdef DEBUG_SSM
    if (il == 0 || il == 8 || il == 16 || il == 32 || il == 48 || il == 60) {
        dbg_vec("q_conv_scaled[:8]", q_conv, 8, 8);
        dbg_vec("k_conv_scaled[:8]", k_conv, 8, 8);
    }
#endif

    /* Alpha/beta per-head projections share the same activation vector
     * (s->xb) across every one of the (up to dozens of) v-heads -- quantize
     * it to Q8_0 once here and reuse the fast int8 x int8 kernels
     * (vec_dot_q8_0_q8_0_deltas / vec_dot_q4_0_q8_0) for whichever of
     * alpha/beta uses a Q8_0 or Q4_0 weight, instead of the mixed
     * int8-weight x float32-activation kernel vec_dot()'s generic
     * dispatch falls back to for those types -- same fix already applied
     * to attn_core's K-dot product and to the FFN/projection matmuls. */
    uint8_t xb_q8_stack[8192 / 32 * 34];
    void *xb_q8 = (size_t)(dim / 32) * 34 <= sizeof(xb_q8_stack) ? (void *)xb_q8_stack : malloc((size_t)(dim / 32) * 34);
    float xb_q8_d_stack[8192 / 32];
    float *xb_q8_d = (dim / 32) <= (int)(sizeof(xb_q8_d_stack) / sizeof(float)) ? xb_q8_d_stack : (float *)malloc(sizeof(float) * (dim / 32));
    {
        int nb_xb = dim / 32;
        quantize_row_q8_0(s->xb, xb_q8, dim);
        const block_q8_0 *xqb = (const block_q8_0 *)xb_q8;
        for (int k = 0; k < nb_xb; k++) xb_q8_d[k] = fp16_to_fp32_lookup(xqb[k].d);
    }

    /* 9. Alpha: alpha = matmul(ssm_alpha, xb) + ssm_dt.bias -> [dt_rank] */
    /* GGUF stores [dim, n_v_heads] column-major: each head has dim contiguous elements */
    /* GGUF v-heads may be in tiled/interleaved order. Map sequential h -> GGUF head index. */
    /* Mapping: sequential [k0v0, k0v1, k0v2, ..., k0v7, k1v0, ...] */
    /*           GGUF     [k0v0, k0v2, k0v4, k0v6, k1v0, ..., k0v1, k0v3, ...] */
    /* Helper: map sequential head h -> GGUF head index gh */
    /* qwen35_vhead_gguf defined at file scope */
#ifdef PICOLM_GPU
    /* Upload xb once, shared by both alpha and beta device-native vecdot.
     * Weights (ssm_alpha_dev/ssm_beta_dev) and head_map are already
     * device-resident from model load. Only the activation needs per-call H2D
     * (~20KB) instead of picolm_gpu_ssm_vecdot()'s ~255KB weight re-upload. */
    int ssm_vecdot_gpu_ready = 0;
    if (gpu_lw && m->gpu.active && m->gpu.kv_active) {
        size_t vx_bytes = (size_t)dim * sizeof(float);
        size_t vout_bytes = (size_t)n_v_heads * sizeof(float);
        if (ssm_vecdot_dev_scratch_ensure(m->gpu.device, vx_bytes, vout_bytes) &&
            picolm_gpu_memcpy(g_ssm_vecdot_x_dev, s->xb, vx_bytes, 1, m->gpu.device)) {
            ssm_vecdot_gpu_ready = 1;
        }
    }
    const int *ssm_vecdot_hmap_dev = do_remap ? (const int *)m->gpu.ssm_head_map_dev : NULL;
#endif
    float *alpha_out = tmp + conv_dim + 2 * qk_dim + c->ssm_d_inner; /* [dt_rank] */
    {
        gguf_type_t alpha_type = lw->type_ssm_alpha;
        size_t row_bytes = gguf_type_row_size(alpha_type, dim);
        int alpha_map[256];
        for (int h = 0; h < n_v_heads; h++) alpha_map[h] = do_remap ? qwen35_vhead_gguf(h, n_vpk, n_k) : h;
#ifdef PICOLM_GPU
        if (gpu_lw && ssm_vecdot_gpu_ready && m->gpu.ssm_alpha_dev[il] &&
            (!do_remap || ssm_vecdot_hmap_dev) &&
            (alpha_type == GGUF_TYPE_F32 || alpha_type == GGUF_TYPE_Q4_0 || alpha_type == GGUF_TYPE_Q8_0 || alpha_type == GGUF_TYPE_Q6_K || alpha_type == GGUF_TYPE_IQ6_K) &&
            picolm_gpu_ssm_vecdot_dev(g_ssm_vecdot_out_dev, g_ssm_vecdot_x_dev,
                                       m->gpu.ssm_alpha_dev[il], alpha_type, dim,
                                       n_v_heads, (int)row_bytes, ssm_vecdot_hmap_dev,
                                       m->gpu.device) &&
            picolm_gpu_sync(m->gpu.device) &&
            picolm_gpu_memcpy(alpha_out, g_ssm_vecdot_out_dev,
                               (size_t)n_v_heads * sizeof(float), -1, m->gpu.device)) {
            for (int h = 0; h < n_v_heads; h++) alpha_out[h] += s->ssm_dt_w[il][h];
        } else
#endif
        {
            for (int h = 0; h < n_v_heads; h++) {
                int gh = alpha_map[h];
                /* R4/R8 types interleave 4/8 rows per block: row gh lives in
                 * group gh/rpb at index gh%rpb, so a plain gh*row_bytes walk
                 * (and vec_dot's hardcoded row 0) is wrong for 3 of every 4
                 * heads. vec_dot_row() resolves the group and row. */
                const uint8_t *head_data = (const uint8_t *)gguf_type_row_ptr(lw->ssm_alpha, alpha_type, row_bytes, gh);
                float sum;
                if (alpha_type == GGUF_TYPE_Q8_0) sum = vec_dot_q8_0_q8_0_deltas(xb_q8, xb_q8_d, head_data, dim);
                else if (alpha_type == GGUF_TYPE_Q4_0) sum = vec_dot_q4_0_q8_0(head_data, xb_q8, dim);
                else sum = vec_dot_row(lw->ssm_alpha, s->xb, dim, alpha_type, gh);
                alpha_out[h] = sum + s->ssm_dt_w[il][h];
            }
        }
        /* alpha_map is stack-allocated */
    }
#ifdef DEBUG_SSM
    if (il == 0 && pos == 0) dbg_vec("alpha[:8]", alpha_out, n_v_heads, 8);
#endif

    /* gate = ssm_a * softplus(alpha) -> [dt_rank] */
    float *gate = alpha_out + n_v_heads; /* [dt_rank] */
    for (int h = 0; h < n_v_heads; h++) {
        float a = alpha_out[h];
        float sp = (a > 20.0f) ? a : (a < -20.0f) ? expf(a) : logf(1.0f + expf(a));
        gate[h] = sp * s->ssm_a_w[il][h];
    }
#ifdef DEBUG_SSM
    if (il == 0 && pos == 0) dbg_vec("gate[:8]", gate, n_v_heads, 8);
#endif

    /* 10. Beta: sigmoid(matmul(ssm_beta, xb)) -> [dt_rank] */
    /* GGUF stores [dim, n_v_heads] column-major, v-heads may be tiled/interleaved */
    float *beta = gate + n_v_heads; /* [dt_rank] */
    {
        gguf_type_t beta_type = lw->type_ssm_beta;
        size_t row_bytes = gguf_type_row_size(beta_type, dim);
        int beta_map[256];
        for (int h = 0; h < n_v_heads; h++) beta_map[h] = do_remap ? qwen35_vhead_gguf(h, n_vpk, n_k) : h;
#ifdef PICOLM_GPU
        if (gpu_lw && ssm_vecdot_gpu_ready && m->gpu.ssm_beta_dev[il] &&
            (!do_remap || ssm_vecdot_hmap_dev) &&
            (beta_type == GGUF_TYPE_F32 || beta_type == GGUF_TYPE_Q4_0 || beta_type == GGUF_TYPE_Q8_0 || beta_type == GGUF_TYPE_Q6_K || beta_type == GGUF_TYPE_IQ6_K) &&
            picolm_gpu_ssm_vecdot_dev(g_ssm_vecdot_out_dev, g_ssm_vecdot_x_dev,
                                       m->gpu.ssm_beta_dev[il], beta_type, dim,
                                       n_v_heads, (int)row_bytes, ssm_vecdot_hmap_dev,
                                       m->gpu.device) &&
            picolm_gpu_sync(m->gpu.device) &&
            picolm_gpu_memcpy(beta, g_ssm_vecdot_out_dev,
                               (size_t)n_v_heads * sizeof(float), -1, m->gpu.device)) {
            for (int h = 0; h < n_v_heads; h++) beta[h] = 1.0f / (1.0f + expf(-beta[h]));
        } else
#endif
        {
            for (int h = 0; h < n_v_heads; h++) {
                int gh = beta_map[h];
                const uint8_t *head_data = (const uint8_t *)gguf_type_row_ptr(lw->ssm_beta, beta_type, row_bytes, gh);
                float sum;
                if (beta_type == GGUF_TYPE_Q8_0) sum = vec_dot_q8_0_q8_0_deltas(xb_q8, xb_q8_d, head_data, dim);
                else if (beta_type == GGUF_TYPE_Q4_0) sum = vec_dot_q4_0_q8_0(head_data, xb_q8, dim);
                else sum = vec_dot_row(lw->ssm_beta, s->xb, dim, beta_type, gh);
                beta[h] = 1.0f / (1.0f + expf(-sum));
            }
        }
        /* beta_map is stack-allocated */
    }
    if (xb_q8 != (void *)xb_q8_stack) free(xb_q8);
    if (xb_q8_d != xb_q8_d_stack) free(xb_q8_d);
#ifdef DEBUG_SSM
    if (il == 0 && pos == 0) dbg_vec("beta[:8]", beta, n_v_heads, 8);
#endif

    /* 11. Gate expansion: exp(gate) -> [dt_rank] */
    float *gate_exp = beta + n_v_heads; /* [dt_rank] */
    for (int h = 0; h < n_v_heads; h++) {
        float g = gate[h];
        float ge = (g < -50.0f) ? 0.0f : expf(g);
        gate_exp[h] = ge;
    }
#ifdef DEBUG_SSM
    if (il == 0 && pos == 0) dbg_vec("gate_exp[:8]", gate_exp, n_v_heads, 8);
#endif

    /* 12-17. State recurrence, threaded across n_v_heads (each head's
     * [d_state x d_state] state block is fully independent -- no
     * cross-head data dependency within a single token, only token-to-
     * token via `state` persisting across calls). Previously this was
     * four separate fully-serial for-h loops (decay/sk/update/output)
     * with zero threading on what is the dominant per-token FLOP cost
     * for SSM layers (O(n_v_heads * d_state^2) each for sk/update/output). */
    float *state = s->ssm_state[il];
    int repeat = n_v_heads / n_k_heads;
    float *ssm_output = gate_exp + n_v_heads; /* [d_state * n_v_heads], dim-major */

    ssm_head_ctx_t ssm_ctx;
    ssm_ctx.state = state; ssm_ctx.d_state = d_state; ssm_ctx.head_v_dim = head_v_dim;
    ssm_ctx.n_v_heads = n_v_heads; ssm_ctx.repeat = repeat;
    ssm_ctx.q_conv = q_conv; ssm_ctx.k_conv = k_conv; ssm_ctx.v_conv = v_conv;
    ssm_ctx.gate_exp = gate_exp; ssm_ctx.beta = beta;
    ssm_ctx.ssm_output = ssm_output; /* shared, dim-major [d*n_v_heads+h] */
#ifdef PICOLM_GPU
    if (1) {
        int rec_done = 0;
        /* Only treat the device recurrence state as authoritative when the GPU
         * pipeline is actually running. model_core.c pre-allocates (and zeroes)
         * ssm_state_dev[] for models whose KV cache was vetoed -- e.g. a hybrid
         * Qwen3.6 with -ctk/-ctv q8_0, where GPU attention requires F16 -- so a
         * bare non-NULL test is NOT the same as "the device copy is live".
         * Taking this branch on a pre-allocated-but-unused buffer made the GPU
         * recurrence the sole writer of state that was never in sync with the
         * host, which produced cudaErrorIllegalAddress (700) and then a cascade
         * of bogus OOMs. Requiring kv_active makes the CPU path run normally
         * instead -- the soft fallback. */
        /* PICOLM_NGL hybrid split: a device SSM state buffer may exist (it is
         * pre-allocated for every SSM layer) while THIS layer was moved to the
         * CPU. Running the device recurrence then makes VRAM the sole writer of
         * state the host also owns, which is the corruption the comment below
         * describes. The layer must be inside the GPU range as well. */
        if (m->gpu.ssm_state_dev[il] && m->gpu.kv_active &&
            (il < m->gpu.n_gpu_layers)) {
            /* m->gpu.ssm_state_dev[il] is the ONLY up-to-date copy of this
             * layer's recurrence state once GPU-native decode is running:
             * picolm_gpu_ssm_recurrence_dev() deliberately never D2H's the
             * state back to s->ssm_state[il] (that round-trip is exactly
             * what the persistent-state optimization exists to avoid, see
             * "State remains on device - no D2H needed" in backend_gpu.cu).
             * s->ssm_state[il] (== `state` below) is therefore stale/
             * divergent from the moment the first token after prefill goes
             * through this path, and only gets further out of date with
             * every subsequent token.
             *
             * Previously, a failed recurrence_dev call here silently fell
             * back to picolm_gpu_ssm_recurrence(state, ...) or the CPU
             * tensor_parallel_for path -- both of which read that same
             * stale `state`. That computes ssm_output for this token from
             * the wrong starting state (corrupting this token's logits,
             * which then feeds back into generation as the next input
             * token), while leaving the real, correct device state
             * un-updated for this token -- a silent, undetectable
             * correctness bug. A transient failure here (e.g. gpuMalloc
             * contention) becomes far more likely under added system load
             * (such as running under `perf record`), which is consistent
             * with the early-stop/garbage-output reports.
             *
             * Retry once (transient GPU errors are typically one-off),
             * then fail loudly rather than silently corrupting output. */
            if (picolm_gpu_ssm_recurrence_dev(m->gpu.ssm_state_dev[il],
                                               q_conv, k_conv, v_conv,
                                               gate_exp, beta, ssm_output,
                                               n_v_heads, d_state, head_v_dim, repeat, m->gpu.device)) {
                rec_done = 1;
            } else if (picolm_gpu_ssm_recurrence_dev(m->gpu.ssm_state_dev[il],
                                               q_conv, k_conv, v_conv,
                                               gate_exp, beta, ssm_output,
                                               n_v_heads, d_state, head_v_dim, repeat, m->gpu.device)) {
                fprintf(stderr, "WARN: GPU SSM recurrence retry succeeded "
                        "(layer %d, pos %d) after an initial failure -- "
                        "investigate transient GPU errors.\n", il, pos);
                rec_done = 1;
            } else {
                fprintf(stderr, "FATAL: GPU SSM recurrence failed twice for "
                        "layer %d, pos %d with device-resident state present. "
                        "Falling back to CPU/host state here would silently "
                        "corrupt this and all subsequent tokens (device state "
                        "is the sole up-to-date copy and is not host-synced "
                        "per-token). Aborting instead of producing wrong "
                        "output. Check GPU memory pressure/errors.\n", il, pos);
                abort();
            }
        }
        if (!rec_done) {
            /* No device-resident state exists for this layer (e.g. GPU
             * disabled, or state never allocated) -- `state` (host) is the
             * authoritative copy in this case, so these paths are safe. */
            if (!picolm_gpu_ssm_recurrence(state, q_conv, k_conv, v_conv,
                                            gate_exp, beta, ssm_output,
                                            n_v_heads, d_state, head_v_dim, repeat, m->gpu.device)) {
                tensor_parallel_for(n_v_heads, ssm_head_task, &ssm_ctx);
            }
        }
    } else
#endif
    {
        tensor_parallel_for(n_v_heads, ssm_head_task, &ssm_ctx);
    }
#ifdef DEBUG_SSM
    if (il == 0 && pos == 0) dbg_vec("ssm_out_pre[:8]", ssm_output, head_v_dim, 8);
#endif

    /* 18. Gated normalization */
    /* ssm_output: [d * n_v_heads + h] (dim-major from delta_net output) */
    float *norm_w = s->ssm_norm_w[il]; /* [head_v_dim] */
    float *final_output = ssm_output + d_state * n_v_heads; /* [head_v_dim * n_v_heads] */
    {
        int gn_done = 0;
#ifdef PICOLM_GPU
        /* Try GPU gated norm if GPU is active.
         * Note: we pass head_map=NULL so the kernel writes in sequential order.
         * The GGUF v-head remap (do_remap) is handled separately in step 19. */
        if (gpu_lw && m->gpu.active && m->gpu.kv_active && !s->ssm_gate_sigmoid) {
            if (picolm_gpu_ssm_gated_norm(final_output, ssm_output, s->xb2,
                                           norm_w, NULL, head_v_dim, n_v_heads, eps,
                                           m->gpu.device)) {
                gn_done = 1;
            }
        }
#endif
        if (!gn_done) {
            /* CPU fallback */
            for (int h = 0; h < n_v_heads; h++) {
                float nrm = 0.0f;
                for (int d = 0; d < head_v_dim; d++) {
                    float v = ssm_output[d * n_v_heads + h];
                    nrm += v * v;
                }
                nrm = 1.0f / sqrtf(nrm / (float)head_v_dim + eps);
                for (int d = 0; d < head_v_dim; d++) {
                    float v = ssm_output[d * n_v_heads + h];
                    float zv = s->xb2[h * head_v_dim + d];
                    /* Qwen3.5: silu(z).  Qwen4: sigmoid(z). */
                    float sg = 1.0f / (1.0f + expf(-zv));
                    float silu_z = s->ssm_gate_sigmoid ? sg : zv * sg;
                    final_output[h * head_v_dim + d] = v * nrm * norm_w[d] * silu_z;
                }
            }
        }
    }
#ifdef DEBUG_SSM
    if (il == 0 || il == 8 || il == 16 || il == 32 || il == 48 || il == 60) {
        dbg_vec("xb2[:8]", s->xb2, 8, 8);
        dbg_vec("final_out[:8]", final_output, 8, 8);
    }
#endif

    /* 19. Reshape to [value_dim] and output projection */
    /* final_output is [head_v_dim * n_v_heads] = [value_dim] = [4096] */
    /* ssm_out: [n_embd, value_dim] - GGUF columns may be reordered */
    float *fo_gguf = NULL;
    if (do_remap) {
        fo_gguf = alloca(c->ssm_d_inner * sizeof(float));
        for (int h = 0; h < n_v_heads; h++) {
            int gh = qwen35_vhead_gguf(h, n_vpk, n_k);
            memcpy(fo_gguf + gh * head_v_dim, final_output + h * head_v_dim, head_v_dim * sizeof(float));
        }
    }
    const float *ssm_out_src = do_remap ? fo_gguf : final_output;
    int ssm_out_gpu_done = 0;
#ifdef PICOLM_GPU
    if (gpu_lw) {
        gpu_layer_weights_t *gl = (gpu_layer_weights_t *)gpu_lw;
        size_t in_bytes = (size_t)c->ssm_d_inner * sizeof(float);
        size_t out_bytes = (size_t)dim * sizeof(float);
        if (gl->ssm_out &&
            ssm_out_dev_scratch_ensure(m->gpu.device, in_bytes, out_bytes) &&
            picolm_gpu_memcpy(g_ssm_mm_outin_dev, ssm_out_src, in_bytes, 1, m->gpu.device) &&
            picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->ssm_out,
                                   g_ssm_mm_outres_dev, g_ssm_mm_outin_dev, 1, m->gpu.device, 0, 0) &&
            picolm_gpu_sync(m->gpu.device) &&
            picolm_gpu_memcpy(residual, g_ssm_mm_outres_dev, out_bytes, -1, m->gpu.device)) {
            ssm_out_gpu_done = 1;
        }
    }
#endif
    if (!ssm_out_gpu_done)
    {
        matmul(residual, ssm_out_src, lw->ssm_out, c->ssm_d_inner, dim, lw->type_ssm_out);
    }
    #ifdef DEBUG_SSM
    if (il == 0 && pos == 0) dbg_vec("residual[:8]", residual, 8, 8);
#endif
    /* SenseNova mHC: the caller merges the sublayer output into its two
     * streams and runs the FFN sublayer itself, so stop here: leave the
     * SSM output projection result in `residual` and skip both the
     * residual add and the post-norm FFN. */
    if (s->mhc_sublayer_only) return;
    /* 20. Residual add */
    vec_add(x, residual, dim);

    /* 21. Post-attention norm + FFN (only if MLP weights exist for this layer) */
    if (c->has_moe) {
        /* MoE forward pass */
        rmsnorm(s->xb, x, s->post_attn_norm_w[il], dim, eps);
#ifdef PICOLM_GPU
        tensor_set_gpu_tensor(NULL, 0);   /* else the router matmul runs on the last op's GPU weights */
#endif
        moe_forward(m, s, s->xb, s->xb, lw);
        vec_add(x, s->xb, dim);
    } else if (lw->ffn_gate && lw->ffn_up && lw->ffn_down) {
        rmsnorm(s->xb, x, s->post_attn_norm_w[il], dim, eps);
#ifdef PICOLM_GPU
        /* Fused FFN on GPU: y = down(silu(gate(x)) * up(x)) in one command
         * buffer (3 dispatches -> 1); s->xb aliases in/out safely. On miss
         * fall through to the per-matmul CPU path. Matches model_forward. */
        if (gpu_lw) {
            gpu_layer_weights_t *gl = (gpu_layer_weights_t *)gpu_lw;
            int mlp_ok = 0;
            if (gl->ffn_gate && gl->ffn_up && gl->ffn_down) {
                mlp_ok = picolm_gpu_expert_mlp((picolm_gpu_tensor_t *)gl->ffn_gate,
                                      (picolm_gpu_tensor_t *)gl->ffn_up,
                                      (picolm_gpu_tensor_t *)gl->ffn_down,
                                      s->xb, s->xb, 1);
            }
            if (mlp_ok)
                goto ssm_ffn_done;
        }
        /* Defensive: the qkv/gate/ssm_out matmuls above now go through
         * matmul_dev directly and never touch tensor_set_gpu_tensor,
         * but clear it before the CPU-fallback matmul() calls below,
         * which read the global gpu_tensor with no paired set/clear. */
        if (gpu_lw) tensor_set_gpu_tensor(NULL, 0);
#endif
        matmul(s->hb, s->xb, lw->ffn_gate, dim, c->n_ffn, lw->type_ffn_gate);
        matmul(s->hb2, s->xb, lw->ffn_up, dim, c->n_ffn, lw->type_ffn_up);
        silu(s->hb, c->n_ffn);
        elemwise_mul(s->hb, s->hb, s->hb2, c->n_ffn);
        matmul(s->xb, s->hb, lw->ffn_down, c->n_ffn, dim, lw->type_ffn_down);
#ifdef PICOLM_GPU
ssm_ffn_done:
#endif
        vec_add(x, s->xb, dim);
    }
}

/* GPU-native SSM forward pass. Operates entirely on device-resident
 * pipeline buffers (pipe_x, pipe_xb, ssm_qkv_raw, ssm_conv_out, etc.).
 * Zero H2D/D2H. The residual add writes back into pipe_x, and the FFN
 * block writes into pipe_x via the attention-layer FFN pipeline buffers.
 *
 * Returns 1 on success, 0 if any prerequisite is missing (caller should
 * fall back to D2H + ssm_forward + H2D).
 */
#ifdef PICOLM_GPU
/* MoE FFN inside the GPU pipelines, whose FFN blocks are dense-only. Copies
 * the n normed rows (stride floats apart; 0 = dim) to the host, runs
 * moe_forward / moe_forward_batch there -- router, shared expert and the
 * routed experts, read from host RAM -- and copies the result to out_dev at
 * the same stride. One sync and two strided copies per call. The routed
 * experts are never uploaded, so this also runs a MoE larger than VRAM. */
/* Grow a static scratch buffer; returns it, NULL on OOM. */
static void *moe_grow(void **p, size_t *cap, size_t bytes) {
    if (*cap >= bytes) return *p;
    void *q = realloc(*p, bytes);
    if (!q) return NULL;
    *p = q; *cap = bytes;
    return q;
}

/* MoE FFN of a prefill chunk with the routed experts on the GPU. The normed
 * rows stay on the device (in_dev, stride floats apart); x is their host copy,
 * used for the routing and the shared expert. Routing (softmax, top-k,
 * renormalised: as moe_forward_batch) runs on the host; the device gathers each
 * expert's rows, streams the layer's expert weights from host RAM and runs
 * gate/up, SwiGLU and down per expert (picolm_gpu_moe_ffn_routed); meanwhile
 * the host computes the shared expert, and one reduce kernel writes
 * sum_k w_k * expert_k + shared into out_dev. Returns 0 with nothing written
 * when the chunk is below PICOLM_GPU_MOE_MIN (32) tokens, PICOLM_GPU_MOE=0, or a
 * type has no plain GPU layout; the caller then runs moe_forward_batch.
 * model_load page-locks the expert tensors (PICOLM_GPU_MOE_PIN). */
static int moe_batch_gpu(model_t *m, const layer_weights_t *lw, const float *x, int n,
                         const float *in_dev, float *out_dev, int stride, int dev) {
    const model_config_t *c = &m->config;
    const int D = c->n_embd, NE = c->n_expert, K = c->n_expert_used, FF = c->n_ff_exp;
    static int on = -1, min_n = 32, min_set = 0;
    if (on < 0) {
        const char *e = getenv("PICOLM_GPU_MOE"); on = !(e && atoi(e) == 0);
        e = getenv("PICOLM_GPU_MOE_MIN"); if (e && atoi(e) > 0) { min_n = atoi(e); min_set = 1; }
    }
    const gpu_layer_weights_t *gl0 = &m->gpu.layers[lw - m->weights.layers];
    /* experts resident in VRAM: no streaming cost, so short chunks go to the GPU too.
     * glm4moe: the host runs its IQ experts one token at a time, so streamed layers
     * also go to the GPU from 4 tokens on (20-token chat turn on GLM-4.5-Air,
     * 18 of 45 layers streamed: 1.34 -> 0.98 s). */
    const int vram_ = gl0->exp_gate && gl0->exp_up && gl0->exp_down;
    const int min_eff = c->is_glm4moe && !min_set ? 4 : min_n;
    if (!on || (n < min_eff && !(vram_ && c->is_glm4moe)) || K < 1 || K > NE || !lw->ffn_gate_exps || !lw->ffn_up_exps ||
        !lw->ffn_down_exps || !lw->ffn_gate_inp) return 0;
    /* x == NULL: router and shared expert on the GPU (decode's uploaded tensors);
     * only the router logits come down. */
    const int SFF0 = c->n_ff_shexp;
    static float *dscr; static int dscr_n;
    if (!x) {
        if (!gl0->moe_router || !gl0->shexp_gate || !gl0->shexp_up || !gl0->shexp_down) return 0;
        if (!dscr) {
            dscr_n = picolm_prefill_ubatch();
            dscr = (float *)picolm_gpu_alloc_device((size_t)dscr_n * (NE + 2 * SFF0 + 2 * D + 1) * sizeof(float), dev);
            if (!dscr) { dscr_n = 0; return 0; }
        }
        if (n > dscr_n) return 0;
    }
    const size_t gate_stride = (size_t)FF * gguf_type_row_size(lw->type_ffn_gate_exps, D);
    const size_t down_stride = (size_t)D * gguf_type_row_size(lw->type_ffn_down_exps, FF);
    if ((size_t)FF * gguf_type_row_size(lw->type_ffn_up_exps, D) != gate_stride) return 0;

    static void *b_lg, *b_id, *b_w, *b_cnt, *b_cur, *b_fill, *b_slot, *b_src, *b_sh;
    static size_t c_lg, c_id, c_w, c_cnt, c_cur, c_fill, c_slot, c_src, c_sh;
    const size_t pairs = (size_t)n * K;
    float *lg = (float *)moe_grow(&b_lg, &c_lg, (size_t)n * NE * sizeof(float));
    int *ids  = (int *)moe_grow(&b_id, &c_id, pairs * sizeof(int));
    float *wt = (float *)moe_grow(&b_w, &c_w, pairs * sizeof(float));
    int *cnt  = (int *)moe_grow(&b_cnt, &c_cnt, (size_t)NE * sizeof(int));
    int *cur  = (int *)moe_grow(&b_cur, &c_cur, (size_t)NE * sizeof(int));
    int *fill = (int *)moe_grow(&b_fill, &c_fill, (size_t)NE * sizeof(int));
    int *slot = (int *)moe_grow(&b_slot, &c_slot, pairs * sizeof(int));
    int *src  = (int *)moe_grow(&b_src, &c_src, pairs * sizeof(int));
    float *sh = (float *)moe_grow(&b_sh, &c_sh, (size_t)n * D * sizeof(float));
    if (!lg || !ids || !wt || !cnt || !cur || !fill || !slot || !src || !sh) return 0;

    /* Route every token (top-k by insertion, earlier expert first on ties, as
     * moe_forward_batch's selection), then group the (token, k) pairs by expert. */
    float *d_lg = dscr, *d_sg = dscr + (size_t)dscr_n * NE, *d_su = d_sg + (size_t)dscr_n * SFF0,
          *d_sh = d_su + (size_t)dscr_n * SFF0, *d_gv = d_sh + (size_t)dscr_n * D, *d_hb = d_gv + dscr_n;
    if (x) matmul_batch(lg, x, n, lw->ffn_gate_inp, D, NE, lw->type_ffn_gate_inp);
    else {
        if (!picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl0->moe_router, d_lg, in_dev, n, dev, NE, stride)) return 0;
        picolm_gpu_sync(dev);   /* the D2H below runs on the default stream */
        if (!picolm_gpu_memcpy(lg, d_lg, (size_t)n * NE * sizeof(float), -1, dev)) return 0;
    }
    memset(cnt, 0, (size_t)NE * sizeof(int));
    for (int t = 0; t < n; t++) {
        float *l = lg + (size_t)t * NE, *w = wt + (size_t)t * K, wsum = 0.0f;
        int *id = ids + (size_t)t * K, have = 0;
        if (c->is_glm4moe) {   /* sigmoid router with expert bias */
            moe_route_token(c, lw, l, id, w, 0);
            for (int i = 0; i < K; i++) cnt[id[i]]++;
            continue;
        }
        softmax(l, NE);
        for (int e = 0; e < NE; e++) {
            if (have == K && !(l[e] > w[K - 1])) continue;
            int q = have < K ? have++ : K - 1;
            while (q > 0 && l[e] > w[q - 1]) { w[q] = w[q - 1]; id[q] = id[q - 1]; q--; }
            w[q] = l[e]; id[q] = e;
        }
        for (int i = 0; i < K; i++) wsum += w[i];
        const float inv = wsum > 0.0f ? 1.0f / wsum : 0.0f;
        for (int i = 0; i < K; i++) { w[i] *= inv; cnt[id[i]]++; }
    }
    /* Short chunks on a streamed layer (experts page-locked in host RAM, not in
     * VRAM): the PCIe copy of every routed expert is most of the time (a 20-token
     * chunk routes to ~70% of the experts, ~0.4 GB per layer at ~13 GB/s). The
     * host reads RAM faster than that, so it takes the experts with the fewest
     * rows (each row reads the expert once more on the host, but only once on
     * the GPU) while the GPU copies and runs the rest; their sum joins the shared
     * expert's rows before the reduce. Balanced as host pairs <= HOST_RATE x GPU
     * experts: the host's IQ dots run at ~22 GB/s (see the decode split).
     * Glm4moe below the prefetch size (n*K < 4*NE); PICOLM_MOE_SPLIT=0 off. */
    static int hsplit = -1;
    const float host_rate = 1.7f;   /* 1.2 / 2.4 / 3.5 were slower on GLM-4.5-Air IQ2_M */
    if (hsplit < 0) { const char *e = getenv("PICOLM_MOE_SPLIT"); hsplit = !(e && atoi(e) == 0); }
    static void *b_hx, *b_hb, *b_hexp, *b_wg;
    static size_t c_hx, c_hb, c_hexp, c_wg;
    uint8_t *hexp = (uint8_t *)moe_grow(&b_hexp, &c_hexp, (size_t)NE);
    if (!hexp) return 0;
    memset(hexp, 0, (size_t)NE);
    int nhost = 0;
    const int L_ = (int)(lw - m->weights.layers);
    if (!x && hsplit && c->is_glm4moe && !gl0->exp_gate && L_ >= 0 && L_ < MAX_LAYERS && m->gpu.moe_pinned[L_] &&
        !lw->ffn_gate_inp_shexp && !gl0->shexp_gate_inp && K <= 16 && pairs < 4 * (size_t)NE) {
        int ge = 0, hp = 0, full = 0;
        for (int e = 0; e < NE; e++) ge += cnt[e] > 0;
        for (int cc = 1; cc <= n && !full; cc++)
            for (int e = 0; e < NE; e++) {
                if (cnt[e] != cc) continue;
                if ((float)(hp + cc) > host_rate * (float)(ge - 1)) { full = 1; break; }
                hexp[e] = 1; hp += cc; ge--; nhost++;
            }
    }
    float *hx = NULL, *hb = NULL, *wg = wt;
    if (nhost) {
        hx = (float *)moe_grow(&b_hx, &c_hx, (size_t)n * D * sizeof(float));
        hb = (float *)moe_grow(&b_hb, &c_hb, (size_t)n * D * sizeof(float));
        wg = (float *)moe_grow(&b_wg, &c_wg, pairs * sizeof(float));
        const size_t row = (size_t)D * sizeof(float), pitch = (size_t)(stride > 0 ? stride : D) * sizeof(float);
        /* the router's sync above: in_dev is ready and the GPU idle */
        if (!hx || !hb || !wg || !picolm_gpu_memcpy_2d(hx, row, in_dev, pitch, row, (size_t)n, -1, dev)) return 0;
        for (int e = 0; e < NE; e++) if (hexp[e]) cnt[e] = 0;   /* no GPU rows */
    }
    int rows = 0;
    for (int e = 0; e < NE; e++) { cur[e] = rows; fill[e] = rows; rows += cnt[e]; }
    for (size_t p = 0; p < pairs; p++) {
        if (nhost && hexp[ids[p]]) { slot[p] = 0; wg[p] = 0.0f; continue; }   /* the host's */
        if (nhost) wg[p] = wt[p];
        const int sl = fill[ids[p]]++;
        slot[p] = sl;
        src[sl] = (int)(p / K);
    }

    const gpu_layer_weights_t *gl = &m->gpu.layers[lw - m->weights.layers];
    const int vram = gl->exp_gate && gl->exp_up && gl->exp_down;   /* experts resident in VRAM */
    /* The experts are resident in VRAM, so the host fallback below must never be
     * taken: it would read them from RAM while the upload has evicted the model's
     * page cache. model_load only uploads types picolm_gpu_moe_decode_supported()
     * accepts, so this cannot fail -- if it ever does, say so. */
    if (vram && !picolm_gpu_moe_decode_supported((int)lw->type_ffn_gate_exps,
                                                 (int)lw->type_ffn_up_exps,
                                                 (int)lw->type_ffn_down_exps,
                                                 NE, K, D, FF)) {
        static int warned;
        if (!warned) {
            warned = 1;
            fprintf(stderr, "WARN: MoE: routed experts are resident in VRAM but the GPU prefill\n"
                            "      cannot consume them (gate %d, up %d, down %d); the chunk falls\n"
                            "      back to host RAM while VRAM is held -- expect a slowdown.\n"
                            "      Use PICOLM_MOE_VRAM=0 to keep the experts in host RAM.\n",
                    (int)lw->type_ffn_gate_exps, (int)lw->type_ffn_up_exps, (int)lw->type_ffn_down_exps);
        }
    }
    /* the next MoE layer's experts, prefetched during this one (same shapes/types) */
    const void *ng = NULL, *nu = NULL, *nd = NULL;
    size_t ngs = 0, nds = 0;
    {
        const int L = (int)(lw - m->weights.layers);
        if (L + 1 < c->n_layers - c->n_mtp_layers) {
            const layer_weights_t *nl = lw + 1;
            const size_t gs_ = (size_t)FF * gguf_type_row_size(nl->type_ffn_gate_exps, D);
            if (nl->ffn_gate_exps && nl->ffn_up_exps && nl->ffn_down_exps &&
                (size_t)FF * gguf_type_row_size(nl->type_ffn_up_exps, D) == gs_) {
                ng = nl->ffn_gate_exps; nu = nl->ffn_up_exps; nd = nl->ffn_down_exps;
                ngs = gs_; nds = (size_t)D * gguf_type_row_size(nl->type_ffn_down_exps, FF);
            }
        }
    }
    if (!picolm_gpu_moe_ffn_routed(dev, NE, cnt, cur, rows, n, K, D, FF, in_dev, stride, src, slot, wg,
                                   vram ? picolm_gpu_tensor_data(gl->exp_gate) : lw->ffn_gate_exps,
                                   vram ? picolm_gpu_tensor_data(gl->exp_up) : lw->ffn_up_exps,
                                   vram ? picolm_gpu_tensor_data(gl->exp_down) : lw->ffn_down_exps,
                                   (int)lw->type_ffn_gate_exps, (int)lw->type_ffn_up_exps,
                                   (int)lw->type_ffn_down_exps, gate_stride, down_stride,
                                   ng, nu, nd, ngs, nds, vram))
        return 0;

    if (!x) {   /* shared expert on the GPU, then one reduce with its sigmoid gate */
        int ok = picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->shexp_gate, d_sg, in_dev, n, dev, SFF0, stride) &&
                 picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->shexp_up, d_su, in_dev, n, dev, SFF0, stride) &&
                 picolm_gpu_silu_mul_dev(d_sg, d_su, n * SFF0, dev) &&
                 picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->shexp_down, d_sh, d_sg, n, dev, D, SFF0);
        const float *gv = NULL;
        if (ok && gl->shexp_gate_inp) {
            ok = picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->shexp_gate_inp, d_gv, in_dev, n, dev, 1, stride);
            gv = d_gv;
        }
        if (ok && nhost) {   /* the host's experts while the GPU works, added to the (ungated) shared rows */
            tensor_set_gpu_tensor(NULL, 0);
            for (int t = 0; t < n; t++) {
                int hid[16], nh = 0; float hw[16];
                for (int k = 0; k < K; k++)
                    if (hexp[ids[(size_t)t * K + k]]) { hid[nh] = ids[(size_t)t * K + k]; hw[nh] = wt[(size_t)t * K + k]; nh++; }
                moe_forward_experts(m, &m->state, hx + (size_t)t * D, hb + (size_t)t * D, lw, hid, hw, nh);
            }
            ok = picolm_gpu_memcpy_async(d_hb, hb, (size_t)n * D * sizeof(float), 1, dev) &&
                 picolm_gpu_scale_add_dev(d_sh, d_hb, 1.0f, n * D, dev);
        }
        if (!ok) {   /* the routed work is queued: finish it without the shared expert would be wrong */
            fprintf(stderr, "FATAL: GPU shared expert failed (layer %d)\n", (int)(lw - m->weights.layers));
            abort();
        }
        return picolm_gpu_moe_ffn_reduce_dev(dev, out_dev, stride, d_sh, gv);
    }
    /* Shared expert on the host while the GPU works:
     * sh = sigmoid(x . gate_inp_shexp) * down(silu(gate x) * up x). */
    const float *shp = NULL;
    if (lw->ffn_gate_shexp && lw->ffn_up_shexp && lw->ffn_down_shexp) {
        const int SFF = c->n_ff_shexp;
        static void *b_sg, *b_su, *b_gv;
        static size_t c_sg, c_su, c_gv;
        float *sg = (float *)moe_grow(&b_sg, &c_sg, (size_t)n * SFF * sizeof(float));
        float *su = (float *)moe_grow(&b_su, &c_su, (size_t)n * SFF * sizeof(float));
        float *gv = (float *)moe_grow(&b_gv, &c_gv, (size_t)n * sizeof(float));
        if (!sg || !su || !gv) { picolm_gpu_moe_ffn_reduce(dev, out_dev, stride, NULL); return 0; }
        matmul_batch(sg, x, n, lw->ffn_gate_shexp, D, SFF, lw->type_ffn_gate_shexp);
        matmul_batch(su, x, n, lw->ffn_up_shexp, D, SFF, lw->type_ffn_up_shexp);
        silu(sg, n * SFF);
        elemwise_mul(sg, sg, su, n * SFF);
        matmul_batch(sh, sg, n, lw->ffn_down_shexp, SFF, D, lw->type_ffn_down_shexp);
        if (lw->ffn_gate_inp_shexp) {
            matmul_batch(gv, x, n, lw->ffn_gate_inp_shexp, D, 1, lw->type_ffn_gate_inp_shexp);
            for (int t = 0; t < n; t++) {
                const float g = 1.0f / (1.0f + expf(-gv[t]));
                for (int d = 0; d < D; d++) sh[(size_t)t * D + d] *= g;
            }
        }
        shp = sh;
    }
    return picolm_gpu_moe_ffn_reduce(dev, out_dev, stride, shp);
}

static int gpu_pipeline_moe_ffn(model_t *m, const layer_weights_t *lw,
                                float *out_dev, const float *in_dev,
                                int n, int stride, int dev) {
    if (moe_batch_gpu(m, lw, NULL, n, in_dev, out_dev, stride, dev)) return 1;
    static float *buf;
    static size_t cap;
    int dim = m->config.n_embd;
    if (stride <= 0) stride = dim;
    size_t need = (size_t)2 * n * dim;
    if (need > cap) {
        float *nb = (float *)realloc(buf, need * sizeof(float));
        if (!nb) return 0;
        buf = nb; cap = need;
    }
    float *h_in = buf, *h_out = buf + (size_t)n * dim;
    size_t row = (size_t)dim * sizeof(float), pitch = (size_t)stride * sizeof(float);
    if (!picolm_gpu_memcpy_2d(h_in, row, in_dev, pitch, row, (size_t)n, -1, dev)) return 0;
    tensor_set_gpu_tensor(NULL, 0);
    /* Routed experts on the GPU for the whole chunk when it is big enough;
     * that path writes out_dev itself. */
    if (moe_batch_gpu(m, lw, h_in, n, in_dev, out_dev, stride, dev)) return 1;
    /* moe_forward_batch keeps at most 256 tokens per expert (mm_id). */
    for (int i = 0; i < n; i += 256) {
        int k = n - i < 256 ? n - i : 256;
        if (k == 1 || (m->config.is_glm4moe && k < 32))   /* per-token: integer IQ dots */
            for (int j = 0; j < k; j++)
                moe_forward(m, &m->state, h_in + (size_t)(i + j) * dim, h_out + (size_t)(i + j) * dim, lw);
        else moe_forward_batch(m, &m->state, h_in + (size_t)i * dim, h_out + (size_t)i * dim, k, lw);
    }
    return picolm_gpu_memcpy_2d(out_dev, pitch, h_out, row, row, (size_t)n, 1, dev);
}

/* MoE FFN of one decode token with the router and the shared expert on the
 * GPU: the router logits and the normed row come down in one sync, the shared
 * expert's gate/up/SwiGLU/down are queued behind it and run while the host
 * computes the routed experts (moe_forward_routed) and the shared expert's
 * sigmoid gate g; the routed sum goes back up and out = g * shared + routed.
 * The host then reads only the routed experts' weights. Returns 0 (nothing
 * written) when the layer has no GPU router/shared expert or
 * PICOLM_GPU_MOE_DECODE=0; the caller then runs gpu_pipeline_moe_ffn. */
static int gpu_moe_decode(model_t *m, const layer_weights_t *lw, const gpu_layer_weights_t *gl,
                          float *out_dev, const float *in_dev, int dev) {
    const model_config_t *c = &m->config;
    const int D = c->n_embd, NE = c->n_expert;
    static int on = -1;
    if (on < 0) { const char *e = getenv("PICOLM_GPU_MOE_DECODE"); on = !(e && atoi(e) == 0); }
    /* VRAM-resident experts are run by the fused device decode
     * (picolm_gpu_moe_decode_dev). model_load only uploads expert tensors the
     * same predicate accepts, so the type test is not repeated here -- the only
     * question left is whether this layer has them. If the layer has VRAM
     * experts but the decode cannot run them (PICOLM_GPU_MOE_DECODE=0, or a
     * missing shared-gate tensor), the host path would read from RAM while the
     * upload has evicted the page cache: a severe slowdown, so say so once. */
    const int vram_exps = gl->exp_gate && gl->exp_up && gl->exp_down;
    const int can_decode = on && gl->moe_router && gl->shexp_gate && gl->shexp_up && gl->shexp_down &&
                           picolm_gpu_moe_decode_supported((int)lw->type_ffn_gate_exps,
                                                           (int)lw->type_ffn_up_exps,
                                                           (int)lw->type_ffn_down_exps,
                                                           NE, c->n_expert_used, D, c->n_ff_exp) &&
                           (!lw->ffn_gate_inp_shexp || gl->shexp_gate_inp);
    if (vram_exps && !can_decode) {
        static int warned;
        if (!warned) {
            warned = 1;
            fprintf(stderr, "WARN: MoE: routed experts are resident in VRAM but the fused decode\n"
                            "      cannot consume them (PICOLM_GPU_MOE_DECODE=%s, gate %d, up %d, down %d,\n"
                            "      shexp_gate_inp %s); decode falls back to host RAM while VRAM is held --\n"
                            "      expect a slowdown. Use PICOLM_MOE_VRAM=0 to keep the experts in host RAM.\n",
                    on ? "1" : "0",
                    (int)lw->type_ffn_gate_exps, (int)lw->type_ffn_up_exps, (int)lw->type_ffn_down_exps,
                    (lw->ffn_gate_inp_shexp && !gl->shexp_gate_inp) ? "missing" : "ok");
        }
    }
    if (!can_decode) return 0;
    static float *d_lg; static int d_lg_n;
    if (d_lg_n < NE) {
        d_lg = (float *)picolm_gpu_alloc_device((size_t)NE * sizeof(float), dev);
        if (!d_lg) return 0;
        d_lg_n = NE;
    }
    static float *h; static size_t hcap;
    if (hcap < (size_t)(2 * D + NE)) {
        float *nh = (float *)realloc(h, (size_t)(2 * D + NE) * sizeof(float));
        if (!nh) return 0;
        h = nh; hcap = (size_t)(2 * D + NE);
    }
    float *hx = h, *he = h + D, *hl = h + 2 * D;
    float *gate = picolm_gpu_pipe_gate(dev), *up = picolm_gpu_pipe_up(dev);
    if (!gate || !up) return 0;
    if (!picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->moe_router, d_lg, in_dev, 1, dev, 0, 0)) return 0;
    if (c->is_glm4moe && vram_exps) {
        /* sigmoid router + IQ experts resident in VRAM: shared expert into
         * out_dev, then the routed experts added on the device */
        if (!picolm_gpu_matmul_dev_gu((picolm_gpu_tensor_t *)gl->shexp_gate, (picolm_gpu_tensor_t *)gl->shexp_up,
                                      gate, up, in_dev, 1, dev, 0, 0)) {
            if (!picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->shexp_gate, gate, in_dev, 1, dev, 0, 0) ||
                !picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->shexp_up, up, in_dev, 1, dev, 0, 0)) return 0;
        }
        if (picolm_gpu_matmul_dev_swiglu((picolm_gpu_tensor_t *)gl->shexp_down, out_dev, gate, up, 1, dev) &&
            picolm_gpu_moe_decode_iq_dev(dev, gl->exp_gate, gl->exp_up, gl->exp_down, (const float *)gl->moe_bias,
                                         c->glm5_moe_scale > 0.0f ? c->glm5_moe_scale : 1.0f, c->glm5_moe_norm,
                                         d_lg, in_dev, out_dev, NE, c->n_expert_used, D, c->n_ff_exp))
            return 1;
        /* other expert types: the host path below (the experts are also mapped in RAM) */
        static int warned_;
        if (!warned_) { warned_ = 1; fprintf(stderr, "INFO: glm4moe: resident-expert GPU decode declined, host experts (slow)\n"); }
    }
    if (vram_exps && !c->is_glm4moe) {
        /* experts resident in VRAM: the whole MoE on the device, no host round trip;
         * the shared expert rides in the routed launches when it has their shape */
        if (picolm_gpu_moe_decode_dev(dev, gl->exp_gate, gl->exp_up, gl->exp_down, gl->shexp_gate_inp,
                                      gl->shexp_gate, gl->shexp_up, gl->shexp_down,
                                      d_lg, in_dev, out_dev, NE, c->n_expert_used, D, c->n_ff_exp))
            return 1;
        if (!picolm_gpu_matmul_dev_gu((picolm_gpu_tensor_t *)gl->shexp_gate, (picolm_gpu_tensor_t *)gl->shexp_up,
                                      gate, up, in_dev, 1, dev, 0, 0)) {
            if (!picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->shexp_gate, gate, in_dev, 1, dev, 0, 0) ||
                !picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->shexp_up, up, in_dev, 1, dev, 0, 0)) return 0;
        }
        return picolm_gpu_matmul_dev_swiglu((picolm_gpu_tensor_t *)gl->shexp_down, out_dev, gate, up, 1, dev) &&
               picolm_gpu_moe_decode_dev(dev, gl->exp_gate, gl->exp_up, gl->exp_down, gl->shexp_gate_inp,
                                         NULL, NULL, NULL, d_lg, in_dev, out_dev,
                                         NE, c->n_expert_used, D, c->n_ff_exp);
    }
    picolm_gpu_sync(dev);   /* the D2H below runs on the default stream */
    if (!picolm_gpu_memcpy(hx, in_dev, (size_t)D * sizeof(float), -1, dev) ||
        !picolm_gpu_memcpy(hl, d_lg, (size_t)NE * sizeof(float), -1, dev)) return 0;
    /* shared expert on the device, behind the copies */
    if (!picolm_gpu_matmul_dev_gu((picolm_gpu_tensor_t *)gl->shexp_gate, (picolm_gpu_tensor_t *)gl->shexp_up,
                                  gate, up, in_dev, 1, dev, 0, 0)) {
        if (!picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->shexp_gate, gate, in_dev, 1, dev, 0, 0) ||
            !picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->shexp_up, up, in_dev, 1, dev, 0, 0)) return 0;
    }
    if (!picolm_gpu_matmul_dev_swiglu((picolm_gpu_tensor_t *)gl->shexp_down, out_dev, gate, up, 1, dev)) return 0;
    /* routed experts and the shared gate on the host meanwhile */
    tensor_set_gpu_tensor(NULL, 0);
    /* glm4moe, experts page-locked in RAM: PICOLM_MOE_SPLIT (default 3) of the
     * token's experts go to the GPU (weights over PCIe while the host computes
     * the rest; the host is compute-bound on the IQ dots at ~22 GB/s) */
    static int split = -1;
    if (split < 0) { const char *e = getenv("PICOLM_MOE_SPLIT"); split = e ? atoi(e) : 3; }
    const int L = (int)(lw - m->weights.layers);
    if (c->is_glm4moe && split > 0 && split < c->n_expert_used && L >= 0 && L < MAX_LAYERS && m->gpu.moe_pinned[L]) {
        int ids[16]; float wt[16];
        float *lg = he;   /* scratch: he is written by the host experts below */
        const int K = c->n_expert_used, nh = K - split;
        memcpy(lg, hl, (size_t)NE * sizeof(float));
        moe_route_token(c, lw, lg, ids, wt, 0);
        const size_t gs = (size_t)c->n_ff_exp * gguf_type_row_size(lw->type_ffn_gate_exps, D);
        const size_t ds = (size_t)D * gguf_type_row_size(lw->type_ffn_down_exps, c->n_ff_exp);
        const void *gh[8], *uh[8], *dh[8];
        for (int k = 0; k < split; k++) {
            const int e = ids[nh + k];
            gh[k] = (const uint8_t *)lw->ffn_gate_exps + (size_t)e * gs;
            uh[k] = (const uint8_t *)lw->ffn_up_exps + (size_t)e * gs;
            dh[k] = (const uint8_t *)lw->ffn_down_exps + (size_t)e * ds;
        }
        if (picolm_gpu_moe_part_dev(dev, split, gh, uh, dh, (int)lw->type_ffn_gate_exps, (int)lw->type_ffn_up_exps,
                                    (int)lw->type_ffn_down_exps, gs, ds, wt + nh, in_dev, out_dev, D, c->n_ff_exp))
            moe_forward_experts(m, &m->state, hx, he, lw, ids, wt, nh);
        else
            moe_forward_experts(m, &m->state, hx, he, lw, ids, wt, K);
    } else
    moe_forward_routed(m, &m->state, hx, hl, he, lw);
    float g = 1.0f;
    if (lw->ffn_gate_inp_shexp) {
        matmul(&g, hx, lw->ffn_gate_inp_shexp, D, 1, lw->type_ffn_gate_inp_shexp);
        g = 1.0f / (1.0f + expf(-g));
    }
    int r_ = picolm_gpu_memcpy_async(up, he, (size_t)D * sizeof(float), 1, dev) &&
           picolm_gpu_scale_add_dev(out_dev, up, g, D, dev);
    return r_;
}

static int
ssm_forward_gpu(model_t *m, run_state_t *s, float *x, float *residual,
                layer_weights_t *lw, int il, int pos, void *gpu_lw, int device,
                int *res_pending /* NULL, or the decode loop's deferred pipe_x += pipe_xb */) {
    (void)x; (void)residual; (void)s;
    gpu_layer_weights_t *gl = (gpu_layer_weights_t *)gpu_lw;
    model_config_t *c = &m->config;
    gpu_weights_t *gw = &m->gpu;
    int dim = c->n_embd;
    int d_conv = c->ssm_d_conv;
    int d_state = c->ssm_d_state;
    int n_k_heads = c->ssm_n_group;
    int n_v_heads = c->ssm_dt_rank;
    int conv_dim = 2 * d_state * n_k_heads + c->ssm_d_inner;
    int qk_dim = d_state * n_k_heads;
    int head_v_dim = c->ssm_d_inner / n_v_heads;
    int repeat = n_v_heads / n_k_heads;
    float eps = c->rms_norm_eps;

    /* Prerequisites: all GPU tensors must be resident */
    if (!gl->attn_qkv || !gl->attn_gate_ssm || !gl->ssm_out || !gl->ssm_conv1d) return 0;
    if (!gw->ssm_alpha_dev[il] || !gw->ssm_beta_dev[il] || !gw->ssm_a_dev[il]) return 0;
    if (!gw->ssm_dt_dev[il] || !gw->ssm_norm_dev[il]) return 0;
    if (!gw->ssm_conv_state_dev[il] || !gw->ssm_state_dev[il]) return 0;

    /* MoE layers: the caller's FFN block runs the MoE (gpu_pipeline_moe_ffn). */

    /* Pipeline buffers */
    float *pipe_x = picolm_gpu_pipe_x(device);
    float *pipe_xb = picolm_gpu_pipe_xb(device);
    float *ssm_qkv_raw = picolm_gpu_ssm_qkv_raw(device);
    float *ssm_conv_out = picolm_gpu_ssm_conv_out(device);
    float *ssm_xb2 = picolm_gpu_ssm_xb2(device);
    float *ssm_xb2_remap = picolm_gpu_ssm_xb2_remap(device);
    float *ssm_v_remap = picolm_gpu_ssm_v_remap(device);
    float *ssm_alpha_raw = picolm_gpu_ssm_alpha_raw(device);
    float *ssm_beta_raw = picolm_gpu_ssm_beta_raw(device);
    float *ssm_gate_exp = picolm_gpu_ssm_gate_exp(device);
    float *ssm_beta_d = picolm_gpu_ssm_beta(device);
    float *ssm_output = picolm_gpu_ssm_output(device);
    float *ssm_final_output = picolm_gpu_ssm_final_output(device);
    if (!pipe_x || !pipe_xb || !ssm_qkv_raw || !ssm_conv_out ||
        !ssm_xb2 || !ssm_xb2_remap || !ssm_alpha_raw || !ssm_beta_raw ||
        !ssm_gate_exp || !ssm_beta_d || !ssm_output || !ssm_final_output) return 0;

    int n_k = c->ssm_n_group;
    int n_vpk = n_v_heads / n_k;
    int half_vpk = n_vpk / 2;
    int do_remap = !m->from_safetensors && n_k > 0 && n_k < n_v_heads && half_vpk > 0;
    const int *head_map_dev = do_remap ? (const int *)gw->ssm_head_map_dev : NULL;
    if (do_remap && !head_map_dev) return 0;

    /* 1. RMSNorm: pipe_xb = rmsnorm(pipe_x, attn_norm), with the previous
     * layer's residual add (pipe_x += pipe_xb) folded in when it is pending */
    if (res_pending && *res_pending) {
        if (!picolm_gpu_add_rmsnorm_dev(pipe_xb, pipe_x, pipe_xb,
                (float *)gw->attn_norm_dev[il], dim, eps, device)) return 0;
        *res_pending = 0;
    } else if (!picolm_gpu_rmsnorm_dev(pipe_xb, pipe_x,
            (float *)gw->attn_norm_dev[il], dim, eps, device)) {
        return 0; }

    /* 2+3. QKV projection ssm_qkv_raw = attn_qkv @ pipe_xb and the Z gate
     * ssm_xb2 = attn_gate_ssm @ pipe_xb, on one quantisation of pipe_xb */
    if (!picolm_gpu_matmul_dev_gu((picolm_gpu_tensor_t *)gl->attn_qkv, (picolm_gpu_tensor_t *)gl->attn_gate_ssm,
                                  ssm_qkv_raw, ssm_xb2, pipe_xb, 1, device, 0, 0)) {
        if (!picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_qkv,
                ssm_qkv_raw, pipe_xb, 1, device, 0, 0)) {
            return 0; }
        if (!picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_gate_ssm,
                ssm_xb2, pipe_xb, 1, device, 0, 0)) {
            return 0; }
    }

    /* 3b. Head permute xb2 (GGUF v-head reorder) */
    float *xb2_src = ssm_xb2;
    if (do_remap) {
        int _ps = picolm_gpu_prof_slot("ssm_permute");
        picolm_gpu_prof_begin(device);
        if (!picolm_gpu_ssm_head_permute_dev(ssm_xb2_remap, ssm_xb2,
                head_map_dev, head_v_dim, n_v_heads, device)) {
            return 0; }
        picolm_gpu_prof_end(_ps);
        xb2_src = ssm_xb2_remap;
    }

    /* 4. Conv1d + silu + state shift: ssm_conv_out = conv1d(ssm_qkv_raw) */
    /* DEBUG: download pre-conv state for CPU reference comparison */
    float *dbg_pre_state = NULL;
    float *dbg_qkv_raw = NULL;
    float *dbg_conv_w = NULL;
    if (il == 0 && pos < 40 && _SSM_DBG) {
        dbg_pre_state = alloca((d_conv - 1) * conv_dim * sizeof(float));
        dbg_qkv_raw = alloca(conv_dim * sizeof(float));
        dbg_conv_w = alloca(d_conv * conv_dim * sizeof(float));
        picolm_gpu_sync(device);
        picolm_gpu_memcpy(dbg_pre_state, gw->ssm_conv_state_dev[il], (d_conv-1) * conv_dim * sizeof(float), -1, device);
        picolm_gpu_memcpy(dbg_qkv_raw, ssm_qkv_raw, conv_dim * sizeof(float), -1, device);
        picolm_gpu_memcpy(dbg_conv_w, gw->ssm_conv1d_dev[il], d_conv * conv_dim * sizeof(float), -1, device);
    }
    int _ps_conv = picolm_gpu_prof_slot("ssm_conv1d");
    picolm_gpu_prof_begin(device);
    if (!picolm_gpu_ssm_conv1d_dev(ssm_conv_out,
            (float *)gw->ssm_conv_state_dev[il],
            ssm_qkv_raw,
            (float *)gw->ssm_conv1d_dev[il],
            conv_dim, d_conv, device)) {
        fprintf(stderr, "FATAL: GPU SSM conv1d failed for layer %d, pos %d "
                "-- aborting rather than risk a double conv-state shift via "
                "CPU fallback.\n", il, pos);
        abort();
    }
    picolm_gpu_prof_end(_ps_conv);

    /* DEBUG: compare GPU conv1d output with CPU reference */
    if (il == 0 && pos < 40 && _SSM_DBG) {
        picolm_gpu_sync(device);
        float *gpu_conv_out_buf = alloca(8 * sizeof(float));
        float *cpu_conv_out_buf = alloca(8 * sizeof(float));
        picolm_gpu_memcpy(gpu_conv_out_buf, ssm_conv_out, 8 * sizeof(float), -1, device);
        for (int co = 0; co < 8; co++) {
            float sum = 0.0f;
            for (int d = 0; d < d_conv - 1; d++)
                sum += dbg_conv_w[d + co * d_conv] * dbg_pre_state[d * conv_dim + co];
            sum += dbg_conv_w[(d_conv-1) + co * d_conv] * dbg_qkv_raw[co];
            cpu_conv_out_buf[co] = sum / (1.0f + expf(-sum));
        }
        fprintf(stderr, "SSMDBG l=%d p=%d conv1d GPU[:8]={", il, pos);
        for(int i=0;i<8;i++) fprintf(stderr,"%s%.6f",i?",":"",gpu_conv_out_buf[i]);
        fprintf(stderr, "} CPUref[:8]={");
        for(int i=0;i<8;i++) fprintf(stderr,"%s%.6f",i?",":"",cpu_conv_out_buf[i]);
        fprintf(stderr, "}\n");
        /* Dump state rows for channel 0 */
        fprintf(stderr, "SSMDBG state[:4][0]={");
        for(int d=0;d<d_conv-1;d++) fprintf(stderr,"%s%.6f",d?",":"",dbg_pre_state[d*conv_dim+0]);
        fprintf(stderr, "} qkv[0]=%.6f w[0][:4]={", dbg_qkv_raw[0]);
        for(int d=0;d<d_conv;d++) fprintf(stderr,"%s%.6f",d?",":"",dbg_conv_w[d]);
        fprintf(stderr, "}\n");
    }

    /* 5. Split Q/K/V by pointer offset (no copy) */
    float *q_dev = ssm_conv_out;
    float *k_dev = ssm_conv_out + qk_dim;
    float *v_dev = ssm_conv_out + 2 * qk_dim;

    /* 6. L2 normalize Q in-place, then scale by 1/sqrt(d_state).
     * 7. L2 normalize K in-place -- NOT scaled.
     * CORRECTED: the CPU reference's qk_dim is d_state * n_k_heads,
     * the size of ONE of Q/K (q_conv and k_conv are separate arrays).
     * Its step-8 loop `for (i < qk_dim) q_conv[i] *= q_scale` therefore
     * touches only q_conv -- k_conv is never scaled. The previous version
     * scaled k_dev by q_scale too, based on a misreading that qk_dim
     * covered both; that shrinks every K vector by 1/sqrt(d_state)
     * before the recurrence, on every token of every layer.
     * Fixed: K gets extra_scale=1.0 (identity, normalize only). */
    float q_scale = 1.0f / sqrtf((float)d_state);
    {
    int _ps = picolm_gpu_prof_slot("ssm_l2norm");
    picolm_gpu_prof_begin(device);
    if (!picolm_gpu_ssm_l2norm_dev(q_dev, d_state, n_k_heads, 1e-12f, q_scale, device) ||
        !picolm_gpu_ssm_l2norm_dev(k_dev, d_state, n_k_heads, 1e-12f, 1.0f, device)) {
        fprintf(stderr, "FATAL: GPU SSM L2 norm failed for layer %d, pos %d.\n", il, pos);
        abort();
    }
    picolm_gpu_prof_end(_ps);
    }

    /* 8. Head permute V (if GGUF reorders) */
    if (do_remap) {
        int _ps = picolm_gpu_prof_slot("ssm_permute");
        picolm_gpu_prof_begin(device);
        if (!picolm_gpu_ssm_head_permute_dev(ssm_v_remap, v_dev,
                head_map_dev, head_v_dim, n_v_heads, device)) {
            fprintf(stderr, "FATAL: GPU SSM V head-permute failed for layer %d, pos %d.\n", il, pos);
            abort();
        }
        picolm_gpu_prof_end(_ps);
        v_dev = ssm_v_remap;
    }

    /* 9. Alpha vecdot -- type already validated at top of function */
    int _ps_vec = picolm_gpu_prof_slot("ssm_vecdot");
    picolm_gpu_prof_begin(device);
    {
        gguf_type_t alpha_type = lw->type_ssm_alpha;
        size_t row_bytes = gguf_type_row_size(alpha_type, dim);
        if (!picolm_gpu_ssm_vecdot_dev(ssm_alpha_raw, pipe_xb,
                gw->ssm_alpha_dev[il], alpha_type, dim,
                n_v_heads, (int)row_bytes, head_map_dev, device)) {
            fprintf(stderr, "FATAL: GPU SSM alpha vecdot failed for layer %d, pos %d.\n", il, pos);
            abort();
        }
    }

    /* 10. Beta vecdot -- type already validated at top of function */
    {
        gguf_type_t beta_type = lw->type_ssm_beta;
        size_t row_bytes = gguf_type_row_size(beta_type, dim);
        if (!picolm_gpu_ssm_vecdot_dev(ssm_beta_raw, pipe_xb,
                gw->ssm_beta_dev[il], beta_type, dim,
                n_v_heads, (int)row_bytes, head_map_dev, device)) {
            fprintf(stderr, "FATAL: GPU SSM beta vecdot failed for layer %d, pos %d.\n", il, pos);
            abort();
        }
        picolm_gpu_prof_end(_ps_vec);
    }

    /* 11. Softplus(alpha)+gate + sigmoid(beta) */
    {
    int _ps = picolm_gpu_prof_slot("ssm_gate_beta");
    picolm_gpu_prof_begin(device);
    if (!picolm_gpu_ssm_gate_beta_dev(ssm_gate_exp, ssm_beta_d,
            ssm_alpha_raw, ssm_beta_raw,
            (float *)gw->ssm_a_dev[il],
            (float *)gw->ssm_dt_dev[il],
            n_v_heads, device)) {
        fprintf(stderr, "FATAL: GPU SSM gate/beta activation failed for layer %d, pos %d.\n", il, pos);
        abort();
    }
    picolm_gpu_prof_end(_ps);
    }

    /* 12. SSM recurrence (thread-0 kernel by default -- bit-exact with
     * CPU NEON; warp-shuffle only if PICOLM_SSM_WARP_KERNEL_VALIDATED).
     * This mutates gw->ssm_state_dev[il], persistent per-token state. */
    {
    int _ps = picolm_gpu_prof_slot("ssm_recurrence");
    picolm_gpu_prof_begin(device);
    if (!picolm_gpu_ssm_recurrence_pipeline_dev(gw->ssm_state_dev[il],
            q_dev, k_dev, v_dev,
            ssm_gate_exp, ssm_beta_d,
            ssm_output, n_v_heads, d_state, head_v_dim, repeat, device)) {
        fprintf(stderr, "FATAL: GPU SSM recurrence failed for layer %d, pos %d "
                "with device-resident state already mutated -- "
                "aborting rather than risk corrupting generation.\n", il, pos);
        abort();
    }
    picolm_gpu_prof_end(_ps);
    }

    /* DEBUG: dump recurrence output (dim-major ssm_output) for comparison */
    if (il == 0 && pos < 40 && _SSM_DBG) {
        picolm_gpu_sync(device);
        float *dbg_ssm_out = alloca(8 * sizeof(float));
        picolm_gpu_memcpy(dbg_ssm_out, ssm_output, 8 * sizeof(float), -1, device);
        fprintf(stderr, "SSMDBG l=%d p=%d ssm_out_pre[:8]={", il, pos);
        for(int i=0;i<8;i++) fprintf(stderr,"%s%.6f",i?",":"",dbg_ssm_out[i]);
        fprintf(stderr, "}\n");
    }

    /* 13. Gated normalization (fuses RMSNorm of dim-major ssm_output
     *     with silu(xb2) gating, writes head-major with GGUF reorder) */
    int _ps_gn = picolm_gpu_prof_slot("ssm_gated_norm");
    picolm_gpu_prof_begin(device);
    if (!picolm_gpu_ssm_gated_norm_dev(ssm_final_output, ssm_output, xb2_src,
            (float *)gw->ssm_norm_dev[il],
            head_map_dev,
            head_v_dim, n_v_heads, eps, device)) {
        fprintf(stderr, "FATAL: GPU SSM gated norm failed for layer %d, pos %d.\n", il, pos);
        abort();
    }
    picolm_gpu_prof_end(_ps_gn);

    /* 14. SSM output projection: pipe_xb = ssm_out @ ssm_final_output */
    if (!picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->ssm_out,
            pipe_xb, ssm_final_output, 1, device, 0, 0)) {
        fprintf(stderr, "FATAL: GPU SSM output projection failed for layer %d, pos %d.\n", il, pos);
        abort();
    }

    /* DEBUG: run CPU ssm_forward in parallel to compare intermediate values */
    if (il == 0 && pos < 38 && _SSM_DBG) {
        picolm_gpu_sync(device);
        /* Download GPU intermediates */
        float *gpu_final = alloca(c->ssm_d_inner * sizeof(float));
        float *gpu_residual = alloca(dim * sizeof(float));
        float *gpu_pipe_x = alloca(dim * sizeof(float));
        float *gpu_xb2 = alloca(c->ssm_d_inner * sizeof(float));
        picolm_gpu_memcpy(gpu_final, ssm_final_output, c->ssm_d_inner * sizeof(float), -1, device);
        picolm_gpu_memcpy(gpu_residual, pipe_xb, dim * sizeof(float), -1, device);
        picolm_gpu_memcpy(gpu_pipe_x, pipe_x, dim * sizeof(float), -1, device);
        picolm_gpu_memcpy(gpu_xb2, xb2_src, c->ssm_d_inner * sizeof(float), -1, device);

        fprintf(stderr, "SSMDBG l=%d p=%d GPU ssm_final[:4]={", il, pos);
        for(int i=0;i<4;i++) fprintf(stderr,"%s%.6f",i?",":"",gpu_final[i]);
        fprintf(stderr, "} GPU res[:4]={");
        for(int i=0;i<4;i++) fprintf(stderr,"%s%.6f",i?",":"",gpu_residual[i]);
        fprintf(stderr, "} GPU xb2[:4]={");
        for(int i=0;i<4;i++) fprintf(stderr,"%s%.6f",i?",":"",gpu_xb2[i]);
        fprintf(stderr, "}\n");

        /* Compare with CPU: run CPU ssm_forward on a copy of pipe_x */
        float *cpu_x = alloca(dim * sizeof(float));
        memcpy(cpu_x, gpu_pipe_x, dim * sizeof(float));
        /* We can't easily call ssm_forward here because it modifies shared state.
         * Instead, compare the ssm_out matmul input (ssm_final_output) manually. */
    }

    /* 15. Residual add: pipe_x += pipe_xb -- left to the caller's next norm
     * when it defers residual adds */
    if (res_pending) *res_pending = 1;
    else if (!picolm_gpu_residual_add(pipe_x, pipe_x, pipe_xb, 1, dim, dim, device)) {
        fprintf(stderr, "FATAL: GPU SSM residual add failed for layer %d, pos %d.\n", il, pos);
        abort();
    }

    /* FFN handled by caller (model_forward_gpu) via the !did_cpu_ssm block,
     * which uses fully device-native picolm_gpu_matmul_dev calls.
     * picolm_gpu_expert_mlp expects host pointers and would corrupt data
     * if called with device-resident pipe_x. */
    return 1;
}
#endif

/* ================================================================
 * Device-native batched SSM prefill layer (zero H2D/D2H)
 * ================================================================ */
#define SSM_DBG_SYNC /* disabled */
#ifdef PICOLM_GPU
int ssm_prefill_layer_gpu(model_t *m, run_state_t *s,
    float *bx, float *bxb, float *bq, float *battn_out, float *bffn_norm,
    float *bgate, float *bup, layer_weights_t *lw, int l,
    int n_tokens, int start_pos, int dev) {
    (void)s; (void)start_pos;
    model_config_t *c = &m->config;
    gpu_weights_t *gw = &m->gpu;
    int dim=c->n_embd, d_state=c->ssm_d_state;
    int n_k=c->ssm_n_group, n_v=c->ssm_dt_rank;
    int conv_dim=2*d_state*n_k+c->ssm_d_inner;
    int value_dim=c->ssm_d_inner;
    int hvdim=value_dim/n_v;
    float eps=c->rms_norm_eps;
    int repeat=n_v/n_k, qk_dim=d_state*n_k;
    gpu_layer_weights_t *gl = &m->gpu.layers[l];
    float *cs_dev=(float*)gw->ssm_conv_state_dev[l];
    float *st_dev=(float*)gw->ssm_state_dev[l];
    /* PICOLM_SSM_PREFILL_CPU: force SSM prefill to CPU hybrid fallback */
    if (getenv("PICOLM_SSM_PREFILL_CPU")) return 0;
    if(!cs_dev||!st_dev||!gl->ssm_conv1d||!gl->attn_qkv||!gl->attn_gate_ssm||!gl->ssm_out||!gl->ssm_alpha||!gl->ssm_beta) return 0;
    /* do_remap: must match CPU reference (ssm_prefill_layer, ssm_forward, ssm_forward_gpu) */
    int n_vpk = n_k > 0 ? n_v / n_k : 0, half_vpk = n_vpk / 2;
    int do_remap = !m->from_safetensors && n_k > 0 && n_k < n_v && half_vpk > 0;
    int ok=1;

    /* Pipe buffer stride: must match pipeline_batch_alloc's xb_stride calculation */
    int xb2_stride = c->n_heads * c->head_dim * (c->has_ssm ? 2 : 1);
    if (dim > xb2_stride) xb2_stride = dim;
    int ssm_conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
    if (ssm_conv_dim > xb2_stride) xb2_stride = ssm_conv_dim;
    /* bffn_norm temporarily holds the RMSNorm'd input until vecdot consumes it.
     * bxb becomes the Q/K/V-conv working buffer immediately after. */

    /* Per-step diagnostic: dump last token RMS to compare GPU vs CPU */
    #define _DBG_RMS(name, ptr, stride) do { \
        if (l == 0 && _SSM_DBG) { \
            float _rms=0; float _v[8]; \
            picolm_gpu_memcpy(_v, ptr + (size_t)(n_tokens-1) * stride, 32, -1, dev); \
            for (int _i=0;_i<8;_i++) _rms += _v[_i]*_v[_i]; \
            _rms = sqrtf(_rms/8); \
            fprintf(stderr, "[DBG l%d] %s rms_last=%.6f {%.6f %.6f %.6f %.6f}\n", l, name, _rms, _v[0],_v[1],_v[2],_v[3]); \
        } \
    } while(0)
    /* Canonical xb2_stride-aware per-token dump: reads 4 floats per token, reports RMS */
    #define _DBG_TOK(name, ptr) do { \
        if (l == 0 && _SSM_DBG) { \
            float _vt[40]; \
            for (int _ti=0;_ti<10;_ti++) \
                picolm_gpu_memcpy(_vt+_ti*4, ptr + (size_t)_ti * xb2_stride, 16, -1, dev); \
            float _trms=0; \
            for (int _ti=0;_ti<10;_ti++) { float _r=0; for(int _j=0;_j<4;_j++) _r+=_vt[_ti*4+_j]*_vt[_ti*4+_j]; _r=sqrtf(_r/4); _trms+=_r*_r; } \
            _trms=sqrtf(_trms/10); \
            fprintf(stderr, "[DBG l%d] %s tok0={%.6f %.6f %.6f %.6f} tok9={%.6f %.6f %.6f %.6f} mean_rms=%.6f\n", \
                l, name, _vt[0],_vt[1],_vt[2],_vt[3], _vt[36],_vt[37],_vt[38],_vt[39], _trms); \
        } \
    } while(0)

    ok&=picolm_gpu_rmsnorm_batched_dev(bffn_norm,bx,(float*)gw->attn_norm_dev[l],dim,eps,n_tokens,xb2_stride,dev);

    SSM_DBG_SYNC;
    _DBG_RMS("rmsnorm",bffn_norm,xb2_stride);
    /* QKV + Z-gate projections (read from RMSNorm'd input at xb2_stride) */
    ok&=picolm_gpu_matmul_dev((picolm_gpu_tensor_t*)gl->attn_qkv,bxb,bffn_norm,n_tokens,dev,xb2_stride,xb2_stride);

    SSM_DBG_SYNC;
    _DBG_RMS("qkv",bxb,xb2_stride);
    ok&=picolm_gpu_matmul_dev((picolm_gpu_tensor_t*)gl->attn_gate_ssm,bq,bffn_norm,n_tokens,dev,xb2_stride,xb2_stride);

    SSM_DBG_SYNC;
    _DBG_RMS("gate",bq,xb2_stride);
    if(l<=4&&_SSM_DBG) {
        /* Dump FFN gate matmul output for comparison */
        { float fi[4];
          picolm_gpu_sync(dev);
          picolm_gpu_memcpy(fi, bffn_norm, 16, -1, dev);
          fprintf(stderr,"[DBG] l=%d bffn_norm_tok0[:4]={%.6f,%.6f,%.6f,%.6f}\n",l,fi[0],fi[1],fi[2],fi[3]);
        }
    }
    /* Dump conv1d weight for debugging */
    if (l == 0 && _SSM_DBG) {
        float cw[16], cs[12];
        picolm_gpu_memcpy(cw, gw->ssm_conv1d_dev[l], 64, -1, dev);
        fprintf(stderr, "[DBG l%d] conv1d_w[0][:4]={%.6f,%.6f,%.6f,%.6f} w[1][:4]={%.6f,%.6f,%.6f,%.6f}\n", l, cw[0],cw[1],cw[2],cw[3],cw[4],cw[5],cw[6],cw[7]);
        picolm_gpu_memcpy(cs, cs_dev, 48, -1, dev);
        fprintf(stderr, "[DBG l%d] conv_state[0][:4]={%.6f,%.6f,%.6f,%.6f}\n", l, cs[0],cs[1],cs[2],cs[3]);
    }
    /* Conv1d + silu (in-place on bxb which has QKV output) */
        ok&=picolm_gpu_ssm_conv1d_batch_dev(bxb,cs_dev,bxb,(float*)gw->ssm_conv1d_dev[l],conv_dim,c->ssm_d_conv,n_tokens,dev,xb2_stride);

    SSM_DBG_SYNC;
    _DBG_RMS("conv1d",bxb,xb2_stride);
    /* L2 norm Q/K */
    _DBG_RMS("pre_l2_q",bxb,xb2_stride);
    if(ok){float qs=1.0f/sqrtf((float)d_state);
            ok&=picolm_gpu_ssm_l2norm_batch_dev(bxb,d_state,n_k,n_tokens,xb2_stride,1e-12f,qs,dev);

    SSM_DBG_SYNC;
    _DBG_RMS("l2norm_q",bxb,xb2_stride);
            ok&=picolm_gpu_ssm_l2norm_batch_dev(bxb+qk_dim,d_state,n_k,n_tokens,xb2_stride,1e-12f,1.0f,dev);

    _DBG_RMS("l2norm_k",bxb+qk_dim,xb2_stride);
      _DBG_TOK("Q",bxb);}
    /* Head permute V. bxb+2*qk_dim can't be permuted into itself --
     * that races whenever head_map isn't the identity (concurrent
     * threadblocks, no ordering guarantee, one can overwrite a
     * position another hasn't read yet). Snapshot it out unaliased
     * first (identity copy, head_map=NULL), then permute from that
     * snapshot directly into its real strided destination -- both
     * steps are the same primitive, so this is "permute" used twice
     * (once as a plain copy) rather than a permute paired with an
     * unrelated generic copy kernel. */
    if(ok&&do_remap&&gw->ssm_head_map_dev){
      ok&=picolm_gpu_ssm_head_permute_batch_dev(battn_out,bxb+2*qk_dim,NULL,hvdim,n_v,n_tokens,xb2_stride,value_dim,dev);
    SSM_DBG_SYNC;
      ok&=picolm_gpu_ssm_head_permute_batch_dev(bxb+2*qk_dim,battn_out,(const int*)gw->ssm_head_map_dev,hvdim,n_v,n_tokens,value_dim,xb2_stride,dev);
      /* Z-gate (bq) permute: GGUF order -> natural order, same two-step trick */
    SSM_DBG_SYNC;
      ok&=picolm_gpu_ssm_head_permute_batch_dev(battn_out,bq,NULL,hvdim,n_v,n_tokens,xb2_stride,value_dim,dev);
    SSM_DBG_SYNC;
      ok&=picolm_gpu_ssm_head_permute_batch_dev(bq,battn_out,(const int*)gw->ssm_head_map_dev,hvdim,n_v,n_tokens,value_dim,value_dim,dev);}
    SSM_DBG_SYNC;
      _DBG_TOK("V",bxb+2*qk_dim);
    /* Alpha/beta vecdot (read from RMSNorm'd bffn_norm) */
    if(ok){gguf_type_t at=lw->type_ssm_alpha,bt=lw->type_ssm_beta;
      size_t ra=gguf_type_row_size(at,dim),rb=gguf_type_row_size(bt,dim);
      if(at!=0&&at!=2&&at!=8&&at!=12&&at!=14&&at!=30&&at!=41&&at!=141){static int w1=0;if(!w1){fprintf(stderr,"WARN: ssm_prefill_layer_gpu bail: alpha type=%d (need F32/Q4_0/Q8_0/Q4_K/Q6_K/BF16/Q1_0/IQ6_K)\n",(int)at);w1=1;}return 0;}
      if(bt!=0&&bt!=2&&bt!=8&&bt!=12&&bt!=14&&bt!=30&&bt!=41&&bt!=141){static int w2=0;if(!w2){fprintf(stderr,"WARN: ssm_prefill_layer_gpu bail: beta type=%d (need F32/Q4_0/Q8_0/Q4_K/Q6_K/BF16/Q1_0/IQ6_K)\n",(int)bt);w2=1;}return 0;}
      if(!gl->ssm_alpha||!gl->ssm_beta){static int w3=0;if(!w3){fprintf(stderr,"WARN: ssm_prefill_layer_gpu bail: alpha/beta not uploaded to GPU\n");w3=1;}return 0;}
      const int *hm=do_remap&&gw->ssm_head_map_dev?(const int*)gw->ssm_head_map_dev:NULL;
      ok&=picolm_gpu_ssm_vecdot_batch_dev(bgate,bffn_norm,(void*)picolm_gpu_tensor_weights((picolm_gpu_tensor_t*)gl->ssm_alpha),at,dim,n_v,n_tokens,(int)ra,hm,dev,xb2_stride,xb2_stride);

    SSM_DBG_SYNC;
      ok&=picolm_gpu_ssm_vecdot_batch_dev(bup,bffn_norm,(void*)picolm_gpu_tensor_weights((picolm_gpu_tensor_t*)gl->ssm_beta),bt,dim,n_v,n_tokens,(int)rb,hm,dev,xb2_stride,xb2_stride);

    }
    SSM_DBG_SYNC;
#ifdef PICOLM_SSM_VERIFY
    if(ok && l == 0) {
        picolm_gpu_sync(dev);
        float vtmp[8];
        picolm_gpu_memcpy(vtmp, bgate, sizeof(vtmp), -1, dev);
        fprintf(stderr, "SSM_VERIFY l=0 gpu alpha_raw[:4]={%.6f,%.6f,%.6f,%.6f}\n",
            vtmp[0],vtmp[1],vtmp[2],vtmp[3]);
        picolm_gpu_memcpy(vtmp, bup, sizeof(vtmp), -1, dev);
        fprintf(stderr, "SSM_VERIFY l=0 gpu beta_raw[:4]={%.6f,%.6f,%.6f,%.6f}\n",
            vtmp[0],vtmp[1],vtmp[2],vtmp[3]);
    }
#endif
    /* Gate/beta post-process */
    if(ok){float *dw=(float*)gw->ssm_dt_dev[l],*aw=(float*)gw->ssm_a_dev[l];
      if(!dw||!aw)return 0;
      ok&=picolm_gpu_ssm_gate_beta_batch_dev(bgate,bup,bgate,bup,dw,aw,n_v,n_tokens,dev,xb2_stride);

    }
    SSM_DBG_SYNC;
    /* Chunked recurrence */
    /* Step-by-step verify: D2H intermediates after each GPU kernel, compare with CPU */
    if(ok && _SSM_DBG && l <= 4) {
        picolm_gpu_sync(dev);
        int cs = 64; if(cs > n_tokens) cs = n_tokens;
        int d = d_state;
        size_t cb = (size_t)n_tokens * conv_dim * sizeof(float);
        size_t ab = (size_t)n_tokens * n_v * sizeof(float);
        float *ch = (float*)malloc(cb), *ah = (float*)malloc(ab), *bh = (float*)malloc(ab);
        float *sh = (float*)calloc(n_v * d * d, sizeof(float));
        /* D2H conv_batch (Q+K+V), alpha, beta */
        for (int _t = 0; _t < n_tokens; _t++) {
            picolm_gpu_memcpy(ch + _t * conv_dim, bxb + (size_t)_t * xb2_stride, conv_dim * sizeof(float), -1, dev);
            picolm_gpu_memcpy(ah + _t * n_v, bgate + (size_t)_t * xb2_stride, n_v * sizeof(float), -1, dev);
            picolm_gpu_memcpy(bh + _t * n_v, bup + (size_t)_t * xb2_stride, n_v * sizeof(float), -1, dev);
        }
        /* D2H state */
        float *st_h = (float*)calloc(n_v * d * d, sizeof(float));
        picolm_gpu_memcpy(st_h, st_dev, n_v * d * d * sizeof(float), -1, dev);
        /* Run CPU recurrence to get intermediates */
        /* We'll manually replicate the chunked steps on CPU and compare with GPU D2H dumps */
        int ca = cs; int co2 = 0;
        /* === DECAY KERNEL === */
        /* D2H d_gl (gate_log), compute CPU decay_mask, D2H GPU decay_mask */
        {
            float *d_gl_dev = (float*)malloc(n_v * ca * sizeof(float));
            float *d_gl_cpu = (float*)calloc(n_v * ca, sizeof(float));
            float *d_dm_dev = (float*)malloc(n_v * ca * ca * sizeof(float));
            float *d_dm_cpu = (float*)calloc(n_v * ca * ca, sizeof(float));
            /* gate_log is ah (alpha_batch) after gate/beta post-process */
            /* Copy gate_log from ah[co2..co2+ca] for all heads */
            for (int h = 0; h < n_v; h++)
                memcpy(d_gl_cpu + h * ca, ah + (co2 * n_v + h), ca * sizeof(float));
            /* Compute CPU decay: cum_g, q_decay, decay_mask */
            for (int h = 0; h < n_v; h++) {
                float cg = 0.0f;
                for (int t = 0; t < ca; t++) {
                    cg += d_gl_cpu[h * ca + t];
                    if (cg > 50) cg = 50;
                }
                float *dm = d_dm_cpu + h * ca * ca;
                for (int t1 = 0; t1 < ca; t1++) {
                    float g = 0.0f;
                    for (int t2 = 0; t2 <= t1; t2++) {
                        g += d_gl_cpu[h * ca + t2];
                        dm[t1 * ca + t2] = expf(-g);
                    }
                }
            }
            fprintf(stderr, "[STEP l0] decay_mask CPU dm[0][0..3]={%.6f,%.6f,%.6f,%.6f} dm[ca-1][0..3]={%.6f,%.6f,%.6f,%.6f}\n",
                d_dm_cpu[0], d_dm_cpu[1], d_dm_cpu[2], d_dm_cpu[3],
                d_dm_cpu[(ca-1)*ca], d_dm_cpu[(ca-1)*ca+1], d_dm_cpu[(ca-1)*ca+2], d_dm_cpu[(ca-1)*ca+3]);
            free(d_gl_dev); free(d_gl_cpu); free(d_dm_dev); free(d_dm_cpu);
        }
        free(ch); free(ah); free(bh); free(sh); free(st_h);
    }
    if(ok){
        if (getenv("PICOLM_NO_CHUNKED_GPU")) {
            /* Disable chunked GPU recurrence; fall through to CPU fallback */
            fprintf(stderr, "[PICOLM_NO_CHUNKED_GPU] disabling chunked GPU recurrence l=%d\n", l);
            ok = 0;
        } else {
            ok&=picolm_gpu_ssm_chunked_recurrence_dev(bxb,bgate,bup,st_dev,battn_out,n_tokens,value_dim,xb2_stride,d_state,n_k,n_v,hvdim,repeat,conv_dim,64,dev);

    SSM_DBG_SYNC;
        _DBG_TOK("xb2",battn_out);
        if(ok && _SSM_DBG && l <= 4) {
            /* D2H GPU recurrence output and compare with CPU reference */
            size_t xb2_bytes=(size_t)n_tokens*value_dim*sizeof(float);
            float *xb2_gpu=(float*)malloc(xb2_bytes);
            float *xb2_cpu=(float*)calloc(n_tokens*value_dim,sizeof(float));
            if(xb2_gpu&&xb2_cpu){
                picolm_gpu_sync(dev);
                /* Copy xb2 with proper xb2_stride (battn_out is strided) */
                for (int _t = 0; _t < n_tokens; _t++)
                    picolm_gpu_memcpy(xb2_gpu + _t * value_dim, battn_out + (size_t)_t * xb2_stride, value_dim * sizeof(float), -1, dev);
                /* Run CPU recurrence on same inputs */
                size_t cb=(size_t)n_tokens*conv_dim*sizeof(float);
                size_t ab=(size_t)n_tokens*n_v*sizeof(float);
                float *ch=(float*)malloc(cb),*ah=(float*)malloc(ab),*bh=(float*)malloc(ab);
                if(ch&&ah&&bh){
                    /* Copy conv_batch with proper xb2_stride (not contiguous) */
                    for (int _t = 0; _t < n_tokens; _t++) {
                        picolm_gpu_memcpy(ch + _t * conv_dim, bxb + (size_t)_t * xb2_stride, conv_dim * sizeof(float), -1, dev);
                        picolm_gpu_memcpy(ah + _t * n_v, bgate + (size_t)_t * xb2_stride, n_v * sizeof(float), -1, dev);
                        picolm_gpu_memcpy(bh + _t * n_v, bup + (size_t)_t * xb2_stride, n_v * sizeof(float), -1, dev);
                    }
                    fprintf(stderr, "[DBG] l0 gate_log D2H h0: t0=%.6f t1=%.6f t5=%.6f t10=%.6f t20=%.6f t35=%.6f\n",
                        ah[0], ah[n_v], ah[5*n_v], ah[10*n_v], ah[20*n_v], ah[35*n_v]);
                    float *sh=(float*)calloc(n_v*d_state*d_state,sizeof(float));
                    ssm_chunked_recurrence(ch,ah,bh,sh,xb2_cpu,n_tokens,value_dim,d_state,n_k,n_v,hvdim,repeat,conv_dim,m->ssm_chunk_size);
                    free(sh);
                    fprintf(stderr, "[DBG] l0 CPU xb2 tok0={%.6f %.6f %.6f %.6f} tok9={%.6f %.6f %.6f %.6f}\n",
                        xb2_cpu[0],xb2_cpu[1],xb2_cpu[2],xb2_cpu[3],
                        xb2_cpu[9*value_dim],xb2_cpu[9*value_dim+1],xb2_cpu[9*value_dim+2],xb2_cpu[9*value_dim+3]);
                    /* Compare */
                    float maxd=0;
                    for(int i=0;i<n_tokens*value_dim;i++){float d=xb2_gpu[i]-xb2_cpu[i];if(d<0)d=-d;if(d>maxd)maxd=d;}
                    double gr=0,cr=0;
                    for(int i=0;i<n_tokens*value_dim;i++){gr+=xb2_gpu[i]*xb2_gpu[i];cr+=xb2_cpu[i]*xb2_cpu[i];}
                    fprintf(stderr,"[DBG] l=0 GPU vs CPU rec: max_diff=%.6e gpu_rms=%.6e cpu_rms=%.6e\n",
                        maxd, sqrt(gr/(n_tokens*value_dim)), sqrt(cr/(n_tokens*value_dim)));
                }
                free(ch);free(ah);free(bh);
            }
            free(xb2_gpu);free(xb2_cpu);
        }
    }
    }  /* close if(ok): recurrence block */
    /* COMPARISON: D2H last token of xb2 (recurrence output) with proper xb2_stride */
    if(ok && l <= 4 && _SSM_DBG) {
        picolm_gpu_sync(dev);
        int lt = n_tokens - 1;
        float *xb2_last = (float *)malloc(value_dim * sizeof(float));
        picolm_gpu_memcpy(xb2_last, battn_out + (size_t)lt * xb2_stride, value_dim * sizeof(float), -1, dev);
        double xrms=0; for(int i=0;i<value_dim;i++) xrms+=xb2_last[i]*xb2_last[i]; xrms=sqrt(xrms/value_dim);
        fprintf(stderr,"[CMP l%d] xb2_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms=%.6f\n",
            l, xb2_last[0],xb2_last[1],xb2_last[2],xb2_last[3],xb2_last[4],xb2_last[5],xb2_last[6],xb2_last[7], (float)xrms);
        free(xb2_last);
    }
    if(l <= 4 && _SSM_DBG) {
        /* xb2 per-head dump before gated_norm */
        { size_t lt2=(size_t)(n_tokens-1)*xb2_stride;
            float *a2=malloc(value_dim*sizeof(float));
            for(int hh=0;hh<n_v;hh++){
                float *seg=a2+hh*hvdim;
                picolm_gpu_memcpy(seg,battn_out+lt2+hh*hvdim,hvdim*sizeof(float),-1,dev);
                double h_rms=0; for(int dd=0;dd<hvdim;dd++) h_rms+=seg[dd]*seg[dd];
                if(hh<4||hh>=n_v-2||sqrt(h_rms/hvdim)>0.001){
                    fprintf(stderr,"[CMP l%d] xb2_h%d rms=%.6f first4={%.6f,%.6f,%.6f,%.6f}\n",
                        l, hh,(float)sqrt(h_rms/hvdim),seg[0],seg[1],seg[2],seg[3]);
                }
            }
            free(a2);
        }
    }
    if(ok){float *nw=(float*)gw->ssm_norm_dev[l];
      if(!nw)return 0;
      if(l<=4&&_SSM_DBG){
          float *nwf=(float*)gw->ssm_norm_dev[0];
          float *nwa=malloc(hvdim*sizeof(float));picolm_gpu_memcpy(nwa,nwf,(size_t)hvdim*sizeof(float),-1,dev);
          double nr=0;for(int i=0;i<hvdim;i++)nr+=nwa[i]*nwa[i];
          fprintf(stderr,"[CMP l%d] ssm_norm_w rms=%.6f first8={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
              l, (float)sqrt(nr/hvdim),nwa[0],nwa[1],nwa[2],nwa[3],nwa[4],nwa[5],nwa[6],nwa[7]);
          free(nwa);
      }
      /* bq stride depends on whether head_permute was applied:
       * do_remap=true:  bq was rewritten by head_permute with dst_stride=value_dim
       * do_remap=false: bq retains matmul output stride=xb2_stride
       * Using the wrong stride causes the kernel to read garbage Z values
       * for tokens > 0, corrupting the gated_norm output. */
      int z_stride_gn = (do_remap && gw->ssm_head_map_dev) ? value_dim : xb2_stride;
      ok&=picolm_gpu_ssm_prefill_gated_norm_dev(battn_out,bq,nw,hvdim,n_v,n_tokens,eps,xb2_stride,z_stride_gn,dev);

    }
    if(l<=4&&_SSM_DBG){
        /* Z-gate (bq) per-head dump (bq has value_dim stride from head_permute) */
        { size_t lt2=(size_t)(n_tokens-1)*value_dim;
            float *a2=malloc(value_dim*sizeof(float));
            for(int hh=0;hh<n_v;hh++){
                float *seg=a2+hh*hvdim;
                picolm_gpu_memcpy(seg,bq+lt2+hh*hvdim,hvdim*sizeof(float),-1,dev);
                double h_rms=0;float hmax=0; for(int dd=0;dd<hvdim;dd++){h_rms+=seg[dd]*seg[dd];float av=seg[dd];if(av<0)av=-av;if(av>hmax)hmax=av;}
                if(hh<4||hh>=n_v-2||sqrt(h_rms/hvdim)>0.01){
                    fprintf(stderr,"[CMP l%d] z_h%d rms=%.6f maxabs=%.6f first4={%.6f,%.6f,%.6f,%.6f}\n",
                        l, hh,(float)sqrt(h_rms/hvdim),hmax,seg[0],seg[1],seg[2],seg[3]);
                }
            }
            free(a2);
        }
    }
#ifdef PICOLM_ABL_NO_SSMSYNC
    /* ABLATION: drop the unconditional per-layer device sync. */
#else
    if(ok) ok&=picolm_gpu_sync(dev);
#endif
    SSM_DBG_SYNC;
      _DBG_TOK("gn_out",battn_out);
    if(l <= 4 && _SSM_DBG) {
        picolm_gpu_sync(dev);
        float gb[8];picolm_gpu_memcpy(gb,battn_out+(size_t)(n_tokens-1)*xb2_stride,32,-1,dev);
        double gr=0;for(int _i=0;_i<8;_i++)gr+=gb[_i]*gb[_i];
        fprintf(stderr,"[CMP l%d] gn_out_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",l,gb[0],gb[1],gb[2],gb[3],gb[4],gb[5],gb[6],gb[7],sqrt(gr/8));
    }
    /* Output projection: reuse bffn_norm as temp, then residual add into bx */
    if(ok){
      /* Head-permute battn_out to GGUF column order before ssm_out matmul.
       * CPU does: fo_gguf[gh] = xb2_natural[h]  (scatter, forward map)
       * GPU kernel does: dst[h] = src[map[h]]  (gather)
       * To match: need dst[h] = src[inv_gguf[h]] so that dst[gh] = src[h].
       * i.e. use the INVERSE map so the gather reproduces the scatter. */
      if(do_remap && gw->ssm_head_invmap_dev)
        ok&=picolm_gpu_ssm_head_permute_batch_dev(bxb,battn_out,(const int*)gw->ssm_head_invmap_dev,hvdim,n_v,n_tokens,xb2_stride,value_dim,dev);
      else if(do_remap && gw->ssm_head_map_dev)
        ok&=picolm_gpu_ssm_head_permute_batch_dev(bxb,battn_out,(const int*)gw->ssm_head_map_dev,hvdim,n_v,n_tokens,xb2_stride,value_dim,dev);
      else
        ok&=picolm_gpu_ssm_head_permute_batch_dev(bxb,battn_out,NULL,hvdim,n_v,n_tokens,xb2_stride,value_dim,dev);
      SSM_DBG_SYNC;
      if(!ok) return 0;
      /* ssm_out matmul: read bxb packed at value_dim, write bffn_norm packed at dim */
      if(l <= 4 && _SSM_DBG) {
          picolm_gpu_sync(dev);
          /* Check specific head-permuted element that was previously wrong */
          { size_t chk_off = (size_t)(n_tokens-1)*value_dim + 25*hvdim + 101;
            size_t src_off = (size_t)(n_tokens-1)*xb2_stride + 19*hvdim + 101;
            float dstv, srcv;
            picolm_gpu_memcpy(&dstv, bxb+chk_off, sizeof(float), -1, dev);
            picolm_gpu_memcpy(&srcv, battn_out+src_off, sizeof(float), -1, dev);
            fprintf(stderr,"[CMP l%d] PERMUTE_CHK: bxb[%zu]=%.6f battn_out[%zu]=%.6f match=%d\n",
                l, (size_t)chk_off, dstv, (size_t)src_off, srcv, (dstv==srcv));
          }
          float hb[8];picolm_gpu_memcpy(hb,bxb+(size_t)(n_tokens-1)*value_dim,32,-1,dev);
          double hr=0;for(int _i=0;_i<8;_i++)hr+=hb[_i]*hb[_i];
          fprintf(stderr,"[CMP l%d] hperm_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",l,hb[0],hb[1],hb[2],hb[3],hb[4],hb[5],hb[6],hb[7],sqrt(hr/8));
          /* Full bxb last-token dump: per-head RMS */
          { size_t lt_off=(size_t)(n_tokens-1)*value_dim;
            int n_vh=value_dim; // = n_v * hvdim = 48*128 = 6144
            float *hbuf=malloc(n_vh*sizeof(float));
            picolm_gpu_memcpy(hbuf,bxb+lt_off,(size_t)n_vh*sizeof(float),-1,dev);
            double frms=0; for(int fi=0;fi<n_vh;fi++) frms+=hbuf[fi]*hbuf[fi];
            fprintf(stderr,"[CMP l%d] bxb_full_rms=%.6f n_vh=%d\n",l,sqrt(frms/n_vh),n_vh);
            for(int hh=0;hh<n_v;hh++){
                double h_rms=0; for(int dd=0;dd<hvdim;dd++) h_rms+=hbuf[hh*hvdim+dd]*hbuf[hh*hvdim+dd];
                if(hh<4||hh>=n_v-2||sqrt(h_rms/hvdim)>0.01){
                    fprintf(stderr,"[CMP l%d] bxb_h%d rms=%.6f first4={%.6f,%.6f,%.6f,%.6f}\n",
                        l,hh,(float)sqrt(h_rms/hvdim),hbuf[hh*hvdim],hbuf[hh*hvdim+1],hbuf[hh*hvdim+2],hbuf[hh*hvdim+3]);
                }
            }
            free(hbuf);
          }
          /* battn_out per-head dump (same token, same stride) for comparison */
          { size_t lt2=(size_t)(n_tokens-1)*xb2_stride;
            float *a2=malloc(value_dim*sizeof(float));
            // Read head-by-head from battn_out at xb2_stride offsets
            for(int hh=0;hh<n_v;hh++){
                float *seg=a2+hh*hvdim;
                picolm_gpu_memcpy(seg,battn_out+lt2+hh*hvdim,hvdim*sizeof(float),-1,dev);
                double h_rms=0; for(int dd=0;dd<hvdim;dd++) h_rms+=seg[dd]*seg[dd];
                if(hh<4||hh>=n_v-2||sqrt(h_rms/hvdim)>0.01){
                    fprintf(stderr,"[CMP l%d] attn_h%d rms=%.6f first4={%.6f,%.6f,%.6f,%.6f}\n",
                        l,hh,(float)sqrt(h_rms/hvdim),seg[0],seg[1],seg[2],seg[3]);
                }
            }
            free(a2);
          }
      }
      if(l <= 4 && _SSM_DBG) {
          /* Compare full bxb last token - find outlier elements */
          { size_t lt_off=(size_t)(n_tokens-1)*value_dim;
            float *hbuf=malloc(value_dim*sizeof(float));
            picolm_gpu_sync(dev);
            picolm_gpu_memcpy(hbuf,bxb+lt_off,(size_t)value_dim*sizeof(float),-1,dev);
            int maxidx=0; float maxab=0;
            for(int vi=0;vi<value_dim;vi++){float av=hbuf[vi];if(av<0)av=-av;if(av>maxab){maxab=av;maxidx=vi;}}
            fprintf(stderr,"[CMP l%d] bxb_maxabs=%.6f at idx=%d (head=%d off=%d)\n",l,maxab,maxidx,maxidx/hvdim,maxidx%hvdim);
            int s=maxidx-4;if(s<0)s=0;
            fprintf(stderr,"[CMP l%d] bxb[%d..%d]={",l,s,s+8);
            for(int vi=s;vi<s+8&&vi<value_dim;vi++)fprintf(stderr,"%s%.6f",vi>s?",":"",hbuf[vi]);
            fprintf(stderr,"}\n");
            /* Count elements above threshold */
            int nbig=0; for(int vi=0;vi<value_dim;vi++){float av=hbuf[vi];if(av<0)av=-av;if(av>0.01)nbig++;}
            fprintf(stderr,"[CMP l%d] bxb nbig(>0.01)=%d/%d\n",l,nbig,value_dim);
            /* Now dump battn_out at the SAME bxb index to see if the source had the outlier */
            { int ohead = maxidx / hvdim;
              int ooff = maxidx % hvdim;
              /* The bxb index maxidx came from head ohead in the permuted output.
               * The head_permute uses invmap: bxb[ohead] = battn_out[invmap[ohead]]
               * So the source head is invmap[ohead] */
              int invmap[48];
              int n_vpk = n_v / n_k;
              for(int hh=0;hh<n_v;hh++) invmap[hh] = qwen35_vhead_natural(hh, n_vpk, n_k);
              int src_head = invmap[ohead];
              size_t soff = (size_t)(n_tokens-1)*xb2_stride + (size_t)src_head*hvdim + ooff;
              float srcv; picolm_gpu_memcpy(&srcv, battn_out+soff, sizeof(float), 0, dev);
              fprintf(stderr,"[CMP l%d] battn_out src_head=%d off=%d val=%.6f (dst_head=%d val=%.6f)\n",
                  l, src_head, ooff, srcv, ohead, hbuf[maxidx]);
            }
            free(hbuf);
          }
      }
      /* Dump ssm_out weight row 0 (dequant from BF16) and bxb last token dot product */
      if(l==0 && _SSM_DBG){
          const void *sw_raw = picolm_gpu_tensor_weights((picolm_gpu_tensor_t*)gl->ssm_out);
          int sw_rb = (int)gguf_type_row_size(lw->type_ssm_out, value_dim);
          uint16_t *sw_bf = (uint16_t*)malloc(sw_rb);
          picolm_gpu_memcpy(sw_bf, sw_raw, sw_rb, -1, dev);
          /* D2H the bxb last token (value_dim floats, at offset (n_tokens-1)*value_dim) */
          float *xb_last = (float*)malloc(value_dim * sizeof(float));
          picolm_gpu_memcpy(xb_last, bxb + (size_t)(n_tokens-1)*value_dim, value_dim * sizeof(float), -1, dev);
          /* Compute dot product row 0 manually */
          float dot0 = 0;
          for(int _i=0;_i<value_dim;_i++) dot0 += bf16_to_fp32(sw_bf[_i]) * xb_last[_i];
          double xb_rms=0; for(int _i=0;_i<value_dim;_i++) xb_rms+=xb_last[_i]*xb_last[_i];
          fprintf(stderr,"[DBG l0] ssm_out: dot0=%.6f bxb_rms=%.6f\n", dot0, sqrt(xb_rms/value_dim));
          free(sw_bf); free(xb_last);
      }
      /* ssm_out matmul: input=bxb (packed at value_dim stride after head permute), output=bffn_norm (packed at dim stride) */
      ok&=picolm_gpu_matmul_dev((picolm_gpu_tensor_t*)gl->ssm_out,bffn_norm,bxb,n_tokens,dev,xb2_stride,value_dim);

    SSM_DBG_SYNC;
      if(l <= 4 && _SSM_DBG) {
          picolm_gpu_sync(dev);
          float so[8]; picolm_gpu_memcpy(so,bffn_norm+(size_t)(n_tokens-1)*xb2_stride,32,-1,dev);
          double srms=0;for(int _i=0;_i<8;_i++)srms+=so[_i]*so[_i];
          fprintf(stderr,"[CMP l%d] ssm_out_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",l,so[0],so[1],so[2],so[3],so[4],so[5],so[6],so[7],sqrt(srms/8));
      }
      ok&=picolm_gpu_residual_add(bx,bx,bffn_norm,n_tokens,dim,xb2_stride,dev);

    }
    SSM_DBG_SYNC;
    if(l <= 4 && _SSM_DBG) {
        picolm_gpu_sync(dev);
        float rb[8];picolm_gpu_memcpy(rb,bx+(size_t)(n_tokens-1)*xb2_stride,32,-1,dev);
        double rr=0;for(int _i=0;_i<8;_i++)rr+=rb[_i]*rb[_i];
        fprintf(stderr,"[CMP l%d] resid_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",l,rb[0],rb[1],rb[2],rb[3],rb[4],rb[5],rb[6],rb[7],sqrt(rr/8));
    }
    /* FFN */
    if(ok&&lw->ffn_gate&&lw->ffn_up&&lw->ffn_down){
      if(l<=4&&_SSM_DBG) {
        /* Dump FFN rmsnorm output (bffn_norm) token 0 for comparison with CPU */
        { float ffn0[4];
          picolm_gpu_sync(dev);
          picolm_gpu_memcpy(ffn0, bffn_norm, 16, -1, dev);
          fprintf(stderr,"[DBG] l=%d ffn_norm_out_tok0[:4]={%.6f,%.6f,%.6f,%.6f}\n",l,ffn0[0],ffn0[1],ffn0[2],ffn0[3]);
        }
          float *pw=(float*)malloc(dim*4); picolm_gpu_sync(dev);
          picolm_gpu_memcpy(pw, gw->post_attn_norm_dev[l], dim*4, -1, dev);
          double pr=0; for(int _i=0;_i<dim;_i++) pr += (double)pw[_i]*pw[_i];
          fprintf(stderr,"[DBG] l=%d post_attn_norm_w rms=%.6f\n",l,sqrt(pr/dim));
          free(pw);
          /* Also dump bx input rms */
          float *bxi=(float*)malloc(dim*4);
          picolm_gpu_memcpy(bxi, bx + (size_t)(n_tokens-1)*xb2_stride, dim*4, -1, dev);
          double br=0; for(int _i=0;_i<dim;_i++) br += (double)bxi[_i]*bxi[_i];
          fprintf(stderr,"[DBG] l=%d bx_ffn_in rms=%.6f\n",l,sqrt(br/dim));
          free(bxi);
      }
      ok&=picolm_gpu_rmsnorm_batched_dev(bffn_norm,bx,(float*)gw->post_attn_norm_dev[l],dim,eps,n_tokens,xb2_stride,dev);

    SSM_DBG_SYNC;
    if(l<=4&&_SSM_DBG) {
        float *bn=(float*)malloc(dim*4); picolm_gpu_sync(dev);
        picolm_gpu_memcpy(bn, bffn_norm + (size_t)(n_tokens-1)*xb2_stride, dim*4, -1, dev);
        double ss=0; for(int _i=0;_i<dim;_i++) ss += (double)bn[_i]*bn[_i];
        double rms = sqrt(ss/dim);
        fprintf(stderr,"[DBG] l=%d bffn_norm_last rms=%.6f stride=%d (want ~1.0)\n",l,rms,xb2_stride);
        /* Also dump first 4 elements */
        fprintf(stderr,"[DBG] l=%d bffn_norm_last[:4]={%.6f,%.6f,%.6f,%.6f}\n",l,bn[0],bn[1],bn[2],bn[3]);
    }
      ok&=picolm_gpu_expert_mlp_dev((picolm_gpu_tensor_t*)gl->ffn_gate,(picolm_gpu_tensor_t*)gl->ffn_up,(picolm_gpu_tensor_t*)gl->ffn_down,battn_out,bffn_norm,n_tokens,xb2_stride,xb2_stride,dev);

    SSM_DBG_SYNC;
      if(l<=4&&_SSM_DBG) {
        { float ffn0o[4];
          picolm_gpu_sync(dev);
          picolm_gpu_memcpy(ffn0o, battn_out, 16, -1, dev);
          fprintf(stderr,"[DBG] l=%d ffn_out_tok0[:4]={%.6f,%.6f,%.6f,%.6f}\n",l,ffn0o[0],ffn0o[1],ffn0o[2],ffn0o[3]);
        }
      }
      ok&=picolm_gpu_residual_add(bx,bx,battn_out,n_tokens,dim,xb2_stride,dev);

    }
    else if(ok&&c->has_moe&&lw->ffn_gate_exps){
      ok&=picolm_gpu_rmsnorm_batched_dev(bffn_norm,bx,(float*)gw->post_attn_norm_dev[l],dim,eps,n_tokens,xb2_stride,dev);
      if(ok) ok&=gpu_pipeline_moe_ffn(m,lw,battn_out,bffn_norm,n_tokens,xb2_stride,dev);
      if(ok) ok&=picolm_gpu_residual_add(bx,bx,battn_out,n_tokens,dim,xb2_stride,dev);
    }
    SSM_DBG_SYNC;
    if (l == 0 && ok && _SSM_DBG) {
        float fi[8];
        picolm_gpu_sync(dev);
        picolm_gpu_memcpy(fi, bffn_norm + (size_t)(n_tokens-1)*xb2_stride, sizeof(fi), -1, dev);
        double firms=0;for(int _i=0;_i<8;_i++)firms+=fi[_i]*fi[_i];
        fprintf(stderr,"[CMP l%d] ffn_in_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",
            l, fi[0],fi[1],fi[2],fi[3],fi[4],fi[5],fi[6],fi[7],sqrt(firms/8));
        float ff[8];
        picolm_gpu_sync(dev);
        picolm_gpu_memcpy(ff, battn_out + (size_t)(n_tokens-1)*xb2_stride, sizeof(ff), -1, dev);
        double frms=0;for(int _i=0;_i<8;_i++)frms+=ff[_i]*ff[_i];
        fprintf(stderr,"[CMP l%d] ffn_out_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",
            l, ff[0],ff[1],ff[2],ff[3],ff[4],ff[5],ff[6],ff[7],sqrt(frms/8));
    }
    /* Diagnostic: dump SSM layer output */
    /* Dump bx_last for bit-exact GPU vs CPU comparison */
    if (l == 0 && ok && _SSM_DBG) {
        picolm_gpu_sync(dev);
        float bx_v[100];
        picolm_gpu_memcpy(bx_v, bx + (size_t)(n_tokens-1)*xb2_stride, 400, -1, dev);
        float bx_rms=0;
        for (int i=0;i<100;i++) bx_rms += bx_v[i]*bx_v[i];
        bx_rms = sqrtf(bx_rms/100);
        fprintf(stderr, "[GPU l%d] bx_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms100=%.6f\n",
            l, bx_v[0],bx_v[1],bx_v[2],bx_v[3],bx_v[4],bx_v[5],bx_v[6],bx_v[7], bx_rms);
    }
    return ok;
}
#endif /* PICOLM_GPU */

/* ================================================================
 * Batched SSM prefill layer.

 *
 * All projection matmuls batched across tokens (weights read once).
 * Convolution, alpha/beta projections also batched.
 * State recurrence remains sequential per token but uses threaded
 * ssm_head_task across v-heads within each token.
 * ================================================================ */
static double _ssm_step_ms[13];
static int _ssm_step_on = -1;

/* Diagnostic: PICOLM_SSM_SKIP=<csv of step numbers> makes ssm_prefill_layer()
 * skip those steps entirely. Used to measure what each step actually costs in
 * situ -- e.g. PICOLM_SSM_SKIP=4,7 skips conv1d and the recurrence. Output is
 * garbage by construction; this is a timing probe, not a correctness mode. */
static int _ssm_skip_mask = -2;
static int ssm_step_skipped(int idx) {
    if (_ssm_skip_mask == -2) {
        _ssm_skip_mask = 0;
        const char *ev = getenv("PICOLM_SSM_SKIP");
        if (ev && *ev) {
            const char *p = ev;
            while (*p) {
                while (*p == ',' || *p == ' ') p++;
                if (*p >= '0' && *p <= '9') {
                    int n = atoi(p);
                    if (n >= 0 && n < 32) _ssm_skip_mask |= (1 << n);
                }
                while (*p && *p != ',') p++;
            }
        }
    }
    return (_ssm_skip_mask >> idx) & 1;
}
void ssm_prefill_step_prof_reset(void) {
    memset(_ssm_step_ms, 0, sizeof(_ssm_step_ms));
}
void ssm_prefill_step_prof_report(void) {
    if (_ssm_step_on < 0) _ssm_step_on = getenv("PICOLM_SSM_STEP_PROF") ? 1 : 0;
    if (_ssm_step_on <= 0) return;
    const char *names[13] = {"1 rmsnorm","(unused)","2 qkv","3 zgate","4 conv1d","5 split+l2norm","6 alpha/beta","7 recurrence","8 gatednorm","9 outproj","10 residual","11 ffn","12 pre-setup"};
    double total = 0;
    for (int i = 0; i < 13; i++) total += _ssm_step_ms[i];
    fprintf(stderr, "\n=== SSM prefill step profile (total %.1f ms across all layers) ===\n", total);
    for (int i = 0; i < 13; i++) {
        if (_ssm_step_ms[i] > 0.5)
            fprintf(stderr, "  %-16s %8.1f ms  %5.1f%%\n", names[i], _ssm_step_ms[i], total > 0 ? 100.0*_ssm_step_ms[i]/total : 0);
    }
}

/* ---- F32 alpha/beta projection for SSM prefill ----
 *
 * alpha and beta are [dim x n_v_heads] F32 matrices; each logical head gh is a
 * contiguous dim-float row at (const float *)base + (size_t)gh * dim (F32 has
 * rows_per_block == 1, so gguf_type_row_ptr is a plain row stride).
 *
 * The old code quantised every token to Q8_0 and then called vec_dot_row()
 * per (token, head). With F32 weights that quantisation is discarded work and
 * the dot degenerates to vec_dot_f32_f32; with head rows 20 KB apart and only
 * 48 heads, the per-(token,head) call also re-streams each head row
 * n_tokens times. Instead, one task per head walks its own row once and
 * accumulates against every token -- the row is hot in L1/L2 for the whole
 * sweep, and the token loop vectorises cleanly (8/16-wide FMA).
 *
 * Threaded over heads via tensor_parallel_for; no scratch buffer needed. */
typedef struct {
    float *alpha_out, *beta_out;      /* [n_tokens][n_v_heads] */
    const float *x;                   /* [n_tokens][dim] */
    const float *alpha_w, *beta_w;    /* [n_v_heads][dim] */
    const int *alpha_map, *beta_map;  /* logical head -> gguf head, or NULL */
    const float *dt_w;                /* [n_v_heads] alpha bias, or NULL */
    int dim, n_v_heads, n_tokens;
} ssm_ab_f32_ctx_t;

static void ssm_ab_f32_task(int h, void *ctxp) {
    const ssm_ab_f32_ctx_t *c = (const ssm_ab_f32_ctx_t *)ctxp;
    const int dim = c->dim, nth_tok = c->n_tokens;
    const float *aw = c->alpha_w + (size_t)(c->alpha_map ? c->alpha_map[h] : h) * dim;
    const float *bw = c->beta_w  + (size_t)(c->beta_map  ? c->beta_map[h]  : h) * dim;
    for (int t = 0; t < nth_tok; t++) {
        const float *x = c->x + (size_t)t * dim;
        float sa = 0.0f, sb = 0.0f;
        int i = 0;
#if defined(PICOLM_AVX512)
        __m512 aa = _mm512_setzero_ps(), ab = _mm512_setzero_ps();
        for (; i + 31 < dim; i += 32) {
            const __m512 x0 = _mm512_loadu_ps(x + i),       x1 = _mm512_loadu_ps(x + i + 16);
            aa = _mm512_fmadd_ps(_mm512_loadu_ps(aw + i), x0, aa);
            ab = _mm512_fmadd_ps(_mm512_loadu_ps(bw + i), x0, ab);
            aa = _mm512_fmadd_ps(_mm512_loadu_ps(aw + i + 16), x1, aa);
            ab = _mm512_fmadd_ps(_mm512_loadu_ps(bw + i + 16), x1, ab);
        }
        sa = _mm512_reduce_add_ps(aa);
        sb = _mm512_reduce_add_ps(ab);
#elif defined(PICOLM_AVX)
        /* AVX-only (e.g. Sandy Bridge): NO FMA. _mm256_fmadd_ps here is a
         * target mismatch and fails to compile under `make avx`. Mirror the
         * FMA256 convention used by the recurrence kernels below. */
        __m256 aa = _mm256_setzero_ps(), ab = _mm256_setzero_ps();
        for (; i + 7 < dim; i += 8) {
            const __m256 xv = _mm256_loadu_ps(x + i);
#ifdef PICOLM_FMA
            aa = _mm256_fmadd_ps(_mm256_loadu_ps(aw + i), xv, aa);
            ab = _mm256_fmadd_ps(_mm256_loadu_ps(bw + i), xv, ab);
#else
            aa = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(aw + i), xv), aa);
            ab = _mm256_add_ps(_mm256_mul_ps(_mm256_loadu_ps(bw + i), xv), ab);
#endif
        }
        sa = hsum_avx(aa);
        sb = hsum_avx(ab);
#endif
        for (; i < dim; i++) { sa += aw[i] * x[i]; sb += bw[i] * x[i]; }
        c->alpha_out[(size_t)t * c->n_v_heads + h] = c->dt_w ? (sa + c->dt_w[h]) : sa;
        c->beta_out [(size_t)t * c->n_v_heads + h] = sb;
    }
}

/* ---- Quantised-weight alpha/beta projection for SSM prefill ----
 *
 * alpha and beta are ordinary [dim x n_v_heads] projections, so use the shared
 * matmul_batch dispatcher: it selects the type's real GEMM kernel (Q8_K for
 * IQ6_K/Q4_K, Q8_0 for Q8_0/Q4_0, ...) and quantises the activations once in
 * the format that kernel actually wants.
 *
 * matmul_batch writes out[t * n_v_heads + r] with `r` the *weight row* index,
 * i.e. GGUF head order. The caller wants head h at slot h, where the GGUF row
 * for h is alpha_map[h] (an identity map when do_remap is 0). Both maps are
 * pure permutations, so the fix is applied to the small n_tokens x n_v_heads
 * output instead of ever touching the quantised weight bytes.
 *
 * Returns 1 on success, 0 if matmul_batch cannot help (caller falls back to the
 * per-head vec_dot path). */
static int ssm_alphabeta_gemm(float *alpha_out, float *beta_out, const float *x,
                              const void *alpha_w, const void *beta_w,
                              gguf_type_t alpha_type, gguf_type_t beta_type,
                              int dim, int n_v_heads, int n_tokens,
                              const int *alpha_map, const int *beta_map,
                              const float *dt_w) {
    if (!alpha_w || !beta_w || n_v_heads <= 0 || n_tokens <= 1) return 0;

    /* Scratch: raw (GGUF head order) results, reused for both projections. */
    float *raw = (float *)malloc((size_t)n_tokens * (size_t)n_v_heads * sizeof(float));
    if (!raw) return 0;

    for (int which = 0; which < 2; which++) {
        const void *w = which ? beta_w : alpha_w;
        gguf_type_t ty = which ? beta_type : alpha_type;
        float *dst = which ? beta_out : alpha_out;
        const int *map = which ? beta_map : alpha_map;
        const int check = which ? 1 : 0;
        (void)check;

        matmul_batch(raw, x, n_tokens, w, dim, n_v_heads, ty);

        if (map) {
            /* raw column gh -> logical head h. Build the inverse once per call so
             * the inner loop reads forward from raw and writes scattered to dst. */
            for (int t = 0; t < n_tokens; t++) {
                const float *src = raw + (size_t)t * n_v_heads;
                float *out = dst + (size_t)t * n_v_heads;
                for (int h = 0; h < n_v_heads; h++) {
                    int gh = map[h];
                    if (gh < 0 || gh >= n_v_heads) { free(raw); return 0; }
                    float v = src[gh];
                    out[h] = (which == 0 && dt_w) ? (v + dt_w[h]) : v;
                }
            }
        } else if (dst != raw) {
            for (size_t i = 0; i < (size_t)n_tokens * (size_t)n_v_heads; i++) {
                float v = raw[i];
                if (which == 0 && dt_w) v += dt_w[i % (size_t)n_v_heads];
                dst[i] = v;
            }
        } else if (which == 0 && dt_w) {
            for (int t = 0; t < n_tokens; t++)
                for (int h = 0; h < n_v_heads; h++)
                    dst[(size_t)t * n_v_heads + h] += dt_w[h];
        }
    }
    free(raw);
    return 1;
}

static void ssm_alphabeta_f32(float *alpha_out, float *beta_out, const float *x,
                              const float *alpha_w, const float *beta_w,
                              int dim, int n_v_heads, int n_tokens,
                              const int *alpha_map, const int *beta_map,
                              const float *dt_w) {
    ssm_ab_f32_ctx_t ctx = { alpha_out, beta_out, x, alpha_w, beta_w,
                             alpha_map, beta_map, dt_w, dim, n_v_heads, n_tokens };
    tensor_parallel_for(n_v_heads, ssm_ab_f32_task, &ctx);
}

/* ---- Parallel SSM conv1d block task ----
 *
 * Used by ssm_prefill_layer step 4. The layer builds pbuf = [nsr history rows]
 * followed by [n_tokens current rows] in chronological order, so output token t
 * is exactly the (nsr+1)-tap window pbuf[t .. t+nsr] and no output depends on
 * any other.
 *
 * Parallelism is over the co output axis, split into n_tasks contiguous slices.
 * co (conv_dim = 2*d_state*n_group + d_inner, 10240 for Qwen3.6) is far wider
 * than the token count and, unlike the token axis, carries no ordering
 * constraint. Each task keeps its weight reads sequential along
 * cw[d*conv_dim + co] and its output writes sequential along conv_out.
 *
 * Splitting co rather than tokens also avoids a barrier per token: the whole
 * layer is one parallel_for. */
typedef struct {
    const float *cw;      /* [d_conv][conv_dim] transposed weights */
    const float *pbuf;    /* [(nsr + n_tokens)][conv_dim] chronological rows */
    float *conv_out;      /* [n_tokens][conv_dim] output */
    int conv_dim;
    int n_tokens;
    int nsr;
    int n_tasks;
} conv_block_ctx_t;

static void ssm_conv_block_task(int task, void *ctxp) {
    const conv_block_ctx_t *c = (const conv_block_ctx_t *)ctxp;
    const int co_begin = (int)(((long long)c->conv_dim * task) / c->n_tasks);
    const int co_end   = (int)(((long long)c->conv_dim * (task + 1)) / c->n_tasks);
    if (co_begin >= co_end) return;

    const int cd = c->conv_dim;
    const int nsr = c->nsr;
    const int ntok = c->n_tokens;
    const int n_taps = nsr + 1;

    /* The old inner loop was over taps (d), so each output channel did
     * n_taps scalar loads + FMAs with cw strided by conv_dim -- no SIMD at
     * all, and the compiler could not see through the taps[d][co] gather.
     * That made this 4-tap depthwise conv run at ~3 GFLOP/s: it touched
     * 84 MB of traffic for 0.04 GFLOP of work.
     *
     * taps[d] and out are both contiguous in co, so vectorise over co
     * instead: load one vector from each tap row, FMA against the matching
     * cw row, store. Same arithmetic order per lane, so results are
     * bit-identical to the scalar version. */
#if defined(PICOLM_AVX512)
    #define SSM_CONV_LANES 16
    #define SSM_CONV_VEC   __m512
    #define SSM_CONV_LOAD  _mm512_loadu_ps
    #define SSM_CONV_STORE _mm512_storeu_ps
    #define SSM_CONV_MUL   _mm512_mul_ps
    #define SSM_CONV_ADD   _mm512_add_ps
    #define SSM_CONV_SET1  _mm512_set1_ps
#elif defined(PICOLM_AVX2) || defined(PICOLM_AVX)
    #define SSM_CONV_LANES 8
    #define SSM_CONV_VEC   __m256
    #define SSM_CONV_LOAD  _mm256_loadu_ps
    #define SSM_CONV_STORE _mm256_storeu_ps
    #define SSM_CONV_MUL   _mm256_mul_ps
    #define SSM_CONV_ADD   _mm256_add_ps
    #define SSM_CONV_SET1  _mm256_set1_ps
#endif

    for (int t = 0; t < ntok; t++) {
        const float *PICOLM_RESTRICT p = c->pbuf + (size_t)t * cd;
        float *PICOLM_RESTRICT out = c->conv_out + (size_t)t * cd;

        const float *PICOLM_RESTRICT taps[8];
        for (int d = 0; d < n_taps; d++)
            taps[d] = p + (size_t)d * cd;

#if defined(SSM_CONV_LANES)
        int co = co_begin;
        for (; co + SSM_CONV_LANES - 1 < co_end; co += SSM_CONV_LANES) {
            SSM_CONV_VEC acc = SSM_CONV_MUL(
                SSM_CONV_LOAD(c->cw + co), SSM_CONV_LOAD(taps[0] + co));
            for (int d = 1; d < n_taps; d++)
                acc = SSM_CONV_ADD(acc, SSM_CONV_MUL(
                    SSM_CONV_LOAD(c->cw + (size_t)d * cd + co),
                    SSM_CONV_LOAD(taps[d] + co)));
            SSM_CONV_STORE(out + co, acc);
        }
        /* scalar tail */
        for (; co < co_end; co++) {
            float sum = c->cw[co] * taps[0][co];
            for (int d = 1; d < n_taps; d++)
                sum += c->cw[(size_t)d * cd + co] * taps[d][co];
            out[co] = sum;
        }
#else
        for (int co = co_begin; co < co_end; co++) {
            float sum = c->cw[co] * taps[0][co];
            for (int d = 1; d < n_taps; d++)
                sum += c->cw[(size_t)d * cd + co] * taps[d][co];
            out[co] = sum;
        }
#endif
    }
#undef SSM_CONV_LANES
#undef SSM_CONV_VEC
#undef SSM_CONV_LOAD
#undef SSM_CONV_STORE
#undef SSM_CONV_MUL
#undef SSM_CONV_ADD
#undef SSM_CONV_SET1
}

/* ---- Parallel SSM gated-norm task ----
 *
 * Used by ssm_prefill_layer step 8. Gated RMS norm over the value dimension:
 *
 *   nrm      = 1 / sqrt(mean(out[h]^2) + eps)         per v-head
 *   out[h][d] = out[h][d] * nrm * norm_w[d] * silu(z[h][d])
 *
 * Every (token, v-head) pair is completely independent -- nrm is reduced over
 * one head's head_v_dim elements and touches nothing else -- so this maps to
 * one task per (token, head): n_tokens * n_v_heads tasks, 12144 for a
 * 253-token Qwen3.6 prompt. That is coarse enough for the pool to balance and
 * fine enough that the tail is short.
 *
 * The previous code was the same math in a serial token/head loop, measured at
 * 1.0 GOPS and 5.2 GB/s (1194 MB of traffic in 228 ms) with 23 cores idle. */
typedef struct {
    float *xb2;          /* [n_tokens][value_dim] in/out */
    const float *z;      /* [n_tokens][value_dim] gate */
    const float *norm_w; /* [head_v_dim] */
    int value_dim;
    int n_v_heads;
    int head_v_dim;
    float eps;
    int use_sigmoid;     /* Qwen4: sigmoid(z) instead of silu(z) */
} gatednorm_ctx_t;

static void ssm_gatednorm_task(int task, void *ctxp) {
    const gatednorm_ctx_t *c = (const gatednorm_ctx_t *)ctxp;
    const int h = task % c->n_v_heads;
    const int t = task / c->n_v_heads;
    const int hd = c->head_v_dim;

    float *PICOLM_RESTRICT out_head = c->xb2 + (size_t)t * c->value_dim + (size_t)h * hd;
    const float *PICOLM_RESTRICT z_head = c->z + (size_t)t * c->value_dim + (size_t)h * hd;
    const float *PICOLM_RESTRICT nw = c->norm_w;

    /* Reduce this head's sum of squares.
     * Kept SCALAR on purpose. Vectorising it (fmadd into 8 lanes, then a
     * horizontal add) changes the summation order and shifted the top-1 logit
     * from 20.2670 to 20.2964 -- the same class of drift seen when folding
     * SiLU into the conv loop. The whole point of this change is to go faster
     * without altering results, and the reduction is only head_v_dim (128)
     * elements against head_v_dim more for the update below, so the scalar form
     * is not where the time went. */
    float nrm = 0.0f;
    for (int d = 0; d < hd; d++) nrm += out_head[d] * out_head[d];
    nrm = 1.0f / sqrtf(nrm / (float)hd + c->eps);

    /* out = out * nrm * norm_w * gate(z), fused.
     * gate(z) = silu(z) = z/(1+exp(-z)) for Qwen3.x, sigmoid(z) = 1/(1+exp(-z)) for Qwen4.
     * Same operations in the same order as the previous loop body, so the
     * result stays bit-identical within each mode. */
    const int use_sigmoid = c->use_sigmoid;
#ifdef PICOLM_HAVE_EXP256
    { const __m256 one = _mm256_set1_ps(1.0f);
      const __m256 nrmv = _mm256_set1_ps(nrm);
      int d = 0;
      for (; d + 7 < hd; d += 8) {
          __m256 zv = _mm256_loadu_ps(z_head + d);
          __m256 e = picolm_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), zv));
          __m256 denom = _mm256_add_ps(one, e);
          __m256 gate_z = use_sigmoid ? _mm256_div_ps(one, denom) : _mm256_div_ps(zv, denom);
          __m256 v = _mm256_loadu_ps(out_head + d);
          __m256 w = _mm256_loadu_ps(nw + d);
          _mm256_storeu_ps(out_head + d,
              _mm256_mul_ps(_mm256_mul_ps(v, nrmv),
                            _mm256_mul_ps(w, gate_z)));
      }
      for (; d < hd; d++) {
          float zv = z_head[d];
          float eg = 1.0f / (1.0f + expf(-zv));
          out_head[d] = out_head[d] * nrm * nw[d] * (use_sigmoid ? eg : zv * eg);
      }
    }
#else
    for (int d = 0; d < hd; d++) {
        float zv = z_head[d];
        float eg = 1.0f / (1.0f + expf(-zv));
        out_head[d] = out_head[d] * nrm * nw[d] * (use_sigmoid ? eg : zv * eg);
    }
#endif
}

/* ---- Parallel SSM split/l2norm tasks (step 5) ----
 *
 * Two independent parallel passes over the token axis:
 *   1. V reorder (only when do_remap): a per-token permutation of the v-head
 *      blocks inside each row. Each token's remap reads the row into a private
 *      temp and writes back, so tokens do not interact.
 *   2. L2 norm of Q (scaled by 1/sqrt(d_state)) and K, per k-head.
 *
 * Both used to be serial token loops (120.9 ms over 48 layers). The math, and in
 * particular the SUMMATION ORDER of the norms, is unchanged -- a previous
 * attempt at this session's kernels showed that vectorising such a reduction
 * perturbs the top-1 logit, so the reductions stay scalar here deliberately.
 * Only the loop nesting moves.
 */
typedef struct {
    float *conv_batch;
    int conv_dim;
    int qk_dim;
    int n_v_heads;
    int n_k_heads;
    int head_v_dim;
    int d_state;
    int n_vpk, n_k;
    float q_scale;
} ssm_split_ctx_t;

static void ssm_vremap_task(int bi, void *ctxp) {
    const ssm_split_ctx_t *c = (const ssm_split_ctx_t *)ctxp;
    float *conv = c->conv_batch + (size_t)bi * c->conv_dim;
    /* Private temp so concurrently-running tokens cannot clobber each other's
     * source data. value_dim is small (6144 floats here). */
    float *vt = (float *)alloca((size_t)c->n_v_heads * (size_t)c->head_v_dim * sizeof(float));
    memcpy(vt, conv + 2 * c->qk_dim, (size_t)c->n_v_heads * c->head_v_dim * sizeof(float));
    for (int h = 0; h < c->n_v_heads; h++) {
        int gh = qwen35_vhead_gguf(h, c->n_vpk, c->n_k);
        memcpy(conv + 2 * c->qk_dim + (size_t)h * c->head_v_dim,
               vt + (size_t)gh * c->head_v_dim,
               (size_t)c->head_v_dim * sizeof(float));
    }
}

static void ssm_l2norm_task(int bi, void *ctxp) {
    const ssm_split_ctx_t *c = (const ssm_split_ctx_t *)ctxp;
    float *conv = c->conv_batch + (size_t)bi * c->conv_dim;
    float *q = conv;
    float *k = conv + c->qk_dim;
    const int ds = c->d_state;

    for (int h = 0; h < c->n_k_heads; h++) {
        float *qh = q + (size_t)h * ds;
        float nrm = 0.0f;
        for (int d = 0; d < ds; d++) nrm += qh[d] * qh[d];
        nrm = 1.0f / sqrtf(nrm + 1e-12f) * c->q_scale;
        for (int d = 0; d < ds; d++) qh[d] *= nrm;
    }
    for (int h = 0; h < c->n_k_heads; h++) {
        float *kh = k + (size_t)h * ds;
        float nrm = 0.0f;
        for (int d = 0; d < ds; d++) nrm += kh[d] * kh[d];
        nrm = 1.0f / sqrtf(nrm + 1e-12f);
        for (int d = 0; d < ds; d++) kh[d] *= nrm;
    }
}

void ssm_prefill_layer(model_t *m, run_state_t *s,
                              float *x_batch, float *xb_batch, float *xb2_batch,
                              float *hb_batch, float *hb2_batch,
                              layer_weights_t *lw, int l,
                              int n_tokens, int start_pos, int xb2_stride,
                              void **gpu_lw) {
    int bi;
    (void)xb_batch; /* not used: SSM layer uses local ssm_xb buffer */
    (void)start_pos;
    (void)xb2_stride;
#ifdef PICOLM_GPU
    /* gpu_lw is used by GPU dispatch blocks below */
#else
    (void)gpu_lw;
#endif
    /* PICOLM_PREFILL_CPU / PICOLM_SSM_PREFILL_CPU: suppress all GPU dispatches.
     * Setting gpu_lw to NULL causes every #ifdef PICOLM_GPU block
     * below to skip GPU kernels and use CPU fallbacks. */
    if (getenv("PICOLM_PREFILL_CPU") || getenv("PICOLM_SSM_PREFILL_CPU")) {
        gpu_lw = NULL;
        /* Also clear the global gpu_tensor. */
#ifdef PICOLM_GPU
        tensor_set_gpu_tensor(NULL, 0);
#endif
    }
    model_config_t *c = &m->config;
    int dim = c->n_embd;
    int d_state = c->ssm_d_state;
    int n_k_heads = c->ssm_n_group;
    int n_v_heads = c->ssm_dt_rank;
    int conv_dim = 2 * d_state * n_k_heads + c->ssm_d_inner;
    int head_v_dim = c->ssm_d_inner / n_v_heads;
    float eps = c->rms_norm_eps;

    int n_k = c->ssm_n_group;
    int n_vpk = n_v_heads / n_k;
    int half_vpk = n_vpk / 2;
    int do_remap = !m->from_safetensors && n_k > 0 && n_k < n_v_heads && half_vpk > 0;
    int value_dim = c->ssm_d_inner;
    /* vd_buf is a value_dim-strided scratch for the recurrence + gated-norm
     * output.
     *
     * xb2_batch (the caller's buffer) is only n_tokens * xb2_stride floats, and
     * xb2_stride == n_embd (5120) for Qwen3.5/3.6, while the gated-norm output
     * is n_v_heads * head_v_dim == ssm_d_inner (6144). The old code wrote the
     * gated norm straight into xb2_batch at stride value_dim, i.e. n_tokens *
     * 6144 floats into a n_tokens * 5120 region -- a 5120-float (20 KB)
     * overflow for a 5-token prompt, running past the end of xb2_batch into
     * q_batch (the buffers are slices of one allocation) and corrupting the
     * next layer's Q for the trailing tokens. ASan does not flag it because it
     * stays inside the enclosing allocation.
     *
     * The narrowed n_embd result is copied back into xb2_batch at xb2_stride
     * after the ssm_out projection (step 9). */
    float *vd_buf = NULL;
    if ((size_t)n_tokens * (size_t)value_dim > (size_t)n_tokens * (size_t)xb2_stride) {
        vd_buf = (float *)ssm_scratch_get(SSM_SCR_VD,
                         (size_t)n_tokens * (size_t)value_dim * sizeof(float));
        if (!vd_buf) { fprintf(stderr, "OOM: ssm gated-norm scratch\n"); exit(1); }
    }
    /* Output target for the chunked recurrence + gated normalisation. */
    float *xb2_vd = vd_buf ? vd_buf : xb2_batch;
    int qk_dim = d_state * n_k_heads;
    int repeat = n_v_heads / n_k_heads;

    float *conv_state = s->ssm_conv_state[l];
    float *state = s->ssm_state[l];
    float *conv1d_w = s->ssm_conv1d_w[l];
    int n_state_rows = c->ssm_d_conv - 1;
    int state_stride = conv_dim;
    int ri = 2 + l * 9;

    /* Per-token scratch: xb (RMSNorm'd input) + qkv + z + conv_out.
     * Served from the persistent pool -- see the note at g_ssm_scratch. */
    size_t per_tok = (size_t)(dim + conv_dim + value_dim + conv_dim);
    float *ssm_buf = (float *)ssm_scratch_get(SSM_SCR_BUF,
                          (size_t)n_tokens * per_tok * sizeof(float));
    if (!ssm_buf) { fprintf(stderr, "OOM: SSM prefill scratch\n"); exit(1); }
    float *ssm_xb = ssm_buf;              /* [n_tokens][dim] - RMSNorm'd input */
    float *qkv_batch = ssm_xb + (size_t)n_tokens * dim;
    float *z_batch = qkv_batch + (size_t)n_tokens * conv_dim;
    float *conv_batch = z_batch + (size_t)n_tokens * value_dim;

    #define _SSM_STEP_TMR(idx) \
    do { if (_ssm_step_on > 0) { double _t = ssm_now_ms(); _ssm_step_ms[(idx)] += _t - _ssm_step_last; _ssm_step_last = _t; } } while(0)
    if (_ssm_step_on < 0) _ssm_step_on = getenv("PICOLM_SSM_STEP_PROF") ? 1 : 0;
    double _ssm_step_last = (_ssm_step_on > 0) ? ssm_now_ms() : 0;
    /* Everything from function entry to here is untimed by the step profiler:
     * config reads, scratch_get calls, pointer setup. Bucket it so the
     * 'skipped every step' residual can be attributed instead of guessed. */
    _SSM_STEP_TMR(12);
/* Diagnostic skip of individual steps (PICOLM_SSM_SKIP). Usage:
 *     _SSM_STEP_GUARD(4) { ...conv1d... }
 * The guard evaluates the env mask once; skipped steps just do nothing, so the
 * layer still runs and still gets timed, but that step's cost is removed. The
 * downstream output is wrong by construction -- timing probe only. */
#define _SSM_SKIP(idx) ssm_step_skipped(idx)
#define _SSM_STEP_GUARD(idx) if (!_SSM_SKIP(idx))
/* 1. Batched RMSNorm (write to local ssm_xb with stride dim) */
    /* Qwen4: the HC mixer already normalised the input; skip when ssm_no_input_norm. */
    if (!_SSM_SKIP(1)) {
    if (s->ssm_no_input_norm) {
        for (bi = 0; bi < n_tokens; bi++)
            memcpy(ssm_xb + bi * dim, x_batch + bi * dim, (size_t)dim * sizeof(float));
    } else {
        for (bi = 0; bi < n_tokens; bi++)
            rmsnorm(ssm_xb + bi * dim, x_batch + bi * dim, s->attn_norm_w[l], dim, eps);
    }
    }
    _SSM_STEP_TMR(0);

    /* 2. Batched QKV projection (read from ssm_xb with stride dim) */
    tensor_set_repacked(m->repack_used[ri] ? m->repack_buffers[ri] : NULL);
#ifdef PICOLM_GPU
    /* gpu_lw is gpu_layer_weights_t[] (an array of STRUCTS, ~80B each), passed
     * as void**. Index with struct stride, NOT pointer stride -- the old
     * `gpu_lw[l]` read a field value (a heap handle) as a struct pointer and
     * crashed on gl->attn_qkv. m->gpu is zeroed in model_load, so any tensor
     * not uploaded for this layer is NULL and matmul_batch falls back to CPU. */
    if (gpu_lw) {
        gpu_layer_weights_t *gl = &((gpu_layer_weights_t *)gpu_lw)[l];
        tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->attn_qkv, m->gpu.device);
    }
#endif
    if (l <= 1 && n_tokens > 0) {
        /* Check activation values */
        float amax = 0, amin = 0;
        int isnan_cnt = 0;
        for (int j = 0; j < dim; j++) {
            float ax = ssm_xb[j];
            if (isnan(ax)) { isnan_cnt++; continue; }
            if (ax > amax) amax = ax;
            if (ax < amin) amin = ax;
        }
        (void)isnan_cnt; (void)amax; (void)amin;
        }
    if (!_SSM_SKIP(2)) {
    matmul_batch(qkv_batch, ssm_xb, n_tokens, lw->attn_qkv, dim, conv_dim, lw->type_attn_qkv);
    }
    tensor_set_repacked(NULL);
    if (l == 0 && _SSM_DBG) {
        float qkv_rms=0; float qkv_v[4];
        for (int i=0;i<4;i++) qkv_v[i]=qkv_batch[(n_tokens-1)*conv_dim+i];
        for (int i=0;i<4;i++) qkv_rms += qkv_v[i]*qkv_v[i];
        qkv_rms = sqrtf(qkv_rms/4);
        fprintf(stderr, "[CPU l%d] qkv rms_last=%.6f {%.6f %.6f %.6f %.6f}\n", l, qkv_rms, qkv_v[0],qkv_v[1],qkv_v[2],qkv_v[3]);
        float *cw = s->ssm_conv1d_w[l];
        fprintf(stderr, "[CPU l%d] conv1d_w[0][:4]={%.6f,%.6f,%.6f,%.6f}\n", l, cw[0],cw[1],cw[2],cw[3]);
    }
#ifdef PICOLM_GPU
    if (gpu_lw) {
        gpu_layer_weights_t *gl = &((gpu_layer_weights_t *)gpu_lw)[l];
        tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->attn_gate_ssm, m->gpu.device);
    }
#endif
    _SSM_STEP_TMR(2);

    /* 3. Batched Z gate projection */
    tensor_set_repacked(m->repack_used[ri+1] ? m->repack_buffers[ri+1] : NULL);
    if (!_SSM_SKIP(3)) {
    matmul_batch(z_batch, ssm_xb, n_tokens, lw->attn_gate_ssm, dim, value_dim, lw->type_attn_gate_ssm);
    }
    tensor_set_repacked(NULL);
#ifdef PICOLM_GPU
    if (gpu_lw) tensor_set_gpu_tensor(NULL, 0);
#endif
    if (do_remap) {
        /* Single temp buffer for reordering v-heads (reused each iteration).
         * Cannot use alloca inside the loop: that grows stack without shrinking,
         * causing stack overflow for large n_tokens (e.g. 613 * 24KB > 8MB). */
        float *zt = malloc(value_dim * sizeof(float));
        if (!zt) { fprintf(stderr, "OOM: zt remap buffer\n"); exit(1); }
        for (bi = 0; bi < n_tokens; bi++) {
            float *zb = z_batch + bi * value_dim;
            memcpy(zt, zb, value_dim * sizeof(float));
            for (int h = 0; h < n_v_heads; h++) {
                int gh = qwen35_vhead_gguf(h, n_vpk, n_k);
                memcpy(zb + h * head_v_dim, zt + gh * head_v_dim, head_v_dim * sizeof(float));
            }
        }
        free(zt);
    }
    _SSM_STEP_TMR(3);

    /* 4. Convolution + silu (sequential per token: conv_state is stateful)
     * Each token sees a different conv_state because we shift after each token. */
    int conv1d_gpu_done = 0;
#ifdef PICOLM_GPU
    if (!_SSM_SKIP(4) && gpu_lw) {
        conv1d_gpu_done = picolm_gpu_ssm_conv1d_batch(conv_batch, conv_state, qkv_batch,
                                                        conv1d_w, conv_dim, c->ssm_d_conv,
                                                        n_tokens, m->gpu.device);
    }
#endif
    if (!_SSM_SKIP(4) && !conv1d_gpu_done) {
        /* Pre-transpose conv1d weights from [co][d] (GGUF layout, stride d_conv
         * in the co direction) to [d][co] (contiguous in co) so the per-token
         * conv becomes 4 contiguous FMA over conv_dim elements instead of
         * conv_dim scalar 4-tap dots with stride-4 weight gathers.
         * One-time cost: d_conv * conv_dim floats (40KB for d_conv=4, conv_dim=10240).
         * 771-token prefill x 48 layers: 4.3s -> ~0.3s measured. */
        float *conv1d_wt = (float *)malloc((size_t)c->ssm_d_conv * conv_dim * sizeof(float));
        if (!conv1d_wt) { fprintf(stderr, "OOM: conv1d_wt\n"); exit(1); }
        {
            int dc = c->ssm_d_conv;
            for (int d = 0; d < dc; d++)
                for (int co = 0; co < conv_dim; co++)
                    conv1d_wt[d * conv_dim + co] = conv1d_w[d + co * dc];
        }
        const float *PICOLM_RESTRICT cw = conv1d_wt;
        const int dc = c->ssm_d_conv;
        const int nsr = n_state_rows;

        if (nsr > 7) { fprintf(stderr, "FATAL: ssm_d_conv %d > 8 unsupported\n", dc); exit(1); }

        /* ---- Parallel block conv ----
         *
         * Build ONE contiguous history buffer holding the previous nsr tokens
         * followed by all n_tokens current tokens, in chronological order:
         *
         *     pbuf[0 .. nsr-1]        = conv_state rows (oldest first)
         *     pbuf[nsr + t]           = qkv_batch row t
         *
         * Then output token t is simply the nsr+1 tap window
         * pbuf[t .. t+nsr], so every output is independent of every other and
         * the whole layer's conv becomes a block operation parallel over the
         * conv_dim (co) axis. No state is mutated inside the loop at all.
         *
         * Previously this was a per-token loop over co: correct, but the outer
         * token loop was a sequential chain, so the layer ran on one core while
         * 23 sat idle -- 2.49 GB of conv traffic in 589 ms is only 4.2 GB/s.
         * (Before that it additionally shifted conv_state per token, 1.49 GB of
         * pure memmove; the ring-buffer version removed that, and this removes
         * the serialisation.)
         *
         * Each thread takes a contiguous slice of co so its weight accesses
         * (cw[d*conv_dim + co]) stay sequential, and walks tokens in the inner
         * loop where the tap pointers are just pbuf + offset. */
        const size_t nrows = (size_t)nsr + (size_t)n_tokens;
        float *pbuf = (float *)ssm_scratch_get(SSM_SCR_PBUF,
                            nrows * (size_t)conv_dim * sizeof(float));
        if (!pbuf) { fprintf(stderr, "OOM: conv1d pbuf\n"); exit(1); }
        for (int r = 0; r < nsr; r++)
            memcpy(pbuf + (size_t)r * conv_dim, conv_state + (size_t)r * state_stride,
                   (size_t)conv_dim * sizeof(float));
        memcpy(pbuf + (size_t)nsr * conv_dim, qkv_batch,
               (size_t)n_tokens * (size_t)conv_dim * sizeof(float));

        {
            conv_block_ctx_t cbc;
            cbc.cw = cw;
            cbc.pbuf = pbuf;
            cbc.conv_out = conv_batch;
            cbc.conv_dim = conv_dim;
            cbc.n_tokens = n_tokens;
            cbc.nsr = nsr;
            /* n_tasks is the number of co slices, and every slice must be
             * computed. tensor_parallel_for() re-chunks `count` across at most
             * n_threads workers and may run fewer than `count` of them, so
             * sizing the slice boundaries off a task count it does not use
             * would silently skip co ranges -- that is exactly how the first
             * version of this produced drifted logits (20.2484 vs 20.2670).
             * Passing n_threads (<= the pool size tensor_parallel_for will
             * use) keeps one slice per worker and leaves no gap; when
             * n_threads <= 1 it runs all tasks inline, which still covers every
             * co exactly once. */
            cbc.n_tasks = tensor_get_n_threads() > 0 ? tensor_get_n_threads() : 1;
            tensor_parallel_for(cbc.n_tasks, ssm_conv_block_task, &cbc);
        }

        /* SiLU over each token's finished conv row, whole-row so the result is
         * bit-identical to the pre-restructure per-token loop. Applying it
         * per-task over a co slice instead changes the vectorised tail handling
         * and perturbs the logits for no gain -- conv_batch is 10 MB and still
         * hot, so this costs little. */
        for (bi = 0; bi < n_tokens; bi++) {
            float *PICOLM_RESTRICT conv_out = conv_batch + (size_t)bi * conv_dim;
#ifdef PICOLM_HAVE_EXP256
            ssm_silu_vec(conv_out, conv_dim);
#else
            for (int co = 0; co < conv_dim; co++)
                conv_out[co] = conv_out[co] / (1.0f + expf(-conv_out[co]));
#endif
        }

        /* Persist the new tail: the last nsr rows we consumed. These are rows
         * n_tokens .. n_tokens+nsr-1 of pbuf, which are the final nsr tokens (or
         * a mix of old state and new tokens when n_tokens < nsr -- pbuf is
         * chronological, so the tail is always exactly right either way). */
        for (int r = 0; r < nsr; r++)
            memcpy(conv_state + (size_t)r * state_stride,
                   pbuf + ((size_t)n_tokens + (size_t)r) * conv_dim,
                   (size_t)conv_dim * sizeof(float));
        /* pbuf comes from the persistent scratch pool (see g_ssm_scratch) */
        free(conv1d_wt);
    }
    _SSM_STEP_TMR(4);

    /* 5. Split Q/K/V + L2 norm + Q scale (batched across tokens) */
    ssm_split_ctx_t sc;
    sc.conv_batch = conv_batch;
    sc.conv_dim = conv_dim;
    sc.qk_dim = qk_dim;
    sc.n_v_heads = n_v_heads;
    sc.n_k_heads = n_k_heads;
    sc.head_v_dim = head_v_dim;
    sc.d_state = d_state;
    sc.n_vpk = n_vpk;
    sc.n_k = n_k;
    sc.q_scale = 1.0f / sqrtf((float)d_state);
    if (do_remap) {
        /* Per-token V permutation, parallel over tokens; each task uses its own
         * alloca temp so concurrent tokens cannot clobber a shared buffer. */
        tensor_parallel_for(n_tokens, ssm_vremap_task, &sc);
    }
    int l2norm_gpu_done = 0;
#ifdef PICOLM_GPU
    if (gpu_lw) {
        l2norm_gpu_done =
            picolm_gpu_ssm_l2norm_batch(conv_batch, d_state, n_k_heads, n_tokens,
                                         conv_dim, 1e-12f, sc.q_scale, m->gpu.device) &&
            picolm_gpu_ssm_l2norm_batch(conv_batch + qk_dim, d_state, n_k_heads, n_tokens,
                                         conv_dim, 1e-12f, 1.0f, m->gpu.device);
    }
#endif
    if (!_SSM_SKIP(5) && !l2norm_gpu_done) {
        tensor_parallel_for(n_tokens, ssm_l2norm_task, &sc);
    }
    _SSM_STEP_TMR(5);

    /* 6. Batched alpha + gate_exp + beta projections.
     * GGUF stores [dim, n_v_heads] column-major per head, with possible
     * v-head reordering. Each head is a vec_dot of dim elements.
     * We process all tokens and all heads in batched fashion. */
    /* Phase 1.3: alpha/beta served from the persistent scratch pool */
    float *alpha_batch = (float *)ssm_scratch_get(SSM_SCR_ALPHA,
                              (size_t)n_tokens * n_v_heads * sizeof(float));
    float *beta_batch  = (float *)ssm_scratch_get(SSM_SCR_BETA,
                              (size_t)n_tokens * n_v_heads * sizeof(float));
    if (!alpha_batch || !beta_batch) { fprintf(stderr, "OOM: ssm alpha/beta\n"); exit(1); }
    {
        gguf_type_t alpha_type = lw->type_ssm_alpha;
        gguf_type_t beta_type = lw->type_ssm_beta;
        size_t row_bytes_alpha = gguf_type_row_size(alpha_type, dim);
        size_t row_bytes_beta = gguf_type_row_size(beta_type, dim);

        /* Precompute head maps */
        int alpha_map[256];
        int beta_map[256];
        for (int h = 0; h < n_v_heads; h++) {
            alpha_map[h] = do_remap ? qwen35_vhead_gguf(h, n_vpk, n_k) : h;
            beta_map[h] = do_remap ? qwen35_vhead_gguf(h, n_vpk, n_k) : h;
        }

        int vecdot_gpu_done = 0;
#ifdef PICOLM_GPU
        /* Type-guarded exactly like ssm_forward_gpu's alpha/beta steps --
         * picolm_gpu_ssm_vecdot_batch only implements F32/Q4_0/Q8_0.
         * Decided jointly for alpha+beta (rather than independently) to
         * avoid splitting the shared Q8_0-quantize-once-per-token setup
         * the CPU fallback below uses for both. */
        if (gpu_lw &&
            (alpha_type == GGUF_TYPE_F32 || alpha_type == GGUF_TYPE_Q4_0 || alpha_type == GGUF_TYPE_Q8_0) &&
            (beta_type == GGUF_TYPE_F32 || beta_type == GGUF_TYPE_Q4_0 || beta_type == GGUF_TYPE_Q8_0)) {
            vecdot_gpu_done =
                picolm_gpu_ssm_vecdot_batch(alpha_batch, ssm_xb, lw->ssm_alpha, alpha_type,
                                             dim, n_v_heads, n_tokens, (int)row_bytes_alpha,
                                             do_remap ? alpha_map : NULL, m->gpu.device) &&
                picolm_gpu_ssm_vecdot_batch(beta_batch, ssm_xb, lw->ssm_beta, beta_type,
                                             dim, n_v_heads, n_tokens, (int)row_bytes_beta,
                                             do_remap ? beta_map : NULL, m->gpu.device);
            if (vecdot_gpu_done) {
                /* GPU vecdot doesn't fuse the dt_w bias (matches the
                 * un-fused contract of every other GPU vecdot call in
                 * this file) -- add it here, same as the CPU path's
                 * `al[h] = sum + s->ssm_dt_w[l][h]` below. */
                for (bi = 0; bi < n_tokens; bi++) {
                    float *al = alpha_batch + bi * n_v_heads;
                    for (int h = 0; h < n_v_heads; h++) al[h] += s->ssm_dt_w[l][h];
                }
            }
        }
#endif
        /* F32 fast path: alpha and beta are [dim x n_v_heads] F32 matrices (the
         * Qwen3.5/3.6 GGUFs store them unquantized) and n_v_heads is small (48),
         * so this is a plain GEMM: 253 tokens x 48 heads x 5120. The generic path
         * below quantises every token to Q8_0 first -- pure waste when the weights
         * are F32, since vec_dot_row() then falls through to vec_dot_f32_f32 -- and
         * then calls it once per (token, head) with a 40 KB row stride, which is
         * the worst possible access pattern for the 20 KB head rows.
         *
         * Blocked over tokens: each (head, token-block) pair runs the head row
         * through a register-tiled FMA sweep of contiguous activations, so a
         * 20 KB head row is loaded once per token block instead of once per
         * token, and the whole thing is threaded over heads. */
        int ab_gemm_done = 0;
        if (n_tokens > 1) {
            if (alpha_type == GGUF_TYPE_F32 && beta_type == GGUF_TYPE_F32) {
                /* F32 weights: purpose-built threaded GEMV-over-tokens (below). */
                ssm_alphabeta_f32(alpha_batch, beta_batch, ssm_xb, lw->ssm_alpha, lw->ssm_beta,
                                  dim, n_v_heads, n_tokens, do_remap ? alpha_map : NULL,
                                  do_remap ? beta_map : NULL, s->ssm_dt_w[l]);
                ab_gemm_done = 1;
            } else {
                /* Quantised weights (Q8_0/Q4_0/IQ6_K/...): alpha and beta are just
                 * two ordinary [dim x n_v_heads] projections, so run them through
                 * matmul_batch -- the same dispatcher the qkv/zgate/outproj steps
                 * use, which picks the type's real GEMM (Q8_K for IQ6_K, Q8_0 for
                 * Q8_0, ...).
                 *
                 * The old generic path here did NOT do this. It quantised every
                 * token to Q8_0 (wrong activation format for Q8_K types, so the
                 * work was thrown away) and then called vec_dot_row() once per
                 * (token, head) -- 253*48 = 12144 calls per projection per layer,
                 * each re-streaming a ~4 KB head row. On Qwen3.6-27B-IQ6_K that
                 * was 11879 ms, 59.5% of the whole prefill (SSM layers ran at
                 * 740 MB/s versus 2200 MB/s for attention layers).
                 *
                 * Head order: matmul_batch produces GGUF head order, and
                 * qwen35_vhead_gguf() is a pure permutation, so we permute the
                 * 253 x n_v_heads output rather than copying/reordering any
                 * quantised weight data. */
                ab_gemm_done = ssm_alphabeta_gemm(alpha_batch, beta_batch, ssm_xb,
                                                  lw->ssm_alpha, lw->ssm_beta,
                                                  alpha_type, beta_type,
                                                  dim, n_v_heads, n_tokens,
                                                  do_remap ? alpha_map : NULL,
                                                  do_remap ? beta_map : NULL,
                                                  s->ssm_dt_w[l]);
            }
        }

        if (!vecdot_gpu_done && !ab_gemm_done) {
        /* ---- SLOW PATH WARNING ----
         * Reached only when (a) ssm_alpha/ssm_beta are not F32 so the purpose-built
         * ssm_alphabeta_f32() is not applicable, AND (b) ssm_alphabeta_gemm() declined
         * (OOM, or a bad head map). This path quantises every token to Q8_0 and then
         * does one scalar dot per (token, head): n_tokens * n_v_heads * 2 calls per
         * layer, each re-streaming a full head row. On Qwen3.6-27B-IQ6_K that was
         * 11879 ms -- 59.5% of the whole prefill -- while the same two projections
         * through matmul_batch cost 79 ms. If this fires for a quantised model, the
         * FIX IS ssm_alphabeta_gemm(), not tuning here. */
        {
            static int slow_warn;
            if (!slow_warn) {
                slow_warn = 1;
                fprintf(stderr,
                    "WARN: SSM alpha/beta on the SCALAR per-head path "
                    "(alpha type=%d, beta type=%d, %d tokens x %d heads = %ld scalar dots/layer).\n"
                    "      This is ~100x slower than the matmul_batch GEMM path; it usually means\n"
                    "      ssm_alphabeta_gemm() failed (OOM) or the weights are neither F32 nor a\n"
                    "      type with a usable GEMM. Do not benchmark until this is understood.\n",
                    (int)alpha_type, (int)beta_type, n_tokens, n_v_heads,
                    2L * (long)n_tokens * (long)n_v_heads);
            }
        }
        /* Quantize all xb tokens to Q8_0 once for fast vec_dot */
        int nb_xb = dim / 32;
        uint8_t *xb_q8_batch = (uint8_t *)ssm_scratch_get(SSM_SCR_Q8,
                                    (size_t)n_tokens * nb_xb * 34);
        float *xb_q8_d_batch = (float *)ssm_scratch_get(SSM_SCR_Q8D,
                                    (size_t)n_tokens * nb_xb * sizeof(float));
        if (!xb_q8_batch || !xb_q8_d_batch) { fprintf(stderr, "OOM: ssm q8 scratch\n"); exit(1); }
        for (bi = 0; bi < n_tokens; bi++) {
            quantize_row_q8_0(ssm_xb + bi * dim, xb_q8_batch + bi * nb_xb * 34, dim);
            const block_q8_0 *xqb = (const block_q8_0 *)(xb_q8_batch + bi * nb_xb * 34);
            for (int k = 0; k < nb_xb; k++) {
                xb_q8_d_batch[bi * nb_xb + k] = fp16_to_fp32_lookup(xqb[k].d);
            }
        }

        /* Alpha: per-token, per-head vec_dot with proper GGUF head indexing */
        for (bi = 0; bi < n_tokens; bi++) {
            const void *xb_q8 = (const void *)(xb_q8_batch + bi * nb_xb * 34);
            const float *xb_q8_d = xb_q8_d_batch + bi * nb_xb;
            float *al = alpha_batch + bi * n_v_heads;
            const uint8_t *alpha_w = (const uint8_t *)lw->ssm_alpha;
            for (int h = 0; h < n_v_heads; h++) {
                int gh = alpha_map[h];
                /* R4/R8 interleaved types: row gh is group gh/rpb, row gh%rpb. */
                const uint8_t *head_data = (const uint8_t *)gguf_type_row_ptr(alpha_w, alpha_type, row_bytes_alpha, gh);
                float sum;
                if (alpha_type == GGUF_TYPE_Q8_0) sum = vec_dot_q8_0_q8_0_deltas(xb_q8, xb_q8_d, head_data, dim);
                else if (alpha_type == GGUF_TYPE_Q4_0) sum = vec_dot_q4_0_q8_0(head_data, xb_q8, dim);
                else sum = vec_dot_row(alpha_w, ssm_xb + bi * dim, dim, alpha_type, gh);
                al[h] = sum + s->ssm_dt_w[l][h];
            }
            /* Beta */
            const uint8_t *beta_w = (const uint8_t *)lw->ssm_beta;
            float *bt = beta_batch + bi * n_v_heads;
            for (int h = 0; h < n_v_heads; h++) {
                int gh = beta_map[h];
                const uint8_t *head_data = (const uint8_t *)gguf_type_row_ptr(beta_w, beta_type, row_bytes_beta, gh);
                float sum;
                if (beta_type == GGUF_TYPE_Q8_0) sum = vec_dot_q8_0_q8_0_deltas(xb_q8, xb_q8_d, head_data, dim);
                else if (beta_type == GGUF_TYPE_Q4_0) sum = vec_dot_q4_0_q8_0(head_data, xb_q8, dim);
                else sum = vec_dot_row(beta_w, ssm_xb + bi * dim, dim, beta_type, gh);
                bt[h] = sum;
            }
        }
        /* xb_q8_batch / xb_q8_d_batch are pool-owned, not freed here */
        /* alpha_map and beta_map are stack-allocated */
        }

        /* Post-process: alpha -> softplus -> gate_log; beta -> sigmoid */
        /* Store gate_log = softplus(alpha + dt_w) * a_w directly in alpha_batch.
         * The chunked recurrence uses gate_log to build cum_g and decay_mask.
         * Previously we did expf(gate) here and logf(expf(gate)) in the recurrence --
         * a useless exp/log round-trip that compounds floating-point error.
         * Vectorized path for n_v_heads >= 8 (AVX2/FMA 8-lane exp). */
#ifdef PICOLM_HAVE_EXP256
        { const __m256 one = _mm256_set1_ps(1.0f);
          const float *aw = s->ssm_a_w[l];
          for (bi = 0; bi < n_tokens; bi++) {
              float *al = alpha_batch + bi * n_v_heads;
              float *bt = beta_batch + bi * n_v_heads;
              int h = 0;
              /* Vectorize alpha softplus: compute exp(a) in 8-lane, then scalar logf */
              for (; h + 7 < n_v_heads; h += 8) {
                  __m256 a = _mm256_loadu_ps(al + h);
                  __m256 e = picolm_exp256_ps(a);
                  float e_arr[8];
                  _mm256_storeu_ps(e_arr, e);
                  float a_arr[8];
                  _mm256_storeu_ps(a_arr, a);
                                    for (int k = 0; k < 8; k++) {
                      float sp = (a_arr[k] > 20.0f) ? a_arr[k] :
                                 (a_arr[k] < -20.0f) ? e_arr[k] :
                                 logf(1.0f + e_arr[k]);
                      al[h+k] = sp * aw[h+k];
                  }
                  /* Sigmoid: 1/(1+exp(-b)) */
                  __m256 b = _mm256_loadu_ps(bt + h);
                  __m256 eb = picolm_exp256_ps(_mm256_sub_ps(_mm256_setzero_ps(), b));
                  _mm256_storeu_ps(bt + h, _mm256_div_ps(one, _mm256_add_ps(one, eb)));
              }
              for (; h < n_v_heads; h++) {
                  float a = al[h];
                  float sp = (a > 20.0f) ? a : (a < -20.0f) ? expf(a) : logf(1.0f + expf(a));
                  al[h] = sp * aw[h];
                  bt[h] = 1.0f / (1.0f + expf(-bt[h]));
              }
          }
        }
#else
        for (bi = 0; bi < n_tokens; bi++) {
            float *al = alpha_batch + bi * n_v_heads;
            float *bt = beta_batch + bi * n_v_heads;
            for (int h = 0; h < n_v_heads; h++) {
                float a = al[h];
                float sp = (a > 20.0f) ? a : (a < -20.0f) ? expf(a) : logf(1.0f + expf(a));
                al[h] = sp * s->ssm_a_w[l][h];
                bt[h] = 1.0f / (1.0f + expf(-bt[h]));
            }
        }
#endif
    }
    _SSM_STEP_TMR(6);

    /* 7. Chunked state recurrence (Phase 2).
     * Replaces sequential per-token recurrence with chunked DeltaNet.
     * Processes tokens in chunks of CS=64, using triangular matrix
    * operations within each chunk. Each v-head is fully independent
    * and parallelized via tensor_parallel_for.
    * For single-token inputs, falls back to the standard per-token path. */
    {
        if (n_tokens > 1) {
            int chunked_gpu_done = 0;
#ifdef PICOLM_SSM_VERIFY
            /* Save state+xb2 before GPU modifies them */
            size_t xb2_sz = (size_t)n_tokens * value_dim * sizeof(float);
            size_t st_sz = (size_t)n_v_heads * d_state * d_state * sizeof(float);
            float *xb2_pre = malloc(xb2_sz);
            float *st_pre = malloc(st_sz);
            if (xb2_pre) memcpy(xb2_pre, xb2_vd, xb2_sz);
            if (st_pre) memcpy(st_pre, state, st_sz);
#endif
#ifdef PICOLM_GPU
            if (gpu_lw) {
                chunked_gpu_done = picolm_gpu_ssm_chunked_recurrence(
                    conv_batch, alpha_batch, beta_batch,
                    state, xb2_vd,
                    n_tokens, value_dim,
                    d_state, n_k_heads, n_v_heads, head_v_dim, repeat,
                    conv_dim, m->ssm_chunk_size, m->gpu.device);
            }
#endif
            if (!chunked_gpu_done) {
                ssm_chunked_recurrence(
                    conv_batch, alpha_batch, beta_batch,
                    state, xb2_vd,
                    n_tokens, value_dim,
                    d_state, n_k_heads, n_v_heads, head_v_dim, repeat,
                    conv_dim, m->ssm_chunk_size);
            }
#ifdef PICOLM_SSM_VERIFY
            if (xb2_pre && st_pre && chunked_gpu_done) {
                /* GPU ran via host-facing wrapper. Restore state, run CPU, compare.
                 * Only verify first SSM layer to keep overhead low. */
                static int verify_cnt = 0;
                if (++verify_cnt <= 3) {
                    float *xb2_cpu = malloc(xb2_sz);
                    if (xb2_cpu) {
                        memcpy(state, st_pre, st_sz);
                        ssm_chunked_recurrence(
                            conv_batch, alpha_batch, beta_batch,
                            state, xb2_cpu,
                            n_tokens, value_dim,
                            d_state, n_k_heads, n_v_heads, head_v_dim, repeat,
                            conv_dim, m->ssm_chunk_size);
                        float max_diff = 0;
                        for (int i = 0; i < n_tokens * value_dim; i++) {
                            float d = fabsf(xb2_vd[i] - xb2_cpu[i]);
                            if (d > max_diff) max_diff = d;
                        }
                        fprintf(stderr, "SSM_VERIFY l=%d xb2_max_diff=%.6e\n", l, max_diff);
                        if (l == 0) {
                            fprintf(stderr, "SSM_VERIFY l=0 cpu_xb2[:8]={");
                            for (int i = 0; i < 8; i++) fprintf(stderr, "%s%.6f", i ? ", " : "", xb2_cpu[i]);
                            fprintf(stderr, "}\n");
                            fprintf(stderr, "SSM_VERIFY l=0 gpu_xb2[:8]={");
                            for (int i = 0; i < 8; i++) fprintf(stderr, "%s%.6f", i ? ", " : "", xb2_vd[i]);
                            fprintf(stderr, "}\n");
                            /* Dump post-ssm_out bx (residual target) from CPU path */
                            fprintf(stderr, "SSM_VERIFY l=0 cpu_post_out xb2_vd_last[:8]={");
                            int lt = n_tokens - 1;
                            for (int i = 0; i < 8; i++) fprintf(stderr, "%s%.6f", i ? ", " : "", xb2_batch[lt * xb2_stride + i]);
                            fprintf(stderr, "}\n");
                        }
                    }
                    free(xb2_cpu);
                }
            }
            free(xb2_pre);
            free(st_pre);
#endif
        } else {
            /* Single token: use the standard per-token path.
             * alpha_batch now stores gate_log (log-space), so we must
             * convert to gate_exp = expf(gate) for the per-token recurrence.
             * Note: bi == n_tokens after the loop above, so use index 0. */
            float *ssm_output = (float *)ssm_scratch_get(SSM_SCR_OUT,
                                    (size_t)d_state * n_v_heads * sizeof(float));
            if (!ssm_output) { fprintf(stderr, "OOM: ssm output\n"); exit(1); }
            float *gate_exp_buf = (float *)alloca(n_v_heads * sizeof(float));
            for (int h = 0; h < n_v_heads; h++) {
                float g = alpha_batch[h];
                gate_exp_buf[h] = (g < -50.0f) ? 0.0f : expf(g);
            }
            ssm_head_ctx_t ssm_ctx;
            ssm_ctx.state = state;
            ssm_ctx.d_state = d_state;
            ssm_ctx.head_v_dim = head_v_dim;
            ssm_ctx.n_v_heads = n_v_heads;
            ssm_ctx.repeat = repeat;
            ssm_ctx.n_k_heads = n_k_heads;
            ssm_ctx.ssm_output = ssm_output;
            ssm_ctx.q_conv = conv_batch;
            ssm_ctx.k_conv = conv_batch + qk_dim;
            ssm_ctx.v_conv = conv_batch + 2 * qk_dim;
            ssm_ctx.gate_exp = gate_exp_buf;
            ssm_ctx.beta = beta_batch; /* bi == n_tokens, use index 0 */
            tensor_parallel_for(n_v_heads, ssm_head_task, &ssm_ctx);
            for (int d = 0; d < d_state; d++)
                for (int h = 0; h < n_v_heads; h++)
                    xb2_vd[h * head_v_dim + d] = ssm_output[d * n_v_heads + h];
            /* ssm_output is pool-owned, not freed here */
        }
    }

    /* alpha_batch / beta_batch are pool-owned, not freed here */
    _SSM_STEP_TMR(7);

    /* 8. Gated normalization (batched across tokens) */
    int gated_norm_gpu_done = 0;
#ifdef PICOLM_GPU
    if (gpu_lw) {
        gated_norm_gpu_done = picolm_gpu_ssm_prefill_gated_norm(
            xb2_vd, z_batch, s->ssm_norm_w[l], head_v_dim, n_v_heads, n_tokens, eps, m->gpu.device);
    }
#endif
    if (!gated_norm_gpu_done) {
        gatednorm_ctx_t gnc;
        gnc.xb2 = xb2_vd;
        gnc.z = z_batch;
        gnc.norm_w = s->ssm_norm_w[l];
        gnc.value_dim = value_dim;
        gnc.n_v_heads = n_v_heads;
        gnc.head_v_dim = head_v_dim;
        gnc.eps = eps;
        gnc.use_sigmoid = s->ssm_gate_sigmoid;
        tensor_parallel_for(n_tokens * n_v_heads, ssm_gatednorm_task, &gnc);
    }
    if (l == 0 && _SSM_DBG) {
        float gn_rms=0; float gn_v[4];
        for (int i=0;i<4;i++) { gn_v[i]=xb2_vd[(n_tokens-1)*value_dim+i]; gn_rms+=gn_v[i]*gn_v[i]; }
        gn_rms = sqrtf(gn_rms/4);
        fprintf(stderr, "[CPU l%d] gated_norm rms_last=%.6f {%.6f %.6f %.6f %.6f}\n", l, gn_rms, gn_v[0],gn_v[1],gn_v[2],gn_v[3]);
        /* Per-head dump after gated_norm */
        { int lt=n_tokens-1; const float *xb2l=xb2_vd+lt*value_dim;
          const float *nwm=s->ssm_norm_w[l];
          double nw_rms=0;for(int i=0;i<head_v_dim;i++)nw_rms+=nwm[i]*nwm[i];
          fprintf(stderr,"[CPU l0] ssm_norm_w rms=%.6f first8={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
              sqrtf(nw_rms/head_v_dim),nwm[0],nwm[1],nwm[2],nwm[3],nwm[4],nwm[5],nwm[6],nwm[7]);
          for(int hh=0;hh<n_v_heads;hh++){
              float h_rms=0; for(int dd=0;dd<head_v_dim;dd++) h_rms+=xb2l[hh*head_v_dim+dd]*xb2l[hh*head_v_dim+dd];
              if(hh<4||hh>=n_v_heads-2||sqrtf(h_rms/head_v_dim)>0.01){
                  fprintf(stderr,"[CPU l0] gn_h%d rms=%.6f first4={%.6f,%.6f,%.6f,%.6f}\n",
                      hh,sqrtf(h_rms/head_v_dim),xb2l[hh*head_v_dim],xb2l[hh*head_v_dim+1],xb2l[hh*head_v_dim+2],xb2l[hh*head_v_dim+3]);
              }
          }
        }
    }

    /* Per-head gated_norm dump for CPU (guarded by _SSM_DBG) */
    if (l == 0 && _SSM_DBG) {
        int lt=n_tokens-1; const float *xb2l=xb2_vd+lt*value_dim;
        const float *nwm=s->ssm_norm_w[l];
        double nw_rms=0;for(int i=0;i<head_v_dim;i++)nw_rms+=nwm[i]*nwm[i];
        fprintf(stderr,"[CPU l0] ssm_norm_w rms=%.6f first8={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
            sqrtf(nw_rms/head_v_dim),nwm[0],nwm[1],nwm[2],nwm[3],nwm[4],nwm[5],nwm[6],nwm[7]);
        for(int hh=0;hh<n_v_heads;hh++){
            float h_rms=0; for(int dd=0;dd<head_v_dim;dd++) h_rms+=xb2l[hh*head_v_dim+dd]*xb2l[hh*head_v_dim+dd];
            if(hh<4||hh>=n_v_heads-2||sqrtf(h_rms/head_v_dim)>0.01){
                fprintf(stderr,"[CPU l0] gn_h%d rms=%.6f first4={%.6f,%.6f,%.6f,%.6f}\n",
                    hh,sqrtf(h_rms/head_v_dim),xb2l[hh*head_v_dim],xb2l[hh*head_v_dim+1],xb2l[hh*head_v_dim+2],xb2l[hh*head_v_dim+3]);
            }
        }
    }

    /* CPU xb2 per-head dump for layers 0-4 */
    if (l <= 4 && _SSM_DBG) {
        { int lt2 = n_tokens - 1;
          for (int hh = 0; hh < n_v_heads; hh++) {
              float hr = 0; for (int dd = 0; dd < head_v_dim; dd++) { float v = xb2_vd[lt2 * value_dim + hh * head_v_dim + dd]; hr += v * v; }
              float hrms = sqrtf(hr / head_v_dim);
              if (hh < 4 || hh >= n_v_heads - 2 || hrms > 0.01) {
                  fprintf(stderr, "[CPU l%d] xb2_h%d rms=%.6f first4={%.6f,%.6f,%.6f,%.6f}\n",
                      l, hh, hrms, xb2_vd[lt2*value_dim+hh*head_v_dim],
                      xb2_vd[lt2*value_dim+hh*head_v_dim+1],
                      xb2_vd[lt2*value_dim+hh*head_v_dim+2],
                      xb2_vd[lt2*value_dim+hh*head_v_dim+3]);
              }
          }
          float mx = 0; for (int i = 0; i < value_dim; i++) { float a = xb2_vd[lt2 * value_dim + i]; if (a < 0) a = -a; if (a > mx) mx = a; }
          fprintf(stderr, "[CPU l%d] xb2_maxabs=%.6f\n", l, mx);
        }
    }
    _SSM_STEP_TMR(8);

    /* 9. Output projection (batched) */
    if (do_remap) {
        /* Reorder ALL tokens to GGUF column order first (cheap CPU
         * pass), then ONE batched GPU matmul across all n_tokens --
         * NOT n_tokens separate single-token matmul() calls. The old
         * per-token loop here was, per profiling, the single largest
         * cost in prefill: each single-token GPU matmul call pays its
         * own full H2D+kernel+D2H (and, via matmul()'s own scratch
         * management, malloc) overhead, so a 36-token prompt paid that
         * fixed per-call overhead 36 times per layer instead of once. */
        float *fo_gguf_batch = (float *)ssm_scratch_get(SSM_SCR_FOGGUF,
                                   (size_t)n_tokens * value_dim * sizeof(float));
        if (!fo_gguf_batch) { fprintf(stderr, "OOM: ssm fo_gguf_batch\n"); exit(1); }
        for (bi = 0; bi < n_tokens; bi++) {
            float *fo = xb2_vd + bi * value_dim;
            float *dst = fo_gguf_batch + bi * value_dim;
            for (int h = 0; h < n_v_heads; h++) {
                int gh = qwen35_vhead_gguf(h, n_vpk, n_k);
                memcpy(dst + gh * head_v_dim, fo + h * head_v_dim, head_v_dim * sizeof(float));
            }
        }
        tensor_set_repacked(m->repack_used[ri+5] ? m->repack_buffers[ri+5] : NULL);
#ifdef PICOLM_GPU
        if (gpu_lw) {
            gpu_layer_weights_t *gl = &((gpu_layer_weights_t *)gpu_lw)[l];
            tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->ssm_out, m->gpu.device);
        }
#endif
        if (l == 0 && _SSM_DBG) {
            int lt=n_tokens-1; const float *fb=fo_gguf_batch+lt*value_dim;
            double frms=0; for(int fi=0;fi<value_dim;fi++) frms+=fb[fi]*fb[fi];
            fprintf(stderr,"[CPU l0] fo_gguf_rms=%.6f n_vh=%d\n",sqrtf(frms/value_dim),value_dim);
            for(int hh=0;hh<n_v_heads;hh++){
                float h_rms=0; for(int dd=0;dd<head_v_dim;dd++) h_rms+=fb[hh*head_v_dim+dd]*fb[hh*head_v_dim+dd];
                if(hh<4||hh>=n_v_heads-2||sqrtf(h_rms/head_v_dim)>0.01){
                    fprintf(stderr,"[CPU l0] fo_h%d rms=%.6f first4={%.6f,%.6f,%.6f,%.6f}\n",
                        hh,sqrtf(h_rms/head_v_dim),fb[hh*head_v_dim],fb[hh*head_v_dim+1],fb[hh*head_v_dim+2],fb[hh*head_v_dim+3]);
                }
            }
        }
        if (l <= 4 && _SSM_DBG) {
            /* Dequantize first 64 floats of ssm_out weight on CPU for comparison */
            { float *cw = malloc(64 * sizeof(float));
              if (lw->type_ssm_out == 2) {
                  const unsigned char *q = (const unsigned char *)lw->ssm_out;
                  float sc = *(const float *)(q + 32);
                  for (int i = 0; i < 32; i++) cw[i] = (q[i] - 128) * sc;
                  for (int i = 32; i < 64; i++) {
                      float sc2 = *(const float *)(q + 64 + 32);
                      cw[i] = (q[64 + i - 32] - 128) * sc2;
                  }
              } else if (lw->type_ssm_out == 0) {
                  const float *f = (const float *)lw->ssm_out;
                  for (int i = 0; i < 64; i++) cw[i] = f[i];
              }
              fprintf(stderr,"[CPU l%d] ssm_out_w[0][:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} type=%d I=%d O=%d\n",
                  l, cw[0],cw[1],cw[2],cw[3],cw[4],cw[5],cw[6],cw[7], (int)lw->type_ssm_out, value_dim, dim);
              double wr=0;for(int wi=0;wi<64;wi++)wr+=cw[wi]*cw[wi];
              fprintf(stderr,"[CPU l%d] ssm_out_w rms64=%.6f\n",l,sqrt(wr/64));
              free(cw);
            }
        }
        float *ssm_out_buf = (float *)ssm_scratch_get(SSM_SCR_SMOUT,
                                (size_t)n_tokens * dim * sizeof(float));
        if (!ssm_out_buf) { fprintf(stderr, "OOM: ssm_out scratch\n"); exit(1); }
        if (!_SSM_SKIP(9))
        matmul_batch(ssm_out_buf, fo_gguf_batch, n_tokens, lw->ssm_out, value_dim, dim, lw->type_ssm_out);
        for (bi = 0; bi < n_tokens; bi++)
            memcpy(xb2_batch + bi * xb2_stride, ssm_out_buf + bi * dim, dim * sizeof(float));
        /* ssm_out_buf is pool-owned, not freed here */
        /* fo_gguf_batch is pool-owned, not freed here */
        if (l <= 4 && _SSM_DBG) {
            float so[8], sor=0; int lt=n_tokens-1;
            for(int i=0;i<8;i++){so[i]=xb2_batch[lt*xb2_stride+i];sor+=so[i]*so[i];}sor=sqrtf(sor/8);
            fprintf(stderr,"[CPU l%d] ssm_out_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",l,so[0],so[1],so[2],so[3],so[4],so[5],so[6],so[7],sor);
        }
        tensor_set_repacked(NULL);
#ifdef PICOLM_GPU
        if (gpu_lw) tensor_set_gpu_tensor(NULL, 0);
#endif
    } else {
        tensor_set_repacked(m->repack_used[ri+5] ? m->repack_buffers[ri+5] : NULL);
#ifdef PICOLM_GPU
        if (gpu_lw) {
            gpu_layer_weights_t *gl = &((gpu_layer_weights_t *)gpu_lw)[l];
            tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->ssm_out, m->gpu.device);
        }
#endif
        /* Cannot alias in/out when value_dim != dim (strides differ, cross-token corruption) */
        float *ssm_out_buf = (float *)ssm_scratch_get(SSM_SCR_SMOUT,
                                (size_t)n_tokens * dim * sizeof(float));
        if (!ssm_out_buf) { fprintf(stderr, "OOM: ssm_out scratch\n"); exit(1); }
        if (!_SSM_SKIP(9))
        matmul_batch(ssm_out_buf, xb2_vd, n_tokens, lw->ssm_out, value_dim, dim, lw->type_ssm_out);
        if (l <= 4 && _SSM_DBG) {
            float so[8], sor=0; int lt=n_tokens-1;
            for(int i=0;i<8;i++){so[i]=ssm_out_buf[lt*dim+i];sor+=so[i]*so[i];}sor=sqrtf(sor/8);
            fprintf(stderr,"[CPU l%d] ssm_out_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",l,so[0],so[1],so[2],so[3],so[4],so[5],so[6],so[7],sor);
        }
        for (bi = 0; bi < n_tokens; bi++)
            memcpy(xb2_batch + bi * xb2_stride, ssm_out_buf + bi * dim, dim * sizeof(float));
        /* ssm_out_buf is pool-owned, not freed here */
        tensor_set_repacked(NULL);
#ifdef PICOLM_GPU
        if (gpu_lw) tensor_set_gpu_tensor(NULL, 0);
#endif
    }
    _SSM_STEP_TMR(9);

    /* 10. Residual add (batched) */
    /* Qwen4: ssm_skip_residual means the caller (HC combine) handles the residual. */
    if (!s->ssm_skip_residual && !_SSM_SKIP(10))
    for (bi = 0; bi < n_tokens; bi++) {
        float *a = x_batch + bi * dim, *b = xb2_batch + bi * xb2_stride;
        for (int d = 0; d < dim; d++) a[d] += b[d];
    }
    if (l <= 4 && _SSM_DBG) {
        float rb[8], rbr=0; int lt=n_tokens-1;
        for(int i=0;i<8;i++){rb[i]=x_batch[lt*dim+i];rbr+=rb[i]*rb[i];}rbr=sqrtf(rbr/8);
        fprintf(stderr,"[CPU l%d] bx_after_resid[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",l,rb[0],rb[1],rb[2],rb[3],rb[4],rb[5],rb[6],rb[7],rbr);
    }
    _SSM_STEP_TMR(10);

    /* 11. Batched FFN (if present) */
    /* Qwen4: ssm_skip_residual means caller handles FFN via HC mix/MoE/combine. */
    if (!s->ssm_skip_residual) {
    if (c->has_moe) {
        for (bi = 0; bi < n_tokens; bi++) {
            rmsnorm(ssm_xb + bi * dim, x_batch + bi * dim, s->post_attn_norm_w[l], dim, eps);
        }
#ifdef PICOLM_GPU
        tensor_set_gpu_tensor(NULL, 0);   /* else the router matmul runs on the last op's GPU weights */
#endif
        moe_forward_batch(m, s, ssm_xb, xb2_batch, n_tokens, lw);
        for (bi = 0; bi < n_tokens; bi++) {
            float *a = x_batch + bi * dim, *b = xb2_batch + bi * dim;
            for (int d = 0; d < dim; d++) a[d] += b[d];
        }
    } else if (lw->ffn_gate && lw->ffn_up && lw->ffn_down) {
        for (bi = 0; bi < n_tokens; bi++)
            rmsnorm(ssm_xb + bi * dim, x_batch + bi * dim, s->post_attn_norm_w[l], dim, eps);

        /* Fused batched FFN on GPU: y = down(silu(gate(x)) * up(x)) for all
         * n_tokens in one call (one H2D, one D2H total). Previously this
         * branch always used matmul_dual_batch for gate+up, which has NO
         * GPU dispatch implemented at all (unlike matmul_batch, it never
         * checks the gpu_tensor global) -- so SSM-layer FFN during prefill
         * was 100% CPU no matter what. */
        int ffn_gpu_done = 0;
#ifdef PICOLM_GPU
        if (gpu_lw) {
            gpu_layer_weights_t *gl = &((gpu_layer_weights_t *)gpu_lw)[l];
            if (gl->ffn_gate && gl->ffn_up && gl->ffn_down) {
                ffn_gpu_done = picolm_gpu_expert_mlp(
                    (picolm_gpu_tensor_t *)gl->ffn_gate,
                    (picolm_gpu_tensor_t *)gl->ffn_up,
                    (picolm_gpu_tensor_t *)gl->ffn_down,
                    xb2_batch, ssm_xb, n_tokens);
            }
        }
#endif
        if (!ffn_gpu_done) {
            tensor_set_repacked(m->repack_used[ri+7] ? m->repack_buffers[ri+7] : NULL);
            if (!_SSM_SKIP(11))
            matmul_dual_batch(hb_batch, hb2_batch, ssm_xb, n_tokens,
                              lw->ffn_gate, lw->ffn_up, dim, c->n_ffn,
                              lw->type_ffn_gate, lw->type_ffn_up);
            tensor_set_repacked(NULL);
            if(l==0 && _SSM_DBG) {
                float *g0 = hb_batch;  /* token 0 gate output */
                fprintf(stderr,"[CPU l0] ffn_gate_tok0[:4]={%.6f,%.6f,%.6f,%.6f}\n",g0[0],g0[1],g0[2],g0[3]);
                /* RMSNorm input (ssm_xb) for token 0 */
                float *s0 = ssm_xb;
                double sr=0; for(int _i=0;_i<8;_i++) sr+=s0[_i]*s0[_i];
                fprintf(stderr,"[CPU l0] ffn_norm_in_tok0[:4]={%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",s0[0],s0[1],s0[2],s0[3],sqrt(sr/8));
            }

            /* Fused swiGLU over the whole batch in one pass. hb/hb2 are each
             * n_tokens*n_ffn contiguous, so a single call covers every token;
             * the old per-token silu()+elemwise_mul() pair walked the same
             * data 5 times instead of 3. */
            if (!_SSM_SKIP(11))
            silu_mul(hb_batch, hb_batch, hb2_batch, n_tokens * c->n_ffn);

            tensor_set_repacked(m->repack_used[ri+8] ? m->repack_buffers[ri+8] : NULL);
            if (!_SSM_SKIP(11))
            matmul_batch(xb2_batch, hb_batch, n_tokens, lw->ffn_down, c->n_ffn, dim, lw->type_ffn_down);
            tensor_set_repacked(NULL);
        }
        if(l==0 && _SSM_DBG) {
            float *xb2l = xb2_batch + (n_tokens-1)*dim;
            float *xb20 = xb2_batch;  /* token 0 */
            double fr=0; for(int _i=0;_i<8;_i++) fr += xb2l[_i]*xb2l[_i];
            fprintf(stderr,"[CPU l0] ffn_out_last[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",
                xb2l[0],xb2l[1],xb2l[2],xb2l[3],xb2l[4],xb2l[5],xb2l[6],xb2l[7],sqrt(fr/8));
            double f0=0; for(int _i=0;_i<8;_i++) f0 += xb20[_i]*xb20[_i];
            fprintf(stderr,"[CPU l0] ffn_out_tok0[:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f} rms8=%.6f\n",
                xb20[0],xb20[1],xb20[2],xb20[3],xb20[4],xb20[5],xb20[6],xb20[7],sqrt(f0/8));
        }

        _SSM_STEP_TMR(11);
        for (bi = 0; bi < n_tokens; bi++) {
            float *a = x_batch + bi * dim, *b = xb2_batch + bi * dim;
            for (int d = 0; d < dim; d++) a[d] += b[d];
        }
    }
    } /* end: if (!s->ssm_skip_residual) */
#ifdef PICOLM_SSM_VERIFY
    if (l <= 4 && _SSM_DBG) {
        int lt = n_tokens - 1;
        fprintf(stderr, "SSM_VERIFY l=0 cpu bx_last[:4]={%.6f,%.6f,%.6f,%.6f}\n",
            x_batch[lt*dim], x_batch[lt*dim+1], x_batch[lt*dim+2], x_batch[lt*dim+3]);
        /* Dump RMS of xb2 (last token) for input comparison */
        { double xrms = 0;
          for(int i = 0; i < value_dim; i++) xrms += xb2_batch[lt*xb2_stride+i]*xb2_batch[lt*xb2_stride+i];
          fprintf(stderr, "SSM_VERIFY l=0 cpu xb2_rms=%.6e\n", sqrt(xrms/value_dim)); }
        /* Dump ssm_out matmul output for last token */
        { float *ssm_out_buf = (float *)ssm_scratch_get(SSM_SCR_SMOUT,
                                (size_t)n_tokens * dim * sizeof(float));
          if (!ssm_out_buf) { fprintf(stderr, "OOM: ssm_out scratch\n"); exit(1); }
          if (!_SSM_SKIP(9))
        matmul_batch(ssm_out_buf, xb2_vd, n_tokens, lw->ssm_out, value_dim, dim, lw->type_ssm_out);
          double orm = 0; for(int i=0;i<dim;i++) orm+=ssm_out_buf[lt*dim+i]*ssm_out_buf[lt*dim+i];
          fprintf(stderr, "SSM_VERIFY l=0 cpu ssm_out_rms=%.6e\n", sqrt(orm/dim));
          fprintf(stderr, "SSM_VERIFY l=0 cpu ssm_out_last[:4]={%.6f,%.6f,%.6f,%.6f}\n",
              ssm_out_buf[lt*dim],ssm_out_buf[lt*dim+1],ssm_out_buf[lt*dim+2],ssm_out_buf[lt*dim+3]);
          /* ssm_out_buf is pool-owned */ }
    }
#endif
    if (n_tokens > 0 && _SSM_DBG && (l < 3 || l == c->n_layers - 1)) {
        int lt = n_tokens - 1;
        fprintf(stderr, "[CPU PFX l=%d] bx_last[:4]={%.6f,%.6f,%.6f,%.6f}\n", l, x_batch[lt*dim], x_batch[lt*dim+1], x_batch[lt*dim+2], x_batch[lt*dim+3]);
    }
    _SSM_STEP_TMR(12); /* trailing residual add (was untimed) */
    /* ssm_buf / vd_buf are pool-owned and intentionally not freed here:
     * keeping them mapped across layers is what avoids the per-layer
     * mmap/munmap refault storm. See g_ssm_scratch at the top of this file. */
}

size_t model_ssm_snapshot_size(const model_t *m) {
    const model_config_t *c = &m->config;
    if (!c->has_ssm) return 0;

    int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
    size_t total = 0;
    for (int l = 0; l < c->n_layers; l++) {
        int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
        if (!is_ssm_l) continue;
        total += (size_t)(c->ssm_d_conv - 1) * conv_dim * sizeof(float);
        total += (size_t)c->ssm_d_state * c->ssm_d_inner * sizeof(float);
    }
    return total;
}

/* Save current SSM state into pre-allocated buffer.
 * Layout: [conv_state_l0][conv_state_l1]...[state_l0][state_l1]...
 * Returns bytes written (= model_ssm_snapshot_size on success). */
size_t model_ssm_state_save(const model_t *m, uint8_t *buf, size_t buf_size) {
    const model_config_t *c = &m->config;
    if (!c->has_ssm) return 0;

    size_t needed = model_ssm_snapshot_size(m);
    if (buf_size < needed) {
        fprintf(stderr, "SSM state save: buffer too small (%zu < %zu)\n", buf_size, needed);
        return 0;
    }

#ifdef PICOLM_GPU
    /* Sync GPU SSM state to CPU before saving.
     * When GPU decode is active, the device state is the only up-to-date copy. */
    if (m->gpu.device >= 0 && m->gpu.ssm_state_dev[0]) {
        picolm_ssm_state_sync_to_host((model_t *)m, m->gpu.device);
    }
#endif

    int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
    size_t off = 0;
    /* First pass: save all conv_states */
    for (int l = 0; l < c->n_layers; l++) {
        int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
        if (!is_ssm_l) continue;
        if (!m->state.ssm_conv_state[l]) continue;
        size_t sz = (size_t)(c->ssm_d_conv - 1) * conv_dim * sizeof(float);
        memcpy(buf + off, m->state.ssm_conv_state[l], sz);
        off += sz;
    }
    /* Second pass: save all ssm_states */
    for (int l = 0; l < c->n_layers; l++) {
        int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
        if (!is_ssm_l) continue;
        if (!m->state.ssm_state[l]) continue;
        size_t sz = (size_t)c->ssm_d_state * c->ssm_d_inner * sizeof(float);
        memcpy(buf + off, m->state.ssm_state[l], sz);
        off += sz;
    }
    return off;
}

/* Restore SSM state from buffer.
 * Returns bytes read (= model_ssm_snapshot_size on success). */
size_t model_ssm_state_restore(model_t *m, const uint8_t *buf, size_t buf_size) {
    const model_config_t *c = &m->config;
    if (!c->has_ssm) return 0;

    size_t needed = model_ssm_snapshot_size(m);
    if (buf_size < needed) {
        fprintf(stderr, "SSM state restore: buffer too small (%zu < %zu)\n", buf_size, needed);
        return 0;
    }

    int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
    size_t off = 0;
    /* First pass: restore all conv_states */
    for (int l = 0; l < c->n_layers; l++) {
        int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
        if (!is_ssm_l) continue;
        if (!m->state.ssm_conv_state[l]) continue;
        size_t sz = (size_t)(c->ssm_d_conv - 1) * conv_dim * sizeof(float);
        memcpy(m->state.ssm_conv_state[l], buf + off, sz);
        off += sz;
    }
    /* Second pass: restore all ssm_states */
    for (int l = 0; l < c->n_layers; l++) {
        int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
        if (!is_ssm_l) continue;
        if (!m->state.ssm_state[l]) continue;
        size_t sz = (size_t)c->ssm_d_state * c->ssm_d_inner * sizeof(float);
        memcpy(m->state.ssm_state[l], buf + off, sz);
        off += sz;
    }

#ifdef PICOLM_GPU
    /* Sync CPU SSM state to GPU after restoring.
     * The GPU decode path reads from device state, not CPU state. */
    if (m->gpu.device >= 0 && m->gpu.ssm_state_dev[0]) {
        picolm_ssm_state_sync_to_device(m, m->gpu.device);
    }
#endif

    return off;
}

/* Reset all SSM state to zero (fresh start). */
void model_ssm_state_reset(model_t *m) {
    const model_config_t *c = &m->config;
    if (!c->has_ssm) return;

    int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
    for (int l = 0; l < c->n_layers; l++) {
        int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
        if (!is_ssm_l) continue;
        if (m->state.ssm_conv_state[l])
            memset(m->state.ssm_conv_state[l], 0,
                   (size_t)(c->ssm_d_conv - 1) * conv_dim * sizeof(float));
        if (m->state.ssm_state[l])
            memset(m->state.ssm_state[l], 0,
                   (size_t)c->ssm_d_state * c->ssm_d_inner * sizeof(float));
    }
}

#ifdef PICOLM_GPU
/* NOTE: Qwen SSM only. Returns early for GLM-5 (has_ssm==0), so GLM-5 KDA
 * device state, if any, is NOT reset here. The GLM-5 GPU path has never been
 * tested; see the TODO(GLM-5 GPU) in server.c before relying on it. */
void model_ssm_state_reset_gpu(model_t *m) {
    const model_config_t *c = &m->config;
    if (!c->has_ssm || !m->gpu.kv_active) return;

    int device = m->gpu.device;
    int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
    for (int l = 0; l < c->n_layers; l++) {
        int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
        if (!is_ssm_l) continue;
        if (m->gpu.ssm_state_dev[l]) {
            size_t st_bytes = (size_t)c->ssm_d_state * c->ssm_d_inner * sizeof(float);
            picolm_gpu_device_memset(m->gpu.ssm_state_dev[l], 0, st_bytes, device);
        }
        if (m->gpu.ssm_conv_state_dev[l]) {
            size_t cs_bytes = (size_t)(c->ssm_d_conv - 1) * conv_dim * sizeof(float);
            picolm_gpu_device_memset(m->gpu.ssm_conv_state_dev[l], 0, cs_bytes, device);
        }
    }
}

/* Phase 2: GPU-pipelined decode (skeleton)
 * Keeps activations on-device across all layers.
 * Falls back to model_forward until fully implemented.
 * The elementwise kernels (gpu_rmsnorm, gpu_rope_apply,
 * gpu_residual_add) are implemented in backend_gpu.cu. */
/* True when the GPU can perform the -khad/-vhad rotation for this model shape.
 * Mirrors picolm_hadamard_transform()'s own precondition (head_dim % nrot == 0,
 * nrot a power of two) plus the device kernel's 256-element shared buffer. */
static int gpu_kv_hadamard_supported(const run_state_t *s, int head_dim) {
    int nrot = s->kv_hadamard_size;
    if (nrot <= 0 || head_dim <= 0) return 0;
    if (nrot > 256) return 0;
    if ((nrot & (nrot - 1)) != 0) return 0;
    if (head_dim % nrot != 0) return 0;
    return 1;
}

/* Muse-Glimmer: weightless RMSNorm over a host buffer (embedding norm,
 * eps rms_norm_eps). rmsnorm() dereferences its weight unconditionally,
 * so this mirrors model_muse_glimmer.c's rmsnorm_unweighted(). */
static void mg_weightless_rmsnorm_host(float *x, int dim, float eps) {
    float ss = 0.0f;
    int i;
    for (i = 0; i < dim; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)dim + eps);
    for (i = 0; i < dim; i++) x[i] *= ss;
}

/* Muse-Glimmer final logits: *= logit_scale, then tanh softcap if set.
 * Applied host-side, after the logits D2H (decode) / host matmul (prefill). */
static void mg_apply_logits_scale_softcap(const model_config_t *c, float *logits) {
    int i;
    if (c->logit_scale != 1.0f) {
        for (i = 0; i < c->vocab_size; i++) logits[i] *= c->logit_scale;
    }
    if (c->f_final_logit_softcapping > 0) {
        float inv_cap = 1.0f / c->f_final_logit_softcapping;
        for (i = 0; i < c->vocab_size; i++)
            logits[i] = tanhf(logits[i] * inv_cap) * c->f_final_logit_softcapping;
    }
}

float *model_forward_gpu(model_t *m, int token, int pos) {
    if (m->config.is_gemma4) return gemma4_forward_gpu(m, token, pos);
    static int gpu_dbg_n = -2;
    if (gpu_dbg_n == -2) {
        const char *en = getenv("PICOLM_DBG_LAYER_N");
        gpu_dbg_n = en ? atoi(en) : 3;
    }
    double _dec_t0 = ssm_now_ms();
    /* Phase 2: GPU-pipelined forward pass.
     * Keeps activations on-device across all layers.
     * Falls back to model_forward() if pipeline not ready. */    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    gpu_weights_t *gw = &m->gpu;
    run_state_t *s = &m->state;

    int gpu_dev = gw->device;
    int dim = c->n_embd;
    int n_ffn = c->n_ffn;
    int n_heads = c->n_heads;
    int n_kv_heads = c->n_kv_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int seq_len = c->max_seq_len;
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : head_dim;
    int rope_half = rope_dim / 2;
    int q_pipeline_dim;
    if (c->has_ssm) q_pipeline_dim = q_dim * 2;
    else if (c->is_gpt2) q_pipeline_dim = q_dim * 3;
    else q_pipeline_dim = q_dim;

    /* Verify pipeline is ready */
    if (!gw->kv_active) return model_forward(m, token, pos);
    /* -ngl 0 (weight streaming): no layer is resident, so there is no GPU decode to
     * run. Decode is the whole model on the CPU against the host KV cache, which the
     * streamed prefill filled (model_forward_range clears gpu_ok when streaming). */
    if (gw->n_gpu_layers == 0)
        return model_forward_range(m, token, pos, 0, c->n_layers - c->n_mtp_layers, 1, 1);
    if (!picolm_gpu_pipe_x(gpu_dev)) { fprintf(stderr, "[GPU] fw_gpu fallback: !pipe_x\n"); return model_forward(m, token, pos); }
    if (!gw->rope_cos_dev || !gw->rope_sin_dev) { fprintf(stderr, "[GPU] fw_gpu fallback: !rope\n"); return model_forward(m, token, pos); }
    /* Muse-Glimmer: every layer needs its gate + post-norm weights before
     * the first KV row is written -- a mid-pipeline bail cannot be repaired
     * by the CPU path (device KV cache is not mirrored back per token). */
    if (c->is_muse_glimmer) {
        for (int _l = 0; _l < c->n_layers; _l++) {
            if (!gw->layers[_l].attn_gate_w || !gw->attn_post_norm_dev[_l] || !gw->post_ffw_norm_dev[_l]) {
                fprintf(stderr, "[GPU] fw_gpu fallback: muse-glimmer layer %d missing gate/post-norm upload\n", _l);
                return model_forward(m, token, pos);
            }
        }
    }

    /* Pipeline buffer pointers */
    float *pipe_x = picolm_gpu_pipe_x(gpu_dev);
    float *pipe_xb = picolm_gpu_pipe_xb(gpu_dev);
    float *pipe_q = picolm_gpu_pipe_q(gpu_dev);
    float *pipe_k = picolm_gpu_pipe_k(gpu_dev);
    float *pipe_v = picolm_gpu_pipe_v(gpu_dev);
    float *pipe_attn_out = picolm_gpu_pipe_attn_out(gpu_dev);
    float *pipe_ffn_norm = picolm_gpu_pipe_ffn_norm(gpu_dev);
    float *pipe_gate = picolm_gpu_pipe_gate(gpu_dev);
    float *pipe_up = picolm_gpu_pipe_up(gpu_dev);

    /* GPU layer weight handles */
    gpu_layer_weights_t *gl;

    /* 1. Embedding lookup on CPU, then async H2D to pipe_x.
     * Dequantize into pinned staging buffer for async copy.
     * For interleaved Q4_0 formats, fall back to CPU path. */
    if (w->type_token_embd == GGUF_TYPE_Q4_0_8_8 ||
        w->type_token_embd == GGUF_TYPE_Q4_0_4_4 ||
        w->type_token_embd == GGUF_TYPE_Q4_0_4_8) {
        /* Interleaved token embedding formats need the full model_forward
         * dequant path. Fall back to CPU. */
        return model_forward(m, token, pos);
    }

    /* -khad / -vhad: the rotation has to run on the device because the KV
     * store below is device-native (pipe_k/pipe_v never reach the host, see
     * the note above the store). Until this was added the flags were accepted,
     * announced at load ("KV Hadamard rotation enabled: K=1 ...") and then
     * silently dropped here: GPU and CPU logits with -khad were BIT-IDENTICAL,
     * i.e. no rotation happened at all.
     *
     * Checked BEFORE anything is written to the device cache: an unsupported
     * shape must take the CPU path from the start, because bailing out later
     * leaves the pipeline half applied (this layer's K/V already stored). */
    if ((s->kv_hadamard_k || s->kv_hadamard_v) &&
        !gpu_kv_hadamard_supported(s, head_dim)) {
        static int warned = 0;
        if (!warned) {
            warned = 1;
            fprintf(stderr, "INFO: -khad/-vhad need head_dim divisible by the "
                            "rotation block (nrot=%d, head_dim=%d) on GPU; using the CPU path\n",
                    s->kv_hadamard_size, head_dim);
        }
        return model_forward(m, token, pos);
    }
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        const void *embd_row = (const uint8_t *)w->token_embd + (size_t)token * row_bytes;
        float *staging = picolm_gpu_staging_host(gpu_dev, dim * sizeof(float));
        if (!staging) {
            /* Fallback: sync copy via s->x heap buffer */
            dequantize_row(embd_row, s->x, dim, w->type_token_embd);
            /* Add positional embedding (GPT-2) */
            if (w->position_embd) {
                size_t pos_row_bytes = gguf_type_row_size(w->type_position_embd, dim);
                const void *pos_row = (const uint8_t *)w->position_embd + (size_t)pos * pos_row_bytes;
                float *pos_embd = s->xb;
                dequantize_row(pos_row, pos_embd, dim, w->type_position_embd);
                vec_add(s->x, pos_embd, dim);
            }
            /* Muse-Glimmer: weightless RMSNorm after the embedding, on host. */
            if (c->is_muse_glimmer) mg_weightless_rmsnorm_host(s->x, dim, c->rms_norm_eps);
            picolm_gpu_memcpy(pipe_x, s->x, dim * sizeof(float), 1, gpu_dev);
        } else {
            dequantize_row(embd_row, staging, dim, w->type_token_embd);
            /* Add positional embedding (GPT-2) */
            if (w->position_embd) {
                size_t pos_row_bytes = gguf_type_row_size(w->type_position_embd, dim);
                const void *pos_row = (const uint8_t *)w->position_embd + (size_t)pos * pos_row_bytes;
                float *pos_embd = s->xb;
                dequantize_row(pos_row, pos_embd, dim, w->type_position_embd);
                vec_add(staging, pos_embd, dim);
            }
            /* Muse-Glimmer: weightless RMSNorm after the embedding, on host. */
            if (c->is_muse_glimmer) mg_weightless_rmsnorm_host(staging, dim, c->rms_norm_eps);
            picolm_gpu_memcpy_async(pipe_x, staging, dim * sizeof(float), 1, gpu_dev);
        }
    }

    /* KV cache store is now fully device-native (picolm_gpu_kv_store_dev),
     * no host scratch buffer needed. */

    /* Sync any pending H2D transfers (embedding upload) before starting batch */
    picolm_gpu_sync(gpu_dev);

    /* DEBUG: dump input embedding for first decode token */
    if (getenv("PICOLM_DBG_LAYER")) {
        float dmp[8];
        picolm_gpu_memcpy(dmp, pipe_x, 32, -1, gpu_dev);
        fprintf(stderr, "[LNDBG] GPU decode EMB pos=%d pipe_x[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                pos, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
    }

    /* Begin batched command buffer recording.
     * All layer dispatches (RMSNorm, matmul, KV store, attention, elementwise)
     * accumulate into a single command buffer. One submit + fence at the end.
     * This eliminates ~3700 per-dispatch vkCmd round-trips on RADV. */
    // Without push descriptors (WDDM), flush every layer to avoid TDR timeout
    extern int picolm_gpu_has_push_descriptors(void);
    int batch_flush_interval = picolm_gpu_has_push_descriptors() ? c->n_layers : 1;
    picolm_gpu_batch_begin(gpu_dev);

    int this_attn_ordinal = 0;

    /* Residual adds are deferred: J, P and the GPU SSM block set res_pending
     * instead of launching pipe_x += pipe_xb, and the next RMSNorm does the add
     * in the same launch (picolm_gpu_add_rmsnorm_dev, bit-identical). Anything
     * else that reads pipe_x first flushes it with RES_FLUSH(). */
    int res_pending = 0;
#define RES_FLUSH() do { if (res_pending) { \
        picolm_gpu_residual_add(pipe_x, pipe_x, pipe_xb, 1, dim, dim, gpu_dev); res_pending = 0; } } while (0)

    /* Timing for --benchmark. Same reasoning as the prefill path: every layer
     * enqueues work on one stream and nothing completes until the single
     * end-of-pass sync, so a per-layer wall clock would measure launch cost,
     * not execution. Measure the whole layer loop and split it evenly -- that
     * is what the prefill path already does, and it keeps the reported
     * per-layer figure meaningful (it is the average layer cost). */
    double _gpu_layer_t0 = ssm_now_ms();
    /* 2. Per-layer pipeline. Only layers [0, n_gpu_layers) run here; the tail
     * is handed to the CPU after the loop (PICOLM_NGL hybrid split). With full
     * offload n_gpu_layers == c->n_layers and this is unchanged. */
    /* The trailing MTP (nextn) blocks are not part of the forward pass: the CPU
     * runs n_layers - n_mtp_layers, and running them here pushed the residual
     * through Qwen3.6's blk.N MTP block before the final norm. */
    const int n_active_layers = c->n_layers - c->n_mtp_layers;
    int n_gpu_layers = gw->n_gpu_layers;
    if (n_gpu_layers < 0 || n_gpu_layers > n_active_layers) n_gpu_layers = n_active_layers;
    for (int il = 0; il < n_gpu_layers; il++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(il);
#else
        int l = il;
#endif
        if (l > 0 && (l % batch_flush_interval) == 0) {
            picolm_gpu_batch_end(gpu_dev);
            picolm_gpu_batch_begin(gpu_dev);
        }
        picolm_gpu_set_dbg_layer(l);
        layer_weights_t *lw = &w->layers[l];
        gl = &gw->layers[l];
        int did_cpu_ssm = 0;

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            /* Pass through: pipe_x unchanged */
            continue;
        }
#endif

        if (!c->has_ssm || lw->is_attn_layer) {
            /* A. RMSNorm/LayerNorm: pipe_xb = norm(pipe_x, attn_norm_w[l]) */
            if (gw->attn_norm_bias_dev[l]) {
                RES_FLUSH();
                picolm_gpu_layernorm_dev(pipe_xb, pipe_x,
                    (float *)gw->attn_norm_dev[l], (float *)gw->attn_norm_bias_dev[l],
                    dim, c->rms_norm_eps, gpu_dev);

                /* DEBUG: dump LayerNorm output for layer 0 */
                if (getenv("PICOLM_DBG_LAYER") && l < gpu_dbg_n) {
                    picolm_gpu_sync(gpu_dev);
                    float dmp[8];
                    picolm_gpu_memcpy(dmp, pipe_xb, 32, -1, gpu_dev);
                    fprintf(stderr, "[LNDBG] GPU decode l=%d LN_out[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                            l, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
                }
            } else if (res_pending) {   /* the previous layer's residual add, fused */
                picolm_gpu_add_rmsnorm_dev(pipe_xb, pipe_x, pipe_xb,
                    (float *)gw->attn_norm_dev[l],
                    dim, c->rms_norm_eps, gpu_dev);
                res_pending = 0;
            } else {
                picolm_gpu_rmsnorm_dev(pipe_xb, pipe_x,
                    (float *)gw->attn_norm_dev[l],
                    dim, c->rms_norm_eps, gpu_dev);
                if (getenv("PICOLM_DBG_LAYER") && l < gpu_dbg_n && pos <= 3) {
                    picolm_gpu_sync(gpu_dev);
                    float dmp[8];
                    picolm_gpu_memcpy(dmp, pipe_xb, 32, -1, gpu_dev);
                    fprintf(stderr, "[LNDBG] GPU decode l=%d LN_out[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                            l, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
                }
            }

            /* B. Q/K/V projections */
            if (gl->attn_qkv && !gl->attn_q) {
                /* GPT-2: fused QKV weight [3*dim x dim] */
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_qkv,
                                       pipe_gate, pipe_xb, 1, gpu_dev, 3*dim, 0);
                if (gw->attn_qkv_bias_dev[l]) {
                    float *bq_bias = (float *)gw->attn_qkv_bias_dev[l];
                    float *bk_bias = bq_bias + dim;
                    float *bv_bias = bq_bias + 2*dim;
                    picolm_gpu_residual_add(pipe_gate, pipe_gate, bq_bias, 1, dim, 0, gpu_dev);
                    picolm_gpu_residual_add(pipe_gate + dim, pipe_gate + dim, bk_bias, 1, dim, 0, gpu_dev);
                    picolm_gpu_residual_add(pipe_gate + 2*dim, pipe_gate + 2*dim, bv_bias, 1, dim, 0, gpu_dev);
                }
                /* GPT-2 decode: split fused QKV from pipe_gate (ffn_hidden >= 3*dim)
                 * into pipe_q/pipe_k/pipe_v. Same per-row D2D copy pattern as prefill. */
                { size_t row_bytes = (size_t)dim * sizeof(float);
                  if (!picolm_gpu_memcpy_async(pipe_q, pipe_gate, row_bytes, 0, gpu_dev) ||
                      !picolm_gpu_memcpy_async(pipe_k, pipe_gate + dim, row_bytes, 0, gpu_dev) ||
                      !picolm_gpu_memcpy_async(pipe_v, pipe_gate + 2*dim, row_bytes, 0, gpu_dev)) {
                      fprintf(stderr, "ERROR: GPT-2 decode fused QKV split failed\n");
                      return (float *)-1;
                  }
                }

                /* DEBUG: dump Q projection for layer 0 */
                if (getenv("PICOLM_DBG_LAYER") && l < gpu_dbg_n) {
                    picolm_gpu_sync(gpu_dev);
                    float dmp[8];
                    picolm_gpu_memcpy(dmp, pipe_q, 32, -1, gpu_dev);
                    fprintf(stderr, "[LNDBG] GPU decode l=%d Q[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                            l, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
                }
            } else {
                /* K-quant Q/K/V: one quantize of pipe_xb for all three. */
                int qkv_shared = picolm_gpu_matmul_dev_qkv((picolm_gpu_tensor_t *)gl->attn_q,
                    (picolm_gpu_tensor_t *)gl->attn_k, (picolm_gpu_tensor_t *)gl->attn_v,
                    pipe_q, pipe_k, pipe_v, pipe_xb, 1, gpu_dev, 0, 0, 0);
                if (!qkv_shared)
                    picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_q,
                                           pipe_q, pipe_xb, 1, gpu_dev, 0, 0);
                if (c->has_ssm) {
                    picolm_gpu_memcpy_async(pipe_attn_out, pipe_q,
                               (size_t)n_heads * 2 * head_dim * sizeof(float), 0, gpu_dev);
                    picolm_gpu_qg_deinterleave_dev(pipe_attn_out, pipe_q,
                                                    pipe_gate, n_heads, head_dim,
                                                    gpu_dev);
                }
                if (!qkv_shared) {
                    picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_k,
                                           pipe_k, pipe_xb, 1, gpu_dev, 0, 0);
                    picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_v,
                                           pipe_v, pipe_xb, 1, gpu_dev, 0, 0);
                }
            }

            /* glm4moe: Q/K/V biases */
            if (gw->attn_q_bias_dev[l]) {
                picolm_gpu_bias_add_rows(pipe_q, (const float *)gw->attn_q_bias_dev[l], 1, n_heads * head_dim, 0, gpu_dev);
                if (gw->attn_k_bias_dev[l])
                    picolm_gpu_bias_add_rows(pipe_k, (const float *)gw->attn_k_bias_dev[l], 1, n_kv_heads * head_dim, 0, gpu_dev);
                if (gw->attn_v_bias_dev[l])
                    picolm_gpu_bias_add_rows(pipe_v, (const float *)gw->attn_v_bias_dev[l], 1, n_kv_heads * head_dim, 0, gpu_dev);
            }

            /* E. QK-norm (Qwen3): per-head RMSNorm on Q and K.
             * pipe_q is [n_heads][head_dim], weight is [head_dim].
             * pipe_k is [n_kv_heads][head_dim], same weight layout. */
            if (gw->attn_qk_norm_q_dev[l]) {
                picolm_gpu_rmsnorm_batched(pipe_q, pipe_q,
                                           (float *)gw->attn_qk_norm_q_dev[l],
                                           head_dim, c->rms_norm_eps, n_heads, 0, gpu_dev);
                picolm_gpu_rmsnorm_batched(pipe_k, pipe_k,
                                           (float *)gw->attn_qk_norm_k_dev[l],
                                           head_dim, c->rms_norm_eps, n_kv_heads, 0, gpu_dev);
            }

            /* F. RoPE on Q (in-place): rope(pipe_q, n_heads)
             * and G. RoPE on K (in-place): rope(pipe_k, n_kv_heads).
             *
             * Which table, and how wide a position's entry is, both come from
             * the layer, not from one model-wide constant:
             *   - SWA-ness is c->n_swa_layer[l], the documented single source of
             *     truth (model.h). Re-deriving it from swa_period ignores an
             *     explicit <arch>.attention.sliding_window_pattern array, which
             *     is what Spark-X2.5 ships, so those two disagree.
             *   - The two tables have DIFFERENT per-position widths when the
             *     model gives SWA layers their own RoPE dimension
             *     (Spark-X2.5: rope_dim=64, rope_dim_swa=256). Using the global
             *     rope_half to index the SWA table reads a quarter of the way
             *     into each entry and then walks off the end of the buffer.
             * The CPU reference in model_core.c does exactly this too
             * (rope_half_i / cos_pos_i in model_forward).
             * Muse-Glimmer: global layers (n_swa_layer[l] == 0) are NoPE
             * (upstream rope_pattern = is_swa_impl); skip RoPE entirely
             * there, as in model_muse_glimmer.c. */
            if (c->is_muse_glimmer && c->n_swa_layer[l] == 0) {
                /* NoPE: leave Q/K unrotated. */
            } else {
                int is_swa = c->n_swa_layer[l] > 0;
                int rope_half_i = is_swa
                    ? (c->rope_dim_swa > 0 ? c->rope_dim_swa : rope_dim) / 2
                    : rope_half;
                float *rope_tbl_cos = (float *)(is_swa ? gw->rope_cos_swa_dev : gw->rope_cos_dev);
                float *rope_tbl_sin = (float *)(is_swa ? gw->rope_sin_swa_dev : gw->rope_sin_dev);
                /* Refuse rather than index a NULL table: a missing SWA table for
                 * an SWA layer is a bug in the upload, and silently doing
                 * NULL+offset is how the original garble happened. */
                if (!rope_tbl_cos || !rope_tbl_sin) return model_forward(m, token, pos);
                float *rope_cos_pos = rope_tbl_cos + (size_t)pos * rope_half_i;
                float *rope_sin_pos = rope_tbl_sin + (size_t)pos * rope_half_i;
                picolm_gpu_rope_apply(pipe_q, n_heads, head_dim,
                                       rope_cos_pos, rope_sin_pos, rope_half_i, c->rope_type, gpu_dev);
                picolm_gpu_rope_apply(pipe_k, n_kv_heads, head_dim,
                                       rope_cos_pos, rope_sin_pos, rope_half_i, c->rope_type, gpu_dev);
            }

            /* G. KV cache store: pack F32 -> F16 and write directly into the
             * device KV cache, entirely device-to-device. The previous
             * version of this step did a synchronous D2H of pipe_k/pipe_v,
             * a CPU F16 conversion, then an H2D via picolm_gpu_kv_store_rows
             * -- each layer, twice (K and V). picolm_gpu_memcpy is a
             * blocking gpuMemcpy, so that was also forcing a full device
             * sync twice per layer (64x per token for a 32-layer model),
             * which defeated most of the point of this pipeline. This
             * version never touches the host, so that costs nothing beyond
             * two tiny kernel launches on ctx->stream.
             *
             * Trade-off: s->key_cache/val_cache (the host-side KV mirror)
             * is NOT updated here anymore. That's fine for the current
             * eligibility gate (kv_active requires no SSM, decided once at
             * model load, never changes mid-generation), but if a mid-stream
             * CPU fallback is ever introduced, it needs a one-time bulk
             * device->host flush of the whole KV cache first -- not
             * per-token reconstruction. Not needed today; flagged here so
             * it isn't a silent trap later. */
            /* -khad / -vhad: rotate K and V on the device before they are
             * quantised into the cache, exactly as model_core.c does on the
             * host before its own quantize_row_* calls. Both K and V are
             * rotated here and NOT undone on read: the readers dequantise and
             * do plain dot products, and the dot product is invariant under
             * the transform, so K enters attention already rotated and Q is
             * rotated to match below. V needs its output rotated back, which
             * happens after the attention call. */
            if (s->kv_hadamard_k) {
                if (!picolm_gpu_hadamard(pipe_k, n_kv_heads, head_dim,
                                         s->kv_hadamard_size, gpu_dev))
                    return model_forward(m, token, pos);   /* CPU path, nothing stored yet */
            }
            if (s->kv_hadamard_v) {
                if (!picolm_gpu_hadamard(pipe_v, n_kv_heads, head_dim,
                                         s->kv_hadamard_size, gpu_dev))
                    return model_forward(m, token, pos);
            }
            picolm_gpu_kv_store_dev(1, this_attn_ordinal, pos, pipe_k,
                                     n_kv_heads, head_dim, seq_len, gpu_dev);
            picolm_gpu_kv_store_dev(0, this_attn_ordinal, pos, pipe_v,
                                     n_kv_heads, head_dim, seq_len, gpu_dev);
            this_attn_ordinal++;

            /* H. Attention decode: pipe_attn_out = attn(pipe_q)
             * Uses this_attn_ordinal - 1 (already incremented above), the
             * same compacted index the KV cache was just written at. This
             * ordinal only advances for actual attention layers (above) --
             * SSM/hybrid layers below have no KV cache entry at all, they
             * index ssm_state_dev/ssm_conv_state_dev by the raw layer index
             * `l` instead. */
            /* -khad: rotate Q to match the rotated K cache. The dot product
             * is invariant under the transform, so Q and K only have to agree
             * -- K is already rotated (above), so Q must be too. This is the
             * GPU counterpart of the picolm_hadamard_transform(s->q...) call
             * in model_forward_range().
             *
             * Placed after the KV store rather than with the K rotation: if
             * this fails we bail to the CPU with the cache already written for
             * this layer, which the CPU path cannot repair, so an unsupported
             * shape is rejected earlier (gpu_kv_hadamard_supported) and this
             * only trips on a genuine launch failure. */
            if (s->kv_hadamard_k) {
                if (!picolm_gpu_hadamard(pipe_q, n_heads, head_dim,
                                         s->kv_hadamard_size, gpu_dev))
                    return model_forward(m, token, pos);
            }

            /* H. Attention decode: pipe_attn_out = attn(pipe_q)
             * GPU decode attention is disabled on Vulkan (returns 0).
             * Fall back to CPU-only decode by returning NULL. */
            if (!picolm_gpu_attention_decode_dev(pipe_attn_out, pipe_q,
                                                  this_attn_ordinal - 1, pos,
                                                  n_heads, n_kv_heads, head_dim,
                                                  seq_len, gpu_dev, c->n_swa_layer[l])) {
                /* Mid-pipeline escape to the CPU path.
                 *
                 * This used to be a bare `return model_forward(m, token, pos)`,
                 * which re-entered the CPU forward with the device pipeline
                 * HALF APPLIED: this layer's K/V had already been written to
                 * the device KV cache, this_attn_ordinal had been advanced, and
                 * m->gpu.kv_active was still 1 -- so the CPU pass still
                 * dispatched GPU matmuls, now against a pipeline whose earlier
                 * layers had run on the device. Result: illegal memory access
                 * in the very next q8 quantize (a sticky error 700, after
                 * which the whole context is poisoned and every later call
                 * reports "reserve OOM: gpu_free=0.0 MB").
                 *
                 * The CPU path also cannot see the device KV cache: the host
                 * mirrors s->key_cache/s->val_cache are deliberately NOT
                 * updated per token (see the note above the KV store), so
                 * attention from the host would read stale rows even if the
                 * buffers were valid.
                 *
                 * The comment on that KV store already prescribes the fix:
                 * a one-time bulk device->host flush, then hand over. Do
                 * exactly that, and clear kv_active so the CPU pass cannot
                 * half-dispatch to the GPU again. */
                fprintf(stderr, "WARN: GPU decode attention declined at layer %d pos %d -- "
                        "flushing the device KV cache and continuing on the CPU\n", l, pos);
                if (!kv_mirror_ensure(m)) {
                    fprintf(stderr, "ERROR: cannot allocate the host KV mirror to take over "
                                    "from the GPU -- aborting this token rather than "
                                    "reading a NULL mirror\n");
                    return NULL;
                }
                picolm_gpu_sync(gpu_dev);
                picolm_gpu_kv_flush_to_cpu(s->key_cache, s->val_cache,
                                           this_attn_ordinal, seq_len, pos + 1,
                                           s->kv_row_size_k, s->kv_row_size_v, gpu_dev);
                /* Hand the rest of this token to the CPU properly.
                 *
                 * The flag that matters is m->gpu.ACTIVE, not kv_active:
                 * model_forward() reads
                 *     int gpu_ok = m->gpu.active;              (model_core.c)
                 * and then reinstalls the device tensor handles itself
                 *     tensor_set_gpu_tensor(gl->attn_q, gpu_dev);  ...
                 * for every projection. Clearing kv_active alone leaves
                 * gpu_ok == 1, so the CPU pass routes all its matmuls straight
                 * back to the GPU, against pipeline buffers that belong to the
                 * abandoned device pass -- which is exactly the fault we were
                 * seeing ("q8 quantize: 700 illegal memory access" on the first
                 * matmul of the CPU pass, at pos 8, not context dependent).
                 *
                 * Clearing `active` as well makes gpu_ok false, so those calls
                 * install NULL handles and the CPU does the arithmetic itself.
                 * The weights stay resident in VRAM; only dispatch stops. */
                gw->kv_active = 0;
                m->gpu.kv_active = 0;
                m->gpu.active = 0;
                tensor_set_gpu_tensor(NULL, 0);
                return model_forward(m, token, pos);
            }

            /* DEBUG: dump attention output for layer 0 */
            if (getenv("PICOLM_DBG_LAYER") && l < gpu_dbg_n) {
                picolm_gpu_sync(gpu_dev);
                float dmp[8];
                picolm_gpu_memcpy(dmp, pipe_attn_out, 32, -1, gpu_dev);
                fprintf(stderr, "[LNDBG] GPU decode l=%d ATTN_out[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                        l, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
            }

            /* -vhad: undo the Hadamard rotation on the attention output.
             *
             * V was stored rotated, and the readers accumulate it in the
             * rotated domain (scale_add/fma_scale on a dequantised block keep
             * whatever basis the cache holds). The weighted sum is therefore
             * a rotated V, so it has to be rotated back before the output
             * projection -- exactly where model_core.c does it, BEFORE the
             * gate sigmoid, so the order matches the CPU path bit for bit.
             * The transform is self-inverse up to scale, so this is the same
             * forward kernel. */
            if (s->kv_hadamard_v) {
                if (!picolm_gpu_hadamard(pipe_attn_out, n_heads, head_dim,
                                         s->kv_hadamard_size, gpu_dev))
                    return model_forward(m, token, pos);
            }

            /* I1. For SSM models: apply gate sigmoid to attention output.
             * pipe_attn_out *= sigmoid(pipe_gate)
             * This must happen before the output projection. */
            if (c->has_ssm) {
                picolm_gpu_sigmoid_mul_dev(pipe_attn_out, pipe_gate,
                                            q_dim, gpu_dev);
            }

            /* I1b. Muse-Glimmer attention gate: sigmoid(attn_gate_w @ pipe_xb)
             * * pipe_attn_out. pipe_xb is still the attn-normed input (wo
             * overwrites it next); pipe_gate is free (n_ffn >= q_dim). */
            if (c->is_muse_glimmer) {
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_gate_w,
                                       pipe_gate, pipe_xb, 1, gpu_dev, 0, 0);
                picolm_gpu_sigmoid_mul_dev(pipe_attn_out, pipe_gate, q_dim, gpu_dev);
            }

            /* I2. Output projection: pipe_xb = attn_output @ pipe_attn_out */
            picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_output,
                                   pipe_xb, pipe_attn_out, 1, gpu_dev, q_pipeline_dim, 0);
            /* GPT-2 attn output bias */
            if (gw->attn_output_bias_dev[l]) {
                picolm_gpu_residual_add(pipe_xb, pipe_xb,
                                        (float *)gw->attn_output_bias_dev[l], 1, dim, 0, gpu_dev);
            }

            /* DEBUG: dump output projection (pipe_xb) for layer 0 */
            if (getenv("PICOLM_DBG_LAYER") && l < gpu_dbg_n && pos <= 3) {
                picolm_gpu_sync(gpu_dev);
                float dmp[8];
                picolm_gpu_memcpy(dmp, pipe_xb, 32, -1, gpu_dev);
                fprintf(stderr, "[LNDBG] GPU decode l=%d OUTPROJ[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                        l, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
            }

            /* J. Residual add: pipe_x += pipe_xb, deferred into the next norm.
             * Muse-Glimmer: attn_post_norm (eps 1e-8) first. Stage through
             * pipe_ffn_norm -- out == x is a race in the Vulkan rmsnorm
             * shader -- and flush the residual explicitly; the FFN norm
             * then takes its plain (res_pending == 0) path. */
            if (c->is_muse_glimmer) {
                picolm_gpu_rmsnorm_dev(pipe_ffn_norm, pipe_xb,
                        (float *)gw->attn_post_norm_dev[l], dim, 1e-8f, gpu_dev);
                picolm_gpu_residual_add(pipe_x, pipe_x, pipe_ffn_norm, 1, dim, dim, gpu_dev);
                res_pending = 0;
            } else {
                res_pending = 1;
            }

            /* DEBUG: per-layer residual stream after the layer's attention block.
             * PICOLM_DBG_LAYER=<pos> selects the position (the old code hardcoded
             * pos==3 && l<3, which is useless for a 1-token prompt); setting it
             * to "1" keeps the old behaviour. PICOLM_DBG_LAYER_N=<n> limits how
             * many layers are dumped (default 3).
             * The CPU path dumps the same thing under the same env in
             * model_forward(), so the two can be diffed layer by layer -- that is
             * the only way to find the FIRST layer where the GPU diverges. */
            {
                static int dbg_pos = -2, dbg_n = -2;
                if (dbg_pos == -2) {
                    const char *e = getenv("PICOLM_DBG_LAYER");
                    dbg_pos = e ? (e[0] == '1' && e[1] == 0 ? 3 : atoi(e)) : -1;
                    const char *en = getenv("PICOLM_DBG_LAYER_N");
                    dbg_n = en ? atoi(en) : 3;
                }
                if (dbg_pos >= 0 && pos == dbg_pos && l < dbg_n) {
                    RES_FLUSH();
                    picolm_gpu_sync(gpu_dev);
                    float dmp[8];
                    picolm_gpu_memcpy(dmp, pipe_x, 32, -1, gpu_dev);
                    fprintf(stderr, "[LNDBG] GPUdec l=%d pos=%d x={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                            l, pos, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
                }
            }

        } else {
            /* SSM/hybrid layer: try GPU-native path first, fallback to CPU hybrid */
            if (!ssm_forward_gpu(m, s, s->x, s->xb2, lw, l, pos,
                                  &m->gpu.layers[l], gpu_dev, &res_pending)) {
                static int w2 = 0;
                if (!w2) { fprintf(stderr, "WARN: SSM decode GPU->CPU fallback\n"); w2 = 1; }
                /* Fallback to CPU hybrid.
                 * When GPU prefill was used, the SSM persistent state (conv_state,
                 * recurrence state) lives only on GPU. Sync it to CPU so that
                 * ssm_forward below reads correct values. */
                /* Sync only on first fallback per layer -- state lives on GPU
                 * after GPU prefill and must be available for CPU ssm_forward.
                 * After each CPU ssm_forward call, state is synced back to GPU
                 * so subsequent tokens are correct. */
                { int cd = 2*c->ssm_d_state*c->ssm_n_group+c->ssm_d_inner;
                  int sd = c->ssm_dt_rank*c->ssm_d_state*c->ssm_d_state;
                  if (gw->ssm_state_dev[l] && s->ssm_state[l]) {
                      picolm_gpu_sync(gpu_dev);
                      picolm_gpu_memcpy(s->ssm_state[l], gw->ssm_state_dev[l], sd*sizeof(float), -1, gpu_dev);
                  }
                  if (gw->ssm_conv_state_dev[l] && s->ssm_conv_state[l]) {
                      picolm_gpu_memcpy(s->ssm_conv_state[l], gw->ssm_conv_state_dev[l], (c->ssm_d_conv-1)*cd*sizeof(float), -1, gpu_dev);
                  }
                }
                RES_FLUSH();
                picolm_gpu_memcpy(s->x, pipe_x, (size_t)dim * sizeof(float), -1, gpu_dev);

                float *ssm_residual = s->xb2;
                ssm_forward(m, s, s->x, ssm_residual, lw, l, pos, &m->gpu.layers[l]);

                /* Sync updated SSM state back to GPU so subsequent tokens
                 * that succeed on GPU (or fall back again) have correct state. */
                { int cd = 2*c->ssm_d_state*c->ssm_n_group+c->ssm_d_inner;
                  int sd = c->ssm_dt_rank*c->ssm_d_state*c->ssm_d_state;
                  if (gw->ssm_state_dev[l] && s->ssm_state[l]) {
                      picolm_gpu_memcpy(gw->ssm_state_dev[l], s->ssm_state[l], sd*sizeof(float), 1, gpu_dev);
                  }
                  if (gw->ssm_conv_state_dev[l] && s->ssm_conv_state[l]) {
                      picolm_gpu_memcpy(gw->ssm_conv_state_dev[l], s->ssm_conv_state[l], (c->ssm_d_conv-1)*cd*sizeof(float), 1, gpu_dev);
                  }
                }
                picolm_gpu_memcpy(pipe_x, s->x, (size_t)dim * sizeof(float), 1, gpu_dev);
                did_cpu_ssm = 1;
            }
        }

        /* FFN block: only for attention layers (and any GPU-side SSM
         * layer if that path is ever re-enabled). ssm_forward() already
         * runs its own RMSNorm+FFN+residual internally when the layer
         * has one, so running this again for a CPU-hybrid SSM layer
         * would apply the FFN twice. */
        if (!did_cpu_ssm) {
            /* K. FFN: pipe_ffn_norm = rmsnorm/layernorm(pipe_x, post_attn_norm_w[l]) */
            if (gw->post_attn_norm_bias_dev[l]) {
                RES_FLUSH();
                picolm_gpu_layernorm_dev(pipe_ffn_norm, pipe_x,
                    (float *)gw->post_attn_norm_dev[l], (float *)gw->post_attn_norm_bias_dev[l],
                    dim, c->rms_norm_eps, gpu_dev);
            } else if (res_pending) {   /* J's (or the SSM block's) residual add, fused */
                picolm_gpu_add_rmsnorm_dev(pipe_ffn_norm, pipe_x, pipe_xb,
                    (float *)gw->post_attn_norm_dev[l],
                    dim, c->rms_norm_eps, gpu_dev);
                res_pending = 0;
            } else {
                picolm_gpu_rmsnorm_dev(pipe_ffn_norm, pipe_x,
                    (float *)gw->post_attn_norm_dev[l],
                    dim, c->rms_norm_eps, gpu_dev);
            }

            /* DEBUG: dump FFN LayerNorm output for layer 0 */
            if (getenv("PICOLM_DBG_LAYER") && l < gpu_dbg_n && pos <= 3) {
                picolm_gpu_sync(gpu_dev);
                float dmp[8];
                picolm_gpu_memcpy(dmp, pipe_ffn_norm, 32, -1, gpu_dev);
                fprintf(stderr, "[LNDBG] GPU decode l=%d FFN_LN[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                        l, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
            }

            int moe_l = c->has_moe && lw->ffn_gate_exps;
            int swiglu_down = 0;   /* SiLU-mul left for the down projection's quantiser */
            if (moe_l) {
                if (!gpu_moe_decode(m, lw, gl, pipe_xb, pipe_ffn_norm, gpu_dev) &&
                    !gpu_pipeline_moe_ffn(m, lw, pipe_xb, pipe_ffn_norm, 1, 0, gpu_dev)) {
                    fprintf(stderr, "FATAL: MoE FFN failed for layer %d, pos %d.\n", l, pos);
                    abort();
                }
            } else if (gl->ffn_gate) {
                /* L+M. Gate and up on pipe_ffn_norm (K-quants: one quantize). */
                if (!picolm_gpu_matmul_dev_gu((picolm_gpu_tensor_t *)gl->ffn_gate,
                        (picolm_gpu_tensor_t *)gl->ffn_up, pipe_gate, pipe_up,
                        pipe_ffn_norm, 1, gpu_dev, 0, 0)) {
                    picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->ffn_gate,
                                           pipe_gate, pipe_ffn_norm, 1, gpu_dev, 0, 0);
                    picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->ffn_up,
                                           pipe_up, pipe_ffn_norm, 1, gpu_dev, 0, 0);
                }

                /* N. SiLU-mul / GELU-mul */
                if (c->is_gpt2 || c->is_gemma3n) {
                    picolm_gpu_gelu_mul_dev(pipe_gate, pipe_up, n_ffn, gpu_dev);
                } else {
                    swiglu_down = 1;
                }
            } else {
                /* GPT-2 style: gate = GELU(ffn_up @ norm + bias), no separate gate */
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->ffn_up,
                                       pipe_gate, pipe_ffn_norm, 1, gpu_dev, 0, 0);
                /* GPT-2 FFN up bias (decode) */
                if (gw->ffn_up_bias_dev[l]) {
                    picolm_gpu_residual_add(pipe_gate, pipe_gate,
                                            (float *)gw->ffn_up_bias_dev[l], 1, n_ffn, 0, gpu_dev);
                }
                /* DEBUG: dump FFN up output (pre-GELU) for layer 0 */
                if (getenv("PICOLM_DBG_LAYER") && l < gpu_dbg_n && pos <= 3) {
                    picolm_gpu_sync(gpu_dev);
                    float dmp[8];
                    picolm_gpu_memcpy(dmp, pipe_gate, 32, -1, gpu_dev);
                    fprintf(stderr, "[LNDBG] GPU decode l=%d FFN_up_pre_gelu[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                            l, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
                }
                picolm_gpu_gelu_dev(pipe_gate, n_ffn, gpu_dev);
            }

            /* O. Down: pipe_xb = ffn_down @ pipe_gate */
            if (swiglu_down) picolm_gpu_matmul_dev_swiglu((picolm_gpu_tensor_t *)gl->ffn_down,
                                   pipe_xb, pipe_gate, pipe_up, 1, gpu_dev);
            else if (!moe_l) picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->ffn_down,
                                   pipe_xb, pipe_gate, 1, gpu_dev, q_pipeline_dim, 0);
            /* GPT-2 FFN down bias (decode) */
            if (gw->ffn_down_bias_dev[l]) {
                picolm_gpu_residual_add(pipe_xb, pipe_xb,
                                        (float *)gw->ffn_down_bias_dev[l], 1, dim, 0, gpu_dev);
            }

            /* DEBUG: dump FFN output for layer 0 */
            if (getenv("PICOLM_DBG_LAYER") && l < gpu_dbg_n && pos <= 3) {
                picolm_gpu_sync(gpu_dev);
                float dmp[8];
                picolm_gpu_memcpy(dmp, pipe_xb, 32, -1, gpu_dev);
                fprintf(stderr, "[LNDBG] GPU decode l=%d FFN_out[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                        l, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
            }

            /* P. Residual add: pipe_x += pipe_xb, deferred into the next norm.
             * Muse-Glimmer: post_ffw_norm (eps 1e-8) first, staged through
             * pipe_ffn_norm (dead since gate/up consumed it), flushed
             * explicitly as in the attn_post_norm step above. */
            if (c->is_muse_glimmer) {
                picolm_gpu_rmsnorm_dev(pipe_ffn_norm, pipe_xb,
                        (float *)gw->post_ffw_norm_dev[l], dim, 1e-8f, gpu_dev);
                picolm_gpu_residual_add(pipe_x, pipe_x, pipe_ffn_norm, 1, dim, dim, gpu_dev);
                res_pending = 0;
            } else {
                res_pending = 1;
            }
        } /* end if (!did_cpu_ssm) */

#ifdef PICOLM_VIZ
        /* Residual stream after this layer, for the VNC visualization.
         * pipe_x lives in VRAM, so this is a D2H of one row -- hence the
         * viz_active() guard: when nobody is attached we spend nothing.
         *
         * picolm_gpu_sync() is REQUIRED, not just belt-and-braces: the layer
         * kernels run on ctx->stream, which is created with gpuStreamNonBlocking,
         * while picolm_gpu_memcpy(dir<0) uses the synchronous gpuMemcpy on the
         * DEFAULT stream. Those two have no ordering relationship at all, so
         * without the sync the copy raced the kernels and read partially
         * written / previous-layer residuals -- the "funky" GPU-only display.
         * The cost is one device sync per layer per ubatch, paid whenever
         * --viz is active (viz_active() tracks viz_init(), not viewer count,
         * so that a client attaching later still sees the recent history).
         * A prefill with --viz is therefore slower than one without; if that
         * ever matters, add a viewer-count check to viz_active(). */
        if (viz_active()) {
            RES_FLUSH();
            float *viz_row = picolm_gpu_staging_host(gpu_dev, (size_t)dim * sizeof(float));
            picolm_gpu_sync(gpu_dev);
            if (viz_row && picolm_gpu_memcpy(viz_row, pipe_x, (size_t)dim * sizeof(float), -1, gpu_dev))
                viz_push_row(l, pos, viz_row, dim);
        }
#endif
    }

    /* NOTE: no sync here. The layer loop's work is attributed below, at the
     * D2H that already has to wait for it -- inserting a gpuDeviceSynchronize
     * at this point split the pipeline in two and cost ~9% of decode speed
     * while measuring nothing extra. */

    /* 2b. HYBRID SPLIT: hand the residual to the CPU for layers
     * [n_gpu_layers, n_layers). One D2H of `dim` floats (20 KB at 5120) and a
     * single model_forward_range() call that skips the embedding (the residual
     * is already in s->x) and returns the residual unnormalised. The CPU run
     * derives its own KV ordinal from the layer index, so the two backends
     * never share a row.
     *
     * This is the ONLY transfer in the split: each backend keeps the KV of the
     * layers it runs, the way llama.cpp shards the cache per layer onto that
     * layer's buffer. */
    if (n_gpu_layers < n_active_layers) {
        /* Close the recorded batch BEFORE reading the residual back. This is
         * the same call the full-offload path makes ahead of its logits
         * matmul: on Vulkan it ends + submits + fence-waits the command
         * buffer (without it the dispatches are never submitted and the
         * backend stays stuck "in batch", so the next token's
         * batch_begin() is a no-op); on CUDA/HIP it is the stream sync that
         * orders the kernels before the default-stream D2H below. */
        RES_FLUSH();
        picolm_gpu_batch_end(gpu_dev);
        picolm_gpu_memcpy(s->x, pipe_x, (size_t)dim * sizeof(float), -1, gpu_dev);
        /* --benchmark-live: the GPU layers' lines, same even-share split of the
         * measured GPU range as the full-offload path below (the D2H above has
         * completed the work).  The CPU tail (model_forward_range) emits its
         * own per-layer lines through the BENCH_LAYER hooks.  Without this the
         * hybrid split (-ngl N < n_layers) printed the CPU layers only and the
         * GPU range was invisible. */
        {
            const double _gt = ssm_now_ms() - _gpu_layer_t0;
            const double _per = n_gpu_layers > 0 ? _gt / (double)n_gpu_layers : 0.0;
            for (int _bl = 0; _bl < n_gpu_layers; _bl++)
                _gpu_bench_emit(_bl, 0, _per, 0, 0);
        }
        model_forward_range(m, token, pos, n_gpu_layers,
                            c->n_layers - c->n_mtp_layers, 0, 0);
        /* Residual is in s->x; the tail's final norm + projection are the
         * caller's job, so jump straight to them. */
        goto hybrid_tail_output;
    }

    /* 3. Output projection on GPU: pipe_logits = output_weights @ pipe_x
     * Keep the matmul on device to avoid the D2H+H2D round-trip of the
     * hidden state. Only the final logits (vocab_size floats) need to
     * come back to host for sampling. */
    extern int picolm_gpu_matmul_logits(picolm_gpu_tensor_t *t,
                                         float *logits_dev, const float *x_dev,
                                         int device);
    /* Final RMSNorm/LayerNorm. Normalise into pipe_xb, NOT in place: the Vulkan
     * rmsnorm shader has every thread read all of x[] for the sum of squares
     * and then write y[i], with no barrier between the phases, so out == x is a
     * data race (the decode logits came out scaled by ~1.5 on llvmpipe while the
     * per-layer, out-of-place norms were fine). pipe_xb is free here. */
    if (gw->output_norm_bias_dev && c->is_gpt2) {
        RES_FLUSH();
        picolm_gpu_layernorm_dev(pipe_xb, pipe_x,
            (float *)gw->output_norm_dev, (float *)gw->output_norm_bias_dev,
            dim, c->rms_norm_eps, gpu_dev);
    } else if (res_pending) {   /* the last layer's residual add, fused */
        picolm_gpu_add_rmsnorm_dev(pipe_xb, pipe_x, pipe_xb,
                                   (float *)gw->output_norm_dev,
                                   dim, c->rms_norm_eps, gpu_dev);
        res_pending = 0;
    } else {
        picolm_gpu_rmsnorm_dev(pipe_xb, pipe_x,
                                (float *)gw->output_norm_dev,
                                dim, c->rms_norm_eps, gpu_dev);
    }
#undef RES_FLUSH

    /* End batched recording for layer dispatches + RMSNorm */
    picolm_gpu_batch_end(gpu_dev);

    /* Logits matmul OUTSIDE batch: ensures D2H visibility on KAVERI */
    float *pipe_logits = picolm_gpu_pipe_logits(gpu_dev);
    int logits_ok = 0;
    if (pipe_logits) {
        logits_ok = picolm_gpu_matmul_logits((picolm_gpu_tensor_t *)gw->output,
                                                  pipe_logits, pipe_xb, gpu_dev);
    }

    if (logits_ok) {
        /* D2H only the logits */
        size_t logits_bytes = (size_t)c->vocab_size * sizeof(float);
        extern int picolm_gpu_logits_d2h_mapped(float *dst, size_t bytes, int device);
        if (!picolm_gpu_logits_d2h_mapped(s->logits, logits_bytes, gpu_dev)) {
            picolm_gpu_memcpy(s->logits, pipe_logits, logits_bytes, -1, gpu_dev);
        }
    } else {
        /* Fallback: D2H hidden, CPU matmul */
        picolm_gpu_memcpy(s->x, pipe_xb, dim * sizeof(float), -1, gpu_dev);
        tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
        tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gw->output, gpu_dev);
        matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
        tensor_set_repacked(NULL);
        tensor_set_gpu_tensor(NULL, 0);
    }

    /* Attribute the layer loop now that its work has certainly completed
     * (both branches above forced a D2H, so no extra sync is needed). */
    {
        double _total = ssm_now_ms() - _gpu_layer_t0;
        double _per_layer = (c->n_layers > 0) ? _total / (double)c->n_layers : 0.0;
        for (int _bl = 0; _bl < c->n_layers; _bl++)
            _gpu_bench_emit(_bl, 0, _per_layer, 0, 0);
    }

    goto decode_done;

hybrid_tail_output:
    /* CPU tail: final norm + output projection on the host, using the same
     * code model_forward() uses so the two paths cannot diverge. */
    if (s->output_norm_b) {
        layernorm(s->x, s->x, s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);
    } else {
        rmsnorm(s->x, s->x, s->output_norm_w, dim, c->rms_norm_eps);
    }
    tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
    tensor_set_gpu_tensor(NULL, 0);   /* host output projection */
    matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    tensor_set_repacked(NULL);

decode_done:
    /* Muse-Glimmer: logit_scale + tanh softcap (both the full-GPU and
     * hybrid-tail paths converge here). */
    if (c->is_muse_glimmer) mg_apply_logits_scale_softcap(c, s->logits);
    if (getenv("PICOLM_DBG_LOGITS")) {
        int top_idx[20] = {0};
        float top_val[20] = {0};
        for (int j = 0; j < 20; j++) top_val[j] = -1e30f;
        model_config_t *c2 = &m->config;
        for (int i = 0; i < c2->vocab_size; i++) {
            for (int j = 0; j < 20; j++) {
                if (s->logits[i] > top_val[j]) {
                    for (int k = 19; k > j; k--) {
                        top_val[k] = top_val[k-1];
                        top_idx[k] = top_idx[k-1];
                    }
                    top_val[j] = s->logits[i];
                    top_idx[j] = i;
                    break;
                }
            }
        }
        if (pos <= 20) {
            fprintf(stderr, "[GPU DECODE LOGITS token=%d pos=%d] top10: ", token, pos);
            for (int j = 0; j < 10; j++) fprintf(stderr, "%d(%f) ", top_idx[j], top_val[j]);
            fprintf(stderr, "\n");
        }
    }

    {
        static int dec_tmr = -1;
        if (dec_tmr < 0) dec_tmr = getenv("PICOLM_DEC_TMR") ? 1 : 0;
        if (dec_tmr) {
            static double acc = 0.0; static long n = 0;
            acc += ssm_now_ms() - _dec_t0; n++;
            if ((n % 10) == 0)
                fprintf(stderr, "[DECTMR] %ld tokens, %.2f ms/token end-to-end in model_forward_gpu\n",
                        n, acc / (double)n);
        }
    }
    return s->logits;
}


/* Process one ubatch through all layers.
 * The ubatch's token embeddings are already loaded into bx.
 * start_pos is the global position of the first token in this ubatch.
 * n_ubatch is the number of tokens in this ubatch.
 * Returns 0 on success, -1 on failure. */
/* ---- weight streaming (prefill of non-resident layers) -------------------------
 * Layers [n_gpu_layers, n_trunk) have no resident GPU weights. For a streamed
 * prefill their tensors are copied into rotating slots just before the layer runs
 * and the layer body runs UNCHANGED against gw->layers[l], which temporarily holds
 * non-owning slot views. The views are dead the moment their slot is refilled, so
 * they must never outlive the ubatch: stream_clear_handles() restores the NULLs the
 * CPU paths rely on (they treat a NULL handle as "run this on the CPU"). */
static void stream_clear_handles(model_t *m) {
    gpu_weights_t *gw = &m->gpu;
    if (!gw->stream_active) return;
    int n_trunk = m->config.n_layers - m->config.n_mtp_layers;
    for (int l = gw->n_gpu_layers; l < n_trunk; l++) {
        memset(&gw->layers[l], 0, sizeof(gw->layers[l]));
        gw->ssm_alpha_dev[l] = NULL;
        gw->ssm_beta_dev[l] = NULL;
    }
}

static int stream_acquire_layer(model_t *m, int l, int slot) {
    gpu_weights_t *gw = &m->gpu;
    int dev = gw->device;
    memset(&gw->layers[l], 0, sizeof(gw->layers[l]));
    if (!picolm_gpu_stream_begin(slot, dev)) {
        fprintf(stderr, "ERROR: weight streaming: cannot bind slot %d for layer %d\n", slot, l);
        return 0;
    }
    int att = 0, up = 0;
    model_gpu_upload_layer(m, l, &gw->layers[l], dev, &att, &up);
    int fit = picolm_gpu_stream_end(slot, dev);
    if (!fit || up != att) {
        fprintf(stderr, "ERROR: weight streaming: layer %d %s (%d/%d tensors)\n", l,
                fit ? "failed to upload" : "does not fit its slot", up, att);
        memset(&gw->layers[l], 0, sizeof(gw->layers[l]));
        return 0;
    }
    /* The SSM kernels read raw device pointers bridged out of the tensor handles. */
    if (m->config.has_ssm && !m->weights.layers[l].is_attn_layer) {
        gpu_layer_weights_t *gl = &gw->layers[l];
        if (gl->ssm_alpha)
            gw->ssm_alpha_dev[l] = (void *)picolm_gpu_tensor_weights((picolm_gpu_tensor_t *)gl->ssm_alpha);
        if (gl->ssm_beta)
            gw->ssm_beta_dev[l] = (void *)picolm_gpu_tensor_weights((picolm_gpu_tensor_t *)gl->ssm_beta);
    }
    return 1;
}

static int _prefill_gpu_ubatch(model_t *m, run_state_t *s, gpu_weights_t *gw,
    const int *tokens_for_tail,
    int gpu_dev, int dim, int n_ffn, int n_heads, int n_kv_heads, int head_dim,
    int seq_len, int rope_dim, int rope_half,
    int q_dim, int kv_dim, int q_full_dim, int xb_stride,
    float *bx, float *bxb, float *bq, float *bk, float *bv,
    float *battn_out, float *bffn_norm, float *bgate, float *bup,
    int n_ubatch, int start_pos, volatile int *interrupt) {
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    gpu_layer_weights_t *gl;

    /* NaN guard macro for debugging */
#if 1
    #define _PFX_NAN_CHECK(_buf, _label) \
        do { if (_SSM_DBG) { \
            float _chk[4]; picolm_gpu_sync(gpu_dev); \
            picolm_gpu_memcpy(_chk, _buf + (size_t)(n_ubatch-1) * xb_stride, 16, -1, gpu_dev); \
            if (_chk[0] != _chk[0]) fprintf(stderr, "[NAN] %s at layer %d\n", _label, l); \
        } } while(0)
#else
    #define _PFX_NAN_CHECK(_buf, _label) ((void)0)
#endif

    /* Track attention layer ordinal */
    int attn_ord = 0;

    /* Phase 1 refactor: single command buffer for the entire layer loop */
    extern int picolm_gpu_batch_begin(int device);
    extern int picolm_gpu_batch_end(int device);
    extern void picolm_gpu_ts_write(const char *label);
    // Without push descriptors (WDDM), flush every 8 layers to balance TDR risk vs overhead
    int batch_flush_interval = picolm_gpu_has_push_descriptors() ? c->n_layers : 8;
    picolm_gpu_batch_begin(gpu_dev);
    /* GPU range only (PICOLM_NGL hybrid split); the tail runs on the CPU
     * inside model_forward_prefill_gpu's caller. Full offload => unchanged. */
    /* The trailing MTP (nextn) blocks are not part of the forward pass: the CPU
     * runs n_layers - n_mtp_layers, and running them here pushed the residual
     * through Qwen3.6's blk.N MTP block before the final norm. */
    const int n_active_layers = c->n_layers - c->n_mtp_layers;
    int n_gpu_layers = gw->n_gpu_layers;
    if (n_gpu_layers < 0 || n_gpu_layers > n_active_layers) n_gpu_layers = n_active_layers;
    /* Weight streaming: the layers past the resident range also run on the GPU. */
    int streaming = gw->stream_active && n_gpu_layers < n_active_layers;
    int n_run = streaming ? n_active_layers : n_gpu_layers;
    int n_slots = gw->stream_slots > 0 ? gw->stream_slots : 1;
    stream_clear_handles(m);   /* anything left over from an abandoned ubatch is dead */
    if (streaming && !stream_acquire_layer(m, n_gpu_layers, 0)) {
        stream_clear_handles(m);
        return -1;
    }
    for (int il = 0; il < n_run; il++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(il);
#else
        int l = il;
#endif
        if (l > 0 && (l % batch_flush_interval) == 0) {
            picolm_gpu_batch_end(gpu_dev);
            picolm_gpu_batch_begin(gpu_dev);
        }
        if (interrupt && *interrupt) { stream_clear_handles(m); return -1; }
        if (streaming) {
            /* Layer il-1's compute has been fully issued: its slot may be recycled.
             * Layer il's weights were acquired one iteration ago (or before the loop
             * for the first streamed layer), so while the GPU works on layer il the
             * copy of layer il+1 is already in flight on backends that can overlap. */
            if (il > n_gpu_layers)
                picolm_gpu_stream_release((il - 1 - n_gpu_layers) % n_slots, gpu_dev);
            if (il >= n_gpu_layers) {
                picolm_gpu_stream_wait((il - n_gpu_layers) % n_slots, gpu_dev);
                if (il + 1 < n_run &&
                    !stream_acquire_layer(m, il + 1, (il + 1 - n_gpu_layers) % n_slots)) {
                    stream_clear_handles(m);
                    return -1;
                }
            }
        }

        { char _ts_label[64]; snprintf(_ts_label, 64, "LAYER_%d_START", l); picolm_gpu_ts_write(_ts_label); }
        picolm_gpu_set_dbg_layer(l);

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            /* Pass through: bx unchanged */
            continue;
        }
#endif

        double _ph0 = 0;
        layer_weights_t *lw = &w->layers[l];
        gl = &gw->layers[l];

        { static int pw3 = -1;
          if (pw3 < 0) { const char *e = getenv("PICOLM_PREFILL_WALL"); pw3 = (e && atoi(e) >= 2) ? 1 : 0; }
          if (pw3) _ph0 = ssm_now_ms(); }
        if (c->has_ssm && !lw->is_attn_layer) {
            if (ssm_prefill_layer_gpu(m, s, bx, bxb, bq, battn_out, bffn_norm, bgate, bup, lw, l, n_ubatch, start_pos, gpu_dev)) {
                /* GPU-native SSM succeeded */
            } else {
                static int w2 = 0;
                if (!w2) { fprintf(stderr, "WARN: SSM prefill GPU->hybrid CPU\n"); w2 = 1; }
                size_t batch_bytes = (size_t)n_ubatch * dim * sizeof(float);
                picolm_gpu_sync(gpu_dev);
                for (int _ci = 0; _ci < n_ubatch; _ci++) {
                    picolm_gpu_memcpy(s->x + (size_t)_ci * dim,
                        bx + (size_t)_ci * xb_stride, dim * sizeof(float), -1, gpu_dev);
                }
                { int xb2s=dim;if(c->ssm_d_inner>dim)xb2s=c->ssm_d_inner;
                  int fs=n_ffn,md=c->n_heads*2*c->head_dim;if(dim>md)md=dim;
                  int kd=c->n_kv_heads*c->head_dim,qf=c->n_heads*2*c->head_dim;
                  size_t sz=(size_t)n_ubatch*(dim+md+xb2s+qf+2*kd+2*fs);
                  float *buf=(float*)malloc(sz*sizeof(float));
                  if(!buf)return -1;
                  float *p2=buf;float *xb=p2;p2+=n_ubatch*dim;float *xbb=p2;p2+=n_ubatch*md;
                  float *xb2=p2;p2+=n_ubatch*xb2s;float *qb=p2;p2+=n_ubatch*qf;(void)qb;
                  float *kb=p2;p2+=n_ubatch*kd;(void)kb;float *vb=p2;p2+=n_ubatch*kd;(void)vb;
                  float *hb=p2;p2+=n_ubatch*fs;float *hb2=p2;p2+=n_ubatch*fs;
                  memcpy(xb,s->x,batch_bytes);
                  /* Pass NULL for gpu_lw to prevent CPU ssm_prefill_layer from dispatching GPU kernels.
                   * The GPU layer weights (gpu_layer_weights_t) contain device pointers that would cause
                   * tensor_set_gpu_tensor() to set the global gpu_tensor, making matmul_batch dispatch
                   * to GPU with stale dimensions from the previous attention layer. */
                  ssm_prefill_layer(m,s,xb,xbb,xb2,hb,hb2,lw,l,n_ubatch,start_pos,xb2s,NULL);
                  memcpy(s->x,xb,batch_bytes);
                  for(int _bi=0;_bi<n_ubatch;_bi++){
                      picolm_gpu_memcpy(bx+(size_t)_bi*xb_stride,s->x+(size_t)_bi*dim,dim*sizeof(float),1,gpu_dev);}
                  /* Sync SSM state from CPU to GPU for this layer (CPU fallback
                   * updated host ssm_state/conv_state, GPU decode needs it) */
                  { int cd = 2*c->ssm_d_state*c->ssm_n_group+c->ssm_d_inner;
                    int sd = c->ssm_dt_rank*c->ssm_d_state*c->ssm_d_state;
                    if(gw->ssm_state_dev[l] && s->ssm_state[l])
                        picolm_gpu_memcpy(gw->ssm_state_dev[l], s->ssm_state[l], sd*sizeof(float), 1, gpu_dev);
                    if(gw->ssm_conv_state_dev[l] && s->ssm_conv_state[l])
                        picolm_gpu_memcpy(gw->ssm_conv_state_dev[l], s->ssm_conv_state[l], (c->ssm_d_conv-1)*cd*sizeof(float), 1, gpu_dev);
                  }
                  free(buf);
                }
            }
            if(_SSM_DBG){
                picolm_gpu_sync(gpu_dev);
                float lt8[8];picolm_gpu_memcpy(lt8,bx+(size_t)(n_ubatch-1)*xb_stride,32,-1,gpu_dev);
                fprintf(stderr,"[DBG GPU l=%d] bx_last[:4]={%.6f,%.6f,%.6f,%.6f}\n",l,lt8[0],lt8[1],lt8[2],lt8[3]);}
            /* SSM layers have NO FFN block below, so they return here. The VNC
             * visualization push is at the bottom of this loop, past this
             * `continue`, which is why an SSM hybrid model (Qwen3.5/3.6: 48 SSM
             * + 16 attention layers) used to show ONLY every 4th layer during
             * GPU prefill -- the CPU prefill path pushes before its own
             * SSM `continue` (model_core.c, has_ssm branch), so the two
             * backends disagreed. Push here as well, then continue. */
#ifdef PICOLM_VIZ
            if (viz_active()) {
                size_t row_bytes = (size_t)dim * sizeof(float);
                float *viz_buf = (float *)malloc((size_t)n_ubatch * row_bytes);
                if (viz_buf) {
                    /* See the decode-path push for why the sync is required. */
                    picolm_gpu_sync(gpu_dev);
                    for (int _vi = 0; _vi < n_ubatch; _vi++) {
                        picolm_gpu_memcpy(viz_buf + (size_t)_vi * dim,
                                          bx + (size_t)_vi * xb_stride,
                                          row_bytes, -1, gpu_dev);
                    }
                    viz_push_batch(l, start_pos, viz_buf, n_ubatch, dim);
                    free(viz_buf);
                }
            }
#endif
            { static int pw3 = -1;
              if (pw3 < 0) { const char *e = getenv("PICOLM_PREFILL_WALL"); pw3 = (e && atoi(e) >= 2) ? 1 : 0; }
              /* Report PER UBATCH. The old version accumulated into function-scope
               * statics that were never reset and printed only on the exact
               * condition `n == 48`, so every ubatch after the first produced no
               * line at all: the 10-token tail of a chunked prefill was invisible,
               * which is how it stayed un-diagnosed while costing 2x the full
               * 306-token batch. Now: reset whenever start_pos changes, and report
               * the running total on every SSM layer so a single layer that
               * suddenly costs 40 ms is visible instead of averaged away. */
              if (pw3) {
                  static double acc = 0; static long n = 0; static int last_sp = -1;
                  if (start_pos != last_sp) { acc = 0; n = 0; last_sp = start_pos; }
                  acc += ssm_now_ms() - _ph0; n++;
                  if (n == 1 || (n % 8) == 0 || n == 48)
                      fprintf(stderr, "[PWALL2] ubatch@%d n=%d ssm[%ld]: %.1f ms total (%.2f ms/layer)\n",
                              start_pos, n_ubatch, n, acc, acc / n);
              } }
            continue;
        }

        int attn_out_stride = n_heads * head_dim;
        int attn_ffn_stride = n_ffn;
        /* PICOLM_PREFILL_WALL=2: accumulate HOST wall time in three slices of
         * the layer body. GPU_PROF only sees the stream; this sees the host. */

        /* Diagnostic: dump input to first attention layer */

        if (_SSM_DBG) {
            float _chk[4]; picolm_gpu_sync(gpu_dev);
            picolm_gpu_memcpy(_chk, bx + (size_t)(n_ubatch-1)*xb_stride, 16, -1, gpu_dev);
            int _nan=0; for(int _i=0;_i<4;_i++) {
#ifdef _WIN32
                if(_chk[_i] != _chk[_i]) _nan++;
#else
                if(isnanf(_chk[_i])) _nan++;
#endif
            }
            if (_nan > 0) fprintf(stderr, "!!! NaN in bx input to layer %d\n", l);
        }
        /* Phase 7: try fused RMSNorm + QKV (eliminates bxb buffer for QKV).
         * Only for non-SSM models with Q8_0 attention weights. */
        extern int picolm_gpu_rmsnorm_matmul_dev_qkv(picolm_gpu_tensor_t *tq, picolm_gpu_tensor_t *tk, picolm_gpu_tensor_t *tv,
                                                      float *bq, float *bk, float *bv,
                                                      const float *bx, const float *rmsnorm_w,
                                                      int dim, float eps, int S, int xb_stride,
                                                      int device, int y_stride_q, int y_stride_kv);

        /* Muse-Glimmer needs bxb (the attn-normed input) for the
         * attention gate, so it must not take the fused Phase-7 path. */
        if (!c->has_ssm && !getenv("PICOLM_NO_PHASE7") && !c->is_muse_glimmer) {
            if (!picolm_gpu_rmsnorm_matmul_dev_qkv(
                    (picolm_gpu_tensor_t *)gl->attn_q,
                    (picolm_gpu_tensor_t *)gl->attn_k,
                    (picolm_gpu_tensor_t *)gl->attn_v,
                    bq, bk, bv,
                    bx, (float *)gw->attn_norm_dev[l],
                    dim, c->rms_norm_eps, n_ubatch, xb_stride,
                    gpu_dev, q_full_dim, n_kv_heads*head_dim)) {
                /* Phase 7 unavailable, fall through to standard path. */
            } else {
                /* Phase 7 succeeded, skip to post-QKV code. */
                goto after_qkv;
            }
        }

        /* Standard path: RMSNorm -> QKV (uses bxb intermediate buffer). */
        if (NULL && l == 0) {
            float _emb[8];
            picolm_gpu_memcpy(_emb, bx, 32, -1, gpu_dev);
            fprintf(stderr, "[L0DBG bx_raw][:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                _emb[0],_emb[1],_emb[2],_emb[3],_emb[4],_emb[5],_emb[6],_emb[7]);
            float _wn[8];
            picolm_gpu_memcpy(_wn, gw->attn_norm_dev[0], 32, -1, gpu_dev);
            fprintf(stderr, "[L0DBG wn_raw][:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                _wn[0],_wn[1],_wn[2],_wn[3],_wn[4],_wn[5],_wn[6],_wn[7]);
        }
        /* GPT-2 uses LayerNorm (with bias), modern models use RMSNorm */
        if (gw->attn_norm_bias_dev[l]) {
            /* LayerNorm path */
            if (getenv("PICOLM_DBG") && l == 0) fprintf(stderr, "[LNDBG] Using LayerNorm path (bias present)\n");
            if (!picolm_gpu_layernorm_batched_dev(bxb, bx,
                    (float *)gw->attn_norm_dev[l], (float *)gw->attn_norm_bias_dev[l],
                    dim, c->rms_norm_eps, n_ubatch, xb_stride, gpu_dev)) {
                return -1; /* LayerNorm unavailable */
            }
        } else {
            /* RMSNorm path */
            picolm_gpu_rmsnorm_batched_dev(bxb, bx,
                                            (float *)gw->attn_norm_dev[l],
                                            dim, c->rms_norm_eps, n_ubatch, xb_stride, gpu_dev);
        }

        /* NaN guard after RMSNorm */
        _PFX_NAN_CHECK(bxb, "post_rmsnorm");

        /* Diagnostic: dump layer-0 intermediates (last token only, for CPU comparison) */
        if (l == 0 && getenv("PICOLM_DBG")) {
            float _t[8]; picolm_gpu_sync(gpu_dev);
            void *bx_last = (void*)((uintptr_t)bx + (size_t)(n_ubatch-1) * (size_t)xb_stride * sizeof(float));
            void *bxb_last = (void*)((uintptr_t)bxb + (size_t)(n_ubatch-1) * (size_t)xb_stride * sizeof(float));
            picolm_gpu_memcpy(_t, bx_last, 32, -1, gpu_dev);
            fprintf(stderr, "[GPUT L0 bx_pre_ln][:4]={%.6f,%.6f,%.6f,%.6f}\n", _t[0],_t[1],_t[2],_t[3]);
            memset(_t, 0, sizeof(_t));
            picolm_gpu_memcpy(_t, bxb_last, 32, -1, gpu_dev);
            fprintf(stderr, "[GPUT L0 bxb_post_ln][:4]={%.6f,%.6f,%.6f,%.6f}\n", _t[0],_t[1],_t[2],_t[3]);
        }

        /* KAVERI/RADV sync removed: the stride fixes (7d2ed82) and barrier
         * narrowing (0591ae7) resolved the root cause. The layer-0 sync was
         * destroying batching and causing corruption on MI50 (wrong output for
         * Q8_0 models). KAVERI multi-ubatch issues are handled by proper
         * barriers in _batch_barrier_buf and fence_xfer waits in batch_end. */

        /* QKV projections */
        if (!c->has_ssm) {
            if (gl->attn_qkv && !gl->attn_q) {
                /* GPT-2: fused QKV weight [3*dim x dim], split on GPU after matmul.
                 * CRITICAL: xb_stride MUST be passed as x_stride (not dim), because
                 * bxb has layout [S][xb_stride] with xb_stride = max(q_full_dim, dim).
                 * For GPT-2: q_full_dim=3*dim=4800, dim=1600, so xb_stride=4800.
                 * If dim were passed instead, token 1+ would read wrong data.
                 * y_stride = 3*dim matches bq's interleaved [Q,K,V] layout. */
                static int gpt2_qkv_init=1; if(gpt2_qkv_init){gpt2_qkv_init=0;
                    fprintf(stderr,"INFO: GPT-2 fused QKV path (S=%d)\n",n_ubatch);}
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_qkv,
                    bq, bxb, n_ubatch, gpu_dev, 3*dim, xb_stride);
                if (NULL && l == 0) {
                    float _dq[8]; picolm_gpu_sync(gpu_dev);
                    picolm_gpu_memcpy(_dq, bq, 32, -1, gpu_dev);
                    fprintf(stderr, "[L0DBG bq8][:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                        _dq[0],_dq[1],_dq[2],_dq[3],_dq[4],_dq[5],_dq[6],_dq[7]);
                }
                /* bq=[S][3*dim] interleaved: [Q0,K0,V0, Q1,K1,V1, ...]
                 * SPLIT INTO COMPACT Q/K/V via per-row D2D copies.
                 *
                 * CRITICAL: Each row is copied separately because the matmul
                 * produces [Q0,K0,V0, Q1,K1,V1, ...] layout, not [Q0,Q1,...,K0,K1,...].
                 * A single block copy would produce garbage K/V.
                 *
                 * CRITICAL: Q must be compacted to stride=dim (bffn_norm) because
                 * the attention kernel expects compact Q. Leaving it in bq at
                 * stride=3*dim causes the kernel to read wrong data.
                 *
                 * Vulkan: D2D copy requires COMPUTE_SHADER->TRANSFER barrier
                 * (handled in backend_vulkan.c picolm_gpu_memcpy_async).
                 * Without this barrier, the copy may execute before matmul completes. */
                { size_t row_bytes = (size_t)dim * sizeof(float);
                  for (int _ri = 0; _ri < n_ubatch; _ri++) {
                      float *row = (float *)bq + _ri * 3 * dim;
                      if (!picolm_gpu_memcpy_async(bffn_norm + _ri * dim, row, row_bytes, 0, gpu_dev)) {
                          fprintf(stderr, "ERROR: GPT-2 fused QKV Q-split D2D copy failed at row %d\n", _ri);
                          return -1;
                      }
                      if (!picolm_gpu_memcpy_async(bk + _ri * dim, row + dim, row_bytes, 0, gpu_dev)) {
                          fprintf(stderr, "ERROR: GPT-2 fused QKV K-split D2D copy failed at row %d\n", _ri);
                          return -1;
                      }
                      if (!picolm_gpu_memcpy_async(bv + _ri * dim, row + 2 * dim, row_bytes, 0, gpu_dev)) {
                          fprintf(stderr, "ERROR: GPT-2 fused QKV V-split D2D copy failed at row %d\n", _ri);
                          return -1;
                      }
                  }
                }
                if (gw->attn_qkv_bias_dev[l]) {
                    float *bq_bias = (float *)gw->attn_qkv_bias_dev[l];
                    float *bk_bias = bq_bias + dim;
                    float *bv_bias = bq_bias + 2*dim;
                    for (int bi = 0; bi < n_ubatch; bi++) {
                        picolm_gpu_residual_add(bffn_norm + bi*dim, bffn_norm + bi*dim, bq_bias, 1, dim, 0, gpu_dev);
                        picolm_gpu_residual_add(bk + bi*(n_kv_heads*head_dim), bk + bi*(n_kv_heads*head_dim), bk_bias, 1, n_kv_heads*head_dim, 0, gpu_dev);
                        picolm_gpu_residual_add(bv + bi*(n_kv_heads*head_dim), bv + bi*(n_kv_heads*head_dim), bv_bias, 1, n_kv_heads*head_dim, 0, gpu_dev);
                    }
                }
            } else if (!picolm_gpu_matmul_dev_qkv(
                    (picolm_gpu_tensor_t *)gl->attn_q,
                    (picolm_gpu_tensor_t *)gl->attn_k,
                    (picolm_gpu_tensor_t *)gl->attn_v,
                    bq, bk, bv,
                    bxb, n_ubatch, gpu_dev,
                    q_full_dim, n_kv_heads*head_dim, xb_stride)) {
                static int qkv_fb=1; if(qkv_fb){qkv_fb=0; fprintf(stderr,"INFO: QKV matmul fallback (S=%d)\n",n_ubatch);}
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_q,
                    bq, bxb, n_ubatch, gpu_dev, q_full_dim, xb_stride);
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_k,
                    bk, bxb, n_ubatch, gpu_dev, n_kv_heads*head_dim, xb_stride);
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_v,
                    bv, bxb, n_ubatch, gpu_dev, n_kv_heads*head_dim, xb_stride);
            }
        } else {
            picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_q,
                bq, bxb, n_ubatch, gpu_dev, q_full_dim, xb_stride);
            {
                size_t qg_bytes = (size_t)n_ubatch * n_heads * 2 * head_dim * sizeof(float);
                picolm_gpu_memcpy_async(battn_out, bq, qg_bytes, 0, gpu_dev);
                picolm_gpu_qg_deinterleave_batched_dev(battn_out, bq, bgate,
                    n_heads, head_dim, n_ubatch, gpu_dev);
            }
            if (!picolm_gpu_matmul_dev_gu(
                    (picolm_gpu_tensor_t *)gl->attn_k,
                    (picolm_gpu_tensor_t *)gl->attn_v,
                    bk, bv,
                    bxb, n_ubatch, gpu_dev,
                    n_kv_heads*head_dim, xb_stride)) {
                static int kv_fb=1; if(kv_fb){kv_fb=0; fprintf(stderr,"INFO: KV matmul fallback (S=%d)\n",n_ubatch);}
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_k,
                    bk, bxb, n_ubatch, gpu_dev, n_kv_heads*head_dim, xb_stride);
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_v,
                    bv, bxb, n_ubatch, gpu_dev, n_kv_heads*head_dim, xb_stride);
            }
        }
        /* Debug: dump Q, K, V first 4 elements for layer 0 */
        if (NULL && l == 0) {
            float _t[4] = {0}; picolm_gpu_sync(gpu_dev);
            int rc = picolm_gpu_memcpy(_t, bq, 16, -1, gpu_dev);
            fprintf(stderr, "[L0DBG bq][:4]={%.6f,%.6f,%.6f,%.6f} ptr=%p rc=%d\n", _t[0],_t[1],_t[2],_t[3], (void*)bq, rc);
        }
        { char _ts_label[64]; snprintf(_ts_label, 64, "LAYER_%d_POSTQKV", l); picolm_gpu_ts_write(_ts_label); }
after_qkv:
        /* glm4moe: Q/K/V biases (bq rows q_full_dim apart, bk/bv kv_dim) */
        if (gw->attn_q_bias_dev[l]) {
            picolm_gpu_bias_add_rows(bq, (const float *)gw->attn_q_bias_dev[l], n_ubatch, n_heads * head_dim, q_full_dim, gpu_dev);
            if (gw->attn_k_bias_dev[l])
                picolm_gpu_bias_add_rows(bk, (const float *)gw->attn_k_bias_dev[l], n_ubatch, n_kv_heads * head_dim, n_kv_heads * head_dim, gpu_dev);
            if (gw->attn_v_bias_dev[l])
                picolm_gpu_bias_add_rows(bv, (const float *)gw->attn_v_bias_dev[l], n_ubatch, n_kv_heads * head_dim, n_kv_heads * head_dim, gpu_dev);
        }
        /* QK-norm */
        if (gw->attn_qk_norm_q_dev[l]) {
            int q_stride = q_dim;
            int kv_stride = kv_dim;
            for (int h = 0; h < n_heads; h++) {
                float *bq_h = bq + h * head_dim;
                picolm_gpu_rmsnorm_batched(bq_h, bq_h,
                                           (float *)gw->attn_qk_norm_q_dev[l],
                                           head_dim, c->rms_norm_eps, n_ubatch, q_stride, gpu_dev);
            }
            for (int h = 0; h < n_kv_heads; h++) {
                float *bk_h = bk + h * head_dim;
                picolm_gpu_rmsnorm_batched(bk_h, bk_h,
                                           (float *)gw->attn_qk_norm_k_dev[l],
                                           head_dim, c->rms_norm_eps, n_ubatch, kv_stride, gpu_dev);
            }
        }

        /* Debug: dump Q AFTER matmul but BEFORE RoPE (layer 0 only) */

        /* RoPE: per-layer SWA/global selection. Same two rules as the decode
         * path above: n_swa_layer[l] decides which table, and the two tables
         * can have different per-position widths (Spark-X2.5 rope_dim_swa).
         * Muse-Glimmer: global layers are NoPE -- skip RoPE there. */
        if (c->is_muse_glimmer && c->n_swa_layer[l] == 0) {
            /* NoPE: leave Q/K unrotated. */
        } else {
            int is_swa = c->n_swa_layer[l] > 0;
            int rope_half_i = is_swa
                ? (c->rope_dim_swa > 0 ? c->rope_dim_swa : rope_dim) / 2
                : rope_half;
            void *rope_cos_tbl = is_swa ? gw->rope_cos_swa_dev : gw->rope_cos_dev;
            void *rope_sin_tbl = is_swa ? gw->rope_sin_swa_dev : gw->rope_sin_dev;
            if (!rope_cos_tbl || !rope_sin_tbl) {
                /* Missing SWA table: return 0 (=success) so the caller falls back
                 * to CPU prefill for the whole prompt, rather than indexing
                 * NULL + pos*rope_half.  The non-zero return convention is
                 * "hard failure" (abort); 0 means "try CPU instead". */
                fprintf(stderr, "WARN: GPU prefill: no %s RoPE table for layer %d, "
                        "falling back to CPU prefill\n", is_swa ? "SWA" : "global", l);
                return 0;
            }
            picolm_gpu_rope_apply_batched(bq, n_heads, head_dim,
                (float *)rope_cos_tbl, (float *)rope_sin_tbl,
                rope_half_i, start_pos, n_ubatch, c->rope_type, gpu_dev);
            picolm_gpu_rope_apply_batched(bk, n_kv_heads, head_dim,
                (float *)rope_cos_tbl, (float *)rope_sin_tbl,
                rope_half_i, start_pos, n_ubatch, c->rope_type, gpu_dev);
        }

        /* KV cache store */
        /* attn_ord already tracks the ordinal from the loop counter above */
        /* -khad / -vhad: rotate each row's K and V on the device before the
         * quantised store, matching the host side. Rows are packed at
         * n_heads*head_dim (x_stride 0), one launch per row inside the
         * helper. If the rotation cannot run, abandon the whole ubatch and
         * let model_forward_prefill_gpu() redo it on the CPU -- continuing
         * would cache unrotated rows while Q gets rotated below. */
        if (s->kv_hadamard_k &&
            !picolm_gpu_hadamard_batched(bk, n_ubatch, n_kv_heads, head_dim,
                                          s->kv_hadamard_size, 0, gpu_dev)) {
            /* TODO: return 0 here means "success" to the caller, which then
             * falls back to CPU prefill.  This is intentional (the Hadamard
             * kernel is optional) but the 0/non-zero convention is inverted
             * for this path.  Clean up in a follow-up. */
            return 0;
        }
        if (s->kv_hadamard_v &&
            !picolm_gpu_hadamard_batched(bv, n_ubatch, n_kv_heads, head_dim,
                                          s->kv_hadamard_size, 0, gpu_dev)) {
            /* TODO: same as above -- return 0 = "try CPU" not "hard error". */
            return 0;
        }

        /* bk/bv are contiguous kv_dim rows from matmul (y_stride_kv = kv_dim),
         * NOT strided at xb_stride. Use non-strided variant on all platforms. */        picolm_gpu_kv_store_dev_batched(1, attn_ord, start_pos, n_ubatch,
                                         bk, n_kv_heads, head_dim, seq_len, gpu_dev);
        picolm_gpu_kv_store_dev_batched(0, attn_ord, start_pos, n_ubatch,
                                         bv, n_kv_heads, head_dim, seq_len, gpu_dev);

        /* Diagnostic: dump Q/K/V for last token, head 0, layer 0 */
        if (l == 0 && getenv("PICOLM_DBG")) {
            float _q[64], _k0[256], _k3[256], _v[256]; picolm_gpu_sync(gpu_dev);
            float *qbuf = (gl->attn_qkv && !gl->attn_q) ? bffn_norm : bq;
            void *q_last = (void*)((uintptr_t)qbuf + (size_t)(n_ubatch-1) * (size_t)dim * sizeof(float));
            void *k_tok0 = bk;
            void *k_tok3 = (void*)((uintptr_t)bk + (size_t)(n_ubatch-1) * (size_t)(n_kv_heads*head_dim) * sizeof(float));
            void *v_tok0 = bv;
            picolm_gpu_memcpy(_q, q_last, 64, -1, gpu_dev);
            picolm_gpu_memcpy(_k0, k_tok0, 256, -1, gpu_dev);
            picolm_gpu_memcpy(_k3, k_tok3, 256, -1, gpu_dev);
            picolm_gpu_memcpy(_v, v_tok0, 256, -1, gpu_dev);
            fprintf(stderr, "[GPUT L0 Q_t3_h0][:4]={%.6f,%.6f,%.6f,%.6f}\n", _q[0],_q[1],_q[2],_q[3]);
            fprintf(stderr, "[GPUT L0 K_t0_h0][:4]={%.6f,%.6f,%.6f,%.6f}\n", _k0[0],_k0[1],_k0[2],_k0[3]);
            fprintf(stderr, "[GPUT L0 K_t3_h0][:4]={%.6f,%.6f,%.6f,%.6f}\n", _k3[0],_k3[1],_k3[2],_k3[3]);
        }
        /* Attention: default to F16 KV cache path (FA2/warpgrp) for all
         * models. SSM-hybrid models can optionally use F32 K/V directly
         * (bypass F16 KV cache round-trip) via PICOLM_F32KV env var to
         * avoid quantization drift during SSM prefill.
         *
         * HIP: F32KV kernel needs ~73-97 KB shared memory for head_dim=256
         * (gfx906/MI50 has 64 KB hard limit, no opt-in). Falls back to
         * standard FP16 KV cache path which has no such constraint. */
        /* For GPT-2 fused QKV, Q was compacted into bffn_norm; for separate
         * QKV, Q is in bq. */
        float *q_buf = (gl->attn_qkv && !gl->attn_q) ? bffn_norm : bq;
        /* -khad: rotate Q to match the rotated K cache (the dot product is
         * invariant under the transform, so both sides just have to agree).
         * q_buf, not bq: for fused-QKV models Q lives in bffn_norm. */
        if (s->kv_hadamard_k &&
            !picolm_gpu_hadamard_batched(q_buf, n_ubatch, n_heads, head_dim,
                                          s->kv_hadamard_size, 0, gpu_dev))
            return 0;
        if (c->has_ssm && getenv("PICOLM_F32KV")) {
#ifndef PICOLM_HIP
            picolm_gpu_attention_prefill_f32kv(battn_out, bq, bk, bv,
                                                start_pos, n_ubatch,
                                                n_heads, n_kv_heads, head_dim,
                                                gpu_dev, c->n_swa_layer[l]);
#else
            picolm_gpu_attention_prefill_dev(battn_out, q_buf,
                                              attn_ord, start_pos, n_ubatch,
                                              n_heads, n_kv_heads, head_dim,
                                              seq_len, gpu_dev, c->n_swa_layer[l]);
#endif
        } else if (c->is_gpt2) {
            /* GPT-2: use F32KV attention to avoid F16 KV cache quantization error.
             * GPT-2 has larger-magnitude KV values than modern models, and the F16
             * KV cache round-trip introduces enough numerical drift to change
             * token selection. F32KV keeps prefill attention in full precision.
             * Override: PICOLM_F16KV=1 forces F16 KV cache path (for testing). */
            if (getenv("PICOLM_F16KV")) {
                picolm_gpu_attention_prefill_dev(battn_out, q_buf,
                                                  attn_ord, start_pos, n_ubatch,
                                                  n_heads, n_kv_heads, head_dim,
                                                  seq_len, gpu_dev, 0 /* GPT-2 has no SWA */);
            } else if (!picolm_gpu_attention_prefill_f32kv(battn_out, q_buf, bk, bv,
                                                start_pos, n_ubatch,
                                                n_heads, n_kv_heads, head_dim,
                                                gpu_dev, 0 /* GPT-2 has no SWA */)) {
                /* Fallback if F32KV unavailable: use F16 KV cache path */
                picolm_gpu_attention_prefill_dev(battn_out, q_buf,
                                                  attn_ord, start_pos, n_ubatch,
                                                  n_heads, n_kv_heads, head_dim,
                                                  seq_len, gpu_dev, 0 /* GPT-2 has no SWA */);
            }
        } else {
            picolm_gpu_attention_prefill_dev(battn_out, q_buf,
                                              attn_ord, start_pos, n_ubatch,
                                              n_heads, n_kv_heads, head_dim,
                                              seq_len, gpu_dev, c->n_swa_layer[l]);
        }
        /* -vhad: rotate the attention output back out of the Hadamard basis
         * before the gate sigmoid and the output projection, in the same
         * place (and the same order relative to the gate) as the CPU path. */
        if (s->kv_hadamard_v &&
            !picolm_gpu_hadamard_batched(battn_out, n_ubatch, n_heads, head_dim,
                                          s->kv_hadamard_size, attn_out_stride, gpu_dev))
            return 0;

        /* Debug: dump attention output for layer 0 */
        if (l == 0 && getenv("ATTNDBG")) {
            float _ao[4]; picolm_gpu_sync(gpu_dev);
            picolm_gpu_memcpy(_ao, battn_out, 16, -1, gpu_dev);
            fprintf(stderr, "[GPU L0 attn_out][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    _ao[0],_ao[1],_ao[2],_ao[3]);
        }
        { char _ts_label[64]; snprintf(_ts_label, 64, "LAYER_%d_POSTATTN", l); picolm_gpu_ts_write(_ts_label); }

        /* SSM gate sigmoid */
        if (c->has_ssm) {
            int q_dim_l = n_heads * head_dim;
            picolm_gpu_sigmoid_mul_batched_dev(battn_out, bgate,
                                                q_dim_l, n_ubatch, gpu_dev);
        }
        /* Muse-Glimmer attention gate: sigmoid(attn_gate_w @ bxb) * battn_out.
         * bxb is still the attn-normed input (attn_output overwrites it
         * below); bgate is free here and holds the gate at q_dim stride. */
        if (c->is_muse_glimmer) {
            picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_gate_w,
                                   bgate, bxb, n_ubatch, gpu_dev, q_dim, xb_stride);
            picolm_gpu_sigmoid_mul_batched_dev(battn_out, bgate, q_dim, n_ubatch, gpu_dev);
        }

        /* Debug: dump battn_out before output projection (last token) */
        if (getenv("PICOLM_DBG") && l == 0) {
            float _ao[4]; picolm_gpu_sync(gpu_dev);
            void *battn_last = (void*)((uintptr_t)battn_out + (size_t)(n_ubatch-1) * (size_t)attn_out_stride * sizeof(float));
            picolm_gpu_memcpy(_ao, battn_last, 16, -1, gpu_dev);
            fprintf(stderr, "[L0DBG battn_out][:4]={%.6f,%.6f,%.6f,%.6f}\n", _ao[0],_ao[1],_ao[2],_ao[3]);
        }
        /* Output projection */
        /* Ignoring this return value hid the GPT-2 bug for a long time: a NULL
         * attn_output handle made picolm_gpu_matmul_dev() decline, bxb kept the
         * previous layer stage's contents, and the model produced fluent-looking
         * garbage instead of an error. Fail loudly instead -- the caller already
         * treats a non-zero return as "fall back to the CPU". */
        if (!picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->attn_output,
                                   bxb, battn_out, n_ubatch, gpu_dev, xb_stride, attn_out_stride)) {
            fprintf(stderr, "ERROR: GPU attn_output projection declined at layer %d "
                    "(S=%d I=%d O=%d) -- falling back to CPU\n",
                    l, n_ubatch, q_dim, dim);
            return -1;
        }
        /* GPT-2 attn output bias */
        if (gw->attn_output_bias_dev[l]) {
            for (int bi = 0; bi < n_ubatch; bi++) {
                picolm_gpu_residual_add(bxb + bi*xb_stride, bxb + bi*xb_stride,
                                        (float *)gw->attn_output_bias_dev[l], 1, dim, 0, gpu_dev);
            }
        }
        /* Residual add. Muse-Glimmer: attn_post_norm (eps 1e-8) first,
         * staged through bffn_norm (xb_stride rows, dead until the FFN
         * norm below) -- out == x is a race in the Vulkan rmsnorm shader. */
        if (c->is_muse_glimmer) {
            picolm_gpu_rmsnorm_batched_dev(bffn_norm, bxb,
                    (float *)gw->attn_post_norm_dev[l], dim, 1e-8f, n_ubatch, xb_stride, gpu_dev);
            picolm_gpu_residual_add(bx, bx, bffn_norm, n_ubatch, dim, xb_stride, gpu_dev);
        } else {
            picolm_gpu_residual_add(bx, bx, bxb, n_ubatch, dim, xb_stride, gpu_dev);
        }
        if (l == 0 && getenv("PICOLM_DBG")) {
            float _t[4]; picolm_gpu_sync(gpu_dev);
            void *bx_last2 = (void*)((uintptr_t)bx + (size_t)(n_ubatch-1) * (size_t)xb_stride * sizeof(float));
            void *bxb_last2 = (void*)((uintptr_t)bxb + (size_t)(n_ubatch-1) * (size_t)xb_stride * sizeof(float));
            picolm_gpu_memcpy(_t, bx_last2, 16, -1, gpu_dev);
            fprintf(stderr, "[GPUT L0 bx_post_attn][:4]={%.6f,%.6f,%.6f,%.6f}\n", _t[0],_t[1],_t[2],_t[3]);
            memset(_t, 0, sizeof(_t));
            picolm_gpu_memcpy(_t, bxb_last2, 16, -1, gpu_dev);
            fprintf(stderr, "[GPUT L0 attn_out][:4]={%.6f,%.6f,%.6f,%.6f}\n", _t[0],_t[1],_t[2],_t[3]);
        }

        /* FFN LayerNorm/RMSNorm */
        if (gw->post_attn_norm_bias_dev[l]) {
            if (!picolm_gpu_layernorm_batched_dev(bffn_norm, bx,
                    (float *)gw->post_attn_norm_dev[l], (float *)gw->post_attn_norm_bias_dev[l],
                    dim, c->rms_norm_eps, n_ubatch, xb_stride, gpu_dev)) {
                return -1; /* LayerNorm unavailable */
            }
        } else {
            picolm_gpu_rmsnorm_batched_dev(bffn_norm, bx,
                                            (float *)gw->post_attn_norm_dev[l],
                                            dim, c->rms_norm_eps, n_ubatch, xb_stride, gpu_dev);
        }

        int moe_l = c->has_moe && lw->ffn_gate_exps;
        if (moe_l) {
            if (!gpu_pipeline_moe_ffn(m, lw, bxb, bffn_norm, n_ubatch, xb_stride, gpu_dev)) return -1;
        } else
        /* FFN gate+up: SwiGLU (gate+up) vs GELU (up only, no separate gate) */
        if (gl->ffn_gate) {
            /* SwiGLU: gate = ffn_gate @ norm, up = ffn_up @ norm */
            if (!picolm_gpu_matmul_dev_gu(
                    (picolm_gpu_tensor_t *)gl->ffn_gate,
                    (picolm_gpu_tensor_t *)gl->ffn_up,
                    bgate, bup,
                    bffn_norm, n_ubatch, gpu_dev,
                    attn_ffn_stride, xb_stride)) {
                static int gu_fb=1; if(gu_fb){gu_fb=0; fprintf(stderr,"INFO: FFN GU matmul fallback (S=%d)\n",n_ubatch);}
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->ffn_gate,
                    bgate, bffn_norm, n_ubatch, gpu_dev, attn_ffn_stride, xb_stride);
                picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->ffn_up,
                    bup, bffn_norm, n_ubatch, gpu_dev, attn_ffn_stride, xb_stride);
            }

            /* FFN silu_mul / gelu_mul */
            if (c->is_gpt2 || c->is_gemma3n) {
                picolm_gpu_gelu_mul_dev(bgate, bup, n_ubatch * n_ffn, gpu_dev);
            } else {
                picolm_gpu_silu_mul_dev(bgate, bup, n_ubatch * n_ffn, gpu_dev);
            }
        } else {
            /* GPT-2 style: gate = GELU(ffn_up @ norm + bias), no separate gate projection */
            picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->ffn_up,
                bgate, bffn_norm, n_ubatch, gpu_dev, attn_ffn_stride, xb_stride);
            /* GPT-2 FFN up bias */
            if (gw->ffn_up_bias_dev[l]) {
                for (int bi = 0; bi < n_ubatch; bi++) {
                    picolm_gpu_residual_add(bgate + bi * attn_ffn_stride, bgate + bi * attn_ffn_stride,
                                            (float *)gw->ffn_up_bias_dev[l], 1, n_ffn, 0, gpu_dev);
                }
            }
            picolm_gpu_gelu_dev(bgate, n_ubatch * n_ffn, gpu_dev);
        }

        /* FFN down */
        if (!moe_l)
        picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gl->ffn_down,
                               bxb, bgate, n_ubatch, gpu_dev, xb_stride, attn_ffn_stride);
        /* GPT-2 FFN down bias */
        if (gw->ffn_down_bias_dev[l]) {
            for (int bi = 0; bi < n_ubatch; bi++) {
                picolm_gpu_residual_add(bxb + bi * xb_stride, bxb + bi * xb_stride,
                                        (float *)gw->ffn_down_bias_dev[l], 1, dim, 0, gpu_dev);
            }
        }
        /* FFN residual. Muse-Glimmer: post_ffw_norm (eps 1e-8) first,
         * staged through bffn_norm (dead since gate/up consumed it). */
        if (c->is_muse_glimmer) {
            picolm_gpu_rmsnorm_batched_dev(bffn_norm, bxb,
                    (float *)gw->post_ffw_norm_dev[l], dim, 1e-8f, n_ubatch, xb_stride, gpu_dev);
            picolm_gpu_residual_add(bx, bx, bffn_norm, n_ubatch, dim, xb_stride, gpu_dev);
        } else {
            picolm_gpu_residual_add(bx, bx, bxb, n_ubatch, dim, xb_stride, gpu_dev);
        }
        /* Same per-layer residual dump as the CPU path, so the two logs can be
         * diffed to find the FIRST layer where GPU prefill diverges. */
        {
            static int pdbg_pos = -2, pdbg_n = -2;
            if (pdbg_pos == -2) {
                const char *e = getenv("PICOLM_DBG_LAYER");
                pdbg_pos = e ? (e[0] == '1' && e[1] == 0 ? -1 : atoi(e)) : -1;
                const char *en = getenv("PICOLM_DBG_LAYER_N");
                pdbg_n = en ? atoi(en) : 3;
            }
            if (pdbg_pos >= 0 && l < pdbg_n) {
                int bi = pdbg_pos - start_pos;
                if (bi >= 0 && bi < n_ubatch) {
                    float dmp[8];
                    picolm_gpu_sync(gpu_dev);
                    picolm_gpu_memcpy(dmp, bx + (size_t)bi*xb_stride, 32, -1, gpu_dev);
                    fprintf(stderr, "[LNDBG] GPU l=%d pos=%d x={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                            l, pdbg_pos, dmp[0],dmp[1],dmp[2],dmp[3],dmp[4],dmp[5],dmp[6],dmp[7]);
                }
            }
        }
        if (l == 0 && getenv("PICOLM_DBG")) {
            float _t[4]; picolm_gpu_sync(gpu_dev);
            void *bx_last3 = (void*)((uintptr_t)bx + (size_t)(n_ubatch-1) * (size_t)xb_stride * sizeof(float));
            picolm_gpu_memcpy(_t, bx_last3, 16, -1, gpu_dev);
            fprintf(stderr, "[GPUT L0 x_post_ffn][:4]={%.6f,%.6f,%.6f,%.6f}\n", _t[0],_t[1],_t[2],_t[3]);
        }

        /* Per-layer RMS tracking (debug only) */

        /* Increment attention ordinal for next layer */
        attn_ord++;

        { static int pw3 = -1;
          if (pw3 < 0) { const char *e = getenv("PICOLM_PREFILL_WALL"); pw3 = (e && atoi(e) >= 2) ? 1 : 0; }
          if (pw3) { static double acc = 0; static long n = 0; static int last_sp = -1;
                     if (start_pos != last_sp) { acc = 0; n = 0; last_sp = start_pos; }
                     acc += ssm_now_ms() - _ph0; n++;
                     if (n <= 2 || n == 16)
                         fprintf(stderr, "[PWALL2] ubatch@%d n=%d attn l=%d [%ld]: %.1f ms (%.2f ms/layer avg)\n",
                                 start_pos, n_ubatch, l, n, acc, acc / n); } }

        /* KV store D2H handles its own batch end/begin internally. */

        if(_SSM_DBG && (l < 3 || l == c->n_layers - 1)){
            float tmp[8]; picolm_gpu_sync(gpu_dev);
            picolm_gpu_memcpy(tmp,bx+(size_t)(n_ubatch-1)*xb_stride,32,-1,gpu_dev);
            fprintf(stderr,"[GPU PFX l=%d] bx_last[:4]={%.6f,%.6f,%.6f,%.6f}\n",l,tmp[0],tmp[1],tmp[2],tmp[3]);
        }

#ifdef PICOLM_VIZ
        /* Residual stream after this layer for the whole ubatch, for the VNC
         * visualization. bx is [n_ubatch][xb_stride] in VRAM, so this gathers
         * each row into a tightly packed [n_tokens][n_embd] host buffer --
         * only when somebody is actually watching.
         *
         * This is the INNER (ubatch, picolm_prefill_ubatch() = 512 default)
         * grid. The server's prompt_progress packet is emitted on its OUTER
         * chunk boundaries (see prefill_with_checkpoints), which are
         * --checkpoint-every-nt when SSM checkpointing is on. So with, say,
         * checkpoint-every-nt 1024, viz advances TWICE per progress packet.
         * Cosmetic only -- both report real positions -- and inherently
         * unaligned while checkpointing, because the outer cut has to land on
         * checkpoint boundaries. Use --checkpoint-every-nt 512 to match them.
         * The one sync + n_ubatch D2Hs below already happen per layer per
         * ubatch; do not add a second copy path to emit more progress. */
        if (viz_active()) {
            size_t row_bytes = (size_t)dim * sizeof(float);
            float *viz_buf = (float *)malloc((size_t)n_ubatch * row_bytes);
            if (viz_buf) {
                /* See the decode-path push: the D2H is on the default stream
                 * and the layer kernels are on a non-blocking ctx->stream, so
                 * one sync before the whole gather is what makes these rows
                 * the ones this layer produced. */
                picolm_gpu_sync(gpu_dev);
                for (int _vi = 0; _vi < n_ubatch; _vi++) {
                    picolm_gpu_memcpy(viz_buf + (size_t)_vi * dim,
                                      bx + (size_t)_vi * xb_stride,
                                      row_bytes, -1, gpu_dev);
                }
                viz_push_batch(l, start_pos, viz_buf, n_ubatch, dim);
                free(viz_buf);
            }
        }
#endif
    }
    { char _ts_label[64]; snprintf(_ts_label, 64, "ALL_LAYERS_DONE"); picolm_gpu_ts_write(_ts_label); }
    if (streaming) picolm_gpu_stream_release((n_run - 1 - n_gpu_layers) % n_slots, gpu_dev);

    /* End batch: submit + fence wait. Measure total GPU execution time,
     * then emit synthetic per-layer benchmark callbacks so the --benchmark
     * output has meaningful timing data. GPU prefill records all commands
     * instantly; the actual work happens during the fence wait. */
    double _gpu_layer_t0 = ssm_now_ms();
    picolm_gpu_batch_end(gpu_dev);
    double _gpu_layer_total = ssm_now_ms() - _gpu_layer_t0;
    stream_clear_handles(m);   /* the batch has retired; the slot views are dead */
    /* Debug: dump KV cache for layer 0, token 0 */
    if (getenv("PICOLM_DBG_KV")) {
        int kv_dim = n_kv_heads * head_dim;
        size_t row_sz = (size_t)kv_dim * sizeof(uint16_t);
        size_t layer_sz = row_sz * c->max_seq_len;
        uint16_t *_kd = (uint16_t*)malloc(layer_sz);
        uint16_t *_vd = (uint16_t*)malloc(layer_sz);
        if (_kd && _vd) {
            picolm_gpu_kv_flush_to_cpu((uint8_t*)_kd, (uint8_t*)_vd, 1, c->max_seq_len, n_ubatch, row_sz, row_sz, gpu_dev);
            fprintf(stderr, "[GPU KV l=0 p=0] K[0:8]={0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x}\n",
                    _kd[0],_kd[1],_kd[2],_kd[3],_kd[4],_kd[5],_kd[6],_kd[7]);
            fprintf(stderr, "[GPU KV l=0 p=0] V[0:8]={0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x}\n",
                    _vd[0],_vd[1],_vd[2],_vd[3],_vd[4],_vd[5],_vd[6],_vd[7]);
            free(_kd); free(_vd);
        }
    }
    double _gpu_per_layer = _gpu_layer_total / (double)c->n_layers;
    for (int _bl = 0; _bl < n_run; _bl++) {
        _gpu_bench_emit(_bl, 1, _gpu_per_layer, 0, 0);
    }

    /* HYBRID SPLIT: run layers [n_gpu_layers, n_layers) on the CPU for this
     * ubatch, writing their KV into the HOST cache. Without this the CPU
     * tail's KV rows are never written during prefill and decode then reads
     * uninitialised rows -- which is exactly how a partial PICOLM_NGL failed
     * before: correct-looking first token, then garbage.
     *
     * Two transfers per ubatch, both of the residual stream only:
     *   D2H  bx[n_ubatch][xb_stride] -> xb_host[n_ubatch][dim]
     *   ... CPU runs the tail, returns per-token residuals ...
     *   H2D  tail_out[n_ubatch][dim] -> bx[n_ubatch][xb_stride]
     * The second one matters: model_forward_prefill_gpu()'s own epilogue
     * later D2H's bx[last token], normalises and projects, so the tail's
     * output must land back in bx or that epilogue would run on the GPU-range
     * residual and discard this work. */
    if (!streaming && n_gpu_layers < n_active_layers) {
        picolm_gpu_sync(gpu_dev);
        float *xb_host = (float *)malloc((size_t)n_ubatch * dim * sizeof(float));
        float *tail_out = (float *)malloc((size_t)n_ubatch * dim * sizeof(float));
        if (!xb_host || !tail_out) {
            free(xb_host); free(tail_out);
            fprintf(stderr, "ERROR: hybrid split: prefill handoff allocation failed\n");
            return -1;
        }
        for (int _t = 0; _t < n_ubatch; _t++) {
            picolm_gpu_memcpy(xb_host + (size_t)_t * dim,
                              bx + (size_t)_t * xb_stride,
                              (size_t)dim * sizeof(float), -1, gpu_dev);
        }
        model_forward_prefill_range(m, tokens_for_tail, n_ubatch, start_pos, interrupt,
                                    n_gpu_layers, c->n_layers - c->n_mtp_layers,
                                    0, 0, xb_host, dim, tail_out);
        for (int _t = 0; _t < n_ubatch; _t++) {
            picolm_gpu_memcpy(bx + (size_t)_t * xb_stride,
                              tail_out + (size_t)_t * dim,
                              (size_t)dim * sizeof(float), 1, gpu_dev);
        }
        free(tail_out);
        free(xb_host);
    }

    return 0;
}

/* Phase 2+ubatch: GPU-pipelined prefill forward pass with two-tier batching.
 * Large prompts are split into ubatches of ~PICOLM_UBATCH tokens (default 1024).
 * Each ubatch goes through all layers; KV cache is incrementally built.
 * Falls back to model_forward_prefill() if pipeline not ready. */
/* all_logits: when non-zero, write logits for every position into
 * out_logits[n_tokens][vocab_size] (position i predicts the token at
 * start_pos + i + 1) and return s->logits for the last position, as
 * model_forward_prefill_logits() does on CPU. The ubatch loop is
 * unchanged; only the epilogue differs (per-ubatch D2H + GPU lm_head
 * instead of the single last-token D2H + host matmul). */
static float *model_forward_prefill_gpu_impl(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt,
                                              int all_logits, float *out_logits) {
    if (all_logits && !out_logits) return NULL;
    if (m->config.is_gemma4) return gemma4_forward_prefill_gpu(m, tokens, n_tokens, start_pos);
    /* PICOLM_ATTN_PREFILL_CPU: the GPU prefill ubatch loop has no per-layer
     * CPU fallback for attention layers (unlike SSM which has hybrid fallback).
     * Setting this env var forces the entire prefill to fall through to CPU,
     * which runs attention on CPU. SSM layers in CPU prefill also run on CPU.
     * Use PICOLM_SSM_PREFILL_CPU instead to only disable SSM GPU while keeping
     * attention GPU active. */
    if (getenv("PICOLM_ATTN_PREFILL_CPU")) {
        static int w = 0;
        if (!w) { fprintf(stderr, "INFO: PICOLM_ATTN_PREFILL_CPU=1, falling through to CPU prefill\n"); w = 1; }
        return model_forward_prefill(m, tokens, n_tokens, start_pos, interrupt);
    }
    /* DeepSeek V4.1: no GPU prefill path yet */
    if (m->config.is_deepseek41) return NULL;
#ifdef PICOLM_GPU
    /* Allow nsys to skip model upload: profile only this function */
#ifdef PICOLM_CUDA
    cudaProfilerStart();
#endif
#endif
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    gpu_weights_t *gw = &m->gpu;
    run_state_t *s = &m->state;

    int gpu_dev = gw->device;
    int dim = c->n_embd;
    int n_ffn = c->n_ffn;
    int n_heads = c->n_heads;
    int n_kv_heads = c->n_kv_heads;
    int head_dim = c->head_dim;
    int seq_len = c->max_seq_len;
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : head_dim;
    int rope_half = rope_dim / 2;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int q_full_dim;
    if (c->has_ssm) q_full_dim = q_dim * 2;
    else if (c->is_gpt2) q_full_dim = q_dim * 3;
    else q_full_dim = q_dim;
    int xb_stride = q_full_dim;
    if (dim > xb_stride) xb_stride = dim;
    int ssm_conv_dim = c->ssm_d_inner + 2 * c->ssm_d_state * c->ssm_n_group;
    if (ssm_conv_dim > xb_stride) xb_stride = ssm_conv_dim;

    /* An empty prefill has no hidden state to read back: the epilogue would
     * compute `bx + (last_ubatch_size - 1) * xb_stride` with last_ubatch_size
     * == 0, i.e. a D2H from ONE STRIDE BEFORE the buffer. CUDA rejects that
     * with cudaErrorInvalidValue ("invalid argument"), which then surfaces on
     * every subsequent call too. Refuse it here instead. */
    if (n_tokens <= 0) return NULL;

    /* Verify pipeline and batch buffers are ready */
    if (!m->gpu.active) return model_forward_prefill(m, tokens, n_tokens, start_pos, interrupt);
    if (!gw->kv_active) return model_forward_prefill(m, tokens, n_tokens, start_pos, interrupt);
    /* Muse-Glimmer: gate + post-norm uploads for every layer, before any
     * ubatch runs -- the ubatch loop has no per-layer CPU fallback. */
    if (c->is_muse_glimmer) {
        for (int _l = 0; _l < c->n_layers; _l++) {
            if (!gw->layers[_l].attn_gate_w || !gw->attn_post_norm_dev[_l] || !gw->post_ffw_norm_dev[_l]) {
                fprintf(stderr, "[GPU] prefill fallback: muse-glimmer layer %d missing gate/post-norm upload\n", _l);
                return model_forward_prefill(m, tokens, n_tokens, start_pos, interrupt);
            }
        }
    }
    if (!picolm_gpu_pipe_x(gpu_dev)) return model_forward_prefill(m, tokens, n_tokens, start_pos, interrupt);
    if (!picolm_gpu_pipe_x_b(gpu_dev)) return model_forward_prefill(m, tokens, n_tokens, start_pos, interrupt);
    if (!gw->rope_cos_dev || !gw->rope_sin_dev) return model_forward_prefill(m, tokens, n_tokens, start_pos, interrupt);
    /* On Vulkan, GPU prefill writes KV cache to GPU memory only.
     * CPU decode needs CPU KV cache. Will flush at the end of this function. */

    /* Weight streaming: the tail layers' KV for [0, start_pos) is owned by the HOST
     * (CPU decode, and any CPU prefill fallback, write it there), but a streamed
     * prefill attends over the DEVICE cache. Refresh the device copy first. Done
     * unconditionally rather than tracked: it is a handful of whole-layer H2D copies
     * (tens of ms) against seconds of chunk compute, and it stays correct no matter
     * what rewrote the host cache (decode, --cache restore, rewind, checkpoint). */
    if (gw->stream_active && start_pos > 0 && !getenv("PICOLM_STREAM_NO_KV_REFRESH")) {   /* debug knob: A/B the refresh */
        if (!kv_mirror_ensure(m)) return model_forward_prefill(m, tokens, n_tokens, start_pos, interrupt);
        model_config_t *sc = &m->config;
        for (int l = gw->n_gpu_layers; l < sc->n_layers - sc->n_mtp_layers; l++) {
            if (!(w->layers[l].is_attn_layer || !sc->has_ssm)) continue;
            int ao = m->state.kv_layer_ordinal[l];
            const void *k_rows = (const void *)(m->state.key_cache +
                (size_t)ao * sc->max_seq_len * m->state.kv_row_size_k);
            const void *v_rows = (const void *)(m->state.val_cache +
                (size_t)ao * sc->max_seq_len * m->state.kv_row_size_v);
            picolm_gpu_kv_upload_layer(1, ao, start_pos, k_rows, sc->n_kv_heads,
                                       sc->head_dim, sc->max_seq_len, gpu_dev);
            picolm_gpu_kv_upload_layer(0, ao, start_pos, v_rows, sc->n_kv_heads,
                                       sc->head_dim, sc->max_seq_len, gpu_dev);
        }
        picolm_gpu_sync(gpu_dev);
        if (getenv("PICOLM_STREAM_DEBUG"))
            fprintf(stderr, "[stream] refreshed device KV of layers %d-%d for positions [0,%d)\n",
                    gw->n_gpu_layers, sc->n_layers - sc->n_mtp_layers - 1, start_pos);
    }

    /* Batch buffer pointers */
    float *bx = picolm_gpu_pipe_x_b(gpu_dev);
    float *bxb = picolm_gpu_pipe_xb_b(gpu_dev);
    float *bq = picolm_gpu_pipe_q_b(gpu_dev);
    float *bk = picolm_gpu_pipe_k_b(gpu_dev);
    float *bv = picolm_gpu_pipe_v_b(gpu_dev);
    float *battn_out = picolm_gpu_pipe_attn_out_b(gpu_dev);
    float *bffn_norm = picolm_gpu_pipe_ffn_norm_b(gpu_dev);
    float *bgate = picolm_gpu_pipe_gate_b(gpu_dev);
    float *bup = picolm_gpu_pipe_up_b(gpu_dev);

    /* 1. Embedding lookup + two-tier batching */
    int last_ubatch_size = n_tokens;
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        if (w->type_token_embd == GGUF_TYPE_Q4_0_8_8 ||
            w->type_token_embd == GGUF_TYPE_Q4_0_4_4 ||
            w->type_token_embd == GGUF_TYPE_Q4_0_4_8) {
            return model_forward_prefill(m, tokens, n_tokens, start_pos, interrupt);
        }

        /* Two-tier batching: determine ubatch size.
         * llama.cpp defaults: n_batch=2048 (caller limit), n_ubatch=512 (compute chunk).
         * Our PICOLM_UBATCH maps to n_ubatch: the physical chunk size for IMMA kernels.
         * 512 is the sweet spot: good IMMA occupancy, manageable L2 cache footprint,
         * and the Q8_0 quantized activation (512*4096 = 2MB) fits well in L2.
         * Smaller prompts fit in one ubatch with zero overhead.
         * picolm_prefill_ubatch() is the SAME value the GPU batch buffers were
         * allocated with, so a chunk can never exceed its destination buffer. */
        int ubatch_size = picolm_prefill_ubatch();

        /* Dequantize embeddings per-ubatch to avoid huge host allocations
         * for very long prompts. Each ubatch's embeddings fit in a small
         * host buffer that gets freed/recycled each iteration. */
        size_t ubatch_embd_bytes = (size_t)ubatch_size * dim * sizeof(float);
        float *host_embd = (float *)malloc(ubatch_embd_bytes);
        if (!host_embd) {
            return model_forward_prefill(m, tokens, n_tokens, start_pos, interrupt);
        }

        int offset = 0;
        while (offset < n_tokens) {
            int this_ubatch = n_tokens - offset;
            if (ubatch_size > 0 && this_ubatch > ubatch_size)
                this_ubatch = ubatch_size;

            int ubatch_start_pos = start_pos + offset;

            /* Dequantize this ubatch's embeddings on CPU + positional embeddings */
            size_t pos_row_bytes = w->position_embd ? gguf_type_row_size(w->type_position_embd, dim) : 0;
            for (int bi = 0; bi < this_ubatch; bi++) {
                const void *embd_row = (const uint8_t *)w->token_embd + (size_t)tokens[offset + bi] * row_bytes;
                float *dst = host_embd + (size_t)bi * dim;
                dequantize_row(embd_row, dst, dim, w->type_token_embd);
                /* Add learned positional embedding (GPT-2) */
                if (pos_row_bytes > 0) {
                    int pos = ubatch_start_pos + bi;
                    const void *pos_row = (const uint8_t *)w->position_embd + (size_t)pos * pos_row_bytes;
                    float *pos_embd = alloca(dim * sizeof(float));
                    dequantize_row(pos_row, pos_embd, dim, w->type_position_embd);
                    for (int d2 = 0; d2 < dim; d2++) dst[d2] += pos_embd[d2];
                }
                /* Muse-Glimmer: weightless RMSNorm after the embedding, on host. */
                if (c->is_muse_glimmer) mg_weightless_rmsnorm_host(dst, dim, c->rms_norm_eps);
            }

            /* H2D this ubatch's embeddings to bx (strided). */
            for (int bi = 0; bi < this_ubatch; bi++) {
                picolm_gpu_memcpy(bx + (size_t)bi * xb_stride,
                    host_embd + (size_t)bi * dim,
                    dim * sizeof(float), 1, gpu_dev);
            }
            /* PICOLM_PREFILL_WALL=1: host-side wall clock per prefill phase.
             *
             * PICOLM_GPU_PROF records CUDA events on the stream, so it sees
             * kernel time and NOTHING the host does between launches. Measured
             * on the 27B at 423 tokens: the sum of all prof slots was 718 ms
             * against a 2370 ms prefill wall, i.e. 70% of prefill was in no
             * kernel at all and every kernel optimisation was chasing the
             * remaining 30%. This timer exists so that split is measurable. */
            double _pw0 = ssm_now_ms();
            /* Process this ubatch through all layers */
            double _pwemb = ssm_now_ms();
            int ubatch_rc = _prefill_gpu_ubatch(m, s, gw, tokens + offset, gpu_dev,
                dim, n_ffn, n_heads, n_kv_heads, head_dim,
                seq_len, rope_dim, rope_half,
                q_dim, kv_dim, q_full_dim, xb_stride,
                bx, bxb, bq, bk, bv,
                battn_out, bffn_norm, bgate, bup,
                this_ubatch, ubatch_start_pos, interrupt);            if (ubatch_rc) {
                stream_clear_handles(m);
                free(host_embd);
                return NULL;
            }

            {
                static int pw = -1;
                if (pw < 0) pw = getenv("PICOLM_PREFILL_WALL") ? 1 : 0;
                if (pw) {
                    double t1 = ssm_now_ms();
                    fprintf(stderr, "[PWALL] ubatch@%d n=%d  embed+layers %.1f ms  (of which H2D embed %.1f)  (%.1f ms/token)\n",
                            ubatch_start_pos, this_ubatch, t1 - _pw0, _pwemb - _pw0,
                            this_ubatch > 0 ? (t1 - _pw0) / this_ubatch : 0.0);
                }
            }
            if (all_logits) {
                /* Per-ubatch logits: D2H this ubatch's hidden states,
                 * rmsnorm each row on host, GPU lm_head over the chunk.
                 * bx rows are xb_stride apart; normed rows are packed dim.
                 * Muse-Glimmer logit scale/softcap applied per row. */
                float *host_x = (float *)malloc((size_t)this_ubatch * dim * sizeof(float));
                float *normed = (float *)malloc((size_t)this_ubatch * dim * sizeof(float));
                if (!host_x || !normed) { free(host_x); free(normed); free(host_embd); return NULL; }
                picolm_gpu_sync(gpu_dev);
                for (int bi = 0; bi < this_ubatch; bi++)
                    picolm_gpu_memcpy(host_x + (size_t)bi * dim, bx + (size_t)bi * xb_stride,
                                       dim * sizeof(float), -1, gpu_dev);
                for (int bi = 0; bi < this_ubatch; bi++) {
                    float *src = host_x + (size_t)bi * dim, *dst = normed + (size_t)bi * dim;
                    if (s->output_norm_b) layernorm(dst, src, s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);
                    else rmsnorm(dst, src, s->output_norm_w, dim, c->rms_norm_eps);
                }
                float *normed_dev = picolm_gpu_alloc_device((size_t)this_ubatch * dim * sizeof(float), gpu_dev);
                if (!normed_dev) { free(host_x); free(normed); free(host_embd); return NULL; }
                picolm_gpu_memcpy(normed_dev, normed, (size_t)this_ubatch * dim * sizeof(float), 1, gpu_dev);
                float *out_dev = picolm_gpu_alloc_device((size_t)this_ubatch * c->vocab_size * sizeof(float), gpu_dev);
                if (!out_dev) { picolm_gpu_free_device(normed_dev); free(host_x); free(normed); free(host_embd); return NULL; }
                tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gw->output, gpu_dev);
                int ok = picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)gw->output, out_dev, normed_dev,
                                               this_ubatch, gpu_dev, 0, dim);
                tensor_set_repacked(NULL);
                tensor_set_gpu_tensor(NULL, 0);
                picolm_gpu_free_device(normed_dev);
                if (!ok) { picolm_gpu_free_device(out_dev); free(host_x); free(normed); free(host_embd); return NULL; }
                picolm_gpu_memcpy(out_logits + (size_t)offset * c->vocab_size, out_dev,
                                  (size_t)this_ubatch * c->vocab_size * sizeof(float), -1, gpu_dev);
                picolm_gpu_free_device(out_dev);
                if (c->is_muse_glimmer)
                    for (int bi = 0; bi < this_ubatch; bi++)
                        mg_apply_logits_scale_softcap(c, out_logits + ((size_t)offset + bi) * c->vocab_size);
                free(host_x); free(normed);
            }
            last_ubatch_size = this_ubatch;
            offset += this_ubatch;
        }
        free(host_embd);
    }

    /* 3. Final rmsnorm + sync + D2H + host lm_head matmul
     * After the last ubatch, bx[0..last_ubatch_size-1] holds the hidden
     * states for the last ubatch's tokens. The very last token is at
     * bx[last_ubatch_size - 1] (0-indexed within the ubatch).
     * all_logits: per-ubatch logits were already written above; skip the
     * last-token D2H (the KV flush below still runs). */
    if (!all_logits) {
        float *last_x = bx + (size_t)(last_ubatch_size - 1) * xb_stride;
        picolm_gpu_sync(gpu_dev);
        /* Try mapped memory first (bypasses broken D2H on RADV/KAVERI) */
        extern int picolm_gpu_d2h_via_mapped(void *dst, const void *src, size_t bytes, int device);
        if (!picolm_gpu_d2h_via_mapped(s->x, last_x, dim * sizeof(float), gpu_dev)) {
            picolm_gpu_memcpy(s->x, last_x, dim * sizeof(float), -1, gpu_dev);
        }
    }

    /* Debug: dump GPU GPT-2 final hidden state (post-norm) */
    if (getenv("PICOLM_DBG")) {
        double cr=0; for(int _i=0;_i<dim;_i++){float a=s->x[_i];cr+=a*a;}
        fprintf(stderr,"[GPU GPT2 s->x][:4]={%.6f,%.6f,%.6f,%.6f} rms=%.6f\n",
                s->x[0],s->x[1],s->x[2],s->x[3],sqrtf(cr/dim));
    }
    if (c->is_gpt2 && s->output_norm_b) {
        layernorm(s->x, s->x, s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);
    } else {
        rmsnorm(s->x, s->x, s->output_norm_w, dim, c->rms_norm_eps);
    }

    /* Flush GPU KV cache to CPU for CPU decode path.
     * Required on all GPU backends: GPU prefill writes to GPU KV cache only,
     * but CPU decode (model_forward_gpt2) reads from CPU KV cache. */
    if (gw->kv_active && !getenv("PICOLM_NO_GPU_FLUSH")) {
        /* The host mirror is lazy now; create it before flushing into it. */
        if (!kv_mirror_ensure(m)) {
            fprintf(stderr, "WARN: cannot allocate the host KV mirror; skipping the GPU->CPU "
                            "KV flush (CPU decode would read a NULL cache)\n");
            return NULL;
        }
        /* Flush only the layers the DEVICE holds. The device cache is sized
         * gpu_kv_layers and indexed from 0, so flushing "all attention layers"
         * reads past its end AND overwrites the host rows owned by the CPU half
         * of the hybrid split -- which silently destroyed the CPU tail's KV and
         * made every partial PICOLM_NGL produce garbage after a correct first
         * token. */
        int n_attn_ord = gw->gpu_kv_layers > 0 ? gw->gpu_kv_layers : 0;
        if (n_attn_ord == 0) {
            for (int _ll = 0; _ll < c->n_layers; _ll++) {
                if (w->layers[_ll].is_attn_layer) n_attn_ord++;
            }
        }
        if (n_attn_ord > 0) {
            /* Bring the host mirror up to date. The backend owns the watermark and copies only
             * [valid, start_pos+n_tokens): the old code copied [0, start_pos+n_tokens) on EVERY
             * call, an O(context) D2H per chunk (~460 MB at 7k depth for Qwen3.6-27B f16 KV).
             * Every device KV write (decode, prefill, bulk upload) lowers the watermark in the
             * backend, so a rewind-and-replay through any path is covered without inference here.
             * PICOLM_KV_FULL_FLUSH=1 restores the old whole-prefix copy for A/B comparison. */
            if (getenv("PICOLM_KV_FULL_FLUSH"))
                picolm_gpu_kv_flush_to_cpu(s->key_cache, s->val_cache,
                                           n_attn_ord, c->max_seq_len, start_pos + n_tokens,
                                           s->kv_row_size_k, s->kv_row_size_v, gpu_dev);
            else
                picolm_gpu_kv_sync_host(s->key_cache, s->val_cache,
                                        n_attn_ord, c->max_seq_len, start_pos + n_tokens,
                                        s->kv_row_size_k, s->kv_row_size_v, gpu_dev);
        }
    }

    if (!all_logits) {
        tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gw->output, gpu_dev);
        matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
        tensor_set_repacked(NULL);
        tensor_set_gpu_tensor(NULL, 0);
        /* Muse-Glimmer: logit_scale + tanh softcap. */
        if (c->is_muse_glimmer) mg_apply_logits_scale_softcap(c, s->logits);
    }

    /* Note: SSM state sync is no longer needed here. During GPU prefill,
     * ssm_prefill_layer_gpu updates ssm_state_dev directly. The CPU
     * ssm_state is stale after GPU prefill, so we must NOT sync it to GPU.
     * For CPU fallback paths (PICOLM_SSM_PREFILL_CPU or natural bail),
     * the per-layer sync happens inline in the fallback code above. */

    /* Diagnostic: dump first SSM state elements after prefill */

    if (getenv("PICOLM_DBG_LOGITS")) {
        /* Find top-5 tokens */
        int top_idx[5] = {0,0,0,0,0};
        float top_val[5] = {-1e30f,-1e30f,-1e30f,-1e30f,-1e30f};
        for (int i = 0; i < c->vocab_size; i++) {
            for (int j = 0; j < 5; j++) {
                if (s->logits[i] > top_val[j]) {
                    for (int k = 4; k > j; k--) {
                        top_val[k] = top_val[k-1];
                        top_idx[k] = top_idx[k-1];
                    }
                    top_val[j] = s->logits[i];
                    top_idx[j] = i;
                    break;
                }
            }
        }
        fprintf(stderr, "[GPU PREFILL LOGITS] top5: %d(%f) %d(%f) %d(%f) %d(%f) %d(%f)\n",
                top_idx[0], top_val[0], top_idx[1], top_val[1],
                top_idx[2], top_val[2], top_idx[3], top_val[3],
                top_idx[4], top_val[4]);
    }

    return s->logits;
}

float *model_forward_prefill_gpu(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt) {
    return model_forward_prefill_gpu_impl(m, tokens, n_tokens, start_pos, interrupt, 0, NULL);
}

/* 1 iff model_forward_prefill_gpu_impl() will take the GPU ubatch path and
 * write out_logits for every position. The impl falls back to
 * model_forward_prefill() (LAST-position logits only) from several sites
 * (PICOLM_ATTN_PREFILL_CPU, !gpu.active/!kv_active, missing muse-glimmer
 * uploads, missing pipe/rope buffers, kv_mirror_ensure() failure, interleaved
 * Q4_0_4_4/Q4_0_4_8/Q4_0_8_8 token embeddings, host_embd malloc failure);
 * if any of those fire, the caller would read uninitialized heap as if it
 * were per-position logits. This predicate mirrors exactly those conditions
 * so model_forward_prefill_logits_gpu() can refuse (-1) instead of
 * returning success with a half-written buffer.
 * TODO(gpu-prefill): make the impl itself report a CPU-fallback exit
 * (distinct return/status) instead of relying on this mirrored predicate,
 * so the two cannot drift apart. */
static int model_forward_prefill_logits_gpu_can_batch(model_t *m, int n_tokens, int start_pos) {
#ifdef PICOLM_GPU
    if (m->config.is_gemma4 || m->config.is_deepseek41) return 0;
    if (getenv("PICOLM_ATTN_PREFILL_CPU")) return 0;
    if (n_tokens <= 0) return 0;
    gpu_weights_t *gw = &m->gpu;
    if (!m->gpu.active || !gw->kv_active) return 0;
    if (m->config.is_muse_glimmer) {
        for (int _l = 0; _l < m->config.n_layers; _l++)
            if (!gw->layers[_l].attn_gate_w || !gw->attn_post_norm_dev[_l] || !gw->post_ffw_norm_dev[_l])
                return 0;
    }
    int gpu_dev = gw->device;
    if (!picolm_gpu_pipe_x(gpu_dev) || !picolm_gpu_pipe_x_b(gpu_dev)) return 0;
    if (!gw->rope_cos_dev || !gw->rope_sin_dev) return 0;
    if (gw->stream_active && start_pos > 0 && !getenv("PICOLM_STREAM_NO_KV_REFRESH")) {
        /* kv_mirror_ensure() is idempotent (returns 1 once created); a
         * success here guarantees the impl's own call succeeds too. */
        if (!kv_mirror_ensure(m)) return 0;
    }
    if (m->weights.type_token_embd == GGUF_TYPE_Q4_0_8_8 ||
        m->weights.type_token_embd == GGUF_TYPE_Q4_0_4_4 ||
        m->weights.type_token_embd == GGUF_TYPE_Q4_0_4_8) return 0;
    /* The impl's host_embd allocation is the one fallback site that cannot
     * be probed by inspection; probe the allocator the same way it allocates. */
    {
        float *probe = (float *)malloc((size_t)picolm_prefill_ubatch() *
                                        (size_t)m->config.n_embd * sizeof(float));
        if (!probe) return 0;
        free(probe);
    }
    return 1;
#else
    return 0;
#endif
}

int model_forward_prefill_logits_gpu(model_t *m, const int *tokens, int n_tokens, int start_pos, float *out_logits) {
    if (!m || !tokens || !out_logits || n_tokens <= 0) return -1;
    if (m->config.is_gemma4) return -1; /* Gemma-4 batched prefill has no all-logits epilogue yet */
    if (!model_forward_prefill_logits_gpu_can_batch(m, n_tokens, start_pos)) return -1;
    return model_forward_prefill_gpu_impl(m, tokens, n_tokens, start_pos, NULL, 1, out_logits) ? 0 : -1;
}

void picolm_ssm_state_sync_to_device(model_t *m, int device) {
    model_config_t *c = &m->config;
    if (!c->has_ssm) return;
    int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
    for (int l = 0; l < c->n_layers; l++) {
        if (m->weights.layers[l].is_attn_layer) continue;
        if (m->gpu.ssm_state_dev[l] && m->state.ssm_state[l]) {
            size_t sz = (size_t)c->ssm_dt_rank * c->ssm_d_state * c->ssm_d_state * sizeof(float);
            picolm_gpu_memcpy(m->gpu.ssm_state_dev[l], m->state.ssm_state[l], sz, 1, device);
        }
        if (m->gpu.ssm_conv_state_dev[l] && m->state.ssm_conv_state[l]) {
            size_t sz = (size_t)(c->ssm_d_conv - 1) * (size_t)conv_dim * sizeof(float);
            picolm_gpu_memcpy(m->gpu.ssm_conv_state_dev[l], m->state.ssm_conv_state[l], sz, 1, device);
        }
    }
#ifdef PICOLM_GPU
    #ifdef PICOLM_CUDA
    cudaProfilerStop();
#endif
#endif
}

/* Sync SSM state from GPU device memory back to CPU host memory.
 * Used when ssm_forward_gpu bails (e.g. BF16 alpha/beta unsupported)
 * so that the CPU ssm_forward fallback has correct persistent state. */
void picolm_ssm_state_sync_to_host(model_t *m, int device) {
    model_config_t *c = &m->config;
    if (!c->has_ssm) return;
    int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
    picolm_gpu_sync(device);
    for (int l = 0; l < c->n_layers; l++) {
        if (m->weights.layers[l].is_attn_layer) continue;
        if (m->gpu.ssm_state_dev[l] && m->state.ssm_state[l]) {
            size_t sz = (size_t)c->ssm_dt_rank * c->ssm_d_state * c->ssm_d_state * sizeof(float);
            picolm_gpu_memcpy(m->state.ssm_state[l], m->gpu.ssm_state_dev[l], sz, -1, device);
        }
        if (m->gpu.ssm_conv_state_dev[l] && m->state.ssm_conv_state[l]) {
            size_t sz = (size_t)(c->ssm_d_conv - 1) * (size_t)conv_dim * sizeof(float);
            picolm_gpu_memcpy(m->state.ssm_conv_state[l], m->gpu.ssm_conv_state_dev[l], sz, -1, device);
        }
    }
}

/* ================================================================
 * KV Cache CPU vs GPU Comparison Utility
 *
 * Runs both CPU and GPU prefills on the same prompt, compares KV
 * cache values layer-by-layer, and reports max absolute difference
 * per element and per layer.
 *
 * Called via: PICOLM_KV_COMPARE=1 ./picolm ...
 * ================================================================ */
/*
 * _kv_compare_prefills: Generic KV cache comparison utility.
 *
 * Runs both GPU and CPU prefills on the same input tokens, then compares
 * the resulting F16 KV cache values element-by-element. Reports per-layer
 * max absolute differences and overall statistics.
 *
 * Triggered by PICOLM_KV_COMPARE=1.
 *
 * TODO: picolm_gpu_kv_flush_to_cpu crashes (segfault in gpuMemcpy) if called
 * twice in sequence on the same GPU device (e.g., CPU prefill first, then GPU
 * prefill, then flush). The GPU context appears to be corrupted after the CPU
 * prefill runs with PICOLM_GPU=1. Workaround: GPU prefill runs first (fresh
 * context), KV cache is downloaded layer-by-layer via picolm_gpu_memcpy D2H,
 * then CPU prefill runs.
 */
void _kv_compare_prefills(model_t *m, int *tokens, int n_tokens, int device) {
    fprintf(stderr, "[KV_COMP] START: n_tokens=%d, device=%d\n", n_tokens, device);
    model_config_t *c = &m->config;
    run_state_t *s = &m->state;

    /* Count attention layers */
    int n_attn = 0;
    for (int l = 0; l < c->n_layers; l++) {
        if (m->weights.layers[l].is_attn_layer) n_attn++;
    }
    if (n_attn == 0) {
        fprintf(stderr, "WARN: _kv_compare_prefills: no attention layers found\n");
        return;
    }

    /* Size calculations: per-layer total for max_seq_len positions */
    size_t layer_k = s->kv_row_size_k * (size_t)c->max_seq_len;
    size_t layer_v = s->kv_row_size_v * (size_t)c->max_seq_len;

    /* Allocate CPU buffers for GPU KV download */
    size_t gpu_k_total = layer_k * (size_t)n_attn;
    size_t gpu_v_total = layer_v * (size_t)n_attn;
    uint8_t *gpu_k_full = malloc(gpu_k_total);
    uint8_t *gpu_v_full = malloc(gpu_v_total);
    if (!gpu_k_full || !gpu_v_full) {
        free(gpu_k_full); free(gpu_v_full);
        fprintf(stderr, "[KV_COMP] malloc failed for GPU KV download\n");
        return;
    }

    /* === STEP 1: GPU prefill first (fresh GPU context) ===
     * GPU prefill must run first. Running CPU prefill first then GPU prefill
     * then flushing GPU KV causes hipMemcpy segfault (GPU context corruption)
     * on HIP/CUDA. See TODO above.
     *
     * We do NOT call picolm_gpu_kv_cache_clear() because:
     *   - It destroys GPU KV cache buffers and their wrapper pointers
     *   - Vulkan: wrapper removal from g_dev_buf_list breaks picolm_gpu_memcpy D2H
     *     (encoded pointers can no longer be unwrapped)
     *   - CUDA/HIP: m->gpu.kv_k_dev becomes a stale raw pointer
     *   - Instead, we use picolm_gpu_kv_flush_to_cpu() which is backend-agnostic
     *     and uses mapped memory (Vulkan) or direct D2H (CUDA/HIP)
     */
    fprintf(stderr, "[KV_COMP] GPU prefill starting...\n");
    {
#ifdef _WIN32
        _putenv_s("PICOLM_NO_GPU_FLUSH", "1");
#else
        setenv("PICOLM_NO_GPU_FLUSH", "1", 1);
#endif
        float *logits_gpu = model_forward_prefill_gpu(m, tokens, n_tokens, 0, NULL);
#ifdef _WIN32
        _putenv_s("PICOLM_NO_GPU_FLUSH", "");
#else
        unsetenv("PICOLM_NO_GPU_FLUSH");
#endif
        if (!logits_gpu) {
            fprintf(stderr, "[KV_COMP] ERROR: GPU prefill returned NULL\n");
            free(gpu_k_full); free(gpu_v_full);
            return;
        }
    }
    fprintf(stderr, "[KV_COMP] GPU prefill done, flushing KV...\n");
    picolm_gpu_sync(device);

    /* Download GPU KV cache using backend-agnostic flush function.
     * Vulkan: uses mapped memory (G.kv_k_mapped/G.kv_v_mapped)
     * CUDA/HIP: uses direct D2H via gpuMemcpy
     * Only copies the written positions (n_tokens), not full max_seq_len. */
    if (!picolm_gpu_kv_flush_to_cpu(gpu_k_full, gpu_v_full,
                                     n_attn, c->max_seq_len, n_tokens,
                                     s->kv_row_size_k, s->kv_row_size_v,
                                     device)) {
        fprintf(stderr, "[KV_COMP] ERROR: picolm_gpu_kv_flush_to_cpu failed\n");
        free(gpu_k_full); free(gpu_v_full);
        return;
    }
    fprintf(stderr, "[KV_COMP] GPU KV download done (%zu MB)\n",
            (gpu_k_total + gpu_v_total) / (1024*1024));

    /* === STEP 2: CPU prefill === */
    fprintf(stderr, "[KV_COMP] CPU prefill starting...\n");
    if (!kv_mirror_ensure(m)) { fprintf(stderr, "[KV_COMP] ERROR: no host KV mirror\n"); return; }
    memset(s->key_cache, 0, layer_k * (size_t)n_attn);
    memset(s->val_cache, 0, layer_v * (size_t)n_attn);
    model_forward_prefill(m, tokens, n_tokens, 0, NULL);
    fprintf(stderr, "[KV_COMP] CPU prefill done\n");
    /* 4. Compare */
    fprintf(stderr, "\n=== KV CACHE CPU vs GPU COMPARISON ===\n");
    fprintf(stderr, "  Model: %s (n_layers=%d, attn_layers=%d, n_tokens=%d)\n",
            c->is_gpt2 ? "gpt2" : (c->is_qwen ? "qwen" : (c->is_gemma3n ? "gemma3n" : "unknown")),
            c->n_layers, n_attn, n_tokens);
    fprintf(stderr, "  KV layout: row_size_k=%zu, row_size_v=%zu (%d F16 elems)\n",
            s->kv_row_size_k, s->kv_row_size_v, (int)(s->kv_row_size_k / sizeof(uint16_t)));

    /* Raw dump of layer 0, token 0, first 8 K values */
    {
        int elems = (int)(s->kv_row_size_k / sizeof(uint16_t));
        const uint16_t *cpu_k0 = (const uint16_t *)s->key_cache;  /* layer 0 starts at offset 0 */
        const uint16_t *gpu_k0 = (const uint16_t *)gpu_k_full;
        fprintf(stderr, "  [RAW L0T0 K CPU] "); for (int i = 0; i < 8; i++) fprintf(stderr, "%s%.6f", i?",":"", fp16_to_fp32(cpu_k0[i])); fprintf(stderr, "\n");
        fprintf(stderr, "  [RAW L0T0 K GPU] "); for (int i = 0; i < 8; i++) fprintf(stderr, "%s%.6f", i?",":"", fp16_to_fp32(gpu_k0[i])); fprintf(stderr, "\n");
        const uint16_t *cpu_v0 = (const uint16_t *)s->val_cache;
        const uint16_t *gpu_v0 = (const uint16_t *)gpu_v_full;
        fprintf(stderr, "  [RAW L0T0 V CPU] "); for (int i = 0; i < 8; i++) fprintf(stderr, "%s%.6f", i?",":"", fp16_to_fp32(cpu_v0[i])); fprintf(stderr, "\n");
        fprintf(stderr, "  [RAW L0T0 V GPU] "); for (int i = 0; i < 8; i++) fprintf(stderr, "%s%.6f", i?",":"", fp16_to_fp32(gpu_v0[i])); fprintf(stderr, "\n");
        int cnan=0,cinf=0,gnan=0,ginf=0;
        for (int i = 0; i < elems; i++) {
            uint16_t cx = cpu_k0[i]; uint16_t gx = gpu_k0[i];
            if ((cx>>10)==0x1F && (cx&0x3FF)) cnan++;
            if ((cx>>10)==0x1F && !(cx&0x3FF) && cx) cinf++;
            if ((gx>>10)==0x1F && (gx&0x3FF)) gnan++;
            if ((gx>>10)==0x1F && !(gx&0x3FF) && gx) ginf++;
        }
        fprintf(stderr, "  [NAN/INF L0 K] CPU: nan=%d inf=%d GPU: nan=%d inf=%d\n", cnan, cinf, gnan, ginf);
    }

    float max_diff_k = 0.0f, max_diff_v = 0.0f;
    int n_diff_k = 0, n_diff_v = 0;
    int total_elems = s->kv_row_size_k / sizeof(uint16_t) * n_tokens;
    int first_report = 1;

    for (int attn_l = 0; attn_l < n_attn; attn_l++) {
        /* Find actual layer index */
        int layer = 0, acc = 0;
        while (acc < attn_l) { if (m->weights.layers[layer].is_attn_layer) acc++; layer++; }

        float layer_max_k = 0.0f, layer_max_v = 0.0f;
        int layer_diff_k = 0, layer_diff_v = 0;

        for (int p = 0; p < n_tokens; p++) {
            /* CPU: key_cache[layer][p][elem], GPU: gpu_k_full[attn_l * max_seq + p][elem] */
            const uint16_t *ck = (const uint16_t *)(s->key_cache + (size_t)layer * layer_k + (size_t)p * s->kv_row_size_k);
            const uint16_t *gk = (const uint16_t *)(gpu_k_full + (size_t)attn_l * layer_k + (size_t)p * s->kv_row_size_k);
            const uint16_t *cv = (const uint16_t *)(s->val_cache + (size_t)layer * layer_v + (size_t)p * s->kv_row_size_v);
            const uint16_t *gv = (const uint16_t *)(gpu_v_full + (size_t)attn_l * layer_v + (size_t)p * s->kv_row_size_v);
            for (size_t e = 0; e < s->kv_row_size_k / sizeof(uint16_t); e++) {
                float cpu_val = fp16_to_fp32(ck[e]);
                float gpu_val = fp16_to_fp32(gk[e]);
                float diff = fabsf(cpu_val - gpu_val);
                if (diff > layer_max_k) layer_max_k = diff;
                if (diff > 1e-5f) layer_diff_k++;
            }
            for (size_t e = 0; e < s->kv_row_size_v / sizeof(uint16_t); e++) {
                float cpu_val = fp16_to_fp32(cv[e]);
                float gpu_val = fp16_to_fp32(gv[e]);
                float diff = fabsf(cpu_val - gpu_val);
                if (diff > layer_max_v) layer_max_v = diff;
                if (diff > 1e-5f) layer_diff_v++;
            }
        }
        if (layer_max_k > 0.0f || layer_max_v > 0.0f) {
            fprintf(stderr, "  Layer %2d: K max_diff=%.6f (%d elems>1e-5), V max_diff=%.6f (%d elems>1e-5)\n",
                    attn_l, layer_max_k, layer_diff_k, layer_max_v, layer_diff_v);
            if (first_report && layer_max_k > 0.0f) {
                first_report = 0;
                for (int p = 0; p < n_tokens && !first_report; p++) {
                    const uint16_t *ck = (const uint16_t *)(s->key_cache + (size_t)layer * layer_k + (size_t)p * s->kv_row_size_k);
                    const uint16_t *gk = (const uint16_t *)(gpu_k_full + (size_t)attn_l * layer_k + (size_t)p * s->kv_row_size_k);
                    for (size_t e = 0; e < 8 && e < s->kv_row_size_k / sizeof(uint16_t); e++) {
                        float cpu_val = fp16_to_fp32(ck[e]);
                        float gpu_val = fp16_to_fp32(gk[e]);
                        if (fabsf(cpu_val - gpu_val) > 1e-5f) {
                            fprintf(stderr, "    K[%d][%zu] CPU=%.6f GPU=%.6f diff=%.6f\n",
                                    p, e, cpu_val, gpu_val, fabsf(cpu_val - gpu_val));
                        }
                    }
                }
            }
        }
        if (layer_max_k > max_diff_k) max_diff_k = layer_max_k;
        if (layer_max_v > max_diff_v) max_diff_v = layer_max_v;
        n_diff_k += layer_diff_k;
        n_diff_v += layer_diff_v;
    }
    fprintf(stderr, "  SUMMARY: K max_diff=%.6f (%d/%d elems>1e-5), V max_diff=%.6f (%d/%d elems>1e-5)\n",
            max_diff_k, n_diff_k, total_elems * n_attn,
            max_diff_v, n_diff_v, total_elems * n_attn);
    fprintf(stderr, "=== END KV COMPARISON ===\n\n");

    free(gpu_k_full); free(gpu_v_full);
}

#endif /* PICOLM_GPU */
