#include "model.h"
#include "model_internal.h"
#include "tensor.h"
#include "quant.h"
#ifdef PICOLM_VIZ
#include "viz.h"
#endif
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* ------------------------------------------------------------- */
/*  Amazon Ergo CPU forward pass                                      */
/*  64-layer MoE, fused QKV, Q/K RMSNorm, ReLU^2, ERGO_MIX gating    */
/* ------------------------------------------------------------- */

/* ------------------------------------------------------------- */
/*  SIMD helpers                                                       */
/* ------------------------------------------------------------- */

/* Sum of squares with SIMD.  Uses independent accumulators so the compiler
 * cannot fuse the reduction (strict FP order).  Result differs from the serial
 * sum by normal float reassociation error only. */
static inline float ergo_sumsq(const float *x, int n)
{
    int i = 0;
#if defined(PICOLM_AVX512)
    __m512 a0 = _mm512_setzero_ps(), a1 = _mm512_setzero_ps();
    for (; i + 32 <= n; i += 32) {
        __m512 v0 = _mm512_loadu_ps(x + i), v1 = _mm512_loadu_ps(x + i + 16);
        a0 = _mm512_fmadd_ps(v0, v0, a0);
        a1 = _mm512_fmadd_ps(v1, v1, a1);
    }
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_loadu_ps(x + i);
        a0 = _mm512_fmadd_ps(v, v, a0);
    }
    float sum = _mm512_reduce_add_ps(_mm512_add_ps(a0, a1));
#elif defined(PICOLM_AVX2) && defined(PICOLM_FMA)
    __m256 a0 = _mm256_setzero_ps(), a1 = _mm256_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m256 v0 = _mm256_loadu_ps(x + i), v1 = _mm256_loadu_ps(x + i + 8);
        a0 = _mm256_fmadd_ps(v0, v0, a0);
        a1 = _mm256_fmadd_ps(v1, v1, a1);
    }
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_loadu_ps(x + i);
        a0 = _mm256_fmadd_ps(v, v, a0);
    }
    a0 = _mm256_add_ps(a0, a1);
    __m128 lo = _mm256_castps256_ps128(a0), hi = _mm256_extractf128_ps(a0, 1);
    lo = _mm_add_ps(lo, hi);
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_shuffle_ps(lo, lo, 1));
    float sum = _mm_cvtss_f32(lo);
#else
    float acc[8] = {0, 0, 0, 0, 0, 0, 0, 0};
    for (; i + 8 <= n; i += 8)
        for (int j = 0; j < 8; j++) acc[j] += x[i + j] * x[i + j];
    float sum = ((acc[0] + acc[4]) + (acc[1] + acc[5])) + ((acc[2] + acc[6]) + (acc[3] + acc[7]));
#endif
    for (; i < n; i++) sum += x[i] * x[i];
    return sum;
}

/* ReLU^2 activation: (max(0, x))^2 */
static void relu2(float *x, int n) {
    int i = 0;
#if defined(PICOLM_AVX512)
    const __m512 z16 = _mm512_setzero_ps();
    for (; i + 16 <= n; i += 16) {
        __m512 v = _mm512_max_ps(_mm512_loadu_ps(x + i), z16);
        _mm512_storeu_ps(x + i, _mm512_mul_ps(v, v));
    }
#elif defined(PICOLM_AVX2)
    const __m256 z8 = _mm256_setzero_ps();
    for (; i + 8 <= n; i += 8) {
        __m256 v = _mm256_max_ps(_mm256_loadu_ps(x + i), z8);
        _mm256_storeu_ps(x + i, _mm256_mul_ps(v, v));
    }
#endif
    for (; i < n; i++) {
        float v = x[i] > 0.0f ? x[i] : 0.0f;
        x[i] = v * v;
    }
}

/* In-place RMSNorm of one head.  The apply loop is plain (auto-vectorised). */
static inline void ergo_head_rmsnorm(float *x, const float *w, int n, float eps)
{
    float inv = 1.0f / sqrtf(ergo_sumsq(x, n) / n + eps);
    for (int i = 0; i < n; i++) x[i] = x[i] * inv * w[i];
}

/* ------------------------------------------------------------- */
/*  ERGO_MIX constant tables                                           */
/* ------------------------------------------------------------- */
/* The gate vector g is a weight: sigmoid(g) and
 * sqrt((1+sigmoid(g))/(1+exp(g))) never change between tokens.  They
 * are computed once lazily so no expf remains on the per-token path. */
static struct {
    const model_t *owner;
    int n_layers, dim;
    float *tab;
} g_mix;

static int ergo_mix_tables_ensure(const model_t *m)
{
    const model_config_t *c = &m->config;
    if (g_mix.owner == m && g_mix.tab && g_mix.n_layers == c->n_layers &&
        g_mix.dim == c->n_embd)
        return 1;
    free(g_mix.tab);
    memset(&g_mix, 0, sizeof g_mix);
    int dim = c->n_embd;
    size_t n = (size_t)c->n_layers * 4 * dim;
    float *tab = (float *)malloc(n * sizeof(float));
    if (!tab) return 0;
    for (int l = 0; l < c->n_layers; l++) {
        const layer_weights_t *lw = &m->weights.layers[l];
        const float *gw[2] = { (const float *)lw->attn_residual,
                               (const float *)lw->ffn_residual };
        for (int mx = 0; mx < 2; mx++) {
            float *sg = tab + (((size_t)l * 2 + mx) * 2 + 0) * dim;
            float *cc = tab + (((size_t)l * 2 + mx) * 2 + 1) * dim;
            if (!gw[mx]) { free(tab); return 0; }
            for (int i = 0; i < dim; i++) {
                float g = gw[mx][i];
                float s1 = 1.0f / (1.0f + expf(-g));
                sg[i] = s1;
                cc[i] = sqrtf((1.0f + s1) / (1.0f + expf(g)));
            }
        }
    }
    g_mix.owner = m; g_mix.n_layers = c->n_layers; g_mix.dim = dim; g_mix.tab = tab;
    return 1;
}

/* ERGO_MIX fast path: precomputed sigmoid/sqrt tables.
 * out may alias aux (in-place residual update). */
static void ergo_mix_fast(float *out, const float *branch_input,
                          const float *aux, const float *norm_w,
                          const float *sg, const float *cc,
                          int dim, float eps)
{
    float inv = 1.0f / sqrtf(ergo_sumsq(branch_input, dim) / dim + eps);
    for (int i = 0; i < dim; i++) {
        float norm_val = branch_input[i] * inv * norm_w[i];
        out[i] = norm_val * sg[i] + aux[i] * cc[i];
    }
}

/* ERGO_MIX: gated residual mix (scalar fallback)
 *
 * From ds4 ergo.metal ERGO_MIX kernel:
 *   g = gate_w[i]       (pre-stored per-dim scalar)
 *   branch = sigmoid(g) = 1/(1+exp(-g))
 *   norm = RMSNorm(branch_input, norm_w)
 *   out = norm * branch + aux * sqrt((1+branch) / (1+exp(g)))
 */
static void ergo_mix(float *out, const float *branch_input,
                     const float *aux,       /* residual stream */
                     const float *norm_w,
                     const float *gate_w,
                     int dim, float eps)
{
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) sum += branch_input[i] * branch_input[i];
    float inv = 1.0f / sqrtf(sum / dim + eps);

    for (int i = 0; i < dim; i++) {
        float norm_val = branch_input[i] * inv * norm_w[i];
        float g = gate_w[i];
        float sg = 1.0f / (1.0f + expf(-g));  /* sigmoid(g) */
        out[i] = norm_val * sg + aux[i] * sqrtf((1.0f + sg) / (1.0f + expf(g)));
    }
}

/* ERGO_MIX, llama.cpp-converter style (cfg->ergo_prebaked_gates).
 *
 * conversion/ergo.py bakes the sigmoid gate into the weights, so there is no
 * per-token expf/sqrt at all:
 *   post_norm   = norm * sigmoid(w)                       (the branch gate)
 *   resid_scale = sqrt(1+sigmoid(w)) * exp(-0.5*softplus(w))
 * and the forward does the plain   out = post_norm(branch) + aux * resid_scale.
 * post_norm and resid_scale are the F32 vectors the ds4 path calls
 * norm_w and gate_w respectively (same layer_weights slots). */
static void ergo_mix_prebaked(float *out, const float *branch_input,
                              const float *aux, const float *post_norm,
                              const float *resid_scale, int dim, float eps)
{
    float sum = 0.0f;
    for (int i = 0; i < dim; i++) sum += branch_input[i] * branch_input[i];
    float inv = 1.0f / sqrtf(sum / dim + eps);
    for (int i = 0; i < dim; i++)
        out[i] = branch_input[i] * inv * post_norm[i] + aux[i] * resid_scale[i];
}

/* Ergo MoE routing: single-pass top-K with insertion sort.
 * Sigmoid is only computed for the K selected experts. */
static void ergo_route(const float *logits, const float *bias,
                       int n_expert, int n_used,
                       int *ids, float *weights, float scale)
{
    float top_v[16];
    int cnt = 0;
    for (int i = 0; i < n_expert; i++) {
        float v = logits[i] + bias[i];
        if (cnt == n_used && !(v > top_v[cnt - 1])) continue;
        int j = (cnt < n_used) ? cnt++ : cnt - 1;
        while (j > 0 && v > top_v[j - 1]) {
            top_v[j] = top_v[j - 1]; ids[j] = ids[j - 1]; j--;
        }
        top_v[j] = v; ids[j] = i;
    }
    /* Sigmoid only for the K selected experts */
    float sum = 0.0f;
    for (int k = 0; k < n_used; k++) {
        weights[k] = 1.0f / (1.0f + expf(-logits[ids[k]]));
        sum += weights[k];
    }
    float sc = scale / sum;
    for (int k = 0; k < n_used; k++) weights[k] *= sc;
}

/* ---- temporary prefill phase profiler (PICOLM_ERGO_PROF) ---- */
double ergo_prof_acc[8];
static int ergo_prof_on = -1;
#define ERGO_PROF_T(i, t0) do { if (ergo_prof_on) ergo_prof_acc[i] += get_time_ms() - (t0); } while (0)

/* Dense FFN (block 0 only): up -> ReLU^2 -> down */
static void ergo_dense_ffn(const layer_weights_t *lw, run_state_t *s,
                           const float *input, float *out,
                           int dim, int n_ffn)
{
    matmul(s->hb, input, lw->ffn_up, dim, n_ffn, lw->type_ffn_up);
    relu2(s->hb, n_ffn);
    matmul(out, s->hb, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
}

/* Ergo MoE FFN (blocks 1-63)
 * Shared expert: up -> ReLU^2 -> down -> RMSNorm(shexp_norm)
 * Routed experts: up(IQ2_XXS) -> ReLU^2 -> down(Q2_K) -> RMSNorm(exp_norm[e])
 * Weighted sum of routed + shared
 */
static void ergo_moe_ffn(const model_t *m, const layer_weights_t *lw,
                         run_state_t *s, const float *input,
                         float *out, int dim, int n_ff_exp,
                         int n_expert, int n_expert_used,
                         float expert_scale)
{
    /* 1. Router */
    double _t0 = ergo_prof_on ? get_time_ms() : 0;
    float *logits = s->expert_logits;
    matmul(logits, input, lw->ffn_gate_inp, dim, n_expert, lw->type_ffn_gate_inp);
    ERGO_PROF_T(4, _t0);

    /* 2. Route: top-K selection with bias */
    int sel[16];
    float wts[16];
    ergo_route(logits, (const float *)lw->exp_probs_b,
               n_expert, n_expert_used, sel, wts, expert_scale);

    /* 3. Shared expert: up -> ReLU^2 -> down -> RMSNorm(shexp_norm) */
    _t0 = ergo_prof_on ? get_time_ms() : 0;
    matmul(s->hb, input, lw->ffn_up_shexp, dim, dim, lw->type_ffn_up_shexp);
    relu2(s->hb, dim);
    matmul(out, s->hb, lw->ffn_down_shexp, dim, dim, lw->type_ffn_down_shexp);
    ERGO_PROF_T(5, _t0);

    /* RMSNorm with shared expert norm */
    {
        const float *snw = (const float *)lw->ffn_shexp_norm;
        float sum = 0.0f;
        for (int i = 0; i < dim; i++) sum += out[i] * out[i];
        float inv = 1.0f / sqrtf(sum / dim + m->config.rms_norm_eps);
        for (int i = 0; i < dim; i++) out[i] = out[i] * inv * snw[i];
    }

    /* 4. Per-expert processing */
    /* Expert up: [dim, n_ff_exp, n_expert] IQ2_XXS
     * Expert down: [n_ff_exp, dim, n_expert] Q2_K
     * Expert norm: [dim, n_expert] F32
     */
    const size_t up_stride = (size_t)n_ff_exp * gguf_type_row_size(lw->type_ffn_up_exps, dim);
    const size_t down_stride = (size_t)dim * gguf_type_row_size(lw->type_ffn_down_exps, n_ff_exp);
    const float *exp_norm_base = (const float *)lw->ffn_exp_norm;  /* [dim][n_expert] */

    for (int k = 0; k < n_expert_used; k++) {
        if (wts[k] == 0.0f) continue;
        int e = sel[k];

        _t0 = ergo_prof_on ? get_time_ms() : 0;
        const void *up_w = (const uint8_t *)lw->ffn_up_exps + (size_t)e * up_stride;
        const void *down_w = (const uint8_t *)lw->ffn_down_exps + (size_t)e * down_stride;
        const float *e_norm_w = exp_norm_base + (size_t)e * dim;

        /* up projection: dim -> n_ff_exp */
        matmul(s->hb_exp, input, up_w, dim, n_ff_exp, lw->type_ffn_up_exps);
        /* ReLU^2 */
        relu2(s->hb_exp, n_ff_exp);
        ERGO_PROF_T(6, _t0);
        _t0 = ergo_prof_on ? get_time_ms() : 0;
        /* down projection: n_ff_exp -> dim */
        matmul(s->hb2_exp, s->hb_exp, down_w, n_ff_exp, dim, lw->type_ffn_down_exps);
        ERGO_PROF_T(7, _t0);

        /* RMSNorm with per-expert norm weights, then weighted accumulate */
        {
            float sum = 0.0f;
            for (int i = 0; i < dim; i++) sum += s->hb2_exp[i] * s->hb2_exp[i];
            float inv = 1.0f / sqrtf(sum / dim + m->config.rms_norm_eps);
            for (int i = 0; i < dim; i++) {
                out[i] += s->hb2_exp[i] * inv * e_norm_w[i] * wts[k];
            }
        }
    }
}


/* ------------------------------------------------------------- */
/*  Batched MoE FFN for prefill                                    */
/* ------------------------------------------------------------- */
/* The shared expert and the router are the same weights for every token, so
 * during prefill they must be issued as one batched GEMM over the whole token
 * block (matmul_batch) instead of one GEMV per token: previously the shared
 * expert re-read 2 x 134 MB of bf16 weights once per token, and at 15 tokens
 * that alone was ~27% of prefill. The routed experts still route per token
 * (top-K differs), but they now go through the IQ2_XXS / Q2_K table GEMMs.
 *
 * xb_batch[n_tokens][dim] holds the FFN input (already RMSNormed).
 * out_batch[n_tokens][dim] receives the rounded FFN branch output. */
static int ergo_moe_ffn_prefill(const model_t *m, const layer_weights_t *lw,
                                run_state_t *s, const float *xb_batch,
                                float *out_batch, int n_tokens, int dim,
                                int n_ff_exp, int n_expert, int n_expert_used,
                                float expert_scale)
{
    const float eps = m->config.rms_norm_eps;
    /* Scratch: router logits, shared-expert hidden, shared out. */
    float *logits = (float *)malloc((size_t)n_tokens * n_expert * sizeof(float));
    float *sh_up  = (float *)malloc((size_t)n_tokens * dim * sizeof(float));
    if (!logits || !sh_up) { free(logits); free(sh_up); return 0; }

    /* 1. Batched router */
    double _t0 = ergo_prof_on ? get_time_ms() : 0;
    matmul_batch(logits, xb_batch, n_tokens, lw->ffn_gate_inp, dim, n_expert,
                 lw->type_ffn_gate_inp);
    ERGO_PROF_T(4, _t0);

    /* 2. Route each token */
    int sel[16]; float wts[16];
    int *all_sel = (int *)malloc((size_t)n_tokens * n_expert_used * sizeof(int));
    float *all_wts = (float *)malloc((size_t)n_tokens * n_expert_used * sizeof(float));
    if (!all_sel || !all_wts) { free(logits); free(sh_up); free(all_sel); free(all_wts); return 0; }
    for (int bi = 0; bi < n_tokens; bi++) {
        ergo_route(logits + (size_t)bi * n_expert, (const float *)lw->exp_probs_b,
                   n_expert, n_expert_used, sel, wts, expert_scale);
        memcpy(all_sel + (size_t)bi * n_expert_used, sel, (size_t)n_expert_used * sizeof(int));
        memcpy(all_wts + (size_t)bi * n_expert_used, wts, (size_t)n_expert_used * sizeof(float));
    }

    /* 3. Batched shared expert: up -> ReLU^2 -> down -> RMSNorm, per token. */
    _t0 = ergo_prof_on ? get_time_ms() : 0;
    matmul_batch(sh_up, xb_batch, n_tokens, lw->ffn_up_shexp, dim, dim, lw->type_ffn_up_shexp);
    for (int bi = 0; bi < n_tokens; bi++) relu2(sh_up + (size_t)bi * dim, dim);
    matmul_batch(out_batch, sh_up, n_tokens, lw->ffn_down_shexp, dim, dim, lw->type_ffn_down_shexp);
    ERGO_PROF_T(5, _t0);
    {
        const float *snw = (const float *)lw->ffn_shexp_norm;
        for (int bi = 0; bi < n_tokens; bi++) {
            float *o = out_batch + (size_t)bi * dim;
            float sum = 0.0f;
            for (int i = 0; i < dim; i++) sum += o[i] * o[i];
            float inv = 1.0f / sqrtf(sum / dim + eps);
            for (int i = 0; i < dim; i++) o[i] = o[i] * inv * snw[i];
        }
    }

    /* 4. Routed experts, bucketed by expert and issued as ONE batched dispatch.
     *
     * The routed experts used to be computed one (token, expert) pair at a
     * time with matmul(), i.e. a batch-1 GEMV per expert per token, so every
     * expert weight row was decoded once PER TOKEN and the IQ2_XXS / Q2_K
     * table GEMMs never ran for prefill.
     *
     * Here each expert's assigned token rows are gathered into a contiguous
     * slice of `g_in` (expert e occupies [cursor[e], cursor[e]+cnt[e])), then
     * ALL experts' up-projections are issued as one tensor_matmul_batch_multi()
     * call and all down-projections as a second one -- one pool dispatch each
     * for the whole layer instead of ~n_expert*2 per-expert matmul_batch calls.
     * Experts with a single assigned token have no batched GEMM (batch==1) and
     * keep the exact decode-path matmul() GEMV. The per-token routing weight and
     * RMSNorm are applied afterwards, exactly as before. */
    const size_t up_stride = (size_t)n_ff_exp * gguf_type_row_size(lw->type_ffn_up_exps, dim);
    const size_t down_stride = (size_t)dim * gguf_type_row_size(lw->type_ffn_down_exps, n_ff_exp);
    const float *exp_norm_base = (const float *)lw->ffn_exp_norm;  /* [dim][n_expert] */

    int *cnt    = (int *)calloc((size_t)n_expert, sizeof(int));   /* tokens per expert */
    int *cursor = (int *)malloc((size_t)n_expert * sizeof(int));  /* slice start */
    /* owner[q] = token index of gathered row q; slot[q] = its routing slot */
    int *owner  = (int *)malloc((size_t)n_tokens * n_expert_used * sizeof(int));
    int *slot   = (int *)malloc((size_t)n_tokens * n_expert_used * sizeof(int));
    /* qof[bi*n_expert_used + k] = gathered row holding (token,slot k), for
     * in-order accumulation (see the scatter loop). */
    int *qof    = (int *)malloc((size_t)n_tokens * n_expert_used * sizeof(int));
    float *g_in = (float *)malloc((size_t)n_tokens * n_expert_used * dim * sizeof(float));
    float *g_up = (float *)malloc((size_t)n_tokens * n_expert_used * n_ff_exp * sizeof(float));
    float *g_dn = (float *)malloc((size_t)n_tokens * n_expert_used * dim * sizeof(float));
    const int npairs = n_tokens * n_expert_used;
    if (cnt && cursor && owner && slot && qof && g_in && g_up && g_dn) {
        /* count, then prefix-sum the per-expert slice starts */
        for (int bi = 0; bi < n_tokens; bi++)
            for (int k = 0; k < n_expert_used; k++)
                if (all_wts[(size_t)bi * n_expert_used + k] != 0.0f)
                    cnt[all_sel[(size_t)bi * n_expert_used + k]]++;
        int acc = 0;
        for (int e = 0; e < n_expert; e++) { cursor[e] = acc; acc += cnt[e]; }
        int *fill = (int *)malloc((size_t)n_expert * sizeof(int));
        if (fill) {
            memcpy(fill, cursor, (size_t)n_expert * sizeof(int));
            /* gather: put each (token,expert) row into its expert's contiguous slice */
            for (int bi = 0; bi < n_tokens; bi++)
                for (int k = 0; k < n_expert_used; k++) {
                    if (all_wts[(size_t)bi * n_expert_used + k] == 0.0f) continue;
                    int e = all_sel[(size_t)bi * n_expert_used + k];
                    int q = fill[e]++;
                    owner[q] = bi; slot[q] = k; qof[(size_t)bi * n_expert_used + k] = q;
                    memcpy(g_in + (size_t)q * dim, xb_batch + (size_t)bi * dim, (size_t)dim * sizeof(float));
                }
            free(fill);

            mm_bjob_t *jobs = (mm_bjob_t *)malloc((size_t)n_expert * sizeof(mm_bjob_t));
            int nj;

            /* ---- up: dim -> n_ff_exp, all experts in one dispatch ---- */
            _t0 = ergo_prof_on ? get_time_ms() : 0;
            nj = 0;
            for (int e = 0; e < n_expert; e++) {
                int nc = cnt[e]; if (nc < 2) continue;
                int pos = cursor[e];
                jobs[nj++] = (mm_bjob_t){ g_up + (size_t)pos * n_ff_exp, g_in + (size_t)pos * dim,
                                          (const uint8_t *)lw->ffn_up_exps + (size_t)e * up_stride,
                                          nc, dim, n_ff_exp, lw->type_ffn_up_exps };
            }
            if (nj && !tensor_matmul_batch_multi(jobs, nj))
                for (int j = 0; j < nj; j++)
                    matmul_batch(jobs[j].out, jobs[j].x, jobs[j].n_batch, jobs[j].W, jobs[j].n, jobs[j].d, jobs[j].qtype);
            for (int e = 0; e < n_expert; e++)   /* single-token experts: exact GEMV */
                if (cnt[e] == 1) {
                    int pos = cursor[e];
                    matmul(g_up + (size_t)pos * n_ff_exp, g_in + (size_t)pos * dim,
                           (const uint8_t *)lw->ffn_up_exps + (size_t)e * up_stride, dim, n_ff_exp, lw->type_ffn_up_exps);
                }
            ERGO_PROF_T(6, _t0);
            for (int q = 0; q < acc; q++) relu2(g_up + (size_t)q * n_ff_exp, n_ff_exp);

            /* ---- down: n_ff_exp -> dim, all experts in one dispatch ---- */
            _t0 = ergo_prof_on ? get_time_ms() : 0;
            nj = 0;
            for (int e = 0; e < n_expert; e++) {
                int nc = cnt[e]; if (nc < 2) continue;
                int pos = cursor[e];
                jobs[nj++] = (mm_bjob_t){ g_dn + (size_t)pos * dim, g_up + (size_t)pos * n_ff_exp,
                                          (const uint8_t *)lw->ffn_down_exps + (size_t)e * down_stride,
                                          nc, n_ff_exp, dim, lw->type_ffn_down_exps };
            }
            if (nj && !tensor_matmul_batch_multi(jobs, nj))
                for (int j = 0; j < nj; j++)
                    matmul_batch(jobs[j].out, jobs[j].x, jobs[j].n_batch, jobs[j].W, jobs[j].n, jobs[j].d, jobs[j].qtype);
            for (int e = 0; e < n_expert; e++)
                if (cnt[e] == 1) {
                    int pos = cursor[e];
                    matmul(g_dn + (size_t)pos * dim, g_up + (size_t)pos * n_ff_exp,
                           (const uint8_t *)lw->ffn_down_exps + (size_t)e * down_stride, n_ff_exp, dim, lw->type_ffn_down_exps);
                }
            ERGO_PROF_T(7, _t0);
            free(jobs);

            /* ---- scatter: RMSNorm with the expert norm, weight, accumulate ----
             * Accumulate in the original routing-slot order (k ascending) so
             * the float summation order -- and therefore the output -- matches
             * the per-token reference exactly. */
            _t0 = ergo_prof_on ? get_time_ms() : 0;
            for (int bi = 0; bi < n_tokens; bi++) {
                float *out = out_batch + (size_t)bi * dim;
                for (int k = 0; k < n_expert_used; k++) {
                    float wk = all_wts[(size_t)bi * n_expert_used + k];
                    if (wk == 0.0f) continue;
                    int e = all_sel[(size_t)bi * n_expert_used + k];
                    int q = qof[(size_t)bi * n_expert_used + k];
                    const float *e_norm_w = exp_norm_base + (size_t)e * dim;
                    const float *dn = g_dn + (size_t)q * dim;
                    float sum = 0.0f;
                    for (int i = 0; i < dim; i++) sum += dn[i] * dn[i];
                    float inv = 1.0f / sqrtf(sum / dim + eps);
                    for (int i = 0; i < dim; i++) out[i] += dn[i] * inv * e_norm_w[i] * wk;
                }
            }
            ERGO_PROF_T(3, _t0);
            free(cnt); free(cursor); free(owner); free(slot); free(qof);
            free(g_in); free(g_up); free(g_dn);
            free(logits); free(sh_up); free(all_sel); free(all_wts);
            (void)npairs;
            return 1;
        }
    }

    free(cnt); free(cursor); free(owner); free(slot); free(qof);
    free(g_in); free(g_up); free(g_dn);

    /* OOM fallback: per (token, expert) GEMV, the original behaviour. */
    _t0 = ergo_prof_on ? get_time_ms() : 0;
    for (int bi = 0; bi < n_tokens; bi++) {
        const float *input = xb_batch + (size_t)bi * dim;
        float *out = out_batch + (size_t)bi * dim;
        for (int k = 0; k < n_expert_used; k++) {
            float wk = all_wts[(size_t)bi * n_expert_used + k];
            if (wk == 0.0f) continue;
            int e = all_sel[(size_t)bi * n_expert_used + k];
            const void *up_w = (const uint8_t *)lw->ffn_up_exps + (size_t)e * up_stride;
            const void *down_w = (const uint8_t *)lw->ffn_down_exps + (size_t)e * down_stride;
            const float *e_norm_w = exp_norm_base + (size_t)e * dim;
            matmul(s->hb_exp, input, up_w, dim, n_ff_exp, lw->type_ffn_up_exps);
            relu2(s->hb_exp, n_ff_exp);
            matmul(s->hb2_exp, s->hb_exp, down_w, n_ff_exp, dim, lw->type_ffn_down_exps);
            float sum = 0.0f;
            for (int i = 0; i < dim; i++) sum += s->hb2_exp[i] * s->hb2_exp[i];
            float inv = 1.0f / sqrtf(sum / dim + eps);
            for (int i = 0; i < dim; i++) out[i] += s->hb2_exp[i] * inv * e_norm_w[i] * wk;
        }
    }
    ERGO_PROF_T(3, _t0);

    free(logits); free(sh_up); free(all_sel); free(all_wts);
    return 1;
}

/* ------------------------------------------------------------- */
/*  Batched Ergo prefill: batched attention + per-token MoE FFN    */
/* ------------------------------------------------------------- */
typedef struct {
    float *out, *x;
    const float *w;
    int dim;
    float eps;
} batch_rmsnorm_ctx_t;

static void batch_rmsnorm_task_ergo(int idx, void *ctxp) {
    batch_rmsnorm_ctx_t *ctx = (batch_rmsnorm_ctx_t *)ctxp;
    rmsnorm(ctx->out + (size_t)idx * ctx->dim, ctx->x + (size_t)idx * ctx->dim,
            ctx->w, ctx->dim, ctx->eps);
}

float *model_forward_prefill_ergo(model_t *m, const int *tokens,
                                         int n_tokens, int start_pos,
                                         volatile int *interrupt)
{
    (void)interrupt;
    const model_config_t *c = &m->config;
    const model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    int dim = c->n_embd;
    int n_heads = c->n_heads;
    int n_kv_heads = c->n_kv_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int qkv_dim = q_dim + 2 * kv_dim;
    int n_ffn = c->n_ffn;
    int seq_len = c->max_seq_len;
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : head_dim;
    int half_dim = rope_dim / 2;

    /* Bounds check */
    if (start_pos + n_tokens > c->max_seq_len) {
        n_tokens = c->max_seq_len - start_pos;
        if (n_tokens <= 0) return s->logits;
    }
    if (!kv_mirror_ensure(m)) return NULL;

    if (ergo_prof_on < 0) ergo_prof_on = getenv("PICOLM_ERGO_PROF") ? 1 : 0;
    double _p_all = ergo_prof_on ? get_time_ms() : 0;
    const int prebaked = c->ergo_prebaked_gates;

    /* Batch buffers: x_batch, xb_batch (rmsnorm out / matmul io),
     * xb2_batch (attn out / ffn out), q_batch (fused QKV)
     *
     * matmul_batch writes output with stride = d (output dim), so all
     * buffers that receive matmul_batch output must use stride = dim.
     * q_batch is special: it holds QKV (stride = qkv_dim) and is NOT
     * written by matmul_batch's output path.
     */
    size_t bs = (size_t)n_tokens;
    float *x_batch = (float *)malloc(bs * dim * sizeof(float) * 3);
    if (!x_batch) { fprintf(stderr, "OOM: Ergo prefill batch\n"); exit(1); }
    float *xb_batch = x_batch + bs * dim;
    float *xb2_batch = xb_batch + bs * dim;
    /* q_batch has stride qkv_dim (larger than dim) */
    float *q_batch = (float *)malloc(bs * qkv_dim * sizeof(float));
    if (!q_batch) { free(x_batch); fprintf(stderr, "OOM: Ergo prefill q_batch\n"); exit(1); }

    /* 1. Embedding lookup (batched) */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        for (int bi = 0; bi < n_tokens; bi++) {
            const void *embd_row = (const uint8_t *)w->token_embd + (size_t)tokens[bi] * row_bytes;
            dequantize_row(embd_row, x_batch + bi * dim, dim, w->type_token_embd);
        }
    }

    /* 2. Layer loop */
    for (int li = 0; li < c->n_layers; li++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(li);
#else
        int l = li;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            BENCH_LAYER_END(l, 1);
            continue;
        }
#endif

        int n_swa = c->n_swa_layer[l];
        double _pt = ergo_prof_on ? get_time_ms() : 0;

        /* ---- Attention branch ---- */

        /* Batched RMSNorm */
        {
            batch_rmsnorm_ctx_t rctx = { xb_batch, x_batch, s->attn_norm_w[l], dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, batch_rmsnorm_task_ergo, &rctx);
        }

        /* Batched fused QKV projection */
        tensor_set_repacked(NULL);
        matmul_batch(q_batch, xb_batch, n_tokens, lw->attn_qkv, dim, qkv_dim, lw->type_attn_qkv);
        tensor_set_repacked(NULL);
        ERGO_PROF_T(0, _pt); _pt = ergo_prof_on ? get_time_ms() : 0;

        /* Per-token: Q/K RMSNorm + RoPE + KV store */
        {
            const float *q_norm_w = (const float *)lw->attn_q_norm;
            const float *k_norm_w = (const float *)lw->attn_k_norm;
            float eps = c->rms_norm_eps;
            uint8_t *kcl = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
            uint8_t *vcl = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;

            for (int bi = 0; bi < n_tokens; bi++) {
                int pos = start_pos + bi;
                float *qkv = q_batch + bi * qkv_dim;
                float *q_ptr = qkv;
                float *k_ptr = qkv + q_dim;
                float *v_ptr = qkv + q_dim + kv_dim;

                /* Per-head Q RMSNorm */
                for (int h = 0; h < n_heads; h++) {
                    float *qh = q_ptr + h * head_dim;
                    float sum = 0.0f;
                    for (int i = 0; i < head_dim; i++) sum += qh[i] * qh[i];
                    float inv = 1.0f / sqrtf(sum / head_dim + eps);
                    for (int i = 0; i < head_dim; i++)
                        qh[i] = qh[i] * inv * q_norm_w[i];
                }
                /* Per-head K RMSNorm */
                for (int h = 0; h < n_kv_heads; h++) {
                    float *kh = k_ptr + h * head_dim;
                    float sum = 0.0f;
                    for (int i = 0; i < head_dim; i++) sum += kh[i] * kh[i];
                    float inv = 1.0f / sqrtf(sum / head_dim + eps);
                    for (int i = 0; i < head_dim; i++)
                        kh[i] = kh[i] * inv * k_norm_w[i];
                }

                /* RoPE on SWA layers only */
                if (n_swa > 0) {
                    const float *cos_pos = s->rope_cos + (size_t)pos * half_dim;
                    const float *sin_pos = s->rope_sin + (size_t)pos * half_dim;
                    rope(q_ptr, k_ptr, head_dim, n_heads, n_kv_heads,
                         cos_pos, sin_pos, c->rope_type, half_dim);
                }

                /* Store K */
                uint8_t *kp = kcl + (size_t)pos * s->kv_row_size_k;
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    float *k_head = k_ptr + hkv * head_dim;
                    uint16_t *kf = (uint16_t *)(kp + hkv * s->kv_head_stride_k);
                    for (int d2 = 0; d2 < head_dim; d2++)
                        kf[d2] = fp32_to_fp16(k_head[d2]);
                }
                /* Store V */
                uint8_t *vp = vcl + (size_t)pos * s->kv_row_size_v;
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    float *v_head = v_ptr + hkv * head_dim;
                    uint16_t *vf = (uint16_t *)(vp + hkv * s->kv_head_stride_v);
                    for (int d2 = 0; d2 < head_dim; d2++)
                        vf[d2] = fp32_to_fp16(v_head[d2]);
                }
            }
        }

        /* Compact Q from QKV for batch_attention_layer */
        /* q_batch has stride qkv_dim; extract Q portion to xb2_batch with stride q_dim */
        for (int bi = 0; bi < n_tokens; bi++)
            memcpy(xb2_batch + bi * q_dim, q_batch + bi * qkv_dim, q_dim * sizeof(float));

        /* Batched attention: output to xb_batch (reuse, has stride space) */
        memset(xb_batch, 0, (size_t)n_tokens * q_dim * sizeof(float));
        batch_attention_layer(xb_batch, xb2_batch,
                              s->key_cache + (size_t)l * seq_len * s->kv_row_size_k,
                              s->val_cache + (size_t)l * seq_len * s->kv_row_size_v,
                              n_tokens, start_pos,
                              n_heads, n_kv_heads, head_dim,
                              q_dim, s->kv_type_k, s->kv_type_v,
                              s->kv_row_size_k, s->kv_row_size_v,
                              s->kv_head_stride_k, s->kv_head_stride_v,
                              1.0f / sqrtf((float)head_dim),
                              n_swa);

        /* Batched output projection: [q_dim, dim] */
        tensor_set_repacked(NULL);
        matmul_batch(xb2_batch, xb_batch, n_tokens, lw->attn_output, q_dim, dim, lw->type_attn_output);
        ERGO_PROF_T(1, _pt); _pt = ergo_prof_on ? get_time_ms() : 0;

        /* ERGO_MIX: per-token */
        {
            const float *norm_w = (const float *)lw->post_attn_norm;
            const float *gate_w = (const float *)lw->attn_residual;
            for (int bi = 0; bi < n_tokens; bi++) {
                if (prebaked)
                    ergo_mix_prebaked(x_batch + bi * dim, xb2_batch + bi * dim,
                                      x_batch + bi * dim, norm_w, gate_w, dim, c->rms_norm_eps);
                else
                    ergo_mix(x_batch + bi * dim, xb2_batch + bi * dim,
                             x_batch + bi * dim, norm_w, gate_w, dim, c->rms_norm_eps);
            }
        }

        /* ---- FFN branch ---- */

        /* Batched RMSNorm before FFN */
        {
            const float *ffn_norm_w = s->post_attn_norm_w[l]; /* fallback */
            if (lw->ffn_input_norm) {
                if (lw->type_ffn_input_norm == GGUF_TYPE_F32) {
                    ffn_norm_w = (const float *)lw->ffn_input_norm;
                } else {
                    dequantize_row(lw->ffn_input_norm, s->hb, dim, lw->type_ffn_input_norm);
                    ffn_norm_w = s->hb;
                }
            }
            batch_rmsnorm_ctx_t rctx = { xb_batch, x_batch, ffn_norm_w, dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, batch_rmsnorm_task_ergo, &rctx);
        }

        /* FFN: batched shared expert + router, per-token routed experts */
        ERGO_PROF_T(2, _pt); _pt = ergo_prof_on ? get_time_ms() : 0;
        if (li == 0) {
            for (int bi = 0; bi < n_tokens; bi++)
                ergo_dense_ffn(lw, s, xb_batch + (size_t)bi * dim, xb2_batch + (size_t)bi * dim, dim, n_ffn);
        } else if (!ergo_moe_ffn_prefill(m, lw, s, xb_batch, xb2_batch, n_tokens,
                                         dim, c->n_ff_exp, c->n_expert, c->n_expert_used,
                                         c->ergo_expert_scale)) {
            /* OOM fallback: the original per-token path. */
            for (int bi = 0; bi < n_tokens; bi++)
                ergo_moe_ffn(m, lw, s, xb_batch + (size_t)bi * dim, xb2_batch + (size_t)bi * dim,
                             dim, c->n_ff_exp, c->n_expert, c->n_expert_used,
                             c->ergo_expert_scale);
        }

        _pt = ergo_prof_on ? get_time_ms() : 0;
        /* ERGO_MIX: per-token for FFN residual */
        {
            const float *norm_w = (const float *)lw->post_ffn_norm;
            const float *gate_w = (const float *)lw->ffn_residual;
            for (int bi = 0; bi < n_tokens; bi++) {
                if (prebaked)
                    ergo_mix_prebaked(x_batch + bi * dim, xb2_batch + bi * dim,
                                      x_batch + bi * dim, norm_w, gate_w, dim, c->rms_norm_eps);
                else
                    ergo_mix(x_batch + bi * dim, xb2_batch + bi * dim,
                             x_batch + bi * dim, norm_w, gate_w, dim, c->rms_norm_eps);
            }
        }

        BENCH_LAYER_END(l, 1);

#ifdef PICOLM_VIZ
        for (int t = 0; t < n_tokens; t++)
            viz_push_row(l, start_pos + t, x_batch + (size_t)t * dim, dim);
#endif
    }

    /* 3. Output: last token's hidden state -> logits */
    {
        float *last_x = x_batch + (n_tokens - 1) * dim;
        rmsnorm(s->xb, last_x, s->output_norm_w, dim, c->rms_norm_eps);
        matmul(s->logits, s->xb, w->output, dim, c->vocab_size, w->type_output);
    }

    if (ergo_prof_on) {
        double tot = get_time_ms() - _p_all;
        double sum = 0; int i;
        static const char *nm[8] = { "attn qkv gemm", "attn out gemm", "attn rmsnorm+rope+attn+mix", "ffn total",
                                     "  router", "  shared expert", "  routed up (iq2_xxs)", "  routed down (q2_k)" };
        for (i = 0; i < 8; i++) sum += ergo_prof_acc[i];
        fprintf(stderr, "[ERGO-PROF] n_tokens=%d layers=%d total=%.0f ms (%.1f ms/layer)\n", n_tokens, c->n_layers, tot, tot / c->n_layers);
        for (i = 0; i < 8; i++) fprintf(stderr, "  %-32s %9.1f ms  %5.1f%%\n", nm[i], ergo_prof_acc[i], 100.0 * ergo_prof_acc[i] / tot);
        memset(ergo_prof_acc, 0, sizeof ergo_prof_acc);
    }

    free(x_batch);
    free(q_batch);
    return s->logits;
}


/* ------------------------------------------------------------- */
/*  Main Ergo forward pass                                            */
/* ------------------------------------------------------------- */
float *model_forward_ergo(model_t *m, int token, int pos)
{
    const model_config_t *c = &m->config;
    const model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    int dim = c->n_embd;
    int n_heads = c->n_heads;
    int n_kv_heads = c->n_kv_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int qkv_dim = q_dim + 2 * kv_dim;  /* fused Q+K+V */
    int n_ffn = c->n_ffn;

    /* Bounds check */
    if (pos >= c->max_seq_len) {
        fprintf(stderr, "WARN: model_forward_ergo pos=%d >= max_seq_len=%d\n",
                pos, c->max_seq_len);
        return s->logits;
    }

    /* Ensure the CPU KV mirror exists */
    if (!kv_mirror_ensure(m)) return NULL;

    /* llama.cpp-converted GGUFs pre-bake the ERGO_MIX sigmoid into the weights,
     * so there are no runtime sigmoid tables to build. */
    const int prebaked = c->ergo_prebaked_gates;
    /* Precompute ERGO_MIX tables (sigmoid + sqrt, per layer/mix) */
    const int mix_ok = prebaked ? 0 : ergo_mix_tables_ensure(m);

    /* 1. Embedding lookup */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        const void *embd_row = (const uint8_t *)w->token_embd + (size_t)token * row_bytes;
        dequantize_row(embd_row, s->x, dim, w->type_token_embd);
    }

    /* 2. Layer loop */
    for (int li = 0; li < c->n_layers; li++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(li);
#else
        int l = li;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            viz_push_row(l, pos, s->x, dim);
            BENCH_LAYER_END(l, 0);
            continue;
        }
#endif

        /* ---- Attention branch ---- */

        /* RMSNorm + fused QKV projection */
        rmsnorm(s->xb, s->x, s->attn_norm_w[l], dim, c->rms_norm_eps);
        matmul(s->q, s->xb, lw->attn_qkv, dim, qkv_dim, lw->type_attn_qkv);

        /* Split Q, K, V from fused output */
        float *q = s->q;
        float *k = s->q + q_dim;
        float *v = s->q + q_dim + kv_dim;

        /* Per-head Q/K RMSNorm */
        {
            const float *q_norm_w = (const float *)lw->attn_q_norm;
            const float *k_norm_w = (const float *)lw->attn_k_norm;
            float eps = c->rms_norm_eps;
            for (int h = 0; h < n_heads; h++)
                ergo_head_rmsnorm(q + (size_t)h * head_dim, q_norm_w, head_dim, eps);
            for (int h = 0; h < n_kv_heads; h++)
                ergo_head_rmsnorm(k + (size_t)h * head_dim, k_norm_w, head_dim, eps);
        }

        /* RoPE: only applied on SWA layers.
         * Global attention layers skip RoPE entirely. */
        {
            int n_swa = c->n_swa_layer[l];
            if (n_swa > 0) {
                int rope_dim = (c->rope_dim > 0) ? c->rope_dim : head_dim;
                int half_dim = rope_dim / 2;
                const float *cos_pos = s->rope_cos + (size_t)pos * half_dim;
                const float *sin_pos = s->rope_sin + (size_t)pos * half_dim;
                rope(q, k, head_dim, n_heads, n_kv_heads,
                     cos_pos, sin_pos, c->rope_type, half_dim);
            }

            /* Store K and V to KV cache */
            {
                uint8_t *key_pos = s->key_cache + (size_t)l * s->kv_row_size_k * c->max_seq_len + (size_t)pos * s->kv_row_size_k;
                uint8_t *val_pos = s->val_cache + (size_t)l * s->kv_row_size_v * c->max_seq_len + (size_t)pos * s->kv_row_size_v;
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    float *k_head = k + hkv * head_dim;
                    uint16_t *kf = (uint16_t *)(key_pos + hkv * s->kv_head_stride_k);
                    for (int d = 0; d < head_dim; d++) kf[d] = fp32_to_fp16(k_head[d]);
                }
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    float *v_head = v + hkv * head_dim;
                    uint16_t *vf = (uint16_t *)(val_pos + hkv * s->kv_head_stride_v);
                    for (int d = 0; d < head_dim; d++) vf[d] = fp32_to_fp16(v_head[d]);
                }
            }

            /* Attention with optional sliding window */
            attn_group_ctx_t gctx;
            gctx.kv_mul = n_heads / n_kv_heads;
            gctx.kv_h = 0;
            gctx.head_dim = head_dim;
            gctx.pos = pos;
            gctx.kv_type_k = s->kv_type_k;
            gctx.kv_type_v = s->kv_type_v;
            gctx.kv_row_size_k = s->kv_row_size_k;
            gctx.kv_row_size_v = s->kv_row_size_v;
            gctx.kv_head_stride_k = s->kv_head_stride_k;
            gctx.kv_head_stride_v = s->kv_head_stride_v;
            gctx.kcache = s->key_cache + (size_t)l * s->kv_row_size_k * c->max_seq_len;
            gctx.vcache = s->val_cache + (size_t)l * s->kv_row_size_v * c->max_seq_len;
            gctx.q = q;
            gctx.xb = s->xb;
            gctx.n_kv_heads = n_kv_heads;
            gctx.kv_hadamard_k = 0;
            gctx.kv_hadamard_v = 0;
            gctx.kv_hadamard_size = 0;
            gctx.attn_scale = 1.0f / sqrtf((float)head_dim);
            gctx.n_swa = n_swa;
            attention_decode(&gctx);
        }

        /* Output projection: xb -> xb2 */
        matmul(s->xb2, s->xb, lw->attn_output, q_dim, dim, lw->type_attn_output);

        /* ERGO_MIX residual for attention */
        if (prebaked)
            ergo_mix_prebaked(s->x, s->xb2, s->x,
                              (const float *)lw->post_attn_norm,
                              (const float *)lw->attn_residual,
                              dim, c->rms_norm_eps);
        else if (mix_ok)
            ergo_mix_fast(s->x, s->xb2, s->x, (const float *)lw->post_attn_norm,
                          g_mix.tab + (((size_t)l * 2 + 0) * 2 + 0) * dim,
                          g_mix.tab + (((size_t)l * 2 + 0) * 2 + 1) * dim,
                          dim, c->rms_norm_eps);
        else
            ergo_mix(s->x, s->xb2, s->x,
                     (const float *)lw->post_attn_norm,
                     (const float *)lw->attn_residual,
                     dim, c->rms_norm_eps);

        /* ---- FFN branch ---- */

        /* RMSNorm before FFN (ffn_norm.weight -> ffn_input_norm in layer_weights_t) */
        {
            const float *ffn_norm_w = s->post_attn_norm_w[l]; /* fallback */
            if (lw->ffn_input_norm) {
                if (lw->type_ffn_input_norm == GGUF_TYPE_F32) {
                    ffn_norm_w = (const float *)lw->ffn_input_norm;
                } else {
                    dequantize_row(lw->ffn_input_norm, s->hb, dim, lw->type_ffn_input_norm);
                    ffn_norm_w = s->hb;
                }
            }
            rmsnorm(s->xb, s->x, ffn_norm_w, dim, c->rms_norm_eps);
        }
        if (li == 0) {
            /* Dense FFN for block 0 */
            ergo_dense_ffn(lw, s, s->xb, s->xb2, dim, n_ffn);
        } else {
            /* MoE FFN for blocks 1-63 */
            ergo_moe_ffn(m, lw, s, s->xb, s->xb2,
                         dim, c->n_ff_exp,
                         c->n_expert, c->n_expert_used,
                         c->ergo_expert_scale);
        }

        /* ERGO_MIX residual for FFN */
        if (prebaked)
            ergo_mix_prebaked(s->x, s->xb2, s->x,
                              (const float *)lw->post_ffn_norm,
                              (const float *)lw->ffn_residual,
                              dim, c->rms_norm_eps);
        else if (mix_ok)
            ergo_mix_fast(s->x, s->xb2, s->x, (const float *)lw->post_ffn_norm,
                          g_mix.tab + (((size_t)l * 2 + 1) * 2 + 0) * dim,
                          g_mix.tab + (((size_t)l * 2 + 1) * 2 + 1) * dim,
                          dim, c->rms_norm_eps);
        else
            ergo_mix(s->x, s->xb2, s->x,
                     (const float *)lw->post_ffn_norm,
                     (const float *)lw->ffn_residual,
                     dim, c->rms_norm_eps);

        BENCH_LAYER_END(l, g_is_prefill);

#ifdef PICOLM_VIZ
        viz_push_row(l, pos, s->x, dim);
#endif
    }

    /* 3. Output norm + logits */
    {
        rmsnorm(s->xb, s->x, s->output_norm_w, dim, c->rms_norm_eps);
        matmul(s->logits, s->xb, w->output, dim, c->vocab_size, w->type_output);
    }

    return s->logits;
}
