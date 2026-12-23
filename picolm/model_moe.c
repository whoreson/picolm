#include "model.h"
#include "tensor.h"
#include "quant.h"
#include "model_internal.h"

#include <string.h>
#include <stdlib.h>
#include <math.h>
#include <stdio.h>

/* aligned_alloc fallback for platforms where it's not declared under -std=c11 */
#ifndef HAVE_ALIGNED_ALLOC
static inline void *picolm_aligned_alloc(size_t align, size_t size) {
#ifdef _WIN32
    return _aligned_malloc(size, align);
#elif defined(PICOLM_DOS)
    /* DOS: no aligned alloc, use standard malloc. 64-byte alignment is advisory. */
    return malloc(size);
#elif defined(__APPLE__) && (defined(__GNUC__) && __GNUC__ < 4)
     /* Apple: no posix_memalign in libSystem before 10.4.8, and not in
      * iPhoneOS 1.x either (GCC 4.0.1 arm-apple-darwin). valloc is in every
      * Darwin libSystem, returns page-aligned memory (>= 64B), free()-able.
      * It's in OS/X 10.6+ I think though. I need an iPhoneOS-specific define
        here. TODO */
    return valloc((size) + (align) - 1);
#elif defined(__osf__)
     /* Tru64 UNIX: no posix_memalign; use valloc (page-aligned, >= 64B) */
    return valloc((size) + (align) - 1);
#else
    void *ptr = NULL;
    if (posix_memalign(&ptr, align, size) != 0) return NULL;
    return ptr;
#endif
}
#define aligned_alloc(align, size) picolm_aligned_alloc(align, size)
#endif

#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef PICOLM_GPU
#include "backend_gpu.h"
#endif


/* Get pointer to expert e's sub-tensor within a 3D expert tensor.
 * For gate_exps [n_embd, n_ff_exp, n_expert]: each expert is [n_embd, n_ff_exp].
 * For down_exps [n_ff_exp, n_embd, n_expert]: each expert is [n_ff_exp, n_embd].
 * GGUF stores dims row-major: dims[0] varies fastest.
 * Expert e starts at: e * dim1 * gguf_type_row_size(type, dim0)
 * (each row has dim0 elements, and there are dim1 rows per expert) */
static const void *get_expert_slice(const void *base, int expert,
                                    int dim0, int dim1, gguf_type_t type) {
    size_t expert_stride = (size_t)dim1 * gguf_type_row_size(type, dim0);
    return (const void *)((const uint8_t *)base + expert * expert_stride);
}

/* Single-token experts in row blocks (moe_forward): slot e < n_used is a routed
 * expert, the last slot the shared expert. Pass 1 computes gate and up rows
 * [r0, r1) of one slot per task, pass 2 down rows [r0, r1); every task streams
 * its own slice of the weights, so all threads read memory in parallel. */
#define MOE_ROWS_MAX 17
typedef struct {
    const block_q8_0 *qx; const float *qx_d;          /* x, Q8_0 */
    const block_q8_K *xk;                             /* x, Q8_K (NULL: no K-quant path) */
    int dim, ffm, blk_gu, blk_dn;
    int ff[MOE_ROWS_MAX];
    const void *gate[MOE_ROWS_MAX], *up[MOE_ROWS_MAX], *down[MOE_ROWS_MAX];
    gguf_type_t tg[MOE_ROWS_MAX], tu[MOE_ROWS_MAX], td[MOE_ROWS_MAX];
    float *gu;                                        /* [slots][2][ffm]: gate, then up */
    const block_q8_0 *dq[MOE_ROWS_MAX];                /* down input per slot, Q8_0 */
    const block_q8_K *dk[MOE_ROWS_MAX];                /* down input per slot, Q8_K */
    const float *dqd[MOE_ROWS_MAX];
    float *out;                                       /* [slots][dim] */
} moe_rows_ctx;

/* out[r0..r1) = rows r0..r1 of W . x. K-quant weights with a Q8_K x use the
 * integer K-quant dots (~6x the throughput of the float vec_dot that
 * matmul_q8_seq falls back to for them); anything else goes through
 * matmul_q8_seq with the Q8_0 x. */
static void moe_rows_dot(float *out, const void *W, gguf_type_t t, int n, int r0, int r1,
                         const block_q8_K *xk, const block_q8_0 *qx, const float *qx_d) {
    const size_t rb = gguf_type_row_size(t, n);
    const uint8_t *w = (const uint8_t *)W + (size_t)r0 * rb;
    if (xk && n % 256 == 0 && (t == GGUF_TYPE_Q4_K || t == GGUF_TYPE_Q5_K || t == GGUF_TYPE_Q6_K)) {
        for (int r = r0; r < r1; r++, w += rb)
            out[r] = t == GGUF_TYPE_Q4_K ? vec_dot_q4_K_q8_K(w, xk, n)
                   : t == GGUF_TYPE_Q5_K ? vec_dot_q5_K_q8_K(w, xk, n)
                   :                       vec_dot_q6_K_q8_K(w, xk, n);
        return;
    }
    /* IQ grid quants (GLM-4.5-Air IQ2_M-style mixes): integer Q8_K dots */
    if (xk && n % 256 == 0 && (t == GGUF_TYPE_IQ2_XS || t == GGUF_TYPE_IQ2_S || t == GGUF_TYPE_IQ2_XXS ||
                               t == GGUF_TYPE_IQ3_XXS || t == GGUF_TYPE_IQ3_S)) {
        for (int r = r0; r < r1; r++, w += rb)
            out[r] = t == GGUF_TYPE_IQ2_XS  ? vec_dot_iq2_xs_q8_k(w, xk, n)
                   : t == GGUF_TYPE_IQ2_S   ? vec_dot_iq2_s_q8_k(w, xk, n)
                   : t == GGUF_TYPE_IQ2_XXS ? vec_dot_iq2_xxs_q8_k(w, xk, n)
                   : t == GGUF_TYPE_IQ3_XXS ? vec_dot_iq3_xxs_q8_k(w, xk, n)
                   :                          vec_dot_iq3_s_q8_k(w, xk, n);
        return;
    }
    if (t == GGUF_TYPE_IQ4_NL && qx && n % 32 == 0) {
        for (int r = r0; r < r1; r++, w += rb) out[r] = vec_dot_iq4_nl_q8_0(w, qx, n);
        return;
    }
    matmul_q8_seq(out + r0, qx, qx_d, w, n, r1 - r0, t);
}

static void moe_gu_task(int t, void *v) {
    const moe_rows_ctx *c = (const moe_rows_ctx *)v;
    const int per = (c->ffm + c->blk_gu - 1) / c->blk_gu, e = t / per;
    const int r0 = (t % per) * c->blk_gu;
    int r1 = r0 + c->blk_gu; if (r1 > c->ff[e]) r1 = c->ff[e];
    if (r0 >= r1) return;
    float *g = c->gu + (size_t)e * 2 * c->ffm, *u = g + c->ffm;
    moe_rows_dot(g, c->gate[e], c->tg[e], c->dim, r0, r1, c->xk, c->qx, c->qx_d);
    moe_rows_dot(u, c->up[e], c->tu[e], c->dim, r0, r1, c->xk, c->qx, c->qx_d);
}

static void moe_dn_task(int t, void *v) {
    const moe_rows_ctx *c = (const moe_rows_ctx *)v;
    const int per = (c->dim + c->blk_dn - 1) / c->blk_dn, e = t / per;
    const int r0 = (t % per) * c->blk_dn;
    int r1 = r0 + c->blk_dn; if (r1 > c->dim) r1 = c->dim;
    moe_rows_dot(c->out + (size_t)e * c->dim, c->down[e], c->td[e], c->ff[e], r0, r1,
                 c->dk[e], c->dq[e], c->dqd[e]);
}

/* MoE forward pass: router + top-K expert selection + SwiGLU per expert + shared expert.
 * Input: x[n_embd], Output: residual[n_embd] (additive to input) */
/* Optimized MoE forward: pre-quantize x, Q8xQ8 dot products for gate+up,
 * AVX-512 vectorized accumulation. Experts processed in parallel via
 * tensor_parallel_for for multi-threaded generation. */
/* logits_in: router logits computed elsewhere (the GPU decode), else NULL.
 * with_shared = 0 leaves out the shared expert and its gate (the GPU decode
 * runs them). */
/* Top-K routing of one token's router logits (overwritten). Softmax router
 * (Qwen3.5/3.6): softmax, top-K, weights renormalised to sum 1. Sigmoid router
 * with expert bias (glm4moe, as DeepSeek V3 noaux_tc without groups): the bias
 * only steers the selection; the weights are the plain sigmoid scores of the
 * chosen experts, renormalised when expert_weights_norm is set, times
 * expert_weights_scale. */
void moe_route_token(const model_config_t *c, const layer_weights_t *lw, float *logits,
                     int *ids, float *weights, int use_softmax_fn) {
    const int n_expert = c->n_expert, n_used = c->n_expert_used;
    int idx[256];
    if (c->is_glm4moe) {
        float sel[256];
        const float *b = (const float *)lw->exp_probs_b;
        for (int i = 0; i < n_expert; i++) {
            logits[i] = 1.0f / (1.0f + expf(-logits[i]));
            sel[i] = logits[i] + (b ? b[i] : 0.0f);
        }
        for (int i = 0; i < n_expert; i++) idx[i] = i;
        for (int i = 0; i < n_used; i++) {
            int best = i;
            for (int j = i + 1; j < n_expert; j++)
                if (sel[idx[j]] > sel[idx[best]]) best = j;
            { int t = idx[i]; idx[i] = idx[best]; idx[best] = t; }
            ids[i] = idx[i];
            weights[i] = logits[idx[i]];
        }
        float scale = c->glm5_moe_scale > 0.0f ? c->glm5_moe_scale : 1.0f;
        if (c->glm5_moe_norm) {
            float wsum = 0.0f;
            for (int i = 0; i < n_used; i++) wsum += weights[i];
            if (wsum < 6.103515625e-5f) wsum = 6.103515625e-5f;
            scale /= wsum;
        }
        for (int i = 0; i < n_used; i++) weights[i] *= scale;
        return;
    }
    if (use_softmax_fn) softmax(logits, n_expert);   /* the batched path's softmax, kept bit-identical */
    else {
        float max_l = logits[0];
        for (int i = 1; i < n_expert; i++) if (logits[i] > max_l) max_l = logits[i];
        float sum = 0.0f;
        for (int i = 0; i < n_expert; i++) { logits[i] = expf(logits[i] - max_l); sum += logits[i]; }
        float inv_sum = 1.0f / sum;
        for (int i = 0; i < n_expert; i++) logits[i] *= inv_sum;
    }
    for (int i = 0; i < n_expert; i++) idx[i] = i;
    for (int i = 0; i < n_used; i++) {
        int best = i;
        for (int j = i + 1; j < n_expert; j++)
            if (logits[idx[j]] > logits[idx[best]]) best = j;
        { int t = idx[i]; idx[i] = idx[best]; idx[best] = t; }
        ids[i] = idx[i];
        weights[i] = logits[idx[i]];
    }
    float wsum = 0.0f;
    for (int i = 0; i < n_used; i++) wsum += weights[i];
    float inv_wsum = (wsum > 0.0f) ? 1.0f / wsum : 0.0f;
    for (int i = 0; i < n_used; i++) weights[i] *= inv_wsum;
    /* Qwen4: routed-expert weight scale (applied after renormalisation) */
    if (c->is_qwen4 && c->q4_moe_scale != 0.0f && c->q4_moe_scale != 1.0f)
        for (int i = 0; i < n_used; i++) weights[i] *= c->q4_moe_scale;
}

static void moe_forward_impl(model_t *m, run_state_t *s, const float *x, float *residual,
                             const layer_weights_t *lw, const float *logits_in, int with_shared,
                             const int *ids_in, const float *w_in, int n_in) {
    model_config_t *c = &m->config;
    int dim = c->n_embd;
    int n_ff = c->n_ff_exp;
    int n_expert = c->n_expert;
    int n_used = ids_in ? n_in : c->n_expert_used;
    float *logits = s->expert_logits;
    int *ids = s->expert_ids;
    float *weights = s->expert_weights;
    float *moe_out = s->moe_out;
    float *expert_out = NULL;

    /* 2-3. Route: top-K experts and their weights (or the caller's subset) */
    if (ids_in) {
        memcpy(ids, ids_in, (size_t)n_in * sizeof(int));
        memcpy(weights, w_in, (size_t)n_in * sizeof(float));
    } else {
        /* 1. Router: logits = x @ ffn_gate_inp  [n_embd, n_expert] -> [n_expert] */
        if (logits_in) memcpy(logits, logits_in, (size_t)n_expert * sizeof(float));
        else matmul(logits, (float *)x, lw->ffn_gate_inp, dim, n_expert, lw->type_ffn_gate_inp);
        moe_route_token(c, lw, logits, ids, weights, 0);
    }

    /* 5. Pre-quantize input x to Q8_0 ONCE (Phase A + D).
     * All expert gate+up projections reuse this quantized buffer via matmul_q8,
     * saving 16 redundant quantizations per MoE layer. */
    {
        size_t nb = dim / 32;
        block_q8_0 *qx = s->shared_qx;
        float *qx_d = s->shared_qx_d;
        quantize_row_q8_0(x, qx, dim);
        for (size_t bi = 0; bi < nb; bi++) {
            qx_d[bi] = fp16_to_fp32(qx[bi].d);
        }

        gguf_type_t type_gate = lw->type_ffn_gate_exps;
        gguf_type_t type_up = lw->type_ffn_up_exps;
        gguf_type_t type_down = lw->type_ffn_down_exps;

        /* The routed experts and the shared expert in two parallel passes over
         * row blocks (moe_gu_task, moe_dn_task). One task per routed expert left
         * threads idle (8 experts on 6 threads) and the shared expert then ran on
         * one thread: 1.7 ms per layer on Qwen3.6-35B-A3B, ~3x what the weights
         * take to stream. */
        const int has_sh = with_shared && lw->ffn_gate_shexp && lw->ffn_up_shexp && lw->ffn_down_shexp;
        const int ne = n_used + (has_sh ? 1 : 0);
        if (ne > MOE_ROWS_MAX) { fprintf(stderr, "moe_forward: %d experts per token not supported\n", n_used); return; }
        const int sff = has_sh ? c->n_ff_shexp : 0;
        const int ffm = n_ff > sff ? n_ff : sff;
        static float *gu_buf, *out_buf; static uint8_t *dq_buf, *k_buf; static size_t gu_cap, out_cap, dq_cap, k_cap;
        const size_t dq_row = gguf_type_row_size(GGUF_TYPE_Q8_0, ffm), dq_slot = dq_row + (size_t)(ffm / 32 + 1) * sizeof(float);
        if (gu_cap < (size_t)ne * 2 * ffm) { free(gu_buf); gu_buf = (float *)malloc((size_t)ne * 2 * ffm * sizeof(float)); gu_cap = gu_buf ? (size_t)ne * 2 * ffm : 0; }
        if (out_cap < (size_t)ne * dim) { free(out_buf); out_buf = (float *)malloc((size_t)ne * dim * sizeof(float)); out_cap = out_buf ? (size_t)ne * dim : 0; }
        if (dq_cap < (size_t)ne * dq_slot) { free(dq_buf); dq_buf = (uint8_t *)malloc((size_t)ne * dq_slot); dq_cap = dq_buf ? (size_t)ne * dq_slot : 0; }
        const size_t xk_bytes = (size_t)(dim / 256) * sizeof(block_q8_K), dk_slot = (size_t)(ffm / 256 + 1) * sizeof(block_q8_K);
        if (k_cap < xk_bytes + (size_t)ne * dk_slot) {
            free(k_buf); k_buf = (uint8_t *)malloc(xk_bytes + (size_t)ne * dk_slot);
            k_cap = k_buf ? xk_bytes + (size_t)ne * dk_slot : 0;
        }
        if (!gu_buf || !out_buf || !dq_buf || !k_buf) { fprintf(stderr, "OOM: moe_forward buffers\n"); return; }

        moe_rows_ctx rc;
        memset(&rc, 0, sizeof rc);
        rc.qx = s->shared_qx; rc.qx_d = s->shared_qx_d;
        if (dim % 256 == 0) { quantize_row_q8_K(x, k_buf, dim); rc.xk = (const block_q8_K *)k_buf; }
        rc.dim = dim; rc.ffm = ffm; rc.blk_gu = 64; rc.blk_dn = 256;
        rc.gu = gu_buf; rc.out = out_buf;
        for (int e = 0; e < n_used; e++) {
            rc.ff[e] = n_ff;
            rc.gate[e] = get_expert_slice(lw->ffn_gate_exps, ids[e], dim, n_ff, type_gate);
            rc.up[e]   = get_expert_slice(lw->ffn_up_exps, ids[e], dim, n_ff, type_up);
            rc.down[e] = get_expert_slice(lw->ffn_down_exps, ids[e], n_ff, dim, type_down);
            rc.tg[e] = type_gate; rc.tu[e] = type_up; rc.td[e] = type_down;
        }
        if (has_sh) {
            rc.ff[n_used] = sff;
            rc.gate[n_used] = lw->ffn_gate_shexp; rc.up[n_used] = lw->ffn_up_shexp; rc.down[n_used] = lw->ffn_down_shexp;
            rc.tg[n_used] = lw->type_ffn_gate_shexp; rc.tu[n_used] = lw->type_ffn_up_shexp; rc.td[n_used] = lw->type_ffn_down_shexp;
        }
        tensor_parallel_for(ne * ((ffm + rc.blk_gu - 1) / rc.blk_gu), moe_gu_task, &rc);

        /* SwiGLU and the Q8_0 (and Q8_K) down input, per slot */
        for (int e = 0; e < ne; e++) {
            float *g = gu_buf + (size_t)e * 2 * ffm, *u = g + ffm;
            block_q8_0 *dq = (block_q8_0 *)(dq_buf + (size_t)e * dq_slot);
            float *dqd = (float *)((uint8_t *)dq + dq_row);
            silu(g, rc.ff[e]);
            elemwise_mul(g, g, u, rc.ff[e]);
            quantize_row_q8_0(g, dq, rc.ff[e]);
            for (int b = 0; b < rc.ff[e] / 32; b++) dqd[b] = fp16_to_fp32(dq[b].d);
            rc.dq[e] = dq; rc.dqd[e] = dqd;
            if (rc.ff[e] % 256 == 0) {
                block_q8_K *dk = (block_q8_K *)(k_buf + xk_bytes + (size_t)e * dk_slot);
                quantize_row_q8_K(g, dk, rc.ff[e]);
                rc.dk[e] = dk;
            }
        }
        tensor_parallel_for(ne * ((dim + rc.blk_dn - 1) / rc.blk_dn), moe_dn_task, &rc);

        /* Shared expert sigmoid gate: sigmoid(x @ ffn_gate_inp_shexp) */
        float sh_w = 1.0f;
        if (has_sh && lw->ffn_gate_inp_shexp) {
            matmul(&sh_w, (float *)x, lw->ffn_gate_inp_shexp, dim, 1, lw->type_ffn_gate_inp_shexp);
            sh_w = 1.0f / (1.0f + expf(-sh_w));
        }
        /* 7. Combine: sum_i w_i * expert_i + gate * shared, in expert order */
        for (int d = 0; d < dim; d++) {
            float acc = 0.0f;
            for (int e = 0; e < n_used; e++) acc += weights[e] * out_buf[(size_t)e * dim + d];
            if (has_sh) acc += sh_w * out_buf[(size_t)n_used * dim + d];
            residual[d] = acc;
        }
        (void)moe_out; (void)expert_out;
    }
}

void moe_forward(model_t *m, run_state_t *s, const float *x, float *residual,
                 const layer_weights_t *lw) {
    moe_forward_impl(m, s, x, residual, lw, NULL, 1, NULL, NULL, 0);
}

/* out = sum_i w[i] * expert_ids[i](x) over the n given routed experts (no
 * routing, no shared expert): the host's share of a decode step whose other
 * experts run on the GPU. */
void moe_forward_experts(model_t *m, run_state_t *s, const float *x, float *out,
                         const layer_weights_t *lw, const int *ids, const float *w, int n) {
    if (n < 1) { memset(out, 0, (size_t)m->config.n_embd * sizeof(float)); return; }
    moe_forward_impl(m, s, x, out, lw, NULL, 0, ids, w, n);
}

/* The routed experts only, from router logits computed elsewhere: out =
 * sum_k w_k * expert_k(x). The GPU decode runs the router and the shared expert. */
void moe_forward_routed(model_t *m, run_state_t *s, const float *x, const float *logits,
                        float *out, const layer_weights_t *lw) {
    moe_forward_impl(m, s, x, out, lw, logits, 0, NULL, NULL, 0);
}

/* Batched experts through the integer K-quant dots (moe_forward_batch): every
 * token's input is quantised to Q8_K once, and each task walks one expert's
 * weight rows once, dotting each row (kept in L1) against all the expert's
 * tokens. The mm_id path dequantised every weight row to float and ran float
 * dots against Q8_0 inputs, ~6x the work per byte. */
static int moe_kq_ok(gguf_type_t t) { return t == GGUF_TYPE_Q4_K || t == GGUF_TYPE_Q5_K || t == GGUF_TYPE_Q6_K; }
static inline void moe_kq_dot_ptrs(gguf_type_t t, const void *w, const block_q8_K *const *yp,
                                   int nc, int n, float *res) {
    if (t == GGUF_TYPE_Q4_K)      vec_dot_q4_K_q8_K_ptrs(w, yp, nc, n, res);
    else if (t == GGUF_TYPE_Q5_K) vec_dot_q5_K_q8_K_ptrs(w, yp, nc, n, res);
    else                          vec_dot_q6_K_q8_K_ptrs(w, yp, nc, n, res);
}
typedef struct {
    const void *gate, *up, *down;
    gguf_type_t tg, tu, td;
    const int *assign, *count;           /* routing map: assign[e * n_tokens + a] = t << 8 | slot */
    const block_q8_K *xk, *hk;           /* inputs: [t][dim/256], SwiGLU outputs: [t][slot][n_ff/256] */
    float *g, *u, *dn;                   /* [t][slot][n_ff], [t][slot][n_ff], [t][slot][dim] */
    int n_tokens, n_used, dim, n_ff;
} moe_kq_ctx;

static void moe_kq_gu_task(int e, void *v) {
    const moe_kq_ctx *c = (const moe_kq_ctx *)v;
    const int cnt = c->count[e];
    if (!cnt) return;
    const int *as = c->assign + (size_t)e * c->n_tokens;
    const size_t rbg = gguf_type_row_size(c->tg, c->dim), rbu = gguf_type_row_size(c->tu, c->dim);
    const uint8_t *wg_base = (const uint8_t *)c->gate + (size_t)e * c->n_ff * rbg;
    const uint8_t *wu_base = (const uint8_t *)c->up + (size_t)e * c->n_ff * rbu;
    const int nbx = c->dim / 256;
    for (int a0 = 0; a0 < cnt; a0 += 64) {
        const int nc = (cnt - a0 < 64) ? (cnt - a0) : 64;
        const block_q8_K *xp[64];
        size_t obase[64];
        for (int a = 0; a < nc; a++) {
            const int t = as[a0 + a] >> 8, sl = as[a0 + a] & 0xff;
            xp[a] = c->xk + (size_t)t * nbx;
            obase[a] = ((size_t)t * c->n_used + sl) * c->n_ff;
        }
        const uint8_t *wg = wg_base, *wu = wu_base;
        float rg[64], ru[64];
        for (int r = 0; r < c->n_ff; r++, wg += rbg, wu += rbu) {
            moe_kq_dot_ptrs(c->tg, wg, xp, nc, c->dim, rg);
            moe_kq_dot_ptrs(c->tu, wu, xp, nc, c->dim, ru);
            for (int a = 0; a < nc; a++) {
                c->g[obase[a] + r] = rg[a];
                c->u[obase[a] + r] = ru[a];
            }
        }
    }
}

static void moe_kq_dn_task(int e, void *v) {
    const moe_kq_ctx *c = (const moe_kq_ctx *)v;
    const int cnt = c->count[e];
    if (!cnt) return;
    const int *as = c->assign + (size_t)e * c->n_tokens;
    const size_t rbd = gguf_type_row_size(c->td, c->n_ff);
    const uint8_t *wd_base = (const uint8_t *)c->down + (size_t)e * c->dim * rbd;
    const int nbh = c->n_ff / 256;
    for (int a0 = 0; a0 < cnt; a0 += 64) {
        const int nc = (cnt - a0 < 64) ? (cnt - a0) : 64;
        const block_q8_K *hp[64];
        size_t obase[64];
        for (int a = 0; a < nc; a++) {
            const int t = as[a0 + a] >> 8, sl = as[a0 + a] & 0xff;
            const size_t ts = (size_t)t * c->n_used + sl;
            hp[a] = c->hk + ts * nbh;
            obase[a] = ts * c->dim;
        }
        const uint8_t *wd = wd_base;
        float rd[64];
        for (int r = 0; r < c->dim; r++, wd += rbd) {
            moe_kq_dot_ptrs(c->td, wd, hp, nc, c->n_ff, rd);
            for (int a = 0; a < nc; a++) c->dn[obase[a] + r] = rd[a];
        }
    }
}


/* moe_forward_batch: mm_id-style batched MoE forward pass.
 *
 * Strategy: follow llama.cpp's ggml_mul_mat_id pattern. For each
 * projection (gate, up, down), sweep all 256 experts linearly.
 * For each expert, gather the tokens that selected it and compute
 * the projection. This ensures each expert's ~1.1MB weights are
 * streamed from RAM exactly once per layer.
 *
 * Output layout: [n_tokens * n_used * n_ff] for gate/up,
 *                [n_tokens * n_used * dim] for down.
 * Final accumulation is in Top-K order per token.
 *
 * x_batch:        input [n_tokens * dim], stride = dim
 * residual_batch: output [n_tokens * dim], stride = dim
 */
void moe_forward_batch(model_t *m, run_state_t *s,
                              const float *x_batch, float *residual_batch,
                              int n_tokens, const layer_weights_t *lw) {
    model_config_t *c = &m->config;
    int dim = c->n_embd;
    int n_ff = c->n_ff_exp;
    int n_expert = c->n_expert;
    int n_used = c->n_expert_used;

    /* Single-token fast path: use moe_forward directly.
     * The batched path has overhead from routing map setup and tensor_parallel_for
     * dispatch across 256 experts that outweighs the benefit for a single token. */
    if (n_tokens == 1) {
        moe_forward(m, s, (const float *)x_batch, residual_batch, lw);
        return;
    }
    /* The routing map keeps at most 256 tokens per expert (mm_id: assigned[256])
     * and the shared-expert buffers hold 256 tokens, so larger batches (the CPU
     * prefill's 512-token chunks) are done in slices; tokens past 256 on one
     * expert used to get no expert output and sh_gate/sh_up overflowed. */
    if (n_tokens > 256) {
        for (int t0 = 0; t0 < n_tokens; t0 += 256) {
            const int k = n_tokens - t0 < 256 ? n_tokens - t0 : 256;
            moe_forward_batch(m, s, x_batch + (size_t)t0 * dim, residual_batch + (size_t)t0 * dim, k, lw);
        }
        return;
    }

    int saved_threads = tensor_get_n_threads();
    /* Phase 1-2: routing and quantization are lightweight, keep single-threaded */
    tensor_set_n_threads(1);

    /* Pre-allocated quantization buffer variables */
    int q8_buf_per_token = s->moe_q8_buf_per_token;
    int qx_d_off = s->moe_qx_d_off;
    float *qx_all = s->moe_qx_all;

    /* Down projection Q8_0 per-token buffer size (for n_ff, not n_embd) */
    size_t down_q8_rb = n_ff / 32;
    size_t down_q8_data_off = (down_q8_rb * sizeof(block_q8_0) + sizeof(float) - 1) / sizeof(float);
    int down_q8_per_token = (int)(down_q8_data_off + down_q8_rb);

    /* On-demand mm_id buffers (sized to actual batch size).
     * Reallocate if batch size has grown since last call. */
    size_t gateup_sz = (size_t)n_tokens * n_used * n_ff * sizeof(float);
    size_t down_sz = (size_t)n_tokens * n_used * dim * sizeof(float);
    float *mm_gate_out = s->mm_gate_out;
    float *mm_up_out = s->mm_up_out;
    float *mm_down_out = s->mm_down_out;

    /* Allocate or grow if needed */
    if (!mm_gate_out || s->mm_gateup_alloc < gateup_sz) {
#ifdef _WIN32
        _aligned_free(mm_gate_out);
        _aligned_free(mm_up_out);
        _aligned_free(mm_down_out);
#else
        free(mm_gate_out);
        free(mm_up_out);
        free(mm_down_out);
#endif
#ifdef _WIN32
        s->mm_gate_out = mm_gate_out = (float *)_aligned_malloc(gateup_sz + 4095, 64);
        s->mm_up_out = mm_up_out = (float *)_aligned_malloc(gateup_sz + 4095, 64);
        s->mm_down_out = mm_down_out = (float *)_aligned_malloc(down_sz + 4095, 64);
#else
        s->mm_gate_out = mm_gate_out = (float *)aligned_alloc(64, gateup_sz + 4095);
        s->mm_up_out = mm_up_out = (float *)aligned_alloc(64, gateup_sz + 4095);
        s->mm_down_out = mm_down_out = (float *)aligned_alloc(64, down_sz + 4095);
#endif
        s->mm_gateup_alloc = gateup_sz;
        s->mm_down_alloc = down_sz;
    } else if (s->mm_down_alloc < down_sz) {
#ifdef _WIN32
        _aligned_free(mm_down_out);
#else
        free(mm_down_out);
#endif
#ifdef _WIN32
        s->mm_down_out = mm_down_out = (float *)_aligned_malloc(down_sz + 4095, 64);
#else
        s->mm_down_out = mm_down_out = (float *)aligned_alloc(64, down_sz + 4095);
#endif
        s->mm_down_alloc = down_sz;
    }

    /* Per-token expert routing tables: [n_tokens][n_used] */
    /* MSVC has no VLAs, so use heap for all platforms */
    int *all_ids = (int *)malloc((size_t)n_tokens * 8 * sizeof(int));
    float *all_weights = (float *)malloc((size_t)n_tokens * 8 * sizeof(float));

    /* Per-token: number of experts assigned (for variable top-K) */
    int *n_experts_per_token = (int *)malloc((size_t)n_tokens * sizeof(int));

    /* ---- Phase 1: Route all tokens ---- */
    {
        int *idx = (int *)malloc(n_expert * sizeof(int));

        /* Batched router: all tokens through ffn_gate_inp in one matmul_batch */
        {
            float *logits_batch = s->expert_logits;
            matmul_batch(logits_batch, (float *)x_batch, n_tokens,
                lw->ffn_gate_inp, dim, n_expert, lw->type_ffn_gate_inp);

            for (int t = 0; t < n_tokens; t++) {
                float *logits = logits_batch + t * n_expert;
                moe_route_token(c, lw, logits, all_ids + t * 8, all_weights + t * 8, 1);
            n_experts_per_token[t] = n_used;
            }
        }
        free(idx);
    }

    /* ---- Phase 2: Quantize all token inputs to Q8_0 (pre-allocated) ---- */
    {
        size_t q8_row_blocks = dim / 32;
        for (int t = 0; t < n_tokens; t++) {
            float *tbuf = qx_all + t * q8_buf_per_token;
            block_q8_0 *qx = (block_q8_0 *)tbuf;
            float *qx_d = tbuf + qx_d_off;
            quantize_row_q8_0(x_batch + t * dim, qx, dim);
            for (size_t bi = 0; bi < q8_row_blocks; bi++) {
                qx_d[bi] = fp16_to_fp32(qx[bi].d);
            }
        }
    }

    /* ---- Phase 2b: Precompute routing map for mm_id dispatch ---- */
    /* expert_assignments[eid * n_tokens + a] = packed (token << 8 | slot) */
    {
        memset(s->expert_counts, 0, n_expert * sizeof(int));
        for (int t = 0; t < n_tokens; t++) {
            int n_tok_experts = n_experts_per_token[t];
            for (int sl = 0; sl < n_tok_experts; sl++) {
                int eid = all_ids[t * 8 + sl];
                int idx = s->expert_counts[eid];
                s->expert_assignments[eid * n_tokens + idx] = (t << 8) | sl;
                s->expert_counts[eid]++;
            }
        }
    }

    /* ---- Phase 3: mm_id gate+up projections ---- */
    const int kq_path = dim % 256 == 0 && n_ff % 256 == 0 && moe_kq_ok(lw->type_ffn_gate_exps) &&
                        moe_kq_ok(lw->type_ffn_up_exps) && moe_kq_ok(lw->type_ffn_down_exps) &&
                        !getenv("PICOLM_MOE_MMID");
    static block_q8_K *xk_all, *hk_all; static size_t xk_cap, hk_cap;
    moe_kq_ctx kc;
    memset(&kc, 0, sizeof kc);
    if (kq_path) {
        const size_t nx = (size_t)n_tokens * (dim / 256), nh = (size_t)n_tokens * n_used * (n_ff / 256);
        if (xk_cap < nx) { free(xk_all); xk_all = (block_q8_K *)malloc(nx * sizeof(block_q8_K)); xk_cap = xk_all ? nx : 0; }
        if (hk_cap < nh) { free(hk_all); hk_all = (block_q8_K *)malloc(nh * sizeof(block_q8_K)); hk_cap = hk_all ? nh : 0; }
        kc.gate = lw->ffn_gate_exps; kc.up = lw->ffn_up_exps; kc.down = lw->ffn_down_exps;
        kc.tg = lw->type_ffn_gate_exps; kc.tu = lw->type_ffn_up_exps; kc.td = lw->type_ffn_down_exps;
        kc.assign = s->expert_assignments; kc.count = s->expert_counts;
        kc.xk = xk_all; kc.hk = hk_all; kc.g = mm_gate_out; kc.u = mm_up_out; kc.dn = mm_down_out;
        kc.n_tokens = n_tokens; kc.n_used = n_used; kc.dim = dim; kc.n_ff = n_ff;
    }
    const int use_kq = kq_path && xk_all && hk_all;

    /* ---- Phase 3: mm_id gate+up projections ---- */
    if (use_kq) {
        for (int t = 0; t < n_tokens; t++) quantize_row_q8_K(x_batch + (size_t)t * dim, xk_all + (size_t)t * (dim / 256), dim);
        tensor_set_n_threads(saved_threads);
        tensor_parallel_for(n_expert, moe_kq_gu_task, &kc);
        tensor_set_n_threads(1);
    } else
    {
        tensor_set_n_threads(saved_threads);
        gguf_type_t type = lw->type_ffn_gate_exps;
        matmul_mm_id_gate_up(mm_gate_out, mm_up_out,
            qx_all, qx_d_off, q8_buf_per_token,
            lw->ffn_gate_exps, lw->ffn_up_exps,
            s->expert_assignments, s->expert_counts,
            n_tokens, n_used, dim, n_ff, n_expert, type);
        tensor_set_n_threads(1);
    }

    /* ---- Phase 4: SwiGLU per (token, slot) ---- */
    {
        for (int t = 0; t < n_tokens; t++) {
            for (int sl = 0; sl < n_used; sl++) {
                float *g = mm_gate_out + (size_t)t * n_used * n_ff + (size_t)sl * n_ff;
                float *u = mm_up_out + (size_t)t * n_used * n_ff + (size_t)sl * n_ff;
                silu(g, n_ff);
                elemwise_mul(g, g, u, n_ff);
            }
        }
    }
    /* ---- Phase 5: mm_id down projections ---- */
    if (use_kq) {
        for (size_t ts = 0; ts < (size_t)n_tokens * n_used; ts++)
            quantize_row_q8_K(mm_gate_out + ts * n_ff, hk_all + ts * (n_ff / 256), n_ff);
        tensor_set_n_threads(saved_threads);
        tensor_parallel_for(n_expert, moe_kq_dn_task, &kc);
        tensor_set_n_threads(1);
    } else
    {
        tensor_set_n_threads(saved_threads);
        gguf_type_t type = lw->type_ffn_down_exps;
        matmul_mm_id_down(mm_down_out, mm_gate_out,
            lw->ffn_down_exps,
            s->expert_assignments, s->expert_counts,
            n_tokens, n_used, dim, n_ff, n_expert, type,
            s->mm_scratch_qx, s->mm_scratch_qx_d,
            s->mm_down_qx_all, s->mm_down_qx_d_all, down_q8_per_token);
        tensor_set_n_threads(1);
    }
    /* ---- Phase 6: Weighted accumulation in Top-K order ---- */
    {
        for (int t = 0; t < n_tokens; t++) {
            float *out = residual_batch + t * dim;
            memset(out, 0, dim * sizeof(float));

            for (int sl = 0; sl < n_used; sl++) {
                float w_i = all_weights[t * 8 + sl];
                float *expert_out = mm_down_out + (size_t)t * n_used * dim + (size_t)sl * dim;

#ifdef PICOLM_AVX512
                {
                    __m512 bw = _mm512_set1_ps(w_i);
                    int di = 0;
                    /* One vector per step. The previous unrolled loop stepped 16 floats but spanned 24/20, so the
                       overlapped tail was processed twice (scale: w^2; accumulate: added twice). */
                    for (; di + 15 < dim; di += 16) {
                        __m512 va = _mm512_loadu_ps(out + di);
                        __m512 vb = _mm512_loadu_ps(expert_out + di);
                        _mm512_storeu_ps(out + di, _mm512_add_ps(va, _mm512_mul_ps(bw, vb)));
                    }
                    for (; di < dim; di++)
                        out[di] += w_i * expert_out[di];
                }
#elif defined(PICOLM_AVX2)
                {
                    __m256 bw = _mm256_set1_ps(w_i);
                    int di = 0;
                    /* One vector per step. The previous unrolled loop stepped 16 floats but spanned 24/20, so the
                       overlapped tail was processed twice (scale: w^2; accumulate: added twice). */
                    for (; di + 7 < dim; di += 8) {
                        __m256 va = _mm256_loadu_ps(out + di);
                        __m256 vb = _mm256_loadu_ps(expert_out + di);
                        _mm256_storeu_ps(out + di, _mm256_add_ps(va, _mm256_mul_ps(bw, vb)));
                    }
                    for (; di < dim; di++)
                        out[di] += w_i * expert_out[di];
                }
#elif defined(PICOLM_NEON)
                {
                    float32x4_t bw = vdupq_n_f32(w_i);
                    int di = 0;
                    for (; di + 3 < dim; di += 4) {
                        float32x4_t v0 = vld1q_f32(out + di);
                        float32x4_t v1 = vld1q_f32(expert_out + di);
                        vst1q_f32(out + di, vaddq_f32(v0, vmulq_f32(bw, v1)));
                    }
                    for (; di < dim; di++)
                        out[di] += w_i * expert_out[di];
                }
#else
                for (int d = 0; d < dim; d++)
                    out[d] += w_i * expert_out[d];
#endif
            }
        }
    }

    /* ---- Phase 7: Shared expert (batched) ---- */
    {
        int sh_ff = c->n_ff_shexp;
        float *sh_gate = s->sh_gate;
        float *sh_up = s->sh_up;
        float *sh_down = s->mm_down_out;

        matmul_batch(sh_gate, (const float *)x_batch, n_tokens,
                     lw->ffn_gate_shexp, dim, sh_ff, lw->type_ffn_gate_shexp);
        matmul_batch(sh_up, (const float *)x_batch, n_tokens,
                     lw->ffn_up_shexp, dim, sh_ff, lw->type_ffn_up_shexp);

        for (int t = 0; t < n_tokens; t++) {
            float *g = sh_gate + (size_t)t * sh_ff;
            float *u = sh_up + (size_t)t * sh_ff;
            silu(g, sh_ff);
            elemwise_mul(g, g, u, sh_ff);
        }

        matmul_batch(sh_down, sh_gate, n_tokens, lw->ffn_down_shexp,
                     sh_ff, dim, lw->type_ffn_down_shexp);

        for (int t = 0; t < n_tokens; t++) {
            float *out = residual_batch + (size_t)t * dim;
            float *dn  = sh_down + (size_t)t * dim;
            float gate_val = 1.0f;
            if (lw->ffn_gate_inp_shexp) {   /* gated shared expert (Qwen); glm4moe: ungated */
                matmul(&gate_val, (const float *)x_batch + (size_t)t * dim,
                       lw->ffn_gate_inp_shexp, dim, 1, lw->type_ffn_gate_inp_shexp);
                gate_val = 1.0f / (1.0f + expf(-gate_val));
            }
            for (int d = 0; d < dim; d++) out[d] += dn[d] * gate_val;
        }
    }

    free(all_ids);
    free(all_weights);
    free(n_experts_per_token);
    tensor_set_n_threads(saved_threads);
}
