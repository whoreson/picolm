#include "model.h"
#include "model_internal.h"
#include "tensor.h"
#include "quant.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* ------------------------------------------------------------- */
/*  Amazon Ergo CPU forward pass                                      */
/*  64-layer MoE, fused QKV, Q/K RMSNorm, ReLU^2, ERGO_MIX gating    */
/* ------------------------------------------------------------- */

/* ReLU^2 activation: (max(0, x))^2 */
static void relu2(float *x, int n) {
    for (int i = 0; i < n; i++) {
        float v = x[i] > 0.0f ? x[i] : 0.0f;
        x[i] = v * v;
    }
}

/* ERGO_MIX: gated residual mix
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
    /* RMSNorm the branch input */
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

/* Ergo MoE routing:
 * 1. Compute router logits: input @ ffn_gate_inp -> [n_expert]
 * 2. Compute sigmoid probabilities: p[i] = sigmoid(logits[i])
 * 3. For SELECTION: add bias (exp_probs_b) to logits, pick top-K
 * 4. For WEIGHTS: use raw sigmoid probs of selected experts
 * 5. Normalize weights: w[k] *= scale / sum(w)
 */
static void ergo_route(const float *logits, const float *bias,
                       int n_expert, int n_used,
                       int *ids, float *weights, float scale)
{
    float probs[512];
    float biased[512];

    for (int i = 0; i < n_expert; i++) {
        probs[i] = 1.0f / (1.0f + expf(-logits[i]));
        biased[i] = logits[i] + bias[i];
    }

    /* Top-K selection by greedy argmax on biased values */
    for (int k = 0; k < n_used; k++) {
        int best = 0;
        float bv = biased[0];
        for (int i = 1; i < n_expert; i++) {
            if (biased[i] > bv) { bv = biased[i]; best = i; }
        }
        ids[k] = best;
        biased[best] = -1e30f;  /* remove from further selection */
    }

    /* Normalize selected weights */
    float sum = 0.0f;
    for (int k = 0; k < n_used; k++) {
        weights[k] = probs[ids[k]];
        sum += weights[k];
    }
    float sc = scale / sum;
    for (int k = 0; k < n_used; k++) {
        weights[k] *= sc;
    }
}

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
    float *logits = s->expert_logits;
    matmul(logits, input, lw->ffn_gate_inp, dim, n_expert, lw->type_ffn_gate_inp);

    /* 2. Route: top-K selection with bias */
    int sel[16];
    float wts[16];
    ergo_route(logits, (const float *)lw->exp_probs_b,
               n_expert, n_expert_used, sel, wts, expert_scale);

    /* 3. Shared expert: up -> ReLU^2 -> down -> RMSNorm(shexp_norm) */
    matmul(s->hb, input, lw->ffn_up_shexp, dim, dim, lw->type_ffn_up_shexp);
    relu2(s->hb, dim);
    matmul(out, s->hb, lw->ffn_down_shexp, dim, dim, lw->type_ffn_down_shexp);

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

        const void *up_w = (const uint8_t *)lw->ffn_up_exps + (size_t)e * up_stride;
        const void *down_w = (const uint8_t *)lw->ffn_down_exps + (size_t)e * down_stride;
        const float *e_norm_w = exp_norm_base + (size_t)e * dim;

        /* up projection: dim -> n_ff_exp */
        matmul(s->hb_exp, input, up_w, dim, n_ff_exp, lw->type_ffn_up_exps);
        /* ReLU^2 */
        relu2(s->hb_exp, n_ff_exp);
        /* down projection: n_ff_exp -> dim */
        matmul(s->hb2_exp, s->hb_exp, down_w, n_ff_exp, dim, lw->type_ffn_down_exps);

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

        /* ERGO_MIX: per-token (can't batch the sigmoid+sqrt easily) */
        {
            const float *norm_w = (const float *)lw->post_attn_norm;
            const float *gate_w = (const float *)lw->attn_residual;
            for (int bi = 0; bi < n_tokens; bi++) {
                ergo_mix(x_batch + bi * dim,
                         xb2_batch + bi * dim,
                         x_batch + bi * dim,
                         norm_w, gate_w, dim, c->rms_norm_eps);
            }
        }

        /* ---- FFN branch ---- */

        /* Batched RMSNorm before FFN */
        {
            const float *ffn_norm_w = s->post_attn_norm_w[l]; /* fallback */
            if (lw->ffn_input_norm) {
                dequantize_row(lw->ffn_input_norm, s->hb, dim, lw->type_ffn_input_norm);
                ffn_norm_w = s->hb;
            }
            batch_rmsnorm_ctx_t rctx = { xb_batch, x_batch, ffn_norm_w, dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, batch_rmsnorm_task_ergo, &rctx);
        }

        /* FFN: per-token (MoE routing is per-token) */
        for (int bi = 0; bi < n_tokens; bi++) {
            float *inp = xb_batch + bi * dim;
            float *out = xb2_batch + bi * dim;
            if (li == 0) {
                ergo_dense_ffn(lw, s, inp, out, dim, n_ffn);
            } else {
                ergo_moe_ffn(m, lw, s, inp, out,
                             dim, c->n_ff_exp,
                             c->n_expert, c->n_expert_used,
                             c->ergo_expert_scale);
            }
        }

        /* ERGO_MIX: per-token for FFN residual */
        {
            const float *norm_w = (const float *)lw->post_ffn_norm;
            const float *gate_w = (const float *)lw->ffn_residual;
            for (int bi = 0; bi < n_tokens; bi++) {
                ergo_mix(x_batch + bi * dim,
                         xb2_batch + bi * dim,
                         x_batch + bi * dim,
                         norm_w, gate_w, dim, c->rms_norm_eps);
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

        /* Per-head Q/K RMSNorm (head_dim=128) */
        {
            const float *q_norm_w = (const float *)lw->attn_q_norm;
            const float *k_norm_w = (const float *)lw->attn_k_norm;
            float eps = c->rms_norm_eps;

            for (int h = 0; h < n_heads; h++) {
                float *qh = q + h * head_dim;
                float sum = 0.0f;
                for (int i = 0; i < head_dim; i++) sum += qh[i] * qh[i];
                float inv = 1.0f / sqrtf(sum / head_dim + eps);
                for (int i = 0; i < head_dim; i++) {
                    qh[i] = qh[i] * inv * q_norm_w[i];
                }
            }
            for (int h = 0; h < n_kv_heads; h++) {
                float *kh = k + h * head_dim;
                float sum = 0.0f;
                for (int i = 0; i < head_dim; i++) sum += kh[i] * kh[i];
                float inv = 1.0f / sqrtf(sum / head_dim + eps);
                for (int i = 0; i < head_dim; i++) {
                    kh[i] = kh[i] * inv * k_norm_w[i];
                }
            }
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
        ergo_mix(s->x, s->xb2, s->x,
                 (const float *)lw->post_attn_norm,
                 (const float *)lw->attn_residual,
                 dim, c->rms_norm_eps);

        /* ---- FFN branch ---- */

        /* RMSNorm before FFN (ffn_norm.weight -> ffn_input_norm in layer_weights_t) */
        {
            const float *ffn_norm_w = s->post_attn_norm_w[l]; /* fallback */
            if (lw->ffn_input_norm) {
                dequantize_row(lw->ffn_input_norm, s->hb, dim, lw->type_ffn_input_norm);
                ffn_norm_w = s->hb;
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
