/*
 * model_muse_glimmer.c -- Muse Glimmer 1.5 (GGUF arch "muse-glimmer")
 *
 * Per-token CPU decode, modelled on model_gemma3n.c (QK-norm, SWA RoPE
 * table selection) and model_falconh1.c (KV-store family, qprobe taps).
 *
 * Per token:
 *   1. token_embd, then a weightless RMSNorm (eps rms_norm_eps), no sqrt(dim)
 *      scaling.
 *   2. Per layer: attn_norm -> Q/K/V -> per-head QK RMSNorm -> RoPE
 *      (SWA layers only; global layers are NoPE) -> KV store -> attention_decode
 *      (scale 1/sqrt(head_dim), gctx.n_swa = n_swa_layer[l]).
 *      Attention gate: sigmoid(attn_gate_w @ attn_normed_input) -- the
 *      pre-QKV normed input, saved in s->xb -- multiplied into the
 *      attention output before attn_output.
 *   3. attn_post_norm (eps 1e-8) + residual, then ffn_norm (bound as
 *      post_attn_norm_w) -> SwiGLU -> post_ffw_norm (eps 1e-8) + residual.
 *   4. output_norm, lm_head, *= logit_scale, tanh softcap if set.
 *
 * Prefill is model_forward_prefill_muse_glimmer() below: batched
 * (matmul_batch / matmul_dual_batch / batch_attention_layer, per-token
 * elementwise work via tensor_parallel_for), chunked internally so the
 * batch arena stays bounded for long contexts. PICOLM_MG_NO_BATCH=1
 * falls back to the per-token decode loop for parity debugging.
 * CPU-only for v1.
 */

#include "model.h"
#include "model_internal.h"
#include "tensor.h"
#include "quant.h"
#include "tools/q4probe/qprobe.h"
#ifdef PICOLM_VIZ
#include "viz.h"
#endif
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* qprobe helpers (same contract as model_qwen4.c) */
static int qprobe_at(int pos) { return pos == qprobe_target_pos(); }
static const char *qprobe_arch(model_t *m) {
    return m->config.arch_name[0] ? m->config.arch_name : "muse-glimmer";
}

/* Weightless RMSNorm (the embedding norm in the reference). rmsnorm()
 * dereferences its weight unconditionally, so this is a local helper
 * instead of a signature change. out may alias x (ss is precomputed). */
static void rmsnorm_unweighted(float *out, const float *x, int n, float eps) {
    float ss = 0.0f;
    int i;
    for (i = 0; i < n; i++) ss += x[i] * x[i];
    ss = 1.0f / sqrtf(ss / (float)n + eps);
    for (i = 0; i < n; i++) out[i] = x[i] * ss;
}

/* Store one KV row (K or V) honouring the cache type, exactly as the
 * Falcon-H1 decode path does: Q8_0/Q4_0 are contiguous GQA rows,
 * TQ3/TQ4/F16 are per-head. src is already RoPE'd (K) or raw (V) and
 * already rotated into the Hadamard domain by the caller when the
 * corresponding -khad/-vhad flag is on. */
static void mg_store_kv(run_state_t *s, int is_k, const float *src,
                        uint8_t *dst, int kv_dim, int n_kv, int head_dim) {
    if (is_k) {
        if (s->kv_type_k == KV_CACHE_Q8_0) {
            quantize_row_q8_0(src, dst, kv_dim);
        } else if (s->kv_type_k == KV_CACHE_Q4_0) {
            quantize_row_q4_0(src, dst, kv_dim);
        } else if (s->kv_type_k == KV_CACHE_TQ3) {
            for (int h = 0; h < n_kv; h++)
                quantize_row_tq3(src + h * head_dim, dst + h * s->kv_head_stride_k, head_dim);
        } else if (s->kv_type_k == KV_CACHE_TQ4) {
            for (int h = 0; h < n_kv; h++)
                quantize_row_tq4(src + h * head_dim, dst + h * s->kv_head_stride_k, head_dim);
        } else { /* F16 */
            for (int h = 0; h < n_kv; h++) {
                uint16_t *kf = (uint16_t *)(dst + h * s->kv_head_stride_k);
                for (int d = 0; d < head_dim; d++) kf[d] = fp32_to_fp16(src[h * head_dim + d]);
            }
        }
    } else {
        if (s->kv_type_v == KV_CACHE_Q8_0) {
            quantize_row_q8_0(src, dst, kv_dim);
        } else if (s->kv_type_v == KV_CACHE_Q4_0) {
            quantize_row_q4_0(src, dst, kv_dim);
        } else if (s->kv_type_v == KV_CACHE_TQ3) {
            for (int h = 0; h < n_kv; h++)
                quantize_row_tq3(src + h * head_dim, dst + h * s->kv_head_stride_v, head_dim);
        } else if (s->kv_type_v == KV_CACHE_TQ4) {
            for (int h = 0; h < n_kv; h++)
                quantize_row_tq4(src + h * head_dim, dst + h * s->kv_head_stride_v, head_dim);
        } else { /* F16 */
            for (int h = 0; h < n_kv; h++) {
                uint16_t *vf = (uint16_t *)(dst + h * s->kv_head_stride_v);
                for (int d = 0; d < head_dim; d++) vf[d] = fp32_to_fp16(src[h * head_dim + d]);
            }
        }
    }
}

float *model_forward_muse_glimmer(model_t *m, int token, int pos) {
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    if (pos >= c->max_seq_len) {
        fprintf(stderr, "WARN: model_forward_muse_glimmer pos=%d >= max_seq_len=%d, returning last logits\n",
                pos, c->max_seq_len);
        return s->logits;
    }
    if (token < 0 || token >= c->vocab_size) {
        fprintf(stderr, "WARN: model_forward_muse_glimmer token=%d out of range [0,%d), returning last logits\n",
                token, c->vocab_size);
        return s->logits;
    }

    int dim = c->n_embd;
    int n_ffn = c->n_ffn;
    int n_heads = c->n_heads;
    int n_kv_heads = c->n_kv_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int kv_mul = n_heads / n_kv_heads;
    int seq_len = c->max_seq_len;
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : head_dim;
    int half_dim = rope_dim / 2;
    float rms_norm_eps = c->rms_norm_eps;
    const float post_norm_eps = 1e-8f; /* graph literal, not a config key */

    /* Buffer plan (all sized >= dim/q_dim/n_ffn by allocate_run_state):
     *   s->x   residual stream (inpL)
     *   s->xb  attn_normed input -- saved for the gate; survives QKV/attn
     *   s->q   Q [q_dim]
     *   s->xb2 K tmp -> V tmp -> attn_out [q_dim]
     *   s->hb  gate [q_dim] -> wo out [dim] -> ffn_normed -> ffn_out [dim]
     *   s->hb2 FFN up [n_ffn] */

    if (qprobe_enabled())
        qprobe_begin(qprobe_arch(m), "?", getenv("PICOLM_QPROBE_PROMPT"),
                     c->vocab_size, pos);

    /* 1. Embedding: dequantize, then weightless RMSNorm. No sqrt(dim). */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        const void *row = (const uint8_t *)w->token_embd + (size_t)token * row_bytes;
        dequantize_row(row, s->x, dim, w->type_token_embd);
        rmsnorm_unweighted(s->x, s->x, dim, rms_norm_eps);
    }
    if (qprobe_at(pos)) qprobe_named("embd", s->x, dim, pos);

    /* 2. Transformer layers */
    for (int slot = 0; slot < c->n_layers; slot++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

        if (qprobe_at(pos)) qprobe_layer(l, "in", s->x, dim, pos);

#ifdef PICOLM_VIZ
        /* Layer skip: toggled by VNC mouse click, zero overhead when unused.
         * Pass through: residual stays unchanged, no KV rows written
         * (same convention as the generic decode path). */
        if (viz_layer_skip(l)) {
            viz_push_row(l, pos, s->x, dim);
            BENCH_LAYER_END(l, g_is_prefill);
            continue;
        }
#endif

        /* Pre-attention norm. s->xb is the gate input; keep it intact
         * through the QKV projections and attention_decode. */
        rmsnorm(s->xb, s->x, s->attn_norm_w[l], dim, rms_norm_eps);
        if (getenv("PICOLM_MG_DBG") && l == 0)
            fprintf(stderr, "[MG l0] attn_norm xb[:4]=%.6g %.6g %.6g %.6g x[:4]=%.6g %.6g %.6g %.6g\n", s->xb[0], s->xb[1], s->xb[2], s->xb[3], s->x[0], s->x[1], s->x[2], s->x[3]);

        /* Q, K (into xb2), QK-norm */
        matmul(s->q, s->xb, lw->attn_q, dim, q_dim, lw->type_attn_q);
        matmul(s->xb2, s->xb, lw->attn_k, dim, kv_dim, lw->type_attn_k);
        if (getenv("PICOLM_MG_DBG") && l == 0)
            fprintf(stderr, "[MG l0] q[:4]=%.6g %.6g %.6g %.6g k[:4]=%.6g %.6g %.6g %.6g\n", s->q[0], s->q[1], s->q[2], s->q[3], s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3]);
        if (lw->attn_q_norm) {
            float *qnw = s->attn_q_norm_w[l];
            for (int h = 0; h < n_heads; h++)
                rmsnorm(s->q + h * head_dim, s->q + h * head_dim, qnw, head_dim, rms_norm_eps);
        }
        if (lw->attn_k_norm) {
            float *knw = s->attn_k_norm_w[l];
            for (int h = 0; h < n_kv_heads; h++)
                rmsnorm(s->xb2 + h * head_dim, s->xb2 + h * head_dim, knw, head_dim, rms_norm_eps);
        }

        /* RoPE: SWA (local) layers only. Global layers
         * (n_swa_layer[l] == 0) are NoPE -- upstream sets
         * rope_pattern = is_swa_impl, so build_rope is a no-op there.
         * Applying RoPE to them (even with the global table) ruins PPL. */
        if (c->n_swa_layer[l] > 0) {
            int use_swa = (s->rope_cos_swa && s->rope_sin_swa);
            const float *lcos = (use_swa ? s->rope_cos_swa : s->rope_cos) + (size_t)pos * half_dim;
            const float *lsin = (use_swa ? s->rope_sin_swa : s->rope_sin) + (size_t)pos * half_dim;
            rope(s->q, s->xb2, head_dim, n_heads, n_kv_heads, lcos, lsin, c->rope_type, half_dim);
        }

        /* Store K (rotate into Hadamard domain first when -khad is on). */
        {
            uint8_t *key_pos = s->key_cache
                + (size_t)l * (size_t)seq_len * s->kv_row_size_k
                + (size_t)pos * s->kv_row_size_k;
            if (s->kv_hadamard_k && s->kv_type_k != KV_CACHE_F16) {
                for (int h = 0; h < n_kv_heads; h++)
                    picolm_hadamard_transform(s->xb2 + h * head_dim, head_dim, s->kv_hadamard_size);
            }
            mg_store_kv(s, 1, s->xb2, key_pos, kv_dim, n_kv_heads, head_dim);
        }

        /* V (reuse xb2) and store. */
        {
            matmul(s->xb2, s->xb, lw->attn_v, dim, kv_dim, lw->type_attn_v);
            if (getenv("PICOLM_MG_DBG") && l == 0)
                fprintf(stderr, "[MG l0] v[:4]=%.6g %.6g %.6g %.6g\n", s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3]);
            uint8_t *val_pos = s->val_cache
                + (size_t)l * (size_t)seq_len * s->kv_row_size_v
                + (size_t)pos * s->kv_row_size_v;
            if (s->kv_hadamard_v && s->kv_type_v != KV_CACHE_F16) {
                for (int h = 0; h < n_kv_heads; h++)
                    picolm_hadamard_transform(s->xb2 + h * head_dim, head_dim, s->kv_hadamard_size);
            }
            mg_store_kv(s, 0, s->xb2, val_pos, kv_dim, n_kv_heads, head_dim);
        }

        /* Rotate Q into the domain the stored K lives in before scoring
         * (Hadamard, or TQ4's internal WHT). Mutually exclusive with the
         * Hadamard flag (disabled for TQ caches at init). */
        if (s->kv_hadamard_k) {
            for (int h = 0; h < n_heads; h++)
                picolm_hadamard_transform(s->q + h * head_dim, head_dim, s->kv_hadamard_size);
        } else if (s->kv_type_k == KV_CACHE_TQ4) {
            for (int h = 0; h < n_heads; h++)
                picolm_hadamard_transform(s->q + h * head_dim, head_dim, TQ4_BLOCK_SIZE);
        }

        /* Attention -> xb2 [q_dim] */
        {
            attn_group_ctx_t gctx;
            gctx.kv_h = l;
            gctx.kv_mul = kv_mul;
            gctx.n_kv_heads = n_kv_heads;
            gctx.head_dim = head_dim;
            gctx.pos = pos;
            gctx.kv_type_k = s->kv_type_k;
            gctx.kv_type_v = s->kv_type_v;
            gctx.kv_row_size_k = s->kv_row_size_k;
            gctx.kv_row_size_v = s->kv_row_size_v;
            gctx.kv_head_stride_k = s->kv_head_stride_k;
            gctx.kv_head_stride_v = s->kv_head_stride_v;
            gctx.kcache = s->key_cache + (size_t)l * (size_t)seq_len * s->kv_row_size_k;
            gctx.vcache = s->val_cache + (size_t)l * (size_t)seq_len * s->kv_row_size_v;
            gctx.q = s->q;
            gctx.xb = s->xb2;
            gctx.kv_hadamard_k = s->kv_hadamard_k;
            gctx.kv_hadamard_v = s->kv_hadamard_v;
            gctx.kv_hadamard_size = s->kv_hadamard_size;
            gctx.attn_scale = 1.0f / sqrtf((float)head_dim);
            gctx.n_swa = c->n_swa_layer[l];
            attention_decode(&gctx);
            if (s->kv_hadamard_v) {
                for (int h = 0; h < n_heads; h++)
                    picolm_hadamard_transform(s->xb2 + h * head_dim, head_dim, s->kv_hadamard_size);
            }
        }

        /* Attention gate: sigmoid(attn_gate_w @ xb) * attn_out, then wo.
         * xb is still the pre-QKV attn_normed input. */
        if (getenv("PICOLM_MG_DBG") && l == 0)
            fprintf(stderr, "[MG l0] attn_out[:4]=%.6g %.6g %.6g %.6g\n", s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3]);
        if (lw->attn_gate_w) {
            matmul(s->hb, s->xb, lw->attn_gate_w, dim, q_dim, lw->type_attn_gate_w);
            for (int i = 0; i < q_dim; i++) {
                float sig = 1.0f / (1.0f + expf(-s->hb[i]));
                s->xb2[i] *= sig;
            }
            if (getenv("PICOLM_MG_DBG") && l == 0)
                fprintf(stderr, "[MG l0] gate_proj[:4]=%.6g %.6g %.6g %.6g gated[:4]=%.6g %.6g %.6g %.6g\n", s->hb[0], s->hb[1], s->hb[2], s->hb[3], s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3]);
        } else {
            fprintf(stderr, "WARN: muse-glimmer layer %d: attn_gate_w not bound, skipping gate\n", l);
        }
        matmul(s->hb, s->xb2, lw->attn_output, q_dim, dim, lw->type_attn_output);
        if (getenv("PICOLM_MG_DBG") && l == 0)
            fprintf(stderr, "[MG l0] wo[:4]=%.6g %.6g %.6g %.6g\n", s->hb[0], s->hb[1], s->hb[2], s->hb[3]);

        /* attn_post_norm (eps 1e-8) + residual -> ffn_inp in xb. */
        rmsnorm(s->xb, s->hb, s->attn_post_norm_w[l], dim, post_norm_eps);
        for (int i = 0; i < dim; i++) s->xb[i] += s->x[i];
        if (getenv("PICOLM_MG_DBG") && l == 0)
            fprintf(stderr, "[MG l0] attn_post_norm[:4]=%.6g %.6g %.6g %.6g ffn_inp[:4]=%.6g %.6g %.6g %.6g w_post[:4]=%.6g %.6g %.6g %.6g\n", s->xb[0] - s->x[0], s->xb[1] - s->x[1], s->xb[2] - s->x[2], s->xb[3] - s->x[3], s->xb[0], s->xb[1], s->xb[2], s->xb[3], s->attn_post_norm_w[l][0], s->attn_post_norm_w[l][1], s->attn_post_norm_w[l][2], s->attn_post_norm_w[l][3]);
        /* FFN: ffn_norm (post_attn_norm_w alias) -> SwiGLU -> post_ffw_norm.
         * xb keeps ffn_inp for the final residual; xb2 holds the normed
         * input (dim-wide); gate -> hb, up -> hb2 (both n_ffn-wide).
         * down overwrites hb2 after silu_mul has consumed hb. */
        rmsnorm(s->xb2, s->xb, s->post_attn_norm_w[l], dim, rms_norm_eps);
        if (getenv("PICOLM_MG_DBG") && l == 0)
            fprintf(stderr, "[MG l0] ffn_norm[:4]=%.6g %.6g %.6g %.6g w_ffn[:4]=%.6g %.6g %.6g %.6g\n", s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3], s->post_attn_norm_w[l][0], s->post_attn_norm_w[l][1], s->post_attn_norm_w[l][2], s->post_attn_norm_w[l][3]);
        matmul(s->hb, s->xb2, lw->ffn_gate, dim, n_ffn, lw->type_ffn_gate);
        matmul(s->hb2, s->xb2, lw->ffn_up, dim, n_ffn, lw->type_ffn_up);
        if (getenv("PICOLM_MG_DBG") && l == 0)
            fprintf(stderr, "[MG l0] ffn_gate[:4]=%.6g %.6g %.6g %.6g ffn_up[:4]=%.6g %.6g %.6g %.6g\n", s->hb[0], s->hb[1], s->hb[2], s->hb[3], s->hb2[0], s->hb2[1], s->hb2[2], s->hb2[3]);
        silu_mul(s->hb, s->hb, s->hb2, n_ffn);
        matmul(s->hb2, s->hb, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
        if (getenv("PICOLM_MG_DBG") && l == 0)
            fprintf(stderr, "[MG l0] ffn_down[:4]=%.6g %.6g %.6g %.6g\n", s->hb2[0], s->hb2[1], s->hb2[2], s->hb2[3]);
        rmsnorm(s->hb2, s->hb2, s->post_ffw_norm_w[l], dim, post_norm_eps);
        for (int i = 0; i < dim; i++) s->hb2[i] += s->xb[i];
        memcpy(s->x, s->hb2, (size_t)dim * sizeof(float));
        if (getenv("PICOLM_MG_DBG") && l == 0)
            fprintf(stderr, "[MG l0] ffn_post[:4]=%.6g %.6g %.6g %.6g out_x[:4]=%.6g %.6g %.6g %.6g w_postffw[:4]=%.6g %.6g %.6g %.6g\n", s->hb2[0] - s->xb[0], s->hb2[1] - s->xb[1], s->hb2[2] - s->xb[2], s->hb2[3] - s->xb[3], s->x[0], s->x[1], s->x[2], s->x[3], s->post_ffw_norm_w[l][0], s->post_ffw_norm_w[l][1], s->post_ffw_norm_w[l][2], s->post_ffw_norm_w[l][3]);

        if (qprobe_at(pos)) qprobe_layer(l, "res", s->x, dim, pos);
#ifdef PICOLM_VIZ
        viz_push_row(l, pos, s->x, dim);
#endif
        BENCH_LAYER_END(l, g_is_prefill);
    }

    /* 3. Final norm + LM head. */
    rmsnorm(s->x, s->x, s->output_norm_w, dim, rms_norm_eps);
    if (qprobe_at(pos)) qprobe_final(s->x, dim, pos);
    matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    if (c->logit_scale != 1.0f) {
        for (int i = 0; i < c->vocab_size; i++) s->logits[i] *= c->logit_scale;
    }
    if (c->f_final_logit_softcapping > 0) {
        float inv_cap = 1.0f / c->f_final_logit_softcapping;
        for (int i = 0; i < c->vocab_size; i++)
            s->logits[i] = tanhf(s->logits[i] * inv_cap) * c->f_final_logit_softcapping;
    }
    if (qprobe_at(pos)) qprobe_logits(s->logits, c->vocab_size, pos);
    if (pos == qprobe_target_pos()) qprobe_end();

    return s->logits;
}

/* ---- PREFILL (batched) ----
 *
 * Same layer math as the decode forward, with projections batched
 * (matmul_batch / matmul_dual_batch) and attention via
 * batch_attention_layer(). Elementwise per-token work (norms, QK-norm,
 * RoPE + KV store, gate application, residuals, SwiGLU) runs through
 * tensor_parallel_for, each task touching only its own token rows.
 * The embedding norm is the decode forward's weightless RMSNorm.
 *
 * -khad/-vhad follow the decode path: K/V are rotated into the
 * Hadamard domain before quantization, Q is rotated to match before
 * batch_attention_layer(), and the attention output is rotated back
 * when -vhad is on. TQ caches take no extra Q rotation (see the
 * rotation site).
 */

#ifdef PICOLM_GPU
#define MG_CLEAR_GPU tensor_set_gpu_tensor(NULL, 0)
#else
#define MG_CLEAR_GPU ((void)0)
#endif

typedef struct { float *out, *x; const float *w; int dim; float eps; } mg_rmsnorm_ctx_t;
static void mg_rmsnorm_task(int idx, void *ctxp) {
    const mg_rmsnorm_ctx_t *ctx = (const mg_rmsnorm_ctx_t *)ctxp;
    rmsnorm(ctx->out + (size_t)idx * ctx->dim, ctx->x + (size_t)idx * ctx->dim,
            ctx->w, ctx->dim, ctx->eps);
}

typedef struct { float *x; int dim; float eps; } mg_embd_norm_ctx_t;
static void mg_embd_norm_task(int idx, void *ctxp) {
    const mg_embd_norm_ctx_t *ctx = (const mg_embd_norm_ctx_t *)ctxp;
    rmsnorm_unweighted(ctx->x + (size_t)idx * ctx->dim, ctx->x + (size_t)idx * ctx->dim,
                       ctx->dim, ctx->eps);
}

typedef struct { float *dst, *src; int dim; } mg_copy_ctx_t;
static void mg_copy_task(int idx, void *ctxp) {
    const mg_copy_ctx_t *ctx = (const mg_copy_ctx_t *)ctxp;
    memcpy(ctx->dst + (size_t)idx * ctx->dim, ctx->src + (size_t)idx * ctx->dim,
           (size_t)ctx->dim * sizeof(float));
}

typedef struct { float *a, *b; int dim; } mg_add_ctx_t;
static void mg_add_task(int idx, void *ctxp) {
    const mg_add_ctx_t *ctx = (const mg_add_ctx_t *)ctxp;
    float *a = ctx->a + (size_t)idx * ctx->dim;
    const float *b = ctx->b + (size_t)idx * ctx->dim;
    for (int d = 0; d < ctx->dim; d++) a[d] += b[d];
}

typedef struct { float *attn, *gate; int q_dim; } mg_gate_apply_ctx_t;
static void mg_gate_apply_task(int idx, void *ctxp) {
    const mg_gate_apply_ctx_t *ctx = (const mg_gate_apply_ctx_t *)ctxp;
    float *attn = ctx->attn + (size_t)idx * ctx->q_dim;
    const float *gate = ctx->gate + (size_t)idx * ctx->q_dim;
    for (int i = 0; i < ctx->q_dim; i++) attn[i] *= 1.0f / (1.0f + expf(-gate[i]));
}

typedef struct {
    float *hb, *hb2; int n_ffn;
} mg_silu_mul_ctx_t;
static void mg_silu_mul_task(int idx, void *ctxp) {
    const mg_silu_mul_ctx_t *ctx = (const mg_silu_mul_ctx_t *)ctxp;
    silu_mul(ctx->hb + (size_t)idx * ctx->n_ffn,
             ctx->hb + (size_t)idx * ctx->n_ffn,
             ctx->hb2 + (size_t)idx * ctx->n_ffn, ctx->n_ffn);
}

/* Per-head QK RMSNorm (decode applies it only when the norm weights
 * are bound; the caller gates on lw->attn_q_norm / lw->attn_k_norm). */
typedef struct {
    float *q, *k;
    const float *qnw, *knw;
    int n_heads, n_kv, head_dim;
    float eps;
} mg_qknorm_ctx_t;
static void mg_qknorm_task(int idx, void *ctxp) {
    const mg_qknorm_ctx_t *ctx = (const mg_qknorm_ctx_t *)ctxp;
    float *qp = ctx->q + (size_t)idx * ctx->n_heads * ctx->head_dim;
    float *kp = ctx->k + (size_t)idx * ctx->n_kv * ctx->head_dim;
    if (ctx->qnw)
        for (int h = 0; h < ctx->n_heads; h++)
            rmsnorm(qp + h * ctx->head_dim, qp + h * ctx->head_dim,
                    ctx->qnw, ctx->head_dim, ctx->eps);
    if (ctx->knw)
        for (int h = 0; h < ctx->n_kv; h++)
            rmsnorm(kp + h * ctx->head_dim, kp + h * ctx->head_dim,
                    ctx->knw, ctx->head_dim, ctx->eps);
}

/* Per-token RoPE + KV store. Mirrors the decode forward: RoPE only on
 * SWA layers (global layers are NoPE), K/V rotated into the Hadamard domain before
 * quantization when the corresponding -khad/-vhad flag is on. */
typedef struct {
    run_state_t *s;
    const model_config_t *c;
    float *q_batch, *k_batch, *v_batch;
    uint8_t *kcl, *vcl;
    int layer, start_pos, q_dim, kv_dim, head_dim, n_heads, n_kv, rope_half;
} mg_rope_kv_ctx_t;

static void mg_rope_kv_task(int bi, void *ctxp) {
    const mg_rope_kv_ctx_t *x = (const mg_rope_kv_ctx_t *)ctxp;
    run_state_t *s = x->s;
    const int pos = x->start_pos + bi;
    float *q_pos = x->q_batch + (size_t)bi * x->q_dim;
    float *k_pos = x->k_batch + (size_t)bi * x->kv_dim;
    float *v_pos = x->v_batch + (size_t)bi * x->kv_dim;
    if (x->c->n_swa_layer[x->layer] > 0) {
        /* SWA (local) layers only; global layers are NoPE (see decode). */
        int use_swa = (s->rope_cos_swa && s->rope_sin_swa);
        const float *cos_pos = (use_swa ? s->rope_cos_swa : s->rope_cos) + (size_t)pos * x->rope_half;
        const float *sin_pos = (use_swa ? s->rope_sin_swa : s->rope_sin) + (size_t)pos * x->rope_half;
        rope(q_pos, k_pos, x->head_dim, x->n_heads, x->n_kv, cos_pos, sin_pos,
             x->c->rope_type, x->rope_half);
    }

    uint8_t *kp = x->kcl + (size_t)pos * s->kv_row_size_k;
    if (s->kv_hadamard_k && s->kv_type_k != KV_CACHE_F16)
        for (int h = 0; h < x->n_kv; h++)
            picolm_hadamard_transform(k_pos + h * x->head_dim, x->head_dim, s->kv_hadamard_size);
    mg_store_kv(s, 1, k_pos, kp, x->kv_dim, x->n_kv, x->head_dim);

    uint8_t *vp = x->vcl + (size_t)pos * s->kv_row_size_v;
    if (s->kv_hadamard_v && s->kv_type_v != KV_CACHE_F16)
        for (int h = 0; h < x->n_kv; h++)
            picolm_hadamard_transform(v_pos + h * x->head_dim, x->head_dim, s->kv_hadamard_size);
    mg_store_kv(s, 0, v_pos, vp, x->kv_dim, x->n_kv, x->head_dim);
}

/* Batched forward over one chunk of tokens. do_output gates the final
 * norm + LM head (only the last chunk computes logits). qprobe captures
 * are emitted only for the chunk containing qprobe_target_pos(). */
static float *model_forward_prefill_muse_glimmer_batched(
        model_t *m, const int *tokens, int n_tokens, int start_pos,
        int do_output, volatile int *interrupt)
{
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    int dim = c->n_embd, n_ffn = c->n_ffn;
    int n_heads = c->n_heads, n_kv = c->n_kv_heads, head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv * head_dim;
    int seq_len = c->max_seq_len;
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : head_dim;
    int rope_half = rope_dim / 2;
    const float attn_scale = 1.0f / sqrtf((float)head_dim);
    const float post_norm_eps = 1e-8f;

    const int qp_pos = qprobe_target_pos();
    const int qp_tok = (qp_pos >= start_pos && qp_pos < start_pos + n_tokens)
                     ? qp_pos - start_pos : -1;
    if (qp_tok >= 0)
        qprobe_begin(qprobe_arch(m), "?", getenv("PICOLM_QPROBE_PROMPT"),
                     c->vocab_size, qp_pos);

    /* Batch arena: one malloc, stride == input dim for every buffer
     * (matmul_batch/matmul_dual_batch require it). */
    size_t bs = (size_t)n_tokens;
    size_t sz = bs * (size_t)(3 * dim + 3 * q_dim + 2 * kv_dim + 2 * n_ffn);
    float *buf = (float *)malloc(sz * sizeof(float));
    if (!buf) { fprintf(stderr, "OOM: muse-glimmer prefill batch\n"); exit(1); }
    float *p = buf;
    float *x_batch     = p; p += bs * dim;    /* residual stream */
    float *xb_batch    = p; p += bs * dim;    /* attn_normed input (gate input) */
    float *q_batch     = p; p += bs * q_dim;
    float *k_batch     = p; p += bs * kv_dim;
    float *v_batch     = p; p += bs * kv_dim;
    float *attn_batch  = p; p += bs * q_dim;  /* batch_attention_layer out */
    float *gate_batch  = p; p += bs * q_dim;  /* attn_gate projection */
    float *res_batch   = p; p += bs * dim;    /* attn_output / ffn_down out */
    float *hb_batch    = p; p += bs * n_ffn;  /* FFN gate */
    float *hb2_batch   = p; p += bs * n_ffn;  /* FFN up */

    /* Embedding lookup + weightless RMSNorm. */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        for (int bi = 0; bi < n_tokens; bi++) {
            const void *er = (const uint8_t *)w->token_embd + (size_t)tokens[bi] * row_bytes;
            dequantize_row(er, x_batch + (size_t)bi * dim, dim, w->type_token_embd);
        }
        mg_embd_norm_ctx_t ect = { x_batch, dim, c->rms_norm_eps };
        tensor_parallel_for(n_tokens, mg_embd_norm_task, &ect);
    }

    for (int slot = 0; slot < c->n_layers; slot++) {
        if (interrupt && *interrupt) { free(buf); return NULL; }
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

        if (qp_tok >= 0)
            qprobe_layer(l, "in", x_batch + (size_t)qp_tok * dim, dim, qp_pos);

#ifdef PICOLM_VIZ
        /* Layer skip: toggled by VNC mouse click, zero overhead when unused.
         * Pass through: batch stays unchanged, no KV rows written
         * (same convention as the generic prefill). */
        if (viz_layer_skip(l)) {
            viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
            BENCH_LAYER_END(l, 1);
            continue;
        }
#endif

        /* Pre-attention norm. xb_batch is the gate input; keep it intact
         * through the QKV projections and attention. */
        {
            mg_rmsnorm_ctx_t rctx = { xb_batch, x_batch, s->attn_norm_w[l], dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, mg_rmsnorm_task, &rctx);
        }

        /* Q, then K+V (batched). */
        MG_CLEAR_GPU;
        matmul_batch(q_batch, xb_batch, n_tokens, lw->attn_q, dim, q_dim, lw->type_attn_q);
        matmul_dual_batch(k_batch, v_batch, xb_batch, n_tokens,
                          lw->attn_k, lw->attn_v, dim, kv_dim,
                          lw->type_attn_k, lw->type_attn_v);

        /* QK-norm (only when bound, as in decode). */
        if (lw->attn_q_norm || lw->attn_k_norm) {
            mg_qknorm_ctx_t qctx = { q_batch, k_batch,
                                     s->attn_q_norm_w[l], s->attn_k_norm_w[l],
                                     n_heads, n_kv, head_dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, mg_qknorm_task, &qctx);
        }

        /* RoPE + KV store, per token (independent rows, parallel). */
        {
            uint8_t *kcl = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
            uint8_t *vcl = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;
            mg_rope_kv_ctx_t rkc = { s, c, q_batch, k_batch, v_batch, kcl, vcl,
                                     l, start_pos, q_dim, kv_dim, head_dim,
                                     n_heads, n_kv, rope_half };
            tensor_parallel_for(n_tokens, mg_rope_kv_task, &rkc);

            /* Rotate Q into the Hadamard domain (-khad) when K was stored
             * rotated. TQ caches need NO Q rotation here: unlike
             * attention_decode(), batch_attention_layer() dequantizes TQ K
             * with the inverse WHT and scores in plain head space (both the
             * grouped and tiled paths), so Q must stay unrotated. */
            if (s->kv_hadamard_k) {
                for (int bi = 0; bi < n_tokens; bi++)
                    for (int h = 0; h < n_heads; h++)
                        picolm_hadamard_transform(q_batch + (size_t)bi * q_dim + h * head_dim,
                                                  head_dim, s->kv_hadamard_size);
            }

            memset(attn_batch, 0, bs * (size_t)q_dim * sizeof(float));
            batch_attention_layer(attn_batch, q_batch, kcl, vcl,
                                  n_tokens, start_pos,
                                  n_heads, n_kv, head_dim, q_dim,
                                  (int)s->kv_type_k, (int)s->kv_type_v,
                                  s->kv_row_size_k, s->kv_row_size_v,
                                  s->kv_head_stride_k, s->kv_head_stride_v,
                                  attn_scale, c->n_swa_layer[l]);

            /* -vhad: rotate the attention output back out of the domain. */
            if (s->kv_hadamard_v) {
                for (int bi = 0; bi < n_tokens; bi++)
                    for (int h = 0; h < n_heads; h++)
                        picolm_hadamard_transform(attn_batch + (size_t)bi * q_dim + h * head_dim,
                                                  head_dim, s->kv_hadamard_size);
            }
        }

        /* Attention gate: sigmoid(attn_gate_w @ xb_batch) * attn_batch,
         * then attn_output. xb_batch is still the pre-QKV normed input. */
        if (lw->attn_gate_w) {
            MG_CLEAR_GPU;
            matmul_batch(gate_batch, xb_batch, n_tokens, lw->attn_gate_w,
                         dim, q_dim, lw->type_attn_gate_w);
            mg_gate_apply_ctx_t gctx = { attn_batch, gate_batch, q_dim };
            tensor_parallel_for(n_tokens, mg_gate_apply_task, &gctx);
        } else {
            fprintf(stderr, "WARN: muse-glimmer layer %d: attn_gate_w not bound, skipping gate\n", l);
        }
        MG_CLEAR_GPU;
        matmul_batch(res_batch, attn_batch, n_tokens, lw->attn_output,
                     q_dim, dim, lw->type_attn_output);

        /* attn_post_norm (eps 1e-8) + residual -> xb_batch (ffn_inp). */
        {
            mg_rmsnorm_ctx_t rctx = { xb_batch, res_batch, s->attn_post_norm_w[l], dim, post_norm_eps };
            tensor_parallel_for(n_tokens, mg_rmsnorm_task, &rctx);
        }
        {
            mg_add_ctx_t ac = { xb_batch, x_batch, dim };
            tensor_parallel_for(n_tokens, mg_add_task, &ac);
        }

        /* FFN: ffn_norm (post_attn_norm_w alias) -> SwiGLU -> post_ffw_norm
         * (eps 1e-8) + residual. The normed input stages in res_batch so
         * the dual projection reads and writes distinct buffers. */
        {
            mg_rmsnorm_ctx_t rctx = { res_batch, xb_batch, s->post_attn_norm_w[l], dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, mg_rmsnorm_task, &rctx);
        }
        MG_CLEAR_GPU;
        matmul_dual_batch(hb_batch, hb2_batch, res_batch, n_tokens,
                          lw->ffn_gate, lw->ffn_up, dim, n_ffn,
                          lw->type_ffn_gate, lw->type_ffn_up);
        {
            mg_silu_mul_ctx_t sctx = { hb_batch, hb2_batch, n_ffn };
            tensor_parallel_for(n_tokens, mg_silu_mul_task, &sctx);
        }
        MG_CLEAR_GPU;
        matmul_batch(res_batch, hb_batch, n_tokens, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
        {
            mg_rmsnorm_ctx_t rctx = { res_batch, res_batch, s->post_ffw_norm_w[l], dim, post_norm_eps };
            tensor_parallel_for(n_tokens, mg_rmsnorm_task, &rctx);
        }
        /* Residual base is ffn_inp (xb_batch: attn_post_norm + inpL), as in
         * decode -- NOT x_batch, which still holds inpL. */
        {
            mg_add_ctx_t ac = { res_batch, xb_batch, dim };
            tensor_parallel_for(n_tokens, mg_add_task, &ac);
        }
        {
            mg_copy_ctx_t cc = { x_batch, res_batch, dim };
            tensor_parallel_for(n_tokens, mg_copy_task, &cc);
        }

        if (qp_tok >= 0)
            qprobe_layer(l, "res", x_batch + (size_t)qp_tok * dim, dim, qp_pos);
#ifdef PICOLM_VIZ
        viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
#endif
        BENCH_LAYER_END(l, 1);
    }

    /* Final norm + LM head (last token only, as in decode). */
    if (do_output) {
        float *last_x = x_batch + (size_t)(n_tokens - 1) * dim;
        rmsnorm(s->xb, last_x, s->output_norm_w, dim, c->rms_norm_eps);
        if (qp_tok >= 0) qprobe_final(s->xb, dim, qp_pos);
        matmul(s->logits, s->xb, w->output, dim, c->vocab_size, w->type_output);
        if (c->logit_scale != 1.0f) {
            for (int i = 0; i < c->vocab_size; i++) s->logits[i] *= c->logit_scale;
        }
        if (c->f_final_logit_softcapping > 0) {
            float inv_cap = 1.0f / c->f_final_logit_softcapping;
            for (int i = 0; i < c->vocab_size; i++)
                s->logits[i] = tanhf(s->logits[i] * inv_cap) * c->f_final_logit_softcapping;
        }
        if (qp_tok >= 0) {
            qprobe_logits(s->logits, c->vocab_size, qp_pos);
            qprobe_end();
        }
    }
    free(buf);
    return s->logits;
}

float *model_forward_prefill_muse_glimmer(model_t *m, const int *tokens,
                                          int n_tokens, int start_pos,
                                          volatile int *interrupt)
{
    model_config_t *c = &m->config;
    /* Bounds check: truncate like the generic prefill. */
    if (start_pos + n_tokens > c->max_seq_len) {
        int orig = n_tokens;
        n_tokens = c->max_seq_len - start_pos;
        if (n_tokens <= 0) {
            fprintf(stderr, "WARN: prefill start_pos=%d >= max_seq_len=%d, skipping\n",
                    start_pos, c->max_seq_len);
            return m->state.logits;
        }
        fprintf(stderr, "WARN: prefill truncating %d->%d tokens (start_pos=%d, max_seq_len=%d)\n",
                orig, n_tokens, start_pos, c->max_seq_len);
    }
    if (n_tokens <= 0) return m->state.logits;

    if (getenv("PICOLM_MG_NO_BATCH")) {
        /* Per-token decode loop -- output-parity debugging only. */
        qprobe_set_last_pos(start_pos + n_tokens - 1);
        g_is_prefill = 1;
        for (int i = 0; i < n_tokens; i++) {
            if (interrupt && *interrupt) break;
            (void)model_forward_muse_glimmer(m, tokens[i], start_pos + i);
        }
        g_is_prefill = 0;
        return m->state.logits;
    }

    /* Chunk internally so the batch arena stays bounded (the default
     * context is 1M tokens). PICOLM_MG_PREFILL_CHUNK=0 = whole prompt. */
    int chunk = 256;
    const char *ce = getenv("PICOLM_MG_PREFILL_CHUNK");
    if (ce) chunk = atoi(ce);
    if (chunk <= 0) chunk = n_tokens;

    qprobe_set_last_pos(start_pos + n_tokens - 1);
    g_is_prefill = 1;
    float *ret = m->state.logits;
    for (int off = 0; off < n_tokens; off += chunk) {
        int cn = n_tokens - off; if (cn > chunk) cn = chunk;
        ret = model_forward_prefill_muse_glimmer_batched(
            m, tokens + off, cn, start_pos + off, off + cn == n_tokens, interrupt);
        if (!ret) break;
    }
    g_is_prefill = 0;
    return ret;
}
