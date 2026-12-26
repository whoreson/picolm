/*
 * model_falconh1.c -- Falcon-H1: hybrid attention + Mamba2 (every layer)
 *
 * Every layer:
 *   1. RMSNorm -> Attention (QKV+RoPE+causal) -> W_out
 *   2. RMSNorm (same norm input) -> Mamba2 (conv1d+recurrence) -> W_out
 *   3. x = x + attn + ssm -> RMSNorm -> SwiGLU FFN
 *
 * All dimensions from model_config_t. Mamba2 recurrence = exact ggml ssm_scan.
 */

#include <math.h>
#include <string.h>
#include "model.h"
#include "model_internal.h"
#include "tensor.h"
#include "quant.h"
#include "tools/q4probe/qprobe.h"
#ifdef PICOLM_VIZ
#include "viz.h"
#endif

static inline float fh1_softplus(float x) {
    if (x > 20.0f) return x;
    if (x < -20.0f) return expf(x);
    return log1pf(expf(x));
}

/* Mamba2 per-token core: EXACT ggml ssm_scan (scalar A branch), starting
 * from one row of the ssm_in projection (z_row, [proj]) and writing the
 * normed SSM output (y_out, [d_inner]). The conv1d and recurrence state
 * in run_state_t are advanced in place, so tokens MUST be fed through
 * here in position order -- the batched prefill batches only the two
 * ssm_in / ssm_out projections and calls this serially, token by token.
 * State updated once per output lane (head_vdim x per head per token). */
static void fh1_mamba2_token(const model_config_t *c, run_state_t *s,
                              const float *z_row, float *y_out,
                              const layer_weights_t *lw, int l)
{
    int d_inner = c->ssm_d_inner;
    int d_state = c->ssm_d_state;
    int n_group = c->ssm_n_group;
    int dt_rank = c->ssm_dt_rank;
    int d_conv = c->ssm_d_conv;
    int conv_dim = d_inner + 2 * n_group * d_state;
    int head_vdim = d_inner / dt_rank;

    /* SSM state is indexed by logical layer l (the viz_layer_permute()
     * result), NOT by execution slot -- deliberately different from the
     * generic path's attn_ordinal KV convention. Decode and batched
     * prefill both use l here; changing one without the other silently
     * desyncs the recurrence state. */
    float *conv_state = s->ssm_conv_state[l];
    float *state = s->ssm_state[l];
    const float *conv1d_w = s->ssm_conv1d_w[l];
    const float *a_w = s->ssm_a_w[l];
    const float *d_w = s->ssm_d_w[l];
    const float *dt_w = s->ssm_dt_w[l];
    const float *norm_w = s->ssm_norm_w[l];

    float *conv_out = alloca(conv_dim * sizeof(float));
    float *y = y_out;

    /* Layout of z_row: [z(0:d_inner) | xBC(d_inner:conv_dim+d_inner) | dt(conv_dim+d_inner:proj)] */
    const float *z_pre = z_row;                       /* [d_inner] -- for swiglu later */
    const float *xBC = z_row + d_inner;               /* [conv_dim] -- conv input */
    const float *dt_raw = z_row + d_inner + conv_dim; /* [dt_rank] */

    /* conv1d + bias + silu over xBC
     * Compute BEFORE shifting conv_state (like Qwen SSM does).
     * conv_state holds [t-(d_conv-1), ..., t-1], new input is xBC. */
    {
        const float *conv1d_b = lw->ssm_conv1d_b ? (const float *)lw->ssm_conv1d_b : NULL;
        int cs_stride = conv_dim;
        int n_state_rows = d_conv - 1;
        for (int c = 0; c < conv_dim; c++) {
            float sum = 0.0f;
            /* ssm_conv1d_w is a raw GGUF memcpy: ne[0]=d_conv (tap), ne[1]=conv_dim
             * (channel), so element (tap, channel) is at tap + channel*d_conv --
             * same layout model_ssm.c uses. NOT [tap][channel] row-major. */
            for (int t = 0; t < n_state_rows; t++)
                sum += conv1d_w[t + c * d_conv] * conv_state[t * cs_stride + c];
            sum += conv1d_w[(d_conv - 1) + c * d_conv] * xBC[c];
            if (conv1d_b) sum += conv1d_b[c];
            float sig = 1.0f / (1.0f + expf(-sum));
            conv_out[c] = sum * sig;
        }
        /* Shift conv_state and append new input */
        for (int r = 0; r < n_state_rows - 1; r++)
            memcpy(conv_state + r * cs_stride, conv_state + (r + 1) * cs_stride, cs_stride * sizeof(float));
        memcpy(conv_state + (n_state_rows - 1) * cs_stride, xBC, conv_dim * sizeof(float));
    }

    /* After conv: split conv_out = [X(0:d_inner) | B(d_inner:d_inner+n_group*d_state) | C(...:conv_dim)] */
    const float *X = conv_out;
    const float *B = conv_out + d_inner;
    const float *C = conv_out + d_inner + n_group * d_state;

    /* Mamba2 recurrence */
    for (int h = 0; h < dt_rank; h++) {
        float dt_soft = fh1_softplus(dt_raw[h] + dt_w[h]);
        float dA = expf(dt_soft * a_w[h]);
        for (int i1 = 0; i1 < head_vdim; i1++) {
            float xdt = X[h * head_vdim + i1] * dt_soft;
            float acc = 0.0f;
            /* ggml state is {d_state, head_dim, n_head}: each output lane
             * ii = h*head_vdim + i1 has its OWN d_state-wide state vector
             * at ii*d_state. Collapsing this to h*d_state reuses one state
             * for all head_vdim lanes and corrupts the recurrence. */
            int soff = (h * head_vdim + i1) * d_state;
            for (int i = 0; i < d_state; i++) {
                float st = state[soff + i] * dA + B[i] * xdt;
                acc += st * C[i];
                state[soff + i] = st;
            }
            y[h * head_vdim + i1] = acc;
        }
    }

    if (getenv("PICOLM_DBG_SSM") && l == 0) {
        fprintf(stderr, "[SSMDBG l0] z_row z[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                z_row[0], z_row[1], z_row[2], z_row[3]);
        fprintf(stderr, "[SSMDBG l0] xBC[:4]   ={%.6f,%.6f,%.6f,%.6f}\n",
                xBC[0], xBC[1], xBC[2], xBC[3]);
        fprintf(stderr, "[SSMDBG l0] dt_raw[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                dt_raw[0], dt_raw[1], dt_raw[2], dt_raw[3]);
        fprintf(stderr, "[SSMDBG l0] conv_out X[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                X[0], X[1], X[2], X[3]);
        fprintf(stderr, "[SSMDBG l0] conv B[:4] ={%.6f,%.6f,%.6f,%.6f}\n",
                B[0], B[1], B[2], B[3]);
        fprintf(stderr, "[SSMDBG l0] conv C[:4] ={%.6f,%.6f,%.6f,%.6f}\n",
                C[0], C[1], C[2], C[3]);
        fprintf(stderr, "[SSMDBG l0] a_w[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                a_w[0], a_w[1], a_w[2], a_w[3]);
        fprintf(stderr, "[SSMDBG l0] d_w[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                d_w[0], d_w[1], d_w[2], d_w[3]);
        fprintf(stderr, "[SSMDBG l0] dt_w[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                dt_w[0], dt_w[1], dt_w[2], dt_w[3]);
        fprintf(stderr, "[SSMDBG l0] y(rec)  [:4]={%.6f,%.6f,%.6f,%.6f}\n",
                y[0], y[1], y[2], y[3]);
    }

    /* D skip: y += X * d_w */
    for (int h = 0; h < dt_rank; h++) {
        float dv = d_w[h];
        for (int i1 = 0; i1 < head_vdim; i1++)
            y[h * head_vdim + i1] += X[h * head_vdim + i1] * dv;
    }

    /* SwiGLU split: y = silu(z) * y -- uses z (pre-conv projection), NOT X */
    for (int i = 0; i < d_inner; i++)
        y[i] = (z_pre[i] / (1.0f + expf(-z_pre[i]))) * y[i];

    /* Grouped RMS norm -- ONLY if ssm_norm exists (reference guards the whole
     * norm on model.layers[il].ssm_norm; when absent, y is used as-is).
     * Reshape {d_inner/n_group, n_group}: one RMS over each group segment,
     * scaled by the d_inner-wide gamma (NOT head_vdim-wide, NOT i % head_vdim).
     * n_group=1 in the whole family => a single group of d_inner. */
    if (norm_w) {
        int group_size = d_inner / n_group;
        for (int g = 0; g < n_group; g++) {
            float mean = 0.0f;
            for (int i = 0; i < group_size; i++) {
                float v = y[g * group_size + i]; mean += v * v;
            }
            float inv = 1.0f / sqrtf(mean / group_size + c->rms_norm_eps);
            for (int i = 0; i < group_size; i++)
                y[g * group_size + i] *= inv * norm_w[g * group_size + i];
        }
    }

    if (getenv("PICOLM_DBG_SSM") && l == 0) {
        fprintf(stderr, "[SSMDBG l0] y(after swiglu+rms)[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                y[0], y[1], y[2], y[3]);
    }
}

/* Mamba2 decode: ssm_in projection, per-token core, ssm_out projection. */
static void fh1_mamba2_decode(const model_config_t *c, run_state_t *s,
                               const float *xb, float *ssm_out_buf,
                               const layer_weights_t *lw, int l)
{
    int dim = c->n_embd;
    int d_inner = c->ssm_d_inner;
    int conv_dim = d_inner + 2 * c->ssm_n_group * c->ssm_d_state;
    int proj = conv_dim + d_inner + c->ssm_dt_rank;

    float *proj_out = alloca(proj * sizeof(float));
    float *y = alloca(d_inner * sizeof(float));

    matmul(proj_out, xb, lw->ssm_in, dim, proj, lw->type_ssm_in);
    fh1_mamba2_token(c, s, proj_out, y, lw, l);
    matmul(ssm_out_buf, y, lw->ssm_out, d_inner, dim, lw->type_ssm_out);
    if (getenv("PICOLM_DBG_SSM") && l == 0) {
        fprintf(stderr, "[SSMDBG l0] ssm_out_proj[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                ssm_out_buf[0], ssm_out_buf[1], ssm_out_buf[2], ssm_out_buf[3]);
    }
}

/* ---- DECODE ---- */

float *model_forward_falconh1(model_t *m, int token, int pos)
{
    model_config_t *c = &m->config;
    run_state_t *s = &m->state;
    const model_weights_t *w = &m->weights;

    int dim = c->n_embd;
    int n_heads = c->n_heads;
    int n_kv = c->n_kv_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv * head_dim;
    int half_dim = head_dim / 2;

    const float *cos_pos = s->rope_cos + (size_t)pos * half_dim;
    const float *sin_pos = s->rope_sin + (size_t)pos * half_dim;

    /* Token embedding */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        const void *row = (const uint8_t *)w->token_embd + (size_t)token * row_bytes;
        dequantize_row(row, s->x, dim, w->type_token_embd);
        if (getenv("PICOLM_DBG_EMB")) {
            fprintf(stderr, "EMB pos=%d tok=%d x[0:8]=", pos, token);
            for (int _di = 0; _di < 8; _di++)
                fprintf(stderr, " %.6g", s->x[_di]);
            fprintf(stderr, "\n");
        }
    }

    /* Temp buffers:
     * s->q       = Q [n_heads*head_dim]
     * s->xb2     = used for K tmp, V tmp, attn_out, ssm_out (reused)
     * s->hb/hb2  = FFN gate/up
     * s->xb      = normed input, post-FFN residual target
     */
    float *k_tmp = s->xb2;   /* reuse xb2 for K projection */
    /* NOTE: do NOT qprobe_set_last_pos(pos) here -- the first token would
     * pin the capture to pos 0. The prefill wrappers set the last prompt
     * position once, before the loop (see below). */

    for (int slot = 0; slot < c->n_layers; slot++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

        qprobe_begin(c->arch_name, "?", getenv("PICOLM_QPROBE_PROMPT"),
                     c->vocab_size, pos);
        qprobe_layer(l, "in", s->x, dim, pos);

#ifdef PICOLM_VIZ
        /* Layer skip: toggled by VNC mouse click, zero overhead when unused.
         * Pass through: residual stays unchanged, no KV/SSM state advanced
         * (same convention as the generic decode path). */
        if (viz_layer_skip(l)) {
            viz_push_row(l, pos, s->x, dim);
            BENCH_LAYER_END(l, g_is_prefill);
            continue;
        }
#endif

        /* RMSNorm */
        rmsnorm(s->xb, s->x, s->attn_norm_w[l], dim, c->rms_norm_eps);
        if (getenv("PICOLM_DBG_L0") && l == 0) {
            fprintf(stderr, "[L0DBG] x(res)  [:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    s->x[0], s->x[1], s->x[2], s->x[3]);
            fprintf(stderr, "[L0DBG] attnnorm[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    s->attn_norm_w[l][0], s->attn_norm_w[l][1],
                    s->attn_norm_w[l][2], s->attn_norm_w[l][3]);
            fprintf(stderr, "[L0DBG] ffnnorm [:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    s->post_attn_norm_w[l][0], s->post_attn_norm_w[l][1],
                    s->post_attn_norm_w[l][2], s->post_attn_norm_w[l][3]);
            fprintf(stderr, "[L0DBG] pos=%d cos[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    pos, cos_pos[0], cos_pos[1], cos_pos[2], cos_pos[3]);
            fprintf(stderr, "[L0DBG]       sin[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    sin_pos[0], sin_pos[1], sin_pos[2], sin_pos[3]);
        }

        /* Q */
        matmul(s->q, s->xb, lw->attn_q, dim, q_dim, lw->type_attn_q);

        /* K */
        matmul(k_tmp, s->xb, lw->attn_k, dim, kv_dim, lw->type_attn_k);

        if (getenv("PICOLM_DBG_L0") && l == 0) {
            fprintf(stderr, "[L0DBG] xb[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    s->xb[0], s->xb[1], s->xb[2], s->xb[3]);
            fprintf(stderr, "[L0DBG] q[:4] ={%.6f,%.6f,%.6f,%.6f}\n",
                    s->q[0], s->q[1], s->q[2], s->q[3]);
            fprintf(stderr, "[L0DBG] k[:4] ={%.6f,%.6f,%.6f,%.6f}\n",
                    k_tmp[0], k_tmp[1], k_tmp[2], k_tmp[3]);
        }

        /* RoPE (applied BEFORE KV cache store, like the generic path) */
        rope(s->q, k_tmp, head_dim, n_heads, n_kv,
             cos_pos, sin_pos, c->rope_type, half_dim);

        /* K -> store in cache (already rope'd), honoring the KV cache
         * quantization type exactly like the generic decode path does
         * (Q8_0/Q4_0 are contiguous rows; TQ3/TQ4/F16 are per-head).
         * The cache layer index is logical l (viz_layer_permute result),
         * NOT the execution slot / generic attn_ordinal convention --
         * batched prefill indexes identically, and both must stay in
         * sync or prefilled KV rows are read by the wrong layer. */
        {
            uint8_t *key_pos = s->key_cache
                + (size_t)l * (size_t)c->max_seq_len * s->kv_row_size_k
                + (size_t)pos * s->kv_row_size_k;
            /* -khad: rotate K into the Hadamard domain before quantizing
             * (generic decode path, model_core.c). The flag is force-
             * disabled for F16 and for TQ3/TQ4 caches at init, so the
             * TQ branches below never see it. */
            if (s->kv_hadamard_k && s->kv_type_k != KV_CACHE_F16) {
                for (int hkv = 0; hkv < n_kv; hkv++)
                    picolm_hadamard_transform(k_tmp + hkv * head_dim, head_dim, s->kv_hadamard_size);
            }
            if (s->kv_type_k == KV_CACHE_Q8_0) {
                quantize_row_q8_0(k_tmp, key_pos, kv_dim);
            } else if (s->kv_type_k == KV_CACHE_Q4_0) {
                quantize_row_q4_0(k_tmp, key_pos, kv_dim);
            } else if (s->kv_type_k == KV_CACHE_TQ3) {
                for (int h = 0; h < n_kv; h++)
                    quantize_row_tq3(k_tmp + h * head_dim,
                                     key_pos + h * s->kv_head_stride_k, head_dim);
            } else if (s->kv_type_k == KV_CACHE_TQ4) {
                for (int h = 0; h < n_kv; h++)
                    quantize_row_tq4(k_tmp + h * head_dim,
                                     key_pos + h * s->kv_head_stride_k, head_dim);
            } else {
                for (int hkv = 0; hkv < n_kv; hkv++) {
                    uint16_t *kf = (uint16_t *)(key_pos + hkv * s->kv_head_stride_k);
                    for (int d = 0; d < head_dim; d++)
                        kf[d] = fp32_to_fp16(k_tmp[hkv * head_dim + d]);
                }
            }
        }

        /* V + store in cache */
        {
            float *v_tmp = s->xb2;
            matmul(v_tmp, s->xb, lw->attn_v, dim, kv_dim, lw->type_attn_v);
            uint8_t *val_pos = s->val_cache
                + (size_t)l * (size_t)c->max_seq_len * s->kv_row_size_v
                + (size_t)pos * s->kv_row_size_v;
            /* -vhad: rotate V before quantizing (generic decode path). */
            if (s->kv_hadamard_v && s->kv_type_v != KV_CACHE_F16) {
                for (int hkv = 0; hkv < n_kv; hkv++)
                    picolm_hadamard_transform(v_tmp + hkv * head_dim, head_dim, s->kv_hadamard_size);
            }
            if (s->kv_type_v == KV_CACHE_Q8_0) {
                quantize_row_q8_0(v_tmp, val_pos, kv_dim);
            } else if (s->kv_type_v == KV_CACHE_Q4_0) {
                quantize_row_q4_0(v_tmp, val_pos, kv_dim);
            } else if (s->kv_type_v == KV_CACHE_TQ3) {
                for (int h = 0; h < n_kv; h++)
                    quantize_row_tq3(v_tmp + h * head_dim,
                                     val_pos + h * s->kv_head_stride_v, head_dim);
            } else if (s->kv_type_v == KV_CACHE_TQ4) {
                for (int h = 0; h < n_kv; h++)
                    quantize_row_tq4(v_tmp + h * head_dim,
                                     val_pos + h * s->kv_head_stride_v, head_dim);
            } else {
                for (int hkv = 0; hkv < n_kv; hkv++) {
                    uint16_t *vf = (uint16_t *)(val_pos + hkv * s->kv_head_stride_v);
                    for (int d = 0; d < head_dim; d++)
                        vf[d] = fp32_to_fp16(v_tmp[hkv * head_dim + d]);
                }
            }
        }

        /* Rotate Q into the domain the stored K lives in, before scoring
         * -- exactly as the generic decode path does: -khad (Hadamard
         * size from init), or TQ4's internal WHT. The two are mutually
         * exclusive (hadamard flags are disabled for TQ caches at init).
         * TQ3 needs no rotation (its K is dequantized back to the
         * original domain). */
        if (s->kv_hadamard_k) {
            for (int h = 0; h < n_heads; h++)
                picolm_hadamard_transform(s->q + h * head_dim, head_dim, s->kv_hadamard_size);
        } else if (s->kv_type_k == KV_CACHE_TQ4) {
            for (int h = 0; h < n_heads; h++)
                picolm_hadamard_transform(s->q + h * head_dim, head_dim, TQ4_BLOCK_SIZE);
        }

        /* Attention decode */
        {
            attn_group_ctx_t gctx;
            gctx.kv_h = l;
            gctx.kv_mul = n_heads / n_kv;
            gctx.n_kv_heads = n_kv;
            gctx.head_dim = head_dim;
            gctx.pos = pos;
            gctx.kv_type_k = s->kv_type_k;
            gctx.kv_type_v = s->kv_type_v;
            gctx.kv_row_size_k = s->kv_row_size_k;
            gctx.kv_row_size_v = s->kv_row_size_v;
            gctx.kv_head_stride_k = s->kv_head_stride_k;
            gctx.kv_head_stride_v = s->kv_head_stride_v;
            gctx.kcache = s->key_cache
                + (size_t)l * (size_t)c->max_seq_len * s->kv_row_size_k;
            gctx.vcache = s->val_cache
                + (size_t)l * (size_t)c->max_seq_len * s->kv_row_size_v;
            gctx.q = s->q;
            gctx.xb = s->xb2;  /* attn output goes here */
            gctx.attn_scale = 1.0f / sqrtf((double)head_dim);
            gctx.kv_hadamard_k = s->kv_hadamard_k;
            gctx.kv_hadamard_v = s->kv_hadamard_v;
            gctx.kv_hadamard_size = s->kv_hadamard_size;
            gctx.n_swa = 0;
            attention_decode(&gctx);
            /* -vhad: the attention output is still in the Hadamard domain;
             * rotate each head back (generic decode path, Point D). */
            if (s->kv_hadamard_v) {
                for (int h = 0; h < n_heads; h++)
                    picolm_hadamard_transform(s->xb2 + h * head_dim, head_dim, s->kv_hadamard_size);
            }
            /* Output projection into s->hb (distinct from the xb2 input!):
             * matmul reads x for every output row, so an in-place
             * matmul(xb2, xb2) corrupts x[0..i) before rows >i are computed
             * (and races under the threaded F32/BF16 pool). s->xb must also
             * survive -- the SSM branch below reads it -- so neither xb nor
             * xb2 can be the destination. */
            matmul(s->hb, s->xb2, lw->attn_output, q_dim, dim, lw->type_attn_output);
        }
        vec_add(s->x, s->hb, dim);

        /* SSM branch (output into s->hb area as scratch) */
        fh1_mamba2_decode(c, s, s->xb, s->hb, lw, l);

        if (getenv("PICOLM_DBG_L0") && l == 0) {
            fprintf(stderr, "[L0DBG] attn_preproj[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3]);
            fprintf(stderr, "[L0DBG] ssm_out [:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    s->hb[0], s->hb[1], s->hb[2], s->hb[3]);
        }

        /* x += ssm_out (attn_out was already added above; s->hb is reused
         * by the SSM branch, which is why the attn residual lands first) */
        if (getenv("PICOLM_FH1_NOSSM")) {
            /* diagnostic: skip the SSM residual to isolate attention vs SSM */
        } else {
            vec_add(s->x, s->hb, dim);
        }

        /* FFN: RMSNorm -> SwiGLU */
        if (!getenv("PICOLM_FH1_NOFFN")) {
            rmsnorm(s->xb, s->x, s->post_attn_norm_w[l], dim, c->rms_norm_eps);
            matmul(s->hb, s->xb, lw->ffn_gate, dim, c->n_ffn, lw->type_ffn_gate);
            matmul(s->hb2, s->xb, lw->ffn_up, dim, c->n_ffn, lw->type_ffn_up);
            for (int i = 0; i < c->n_ffn; i++)
                s->hb[i] = (s->hb[i] / (1.0f + expf(-s->hb[i]))) * s->hb2[i];
            matmul(s->xb2, s->hb, lw->ffn_down, c->n_ffn, dim, lw->type_ffn_down);
            vec_add(s->x, s->xb2, dim);
        } /* else diagnostic: skip FFN */

        qprobe_layer(l, "res", s->x, dim, pos);
#ifdef PICOLM_VIZ
        viz_push_row(l, pos, s->x, dim);
#endif
        BENCH_LAYER_END(l, g_is_prefill);
    }

    /* Final norm + logits */
    rmsnorm(s->xb, s->x, s->output_norm_w, dim, c->rms_norm_eps);
    qprobe_final(s->xb, dim, pos);
    matmul(s->logits, s->xb, w->output, dim, c->vocab_size, w->type_output);
    qprobe_logits(s->logits, c->vocab_size, pos);
    /* Only close on the capture position: qprobe_end() resets the probe
     * state to "off", so closing after every token kills all later
     * captures (the generic path guards this with qp_at(pos)). */
    if (pos == qprobe_target_pos()) qprobe_end();

    return s->logits;
}

/* ---- PREFILL (batched) ----
 *
 * Projections, norms, attention and FFN run batched (matmul_batch /
 * batch_attention_layer / tensor_parallel_for over tokens, as in the
 * generic prefill). The Mamba2 core is the one exception: conv1d and
 * recurrence state advance token by token, so the ssm_in projection is
 * batched but fh1_mamba2_token() runs serially in position order, then
 * the ssm_out projection is batched. Every layer therefore sees the
 * same xb (the attn_norm output) for both branches, exactly as decode
 * does. PICOLM_FH1_NO_BATCH=1 falls back to the per-token decode loop
 * (kept for output-parity debugging).
 *
 * -khad/-vhad: the KV store rotates K/V into the Hadamard domain before
 * quantization, Q is rotated to match before batch_attention_layer(), and
 * the attention output is rotated back after -- the generic prefill
 * convention (batch_attention_layer readers invert the rotation when
 * dequantizing). TQ3/TQ4 caches get no extra rotation: their flags are
 * disabled at init and quantize_row_tq3/tq4 rotate internally.
 */

/* Parallel per-token helpers. Local copies of the generic prefill tasks
 * (model_core.c) -- those are static there. Each task touches only its
 * own token rows / KV-cache row, so tensor_parallel_for is safe. */
typedef struct { float *out, *x; const float *w; int dim; float eps; } fh1_rmsnorm_ctx_t;
static void fh1_rmsnorm_task(int idx, void *ctxp)
{
    fh1_rmsnorm_ctx_t *ctx = (fh1_rmsnorm_ctx_t *)ctxp;
    rmsnorm(ctx->out + (size_t)idx * ctx->dim, ctx->x + (size_t)idx * ctx->dim,
            ctx->w, ctx->dim, ctx->eps);
}

typedef struct { float *a, *b; int dim; } fh1_add_ctx_t;
static void fh1_add_task(int idx, void *ctxp)
{
    fh1_add_ctx_t *ctx = (fh1_add_ctx_t *)ctxp;
    float *a = ctx->a + (size_t)idx * ctx->dim;
    const float *b = ctx->b + (size_t)idx * ctx->dim;
    for (int d2 = 0; d2 < ctx->dim; d2++) a[d2] += b[d2];
}

typedef struct { float *hb, *hb2; int n_ffn; } fh1_silu_mul_ctx_t;
static void fh1_silu_mul_task(int idx, void *ctxp)
{
    fh1_silu_mul_ctx_t *ctx = (fh1_silu_mul_ctx_t *)ctxp;
    silu_mul(ctx->hb + (size_t)idx * ctx->n_ffn,
             ctx->hb + (size_t)idx * ctx->n_ffn,
             ctx->hb2 + (size_t)idx * ctx->n_ffn, ctx->n_ffn);
}

/* Per-token RoPE + KV store. Mirrors batch_rope_kv_task (model_core.c)
 * minus Q/K norm (Falcon-H1 has none), plus the -khad/-vhad K/V rotations
 * before quantization. */
typedef struct {
    run_state_t *s;
    const model_config_t *c;
    float *q_batch, *k_batch, *v_batch;
    uint8_t *kcl, *vcl;
    int start_pos, q_dim, kv_dim, head_dim, n_heads, n_kv, rope_half;
} fh1_rope_kv_ctx_t;

static void fh1_rope_kv_task(int bi, void *ctxp)
{
    const fh1_rope_kv_ctx_t *x = (const fh1_rope_kv_ctx_t *)ctxp;
    run_state_t *s = x->s;
    const int head_dim = x->head_dim, n_heads = x->n_heads, n_kv = x->n_kv;
    const int pos = x->start_pos + bi;
    float *q_pos = x->q_batch + (size_t)bi * x->q_dim;
    float *k_pos = x->k_batch + (size_t)bi * x->kv_dim;
    float *v_pos = x->v_batch + (size_t)bi * x->kv_dim;
    const float *cos_pos = s->rope_cos + (size_t)pos * x->rope_half;
    const float *sin_pos = s->rope_sin + (size_t)pos * x->rope_half;

    rope(q_pos, k_pos, head_dim, n_heads, n_kv, cos_pos, sin_pos, x->c->rope_type, x->rope_half);

    uint8_t *kp = x->kcl + (size_t)pos * s->kv_row_size_k;
    uint8_t *vp = x->vcl + (size_t)pos * s->kv_row_size_v;
    if (s->kv_hadamard_k && s->kv_type_k != KV_CACHE_F16)
        for (int hkv = 0; hkv < n_kv; hkv++)
            picolm_hadamard_transform(k_pos + hkv * head_dim, head_dim, s->kv_hadamard_size);
    if (s->kv_type_k == KV_CACHE_Q8_0) quantize_row_q8_0(k_pos, kp, x->kv_dim);
    else if (s->kv_type_k == KV_CACHE_Q4_0) quantize_row_q4_0(k_pos, kp, x->kv_dim);
    else if (s->kv_type_k == KV_CACHE_TQ3)
        for (int hkv = 0; hkv < n_kv; hkv++)
            quantize_row_tq3(k_pos + hkv * head_dim, kp + hkv * s->kv_head_stride_k, head_dim);
    else if (s->kv_type_k == KV_CACHE_TQ4)
        for (int hkv = 0; hkv < n_kv; hkv++)
            quantize_row_tq4(k_pos + hkv * head_dim, kp + hkv * s->kv_head_stride_k, head_dim);
    else
        for (int hkv = 0; hkv < n_kv; hkv++) {
            const float *k_head = k_pos + hkv * head_dim;
            uint16_t *kf = (uint16_t *)(kp + hkv * s->kv_head_stride_k);
            for (int d2 = 0; d2 < head_dim; d2++) kf[d2] = fp32_to_fp16(k_head[d2]);
        }
    if (s->kv_hadamard_v && s->kv_type_v != KV_CACHE_F16)
        for (int hkv = 0; hkv < n_kv; hkv++)
            picolm_hadamard_transform(v_pos + hkv * head_dim, head_dim, s->kv_hadamard_size);
    if (s->kv_type_v == KV_CACHE_Q8_0) quantize_row_q8_0(v_pos, vp, x->kv_dim);
    else if (s->kv_type_v == KV_CACHE_Q4_0) quantize_row_q4_0(v_pos, vp, x->kv_dim);
    else if (s->kv_type_v == KV_CACHE_TQ3)
        for (int hkv = 0; hkv < n_kv; hkv++)
            quantize_row_tq3(v_pos + hkv * head_dim, vp + hkv * s->kv_head_stride_v, head_dim);
    else if (s->kv_type_v == KV_CACHE_TQ4)
        for (int hkv = 0; hkv < n_kv; hkv++)
            quantize_row_tq4(v_pos + hkv * head_dim, vp + hkv * s->kv_head_stride_v, head_dim);
    else
        for (int hkv = 0; hkv < n_kv; hkv++) {
            const float *v_head = v_pos + hkv * head_dim;
            uint16_t *vf = (uint16_t *)(vp + hkv * s->kv_head_stride_v);
            for (int d2 = 0; d2 < head_dim; d2++) vf[d2] = fp32_to_fp16(v_head[d2]);
        }
}

#ifdef PICOLM_GPU
#define FH1_CLEAR_GPU tensor_set_gpu_tensor(NULL, 0)
#else
#define FH1_CLEAR_GPU ((void)0)
#endif

static float *model_forward_prefill_falconh1_batched(model_t *m, const int *tokens,
                                                    int n_tokens, int start_pos,
                                                    volatile int *interrupt)
{
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    int dim = c->n_embd, n_ffn = c->n_ffn;
    int n_heads = c->n_heads, n_kv = c->n_kv_heads, head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv * head_dim;
    int d_inner = c->ssm_d_inner, d_state = c->ssm_d_state;
    int n_group = c->ssm_n_group, dt_rank = c->ssm_dt_rank;
    int conv_dim = d_inner + 2 * n_group * d_state;
    int proj = conv_dim + d_inner + dt_rank;
    int seq_len = c->max_seq_len;
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : head_dim;
    int rope_half = rope_dim / 2;
    const float attn_scale = (c->attn_score_scale > 0.0f)
        ? c->attn_score_scale : 1.0f / sqrtf((float)head_dim);
    /* Diagnostics, matching the decode path: NOSSM skips only the SSM
     * residual (state still advances); NOFFN skips the FFN entirely. */
    const int no_ssm_add = getenv("PICOLM_FH1_NOSSM") != NULL;
    const int no_ffn = getenv("PICOLM_FH1_NOFFN") != NULL;

    if (n_tokens > 0) qprobe_set_last_pos(start_pos + n_tokens - 1);
    const int qp_pos = qprobe_target_pos();
    const int qp_tok = (qp_pos >= start_pos && qp_pos < start_pos + n_tokens)
                     ? qp_pos - start_pos : -1;
    if (qp_tok >= 0)
        qprobe_begin(c->arch_name[0] ? c->arch_name : "falcon-h1", "?",
                     getenv("PICOLM_QPROBE_PROMPT"), c->vocab_size, qp_pos);

    /* Batch arena: one malloc, one stride per buffer (stated here, as in
     * the generic prefill). matmul_batch/matmul_dual_batch require the
     * activation stride to equal the input dim, so every buffer's stride
     * is exactly the dim of the projection that writes it. */
    size_t bs = (size_t)n_tokens;
    size_t sz = bs * (size_t)(3 * dim + 2 * q_dim + 2 * kv_dim + proj + d_inner + 2 * n_ffn);
    float *buf = (float *)malloc(sz * sizeof(float));
    if (!buf) { fprintf(stderr, "OOM: falcon-h1 prefill batch\n"); exit(1); }
    float *p = buf;
    float *x_batch     = p; p += bs * dim;      /* residual stream, stride dim */
    float *xb_batch    = p; p += bs * dim;      /* rmsnorm out, stride dim */
    float *q_batch     = p; p += bs * q_dim;    /* Q, stride q_dim */
    float *k_batch     = p; p += bs * kv_dim;   /* K, stride kv_dim */
    float *v_batch     = p; p += bs * kv_dim;   /* V, stride kv_dim */
    float *attn_batch  = p; p += bs * q_dim;    /* batch_attention_layer out, stride q_dim */
    float *res_batch   = p; p += bs * dim;      /* attn_output / ssm_out result, stride dim */
    float *z_batch     = p; p += bs * proj;     /* ssm_in out, stride proj */
    float *y_batch     = p; p += bs * d_inner;  /* normed SSM out, stride d_inner */
    float *hb_batch    = p; p += bs * n_ffn;    /* FFN gate, stride n_ffn */
    float *hb2_batch   = p; p += bs * n_ffn;    /* FFN up, stride n_ffn */

    /* Embedding lookup (batched) */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        for (int bi = 0; bi < n_tokens; bi++) {
            const void *er = (const uint8_t *)w->token_embd + (size_t)tokens[bi] * row_bytes;
            dequantize_row(er, x_batch + (size_t)bi * dim, dim, w->type_token_embd);
        }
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
         * Pass through: batch stays unchanged, no KV rows written and no
         * SSM state advanced (same convention as the generic prefill). */
        if (viz_layer_skip(l)) {
            viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
            BENCH_LAYER_END(l, 1);
            continue;
        }
#endif

        /* RMSNorm (attn) -- input to BOTH branches, as in decode. */
        {
            fh1_rmsnorm_ctx_t rctx = { xb_batch, x_batch, s->attn_norm_w[l], dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, fh1_rmsnorm_task, &rctx);
        }

        /* Q, then K+V (batched). Falcon has no attn biases or Q/K norm. */
        tensor_set_repacked(NULL); FH1_CLEAR_GPU;
        matmul_batch(q_batch, xb_batch, n_tokens, lw->attn_q, dim, q_dim, lw->type_attn_q);
        matmul_dual_batch(k_batch, v_batch, xb_batch, n_tokens,
                          lw->attn_k, lw->attn_v, dim, kv_dim,
                          lw->type_attn_k, lw->type_attn_v);

        /* RoPE + KV store, per token (independent rows, parallel). Every
         * layer attends, and the KV-cache layer index is logical l
         * (viz_layer_permute result), NOT the execution slot / generic
         * attn_ordinal convention -- identical to decode, and both must
         * stay in sync or prefilled KV rows are read by the wrong layer. */
        {
            uint8_t *kcl = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
            uint8_t *vcl = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;
            fh1_rope_kv_ctx_t rkc = { s, c, q_batch, k_batch, v_batch, kcl, vcl,
                                      start_pos, q_dim, kv_dim, head_dim,
                                      n_heads, n_kv, rope_half };
            tensor_parallel_for(n_tokens, fh1_rope_kv_task, &rkc);

            /* -khad: rotate Q into the stored K's domain (generic prefill). */
            if (s->kv_hadamard_k) {
                for (int bi = 0; bi < n_tokens; bi++)
                    for (int h = 0; h < n_heads; h++)
                        picolm_hadamard_transform(q_batch + (size_t)bi * q_dim + h * head_dim,
                                                  head_dim, s->kv_hadamard_size);
            }

            memset(attn_batch, 0, bs * (size_t)q_dim * sizeof(float));
            FH1_CLEAR_GPU;
            batch_attention_layer(attn_batch, q_batch, kcl, vcl,
                                  n_tokens, start_pos,
                                  n_heads, n_kv, head_dim, q_dim,
                                  (int)s->kv_type_k, (int)s->kv_type_v,
                                  s->kv_row_size_k, s->kv_row_size_v,
                                  s->kv_head_stride_k, s->kv_head_stride_v,
                                  attn_scale, c->n_swa_layer[l]);

            /* -vhad: rotate the attention output back out of the Hadamard domain. */
            if (s->kv_hadamard_v) {
                for (int bi = 0; bi < n_tokens; bi++)
                    for (int h = 0; h < n_heads; h++)
                        picolm_hadamard_transform(attn_batch + (size_t)bi * q_dim + h * head_dim,
                                                  head_dim, s->kv_hadamard_size);
            }
        }

        /* Attention output projection, then residual (decode order). */
        tensor_set_repacked(NULL); FH1_CLEAR_GPU;
        matmul_batch(res_batch, attn_batch, n_tokens, lw->attn_output, q_dim, dim, lw->type_attn_output);
        {
            fh1_add_ctx_t ac = { x_batch, res_batch, dim };
            tensor_parallel_for(n_tokens, fh1_add_task, &ac);
        }

        /* Mamba2: batched projections, serial stateful core. xb_batch is
         * still the attn_norm output -- the attention block never wrote to
         * it. */
        tensor_set_repacked(NULL); FH1_CLEAR_GPU;
        matmul_batch(z_batch, xb_batch, n_tokens, lw->ssm_in, dim, proj, lw->type_ssm_in);
        for (int bi = 0; bi < n_tokens; bi++)
            fh1_mamba2_token(c, s, z_batch + (size_t)bi * proj,
                             y_batch + (size_t)bi * d_inner, lw, l);
        matmul_batch(res_batch, y_batch, n_tokens, lw->ssm_out, d_inner, dim, lw->type_ssm_out);
        if (!no_ssm_add) {
            fh1_add_ctx_t ac = { x_batch, res_batch, dim };
            tensor_parallel_for(n_tokens, fh1_add_task, &ac);
        }

        /* FFN: RMSNorm -> SwiGLU -> down -> residual. */
        if (!no_ffn) {
            fh1_rmsnorm_ctx_t fc = { xb_batch, x_batch, s->post_attn_norm_w[l], dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, fh1_rmsnorm_task, &fc);
            tensor_set_repacked(NULL); FH1_CLEAR_GPU;
            matmul_dual_batch(hb_batch, hb2_batch, xb_batch, n_tokens,
                              lw->ffn_gate, lw->ffn_up, dim, n_ffn,
                              lw->type_ffn_gate, lw->type_ffn_up);
            {
                fh1_silu_mul_ctx_t sctx = { hb_batch, hb2_batch, n_ffn };
                tensor_parallel_for(n_tokens, fh1_silu_mul_task, &sctx);
            }
            tensor_set_repacked(NULL); FH1_CLEAR_GPU;
            matmul_batch(res_batch, hb_batch, n_tokens, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
            fh1_add_ctx_t ac = { x_batch, res_batch, dim };
            tensor_parallel_for(n_tokens, fh1_add_task, &ac);
        }

        if (qp_tok >= 0)
            qprobe_layer(l, "res", x_batch + (size_t)qp_tok * dim, dim, qp_pos);
#ifdef PICOLM_VIZ
        viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
#endif
        BENCH_LAYER_END(l, 1);
    }

    /* Final norm + logits (last token only, as in decode). */
    float *last_x = x_batch + (size_t)(n_tokens - 1) * dim;
    rmsnorm(s->xb, last_x, s->output_norm_w, dim, c->rms_norm_eps);
    if (qp_tok >= 0) qprobe_final(s->xb, dim, qp_pos);
    matmul(s->logits, s->xb, w->output, dim, c->vocab_size, w->type_output);
    if (qp_tok >= 0) {
        qprobe_logits(s->logits, c->vocab_size, qp_pos);
        qprobe_end();
    }
    free(buf);
    return s->logits;
}

float *model_forward_prefill_falconh1(model_t *m, const int *tokens,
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

    if (getenv("PICOLM_FH1_NO_BATCH")) {
        /* Per-token decode loop -- output-parity debugging only. */
        qprobe_set_last_pos(start_pos + n_tokens - 1);
        g_is_prefill = 1;
        for (int i = 0; i < n_tokens; i++) {
            if (interrupt && *interrupt) break;
            (void)model_forward_falconh1(m, tokens[i], start_pos + i);
        }
        g_is_prefill = 0;
        return m->state.logits;
    }

    g_is_prefill = 1;
    float *r = model_forward_prefill_falconh1_batched(m, tokens, n_tokens, start_pos, interrupt);
    g_is_prefill = 0;
    return r;
}
