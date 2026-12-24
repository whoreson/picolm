/* ================================================================
 * Hieronymus-2.4M forward pass
 *
 * A tiny (2.4M-param) decoder-only transformer originally built to run
 * under MS-DOS / Windows 3.1. It is unusual in three ways that make it
 * need its own forward pass rather than the generic model_core.c one:
 *
 *   1. Looped layers. There are only L=7 physical blocks, but blocks
 *      [loop_start, loop_end) are executed `loop_times` times. Each extra
 *      (repeat) pass has its own RMS-norm gains (loop_g1 / loop_g2) and a
 *      scalar blend gate: x = x_in + gate * (x - x_in). The total number of
 *      passes ("layer_passes") is what we treat as n_layers, and every pass
 *      keeps its OWN KV cache (the reference indexes kc/vc by pass index).
 *
 *   2. An "engram": a context-gated n-gram memory. After a chosen pass it
 *      hashes the last 2/3/4 token ids, sums the matching rows of a
 *      [buckets x dim] table, projects to d_model, and blends the result
 *      into the residual with a cosine-similarity sigmoid gate.
 *
 *   3. Tied embeddings used asymmetrically: the input embedding is the
 *      dequantized row emb[tok]; the LM head is a matrix-vector product
 *      against the same table (the reference quantizes the hidden state to
 *      int8 for exact integer dots, but a plain float matvec against the
 *      dequantized table matches the reference argmax on every tested
 *      prompt, so we use the cheaper float path).
 *
 * Weights arrive as F32 safetensors (model.safetensors + engram.safetensors),
 * so every weight pointer is a plain F32 array and matmul() runs the F32
 * path. No dequantization is required beyond a memcpy for the norm gains.
 *
 * See /data4/work/notes/picolm/hieronymus_2.4m.md for the full derivation.
 * ================================================================ */

#include "model.h"
#include "tensor.h"
#include "quant.h"
#include "model_internal.h"
#ifdef PICOLM_VIZ
#include "viz.h"
#endif
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

/* Lazily dequantized norm gains + engram scratch, allocated on first use. */
int hieronymus_state_ensure(model_t *m) {
    hieronymus_state_t *hs = &m->state.hiero;
    if (hs->ready) return 1;
    const model_config_t *c = &m->config;
    const model_weights_t *w = &m->weights;
    const int D = c->n_embd;
    const int npass = c->n_layers;   /* number of passes */

    hs->attn_norm_w = (float *)malloc((size_t)npass * D * sizeof(float));
    hs->post_attn_norm_w = (float *)malloc((size_t)npass * D * sizeof(float));
    hs->final_norm = (float *)malloc((size_t)D * sizeof(float));
    if (!hs->attn_norm_w || !hs->post_attn_norm_w || !hs->final_norm) return 0;

    /* Per-pass attention-norm gain (block n1.g) and post-attention gain
     * (n2.g). Pure RMSNorm gains: NO +1 bias (unlike HF LayerNorm), so
     * dequantize straight. */
    const hieronymus_weights_t *hw = &w->hiero;
    for (int p = 0; p < npass; p++) {
        const layer_weights_t *lw = &w->layers[p];
        dequantize_row(lw->attn_norm, hs->attn_norm_w + (size_t)p * D, D,
                       lw->type_attn_norm);
        dequantize_row(lw->post_attn_norm, hs->post_attn_norm_w + (size_t)p * D, D,
                       lw->type_post_attn_norm);
    }
    /* The loop-repeat passes use DEDICATED norm gains (loop_g1/loop_g2), NOT
     * the physical block's n1.g/n2.g (which is what a copied block would carry).
     * The reference indexes self.order[vl] = (layer, gate, lg1, lg2) and uses
     * lg1/lg2 for the norms of the repeat passes. Override those passes here. */
    if (hw->loop_g1 && hw->loop_g2) {
        for (int li = 0; li < hw->n_loop && li < 8; li++) {
            int p = hw->loop_pass[li];
            if (p < 0 || p >= npass) continue;
            const float *lg1 = (const float *)hw->loop_g1 + (size_t)li * D;
            const float *lg2 = (const float *)hw->loop_g2 + (size_t)li * D;
            dequantize_row(lg1, hs->attn_norm_w + (size_t)p * D, D, hw->type_loop_g1);
            dequantize_row(lg2, hs->post_attn_norm_w + (size_t)p * D, D, hw->type_loop_g2);
        }
    }
    /* Final (output) norm. */
    dequantize_row(w->output_norm, hs->final_norm, D, w->type_output_norm);

    /* Engram scratch (only if an engram is present). */
    if (hw->eng_buckets > 0) {
        hs->eng_e  = (float *)malloc((size_t)hw->eng_dim * sizeof(float));
        hs->eng_v  = (float *)malloc((size_t)D * sizeof(float));
        hs->eng_qx = (float *)malloc((size_t)D * sizeof(float));
        if (!hs->eng_e || !hs->eng_v || !hs->eng_qx) return 0;
    }
    memset(hs->tok_hist, 0, sizeof(hs->tok_hist));
    hs->tok_hist_pos = 0;
    hs->cur_pos = -1;
    hs->ready = 1;
    return 1;
}

void hieronymus_state_free(model_t *m) {
    if (!m) return;
    hieronymus_state_t *hs = &m->state.hiero;
    if (!hs->ready) return;
    free(hs->attn_norm_w);       hs->attn_norm_w = NULL;
    free(hs->post_attn_norm_w);  hs->post_attn_norm_w = NULL;
    free(hs->final_norm);        hs->final_norm = NULL;
    free(hs->eng_e);             hs->eng_e = NULL;
    free(hs->eng_v);             hs->eng_v = NULL;
    free(hs->eng_qx);           hs->eng_qx = NULL;
    hs->ready = 0;
}

/* ---- engram n-gram hashing (post_loop variant) -------------------
 * Exact 32-bit unsigned hashes, matching hieronymus.py _Engram.hash_ids.
 * Returns the three bucket ids (h2, h3, h4). */
static void hiero_eng_hash(int t0, int t1, int t2, int t3,
                           unsigned *h2, unsigned *h3, unsigned *h4) {
    const unsigned m32 = 0xFFFFFFFFu;
    unsigned t0u = (unsigned)t0 & m32, t1u = (unsigned)t1 & m32,
             t2u = (unsigned)t2 & m32, t3u = (unsigned)t3 & m32;
    unsigned raw2 = (t1u * 2654435761u) ^ (t0u * 2246822519u);
    unsigned raw3 = (t2u * 3266489917u) ^ (t1u * 668265263u) ^ (t0u * 374761393u);
    unsigned raw4 = (t3u * 1597334677u) ^ raw3;
    /* raw3 * 20480 needs 64 bits for the >>32. */
    unsigned hi = (unsigned)(((uint64_t)raw3 * 20480u) >> 32);
    *h2 = raw2 & 8191u;
    *h3 = 8192u + hi;
    *h4 = 28672u + (raw4 & 4095u);
}

/* Add one table row (dequantized) scaled by its per-row scale into acc.
 * The table is [buckets][dim] F32, already dequantized (no per-row scale in
 * the safetensors: the reference's table_w * table_scale is baked into the
 * F32 rows by the exporter, verified to ~1e-3). */
static void hiero_eng_accum(const float *table, int row, int dim, float *acc) {
    const float *r = table + (size_t)row * dim;
    for (int i = 0; i < dim; i++) acc[i] += r[i];
}

/* Apply the engram to residual x (in place). t0..t3 are the token ids at
 * positions p, p-1, p-2, p-3 (0 when out of range). */
static void hiero_eng_apply(model_t *m, float *x, int t0, int t1, int t2, int t3) {
    const model_config_t *c = &m->config;
    const model_weights_t *w = &m->weights;
    const hieronymus_weights_t *hw = &w->hiero;
    hieronymus_state_t *hs = &m->state.hiero;
    const int D = c->n_embd;
    const int dim = hw->eng_dim;

    unsigned h2, h3, h4;
    hiero_eng_hash(t0, t1, t2, t3, &h2, &h3, &h4);

    float *e = hs->eng_e;
    memset(e, 0, (size_t)dim * sizeof(float));
    hiero_eng_accum((const float *)hw->eng_table, h2, dim, e);
    hiero_eng_accum((const float *)hw->eng_table, h3, dim, e);
    if (hw->eng_post_loop)
        hiero_eng_accum((const float *)hw->eng_table, h4, dim, e);
    if (getenv("PICOLM_HIERO_DBG2")) {
        unsigned long eck=0; for(int i=0;i<dim;i++) eck=eck*131+(unsigned)(e[i]*1000.0f);
        float emax=0; for(int i=0;i<dim;i++){float a=e[i]<0?-e[i]:e[i]; if(a>emax)emax=a;}
        fprintf(stderr,"[ENGe] h2=%u h3=%u h4=%u eck=%lu emax=%.5f e[44..48]=%.4f %.4f %.4f %.4f %.4f tblptr=%p\n",
            h2,h3,h4,eck,emax,e[44],e[45],e[46],e[47],e[48],(void*)hw->eng_table);
    }
    if (getenv("PICOLM_HIERO_DBG2")) {
        const float *tb = (const float *)hw->eng_table;
        const float *pj = (const float *)hw->eng_proj;
        fprintf(stderr, "[ENG] h2=%u h3=%u h4=%u e[0..2]=%.4f %.4f %.4f v_after_proj? tbl_row_h2[0..2]=%.4f %.4f %.4f proj[0..2]=%.4f %.4f %.4f\n",
            h2,h3,h4, e[0],e[1],e[2],
            tb[(size_t)h2*dim], tb[(size_t)h2*dim+1], tb[(size_t)h2*dim+2],
            pj[0],pj[1],pj[2]);
    }

    /* v = proj @ e   (proj is [D][dim], e is [dim]).
     * The generic matmul() intermittently mis-computes this tiny F32 product
     * (it reads stale/garbage for some rows on some runs); the reference does a
     * plain dot, so compute it directly -- tiny and deterministic. */
    {
        const float *pj = (const float *)hw->eng_proj;
        for (int i = 0; i < D; i++) {
            const float *row = pj + (size_t)i * dim;
            float acc = 0.0f;
            for (int j = 0; j < dim; j++) acc += row[j] * e[j];
            hs->eng_v[i] = acc;
        }
    }
    if (getenv("PICOLM_HIERO_DBG2")) {
        float vmax=0; for(int i=0;i<D;i++){float a=hs->eng_v[i]<0?-hs->eng_v[i]:hs->eng_v[i]; if(a>vmax)vmax=a;}
        float emax=0; int earg=0; for(int i=0;i<dim;i++){float a=e[i]<0?-e[i]:e[i]; if(a>emax){emax=a;earg=i;}}
        fprintf(stderr, "[ENG2] v[0..2]=%.5f %.5f %.5f vmax=%.5f emax=%.5f@%d e[0..2]=%.5f %.5f %.5f\n",
            hs->eng_v[0],hs->eng_v[1],hs->eng_v[2], vmax, emax, earg, e[0],e[1],e[2]);
    }

    /* Cosine-similarity gate. */
    float ssx = 0.0f, ssv = 0.0f;
    for (int i = 0; i < D; i++) { ssx += x[i] * x[i]; ssv += hs->eng_v[i] * hs->eng_v[i]; }
    float sx = 1.0f / sqrtf(ssx / (float)D + 1e-5f);
    float sv = 1.0f / sqrtf(ssv / (float)D + 1e-5f);
    float dot = 0.0f;
    float *qx = hs->eng_qx;
    for (int i = 0; i < D; i++) { qx[i] = x[i] * sx; dot += qx[i] * (hs->eng_v[i] * sv); }
    float sim = dot / (float)D;
    float z = sim * hw->eng_gate_scale + hw->eng_gate_bias;
    float alpha;
    if (z < -60.0f) alpha = 0.0f;
    else if (z > 60.0f) alpha = 1.0f;
    else alpha = 1.0f / (1.0f + (float)exp(-z));
    for (int i = 0; i < D; i++) x[i] += alpha * hs->eng_v[i];
}

/* RMS-norm (no +1 bias): out = x * (1/sqrt(dot(x,x)/D + eps)) * g */
static void hiero_rmsnorm(float *out, const float *x, const float *g, int D, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < D; i++) ss += x[i] * x[i];
    float s = 1.0f / sqrtf(ss / (float)D + eps);
    for (int i = 0; i < D; i++) out[i] = x[i] * s * g[i];
}

/* ================================================================
 * One decode step.
 * ================================================================ */
float *model_forward_hieronymus(model_t *m, int token, int pos) {
    const model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;
    hieronymus_state_t *hs = &m->state.hiero;
    const hieronymus_weights_t *hw = &w->hiero;

    if (!hieronymus_state_ensure(m)) {
        fprintf(stderr, "ERROR: hieronymus_state_ensure failed\n");
        return NULL;
    }
    /* CPU attention path: make sure the KV mirror exists. */
    if (!kv_mirror_ensure(m)) return NULL;

    const int D = c->n_embd;
    const int H = c->n_heads;
    const int KVH = c->n_kv_heads;
    const int HD = c->head_dim;
    const int KVD = KVH * HD;
    const int group = H / KVH;
    const int npass = c->n_layers;
    const float eps = c->rms_norm_eps;
    const float att_div = 1.0f / sqrtf((float)HD);

    /* ---- token history ring (for the engram n-gram hashes) ---- */
    int t0 = token;
    int t1 = 0, t2 = 0, t3 = 0;
    if (pos >= 1) t1 = (pos - 1 >= 0) ? s->hiero.tok_hist[(pos - 1) & 3] : 0;
    if (pos >= 2) t2 = s->hiero.tok_hist[(pos - 2) & 3];
    if (pos >= 3) t3 = s->hiero.tok_hist[(pos - 3) & 3];
    s->hiero.tok_hist[pos & 3] = token;

    /* ---- embedding lookup: x = emb[tok] (dequantized row) ---- */
    const float *emb = (const float *)w->token_embd;
    float *x = s->x;
    {
        const float *row = emb + (size_t)token * D;
        memcpy(x, row, (size_t)D * sizeof(float));
    }

    if (getenv("PICOLM_HIERO_DBG")) {
        const float *er = (const float *)w->token_embd + (size_t)token * D;
        unsigned long ck = 0;
        for (int i = 0; i < D; i++) ck = ck * 131 + (unsigned)(er[i] * 1000.0f);
        fprintf(stderr, "[HDBG] token=%d emb[0..3]=%.4f %.4f %.4f %.4f emb_ck=%lu q0=%p\n",
                token, er[0], er[1], er[2], er[3], ck, (void*)w->layers[0].attn_q);
    }
    /* scratch pointers (all distinct regions; see the note in the header).
     *   x     = s->x    [D]   residual stream
     *   h     = s->xb   [D]   normed input / attention out / ffn out
     *   qv    = s->q    [D]   q projection (H*HD == D for this model)
     *   x_in  = s->xb2  [D]   saved residual for the loop-blend gate
     *   kv    = s->hb   [KVD] k projection   (first KVD floats of hb)
     *   vv    = s->hb+KVD [KVD] v projection (next KVD floats of hb)
     *   m     = s->hb2  [HID] ffn up buffer
     * kv/vv are consumed (written to the KV cache) before m is written in
     * the FFN sublayer, so sharing s->hb between {kv,vv} and m is safe. */
    float *h   = s->xb;
    float *qv  = s->q;
    float *x_in = s->xb2;
    float *kv  = s->hb;
    float *vv  = s->hb + KVD;
    float *attn_out = s->hb + 2 * KVD;  /* attention_decode output (spare tail) */
    float *hbuf = s->hb2;

    /* KV cache strides (per pass) */
    const size_t seq = c->max_seq_len;
    const size_t krow = s->kv_row_size_k, vrow = s->kv_row_size_v;

    for (int p = 0; p < npass; p++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(p);
#else
        int l = p;
#endif
        BENCH_LAYER_START();

        const layer_weights_t *lw = &w->layers[l];
        const float *g1 = hs->attn_norm_w + (size_t)l * D;
        const float *g2 = hs->post_attn_norm_w + (size_t)l * D;

        memcpy(x_in, x, (size_t)D * sizeof(float));

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            viz_push_row(l, pos, x, D);
            BENCH_LAYER_END(l, 0);
            continue;
        }
#endif

        /* ---- attention sublayer ---- */
        hiero_rmsnorm(h, x, g1, D, eps);

        matmul(qv, h, lw->attn_q,  D, D,  lw->type_attn_q);   /* q: [H*HD] */
        matmul(kv, h, lw->attn_k,  D, KVD, lw->type_attn_k);   /* k: [KVD] */
        matmul(vv, h, lw->attn_v,  D, KVD, lw->type_attn_v);   /* v: [KVD] */

        /* RoPE on q (H heads) and k (KVH heads). */
        if (c->rope_type == 0 && c->rope_freq_base > 0.0f) {
            float *lcos = s->rope_cos + (size_t)pos * (HD / 2);
            float *lsin = s->rope_sin + (size_t)pos * (HD / 2);
            rope(qv, kv, HD, H, KVH, lcos, lsin, 0, HD / 2);
        }

        /* Store K/V in this pass's KV cache. */
        {
            uint8_t *kcache_layer = s->key_cache + (size_t)p * seq * krow;
            uint8_t *vcache_layer = s->val_cache + (size_t)p * seq * vrow;
            uint8_t *key_pos = kcache_layer + (size_t)pos * krow;
            uint8_t *val_pos = vcache_layer + (size_t)pos * vrow;
            if (s->kv_type_k == KV_CACHE_Q8_0) quantize_row_q8_0(kv, key_pos, KVD);
            else if (s->kv_type_k == KV_CACHE_Q4_0) quantize_row_q4_0(kv, key_pos, KVD);
            else {
                for (int hkv = 0; hkv < KVH; hkv++) {
                    float *kh = kv + hkv * HD;
                    uint16_t *kf = (uint16_t *)(key_pos + (size_t)hkv * s->kv_head_stride_k);
                    for (int d = 0; d < HD; d++) kf[d] = fp32_to_fp16(kh[d]);
                }
            }
            if (s->kv_type_v == KV_CACHE_Q8_0) quantize_row_q8_0(vv, val_pos, KVD);
            else if (s->kv_type_v == KV_CACHE_Q4_0) quantize_row_q4_0(vv, val_pos, KVD);
            else {
                for (int hkv = 0; hkv < KVH; hkv++) {
                    float *vh = vv + hkv * HD;
                    uint16_t *vf = (uint16_t *)(val_pos + (size_t)hkv * s->kv_head_stride_v);
                    for (int d = 0; d < HD; d++) vf[d] = fp32_to_fp16(vh[d]);
                }
            }

            attn_group_ctx_t gctx;
            gctx.kv_h = 0;
            gctx.kv_mul = group;
            gctx.n_kv_heads = KVH;
            gctx.head_dim = HD;
            gctx.pos = pos;
            gctx.kv_type_k = s->kv_type_k;
            gctx.kv_type_v = s->kv_type_v;
            gctx.kv_row_size_k = krow;
            gctx.kv_row_size_v = vrow;
            gctx.kv_head_stride_k = s->kv_head_stride_k;
            gctx.kv_head_stride_v = s->kv_head_stride_v;
            gctx.kcache = kcache_layer;
            gctx.vcache = vcache_layer;
            gctx.q = qv;
            /* attention output lands in the spare tail of s->hb (see the
             * scratch note above); distinct from h (s->xb). */
            gctx.xb = attn_out;
            gctx.kv_hadamard_k = s->kv_hadamard_k;
            gctx.kv_hadamard_v = s->kv_hadamard_v;
            gctx.kv_hadamard_size = s->kv_hadamard_size;
            gctx.attn_scale = (c->f_attention_scale > 0) ? c->f_attention_scale : att_div;
            gctx.n_swa = 0;
            attention_decode(&gctx);
        }

        /* x += o @ attn_out. attention_decode wrote its output into gctx.xb
         * (set below to a scratch region distinct from h). */
        {
            matmul(h, attn_out, lw->attn_output, D, D, lw->type_attn_output);
            for (int i = 0; i < D; i++) x[i] += h[i];
        }

        /* ---- FFN sublayer (ReLU^2) ---- */
        hiero_rmsnorm(h, x, g2, D, eps);
        {
            const int HID = c->n_ffn;
            matmul(hbuf, h, lw->ffn_gate, D, HID, lw->type_ffn_gate);   /* hbuf = f1 @ norm(x) */
            for (int i = 0; i < HID; i++) if (hbuf[i] < 0.0f) hbuf[i] = 0.0f;
            if (c->hiero_relu2) {
                for (int i = 0; i < HID; i++) hbuf[i] = hbuf[i] * hbuf[i];
            }
            matmul(h, hbuf, lw->ffn_down, HID, D, lw->type_ffn_down);   /* f2 @ hbuf */
            for (int i = 0; i < D; i++) x[i] += h[i];
        }

        /* ---- loop gate (repeat passes only) ---- */
        /* find which loop index this pass is, if any */
        for (int li = 0; li < hw->n_loop; li++) {
            if (hw->loop_pass[li] == l) {
                float g = hw->loop_gate[li];
                for (int i = 0; i < D; i++) x[i] = x_in[i] + g * (x[i] - x_in[i]);
                break;
            }
        }

        /* ---- engram (after the chosen pass) ---- */
        if (hw->eng_buckets > 0 && l == hw->eng_vlayer) {
            hiero_eng_apply(m, x, t0, t1, t2, t3);
        }
        if (getenv("PICOLM_HIERO_DBG2")) {
            unsigned long cxx=0; for(int i=0;i<D;i++) cxx=cxx*131+(unsigned)(x[i]*1000.0f);
            fprintf(stderr, "[HPASS p=%d] x_ck=%lu x0=%.4f\n", p, cxx, x[0]);
        }
        BENCH_LAYER_END(l, 0);
#ifdef PICOLM_VIZ
        viz_push_row(l, pos, x, D);
#endif
    }

    /* ---- LM head: logits = emb_table @ norm(x, nf.g) ---- */
    {
        float *nx = s->xb2;
        hiero_rmsnorm(nx, x, hs->final_norm, D, eps);
        float *logits = s->logits;
        const int V = c->vocab_size;
        /* float matvec: logits[i] = dot(emb[i], nx) */
        const float *emb = (const float *)w->token_embd;
        for (int i = 0; i < V; i++) {
            const float *row = emb + (size_t)i * D;
            float acc = 0.0f;
            for (int j = 0; j < D; j++) acc += row[j] * nx[j];
            logits[i] = acc;
        }
        if (getenv("PICOLM_HIERO_DBG")) {
            unsigned long ckx = 0; for (int i=0;i<D;i++) ckx = ckx*131 + (unsigned)(nx[i]*1000.0f);
            int best=-1; float bv=-1e30f; for(int i=0;i<V;i++) if(logits[i]>bv){bv=logits[i];best=i;}
            unsigned long cxx=0; for(int i=0;i<D;i++) cxx=cxx*131+(unsigned)(x[i]*1000.0f);
            fprintf(stderr, "[HDBG] nx_ck=%lu argmax=%d(%.3f) x_final_ck=%lu nx0=%.4f\n",
                    ckx, best, bv, cxx, nx[0]);
        }
    }
    return s->logits;
}
