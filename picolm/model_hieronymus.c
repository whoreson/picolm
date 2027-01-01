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

/* Physical block index for pass p, given loop bounds and physical count. */
static int hiero_pass_block(int p, int ls, int le, int lt, int n_phys) {
    int q = 0;
    for (int l = 0; l < le && l < n_phys; l++, q++) if (q == p) return l;
    for (int r = 0; r < lt - 1; r++)
        for (int l = ls; l < le && l < n_phys; l++, q++) if (q == p) return l;
    for (int l = le; l < n_phys; l++, q++) if (q == p) return l;
    return n_phys - 1;
}
static int hiero_n_phys(const model_config_t *c) {
    int extra = (c->hiero_loop_times > 1) ? (c->hiero_loop_times - 1) * (c->hiero_loop_end - c->hiero_loop_start) : 0;
    return c->n_layers - extra;
}
/* In-place RMSNorm of one head vector. */
static void hiero_rmsnorm_inplace(float *x, const float *g, int n, float eps) {
    float ss = 0.0f;
    for (int i = 0; i < n; i++) ss += x[i] * x[i];
    float s = 1.0f / sqrtf(ss / (float)n + eps);
    for (int i = 0; i < n; i++) x[i] *= s * g[i];
}
static int hiero_dump_on(void){ static int v=-1; if(v<0) v=getenv("PICOLM_HIERO_DUMP")?1:0; return v; }
static unsigned long hiero_ck(const float *x,int n){ unsigned long c=0; for(int i=0;i<n;i++) c=c*131+(unsigned)(x[i]*1000.0f); return c; }
static void hiero_dump(const char *tag,int p,int pos,const float *x,int n){
    if(!hiero_dump_on()) return;
    float mx=0; for(int i=0;i<n;i++){ float a=fabsf(x[i]); if(a>mx) mx=a; }
    fprintf(stderr,"[HDUMP pos=%d p=%d %s] ck=%lu x0=%.6f x1=%.6f x2=%.6f x3=%.6f x4=%.6f x5=%.6f x6=%.6f x7=%.6f max=%.4f\n",pos,p,tag,hiero_ck(x,n),x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7],mx);
}
/* Canon-lut value for a token id (v3 PLE). Returns 0 for out-of-range. */
static int hiero_canon_value(const hieronymus_weights_t *hw, int tok) {
    if (tok < 0) return 0;
    if (hw->canon_lut_i64) return (int)hw->canon_lut_i64[tok];
    if (hw->canon_lut) {
        float f = 0.0f;
        /* GGUF stores canon_lut as F32 [VOCAB]; read element `tok`
         * (row size is one element for F32/F16/BF16). */
        dequantize_row((const char *)hw->canon_lut + (size_t)tok * gguf_type_row_size(hw->type_canon_lut, 1),
                       &f, 1, hw->type_canon_lut);
        return (int)(f + 0.5f);
    }
    return 0;
}

/* Lazily dequantized norm gains + engram scratch, allocated on first use. */
int hieronymus_state_ensure(model_t *m) {
    hieronymus_state_t *hs = &m->state.hiero;
    if (hs->ready) return 1;
    const model_config_t *c = &m->config;
    const model_weights_t *w = &m->weights;
    const hieronymus_weights_t *hw = &w->hiero;
    const int D = c->n_embd;
    const int npass = c->n_layers;   /* number of passes */
    const int HD = c->head_dim;

    hs->attn_norm_w = (float *)malloc((size_t)npass * D * sizeof(float));
    hs->post_attn_norm_w = (float *)malloc((size_t)npass * D * sizeof(float));
    hs->final_norm = (float *)malloc((size_t)D * sizeof(float));
    hs->pad = (float *)malloc(1024 * sizeof(float));
    if (!hs->attn_norm_w || !hs->post_attn_norm_w || !hs->final_norm || !hs->pad) return 0;
    if (c->hiero_peri_ln) {
        hs->g1_post_w = (float *)malloc((size_t)npass * D * sizeof(float));
        hs->g2_post_w = (float *)malloc((size_t)npass * D * sizeof(float));
        if (!hs->g1_post_w || !hs->g2_post_w) return 0;
        for (int p = 0; p < npass; p++) {
            dequantize_row((const char *)hw->g1 + (size_t)p * gguf_type_row_size(hw->type_g1, D),
                           hs->attn_norm_w + (size_t)p * D, D, hw->type_g1);
            dequantize_row((const char *)hw->g2 + (size_t)p * gguf_type_row_size(hw->type_g2, D),
                           hs->post_attn_norm_w + (size_t)p * D, D, hw->type_g2);
            dequantize_row((const char *)hw->g1_post + (size_t)p * gguf_type_row_size(hw->type_g1_post, D),
                           hs->g1_post_w + (size_t)p * D, D, hw->type_g1_post);
            dequantize_row((const char *)hw->g2_post + (size_t)p * gguf_type_row_size(hw->type_g2_post, D),
                           hs->g2_post_w + (size_t)p * D, D, hw->type_g2_post);
        }
    } else {
        /* Per-pass attention-norm gain (block n1.g) and post-attention gain
         * (n2.g). Pure RMSNorm gains: NO +1 bias, dequantize straight. */
        for (int p = 0; p < npass; p++) {
            const layer_weights_t *lw = &w->layers[p];
            dequantize_row(lw->attn_norm, hs->attn_norm_w + (size_t)p * D, D,
                           lw->type_attn_norm);
            dequantize_row(lw->post_attn_norm, hs->post_attn_norm_w + (size_t)p * D, D,
                           lw->type_post_attn_norm);
        }
        /* The loop-repeat passes use DEDICATED norm gains (loop_g1/loop_g2),
         * NOT the physical block's n1.g/n2.g. */
        if (hw->loop_g1 && hw->loop_g2) {
            for (int li = 0; li < hw->n_loop && li < 8; li++) {
                int p = hw->loop_pass[li];
                if (p < 0 || p >= npass) continue;
                const char *lg1 = (const char *)hw->loop_g1
                    + (size_t)li * gguf_type_row_size(hw->type_loop_g1, D);
                const char *lg2 = (const char *)hw->loop_g2
                    + (size_t)li * gguf_type_row_size(hw->type_loop_g2, D);
                dequantize_row(lg1, hs->attn_norm_w + (size_t)p * D, D, hw->type_loop_g1);
                dequantize_row(lg2, hs->post_attn_norm_w + (size_t)p * D, D, hw->type_loop_g2);
            }
        }
    }
    if (c->hiero_qk_norm) {
        hs->qn_w = (float *)malloc((size_t)npass * HD * sizeof(float));
        hs->kn_w = (float *)malloc((size_t)npass * HD * sizeof(float));
        if (!hs->qn_w || !hs->kn_w) return 0;
        for (int p = 0; p < npass; p++) {
            const layer_weights_t *lw = &w->layers[p];
            dequantize_row(lw->attn_q_norm, hs->qn_w + (size_t)p * HD, HD, lw->type_attn_q_norm);
            dequantize_row(lw->attn_k_norm, hs->kn_w + (size_t)p * HD, HD, lw->type_attn_k_norm);
        }
    }
    if (c->hiero_canon_a) {
        hs->canon_buf = (float *)malloc((size_t)npass * 4 * D * sizeof(float));
        hs->canon_tmp = (float *)malloc((size_t)D * sizeof(float));
        if (!hs->canon_buf || !hs->canon_tmp) return 0;
        memset(hs->canon_buf, 0, (size_t)npass * 4 * D * sizeof(float));
    }
    if (c->hiero_val_res) {
        hs->v0 = (float *)malloc((size_t)c->n_kv_heads * HD * sizeof(float));
        if (!hs->v0) return 0;
    }
    if (c->hiero_ngram_ple) {
        hs->ple_e = (float *)malloc((size_t)c->hiero_ple_edim * sizeof(float));
        hs->ple_h = (float *)malloc((size_t)D * sizeof(float));
        hs->ple_g = (float *)malloc((size_t)c->hiero_ple_edim * sizeof(float));
        hs->ple_out = (float *)malloc((size_t)D * sizeof(float));
        int tmpn = D > c->hiero_ple_edim ? D : c->hiero_ple_edim;
        hs->ple_tmp = (float *)malloc((size_t)tmpn * sizeof(float));
        if (!hs->ple_e || !hs->ple_h || !hs->ple_g || !hs->ple_out || !hs->ple_tmp) return 0;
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
    memset(hs->doc_hist, 0, sizeof(hs->doc_hist));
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
    free(hs->g1_post_w);        hs->g1_post_w = NULL;
    free(hs->g2_post_w);        hs->g2_post_w = NULL;
    free(hs->qn_w);             hs->qn_w = NULL;
    free(hs->kn_w);             hs->kn_w = NULL;
    free(hs->canon_buf);        hs->canon_buf = NULL;
    free(hs->canon_tmp);        hs->canon_tmp = NULL;
    free(hs->v0);               hs->v0 = NULL;
    free(hs->ple_e);            hs->ple_e = NULL;
    free(hs->ple_h);             hs->ple_h = NULL;
    free(hs->ple_g);             hs->ple_g = NULL;
    free(hs->ple_out);           hs->ple_out = NULL;
    free(hs->ple_tmp);           hs->ple_tmp = NULL;
    free(hs->final_norm);        hs->final_norm = NULL;
    free(hs->pad);               hs->pad = NULL;
    free(hs->eng_e);             hs->eng_e = NULL;
    free(hs->eng_v);             hs->eng_v = NULL;
    free(hs->eng_qx);           hs->eng_qx = NULL;
    hs->ready = 0;
}

/* ---- dtype-agnostic weight access -------------------------------------
 * Weights may be F32, F16, BF16, or any GGUF quant (Q4_0/Q8_0/IQ4_NL,
 * K-quants, IQ-quants, Q1_0/Q2_0, ...). Quant block sizes are 1 (F32/F16/
 * BF16), 32 (Q4_0/Q5_0/Q8_0/IQ4_NL/Q6_0/MXFP4), 128 (Q1_0/Q2_0) or 256
 * (all K/IQ types and TQ). The converter pads every 2-D weight's last
 * dimension to a multiple of the block size (256 for K/IQ/TQ, 128 for
 * Q1_0/Q2_0), so a padded activation / padded dequant row is always
 * well-formed. hiero_matmul() and hiero_dequant_row() do the padding. */
static int hiero_padded_n(gguf_type_t t, int n) {
    int bs = gguf_type_block_size(t);
    return bs > 1 ? ((n + bs - 1) / bs) * bs : n;
}
static const void *hiero_row_ptr(const void *w, gguf_type_t t, int row, int n) {
    return (const char *)w + (size_t)row * gguf_type_row_size(t, n);
}
/* Dequantize row `row` of a [rows x n] weight into dst (dst must hold
 * pn floats, where pn is row_len if set, else hiero_padded_n(t, n)).
 * Use only the first n values. */
static void hiero_dequant_row(const void *w, int row, int n, gguf_type_t t,
                              float *dst, int row_len) {
    int pn = row_len ? row_len : hiero_padded_n(t, n);
    dequantize_row(hiero_row_ptr(w, t, row, pn), dst, pn, t);
}
static void hiero_matmul(float *out, const float *x, int n, const void *w,
                         int d, gguf_type_t t, float *pad, int row_len) {
    int pn = row_len ? row_len : hiero_padded_n(t, n);
    if (pn != n) {
        memcpy(pad, x, (size_t)n * sizeof(float));
        memset(pad + n, 0, (size_t)(pn - n) * sizeof(float));
        matmul(out, pad, w, pn, d, t);
    } else {
        matmul(out, x, w, n, d, t);
    }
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

/* Add one table row (dequantized) into acc. The table is [buckets][dim]
 * in whatever dtype the loader supplied (F32/F16/BF16/Q4_0/Q8_0/IQ4_NL/
 * K/IQ-256, padded to a block multiple by the converter). */
static void hiero_eng_accum(const void *table, gguf_type_t t, int row, int dim,
                            float *acc, int row_len) {
    float tmp[1024];
    hiero_dequant_row(table, row, dim, t, tmp, row_len);
    for (int i = 0; i < dim; i++) acc[i] += tmp[i];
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
    hiero_eng_accum(hw->eng_table, hw->type_eng_table, h2, dim, e, hw->eng_table_row_len);
    hiero_eng_accum(hw->eng_table, hw->type_eng_table, h3, dim, e, hw->eng_table_row_len);
    if (hw->eng_post_loop)
        hiero_eng_accum(hw->eng_table, hw->type_eng_table, h4, dim, e, hw->eng_table_row_len);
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
     * plain dot, so compute it directly -- tiny and deterministic. Dequantize
     * each row first: proj may be F16/BF16 or any GGUF quant. */
    {
        float rowbuf[1024];
        for (int i = 0; i < D; i++) {
            hiero_dequant_row(hw->eng_proj, i, dim, hw->type_eng_proj, rowbuf, hw->eng_proj_row_len);
            float acc = 0.0f;
            for (int j = 0; j < dim; j++) acc += rowbuf[j] * e[j];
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
    const int is_v3 = c->hiero_v3;

    /* ---- token history ring (engram / PLE n-gram hashes) ---- */
    int t0 = token;
    int t1 = 0, t2 = 0, t3 = 0;
    if (pos >= 1) t1 = s->hiero.tok_hist[(pos - 1) & 3];
    if (pos >= 2) t2 = s->hiero.tok_hist[(pos - 2) & 3];
    if (pos >= 3) t3 = s->hiero.tok_hist[(pos - 3) & 3];
    s->hiero.tok_hist[pos & 3] = token;

    /* Document id for this position (v3 Canon-A / PLE): a <doc> token (97)
     * closes the previous document; the next token starts a new one. */
    int cur_doc = 0;
    if (pos >= 1) {
        int prev_doc = s->hiero.doc_hist[(pos - 1) & 3];
        cur_doc = prev_doc + (t1 == 97);
    }
    s->hiero.doc_hist[pos & 3] = cur_doc;

    /* ---- embedding lookup: x = emb[tok] (dequantized row) ---- */
    float *x = s->x;
    {
        hiero_dequant_row(w->token_embd, token, D, w->type_token_embd, hs->pad, w->hiero.emb_row_len);
        memcpy(x, hs->pad, (size_t)D * sizeof(float));
    }
    hiero_dump("emb",-1,pos,x,D);

    /* ---- v3 PLE embedding for this token (computed once, used at sites) ---- */
    if (is_v3 && c->hiero_ngram_ple && hw->ple_table) {
        float *e = hs->ple_e;
        for (int i = 0; i < c->hiero_ple_edim; i++) e[i] = 0.0f;
        int c0 = hiero_canon_value(hw, t0);
        int valid2 = (pos >= 1) && (s->hiero.doc_hist[(pos - 1) & 3] == cur_doc);
        int valid3 = (pos >= 2) && (s->hiero.doc_hist[(pos - 2) & 3] == cur_doc);
        int c1 = valid2 ? hiero_canon_value(hw, t1) : 0;
        int c2 = valid3 ? hiero_canon_value(hw, t2) : 0;
        static const uint32_t M2_A[4] = {2654435761u, 2246822519u, 3266489917u, 1597334677u};
        static const uint32_t M2_B[4] = {1140071485u, 2862933555u, 3801415687u, 2374736453u};
        static const uint32_t M3_A[4] = {374761393u, 2654435789u, 198491317u, 3392871299u};
        static const uint32_t M3_B[4] = {668265263u, 2246822533u, 2971215073u, 179424691u};
        static const uint32_t M3_C[4] = {2147483647u, 3266489933u, 1299827u, 402653189u};
        float rowbuf[1024];
        for (int k = 0; k < 4; k++) {
            if (valid2) {
                uint32_t raw2 = (uint32_t)c1 * M2_A[k] ^ (uint32_t)c0 * M2_B[k];
                int row = (int)(raw2 % (uint32_t)hw->ple_primes[k]) + hw->ple_offs[k];
                hiero_dequant_row(hw->ple_table, row, c->hiero_ple_head_dim,
                                  hw->type_ple_table, rowbuf, 0);
                for (int j = 0; j < c->hiero_ple_head_dim; j++) e[k * c->hiero_ple_head_dim + j] = rowbuf[j];
            }
            if (valid3) {
                uint32_t raw3 = (uint32_t)c2 * M3_A[k] ^ (uint32_t)c1 * M3_B[k] ^ (uint32_t)c0 * M3_C[k];
                int row = (int)(raw3 % (uint32_t)hw->ple_primes[4 + k]) + hw->ple_offs[4 + k];
                hiero_dequant_row(hw->ple_table, row, c->hiero_ple_head_dim,
                                  hw->type_ple_table, rowbuf, 0);
                for (int j = 0; j < c->hiero_ple_head_dim; j++) e[(4 + k) * c->hiero_ple_head_dim + j] = rowbuf[j];
            }
        }
        /* (debug dump removed) */
        /* Soft-RMSNorm (eps 1e-2), matching model99_v3.lookup_ple. */
        float ss = 0.0f;
        for (int i = 0; i < c->hiero_ple_edim; i++) ss += e[i] * e[i];
        float inv = 1.0f / sqrtf(ss / (float)c->hiero_ple_edim + 1e-2f);
        for (int i = 0; i < c->hiero_ple_edim; i++) e[i] *= inv;
    }

    float *h   = s->xb;
    float *qv  = s->q;
    float *x_in = s->xb2;
    float *kv  = s->hb;
    float *vv  = s->hb + KVD;
    float *attn_out = s->hb + 2 * KVD;
    float *hbuf = s->hb2;

    const size_t seq = c->max_seq_len;
    const size_t krow = s->kv_row_size_k, vrow = s->kv_row_size_v;

    for (int p = 0; p < npass; p++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(p);
#else
        int l = p;
#endif
        BENCH_LAYER_START();
        /* Both loaders expand the loop to one w->layers[] entry per pass,
         * so index by pass, NOT by physical block. */
        const layer_weights_t *lw = &w->layers[p];
        const float *g1 = hs->attn_norm_w + (size_t)p * D;
        const float *g2 = hs->post_attn_norm_w + (size_t)p * D;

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
        hiero_dump("h1",p,pos,h,D);

        if (is_v3 && c->hiero_canon_a) {
            /* Canon-A: 4-tap depthwise causal conv on the normed h, with
             * <doc> boundary masking. canon_w is [pass][D][4], index 3-d
             * is lag d. */
            const float *wp = (const float *)hw->canon_w + (size_t)p * D * 4;
            memcpy(hs->canon_tmp, h, (size_t)D * sizeof(float));
            int m1 = (pos >= 1) && (s->hiero.doc_hist[(pos - 1) & 3] == cur_doc);
            int m2 = (pos >= 2) && (s->hiero.doc_hist[(pos - 2) & 3] == cur_doc);
            int m3 = (pos >= 3) && (s->hiero.doc_hist[(pos - 3) & 3] == cur_doc);
            for (int i = 0; i < D; i++) {
                float conv = hs->canon_tmp[i] * wp[i * 4 + 3];
                if (m1) conv += hs->canon_buf[((size_t)p * 4 + ((pos - 1) & 3)) * D + i] * wp[i * 4 + 2];
                if (m2) conv += hs->canon_buf[((size_t)p * 4 + ((pos - 2) & 3)) * D + i] * wp[i * 4 + 1];
                if (m3) conv += hs->canon_buf[((size_t)p * 4 + ((pos - 3) & 3)) * D + i] * wp[i * 4 + 0];
                h[i] = hs->canon_tmp[i] + conv;
            }
            memcpy(hs->canon_buf + ((size_t)p * 4 + (pos & 3)) * D, hs->canon_tmp,
                   (size_t)D * sizeof(float));
        }

        hiero_dump("canon",p,pos,h,D);
        hiero_matmul(qv, h, D, lw->attn_q,  D,  lw->type_attn_q, hs->pad, lw->row_len_q);
        hiero_matmul(kv, h, D, lw->attn_k,  KVD, lw->type_attn_k, hs->pad, lw->row_len_k);
        hiero_matmul(vv, h, D, lw->attn_v,  KVD, lw->type_attn_v, hs->pad, lw->row_len_v);

        hiero_dump("q",p,pos,qv,D); hiero_dump("k",p,pos,kv,KVD); hiero_dump("v",p,pos,vv,KVD);
        if (is_v3 && c->hiero_val_res) {
            if (p == 0) {
                memcpy(hs->v0, vv, (size_t)KVD * sizeof(float));
            } else {
                const float *lam = (const float *)hw->v_lambdas + (size_t)(p - 1) * KVH * 2;
                for (int kh = 0; kh < KVH; kh++) {
                    float l1 = lam[kh * 2], l2 = lam[kh * 2 + 1];
                    for (int j = 0; j < HD; j++) vv[kh * HD + j] = l1 * vv[kh * HD + j] + l2 * hs->v0[kh * HD + j];
                }
            }
        }
        if (is_v3 && c->hiero_qk_norm) {
            for (int hi = 0; hi < H; hi++)
                hiero_rmsnorm_inplace(qv + hi * HD, hs->qn_w + (size_t)p * HD, HD, eps);
            for (int hi = 0; hi < KVH; hi++)
                hiero_rmsnorm_inplace(kv + hi * HD, hs->kn_w + (size_t)p * HD, HD, eps);
        }

        if (c->rope_type == 0 && c->rope_freq_base > 0.0f) {
            float *lcos = s->rope_cos + (size_t)pos * (HD / 2);
            float *lsin = s->rope_sin + (size_t)pos * (HD / 2);
            rope(qv, kv, HD, H, KVH, lcos, lsin, 0, HD / 2);
        }

        hiero_dump("q_rope",p,pos,qv,D); hiero_dump("k_rope",p,pos,kv,KVD);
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
            gctx.xb = attn_out;
            gctx.kv_hadamard_k = s->kv_hadamard_k;
            gctx.kv_hadamard_v = s->kv_hadamard_v;
            gctx.kv_hadamard_size = s->kv_hadamard_size;
            gctx.attn_scale = (c->f_attention_scale > 0) ? c->f_attention_scale : att_div;
            gctx.n_swa = 0;
            attention_decode(&gctx);
        }

        hiero_dump("attn_out",p,pos,attn_out,D);
        /* Headwise post-SDPA sigmoid gate (v3), computed from post-Canon h. */
        float gate_mean = 1.0f;
        if (is_v3 && c->hiero_head_gate) {
            const float *gw = (const float *)hw->attn_gate_w + (size_t)p * H * D;
            const float *gb = (const float *)hw->attn_gate_b + (size_t)p * H;
            float gsum = 0.0f;
            for (int hi = 0; hi < H; hi++) {
                float dot = gb[hi];
                for (int i = 0; i < D; i++) dot += h[i] * gw[hi * D + i];
                float g = 1.0f / (1.0f + (float)exp(-dot));
                gsum += g;
                for (int j = 0; j < HD; j++) attn_out[hi * HD + j] *= g;
            }
            gate_mean = gsum / (float)H;
        }

        /* O projection into hbuf (reused as o_out), then residual. */
        hiero_matmul(hbuf, attn_out, D, lw->attn_output, D, lw->type_attn_output, hs->pad, lw->row_len_out);
        hiero_dump("o_out",p,pos,hbuf,D);
        if (is_v3 && c->hiero_peri_ln) {
            hiero_rmsnorm_inplace(hbuf, hs->g1_post_w + (size_t)p * D, D, eps);
            for (int i = 0; i < D; i++) x[i] += gate_mean * hbuf[i];
            /* FFN with peri-LN: g2 -> relu^2 -> g2_post. */
            hiero_rmsnorm(h, x, g2, D, eps);
            hiero_matmul(hbuf, h, D, lw->ffn_gate, c->n_ffn, lw->type_ffn_gate, hs->pad, lw->row_len_gate);
            for (int i = 0; i < c->n_ffn; i++) { if (hbuf[i] < 0.0f) hbuf[i] = 0.0f; hbuf[i] *= hbuf[i]; }
            hiero_matmul(h, hbuf, c->n_ffn, lw->ffn_down, D, lw->type_ffn_down, hs->pad, lw->row_len_down);
            hiero_rmsnorm_inplace(h, hs->g2_post_w + (size_t)p * D, D, eps);
            for (int i = 0; i < D; i++) x[i] += h[i];
        } else {
            for (int i = 0; i < D; i++) x[i] += hbuf[i];
            /* ---- FFN sublayer (ReLU^2) ---- */
            hiero_rmsnorm(h, x, g2, D, eps);
            hiero_matmul(hbuf, h, D, lw->ffn_gate, c->n_ffn, lw->type_ffn_gate, hs->pad, lw->row_len_gate);
            for (int i = 0; i < c->n_ffn; i++) if (hbuf[i] < 0.0f) hbuf[i] = 0.0f;
            if (c->hiero_relu2) for (int i = 0; i < c->n_ffn; i++) hbuf[i] = hbuf[i] * hbuf[i];
            hiero_matmul(h, hbuf, c->n_ffn, lw->ffn_down, D, lw->type_ffn_down, hs->pad, lw->row_len_down);
            for (int i = 0; i < D; i++) x[i] += h[i];
            /* ---- loop gate (repeat passes only, non-peri) ---- */
            for (int li = 0; li < hw->n_loop; li++) {
                if (hw->loop_pass[li] == p) {
                    float g = hw->loop_gate[li];
                    for (int i = 0; i < D; i++) x[i] = x_in[i] + g * (x[i] - x_in[i]);
                    break;
                }
            }
        }

        hiero_dump("ffn_out",p,pos,x,D);
        /* ---- v3 PLE site after this pass ---- */
        if (is_v3 && c->hiero_ngram_ple && hw->ple_n_sites > 0) {
            for (int si = 0; si < hw->ple_n_sites && si < 16; si++) {
                if (hw->ple_site_pass[si] != p) continue;
                const hiero_ple_site_t *site = &hw->ple_sites[si];
                /* (debug dump removed) */
                if (!site->w_g || !site->w_v) continue;
                dequantize_row(site->n_eng, hs->ple_tmp, D, site->type_n_eng);
                hiero_rmsnorm(hs->ple_h, x, hs->ple_tmp, D, eps);
                hiero_matmul(hs->ple_g, hs->ple_h, D, site->w_g, c->hiero_ple_edim,
                             site->type_w_g, hs->pad, site->row_len_g);
                dequantize_row(site->b_g, hs->ple_tmp, c->hiero_ple_edim, site->type_b_g);
                for (int i = 0; i < c->hiero_ple_edim; i++) {
                    float sg = 1.0f / (1.0f + (float)exp(-(hs->ple_g[i] + hs->ple_tmp[i])));
                    hs->ple_g[i] = sg * hs->ple_e[i];
                }
                hiero_matmul(hs->ple_out, hs->ple_g, c->hiero_ple_edim, site->w_v, D,
                             site->type_w_v, hs->pad, site->row_len_v);
                dequantize_row(site->g_eng_post, hs->ple_tmp, D, site->type_g_eng_post);
                for (int i = 0; i < D; i++) x[i] += hs->ple_out[i] * hs->ple_tmp[i];
            }
        }
        if (getenv("PICOLM_HIERO_DBG2")) {
            unsigned long cxx=0; for(int i=0;i<D;i++) cxx=cxx*131+(unsigned)(x[i]*1000.0f);
            fprintf(stderr, "[HPASS p=%d] x_ck=%lu x0=%.4f x0..7=%.5f %.5f %.5f %.5f %.5f %.5f %.5f %.5f\n", p, cxx, x[0], x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7]);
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
        const int pn = w->hiero.emb_row_len ? w->hiero.emb_row_len
                                              : hiero_padded_n(w->type_token_embd, D);
        memcpy(hs->pad, nx, (size_t)D * sizeof(float));
        if (pn > D) memset(hs->pad + D, 0, (size_t)(pn - D) * sizeof(float));
        float rowbuf[1024];
        for (int i = 0; i < V; i++) {
            hiero_dequant_row(w->token_embd, i, D, w->type_token_embd, rowbuf, w->hiero.emb_row_len);
            float acc = 0.0f;
            for (int j = 0; j < pn; j++) acc += rowbuf[j] * hs->pad[j];
            logits[i] = acc;
        }
        if (getenv("PICOLM_HIERO_DBG")) {
            unsigned long ckx = 0; for (int i=0;i<D;i++) ckx = ckx*131 + (unsigned)(nx[i]*1000.0f);
            int best=-1; float bv=-1e30f; for(int i=0;i<V;i++) if(logits[i]>bv){bv=logits[i];best=i;}
            fprintf(stderr, "[HDBG] nx_ck=%lu argmax=%d(%.3f) nx0=%.4f\n", ckx, best, bv, nx[0]);
        }
    }
    return s->logits;
}
