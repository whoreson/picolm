/* Qwen4 ("qwen4exp") forward pass: CPU, single-token decode (prefill runs the
 * same path token by token).
 *
 * Reference: llama.cpp src/models/qwen4exp.cpp + conversion/qwen4exp.py.
 *
 * Differences from the Qwen3.5/3.6 hybrid that model_ssm.c / model_moe.c
 * already run:
 *
 *  1. HYPER-CONNECTIONS replace every layer norm. The residual is `hc`
 *     parallel streams [hc][n_embd]. Before each sublayer a low-rank mixer
 *     (q4_hc_mix) produces the sublayer input plus an `hc`-vector of inject
 *     logits; after it the sublayer output is added to every stream scaled by
 *     2*sigmoid(inject[s]) (q4_hc_combine). The final mixer (no inject) acts
 *     as the output norm. All norm gammas in the GGUF are already (1 + w).
 *  2. GDN gated-norm uses sigmoid(z) instead of silu(z)
 *     (s->ssm_gate_sigmoid, honoured by ssm_forward()).
 *  3. QSA sparse attention on full-attention layers: an indexer scores pools
 *     of `kpool` consecutive keys, attention runs over the top pools plus the
 *     incomplete tail pool. While pos+1 < top_k + kpool every visible key is
 *     selected, i.e. QSA is exactly dense attention.
 *  4. PLE: one layer gets a hashed n-gram embedding (rows of a huge mmapped
 *     table), a gated value injection and a dilated depthwise causal conv.
 *
 * MTP blocks (blk.<n_layer>.nextn.*) are ignored; they only serve
 * speculative decoding.
 *
 * Positional state (KV, indexer raw keys, pooled keys, token log) needs no
 * snapshot: rewinding to pos N simply overwrites later rows. The only
 * non-positional extra state is the PLE conv history, which is exported via
 * qwen4_extra_state_*() and chained behind the GDN blob by
 * model_recurrent_state.c. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "model.h"
#include "model_internal.h"
#include "qprobe.h"

/* qprobe: optional dump hook (PICOLM_QPROBE=/path). Zero cost when unset. */
extern void qprobe_begin(const char*, const char*, const char*, int, int);
extern void qprobe_layer(int, const char*, const float*, int, int);
extern void qprobe_named(const char*, const float*, int, int);
extern void qprobe_final(const float*, int, int);
extern void qprobe_logits(const float*, int, int);
extern int  qprobe_enabled(void);
extern int  qprobe_target_pos(void);

static int qprobe_on(void) { return qprobe_enabled(); }
static int qprobe_at(int pos) { return pos == qprobe_target_pos(); }
static const char *qprobe_arch(model_t *m) {
    static char b[64];
    snprintf(b, sizeof b, "%s", m->config.is_qwen4 ? "qwen4exp" : "?");
    return b;
}
static const char *qprobe_model(model_t *m) { (void)m; return "?"; }
/* PicoLM does not retain the raw prompt; take it from the env so the glue
 * script can pass the SAME string to both engines. */
static const char *qprobe_prompt(model_t *m) {
    (void)m;
    { const char *p = getenv("PICOLM_QPROBE_PROMPT"); return p ? p : ""; }
}
#include "tensor.h"
#include "quant.h"

/* GGUF tensor type id for FP8 E4M3 (ggml GGML_TYPE_F8_E4M3). PicoLM has no
 * general support for it; it is decoded locally for the PLE table only. */
#define Q4_TYPE_F8_E4M3 43

static inline float q4_sigmoid(float x) { return 1.0f / (1.0f + expf(-x)); }

/* OCP FP8 E4M3 (finite, "fn" variant): 1 sign, 4 exponent (bias 7), 3 mantissa. */
static float q4_fp8_e4m3(uint8_t b) {
    const int sgn = b >> 7, e = (b >> 3) & 15, mnt = b & 7;
    float v;
    if (e == 0)                 v = ldexpf((float)mnt / 8.0f, -6);
    else if (e == 15 && mnt == 7) v = NAN;
    else                        v = ldexpf(1.0f + (float)mnt / 8.0f, e - 7);
    return sgn ? -v : v;
}

/* ------------------------------------------------------------------ */
/* Config validation (mirrors the throws in llama.cpp load_arch_hparams) */
/* ------------------------------------------------------------------ */
int qwen4_validate_config(const model_config_t *c, char *err, size_t errlen) {
#define Q4_FAIL(...) do { snprintf(err, errlen, __VA_ARGS__); return -1; } while (0)
    if (c->q4_hc <= 1)            Q4_FAIL("hyper_connection.count must be > 1 (got %d)", c->q4_hc);
    if (c->q4_hc > 16)            Q4_FAIL("hyper_connection.count=%d unsupported (max 16)", c->q4_hc);
    if (c->q4_hc_lr <= 0)         Q4_FAIL("hyper_connection.low_rank missing or zero");
    if (c->q4_idx_nh <= 0 || c->q4_idx_dim <= 0 || c->q4_idx_topk <= 0)
        Q4_FAIL("attention.indexer.{head_count,key_length,top_k} must all be > 0");
    if (c->q4_kpool < 0)          Q4_FAIL("attention.compress_ratios differ between layers (unsupported)");
    if (c->q4_kpool == 1)         Q4_FAIL("compress ratio 1 is unsupported (pool size must be > 1)");
    if (c->q4_kpool > 0 && c->q4_idx_topk % c->q4_kpool != 0)
        Q4_FAIL("indexer.top_k (%d) must be a multiple of the pool size (%d)",
                c->q4_idx_topk, c->q4_kpool);
    if (c->rope_dim > 0 && c->q4_idx_dim < c->rope_dim)
        Q4_FAIL("indexer.key_length (%d) < rope.dimension_count (%d)", c->q4_idx_dim, c->rope_dim);
    if (c->ssm_d_inner <= 0 || c->ssm_dt_rank <= 0 || c->ssm_n_group <= 0 || c->ssm_d_state <= 0)
        Q4_FAIL("ssm.* keys missing");
    if (c->q4_ple_layer == -2)    Q4_FAIL("more than one PLE layer is unsupported");
    if (c->q4_ple_layer >= 0) {
        if (c->q4_ple_layer >= c->n_layers - c->n_mtp_layers)
            Q4_FAIL("ple.layers entry %d is out of range", c->q4_ple_layer);
        if (c->q4_ple_ngram < 2 || c->q4_ple_ngram > 8)
            Q4_FAIL("ple.ngram_size=%d out of range [2,8]", c->q4_ple_ngram);
        if (c->q4_ple_per <= 0)   Q4_FAIL("ple.heads_per_ngram missing");
        if (c->q4_ple_nheads <= 0 || c->q4_ple_nheads > 64)
            Q4_FAIL("PLE head count %d out of range [1,64]", c->q4_ple_nheads);
        if (c->q4_ple_kconv <= 0) Q4_FAIL("ple.conv_kernel missing");
        if (c->q4_ple_hdim <= 0)  Q4_FAIL("PLE row width unknown (embedding_length_per_layer_input / table dims)");
        if (c->q4_ple_nheads * c->q4_ple_hdim != c->n_embd)
            Q4_FAIL("PLE heads (%d) x row width (%d) != n_embd (%d)",
                    c->q4_ple_nheads, c->q4_ple_hdim, c->n_embd);
        if (c->q4_ple_n_mult < c->q4_ple_ngram) Q4_FAIL("ple.layer_multipliers too short");
        if (c->q4_ple_n_off < c->q4_ple_nheads || c->q4_ple_n_vocab < c->q4_ple_nheads)
            Q4_FAIL("ple.head_offsets / head_vocab_sizes too short");
        for (int h = 0; h < c->q4_ple_nheads; h++) {
            if (c->q4_ple_vocab[h] == 0) Q4_FAIL("ple.head_vocab_sizes[%d] is zero", h);
            if (c->q4_ple_off[h] + c->q4_ple_vocab[h] > 0x7fffffffULL)
                Q4_FAIL("PLE head %d row range does not fit int32", h);
        }
    }
    return 0;
#undef Q4_FAIL
}

/* ------------------------------------------------------------------ */
/* State                                                               */
/* ------------------------------------------------------------------ */
static float *q4_dequant_copy(const void *src, gguf_type_t type, int n) {
    if (!src || n <= 0) return NULL;
    float *out = (float *)malloc((size_t)n * sizeof(float));
    if (!out) return NULL;
    if (type == GGUF_TYPE_F32) memcpy(out, src, (size_t)n * sizeof(float));
    else dequantize_row(src, out, n, type);
    return out;
}

static int q4_layer_is_qsa(const model_t *m, int l) {
    return m->weights.layers[l].is_attn_layer && m->config.q4_ratio[l] > 0 &&
           m->config.q4_kpool > 0;
}

static int qwen4_state_ensure(model_t *m) {
    qwen4_state_t *st = &m->state.q4;
    if (st->ready) return 1;
    model_config_t *c = &m->config;
    run_state_t *s = &m->state;
    const int D = c->n_embd, hc = c->q4_hc, HD = D * hc, lr = c->q4_hc_lr;
    const int n_layers = c->n_layers - c->n_mtp_layers;
    const int q_dim = c->n_heads * c->head_dim;

    if (s->kv_type_k != KV_CACHE_F16 && s->kv_type_k != KV_CACHE_Q8_0 && s->kv_type_k != KV_CACHE_Q4_0) {
        fprintf(stderr, "ERROR: qwen4: K cache type must be f16, q8_0 or q4_0\n");
        return 0;
    }
    if (s->kv_type_v != KV_CACHE_F16 && s->kv_type_v != KV_CACHE_Q8_0 && s->kv_type_v != KV_CACHE_Q4_0) {
        fprintf(stderr, "ERROR: qwen4: V cache type must be f16, q8_0 or q4_0\n");
        return 0;
    }

    const int n_ffn = c->n_ffn > 0 ? c->n_ffn : 1;
#define Q4A(p, n) do { (p) = (float *)calloc((size_t)(n), sizeof(float)); if (!(p)) goto oom; } while (0)
    Q4A(st->res, HD);  Q4A(st->xn, HD);  Q4A(st->g, HD);
    Q4A(st->lo, lr + hc); Q4A(st->mixed, D); Q4A(st->blk, D); Q4A(st->inj, hc);
    Q4A(st->qfull, 2 * q_dim); Q4A(st->gate, q_dim);
    Q4A(st->kk, c->n_kv_heads * c->head_dim); Q4A(st->vv, c->n_kv_heads * c->head_dim);
    Q4A(st->aout, q_dim);
    Q4A(st->ffn_a, n_ffn); Q4A(st->ffn_b, n_ffn);
    Q4A(st->kdeq, c->head_dim > c->q4_idx_dim ? c->head_dim : c->q4_idx_dim);

    st->w_attn_norm = (float **)calloc((size_t)n_layers, sizeof(float *));
    st->w_ffn_norm  = (float **)calloc((size_t)n_layers, sizeof(float *));
    st->w_idx_qn    = (float **)calloc((size_t)n_layers, sizeof(float *));
    st->w_idx_kn    = (float **)calloc((size_t)n_layers, sizeof(float *));
    st->idx_raw     = (float **)calloc((size_t)n_layers, sizeof(float *));
    st->idx_pool    = (float **)calloc((size_t)n_layers, sizeof(float *));
    if (!st->w_attn_norm || !st->w_ffn_norm || !st->w_idx_qn || !st->w_idx_kn ||
        !st->idx_raw || !st->idx_pool) goto oom;

    const int kp = c->q4_kpool;
    st->n_pool_max = kp > 0 ? c->max_seq_len / kp + 1 : 0;
    for (int l = 0; l < n_layers; l++) {
        const qwen4_layer_weights_t *q = &m->weights.q4[l];
        st->w_attn_norm[l] = q4_dequant_copy(q->hc_attn_norm, q->type_hc_attn_norm, HD);
        st->w_ffn_norm[l]  = q4_dequant_copy(q->hc_ffn_norm,  q->type_hc_ffn_norm,  HD);
        if (q4_layer_is_qsa(m, l)) {
            st->w_idx_qn[l] = q4_dequant_copy(q->idx_q_norm, q->type_idx_q_norm, c->q4_idx_dim);
            st->w_idx_kn[l] = q4_dequant_copy(q->idx_k_norm, q->type_idx_k_norm, c->q4_idx_dim);
            /* calloc: pages are committed lazily by the OS */
            st->idx_raw[l]  = (float *)calloc((size_t)c->max_seq_len * c->q4_idx_dim, sizeof(float));
            st->idx_pool[l] = (float *)calloc((size_t)st->n_pool_max * c->q4_idx_dim, sizeof(float));
            if (!st->idx_raw[l] || !st->idx_pool[l]) goto oom;
        }
        if (!st->w_attn_norm[l] || !st->w_ffn_norm[l]) goto oom;
    }
    st->w_head_norm = q4_dequant_copy(m->weights.q4g.hc_head_norm, m->weights.q4g.type_hc_head_norm, HD);
    if (!st->w_head_norm) goto oom;

    if (kp > 0) {
        Q4A(st->idx_q, c->q4_idx_nh * c->q4_idx_dim);
        Q4A(st->idx_kt, c->q4_idx_dim);
        Q4A(st->idx_score, st->n_pool_max);
        st->idx_order = (int *)calloc((size_t)st->n_pool_max, sizeof(int));
        st->sel_cells = (int *)calloc((size_t)c->q4_idx_topk + kp + 1, sizeof(int));
        Q4A(st->att_sc, c->q4_idx_topk + kp + 1);
        if (!st->idx_order || !st->sel_cells) goto oom;
    }

    st->tok_log = (int32_t *)calloc((size_t)c->max_seq_len, sizeof(int32_t));
    if (!st->tok_log) goto oom;

    if (c->q4_ple_layer >= 0) {
        const qwen4_layer_weights_t *q = &m->weights.q4[c->q4_ple_layer];
        const int K = c->q4_ple_kconv;
        st->ple_hist_cols = (K - 1) * c->q4_ple_ngram;
        Q4A(st->ple_emb, c->q4_ple_nheads * c->q4_ple_hdim);
        Q4A(st->ple_key_v, HD); Q4A(st->ple_val_v, D); Q4A(st->ple_nrm, HD);
        if (st->ple_hist_cols > 0) Q4A(st->ple_hist, (size_t)st->ple_hist_cols * HD);
        st->w_ple_nk   = q4_dequant_copy(q->ple_norm_key,   q->type_ple_norm_key,   HD);
        st->w_ple_nq   = q4_dequant_copy(q->ple_norm_query, q->type_ple_norm_query, HD);
        st->w_ple_nc   = q4_dequant_copy(q->ple_norm_conv,  q->type_ple_norm_conv,  HD);
        st->w_ple_conv = q4_dequant_copy(q->ple_conv1d,     q->type_ple_conv1d,     K * HD);
        if (!st->w_ple_nk || !st->w_ple_nq || !st->w_ple_nc || !st->w_ple_conv) goto oom;
        st->ple_scratch = (uint8_t *)malloc(
            gguf_type_row_size(m->weights.q4g.type_ple_table == Q4_TYPE_F8_E4M3
                               ? GGUF_TYPE_Q8_0 : m->weights.q4g.type_ple_table, c->q4_ple_hdim) + 64);
        if (!st->ple_scratch) goto oom;
    }
#undef Q4A
    st->ready = 1;
    return 1;
oom:
    fprintf(stderr, "ERROR: qwen4: out of memory allocating runtime state\n");
    st->ready = 1;               /* so qwen4_state_free() releases the partial set */
    qwen4_state_free(m);
    return 0;
}

void qwen4_state_free(model_t *m) {
    qwen4_state_t *st = &m->state.q4;
    if (!st->res && !st->tok_log && !st->w_attn_norm) { memset(st, 0, sizeof(*st)); return; }
    const int n_layers = m->config.n_layers - m->config.n_mtp_layers;
    if (st->w_attn_norm || st->w_ffn_norm || st->w_idx_qn || st->w_idx_kn || st->idx_raw || st->idx_pool) {
        for (int l = 0; l < n_layers; l++) {
            if (st->w_attn_norm) free(st->w_attn_norm[l]);
            if (st->w_ffn_norm)  free(st->w_ffn_norm[l]);
            if (st->w_idx_qn)    free(st->w_idx_qn[l]);
            if (st->w_idx_kn)    free(st->w_idx_kn[l]);
            if (st->idx_raw)     free(st->idx_raw[l]);
            if (st->idx_pool)    free(st->idx_pool[l]);
        }
    }
    free(st->w_attn_norm); free(st->w_ffn_norm); free(st->w_idx_qn); free(st->w_idx_kn);
    free(st->idx_raw); free(st->idx_pool);
    free(st->res); free(st->xn); free(st->g); free(st->lo); free(st->mixed); free(st->blk);
    free(st->inj); free(st->qfull); free(st->gate); free(st->kk); free(st->vv); free(st->aout);
    free(st->ffn_a); free(st->ffn_b); free(st->kdeq); free(st->w_head_norm);
    free(st->idx_q); free(st->idx_kt); free(st->idx_score); free(st->idx_order);
    free(st->sel_cells); free(st->att_sc);
    free(st->tok_log); free(st->ple_emb); free(st->ple_key_v); free(st->ple_val_v);
    free(st->ple_nrm); free(st->ple_hist); free(st->ple_scratch);
    free(st->w_ple_nk); free(st->w_ple_nq); free(st->w_ple_nc); free(st->w_ple_conv);
    memset(st, 0, sizeof(*st));
}

void qwen4_set_token_log(model_t *m, const int *tokens, int n) {
    if (!m->config.is_qwen4 || !tokens || n <= 0) return;
    if (!qwen4_state_ensure(m)) return;
    if (n > m->config.max_seq_len) n = m->config.max_seq_len;
    for (int i = 0; i < n; i++) m->state.q4.tok_log[i] = tokens[i];
}

/* PLE conv history is the only non-positional extra state. */
size_t qwen4_extra_state_size(const model_t *m) {
    const model_config_t *c = &m->config;
    if (!c->is_qwen4 || c->q4_ple_layer < 0) return 0;
    return (size_t)(c->q4_ple_kconv - 1) * c->q4_ple_ngram * c->q4_hc * c->n_embd * sizeof(float);
}

size_t qwen4_extra_state_save(const model_t *m, uint8_t *buf, size_t buf_size) {
    size_t need = qwen4_extra_state_size(m);
    if (need == 0 || buf_size < need) return 0;
    if (m->state.q4.ready && m->state.q4.ple_hist) memcpy(buf, m->state.q4.ple_hist, need);
    else memset(buf, 0, need);
    return need;
}

size_t qwen4_extra_state_restore(model_t *m, const uint8_t *buf, size_t buf_size) {
    size_t need = qwen4_extra_state_size(m);
    if (need == 0 || buf_size < need) return 0;
    if (!qwen4_state_ensure(m)) return 0;
    if (m->state.q4.ple_hist) memcpy(m->state.q4.ple_hist, buf, need);
    return need;
}

void qwen4_extra_state_reset(model_t *m) {
    size_t need = qwen4_extra_state_size(m);
    if (need && m->state.q4.ready && m->state.q4.ple_hist) memset(m->state.q4.ple_hist, 0, need);
}

/* ------------------------------------------------------------------ */
/* Hyper-connection mixer / combine                                    */
/* ------------------------------------------------------------------ */

/* res: [hc][D]. Writes the mixed sublayer input to x_out[D] and, when
 * inject != NULL, the inject logits to inj_out[hc].
 *   xn[s]  = rmsnorm_D(res[s]) * wnorm[s]
 *   lo     = silu((down . xn_flat) / hc)          inj = (inject . xn_flat) / hc
 *   g      = up . lo
 *   x      = (1/hc) * sum_s xn[s] * sigmoid(g[s])      (normalised stream gated) */
static void q4_hc_mix(const model_t *m, qwen4_state_t *st, const float *res,
                      const float *wnorm,
                      const void *down, gguf_type_t t_down,
                      const void *inject, gguf_type_t t_inject,
                      const void *up, gguf_type_t t_up,
                      float *x_out, float *inj_out) {
    const model_config_t *c = &m->config;
    const int D = c->n_embd, hc = c->q4_hc, HD = D * hc, lr = c->q4_hc_lr;
    const float inv_hc = 1.0f / (float)hc;
    float *xn = st->xn, *g = st->g, *lo = st->lo;

    for (int s = 0; s < hc; s++)
        rmsnorm(xn + (size_t)s * D, res + (size_t)s * D, wnorm + (size_t)s * D, D, c->rms_norm_eps);

    matmul(lo, xn, down, HD, lr, t_down);
    for (int i = 0; i < lr; i++) lo[i] *= inv_hc;
    if (inject && inj_out) {
        matmul(inj_out, xn, inject, HD, hc, t_inject);
        for (int i = 0; i < hc; i++) inj_out[i] *= inv_hc;
    }
    silu(lo, lr);
    matmul(g, lo, up, lr, HD, t_up);

    for (int d = 0; d < D; d++) x_out[d] = 0.0f;
    for (int s = 0; s < hc; s++) {
        const float *xs = xn + (size_t)s * D;
        const float *gs = g + (size_t)s * D;
        for (int d = 0; d < D; d++) x_out[d] += xs[d] * q4_sigmoid(gs[d]);
    }
    for (int d = 0; d < D; d++) x_out[d] *= inv_hc;
}

/* res[s] += y * 2*sigmoid(inj[s]) */
static void q4_hc_combine(const model_t *m, float *res, const float *y, const float *inj) {
    const int D = m->config.n_embd, hc = m->config.q4_hc;
    for (int s = 0; s < hc; s++) {
        const float w = 2.0f * q4_sigmoid(inj[s]);
        float *r = res + (size_t)s * D;
        for (int d = 0; d < D; d++) r[d] += y[d] * w;
    }
}

/* ------------------------------------------------------------------ */
/* PLE                                                                 */
/* ------------------------------------------------------------------ */
static void q4_rms_streams(float *out, const float *in, const float *w, int D, int hc, float eps) {
    for (int s = 0; s < hc; s++)
        rmsnorm(out + (size_t)s * D, in + (size_t)s * D, w + (size_t)s * D, D, eps);
}

static void q4_ple_apply(model_t *m, int pos, int token) {
    const model_config_t *c = &m->config;
    qwen4_state_t *st = &m->state.q4;
    const qwen4_layer_weights_t *q = &m->weights.q4[c->q4_ple_layer];
    const qwen4_global_weights_t *g = &m->weights.q4g;
    const int D = c->n_embd, hc = c->q4_hc, HD = D * hc;
    const int ng = c->q4_ple_ngram, per = c->q4_ple_per, hd = c->q4_ple_hdim;
    const int nh = c->q4_ple_nheads, K = c->q4_ple_kconv, dil = ng;
    const float eps = c->rms_norm_eps;

    /* -- 1. hashed row selection (see llama.cpp ..._ple::set_input) -- */
    int32_t ctx[8];
    ctx[0] = token;
    int cut = 0;
    for (int sft = 1; sft < ng; sft++) {
        if (!cut) {
            const int p = pos - sft;
            if (p < 0 || st->tok_log[p] == c->q4_ple_eos) cut = 1;
            else { ctx[sft] = st->tok_log[p]; continue; }
        }
        ctx[sft] = c->q4_ple_eos;
    }
    int32_t rows[64];
    for (int n = 2; n <= ng; n++) {
        uint64_t mixed = (uint64_t)(uint32_t)ctx[0] * c->q4_ple_mult[0];
        for (int j = 1; j < n; j++) mixed ^= (uint64_t)(uint32_t)ctx[j] * c->q4_ple_mult[j];
        for (int gi = 0; gi < per; gi++) {
            const int h = (n - 2) * per + gi;
            rows[h] = (int32_t)(mixed % c->q4_ple_vocab[h] + c->q4_ple_off[h]);
        }
    }

    /* -- 2. gather the table rows (mmapped; FP8 decoded locally) -- */
    const gguf_type_t tt = g->type_ple_table;
    for (int h = 0; h < nh; h++) {
        float *dst = st->ple_emb + (size_t)h * hd;
        uint64_t row = (uint64_t)rows[h];
        if (g->ple_table_rows && row >= g->ple_table_rows) row = 0;   /* defensive */
        if (tt == Q4_TYPE_F8_E4M3) {
            const uint8_t *src = (const uint8_t *)g->ple_table + row * (size_t)hd;
            for (int i = 0; i < hd; i++) dst[i] = q4_fp8_e4m3(src[i]);
        } else {
            const size_t rb = gguf_type_row_size(tt, hd);
            dequantize_row((const uint8_t *)g->ple_table + row * rb, dst, hd, tt);
        }
    }
    if (g->ple_scale != 1.0f)
        for (int i = 0; i < nh * hd; i++) st->ple_emb[i] *= g->ple_scale;

    /* -- 3. key / value / gate -- */
    float *res = st->res;
    matmul(st->ple_key_v, st->ple_emb, q->ple_key, D, HD, q->type_ple_key);
    matmul(st->ple_val_v, st->ple_emb, q->ple_value, D, D, q->type_ple_value);
    q4_rms_streams(st->ple_nrm, st->ple_key_v, st->w_ple_nk, D, hc, eps);   /* normed key  */
    memcpy(st->ple_key_v, st->ple_nrm, (size_t)HD * sizeof(float));
    q4_rms_streams(st->xn, res, st->w_ple_nq, D, hc, eps);                  /* normed query */

    float *gated = st->g;
    const float inv_sqrt_d = 1.0f / sqrtf((float)D);
    for (int h = 0; h < hc; h++) {
        const float *kh = st->ple_key_v + (size_t)h * D;
        const float *qh = st->xn + (size_t)h * D;
        float sc = 0.0f;
        for (int d = 0; d < D; d++) sc += kh[d] * qh[d];
        sc *= inv_sqrt_d;
        const float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
        const float gate = q4_sigmoid(sc < 0.0f ? -mag : mag);
        float *gh = gated + (size_t)h * D;
        for (int d = 0; d < D; d++) gh[d] = st->ple_val_v[d] * gate;
    }

    /* -- 4. norm, dilated depthwise causal conv with recurrent history -- */
    q4_rms_streams(st->ple_nrm, gated, st->w_ple_nc, D, hc, eps);
    float *conv = st->xn;                       /* query no longer needed */
    const float *w = st->w_ple_conv;            /* [HD][K]: tap k of channel c at c*K+k */
    for (int ch = 0; ch < HD; ch++) {
        float acc = w[(size_t)ch * K + (K - 1)] * st->ple_nrm[ch];      /* lag 0 */
        for (int k = 0; k < K - 1; k++) {
            const int lag = (K - 1 - k) * dil;
            acc += w[(size_t)ch * K + k] *
                   st->ple_hist[(size_t)(st->ple_hist_cols - lag) * HD + ch];
        }
        conv[ch] = acc;
    }
    if (st->ple_hist_cols > 0) {
        memmove(st->ple_hist, st->ple_hist + HD,
                (size_t)(st->ple_hist_cols - 1) * HD * sizeof(float));
        memcpy(st->ple_hist + (size_t)(st->ple_hist_cols - 1) * HD, st->ple_nrm,
               (size_t)HD * sizeof(float));
    }
    silu(conv, HD);
    for (int i = 0; i < HD; i++) res[i] += gated[i] + conv[i];
}

/* ------------------------------------------------------------------ */
/* KV helpers and attention                                            */
/* ------------------------------------------------------------------ */
static void q4_kv_store(const run_state_t *s, uint8_t *dst, const float *src, int n, int is_k) {
    const int t = is_k ? s->kv_type_k : s->kv_type_v;
    if (t == KV_CACHE_Q8_0) quantize_row_q8_0(src, dst, n);
    else if (t == KV_CACHE_Q4_0) quantize_row_q4_0(src, dst, n);
    else { uint16_t *f = (uint16_t *)dst; for (int d = 0; d < n; d++) f[d] = fp32_to_fp16(src[d]); }
}

static void q4_kv_load(const run_state_t *s, const uint8_t *src, float *dst, int n, int is_k) {
    const int t = is_k ? s->kv_type_k : s->kv_type_v;
    if (t == KV_CACHE_Q8_0) dequantize_row(src, dst, n, GGUF_TYPE_Q8_0);
    else if (t == KV_CACHE_Q4_0) dequantize_row(src, dst, n, GGUF_TYPE_Q4_0);
    else { const uint16_t *f = (const uint16_t *)src; for (int d = 0; d < n; d++) dst[d] = fp16_to_fp32(f[d]); }
}

/* qsort has no context argument portably; use a file-scope pointer. */
static const float *g_q4_sort_scores;
static int q4_cmp_idx(const void *a, const void *b) {
    const float sa = g_q4_sort_scores[*(const int *)a], sb = g_q4_sort_scores[*(const int *)b];
    if (sa > sb) return -1;
    if (sa < sb) return 1;
    return *(const int *)a - *(const int *)b;       /* stable tie-break: lower pool first */
}

/* QSA bookkeeping + selection for one token at layer l (x = mixed input).
 * Stores the raw index key, completes a pooled key when the pool fills,
 * then returns the number of selected cells in st->sel_cells, or -1 when
 * every visible cell is selected (dense). */
static int q4_qsa_select(model_t *m, int l, int pos, const float *x) {
    const model_config_t *c = &m->config;
    qwen4_state_t *st = &m->state.q4;
    const qwen4_layer_weights_t *q = &m->weights.q4[l];
    const int D = c->n_embd, dim = c->q4_idx_dim, nh = c->q4_idx_nh, kp = c->q4_kpool;
    const int rope_half = (c->rope_dim > 0 ? c->rope_dim : c->head_dim) / 2;
    const float eps = c->rms_norm_eps;
    (void)D;

    /* raw index key for this position */
    float *raw = st->idx_raw[l] + (size_t)pos * dim;
    matmul(raw, x, q->idx_k_proj, c->n_embd, dim, q->type_idx_k_proj);

    /* a pool completes when its last member arrives */
    if ((pos + 1) % kp == 0) {
        const int j = (pos + 1) / kp - 1;
        float *pk = st->idx_pool[l] + (size_t)j * dim;
        for (int d = 0; d < dim; d++) pk[d] = 0.0f;
        for (int i = j * kp; i <= pos; i++) {
            const float *r = st->idx_raw[l] + (size_t)i * dim;
            for (int d = 0; d < dim; d++) pk[d] += r[d];
        }
        const float inv = 1.0f / (float)kp;
        for (int d = 0; d < dim; d++) pk[d] *= inv;
        rmsnorm(pk, pk, st->w_idx_kn[l], dim, eps);
        /* rope at the position of the pool's first member */
        const int ppos = j * kp;
        rope(pk, st->idx_kt, dim, 1, 1, m->state.rope_cos + (size_t)ppos * rope_half,
             m->state.rope_sin + (size_t)ppos * rope_half, c->rope_type, rope_half);
    }

    const int nv = (pos + 1) / kp;            /* complete visible pools */
    const int n_top = c->q4_idx_topk / kp;
    if (nv <= n_top) return -1;               /* everything selected -> dense */

    /* query: per-head rmsnorm, rope(pos), then rectified head-summed score */
    matmul(st->idx_q, x, q->idx_q_proj, c->n_embd, nh * dim, q->type_idx_q_proj);
    for (int h = 0; h < nh; h++)
        rmsnorm(st->idx_q + (size_t)h * dim, st->idx_q + (size_t)h * dim, st->w_idx_qn[l], dim, eps);
    rope(st->idx_q, st->idx_kt, dim, nh, 1, m->state.rope_cos + (size_t)pos * rope_half,
         m->state.rope_sin + (size_t)pos * rope_half, c->rope_type, rope_half);

    for (int j = 0; j < nv; j++) {
        const float *pk = st->idx_pool[l] + (size_t)j * dim;
        float sc = 0.0f;
        for (int h = 0; h < nh; h++) {
            const float *qh = st->idx_q + (size_t)h * dim;
            float dot = 0.0f;
            for (int d = 0; d < dim; d++) dot += qh[d] * pk[d];
            if (dot > 0.0f) sc += dot;
        }
        st->idx_score[j] = sc;                /* positive scale factor omitted: ranking only */
        st->idx_order[j] = j;
    }
    g_q4_sort_scores = st->idx_score;
    qsort(st->idx_order, (size_t)nv, sizeof(int), q4_cmp_idx);
    /* top n_top pools, visited in ascending pool order for cache friendliness */
    int *top = st->idx_order;
    for (int i = 1; i < n_top; i++) {         /* insertion sort of the first n_top ids */
        int v = top[i], k = i - 1;
        while (k >= 0 && top[k] > v) { top[k + 1] = top[k]; k--; }
        top[k + 1] = v;
    }
    int n = 0;
    for (int i = 0; i < n_top; i++)
        for (int u = 0; u < kp; u++) st->sel_cells[n++] = top[i] * kp + u;
    for (int p = nv * kp; p <= pos; p++) st->sel_cells[n++] = p;      /* tail pool */
    return n;
}

/* Attention over an explicit cell list (QSA selection). K/V rows are read from
 * the cache; scalar, one thread. */
static void q4_attn_sparse(model_t *m, int l, const uint8_t *kc, const uint8_t *vc,
                           const int *cells, int n_cells, float *q, float *out) {
    const model_config_t *c = &m->config;
    const run_state_t *s = &m->state;
    qwen4_state_t *st = &m->state.q4;
    const int hd = c->head_dim, nkv = c->n_kv_heads, nh = c->n_heads, kvm = nh / nkv;
    const float scale = 1.0f / sqrtf((float)hd);
    (void)l;
    float *sc = st->att_sc;
    float *tmp = st->kdeq;
    for (int h = 0; h < nh; h++) {
        const int g = h / kvm;
        const float *qh = q + (size_t)h * hd;
        float mx = -INFINITY;
        for (int i = 0; i < n_cells; i++) {
            const uint8_t *kr = kc + (size_t)cells[i] * s->kv_row_size_k + (size_t)g * s->kv_head_stride_k;
            q4_kv_load(s, kr, tmp, hd, 1);
            float dot = 0.0f;
            for (int d = 0; d < hd; d++) dot += qh[d] * tmp[d];
            sc[i] = dot * scale;
            if (sc[i] > mx) mx = sc[i];
        }
        float sum = 0.0f;
        for (int i = 0; i < n_cells; i++) { sc[i] = expf(sc[i] - mx); sum += sc[i]; }
        const float inv = 1.0f / sum;
        float *oh = out + (size_t)h * hd;
        for (int d = 0; d < hd; d++) oh[d] = 0.0f;
        for (int i = 0; i < n_cells; i++) {
            const uint8_t *vr = vc + (size_t)cells[i] * s->kv_row_size_v + (size_t)g * s->kv_head_stride_v;
            q4_kv_load(s, vr, tmp, hd, 0);
            const float p = sc[i] * inv;
            for (int d = 0; d < hd; d++) oh[d] += p * tmp[d];
        }
    }
}

/* Full-attention sublayer on the mixed input x; sublayer output -> st->blk. */
static void q4_attn(model_t *m, int l, int pos, const float *x) {
    model_config_t *c = &m->config;
    run_state_t *s = &m->state;
    qwen4_state_t *st = &s->q4;
    layer_weights_t *lw = &m->weights.layers[l];
    const int D = c->n_embd, nh = c->n_heads, nkv = c->n_kv_heads, hd = c->head_dim;
    const int q_dim = nh * hd, kv_dim = nkv * hd, seq_len = c->max_seq_len;
    const int rope_half = (c->rope_dim > 0 ? c->rope_dim : hd) / 2;

    /* fused Q|gate, interleaved per head */
    matmul(st->qfull, x, lw->attn_q, D, 2 * q_dim, lw->type_attn_q);
    float *gate = st->gate;
    for (int h = 0; h < nh; h++) {
        memcpy(gate + (size_t)h * hd, st->qfull + (size_t)h * 2 * hd + hd, (size_t)hd * sizeof(float));
        if (h > 0) memmove(st->qfull + (size_t)h * hd, st->qfull + (size_t)h * 2 * hd, (size_t)hd * sizeof(float));
    }
    float *q = st->qfull;
    matmul(st->kk, x, lw->attn_k, D, kv_dim, lw->type_attn_k);
    matmul(st->vv, x, lw->attn_v, D, kv_dim, lw->type_attn_v);
    if (lw->attn_q_norm) {
        for (int h = 0; h < nh; h++)
            rmsnorm(q + (size_t)h * hd, q + (size_t)h * hd, s->attn_q_norm_w[l], hd, c->rms_norm_eps);
        for (int h = 0; h < nkv; h++)
            rmsnorm(st->kk + (size_t)h * hd, st->kk + (size_t)h * hd, s->attn_k_norm_w[l], hd, c->rms_norm_eps);
    }
    rope(q, st->kk, hd, nh, nkv, s->rope_cos + (size_t)pos * rope_half,
         s->rope_sin + (size_t)pos * rope_half, c->rope_type, rope_half);

    /* KV cache at this layer's ordinal */
    const int kv_ord = s->kv_layer_ordinal[l];
    uint8_t *kc = s->key_cache + (size_t)kv_ord * seq_len * s->kv_row_size_k;
    uint8_t *vc = s->val_cache + (size_t)kv_ord * seq_len * s->kv_row_size_v;
    q4_kv_store(s, kc + (size_t)pos * s->kv_row_size_k, st->kk, kv_dim, 1);
    q4_kv_store(s, vc + (size_t)pos * s->kv_row_size_v, st->vv, kv_dim, 0);

    int n_sel = -1;
    if (q4_layer_is_qsa(m, l)) n_sel = q4_qsa_select(m, l, pos, x);

    if (n_sel < 0) {
        attn_group_ctx_t gctx;
        memset(&gctx, 0, sizeof(gctx));
        gctx.kv_mul = nh / nkv; gctx.head_dim = hd; gctx.pos = pos;
        gctx.kv_type_k = s->kv_type_k; gctx.kv_type_v = s->kv_type_v;
        gctx.kv_row_size_k = s->kv_row_size_k; gctx.kv_row_size_v = s->kv_row_size_v;
        gctx.kv_head_stride_k = s->kv_head_stride_k; gctx.kv_head_stride_v = s->kv_head_stride_v;
        gctx.kcache = kc; gctx.vcache = vc;
        gctx.q = q; gctx.xb = st->aout;
        gctx.n_kv_heads = nkv;
        gctx.kv_hadamard_k = 0; gctx.kv_hadamard_v = 0; gctx.kv_hadamard_size = 0;
        gctx.attn_scale = 1.0f / sqrtf((float)hd);
        gctx.n_swa = 0;
        tensor_parallel_for(nkv, attention_group, &gctx);
    } else {
        q4_attn_sparse(m, l, kc, vc, st->sel_cells, n_sel, q, st->aout);
    }

    for (int i = 0; i < q_dim; i++) st->aout[i] *= q4_sigmoid(gate[i]);
    matmul(st->blk, st->aout, lw->attn_output, q_dim, D, lw->type_attn_output);
}

/* FFN sublayer (MoE with shared expert, or dense SwiGLU) -> st->blk. */
static void q4_ffn(model_t *m, int l, const float *x) {
    const model_config_t *c = &m->config;
    qwen4_state_t *st = &m->state.q4;
    layer_weights_t *lw = &m->weights.layers[l];
    if (c->has_moe && lw->ffn_gate_inp) {
        moe_forward(m, &m->state, x, st->blk, lw);
    } else {
        const int D = c->n_embd, nf = c->n_ffn;
        matmul(st->ffn_a, x, lw->ffn_gate, D, nf, lw->type_ffn_gate);
        matmul(st->ffn_b, x, lw->ffn_up, D, nf, lw->type_ffn_up);
        silu_mul(st->ffn_a, st->ffn_a, st->ffn_b, nf);
        matmul(st->blk, st->ffn_a, lw->ffn_down, nf, D, lw->type_ffn_down);
    }
}

/* ------------------------------------------------------------------ */
/* Forward                                                             */
/* ------------------------------------------------------------------ */
float *model_forward_qwen4(model_t *m, int token, int pos) {
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    if (pos >= c->max_seq_len) {
        fprintf(stderr, "WARN: model_forward_qwen4 pos=%d >= max_seq_len=%d\n", pos, c->max_seq_len);
        return s->logits;
    }
    if (!kv_mirror_ensure(m)) return s->logits;
    if (!qwen4_state_ensure(m)) return s->logits;
    qwen4_state_t *st = &s->q4;
    const int D = c->n_embd, hc = c->q4_hc;
    const int n_trunk = c->n_layers - c->n_mtp_layers;

    st->tok_log[pos] = token;

    /* embedding -> every stream starts from the same vector (no scaling) */
    {
        size_t rb = gguf_type_row_size(w->type_token_embd, D);
        dequantize_row((const uint8_t *)w->token_embd + (size_t)token * rb, st->mixed, D, w->type_token_embd);
        for (int sidx = 0; sidx < hc; sidx++)
            memcpy(st->res + (size_t)sidx * D, st->mixed, (size_t)D * sizeof(float));
    }

    if (qprobe_on()) {
        qprobe_begin(qprobe_arch(m), qprobe_model(m), qprobe_prompt(m),
                     c->vocab_size, pos);
        if (qprobe_at(pos)) qprobe_named("embd", st->mixed, D, pos);
    }

    for (int l = 0; l < n_trunk; l++) {
        const qwen4_layer_weights_t *q = &w->q4[l];
        layer_weights_t *lw = &w->layers[l];

        if (qprobe_at(pos)) {
            /* l%d_res_in: stream-mean of the hc residual BEFORE PLE and BEFORE
             * hc_mix -- the exact quantity llama.cpp's t_layer_inp[il] holds
             * (see qwen4exp.cpp:509). Emitting this instead of the mixer output
             * is what makes the two dumps comparable. */
            for (int i = 0; i < D; i++) {
                float sm = 0.0f;
                for (int sidx = 0; sidx < hc; sidx++) sm += st->res[(size_t)sidx * D + i];
                st->mixed[i] = sm / (float)hc;
            }
            qprobe_layer(l, "in", st->mixed, D, pos);
        }
        if (l == c->q4_ple_layer) q4_ple_apply(m, pos, token);

        /* ---- token mixer ---- */
        q4_hc_mix(m, st, st->res, st->w_attn_norm[l],
                  q->hc_attn_down, q->type_hc_attn_down,
                  q->hc_attn_inject, q->type_hc_attn_inject,
                  q->hc_attn_up, q->type_hc_attn_up, st->mixed, st->inj);
        if (qprobe_at(pos)) qprobe_layer(l, "mix", st->mixed, D, pos);
        if (!lw->is_attn_layer) {
            /* GDN: input already mixed/normalised; sigmoid output gate; stop
             * after ssm_out so we can do the HC combine ourselves. */
            s->mhc_sublayer_only = 1; s->ssm_no_input_norm = 1; s->ssm_gate_sigmoid = 1;
            ssm_forward(m, s, st->mixed, st->blk, lw, l, pos, NULL);
            s->mhc_sublayer_only = 0; s->ssm_no_input_norm = 0; s->ssm_gate_sigmoid = 0;
        } else {
            q4_attn(m, l, pos, st->mixed);
        }
        if (qprobe_at(pos)) qprobe_layer(l, "attn", st->blk, D, pos);
        q4_hc_combine(m, st->res, st->blk, st->inj);

        /* ---- FFN / MoE ---- */
        q4_hc_mix(m, st, st->res, st->w_ffn_norm[l],
                  q->hc_ffn_down, q->type_hc_ffn_down,
                  q->hc_ffn_inject, q->type_hc_ffn_inject,
                  q->hc_ffn_up, q->type_hc_ffn_up, st->mixed, st->inj);
        q4_ffn(m, l, st->mixed);
        if (qprobe_at(pos)) qprobe_layer(l, "ffn", st->blk, D, pos);
        q4_hc_combine(m, st->res, st->blk, st->inj);
    }

    if (st->skip_logits) return s->logits;

    /* final HC mixer = output norm (no inject), then LM head */
    q4_hc_mix(m, st, st->res, st->w_head_norm,
              w->q4g.hc_head_down, w->q4g.type_hc_head_down,
              NULL, GGUF_TYPE_F32,
              w->q4g.hc_head_up, w->q4g.type_hc_head_up, st->mixed, NULL);
    if (qprobe_at(pos)) qprobe_final(st->mixed, D, pos);
    matmul(s->logits, st->mixed, w->output, D, c->vocab_size, w->type_output);
    if (qprobe_at(pos)) qprobe_logits(s->logits, c->vocab_size, pos);
    return s->logits;
}
