/* Gemma 4 private state, shared by model_gemma4.c (CPU) and the GPU path. */
#ifndef MODEL_GEMMA4_H
#define MODEL_GEMMA4_H

#include "model.h"

typedef struct { const void *p; gguf_type_t t; } g4w_t;

typedef struct {
    int swa, hd, n_rot, nkv, n_ff, moe, slots, has_out_scale;
    float out_scale;
    g4w_t wq, wk, wv, wo, ffn_gate, ffn_up, ffn_down;
    const float *attn_norm, *q_norm, *k_norm, *post_attn_norm, *ffn_norm, *post_ffw_norm;
    /* MoE */
    g4w_t router, gate_exps, up_exps, gate_up_exps, down_exps;
    const float *router_scale, *down_exps_scale, *pre_norm_2, *post_norm_1, *post_norm_2;
    /* per-layer embeddings (E4B): gate [D,P], proj [P,D], post_norm [D] */
    g4w_t ple_gate, ple_proj;
    const float *ple_post_norm;
    int has_ple;
    /* CPU KV cache, F16 [slots][nkv*hd] (sliding-window layers: a ring).
     * KV-sharing layers (E4B) point at the source layer's buffers (kv_src >= 0). */
    int kv_src;
    uint16_t *kc, *vc;
} g4_layer_t;

typedef struct gemma4_s {
    /* metadata */
    int n_layer, n_embd, n_head, n_ctx_train, hd_full, hd_swa, n_rot_full, n_rot_swa;
    int n_swa, n_kv_shared, n_embd_per_layer, n_expert, n_expert_used, n_ff_exp, bad_shape;
    int n_kv_l[MAX_LAYERS], n_kv_len, n_ff_l[MAX_LAYERS], n_ff_len;
    uint8_t swa_l[MAX_LAYERS]; int swa_len;
    float base_full, base_swa, eps, softcap;
    int alignment; int64_t n_tensors; size_t kv_end;
    /* tensors */
    g4w_t tok, out;
    const float *out_norm, *rope_freqs; int n_rope_freqs;
    /* per-layer embeddings (global tensors) */
    g4w_t ple_tok, ple_proj; const float *ple_proj_norm;
    g4_layer_t L[MAX_LAYERS];
    /* runtime */
    int n_pos, vocab, ub, ua, max_q, max_kv, max_ff;   /* ub: CPU batch; ua: attention chunk (ring headroom) */
    size_t kv_bytes;
    float *rc_full, *rs_full, *rc_swa, *rs_swa;   /* [n_pos][n_rot/2] */
    int cpu_kv_ready;
    float *x, *xn, *ao, *mo, *xn2, *q, *att, *k, *v, *ga, *up;
    float *rl, *selw, *ein, *eout, *ew; int *sel, *etok;
    /* per-layer-embedding scratch: [n_layer][ub][P] slices + projections */
    float *ple, *ple_x, *ple_g, *ple_p, *ple_row;
    /* GPU state (backend_gpu_gemma4.cu), NULL when not on the GPU */
    void *gpu;
} gemma4_t;

int gemma4_cpu_kv_alloc(model_t *m);
#ifdef PICOLM_GPU
void gemma4_gpu_free(model_t *m);
int  gemma4_gpu_init(model_t *m);
#endif

#if defined(PICOLM_GPU) && defined(PICOLM_CUDA)
/* backend_gpu_gemma4.cu */
int g4gpu_rmsnorm_rows(float *out, const float *x, const float *w, int S, int D, float eps, int xs, int os, int device);
int g4gpu_post_attn(float *x, const float *ao, const float *w_pa, float *xn, const float *w_ffn,
                    float *xr, const float *w_r, float *xn2, const float *w_2, int S, int D, float eps, int device);
int g4gpu_post_ffn(float *x, const float *a, const float *b, const float *w1, const float *w2, const float *w_p,
                   float scale, float *xn, const float *w_n, int S, int D, float eps, int device);
int g4gpu_norm_add(float *x, const float *a, const float *w, int S, int D, float eps, float scale, int device);
int g4gpu_norm2_sum(float *a, const float *b, const float *wa, const float *wb, int S, int D, float eps, int device);
int g4gpu_gelu_mul(float *g, const float *u, int S, int F, int gs, int us, int device);
int g4gpu_gelu_mul_merged(float *h, const float *gu, int S, int F, int device);
int g4gpu_softcap(float *x, int n, float cap, int device);
int g4gpu_qkv(float *q, void *qh, const float *k, const float *v, void *kc, void *vc,
              const float *qn, const float *kn, const float *cos_t, const float *sin_t,
              int S, int p0, int H, int nkv, int HD, int n_rot, int slots, float eps, int device,
              int with_kv);
int g4gpu_attn_prefill(float *out, const void *qh, const void *kc, const void *vc,
                       int S, int p0, int H, int nkv, int HD, int slots, int n_swa, int device);
int g4gpu_attn_gemm(float *out, const void *qh, const void *kc, const void *vc, int Sc, int p0, int H, int nkv,
                    int HD, int slots, int n_swa, void *scratch, size_t scratch_bytes, int device);
int g4gpu_attn_decode(float *out, const float *q, const void *kc, const void *vc, int pos,
                      int H, int nkv, int HD, int slots, int n_swa, float *scratch, size_t scratch_floats, int device);
int g4gpu_router(float *logits, const float *xr, const float *Wr, int S, int D, int E, int device);
int g4gpu_topk(int *ids, float *wts, const float *logits, const float *escale, int S, int E, int K, int device);
int g4gpu_moe_decode(float *y, const float *x, const void *Wgu, size_t gu_row_bytes, const void *Wd, size_t d_row_bytes,
                     const int *ids, const float *wts, int K, int D, int F, float *gu, float *h, int device);
int g4gpu_gather(float *xg, const float *x, const int *src, int n, int D, int device);
int g4gpu_moe_combine(float *y, const float *dn, const int *pidx, const float *wts, int S, int K, int D, int device);
void *g4gpu_tensor_view(void *base, size_t r0, int rows);
size_t g4gpu_tensor_row_bytes(void *t);
#endif

#endif
