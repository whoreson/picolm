#ifndef MODEL_INTERNAL_H
#define MODEL_INTERNAL_H

#include <math.h>

/* C99 <math.h> does not guarantee INFINITY; define it portably for old toolchains.
 * (1.0f/0.0f) produces +inf on any IEEE 754 platform without compiler builtins. */
#ifndef INFINITY
#define INFINITY (1.0f/0.0f)
#endif

/* fmaf() polyfill for platforms without C11 fused multiply-add (e.g. DJGPP) */
#ifndef PICOLM_DOS
/* Use native fmaf when available */
#endif
#ifdef PICOLM_DOS
#define fmaf(a, b, c) (((a)*(b))+(c))
#endif

/* Internal forward declarations shared between model_*.c files.
 * These are static in model.c but need cross-file visibility after the split. */

/* GGUF metadata value types */
enum {
    GGUF_META_UINT8   = 0,
    GGUF_META_INT8    = 1,
    GGUF_META_UINT16  = 2,
    GGUF_META_INT16   = 3,
    GGUF_META_UINT32  = 4,
    GGUF_META_INT32   = 5,
    GGUF_META_FLOAT32 = 6,
    GGUF_META_BOOL    = 7,
    GGUF_META_STRING  = 8,
    GGUF_META_ARRAY   = 9,
    GGUF_META_UINT64  = 10,
    GGUF_META_INT64   = 11,
    GGUF_META_FLOAT64 = 12,
};

/* --- SSM (Qwen3.5) --- */
extern void ssm_forward(model_t *m, run_state_t *s, float *x, float *residual,
                        layer_weights_t *lw, int il, int pos, void *gpu_lw);
extern void ssm_prefill_layer(model_t *m, run_state_t *s,
                              float *x_batch, float *xb_batch, float *xb2_batch,
                              float *hb_batch, float *hb2_batch,
                              layer_weights_t *lw, int l,
                              int n_tokens, int start_pos, int xb2_stride,
                              void **gpu_lw);
#ifdef PICOLM_GPU
extern int ssm_prefill_layer_gpu(model_t *m, run_state_t *s,
    float *bx, float *bxb, float *bq, float *battn_out, float *bffn_norm,
    float *bgate, float *bup, layer_weights_t *lw, int l,
    int n_tokens, int start_pos, int dev);
#endif

/* --- Attention --- */
extern void attn_core(
        float *xbh, const float *qh, int kv_h, int pos,
        const uint8_t *kcache, const uint8_t *vcache,
        int kv_type_k, int kv_type_v,
        size_t kv_row_size_k, size_t kv_row_size_v,
        size_t kv_head_stride_k, size_t kv_head_stride_v,
        int head_dim, float attn_scale, int n_swa);
extern void attention_group(int kv_head_idx, void *ctx_ptr);
extern void attention_group_ref(int kv_head_idx, void *ctx_ptr);
extern void batch_attention_layer(
        float *xb_batch, const float *q_batch,
        const uint8_t *kcache, const uint8_t *vcache,
        int n_tokens, int start_pos,
        int n_heads, int n_kv_heads, int head_dim,
        int xb_stride,
        int kv_type_k, int kv_type_v,
        size_t kv_row_size_k, size_t kv_row_size_v,
        size_t kv_head_stride_k, size_t kv_head_stride_v,
        float attn_scale, int n_swa);

/* Shared attention context struct */
typedef struct {
    int kv_h, kv_mul, n_kv_heads, head_dim, pos;
    int kv_type_k, kv_type_v;
    size_t kv_row_size_k, kv_row_size_v;
    size_t kv_head_stride_k, kv_head_stride_v;
    const uint8_t *kcache, *vcache;
    const float *q;
    float *xb;
    int kv_hadamard_k, kv_hadamard_v;
    int kv_hadamard_size;
    float attn_scale;
    /* Sliding-window attention: 0 = full causal attention (default for
     * every non-SWA layer/model); >0 = only the last n_swa cache
     * positions (relative to `pos`) are attended to. See model.h's
     * n_swa_layer[] for how this is resolved per layer/model. */
    int n_swa;
} attn_group_ctx_t;

/* Decode attention over all KV heads of one layer (blocked softmax, split-KV
 * across threads when n_threads > n_kv_heads). */
extern void attention_decode(attn_group_ctx_t *ctx);

/* Prefill attention context */
typedef struct {
    int n_heads, n_kv_heads, kv_mul, head_dim, start_pos;
    int kv_type_k, kv_type_v;
    size_t kv_row_size_k, kv_row_size_v;
    size_t kv_head_stride_k, kv_head_stride_v;
    const uint8_t *kcache, *vcache;
    const float *q_batch;
    float *xb_batch;
    int xb_stride;
    int kv_hadamard_k, kv_hadamard_v;
    int kv_hadamard_size;
    float attn_scale;
    int n_swa;   /* see attn_group_ctx_t.n_swa */
} prefill_attn_ctx_t;

/* --- MoE --- */
extern void moe_route_token(const model_config_t *c, const layer_weights_t *lw, float *logits,
                            int *ids, float *weights, int use_softmax_fn);
extern void moe_forward_experts(model_t *m, run_state_t *s, const float *x, float *out,
                                const layer_weights_t *lw, const int *ids, const float *w, int n);
extern void moe_forward(model_t *m, run_state_t *s, const float *x, float *residual,
                        const layer_weights_t *lw);
extern void moe_forward_routed(model_t *m, run_state_t *s, const float *x, const float *logits,
                               float *out, const layer_weights_t *lw);
extern void moe_forward_batch(model_t *m, run_state_t *s,
                              const float *x_batch, float *residual_batch,
                              int n_tokens, const layer_weights_t *lw);

/* --- GLM-5 helpers reused by DeepSeek V3 ---
 * glm5_moe_ffn() is exactly the DeepSeek sigmoid-routed MoE: exp_probs_b bias
 * used for SELECTION only, weights taken from the raw sigmoid probabilities,
 * renormalised, scaled by expert_weights_scale, then the shared expert added
 * with no gate. Implemented in model_glm5.c. */
extern void glm5_moe_ffn(const model_t *m, const glm5_layer_weights_t *gw,
                         const layer_weights_t *lw, run_state_t *s,
                         const float *cur, float *out, int layer_idx);
/* Batched-prefill variant: identical routing semantics, but sorts tokens by
 * selected expert so each expert's weights are streamed once instead of once
 * per selecting token. cur_b/out_b are [n_tokens][n_embd]. */
extern void glm5_moe_ffn_batch(const model_t *m, const glm5_layer_weights_t *gw,
                               const layer_weights_t *lw, run_state_t *s,
                               const float *cur_b, float *out_b, int n_tokens,
                               int layer_idx);
extern void glm5_moe_shared_expert(const model_t *m, const layer_weights_t *lw,
                                   run_state_t *s, const float *cur, float *out,
                                   int SFF);

/* --- Benchmark ---
 * Every forward-pass function that iterates over layers MUST wrap the
 * per-layer body with BENCH_LAYER_START() / BENCH_LAYER_END().
 *
 * Omitting these means --benchmark mode will produce NO per-layer output
 * (no Prefill/Gen lines, no ETA, no throughput stats) for that architecture.
 *
 * When adding a new model_forward_* variant, always check:
 * 1. BENCH_LAYER_START() at the top of the layer loop
 * 2. BENCH_LAYER_END(l, is_prefill) at the bottom of the layer loop
 * 3. For prefill fallbacks that call model_forward() per-token,
 *    set g_is_prefill=1 around the loop (see model_core.c gemma3n fallback). */
extern void bench_emit(int l, int is_prefill, double elapsed_ms, long minflt, long majflt);
extern int g_is_prefill;
double get_time_ms(void);
/* PPC big-endian: swap_f16_block for GGUF tensor endianness correction */
#if defined(__APPLE__) && defined(__ppc__)
extern void swap_f16_block(uint16_t *dst, size_t n);
#endif
#if defined(_WIN32) || defined(PICOLM_DOS)
#define BENCH_LAYER_START() double _bench_t0 = get_time_ms()
#define BENCH_LAYER_END(_l, _pref) bench_emit(_l, _pref, get_time_ms() - (_bench_t0), 0, 0)
#else
/* Mac OS X Tiger: resource.h needs sys/types.h (rlim_t, fixpt_t) and sys/time.h (struct timeval) */
#include <sys/types.h>
#if defined(__APPLE__)
#include <sys/time.h>
#endif
#include <sys/resource.h>
#define BENCH_LAYER_START() double _bench_t0 = get_time_ms(); struct rusage _bench_ru0; getrusage(RUSAGE_SELF, &_bench_ru0)
#define BENCH_LAYER_END(_l, _pref) do { struct rusage _bench_ru1; getrusage(RUSAGE_SELF, &_bench_ru1); \
    bench_emit(_l, _pref, get_time_ms() - (_bench_t0), \
        (long)_bench_ru1.ru_minflt - (long)_bench_ru0.ru_minflt, \
        (long)_bench_ru1.ru_majflt - (long)_bench_ru0.ru_majflt); } while(0)
#endif

/* --- Gemma-3n --- */
float *model_forward_gemma3n(model_t *m, int token, int pos);
float *model_forward_falconh1(model_t *m, int token, int pos);
float *model_forward_muse_glimmer(model_t *m, int token, int pos);
float *model_forward_prefill_falconh1(model_t *m, const int *tokens,
                                      int n_tokens, int start_pos,
                                      volatile int *interrupt);
float *model_forward_prefill_muse_glimmer(model_t *m, const int *tokens,
                                          int n_tokens, int start_pos,
                                          volatile int *interrupt);
extern void gemma3n_router(float *out, float *inp, int n_embd, int n_altup,
                           const float *norm_w, const float *router_w_f32,
                           float rms_norm_eps, float *tmp_buf);

/* --- KV Cache --- */

/* --- GGUF Loader --- */
typedef struct { const uint8_t *data; size_t pos; size_t size; } reader_t;
extern int parse_gguf(model_t *m, int max_seq_len);
extern int mmap_file(model_t *m, const char *path);
extern void munmap_one_file(split_mmap_t *s);
extern const char *gguf_type_name(uint32_t type);
extern void prepare_mmap(const void *addr, size_t size);
extern void _do_prefault(const void *addr, size_t size);

/* --- Swap helper (PPC big-endian) --- */
#if defined(__APPLE__) && defined(__ppc__) && defined(__ALTIVEC__)
extern void swap_f16_block(uint16_t *dst, size_t n);
#endif

/* ---- Qwen3.5 vision head mapping helpers ---- */
static inline int qwen35_vhead_gguf(int h, int n_vpk, int n_k) {
    int k = h / n_vpk;
    int v = h % n_vpk;
    return v * n_k + k;
}
static inline int qwen35_vhead_natural(int g, int n_vpk, int n_k) {
    int v = g / n_k;
    int k = g % n_k;
    return k * n_vpk + v;
}

/* ---- AVX2 horizontal reduction (needed by SSM) ---- */
#if defined(PICOLM_AVX2) || defined(PICOLM_AVX)
#include <immintrin.h>
static inline float hreduce256_ps(__m256 a) {
    /* Sum all 8 lanes.
     *
     * _mm_movehl_ps(dst, src) returns {dst[2], dst[3], src[2], src[3]} --
     * it writes lanes 2..3 and only *reads* lanes 2..3 of `src`. The previous
     * form `t3 = _mm_add_ss(t3, _mm_movehl_ps(t3, t3))` therefore added
     * t3[0] to itself and left t3[0..1] as {2*t3[0], t3[1]}, so the following
     * _mm_shuffle_ps(t3, t3, 0x1) + add re-added t3[0] once more. The result
     * was 2*lane0 + lane1 + lane2 (the high 128-bit lane is already folded
     * in by t1), i.e. lanes 3 and 7 were dropped and lane 0 counted twice --
     * 0.75x of the true sum for uniform data, and up to ~2x for payload in
     * lane 0. Every SSM kernel that reduces an __m256 through this helper
     * (ssm_kernel_interaction / _veff / _sq / _output_cross / _state_update)
     * was silently computing wrong dot products.
     *
     * Correct order: fold the two halves, then add the high and low pairs of
     * the resulting 128-bit lane onto lane 0. */
    __m256 t1 = _mm256_permute2f128_ps(a, a, 1);   /* swap 128-bit halves */
    __m256 t2 = _mm256_add_ps(a, t1);              /* lane i += lane i+4 */
    __m128 t3 = _mm256_castps256_ps128(t2);        /* {l0, l1, l2, l3} */
    t3 = _mm_add_ps(t3, _mm_movehl_ps(t3, t3));    /* lane0 += lane2, lane1 += lane3 */
    t3 = _mm_add_ss(t3, _mm_shuffle_ps(t3, t3, 0x55)); /* lane0 += lane1 */
    return _mm_cvtss_f32(t3);
}
#endif

/* ---- Determinism of GEMM reductions ------------------------------------
 *
 * TODO(prefill-decode-equivalence): PicoLM's output depends on the prefill
 * batch size. Same tokens, same weights, same code -- prefilling 10 tokens in
 * one call and prefilling 5 then 5 (or 9 then 1) differ by ~4e-2 relative in
 * the residual stream by layer 55, and by enough to reorder near-tie logits.
 * ik_llama is bit-identical across the same split (relerr 0.0), so this is a
 * real divergence, not a numerics floor.
 *
 * Attribution measured so far (Qwen3.6-27B, 10-token prefix):
 *   - Q projection output after QK-norm differs by 1.35e-07 relative between
 *     the two batch sizes, which is exactly fp32 epsilon (1.19e-07). The
 *     remaining batch dependence is GEMM accumulation order: the per-thread
 *     column split in matmul_batch (nth = pool_total_threads) and the
 *     n_batch-dependent loop structure inside the Q8_0_R8 / Q8_K_R8 kernels
 *     both change the summation tree with ncols.
 *   - batch_attention_layer itself is NOT the cause: called with identical
 *     inputs at n_tokens=10 vs 5 it is bit-identical (max abs diff 0.0).
 *
 * This matters because an agentic session re-prefills a growing context and
 * then decodes: every re-prefill lands on a different rounding of the same
 * prefix, so the model can drift between turns on identical input. Chunked
 * prefill (prompt split across several model_forward_prefill calls) has the
 * same effect.
 *
 * The fix, if it is worth doing, is a batch-invariant GEMM: a fixed
 * accumulation order independent of ncols (e.g. always reduce k in a fixed
 * chunk sequence per output element, splitting work by OUTPUT rows rather than
 * by batch columns, or a deterministic tree reduce). Not attempted here
 * because it is a performance-sensitive hot path and the effect is ~eps per
 * GEMM; measure the residual-stream impact per layer before and after.
 *
 * Reproduce: dump logits for `-p "<10 tokens>" -n 0` vs the same prompt split
 * across two PICOLM_DUMP_H runs, or compare PICOLM_H_DUMP at n=10 vs two
 * n=5 calls. See notes/picolm/qwen36_divergence_findings.md "Batch-size
 * sensitivity". */
/* ---- aligned_alloc polyfill for C99 / old macOS PPC / FreeBSD 8.4 ---- */
/* Android (API 28+) and modern glibc provide aligned_alloc natively. */
#if !defined(__ANDROID__) && (!defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L || defined(__FreeBSD__))
/* valloc returns page-aligned memory (4096), which satisfies any alignment
 * up to a page. All current callers ask for 64-byte alignment.
 * valloc'd memory is free()-able like any other malloc'd memory. */
#define aligned_alloc(a, s) valloc((s) + (a) - 1)
#endif

/* ---- SenseNova-Loop mHC router/merge primitives (model_sensenova.c) ----
 * Shared by the decode path (mhc_route, fused GEMM+finish) and the batched
 * prefill (raw logits from matmul_batch, then mhc_route_finish per token).
 * mhc_route_finish: raw8[k] = dot(W_row_k, [a;b]) WITHOUT rms/bias; applies
 * the joint RMS scale, bias, sigmoid gates, 20-iteration sinkhorn and forms
 * branch = pre0*a + pre1*b. gates[0..6) = {post0, post1, m00, m01, m10, m11}.
 * mhc_merge_rows: a' = m00*a + m01*b + post0*y; b' = m10*a + m11*b + post1*y
 * (a_out may alias a, b_out may alias b, y must not alias either). */
void mhc_route_finish(float *out_branch, float *gates,
                      const float *a, const float *b, const float *raw8,
                      const float *bias, int d);
void mhc_merge_rows(float *a_out, float *b_out,
                    const float *a, const float *b, const float *y,
                    const float *gates, int d);
/* One SenseNova layer body (plain or mHC route/merge), decode semantics.
 * Also used by the batched prefill's PICOLM_MHC_TOKENWISE=1 A/B fallback. */
void sensenova_layer(model_t *m, run_state_t *s, int l, int pos, int *streams_active);
float *model_forward_sensenova(model_t *m, int token, int pos);

/* --- Amazon Ergo --- */
float *model_forward_ergo(model_t *m, int token, int pos);
float *model_forward_prefill_ergo(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt);
/* DeepSeek V4.1-Flash */
float *model_forward_dsv41(const model_t *m, int token, int pos, run_state_t *s, float *logits_out);
/* Floats the DSV4.1 per-forward scratch arena must hold. Defined (with the
 * matching pointer-walk) in model_deepseek41.c; allocate_run_state() must use
 * this and nothing else, so the carve and the walk cannot drift apart. */
size_t dsv41_scratch_size(const model_config_t *c);
/* Persistent DSV4.1 caches (compressed KV rows and the compressor rings),
 * in floats, plus the per-layer geometry they are derived from. Defined in
 * model_dsv41_state.c together with the checkpoint code, because the same
 * functions decide both what allocate_run_state() carves and what a
 * checkpoint has to carry. */
int    dsv41_comp_row_wide(const model_config_t *c, int il);
int    dsv41_comp_cap     (const model_config_t *c, int il);
size_t dsv41_comp_floats  (const model_config_t *c);
size_t dsv41_state_floats (const model_config_t *c);
size_t dsv41_raw_floats   (const model_config_t *c);
size_t dsv41_engram_floats(const model_config_t *c);
/* Bind the persistent caches at `base`; returns the floats consumed. */
size_t dsv41_cache_bind(const model_config_t *c, run_state_t *s, float *base);

/* ---- DSV4.1 recurrent (per-sequence) state ---------------------------------
 *
 * V4.1 is a HYBRID: every attention layer reads a sliding-window ring of raw
 * keys PLUS the rows of a compressor that pools every `ratio` tokens. That
 * compressor is a true recurrence, so unlike plain/MLA KV its contents are NOT
 * positional and must be checkpointed before a rewind:
 *
 *   - dsv41_comp_state_kv/_score are a ring indexed by `pos % ratio`. It
 *     accumulates one block over `ratio` forward calls and is only pooled when
 *     the block completes, so after a rewind into the middle of a block it
 *     still holds rows built from the tokens that were discarded -- and the
 *     next token appended to that block pools against them.
 *   - dsv41_kv_raw is the sliding-window key ring, indexed `pos % n_swa`. A
 *     slot is overwritten every n_swa positions, so after any rewind it can
 *     hold a key from a position past the rewind point -- and the window
 *     [pos-n_swa+1, pos] reads that slot. Concretely with n_swa=128: rewind
 *     from 200 to 7, the window is 0..7, and slot 3 holds position 195.
 *     (10 MB for V4.1: 40 layers x 128 x 512.) It is fully positional in
 *     VALUE but not in TIME, which is the distinction that matters here.
 *   - dsv41_hist is the Engram n-gram ring, indexed by `pos % DSV41_HIST_LEN`
 *     (64), i.e. SHORTER than the KV window (128): a rewind of >64 tokens
 *     leaves discarded tokens visible to the next n-gram hash.
 *   - dsv41_comp_csa/_hca rows are only *read* for index < (pos+1)/ratio, but
 *     the row AT the rewind point is rebuilt from the ring, so restoring the
 *     ring is what makes it correct. The stores themselves are deliberately
 *     not copied: they are O(ctx * layers) (40 MB at ctx 8192) and every row
 *     that can be observed is recomputed before it is read.
 *
 * /kv/ds4/ds4.c:17344 states the same requirement for the GPU engine:
 * "The small state tensors are compressor frontiers for the next compressed
 * row, so they must be snapshotted with the row counters whenever a checkpoint
 * is saved or partially rewound." llama.cpp keeps a whole
 * llama_dsv4_comp_state object per compressor (CSA, HCA and LID) for the same
 * reason (src/llama-kv-cache-dsv4.{h,cpp}).
 *
 * The payload is POSITION-INDEPENDENT (the ring sizes depend only on the model
 * geometry, not on how far the sequence has got), matching the
 * model_recurrent_state_* contract in model.h. ~10 MB for V4.1, dominated by
 * the raw key ring. */
size_t dsv41_recurrent_size   (const model_t *m);
size_t dsv41_recurrent_save   (const model_t *m, uint8_t *buf, size_t buf_size);
size_t dsv41_recurrent_restore(model_t *m, const uint8_t *buf, size_t buf_size);
void   dsv41_recurrent_reset  (model_t *m);
/* Batched-prefill arena (separate from the decode scratch arena). Sized for
 * dsv41_pf_max_tokens() tokens; dsv41_pf_floats() is the only sizer. */
int    dsv41_pf_max_tokens(void);
size_t dsv41_pf_floats(const model_config_t *c, int nt);
float *model_forward_prefill_dsv41(const model_t *m, const int *tokens, int n_tok, int start_pos, float *logits_out, run_state_t *s);
/* Print the accumulated DeepSeek V4.1 per-token phase table and reset it.
 * Does nothing unless PICOLM_DSV41_PROF is set, so it is safe to call from any
 * architecture's exit path. */
void dsv41_dec_prof_dump(void);

#endif /* MODEL_INTERNAL_H */
