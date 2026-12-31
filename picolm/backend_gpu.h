#ifndef PICOLM_BACKEND_GPU_H
#define PICOLM_BACKEND_GPU_H

#include <stddef.h>
#include <stdint.h>

#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

#define PICOLM_GPU_MAX_DEVICES 16

/* Opaque, persistent device copy of one resident quantized tensor. */
typedef struct picolm_gpu_tensor picolm_gpu_tensor_t;

/* Initialize GPU backend. `devices` is an array of GPU ordinals, `count` is the
 * number of devices. Returns 1 on success, 0 on failure (no GPU available,
 * init error, etc.). */
int picolm_gpu_init(const int *devices, int count);

/* Shutdown and free all GPU resources. */
void picolm_gpu_shutdown(void);

/* Number of initialized GPU devices. */
int picolm_gpu_device_count(void);

/* Get the GPU ordinal at index. Returns -1 on invalid index. */
int picolm_gpu_device_at(int index);

/* Returns 1 if push descriptors are available, 0 otherwise. */
int picolm_gpu_has_push_descriptors(void);

/* Memory info for a device. Returns 1 on success. */
int picolm_gpu_mem_info(int device, size_t *free_bytes, size_t *total_bytes);

/* Upload a quantized weight tensor to device memory.
 * `weights` points to GGUF-format quantized data (block_q4_0, block_q8_0, etc.)
 * `fmt` is a GGUF_TYPE enum value
 * `I` is the input dimension (column count)
 * `O` is the output dimension (row count, i.e. number of rows)
 * `device` is the GPU ordinal
 * On first call for a given slot, allocates device memory and uploads.
 * Subsequent calls with same params are no-ops (idempotent).
 * Returns 1 on success. */
int picolm_gpu_tensor_upload(void **tensor,
                              const void *weights,
                              gguf_type_t qtype, int I, int O, int device);

/* Layer weight stash (GLM-5 -ngl streaming): while a stash is bound,
 * picolm_gpu_tensor_upload() carves its device memory out of the given buffer
 * instead of gpuMalloc()ing each tensor. The returned tensors are views into
 * the stash (tracked = 0) and must be released with picolm_gpu_stash_view_free()
 * (only the struct is freed; picolm_gpu_tensor_free() would gpuFree() the stash
 * pointer). Carve out is sequential with 256-byte alignment; overflow is
 * reported by picolm_gpu_stash_overflowed(). */
void   picolm_gpu_stash_begin(void *base, size_t bytes, int device);
void   picolm_gpu_stash_end(void);
size_t picolm_gpu_stash_used(void);
int    picolm_gpu_stash_overflowed(void);
void   picolm_gpu_stash_view_free(picolm_gpu_tensor_t *t);

/* Matrix multiply on GPU: y[S*O] = x[S*I] @ W[O,I]^T
 * Weights are already resident on device via tensor_upload.
 * Activations x are transferred H2D, result y D2H.
 * Returns 1 on success. */
int picolm_gpu_matmul(picolm_gpu_tensor_t *t,
                       float *y, const float *x, int S, int device);

/* Device-native variant: x/y are already device pointers (Phase 2
 * pipeline buffers), no H2D/D2H, no internal sync. Caller must call
 * gpuDeviceSynchronize() once at the end of the whole forward pass
 * before reading anything back via D2H. Must not alias the scratch
 * buffers picolm_gpu_matmul() itself uses internally. Returns 1 on
 * success. */
int picolm_gpu_matmul_dev(picolm_gpu_tensor_t *t,
                           float *y_dev, const float *x_dev, int S, int device, int y_stride, int x_stride);
/* Debug-only: names the layer running right now, so PICOLM_GEMV_DBG lines can
 * be attributed. Not used by any dispatch decision. */
void picolm_gpu_set_dbg_layer(int l);

/* PICOLM_GPU_PROF: named timing slots for the GPU pipeline. Every launch in the
 * _dev pipeline goes on one stream with no internal sync, so a start/end event
 * pair around a class of launches attributes time with no synchronisation. The
 * report is printed at exit. No-ops when the env var is unset. */
int  picolm_gpu_prof_slot(const char *name);
void picolm_gpu_prof_begin(int device);
void picolm_gpu_prof_end(int slot);
int picolm_gpu_matmul_dev_strided(picolm_gpu_tensor_t *t, float *y_dev,
                                   const float *x_dev, int S, int device, int x_stride, int y_stride);
/* Output projection on GPU (S=1, Q8_0 weights).
 * Input/output are device pointers. Returns 1 on success. */
int picolm_gpu_matmul_logits(picolm_gpu_tensor_t *t, float *logits_dev,
                              const float *x_dev, int device);

/* Fused QKV matmul: quantize activation once, run Q+K+V IMMA matmuls.
 * bq = tq @ x_dev, bk = tk @ x_dev, bv = tv @ x_dev
 * All three tensors must share the same device and input dimension I.
 * Returns 1 on success, 0 on failure (falls back to caller using 3x matmul_dev). */
int picolm_gpu_matmul_dev_qkv(picolm_gpu_tensor_t *tq, picolm_gpu_tensor_t *tk, picolm_gpu_tensor_t *tv,
                               float *bq, float *bk, float *bv,
                               const float *x_dev, int S, int device,
                               int y_stride_q, int y_stride_kv, int x_stride);

/* Fused gate+up matmul: quantize activation once, run gate+up IMMA matmuls.
 * bgate = tg @ x_dev, bup = tu @ x_dev
 * Returns 1 on success, 0 on failure. */
int picolm_gpu_matmul_dev_gu(picolm_gpu_tensor_t *tg, picolm_gpu_tensor_t *tu,
                              float *bgate, float *bup,
                              const float *x_dev, int S, int device,
                              int y_stride, int x_stride);
/* gate = silu(gate) * up; y = t * gate. One fused silu+quantise launch plus the
 * GEMV at S == 1 for Q8_0 / Q2_K..Q6_K, else silu_mul_dev + matmul_dev. CUDA/HIP. */
int picolm_gpu_matmul_dev_swiglu(picolm_gpu_tensor_t *t, float *y_dev, float *gate_dev, const float *up_dev,
                                 int S, int device);

/* Fused expert-style MLP: y = down(silu(gate(x)) * up(x))
 * All three tensors must be resident on the same device.
 * Activations cross PCIe once in each direction.
 * Returns 1 on success. */
int picolm_gpu_expert_mlp(picolm_gpu_tensor_t *gate,
                           picolm_gpu_tensor_t *up,
                           picolm_gpu_tensor_t *down,
                           float *y, const float *x, int S);

/* W4A16 Tensor Core path: int4 weights + FP16 activations, FP32 accumulator.
 * Only works with GGUF_TYPE_Q4_0 weights and sm_70+/gfx9+ hardware.
 * gate and up share input x, down takes silu(gate)*up.
 * Returns 1 on success, 0 if unsupported. */
int picolm_gpu_w4a16_mlp(picolm_gpu_tensor_t *gate,
                          picolm_gpu_tensor_t *up,
                          picolm_gpu_tensor_t *down,
                          float *y, const float *x, int S);

/* General-purpose WMMA matmul: any Q4_0 tensor, batched over S rows.
 * Requirements: qtype==Q4_0, O%64==0, S%16==0, I%32==0.
 * Returns 1 on success, 0 if unsupported (fall back to quant_matmul). */
int picolm_gpu_w4a16_matmul(picolm_gpu_tensor_t *t,
                             float *y, const float *x, int S, int device);

/* SSM recurrence kernel: processes n_v_heads independently on GPU.
 * Each head does: decay state, compute sk=state*k, d=(v-sk)*beta,
 * state += k*d (outer product), output = state*q.
 * Layouts:
 *   state: [n_v_heads][d_state][d_state], row-major (float)
 *   q_conv: [n_k_heads][d_state] (k_head = h/repeat)
 *   k_conv: [n_k_heads][d_state]
 *   v_conv: [n_v_heads][head_v_dim] where head_v_dim == d_state
 *   gate_exp: [n_v_heads] (float decay factors)
 *   beta: [n_v_heads] (float per-head beta)
 *   ssm_output: [d_state][n_v_heads] (dim-major)
 * Returns 1 on success. */
/* SSM batched vec_dot: n_v_heads independent vec_dot calls on GPU.
 * All pointers are host-side. head_map maps sequential h -> GGUF head index
 * (NULL for identity). Returns 1 on success. */
int picolm_gpu_ssm_vecdot(float *out,
                           const float *x,
                           const void *weights,
                           gguf_type_t qtype,
                           int dim, int n_v_heads,
                           int row_bytes,
                           const int *head_map,
                           int device);

/* Batched-over-tokens version of the above: one weight/head_map upload
 * and one x upload for the whole n_tokens batch, instead of once per
 * token. out is [n_tokens][n_v_heads], x is [n_tokens][dim]. */
int picolm_gpu_ssm_vecdot_batch(float *out,
                                 const float *x,
                                 const void *weights,
                                 gguf_type_t qtype,
                                 int dim, int n_v_heads, int n_tokens,
                                 int row_bytes,
                                 const int *head_map,
                                 int device);

/* Fully device-native: weights_dev/head_map_dev uploaded once at model
 * load (not re-uploaded per call like picolm_gpu_ssm_vecdot() above).
 * x_dev/out_dev are pipeline buffers. No malloc, no H2D/D2H, no sync. */
int picolm_gpu_ssm_vecdot_dev(float *out_dev,
                               const float *x_dev,
                               const void *weights_dev,
                               gguf_type_t qtype,
                               int dim, int n_v_heads,
                               int row_bytes,
                               const int *head_map_dev,
                               int device);

/* SSM gate/beta activation (Finding 6), device-native: alpha[h] =
 * alpha_raw[h] + ssm_dt_w[h] (bias), gate_exp[h] =
 * exp(softplus(alpha[h]) * ssm_a_w[h]) (0 if underflow), beta_out[h] =
 * sigmoid(beta_raw[h]) (no bias). All pointers device-resident, no
 * H2D/D2H, no sync. */
int picolm_gpu_ssm_gate_beta_dev(float *gate_exp_out_dev, float *beta_out_dev,
                                  const float *alpha_in_dev, const float *beta_raw_in_dev,
                                  const float *ssm_a_w_dev, const float *ssm_dt_w_dev,
                                  int n_v_heads, int device);

/* SSM L2 normalization (Q/K per k_head), device-native, in-place.
 * eps must match the CPU reference (1e-12). extra_scale: pass
 * 1/sqrtf(d_state) for Q, 1.0f for K -- fuses the CPU reference's
 * separate Q-scale pass into the norm itself. Returns 1 on success. */
int picolm_gpu_ssm_l2norm_dev(float *x_dev, int head_dim, int n_heads,
                               float eps, float extra_scale, int device);

/* Host-facing, batched-over-tokens version of the above: one H2D/D2H
 * round trip for the whole n_tokens batch. token_stride is the element
 * stride between consecutive tokens' head groups in x_host -- pass
 * n_heads*head_dim for a tightly-packed buffer, or something larger
 * (e.g. conv_dim) if the head group operated on (Q or K) is embedded
 * inside a bigger per-token block alongside other data. In place. */
int picolm_gpu_ssm_l2norm_batch(float *x_host, int head_dim, int n_heads,
                                 int n_tokens, int token_stride,
                                 float eps, float extra_scale,
                                 int device);

/* Generic per-head gather for the GGUF v-head remap: dst[h] =
 * src[head_map[h]]. Used for both the xb2 (z-gate) remap and the
 * v_conv remap (same head_map, head_dim=head_v_dim, n_heads=n_v_heads
 * in both cases). dst and src must not alias. Returns 1 on success. */
int picolm_gpu_ssm_head_permute_dev(float *dst_dev, const float *src_dev,
                                     const int *head_map_dev,
                                     int head_dim, int n_heads, int device);

int picolm_gpu_ssm_recurrence(float *state,
                               const float *q_conv,
                               const float *k_conv,
                               const float *v_conv,
                               const float *gate_exp,
                               const float *beta,
                               float *ssm_output,
                               int n_v_heads, int d_state, int head_v_dim,
                               int repeat, int device);

/* Device-native SSM recurrence: persistent state on device, no per-call
 * state H2D/D2H. q/k/v/gate_exp/beta still host-side per call.
 * ssm_state_dev must be allocated by picolm_gpu_alloc_device. */
int picolm_gpu_ssm_recurrence_dev(void *ssm_state_dev,
                                   const float *q_conv,
                                   const float *k_conv,
                                   const float *v_conv,
                               const float *gate_exp,
                               const float *beta,
                               float *ssm_output,
                               int n_v_heads, int d_state, int head_v_dim,
                               int repeat, int device);

/* Fully device-native SSM recurrence: q_conv/k_conv/v_conv/gate_exp/beta/
 * ssm_output are ALL device-resident pipeline buffers (unlike
 * picolm_gpu_ssm_recurrence_dev above, which still uploads/downloads
 * those per call -- only state is device-resident there). No malloc, no
 * H2D/D2H, no sync at all. Use this one in model_forward_gpu's SSM
 * layer branch; use the _dev variant above only from the CPU-orchestrated
 * ssm_forward() path where q/k/v are computed on the host. */
int picolm_gpu_ssm_recurrence_pipeline_dev(void *ssm_state_dev,
                                            const float *q_conv_dev,
                                            const float *k_conv_dev,
                                            const float *v_conv_dev,
                                            const float *gate_exp_dev,
                                            const float *beta_dev,
                                            float *ssm_output_dev,
                                            int n_v_heads, int d_state, int head_v_dim,
                                            int repeat, int device);

/* SSM causal conv1d + state shift, fused, device-native (all pointers
 * device-resident, no H2D/D2H, no internal sync). conv_state is
 * persistent per-layer device state, updated in place. Genuinely new --
 * no GPU conv1d existed before this session. Returns 1 on success. */
int picolm_gpu_ssm_conv1d_dev(float *conv_output_dev, float *conv_state_dev,
                               const float *new_input_dev, const float *conv1d_w_dev,
                               int conv_dim, int d_conv, int device);

/* Host-facing, batched-over-tokens version of the above: one H2D/D2H
 * round trip for the whole n_tokens batch. conv_state_host is the
 * SAME host buffer ssm_prefill_layer/ssm_forward already use as their
 * source of truth (s->ssm_conv_state[l]) -- this does not touch the
 * separate persistent gw->ssm_conv_state_dev[il] device buffer that
 * only ssm_forward_gpu() (currently disabled) reads/writes. Returns 0
 * (safe to fall back to CPU, nothing mutated yet) if d_conv exceeds
 * PICOLM_SSM_CONV_MAX_D_CONV (16) -- see backend_gpu.cu. */
int picolm_gpu_ssm_conv1d_batch(float *conv_output_host,
                                 float *conv_state_host,
                                 const float *new_input_host,
                                 const float *conv1d_w_host,
                                 int conv_dim, int d_conv, int n_tokens, int device);

/* SSM gated normalization, device-native (Finding 5): per-head RMSNorm
 * of dim-major ssm_output, gated by silu(head-major xb2), with the
 * GGUF v-head remap optionally fused into the output write (pass
 * head_map_dev = NULL for identity / no remap). All pointers device-
 * resident, no H2D/D2H, no sync. Returns 1 on success. */
int picolm_gpu_ssm_gated_norm_dev(float *final_output_dev,
                                   const float *ssm_output_dev,
                                   const float *xb2_dev,
                                   const float *norm_w_dev,
                                   const int *head_map_dev,
                                   int head_v_dim, int n_v_heads, float eps,
                                   int device);

/* SSM gated normalization, host-side wrapper (non-pipelined).
 * Takes CPU pointers, does its own H2D/D2H/sync. For use from
 * ssm_forward() when the pipeline is not active. */
int picolm_gpu_ssm_gated_norm(float *final_output,
                               const float *ssm_output,
                               const float *xb2,
                               const float *norm_w,
                               const int *head_map,
                               int head_v_dim, int n_v_heads, float eps,
                               int device);

/* Batched-over-tokens version of the above: one H2D/D2H round trip for
 * the whole n_tokens batch. Layouts match the per-token version with
 * an added leading token dimension. */
int picolm_gpu_ssm_gated_norm_batch(float *final_output,
                                     const float *ssm_output,
                                     const float *xb2,
                                     const float *norm_w,
                                     const int *head_map,
                                     int head_v_dim, int n_v_heads, int n_tokens, float eps,
                                     int device);

/* Prefill-specific gated norm: NOT the same layout as
 * picolm_gpu_ssm_gated_norm(_batch) above -- see the long comment above
 * picolm_gpu_ssm_prefill_gated_norm_kernel in backend_gpu.cu. ssm_out
 * and z are both head-major [n_tokens][n_v_heads][head_v_dim], no
 * head_map remap is applied (that happens later, only in
 * ssm_prefill_layer's do_remap output-projection branch). In-place on
 * ssm_out_host. */
int picolm_gpu_ssm_prefill_gated_norm(float *ssm_out_host,
                                       const float *z_host,
                                       const float *norm_w_host,
                                       int head_v_dim, int n_v_heads, int n_tokens, float eps,
                                       int device);

/* Chunked DeltaNet SSM recurrence -- GPU port of ssm_chunked_recurrence()
 * (model.c), for prefill. VALIDATED. Enabled by default for CUDA builds
 * via -DPICOLM_SSM_CHUNKED_GPU_VALIDATED in the Makefile. On HIP builds
 * the macro is not defined so this returns 0 and the caller falls back
 * to the CPU path. state_host is [n_v_heads][d_state][d_state] in/out;
 * xb2_batch_host is [n_tokens][value_dim] head-major out.
 * Requires d_state == head_v_dim (checked internally; returns 0 if it
 * doesn't hold). */
int picolm_gpu_ssm_chunked_recurrence(const float *conv_batch_host,
                                       const float *alpha_batch_host,
                                       const float *beta_batch_host,
                                       float *state_host,
                                       float *xb2_batch_host,
                                       int n_tokens, int value_dim,
                                       int d_state, int n_k_heads, int n_v_heads,
                                       int head_v_dim, int repeat,
                                       int conv_dim, int cs, int device);

/* Device-native batched wrappers (no H2D/D2H, no malloc, no sync) */
int picolm_gpu_ssm_conv1d_batch_dev(float *out, float *state, const float *inp,
                                     const float *w, int conv_dim, int d_conv,
                                     int n_tokens, int device, int stride);
int picolm_gpu_ssm_l2norm_batch_dev(float *x, int head_dim, int n_heads,
                                     int n_tokens, int token_stride,
                                     float eps, float extra_scale, int device);
int picolm_gpu_ssm_vecdot_batch_dev(float *out, const float *x,
                                     const void *weights, gguf_type_t qtype,
                                     int dim, int n_v_heads, int n_tokens,
                                     int row_bytes, const int *head_map,
                                     int device, int in_stride, int out_stride);
int picolm_gpu_ssm_prefill_gated_norm_dev(float *ssm_out, const float *z,
                                           const float *norm_w,
                                           int head_v_dim, int n_v_heads,
                                           int n_tokens, float eps, int so_stride, int z_stride, int device);
int picolm_gpu_ssm_head_permute_batch_dev(float *dst, const float *src,
                                           const int *head_map,
                                           int head_dim, int n_heads,
                                           int n_tokens, int src_stride,
                                           int dst_stride, int device);
int picolm_gpu_ssm_gate_beta_batch_dev(float *gate_exp_out, float *beta_out,
                                        const float *alpha_in, const float *beta_in,
                                        const float *dt_w, const float *a_w,
                                        int n_v_heads, int n_tokens, int device, int stride);
int picolm_gpu_ssm_chunked_recurrence_dev(const float *conv, const float *alpha,
                                           const float *beta, float *state,
                                           float *xb2, int n_tokens,
                                           int value_dim, int xb2_stride,
                                           int d_state, int n_k_heads, int n_v_heads,
                                           int head_v_dim, int repeat,
                                           int conv_dim, int cs, int device);
int picolm_gpu_expert_mlp_dev(picolm_gpu_tensor_t *gate, picolm_gpu_tensor_t *up,
                               picolm_gpu_tensor_t *down,
                               float *y_dev, const float *x_dev, int S, int x_stride, int y_stride, int device);

/* Generic device memory allocation. Returns NULL on failure. */


void *picolm_gpu_alloc_device(size_t bytes, int device);
/* Release a pointer from picolm_gpu_alloc_device(). Safe on NULL. */
void picolm_gpu_free_device(void *p);
/* Device memory set to value (zero-fill). Returns 1 on success. */
int picolm_gpu_device_memset(void *dev_ptr, int value, size_t bytes, int device);
/* Upload a host int32 array to device. Returns device pointer or NULL. */
void *picolm_gpu_upload_int(const int *host, size_t n, int device);

/* ================================================================
 * Phase 1: GPU-resident KV cache + attention kernels
 * ================================================================ */

/* Allocate device KV cache. Called once at model_load.
 * kv_k_bytes / kv_v_bytes are the total bytes needed for each cache,
 * matching the CPU allocation: kv_layers * max_seq_len * n_kv_heads * kv_head_stride.
 * Returns 1 on success, 0 -> caller falls back to CPU KV cache.
 *
 * The cache is F16 until picolm_gpu_kv_set_type() says otherwise; that call
 * only records how rows are laid out, it does not touch the allocation. */
int picolm_gpu_kv_alloc(size_t kv_k_bytes, size_t kv_v_bytes, int device);

/* Tell the device KV cache how its rows are stored. Call right after a
 * successful picolm_gpu_kv_alloc(), BEFORE any store. kv_type_k/_v are
 * kv_cache_type_t values (model.h); kv_head_stride_k/_v is the byte distance
 * between consecutive KV heads inside a row (kv_head_stride() in model_core.c).
 *
 * F16 (0) is the default and is bit-identical to the historical behaviour.
 * Q8_0 (1) and Q4_0 (2) make the device cache byte-identical to a CPU cache
 * of the same type: the store path quantizes on device and the attention
 * kernels dequantize on read. Any other type is refused (returns 0) so the
 * caller can decline the GPU KV path instead of corrupting it. */
int picolm_gpu_kv_set_type(int kv_type_k, int kv_type_v,
                           size_t kv_head_stride_k, size_t kv_head_stride_v,
                           int device);

/* Store one or more full GQA rows into the device KV cache.
 *
 * Phase 1.5: the CPU-side KV cache (s->key_cache / s->val_cache) already
 * stores each row as [kv_head][head_dim] contiguous values in the cache's
 * storage format -- byte-identical to the device layout
 * [layer][pos][kv_head][head_dim]. That holds for F16 and for the block
 * formats (Q8_0/Q4_0) alike, because both sides run the same quantize_row_*
 * over the same kv_dim. There is therefore no per-head or per-element work to
 * do on the device side at all; this is a single async H2D copy of
 * `n_positions` contiguous rows starting at `start_pos`. This replaces both
 * the old per-head decode kernel launch and the old per-token/per-head
 * prefill loop (which cost O(n_tokens * n_kv_heads) launches and was the
 * source of the prefill regression).
 *
 * host_rows: pointer to `n_positions` contiguous rows, i.e.
 *            s->key_cache/val_cache + this_attn_ordinal*seq_len*row_bytes
 *                                   + start_pos*row_bytes
 * row_bytes: n_kv_heads * kv_head_stride for the cache's type
 *            (== kv_row_size_k/v). F16 is n_kv_heads*head_dim*2; Q8_0 and
 *            Q4_0 are the corresponding block layouts.
 * Returns 1 on success, 0 -> caller must fall back (row_bytes mismatch,
 * alloc missing, etc). */
int picolm_gpu_kv_store_rows(int is_k, int layer_ordinal, int start_pos, int n_positions,
                              const void *host_rows, size_t row_bytes,
                              int n_kv_heads, int head_dim, int max_seq_len, int device);

/* Device-native KV store for model_forward_gpu(): src_dev (pipe_k/pipe_v,
 * F32, kv_dim = n_kv_heads*head_dim elements) is packed to F16 and
 * written directly into the device KV cache -- no D2H, no CPU convert,
 * no H2D, no sync. This is the version to use in the pipeline; use
 * picolm_gpu_kv_store_rows() only for the host-driven decode/prefill
 * paths (model_forward/model_forward_prefill) where K/V only ever exist
 * on the host. Returns 1 on success. */
int picolm_gpu_kv_store_dev(int is_k, int layer_ordinal, int pos,
                             const float *src_dev, int n_kv_heads, int head_dim,
                             int max_seq_len, int device);

/* Batched KV store: src_dev is [S][kv_dim] contiguous, positions
 * start_pos..start_pos+S-1. One launch for the whole prefill chunk. */
int picolm_gpu_kv_store_dev_batched(int is_k, int layer_ordinal, int start_pos, int n_positions,
                                     const float *src_dev, int n_kv_heads, int head_dim,
                                     int max_seq_len, int device);
int picolm_gpu_kv_store_dev_batched_strided(int is_k, int layer_ordinal, int start_pos, int n_positions,
                                             const float *src_dev, int n_kv_heads, int head_dim,
                                             int max_seq_len, int device, int src_stride);

#ifdef PICOLM_CUDA
/* KV streaming (backend_kv_stream.h): resident prefix + tail in VRAM, the rest streamed from the page-locked host
 * mirror [ord][max_seq][row]. Returns 0 = unsupported (keep the normal KV path), 1 = active, 2 = everything fits
 * in `budget` (use the normal allocation). */
/* Page-locked zeroed host memory (KV mirror). Free with picolm_gpu_host_free. reg_bytes == 0 in
 * picolm_gpu_kv_stream_alloc means "already page-locked". */
void *picolm_gpu_host_alloc(size_t bytes, int device);
void picolm_gpu_host_free(void *p);
/* After ALL other GPU buffers exist: grow the resident prefix into the VRAM that is still free (minus margin_bytes). */
int picolm_gpu_kv_stream_grow(int device, size_t margin_bytes);
int picolm_gpu_kv_stream_alloc(size_t budget, int n_ord, size_t row_k, size_t row_v, int max_seq, int ubatch,
                               void *host_k, void *host_v, void *reg_base, size_t reg_bytes, int device);
#endif

/* Bring the host KV mirror up to date for positions [0, pos_to), copying only what the backend
 * knows the mirror lacks (it owns a watermark that every device KV write lowers). Same host layout
 * as picolm_gpu_kv_flush_to_cpu. pos_to is clamped to max_seq. Returns 1 if the mirror is current
 * up to the clamped pos_to, 0 on failure (a later call retries). */
int picolm_gpu_kv_sync_host(uint8_t *cpu_k, uint8_t *cpu_v,
                            int n_attn_ord, int max_seq, int pos_to,
                            size_t row_sz_k, size_t row_sz_v, int device);

/* Flush GPU KV cache to CPU KV cache (for CPU decode readback). */
int picolm_gpu_kv_flush_to_cpu(uint8_t *cpu_k, uint8_t *cpu_v,
                                int n_attn_ord, int max_seq,
                                int n_pos, size_t row_sz_k, size_t row_sz_v,
                                int device);

/* Upload CPU KV cache to GPU KV cache (H2D).
 * Used for GPT-2 CPU prefill -> GPU decode path. */
int picolm_gpu_kv_upload_from_cpu(const uint8_t *cpu_k, const uint8_t *cpu_v,
                                   int n_attn_ord, int max_seq_len, int n_pos,
                                   size_t row_sz_k, size_t row_sz_v,
                                   int device);

/* Bulk KV cache upload from the host cache.
 * Copies all n_positions for a single layer from host_rows (contiguous rows,
 * already in whatever format the device cache uses) to the device KV cache
 * starting at pos 0. The row size is taken from the cache's own layout, so
 * this works for F16 and for the quantised types (q4_0/q8_0) alike.
 * Used for KV cache restoration from file. */
int picolm_gpu_kv_upload_layer(int is_k, int layer_ordinal, int n_positions,
                                const void *host_rows, int n_kv_heads,
                                int head_dim, int max_seq_len, int device);

/* Debug: read KV cache from device to host. dst must have space for n_elements. */
int picolm_gpu_kv_debug_dump(int is_k, int layer_ordinal, int pos,
                              uint16_t *dst, int n_elements, int n_kv_heads,
                              int head_dim, int max_seq_len, int device);

/* Decode-path attention: S=1, one query per head, online softmax over pos+1
 * cached positions. q is host pointer [n_heads][head_dim] in F32.
 * Output xb_out [n_heads][head_dim] in F32.
 * layer_ordinal: which KV cache layer (0..kv_layers-1).
 * pos: current position (0-indexed), attention attends to positions 0..pos.
 * n_swa: 0 = full causal attention; >0 = sliding-window size, restricting
 * the attended range to [max(0,pos-n_swa+1), pos]. See model.h's
 * n_swa_layer[] for how the caller resolves this per layer.
 * Returns 1 on success, 0 -> caller falls back to attention_group(). */
int picolm_gpu_attention_decode(float *xb_out, const float *q,
                                 int layer_ordinal, int pos,
                                 int n_heads, int n_kv_heads, int head_dim,
                                 int max_seq_len, int device, int n_swa);

/* Device-native variant: q_dev/xb_out_dev are already device pointers,
 * no H2D/D2H, no internal sync. Caller must have already issued the KV
 * store for `pos` on the same stream (ctx->stream) before calling this,
 * so in-stream ordering guarantees the write lands before this kernel's
 * read. Must not alias ctx->x/ctx->y. Returns 1 on success. */
int picolm_gpu_attention_decode_dev(float *xb_out_dev, const float *q_dev,
                                     int layer_ordinal, int pos,
                                     int n_heads, int n_kv_heads, int head_dim,
                                     int max_seq_len, int device, int n_swa);

/* Prefill-path attention: S queries, causal mask, tiled online-softmax merge.
 * q: host [n_tokens][n_heads][head_dim] in F32.
 * xb_out: host [n_tokens][n_heads][head_dim] in F32 (pre-zeroed by caller).
 * start_pos: KV position of q[0] (for context continuation).
 * n_swa: see picolm_gpu_attention_decode().
 * Returns 1 on success, 0 -> caller falls back to batch_attention_layer(). */
int picolm_gpu_attention_prefill(float *xb_out, const float *q,
                                  int layer_ordinal, int start_pos, int n_tokens,
                                  int n_heads, int n_kv_heads, int head_dim,
                                  int max_seq_len, int device, int n_swa);

/* Device-native prefill attention: q_dev and xb_out_dev are device pointers.
 * No H2D, no D2H, no sync. S=n_tokens queries, causal mask, tiled over KV
 * positions. Same tiling as picolm_gpu_attention_prefill but no transfers. */
int picolm_gpu_attention_prefill_dev(float *xb_out_dev, const float *q_dev,
                                      int layer_ordinal, int start_pos, int n_tokens,
                                      int n_heads, int n_kv_heads, int head_dim,
                                      int max_seq_len, int device, int n_swa);

/* Set the model-specified attention-logit scale for all GPU attention
 * kernels (e.g. granite.attention.scale). 0.0f restores the default
 * 1/sqrt(head_dim). Call once after GPU initialization, before inference. */
void picolm_gpu_set_attn_scale(float scale);

/* Device-native prefill attention with FP32 K/V (no KV cache read).
 * K/V are FP32 buffers with layout [pos][kv_head][head_dim]. */
int picolm_gpu_attention_prefill_f32kv(float *xb_out_dev, const float *q_dev,
                                        const float *k_dev, const float *v_dev,
                                        int start_pos, int n_tokens,
                                        int n_heads, int n_kv_heads, int head_dim,
                                        int device, int n_swa);

/* Zero the GPU KV cache contents. The buffers stay allocated (CUDA/HIP and Vulkan
 * agree on this); picolm_gpu_kv_free() releases them. */
void picolm_gpu_kv_cache_clear(int device);
void picolm_gpu_kv_free(void);

/* ================================================================
 * Phase 2: Device-resident elementwise kernels (residual pipeline)
 * ================================================================ */

/* Allocate the fixed-size device-resident pipeline buffers used by
 * model_forward_gpu() (decode, S=1 only). Call once at model load, right
 * after picolm_gpu_kv_alloc() succeeds, with sizes from model config:
 *   dim        = hidden size (residual stream width)
 *   q_dim      = n_heads * head_dim
 *   kv_dim     = n_kv_heads * head_dim
 *   ffn_hidden = FFN intermediate size
 * Idempotent (safe to call again; no-op once allocated for this
 * device -- these buffers never grow). Returns 1 on success, 0 ->
 * caller must not use model_forward_gpu() for this model/device. */
int picolm_gpu_pipeline_alloc(int dim, int q_dim, int kv_dim, int ffn_hidden, int vocab_size, int device);

/* Allocate prefill batch pipeline buffers: [max_seq_len][dim] for S>1.
 * Same shape as pipeline_alloc but sized for batched prefill. */
/* (declaration moved to model.c to avoid nvcc extern "C" overload confusion) */

/* Allocate SSM-specific pipeline buffers for hybrid SSM+attention layers.
 * Called after picolm_gpu_pipeline_alloc succeeds for SSM-eligible models.
 * conv_dim = 2*d_state*n_group + d_inner, ssm_d_inner = value_dim,
 * n_v_heads = dt_rank. Returns 1 on success. */
int picolm_gpu_ssm_pipeline_alloc(int conv_dim, int ssm_d_inner, int n_v_heads, int device);

/* Free all pipeline buffers on all devices. */
void picolm_gpu_pipeline_free(void);
int picolm_gpu_prealloc_q8(size_t max_xq_bytes, size_t max_xd_bytes, int device);
int picolm_gpu_pipeline_logits_alloc(size_t bytes, int device);

/* Accessors for the pipeline buffers -- gpu_device_ctx_t is file-static
 * to backend_gpu.cu, so model.c reaches the buffers through these rather
 * than a struct it can't see. Each returns NULL if picolm_gpu_pipeline_alloc()
 * hasn't been called successfully for `device` yet. */
float *picolm_gpu_pipe_x(int device);
float *picolm_gpu_pipe_xb(int device);
float *picolm_gpu_pipe_q(int device);
float *picolm_gpu_pipe_k(int device);
float *picolm_gpu_pipe_v(int device);
float *picolm_gpu_pipe_attn_out(int device);
float *picolm_gpu_pipe_ffn_norm(int device);
float *picolm_gpu_pipe_gate(int device);
float *picolm_gpu_pipe_up(int device);
float *picolm_gpu_pipe_logits(int device);

/* Q+gate de-interleave for SSM attention layers. */
int picolm_gpu_qg_deinterleave_dev(const float *raw_dev, float *out_q_dev,
                                    float *out_g_dev, int n_heads, int head_dim,
                                    int device);
/* Elementwise sigmoid-multiply for SSM gated attention output. */
int picolm_gpu_sigmoid_mul_dev(float *out_dev, const float *gate_dev,
                                int n, int device);
/* Batched versions for prefill (S sequences). */
int picolm_gpu_qg_deinterleave_batched_dev(const float *raw_dev, float *out_q_dev,
                                            float *out_g_dev, int n_heads,
                                            int head_dim, int S, int device);
int picolm_gpu_sigmoid_mul_batched_dev(float *out_dev, const float *gate_dev,
                                       int n, int S, int device);

/* Prefill batch buffer accessors (S>1, [max_seq_len][dim] layout). */
float *picolm_gpu_pipe_x_b(int device);
void *picolm_gpu_pipe_x_b_mapped(int device);
float *picolm_gpu_pipe_xb_b(int device);
float *picolm_gpu_pipe_q_b(int device);
float *picolm_gpu_pipe_k_b(int device);
float *picolm_gpu_pipe_v_b(int device);
float *picolm_gpu_pipe_attn_out_b(int device);
float *picolm_gpu_pipe_ffn_norm_b(int device);
float *picolm_gpu_pipe_gate_b(int device);
float *picolm_gpu_pipe_up_b(int device);

/* SSM pipeline buffer accessors. Returns NULL if not yet allocated. */
float *picolm_gpu_ssm_qkv_raw(int device);
float *picolm_gpu_ssm_conv_out(int device);
float *picolm_gpu_ssm_xb2(int device);
float *picolm_gpu_ssm_xb2_remap(int device);
float *picolm_gpu_ssm_v_remap(int device);
float *picolm_gpu_ssm_alpha_raw(int device);
float *picolm_gpu_ssm_beta_raw(int device);
float *picolm_gpu_ssm_gate_exp(int device);
float *picolm_gpu_ssm_beta(int device);
float *picolm_gpu_ssm_output(int device);
float *picolm_gpu_ssm_final_output(int device);
uint16_t *picolm_gpu_kv_k_dev(int device);
uint16_t *picolm_gpu_kv_v_dev(int device);

/* Device-native rmsnorm: x/out/weight are device pointers, no H2D/D2H, no sync. */
/* MoE routed experts of a chunk, streamed from host RAM: rows of x are gathered
 * by expert (count/cursor: the expert-grouped rows, src[] their token), then
 * per expert its gate/up, SwiGLU and down run on device views of the layer's
 * expert tensors; the result stays in device scratch for picolm_gpu_moe_ffn_reduce.
 * 0 if a type has no plain GPU layout (the caller falls back). */
int picolm_gpu_moe_ffn_routed(int device, int NE, const int *count, const int *cursor, int pairs,
                              int n, int K, int D, int FF, const float *x_dev, int x_stride,
                              const int *src, const int *slot, const float *w,
                              const void *gate_w, const void *up_w, const void *down_w,
                              int qt_gate, int qt_up, int qt_down,
                              size_t gate_stride, size_t down_stride,
                              const void *next_gate, const void *next_up, const void *next_down,
                              size_t next_gate_stride, size_t next_down_stride, int on_device);
/* Finish picolm_gpu_moe_ffn_routed: out_dev rows (out_stride floats apart) = the
 * weighted expert sum, plus sh_host rows (n x D, packed; NULL: none). */
int picolm_gpu_moe_ffn_reduce(int device, float *out_dev, int out_stride, const float *sh_host);
/* The same with the shared expert on the device: sh_dev rows (n x D) are added
 * weighted by sigmoid(gv_dev[t]) (gv_dev NULL: 1). */
int picolm_gpu_moe_ffn_reduce_dev(int device, float *out_dev, int out_stride, const float *sh_dev, const float *gv_dev);
/* Device pointer of a resident tensor (the stacked MoE experts). */
void *picolm_gpu_tensor_data(void *t);
/* 1 when the device takes the Volta tensor-core paths (has_hmma). */
int picolm_gpu_device_has_hmma(int device);
/* Can picolm_gpu_moe_decode_dev() run MoE decode with these expert types and
 * shapes? The single source of truth for "the fused VRAM MoE decode can
 * consume these expert tensors": model_load asks before uploading a tensor
 * to VRAM, and the decode asks at entry. A tensor must never become
 * VRAM-resident unless this says yes (a resident-but-unused expert tensor is
 * a severe slowdown: the upload evicts the model's page cache and decode then
 * streams the experts back from disk). */
int picolm_gpu_moe_decode_supported(int qt_gate, int qt_up, int qt_down,
                                    int NE, int K, int D, int FF);
/* MoE decode step from VRAM-resident experts (one token), all on the stream:
 * top-K of the router logits (+ the shared gate sigmoid(x . gi)), gate and up
 * over the K experts in one GEMV launch each, SwiGLU, down, then out =
 * sum_k w_k * down_k + gate * out, where out holds the shared expert's output
 * on entry (its gate tensor gi NULL: weight 1). Any expert type
 * picolm_gpu_moe_decode_supported() accepts (see picolm_moe_gemv_launch for
 * the list: the K-quants and the Q8_K-activation IQ types). */
int picolm_gpu_moe_decode_dev(int device, void *gate_t, void *up_t, void *down_t, void *gi_t,
                              void *sh_gate_t, void *sh_up_t, void *sh_down_t,
                              const float *logits_dev, const float *x_dev, float *out_dev,
                              int NE, int K, int D, int FF);
/* Next tensor uploads keep IQ4_NL native (no Q8_0 conversion). */
void picolm_gpu_upload_native(int on);
/* glm4moe decode from VRAM-resident IQ experts (IQ2_XS/IQ2_S/IQ3_XXS gate/up,
 * IQ4_NL down), sigmoid router with expert bias. */
int picolm_gpu_moe_decode_iq_dev(int device, void *gate_t, void *up_t, void *down_t, const float *bias_dev,
                                 float scale, int norm, const float *logits_dev, const float *x_dev, float *out_dev,
                                 int NE, int K, int D, int FF);
/* glm4moe decode: n of the token's routed experts (in host RAM) computed on the
 * GPU while the host runs the others; out_dev += sum_k w_k * down_k. */
int picolm_gpu_moe_part_dev(int device, int n, const void *const *gate_h, const void *const *up_h,
                            const void *const *down_h, int qt_g, int qt_u, int qt_d, size_t gstride, size_t dstride,
                            const float *w_host, const float *x_dev, float *out_dev, int D, int FF);
/* Row bias on device: x[r*stride + i] += bias[i], r < n, i < dim (stride 0 = dim). */
int picolm_gpu_bias_add_rows(float *x, const float *bias, int n, int dim, int stride, int device);
int picolm_gpu_scale_add_dev(float *y, const float *x, float a, int n, int device);
/* Page-lock a host range (model mapping) read-only for direct DMA; 1 on success. */
int picolm_gpu_pin_host(const void *p, size_t n);
/* GLM-5 KDA prefill tail (conv1d+SiLU, L2 norm, gated delta-rule recurrence,
 * RMSNorm, sigmoid gate) for N tokens in order; host pointers; conv_state and
 * state are updated in place. Returns 0 if unsupported (KD != 128). */
int picolm_gpu_glm5_kda_tail(int device, int N, int H, int KD, int CK,
                             const float *q, const float *k, const float *v,
                             const float *z, const float *raw, const float *beta_raw,
                             const float *wq, const float *wk, const float *wv,
                             const float *dt_bias, const float *a, const float *norm_w,
                             float lower_bound, float eps,
                             float *conv_state, float *state, float *out);
/* GLM-5 decode (model_glm5.c glm5_gpu_forward): device pointers, enqueued on
 * the device stream, no sync unless stated. hc_pre: flat = RMS-normed x[S*D],
 * mm = fn @ flat, cur = sum_s pre[s] x[s], pc = [post S][Sinkhorn comb S*S].
 * hc_post: out = a*post + comb^T res (both for N tokens back to back).
 * head_in: mean over S, RMSNorm(w).
 * mla_attn: K == V == the F16 latent cache (KVL 512, NH % 8 == 0), part is
 * mla_part_size() bytes of scratch. kda_step: one token of the KDA tail with
 * conv_state/state on the device. d2h waits for the stream. */
int picolm_gpu_glm5_hc_pre(int device, int S, int D, int N, const float *x, float *flat, float *mm,
                           picolm_gpu_tensor_t *fn, const float *base, const float *scale,
                           float eps, float hc_eps, int iters, float *cur, float *pc);
int picolm_gpu_glm5_hc_post(int device, int S, int D, int N, const float *a, const float *res,
                            const float *pc, float *out);
int picolm_gpu_glm5_head_in(int device, int S, int D, const float *x, const float *w, float eps, float *cur);
int picolm_gpu_glm5_add(int device, float *y, const float *x, int n);
int picolm_gpu_glm5_swiglu(int device, float *g, const float *u, int n, float clamp_v);
int picolm_gpu_glm5_kv16(int device, const float *kv, uint16_t *row, int n);
size_t picolm_gpu_glm5_mla_part_size(int NH, int n_kv);
int picolm_gpu_glm5_mla_attn(int device, int NH, int KVL, int n_kv, float scale,
                             const uint16_t *cache, const float *qabs, float *part, float *ctx);
int picolm_gpu_glm5_kda_step(int device, int N, int H, int KD, int CK,
                             const float *q, const float *k, const float *v,
                             const float *z, const float *raw, const float *beta_raw,
                             const float *wq, const float *wk, const float *wv,
                             const float *dt_bias, const float *a, const float *norm_w,
                             float lower_bound, float eps, float *conv_state, float *state, float *out);
int picolm_gpu_glm5_d2h(int device, void *dst, const void *src, size_t bytes);
/* GLM-5 MLA prefill attention on tensor cores: ctx[t][h] (host) from qabs[t][h]
 * (host) over device F16 latent rows [0, start + t]. 0 if unsupported. */
int picolm_gpu_glm5_mla_prefill(int device, int NH, int KVL, int n_tokens, int start, float scale,
                                const uint16_t *cache, const float *qabs, float *ctx);
/* G independent S=1 products on a tensor of G*Og rows (3-D per-head weight):
 * y[g*Og..] = rows [g*Og, (g+1)*Og) @ x[g*I..]. 0 if the type is not a plain
 * copy of the GGUF layout. */
int picolm_gpu_matmul_dev_grouped(picolm_gpu_tensor_t *t, float *y_dev, const float *x_dev, int G, int device);
int picolm_gpu_matmul_dev_grouped_s(picolm_gpu_tensor_t *t, float *y_dev, const float *x_dev, int G, int S,
                                    int x_stride, int y_stride, int device);
int picolm_gpu_glm5_mla_prefill_dev(int device, int NH, int KVL, int n_tokens, int start, float scale,
                                    const uint16_t *cache, const float *qabs, float *ctx);
/* GLM-5 routed experts of a prefill chunk on the GPU (expert weights streamed
 * from host RAM per call): rows of xg sorted by expert (cursor/count), out
 * dwn in the same order. 0 if a type is unsupported (caller uses the CPU). */
int picolm_gpu_moe_experts(int device, int NE, const int *count, const int *cursor, int pairs,
                           int D, int FF, const float *xg,
                           const void *gate_w, const void *up_w, const void *down_w,
                           int qt_gate, int qt_up, int qt_down,
                           size_t gate_stride, size_t down_stride, float clamp_v, float *dwn);
int picolm_gpu_rmsnorm_dev(float *out, const float *x, const float *weight,
                            int dim, float eps, int device);
/* x += r, then out = rmsnorm(x) * weight in one launch (out != x; out may be r).
 * Bit-identical to picolm_gpu_residual_add + picolm_gpu_rmsnorm_dev. CUDA/HIP. */
int picolm_gpu_add_rmsnorm_dev(float *out, float *x, const float *r, const float *weight,
                               int dim, float eps, int device);
/* Host-side rmsnorm: takes host pointers, does H2D/D2H/sync. */
int picolm_gpu_rmsnorm(float *out, const float *x, const float *weight,
                        int dim, float eps, int device);

/* Device-native batched rmsnorm: all device pointers, no H2D/D2H/sync. */
int picolm_gpu_rmsnorm_batched_dev(float *out, const float *x, const float *weight,
                                    int dim, float eps, int S, int x_stride, int device);
/* Return 1 if GPU backend supports LayerNorm (mean + bias). */
int picolm_gpu_has_layernorm(int device);
/* Batched LayerNorm (mean subtraction + bias): for GPT-2/CodeGen. */
int picolm_gpu_layernorm_batched_dev(float *out, const float *x, const float *weight,
                                      const float *bias, int dim, float eps,
                                      int S, int x_stride, int device);
/* Single-token LayerNorm (decode path). */
int picolm_gpu_layernorm_dev(float *out, const float *x, const float *weight,
                              const float *bias, int dim, float eps, int device);
/* Host-side batched rmsnorm: takes host pointers, does H2D/D2H/sync. */
int picolm_gpu_rmsnorm_batched(float *out, const float *x, const float *weight,
                                int dim, float eps, int S, int x_stride, int device);

/* RoPE (rotary position embedding) on device.
 * Applies pairwise sin/cos rotation to x in-place.
 * cos_tbl, sin_tbl are device pointers [half_dim].
 * Returns 1 on success. */
int picolm_gpu_rope_apply(float *x, int n_heads, int head_dim,
                           const float *cos_tbl, const float *sin_tbl,
                           int half_dim, int rope_type, int device);

/* Walsh-Hadamard rotation of a device-resident [n_heads][head_dim] buffer,
 * in place -- the GPU counterpart of picolm_hadamard_transform() (-khad /
 * -vhad). nrot must be a power of two dividing head_dim (the flag's block
 * size, s->kv_hadamard_size). Self-inverse up to scale, so the same call
 * undoes the V rotation on the attention output.
 * Returns 1 on success, 0 for an unsupported shape -- the caller must then
 * take the CPU path, NOT continue with an unrotated cache. */
int picolm_gpu_hadamard(float *x, int n_heads, int head_dim, int nrot, int device);

/* Batched variant: x is [S][n_heads][head_dim] with row stride x_stride
 * floats (0 = packed at n_heads*head_dim). */
int picolm_gpu_hadamard_batched(float *x, int S, int n_heads, int head_dim, int nrot,
                                 int x_stride, int device);

/* Batched RoPE: x is [S][n_heads][head_dim] contiguous, positions
 * start_pos..start_pos+S-1. cos_tbl_base/sin_tbl_base are the UNOFFSET
 * [max_seq_len][half_dim] base pointers. One launch for the whole chunk. */
int picolm_gpu_rope_apply_batched(float *x, int n_heads, int head_dim,
                                   const float *cos_tbl_base, const float *sin_tbl_base,
                                   int half_dim, int start_pos, int S,
                                   int rope_type, int device);

/* Residual add on device: out[i] = a[i] + b[i] for i = 0..n-1.
 * All device pointers. Returns 1 on success. */
int picolm_gpu_residual_add(float *out, const float *a, const float *b,
                             int n, int dim, int stride, int device);

/* SiLU-mul on device, in place: gate[i] = silu(gate[i]) * up[i].
 * All device pointers, on ctx->stream (required for pipeline ordering --
 * unlike the internal use inside picolm_gpu_expert_mlp(), which is safe
 * without this because that function still syncs at the end). */
int picolm_gpu_silu_mul_dev(float *gate_dev, const float *up_dev,
                             size_t n, int device);
int picolm_gpu_gelu_mul_dev(float *gate_dev, const float *up_dev,
                             size_t n, int device);
int picolm_gpu_gelu_dev(float *x_dev, size_t n, int device);

/* The single sync point for a whole model_forward_gpu() pass -- see the
 * comment on the implementation for why every _dev primitive omits its
 * own sync. */
int picolm_gpu_sync(int device);

/* Batched command buffer recording.
 * All _dev dispatches between begin/end accumulate into a single command
 * buffer. One submit + fence wait at the end. Eliminates per-dispatch
 * host<->GPU round-trips. Must be balanced (begin==end). */
int picolm_gpu_batch_begin(int device);
int picolm_gpu_batch_end(int device);

/* Free a GPU tensor (device memory + host handle). */
void picolm_gpu_tensor_free(picolm_gpu_tensor_t *tensor);

/* Get tensor size in bytes (device memory). */
size_t picolm_gpu_tensor_bytes(const picolm_gpu_tensor_t *tensor);

/* ---------------------------------------------------------------------------
 * Weight STREAMING (non-resident layers during prefill)
 *
 * With -ngl N < n_layers the weights of layers [N, n_layers) are not in VRAM.
 * To still run their prefill on the GPU, a layer's tensors are copied into a
 * small pool of "slots" just before the layer executes, the layer runs
 * against non-owning views of those slots, and the slot is then recycled.
 *
 * The type-specific logic (repacking, padding, layout) is NOT duplicated:
 * while a slot is bound, picolm_gpu_tensor_upload() -- the very call used at
 * load time -- places the tensor in the slot and returns a view. The caller
 * simply re-runs its normal per-layer upload code into a scratch
 * gpu_layer_weights_t.
 *
 *   picolm_gpu_stream_begin(slot)   bind slot; retire its previous views.
 *                                   May block until the GPU is done with the
 *                                   slot's previous contents.
 *   picolm_gpu_tensor_upload(...)*  now yields views into the slot.
 *   picolm_gpu_stream_end(slot)     unbind; returns 1 iff every upload fit.
 *   picolm_gpu_stream_wait(slot)    order compute after the slot's copies.
 *   <layer compute using the views>
 *   picolm_gpu_stream_release(slot) compute using the slot has been issued;
 *                                   the slot may be refilled once it retires.
 *
 * Views are INVALID after the next stream_begin() of the same slot and must
 * never be passed to picolm_gpu_tensor_free(). Single inference thread only.
 * Backends without streaming return 0 from stream_init(); callers must then
 * keep the non-streamed (CPU tail) behaviour.
 * ------------------------------------------------------------------------- */

/* Bytes the device needs for one tensor of this type/shape INCLUDING any
 * backend repacking and placement alignment padding; 0 if unsupported. Used
 * to size slots: slot_bytes >= max over layers of sum(per-tensor bytes). */
size_t picolm_gpu_tensor_device_bytes(gguf_type_t qtype, int I, int O);

/* Create n_slots slots of slot_bytes each. 1 = ok, 0 = unsupported/failed. */
int  picolm_gpu_stream_init(int n_slots, size_t slot_bytes, int device);
void picolm_gpu_stream_shutdown(int device);
int  picolm_gpu_stream_begin(int slot, int device);
int  picolm_gpu_stream_end(int slot, int device);
int  picolm_gpu_stream_wait(int slot, int device);
void picolm_gpu_stream_release(int slot, int device);

/* Get device ordinal for a tensor. */
int picolm_gpu_tensor_device(const picolm_gpu_tensor_t *tensor);
const void *picolm_gpu_tensor_weights(const picolm_gpu_tensor_t *tensor); /* device weights ptr */

/* Upload a plain host F32 vector (norm weights, RoPE cos/sin tables) to
 * a new device buffer. Returns device pointer, or NULL on failure. */
float *picolm_gpu_upload_f32(const float *host, size_t n, int device);

/* Synchronous memcpy wrapper for model.c (which is C, not CUDA).
 * dir: 1 = H2D, -1 = D2H, 0 = D2D. Returns 1 on success. */
int picolm_gpu_memcpy(void *dst, const void *src, size_t bytes, int dir, int device);
int picolm_gpu_memcpy_2d(void *dst, size_t dpitch, const void *src, size_t spitch,
                         size_t width, size_t rows, int dir, int device);
/* Async variant: no device sync, caller manages stream ordering. */
int picolm_gpu_memcpy_async(void *dst, const void *src, size_t bytes, int dir, int device);
/* Pinned host staging buffer for async H2D. Auto-grows. */
float *picolm_gpu_staging_host(int device, size_t bytes);

#ifdef __cplusplus
}
#endif

#endif /* PICOLM_BACKEND_GPU_H */

