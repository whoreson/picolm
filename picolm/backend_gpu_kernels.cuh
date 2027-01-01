#ifndef BACKEND_GPU_KERNELS_CUH
#define BACKEND_GPU_KERNELS_CUH

#include "backend_gpu_common.cuh"
#include "backend_gpu_dequant.cuh"


__global__ void picolm_quant_matmul(float *y, const float *x, const void *weights, gguf_type_t qtype, int S, int I, int O, int row_bytes, int x_stride, int y_stride);
__global__ void picolm_q6_q8_matmul_imma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
#define Q6K_TILES_S 16
__global__ void picolm_q6_k_q8_matmul_imma_mt(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q6_k_decode_warp(float *y, const float *x, const void *weights, int I, int O, int row_bytes);
__global__ void picolm_q5_k_q8_matmul_imma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);

/* Multi-tile Q5_K IMMA: same arithmetic as the line above, but each block
 * decodes the weight fragment once and reuses it for Q5K_TILES_S row-tiles,
 * cutting the per-chunk weight traffic by that factor. Grid is
 * ((O+7)/8, ceil(S / (16*Q5K_TILES_S))). */
#define Q5K_TILES_S 6
__global__ void picolm_q5_k_q8_matmul_imma_mt(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);

/* Multi-warp x multi-tile Q5_K IMMA. Block = Q5KW_WARPS warps; each warp owns
 * its own 8 output columns, all warps share the row-tiles and walk K together.
 * Grid is (ceil(O/(8*Q5KW_WARPS)), ceil(S/(16*Q5K_TILES_S))), 32*Q5KW_WARPS
 * threads/block. Exists because the 32-thread blocks cap an SM at 1/64 of its
 * thread slots, which is why the multi-tile kernel measured 4% of bandwidth
 * AND 3.4% of compute at the same time. */
#define Q5KW_WARPS 8
__global__ void picolm_q5_k_q8_matmul_imma_w8(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q5_k_q8_matmul_imma_sb(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q5_k_q8_matmul_imma_cs(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q4_k_q8_matmul_imma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q3_k_q8_matmul_imma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q2_k_q8_matmul_imma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q2_0_q8_matmul_imma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q1_0_q8_matmul_imma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q4_0_q8_matmul_imma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q4_1_q8_matmul_imma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q2_k_q8_matmul_imma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);

/* ---- GPU-side Q8_0 quantization kernel ----
 *
 * Mirrors CPU quantize_row_q8_0 in quant.c exactly.
 * Per 32-element block: d = max(|x|) / 127, qs[i] = round(x[i] / d).
 * Output: int8_t qs[32] + uint16_t d (FP16) per block = 34 bytes.
 *
 * Grid: [S, n_blocks_per_row], Block: 32 threads.
 * Each block quantizes one 32-element chunk of one input row. */

__global__ void picolm_quantize_q8_0(int8_t *qs_out, float *d_out, const float *x, int I, int S);

/* Warp-per-block Q8_0 activation quantiser: identical output, but one warp per
 * 32 values with a shuffle reduction instead of one 32-thread block per 32
 * values with 5 block-wide barriers. The barrier version measured 1.6 GB/s
 * (0.2% of the card) and dominated prefill. */
#define Q8Q_WARPS 8
__global__ void picolm_quantize_q8_0_fast(int8_t *qs_out, float *d_out, const float *x, int I, int S);
__global__ void picolm_quantize_q8_0_fast_strided(int8_t *qs_out, float *d_out, const float *x, int I, int S, int x_stride);

/* Strided variant: x_stride > 0 overrides the default s*I stride.
 * Output is always contiguous [S][I]. Only called when x_stride != I. */

__global__ void picolm_quantize_q8_0_strided(int8_t *qs_out, float *d_out, const float *x, int I, int S, int x_stride);

/* Quantize F32/BF16 weight rows to Q8_0 block format (34 bytes per 32 elements).
 * Each thread block quantizes one weight row (one head).
 * Input: F32 or BF16 array [I] elements per row.
 * Output: block_q8_0 format [n_blocks * 34] bytes per row.
 * Grid: [n_heads], Block: 32 threads.
 * Each block outputs one row's worth of Q8_0 blocks to dst[row * n_blocks * 34 + ...]. */

__global__ void picolm_quantize_weights_to_q8_0(
    void *dst, const float *src, gguf_type_t qtype,
    int I, int n_heads, int src_stride, int dst_block_stride);

/* ---- Q8_0 x Q8_0 integer-MAC matmul kernel ----
 *
 * Matches CPU vec_dot_q8_0_q8_0_deltas exactly:
 *   For each 32-element block: dot(int8_x, int8_w) * d_x * d_w
 * where d_x and d_w are pre-converted to FP32.
 *
 * Grid: [O, S], Block: 256 threads.
 * Each thread block computes one output element y[s*O + o].
 *
 * xq: quantized input, shape [S, n_blocks, 32] of int8_t
 * xd: x deltas as FP32, shape [S, n_blocks] (pre-converted from FP16)
 * weights: Q8_0 weight blocks, shape [O, n_blocks] * 34 bytes each */

__global__ void picolm_q8_q8_matmul(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);

/* Quantised GEMV for the decode path (S=1): one warp per output row, weights
 * streamed once. See the kernel comment in backend_gpu_kernels.cu for why the
 * tensor-core path is the wrong shape at S=1 and why this is bandwidth-bound
 * rather than compute-bound. Implemented for Q8_0 blocks; the q4_0/q4_1/q2_0/
 * iq4_nl paths reuse the same row/warp layout with their own dequant-dot. */
/* GEMV launch shape. 4 warps (128 threads) cooperate on ONE output row;
 * each thread handles GEMV_VDR ints (8 bytes) of a block, so
 * GEMV_THREADS_PER_BLK threads cover a block and one iteration issues
 * GEMV_BLOCKS_PER_ITER independent block loads. Mirrors llama.cpp's
 * k_mul_mat_vec_q, which is what gets close to peak bandwidth.
 * Defined here (not in the .cu) because the host dispatch sizes the grid
 * from them. */
#define GEMV_WARPS            4
#define GEMV_QI               8              /* ints per 32-value block */
#define GEMV_VDR              2              /* ints per thread per block */
#define GEMV_THREADS_PER_BLK (GEMV_QI / GEMV_VDR)   /* 4 threads, one block */
#define GEMV_BLOCKS_PER_ITER (GEMV_VDR * GEMV_WARPS * 32 / GEMV_QI)  /* 32 */
__global__ void picolm_q8_0_gemv(float *y, const int8_t *xq, const float *xd, const void *weights, int I, int O, int row_bytes, int y_stride);
/* Up to three Q8_0 GEMVs on the same activation in one launch: matrix i has
 * its rows in [o_end[i-1], o_end[i]) of the concatenation. */
typedef struct { const void *w[3]; float *y[3]; int o_end[3]; int n; } picolm_gemv_rows_t;
__global__ void picolm_q8_0_gemv_rows(picolm_gemv_rows_t rows, const int8_t *xq, const float *xd, int I, int row_bytes);

/* Q8_K activation quantiser: one block per 256-value super-block.
 * d_out/qs_out/bsums_out are arrays of (I/256)*S entries with strides
 * 1, 256 and 16 respectively. Byte-identical to quantize_row_q8_K(). */
#define GPU_BLOCK_Q8_K_SIZE 292
__global__ void picolm_quantize_q8_K(float *d_out, int8_t *qs_out, int16_t *bsums_out, const float *x, int I, int S, int x_stride);

/* K-quant GEMV against Q8_K activations (decode, S=1). Same warp-per-row
 * shape as picolm_q8_0_gemv; transcriptions of the scalar reference paths in
 * quant.c. xbsums is y[i].bsums for super-block i. */
__global__ void picolm_q3_K_gemv(float *y, const int8_t *xq, const float *xd, const int16_t *xbsums, const void *weights, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q2_K_gemv(float *y, const int8_t *xq, const float *xd, const int16_t *xbsums, const void *weights, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_iq6_K_gemv(float *y, const int8_t *xq, const float *xd, const int16_t *xbsums, const void *weights, int I, int O, int row_bytes, int y_stride);
/* MoE decode twin of picolm_iq6_K_gemv (picolm_moe_gemv_launch): blockIdx.y is the routed slot. */
__global__ void picolm_iq6_K_gemv_moe(float *y, const int8_t *xq, const float *xd, const void *weights, int I, int O, int row_bytes, const void *const *wtab, int x_shared);
/* Q4_K / Q5_K / Q6_K (which 4/5/6) x Q8_K GEMV for decode, one warp per row
 * (or 2/4 per row, chosen from the shape). Returns 0 for any other which. */
int picolm_h16_supported(int qtype);
int picolm_h16_block(int qtype);
int picolm_iq_gemv_moe_launch(int qt, gpuStream_t stream, float *y, const float *x, const void *const *wtab,
                              int I, int O, int row_bytes, int S, int x_shared);
int picolm_iq_gemv_launch(int qt, gpuStream_t stream, float *y, const float *x, const void *w, int I, int O, int row_bytes);
int picolm_moe_topk_sig_launch(gpuStream_t stream, const float *logits, const float *bias, int NE, int K, float scale,
                               int norm, int *ids, float *w, float *sg, const uint8_t *bg, const uint8_t *bu,
                               const uint8_t *bd, size_t gs, size_t ds, const void **tab_gu, const void **tab_d);
int picolm_dequant_f16_launch(gpuStream_t stream, __half *dst, const void *weights, int qtype, int I, int O, int row_bytes);
int picolm_h16_gemm_launch(gpuStream_t stream, float *y, const __half *W, const __half *X, const float *xscale,
                           int S, int I, int O, int ys);
int picolm_f32_to_f16_launch(gpuStream_t stream, __half *dst, float *xscale, const float *x, int S, int I, int x_stride);
int picolm_kquant_gemv_moe_launch(int which, gpuStream_t stream, float *y, const int8_t *xq, const float *xd,
                                  const void *const *wtab, int I, int O, int row_bytes, int K, int x_shared);
template <int NV>
__global__ void picolm_moe_topk_kernel(const float *logits, int NE, int K, const float *x, const float *gi, int D,
                       int *ids, float *w, float *sg,
                       const uint8_t *bg, const uint8_t *bu, const uint8_t *bd, size_t gs, size_t ds,
                       const void *shg, const void *shu, const void *shd, const void **tab_gu, const void **tab_d,
                       float *xd, int8_t *xq, int16_t *xbs);
__global__ void picolm_f32_gemv_block(float *y, const float *x, const float *w, int I, int O, const int *row_map);
__global__ void picolm_moe_combine_kernel(float *out, const float *dn, const float *w, const float *sg, int K, int D,
                                          int sh_in_dn);
int picolm_kquant_gemv_w_launch(int which, gpuStream_t stream, float *y,
                                const int8_t *xq, const float *xd, const void *weights,
                                int I, int O, int row_bytes);
int picolm_kquant_gemv_w_launch_g(int which, gpuStream_t stream, float *y,
                                  const int8_t *xq, const float *xd, const void *weights,
                                  int I, int O, int row_bytes, int G);

/* The MoE-decode GEMV entry point: blockIdx.y is a slot whose O weight rows
 * start at wtab[slot] (filled on the device by picolm_moe_topk_kernel: a
 * routed expert's slice, or the shared expert). `which` is the same
 * vocabulary the dense decode GEMV uses (kquant_which in
 * backend_gpu_host_core.cu): 2..6 = Q2_K..Q6_K, 141 = IQ6_K, and the GGUF IQ
 * ids 139/23/18/138/137/21/17/22/16/19 for the unified IQ GEMV. Returns 0 for
 * a type it cannot run. x_shared: the input is shared by every slot
 * (gate/up); else slot-major (down).
 *
 * This function is the single definition of which quant types the fused MoE
 * decode can consume -- picolm_gpu_moe_decode_supported() asks the same list,
 * so the VRAM-expert upload follows automatically. */
int picolm_moe_gemv_launch(int which, gpuStream_t stream, float *y, const int8_t *xq, const float *xd,
                           const int16_t *xbsums, const void *const *wtab, int I, int O, int row_bytes,
                           int K, int x_shared);
/* Does picolm_moe_gemv_launch() have a kernel for this `which`? The launcher's
 * own dispatch list, so "what the fused MoE decode supports" has one home. */
int picolm_moe_gemv_supported(int which);
template <int NV>
__global__ void picolm_moe_topk_kernel(const float *logits, int NE, int K, const float *x, const float *gi, int D,
                       int *ids, float *w, float *sg,
                       const uint8_t *bg, const uint8_t *bu, const uint8_t *bd, size_t gs, size_t us, size_t ds,
                       const void *shg, const void *shu, const void *shd, const void **tab_gu, const void **tab_d);
__global__ void picolm_f32_gemv_block(float *y, const float *x, const float *w, int I, int O, const int *row_map);
__global__ void picolm_moe_combine_kernel(float *out, const float *dwn, const float *w, const float *sg, int K, int D,
                                          int sh_in_dn);

/* Debug helper (PICOLM_IQ5K_DBG): dequantize n_blocks IQ5_K blocks on the
 * device into out (n_blocks*256 floats, device memory). Returns 1 on ok. */
int picolm_gpu_dbg_dequant_iq5_k(gpuStream_t stream, const void *w, float *out, int n_blocks);

/* Unified IQ GEMV against Q8_K activations (decode, S=1): one templated
 * kernel, per-type group dequant. which is the GGUF type id: 139 IQ4_K,
 * 23 IQ4_XS, 18 IQ3_XXS, 138 IQ3_K, 137 IQ2_K, 21 IQ3_S, 17 IQ2_XS,
 * 22 IQ2_S, 16 IQ2_XXS, 19 IQ1_S. Returns 0 for any other value.
 * IQ4_NL (20) is NOT here: its activations are Q8_0, not Q8_K. */
int picolm_iq_gemv_launch(int which, gpuStream_t stream, float *y,
                          const int8_t *xq, const float *xd, const void *weights,
                          int I, int O, int row_bytes);

/* IQ4_NL GEMV (decode, S=1): the one IQ type with Q8_0 activations
 * (qtype_act_format() == ACT_FMT_Q8_0), so it cannot share the unified
 * Q8_K-activation kernel above. xq/xd are the picolm_quantize_q8_0
 * scratch buffers (32-value blocks). Returns 0 if the shape does not fit. */
int picolm_iq4nl_gemv_launch(gpuStream_t stream, float *y,
                             const int8_t *xq, const float *xd, const void *weights,
                             int I, int O, int row_bytes);

/* Number of sequence positions per tile in the tiled Q8_0 matmul.
 * Shared memory usage (row_bytes, up to ~15KB for a 14336-wide FFN row)
 * doesn't depend on this constant -- positions are handled in an inner
 * loop, not concurrently. Stays well under the default 48KB/block. */
#define Q8_TILE_S 32
#define F16_TILE_S 32

/* Tiled Q8_0 matmul: loads each weight row into shared memory once per
 * tile of Q8_TILE_S query positions, then reuses it in the inner loop.
 * Original reads the same weight row from global memory independently
 * for every (output_row, s) pair -- for S=291 prefill, that's 291
 * redundant global reads of the same row.
 * Same arithmetic, same accumulation order per (o,s) as original --
 * bit-exact. For S=1 (decode) reduces to one tile of size 1. */

__global__ void picolm_q8_q8_matmul_tiled(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* Q4_0 / IQ4_NL x Q8_0 tiled GEMM (same shape as _tiled; the two share the
 * 18-byte block, the nibble codebook differs). Used where IMMA cannot run. */
__global__ void picolm_q4_0_q8_matmul_tiled(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_iq4nl_q8_matmul_tiled(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* IQ6_K x Q8_K tiled GEMM (no tensor cores). Q8_K activations (picolm_quantize_q8_K). */
__global__ void picolm_iq6_k_q8_K_matmul_tiled(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* IQ6_K x Q8_K DP4A-tile GEMM; bit-identical to the *_tiled version. grid ((O+7)/8, (S+7)/8), 256 threads. */
__global__ void picolm_iq6_k_q8_K_matmul_dp4a(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* Q6_K x Q8_K tiled + DP4A-tile GEMM (no tensor cores), bit-identical. */
__global__ void picolm_q6_k_q8_K_matmul_tiled(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q6_k_q8_K_matmul_dp4a(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* Q2_K / Q3_K / Q5_K x Q8_K tiled + DP4A-tile GEMM (no tensor cores).*/
__global__ void picolm_q2_k_q8_K_matmul_tiled(float *y, const int8_t *xq, const float *xd, const int16_t *xbs, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q3_k_q8_K_matmul_tiled(float *y, const int8_t *xq, const float *xd, const int16_t *xbs, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q5_k_q8_K_matmul_tiled(float *y, const int8_t *xq, const float *xd, const int16_t *xbs, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q2_k_q8_K_matmul_dp4a(float *y, const int8_t *xq, const float *xd, const int16_t *xbs, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q3_k_q8_K_matmul_dp4a(float *y, const int8_t *xq, const float *xd, const int16_t *xbs, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q5_k_q8_K_matmul_dp4a(float *y, const int8_t *xq, const float *xd, const int16_t *xbs, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q4_k_q8_K_matmul_tiled(float *y, const int8_t *xq, const float *xd, const int16_t *xbs, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_q4_k_q8_K_matmul_dp4a(float *y, const int8_t *xq, const float *xd, const int16_t *xbs, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* Q8_0 x Q8_0 GEMM without IMMA; bit-identical to _tiled. grid ((O+7)/8, (S+7)/8), 256 threads. */
__global__ void picolm_q8_q8_matmul_dp4a(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* Q4_0 / IQ4_NL x Q8_0 DP4A-tile GEMM; bit-identical to the *_tiled versions. grid ((O+7)/8, (S+7)/8), 256 threads. */
__global__ void picolm_q4_0_q8_matmul_dp4a(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
__global__ void picolm_iq4nl_q8_matmul_dp4a(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* Q8_0 x Q8_0 GEMM on Volta tensor cores (f32, ~3e-7). grid ((O+63)/64, (S+127)/128), 128 threads. */
/* Sums split-K partials part[splits][S][O] into y (row stride ys). */
__global__ void picolm_splitk_reduce(float *y, const float *part, int splits, int S, int O, int ys);
__global__ void picolm_q8_q8_matmul_hmma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* IQ6_K x Q8_K GEMM on Volta tensor cores (prefill). xq/xd from picolm_quantize_q8_K.
 * grid ((O+63)/64, (S+127)/128), 128 threads. */
__global__ void picolm_iq6_k_q8_K_matmul_hmma(float *y, const int8_t *xq, const float *xd, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* Q4_K/Q5_K/Q6_K (qtype 12/13/14) x Q8_K GEMM on Volta tensor cores (prefill); xbs = Q8_K bsums.
 * grid ((O+63)/64, (S+127)/128), 128 threads. gridDim.z > 1 = split-K over super-blocks
 * (partials into y + z*S*ys, picolm_splitk_reduce). Returns 0 for any other qtype. */
int picolm_kq_q8_K_matmul_hmma_launch(int qtype, dim3 grid, gpuStream_t stream, float *y, const int8_t *xq, const float *xd, const int16_t *xbs, const void *weights, int S, int I, int O, int row_bytes, int y_stride);
/* Volta prefill, dense fp16 path (picolm_h16_gemm_volta): weights dequantised to
 * fp16 once per call, activations converted to fp16, one tensor-core GEMM.
 * qtype: Q8_0/Q4_K/Q5_K/Q6_K/IQ3_S/IQ2_XXS/IQ2_XS/IQ3_XXS/IQ4_NL/IQ2_S. */
int picolm_h16_supported(int qtype);
int picolm_h16_block(int qtype);            /* values per quant block: 32 for Q8_0/IQ4_NL, else 256 */
int picolm_dequant_f16_launch(gpuStream_t stream, __half *dst, const void *weights, int qtype, int I, int O, int row_bytes);
int picolm_h16_gemm_launch(gpuStream_t stream, float *y, const __half *W, const __half *X, const float *xscale,
                           int S, int I, int O, int ys);
int picolm_f32_to_f16_launch(gpuStream_t stream, __half *dst, float *xscale, const float *x, int S, int I, int x_stride);
/* glm4moe decode: sigmoid router with expert bias (top-K into ids/weights and the
 * GEMV weight tables) and the float-activation IQ GEMVs for resident experts. */
int picolm_moe_topk_sig_launch(gpuStream_t stream, const float *logits, const float *bias, int NE, int K, float scale,
                               int norm, int *ids, float *w, float *sg, const uint8_t *bg, const uint8_t *bu,
                               const uint8_t *bd, size_t gs, size_t ds, const void **tab_gu, const void **tab_d);
int picolm_iq_gemv_moe_launch(int qt, gpuStream_t stream, float *y, const float *x, const void *const *wtab,
                              int I, int O, int row_bytes, int S, int x_shared);
/* Dense IQ GEMV (decode, one token, float x): y[O] = W x. 0 when not covered. */
int picolm_iq_f32_gemv_launch(int qt, gpuStream_t stream, float *y, const float *x, const void *w, int I, int O, int row_bytes);
/* tiles != NULL: grouped MoE GEMM, grid.y = number of tiles {expert, s0, s1} (the rows
 * are expert-grouped (token, k) pairs, the weights the expert's slice expert_stride apart). */
int picolm_kq_q8_K_matmul_hmma_grouped_launch(int qtype, dim3 grid, gpuStream_t stream, float *y, const int8_t *xq, const float *xd, const int16_t *xbs, const void *weights, int S, int I, int O, int row_bytes, int y_stride, const int *tiles, size_t expert_stride);

__global__ void picolm_q8_q8_matmul_imma(float *y, const int8_t *xq, const float *xd,
                                          const void *weights, int S, int I, int O,
                                          int row_bytes, int y_stride);

__global__ void picolm_q8_q8_matmul_imma_w16(float *y, const int8_t *xq, const float *xd,
                                              const void *weights, int S, int I, int O,
                                              int row_bytes, int y_stride);

/* Phase 7: Fused RMSNorm + Quantize kernel.
 * Replaces separate RMSNorm + quantize kernels, eliminating F32 bxb buffer.
 * Grid: [S] (one block per row), Block: 256 threads. */
__global__ void picolm_rmsnorm_quantize_q8_0_kernel(int8_t *qs_out, float *d_out,
                                                     const float *x, const float *weight,
                                                     int dim, float eps, int S, int x_stride);

/* Phase 8: Shared-memory staged IMMA W16.
 * 64 threads/block (2 warps), 32x16 output tiles.
 * Weights staged in shared memory, reused across 32 output rows.
 * Dynamic shared memory: 16 * GPU_BLOCK_Q8_0_SIZE bytes (~544B). */
__global__ void picolm_q8_q8_matmul_imma_smw16(float *y, const int8_t *xq, const float *xd,
                                                const void *weights, int S, int I, int O,
                                                int row_bytes, int y_stride);

/* Phase 6 (abandoned): see backend_gpu_kernels.cu for details.
 * PICOLM_ASYNC_SLOT_BYTES kept for backwards compat in dispatch dead-code. */
#ifndef PICOLM_ASYNC_SLOT_BYTES
#define PICOLM_ASYNC_SLOT_BYTES 1536u
#endif

/* Phase 4: Fused QKV IMMA kernel (CUDA sm_80+).
 * Single kernel for Q+K+V projections sharing activation reads.
 * Grid: [(max(Oq,Ok,Ov)+7)/8, (S+15)/16], Block: 32 threads. */
__global__ void picolm_q8_q8_matmul_imma_qkv(float *bq, float *bk, float *bv,
                                              const int8_t *xq, const float *xd,
                                              const void *weights_q, const void *weights_k,
                                              const void *weights_v,
                                              int S, int I,
                                              int Oq, int Ok, int Ov,
                                              int row_bytes,
                                              int ys_q, int ys_kv);

/* FP16 tiled matmul: loads FP16 weight rows into shared memory once per tile.
 * FP32 activations, FP16 weights, FP32 output. */
__global__ void picolm_f16_f16_matmul_tiled(float *y, const float *x, const uint16_t *w,
                                             int S, int I, int O, int row_bytes, int y_stride);

/* BF16 tiled matmul: same tiling, BF16 weights -> FP32 output. */
__global__ void picolm_bf16_f32_matmul_tiled(float *y, const float *x, const uint16_t *w,
                                              int S, int I, int O, int row_bytes, int y_stride);

/* ---- silu_mul kernel ----
 * Element-wise: gate[i] = gate[i] / (1 + exp(-gate[i])) * up[i] */

__global__ void picolm_silu_mul(float *gate, const float *up, size_t n);

/* gate = silu(gate) * up and its Q8_K / Q8_0 quantisation in one launch,
 * bit-identical to picolm_silu_mul + picolm_quantize_q8_K / _q8_0.
 * Grids as the plain quantisers: (I/256, S) x 256 and (I/32, S) x 32. */
__global__ void picolm_silu_mul_quantize_q8_K(float *d_out, int8_t *qs_out, int16_t *bsums_out,
                                              float *gate, const float *up, int I, int S);
__global__ void picolm_silu_mul_quantize_q8_0(int8_t *qs_out, float *d_out, float *gate, const float *up, int I, int S);

/* ================================================================
 * Phase 1: GPU-resident KV cache + attention kernels
 * ================================================================ */

/* Phase 1.5: no store kernel needed. The CPU-side KV cache row layout
 * ([kv_head][head_dim] contiguous FP16) is byte-identical to the device
 * layout, so storing is a single gpuMemcpyAsync -- see
 * picolm_gpu_kv_store_rows() in the host API section below. This replaces
 * the old picolm_gpu_kv_store_kernel / picolm_gpu_kv_store_batch_kernel,
 * which cost one launch per (position, kv_head) and dominated prefill
 * time (O(n_tokens * n_kv_heads) launches for a handful of FP16 elements
 * each).
 *
 * ---- Decode attention kernel ----
 * One thread block per KV head. Within each block, kv_mul warps (or thread
 * groups) process the kv_mul query heads that share this KV head.
 *
 * Shared memory: holds one KV position's K and V (head_dim FP16 each).
 * Each query-head group maintains its own online-softmax state in registers.
 *
*/

/* ---- Decode attention kernel (one thread block per KV head,
 * processes all kv_mul Q heads, loop over positions, shared mem K/V) ----
 *
 * Architecture: each block handles one KV head and its kv_mul grouped Q heads.
 * Shared memory holds one KV position's K and V vectors.
 * A tree reduce accumulates partial dot products across threads.
 * Thread 0 performs the online-softmax update and V accumulation.
 *
 * Shared memory: [K:head_dim u16][V:head_dim u16][reduce:256 float]
 * The reduce area is oversized (256 floats = 1KB) to handle the tree reduce.
 * For head_dim=128, kv_mul=8: 256+256+1024 = 1536 bytes. */

/* Rewritten: the previous version had every thread declare and
 * zero-init a private acc[8][256] float array (8KB/thread) -- far
 * beyond the register file, so it spills to local memory, and it's
 * done redundantly by all n_threads threads even though only thread 0
 * ever used its own copy for the actual accumulation (which then ran
 * serially on thread 0 alone, 255 threads idling at the barrier every
 * position). Measured at 894.6us avg vs a ~3us KV-bytes-read bandwidth
 * floor at pos=200 -- ~300x off, consistent with this being the actual
 * cost driver rather than genuine attention compute.
 *
 * Fix: one shared-memory accumulator [kv_mul][head_dim], written once
 * (cooperative zero-init), and the per-position update parallelized
 * across all threads (grid-stride over head_dim) instead of a thread-0
 * serial loop. The online-softmax branch decision is still a scalar
 * computed by thread 0 (cheap), broadcast via two shared scalars
 * (rescale, weight) so the unified update
 *   acc[d] = acc[d]*rescale + weight*v[d]
 * covers both softmax-update branches without duplicating the loop. */

__global__ void picolm_gpu_attention_decode_kernel( float *xb_out, const float *q_dev, const uint16_t *kv_k, const uint16_t *kv_v, int layer_ordinal, int pos, int n_heads, int n_kv_heads, int head_dim, int max_seq_len, size_t kv_pos_stride_bytes, size_t kv_head_stride_bytes, size_t kv_head_stride_v_bytes, int n_swa, int kv_type);

/* ---- Split-K decode attention ----
 * The shared-memory rewrite above fixed the accumulator bug, but grid =
 * n_kv_heads (likely ~8 blocks total) still massively underutilizes the
 * GPU's SM count, especially as context grows and each block serially
 * walks more positions. This splits the KV range across multiple blocks
 * per KV head (grid.y = n_splits), each producing a partial online-
 * softmax state, merged by a second small kernel -- standard
 * "flash-decoding" pattern for GQA decode with few KV heads.
 *
 * NOTE: unlike every other attention kernel change this session, this
 * is NOT expected to be bit-exact with the single-pass kernel. Merging
 * partials involves re-scaling by exp(local_max - global_max) in a
 * different summation order than the single serial pass -- floating
 * point addition isn't associative, so tiny (sub-ULP-accumulation-scale)
 * differences are expected and fine. Validate against the existing
 * PICOLM_DBG_ATTN/PICOLM_DBG_PIPELINE tolerance (1e-2/1e-3), not for
 * exact equality -- a nonzero-but-below-threshold diff here is correct
 * behavior, not a regression. */
/* The split count is capped so the per-head partial buffers stay small:
 * n_heads * n_splits * (head_dim + 2) floats = 3.2 MB at 128 splits for the
 * 27B (24 heads, head_dim 256), i.e. nothing. The old cap of 32 was the real
 * bottleneck at long context: at 9848 keys it left chunk=308 and only
 * n_kv_heads*32 = 128 blocks, which on a 128-SM card is one block per SM with
 * each block serially scanning 308 keys. Decode attention then took 4.44 ms
 * per call and 68% of the whole decode token, vs 0.22 ms at short context.
 * A larger cap lets the chunk (and therefore the serial dependency chain per
 * block) stay bounded as context grows. */
#define ATTN_DECODE_MAX_SPLITS 512
#define ATTN_DECODE_MIN_CHUNK  16  /* Lower threshold to avoid online softmax underflow for small head_dim models */
/* Target keys per split. n_splits is derived from this, then clamped to
 * [1, ATTN_DECODE_MAX_SPLITS]. Larger context therefore means more blocks
 * rather than longer serial scans. */
#define ATTN_DECODE_TARGET_CHUNK 64
/* Decode attention, warp per key: split-K partials for the merge kernel.
 * Launches picolm_gpu_attention_decode_warp_kernel<G, DPL> on grid
 * (n_kv_heads, n_splits), 128 threads; 0 if kv_mul > 8 or head_dim is not
 * 64/128/256. F16, Q8_0, Q4_0, TQ3 or TQ4 KV cache. */
int picolm_gpu_attention_decode_warp_launch(dim3 grid, gpuStream_t stream,
    float *partial_max, float *partial_sum, float *partial_acc, const float *q_dev,
    const uint16_t *kv_k, const uint16_t *kv_v, int layer_ordinal, int pos,
    int n_heads, int n_kv_heads, int head_dim, int max_seq_len,
    size_t kv_pos_stride_bytes, size_t kv_head_stride_bytes, size_t kv_head_stride_v_bytes,
    int n_splits, int chunk_size, int n_swa, int kv_type,
    int t_lo, int t_hi, int n_splits_total, int split_off,
    size_t kv_pos_stride_v_bytes, int kv_type_v);
/* Tile decode attention: all KV types 0..4, returns 0 if the shape is not instantiated. */
int picolm_gpu_attention_decode_tile_launch(dim3 grid, gpuStream_t stream,
    float *partial_max, float *partial_sum, float *partial_acc, const float *q_dev,
    const uint16_t *kv_k, const uint16_t *kv_v, int layer_ordinal, int pos,
    int n_heads, int n_kv_heads, int head_dim, int max_seq_len,
    size_t kv_pos_stride_bytes, size_t kv_head_stride_bytes, size_t kv_head_stride_v_bytes,
    int n_splits, int chunk_size, int n_swa, int kv_type,
    int t_lo, int t_hi, int n_splits_total, int split_off,
    size_t kv_pos_stride_v_bytes, int kv_type_v);


/* Partial state layout (flat float buffer, sized by the host wrapper):
 *   partial_max: [n_heads][n_splits]
 *   partial_sum: [n_heads][n_splits]
 *   partial_acc: [n_heads][n_splits][head_dim]
 * index(kv_h, split, g) = (kv_h * n_splits + split) * kv_mul + g */

__global__ void picolm_gpu_attention_decode_split_kernel( float *partial_max, float *partial_sum, float *partial_acc, const float *q_dev, const uint16_t *kv_k, const uint16_t *kv_v, int layer_ordinal, int pos, int n_heads, int n_kv_heads, int head_dim, int max_seq_len, size_t kv_pos_stride_bytes, size_t kv_head_stride_bytes, size_t kv_head_stride_v_bytes, int n_splits, int chunk_size, int n_swa, int kv_type, int t_lo, int t_hi, int n_splits_total, int split_off, size_t kv_pos_stride_v_bytes, int kv_type_v);

/* Merges n_splits partial states per KV head via the standard online-
 * softmax merge rule, writes final normalized output. Grid = n_kv_heads. */

__global__ void picolm_gpu_attention_decode_merge_kernel( float *xb_out, const float *partial_max, const float *partial_sum, const float *partial_acc, int n_heads, int n_kv_heads, int head_dim, int n_splits);

/* ---- Prefill tiled attention kernel ----
 * Processes one (query_head, token_tile) pair.
 * Tiled over KV positions with online-softmax merge.
 *
 * Grid: [n_heads, ceil(n_tokens / TOKEN_TILE)]
 * Each block handles one head and one tile of query tokens.
 * Inner loop tiles over KV positions. */
#define ATTN_TILE_K 32
#define ATTN_TILE_Q 32

/* FP32 K/V variant: reads K/V as FP32 instead of FP16 from KV cache.
 * Identical algorithm to picolm_gpu_attention_prefill_kernel but takes
 * FP32 K/V buffers with layout [pos][kv_head][head_dim]. */

__global__ void picolm_gpu_attention_prefill_f32kv_kernel( float *xb_out,  const float *q_dev,  const float *kv_k,  const float *kv_v,  int start_pos, int n_tokens, int n_heads, int n_kv_heads, int head_dim, int tile_q, int n_swa);


__global__ void picolm_gpu_attention_prefill_kernel( float *xb_out,  const float *q_dev,  const uint16_t *kv_k,  const uint16_t *kv_v,  int layer_ordinal, int start_pos, int n_tokens, int n_heads, int n_kv_heads, int head_dim, int max_seq_len, size_t kv_pos_stride_bytes, size_t kv_head_stride_bytes, size_t kv_head_stride_v_bytes, int tile_q, int n_swa, int kv_type);

/* Warp/wavefront-group scalar attention prefill: default scalar path on
 * both HIP and CUDA. Same algorithm and same bit-exact CPU-matching
 * summation order as picolm_gpu_attention_prefill_kernel, but with the
 * block-wide 128-thread tree-reduce + syncthreads-per-KV-position replaced
 * by independent 32-lane subgroup reductions -- see backend_gpu_kernels.cu
 * for the correctness argument (why the two reductions are bit-identical).
 * Legacy block-wide-reduce kernel available via PICOLM_ATTN_SLOW_SCALAR=1. */
#define ATTN_WARPGRP_SIZE 32
/* Volta tensor-core attention prefill: head_dim 128, F16/Q8_0/Q4_0 KV cache.
 * grid (n_heads, (n_tokens+63)/64), 128 threads, static shared memory. */
__global__ void picolm_gpu_attention_prefill_hmma_kernel(
    float *xb_out, const float *q_dev, const uint16_t *kv_k, const uint16_t *kv_v,
    int layer_ordinal, int start_pos, int n_tokens, int n_heads, int n_kv_heads, int max_seq_len,
    size_t kv_pos_stride_bytes, size_t kv_head_stride_bytes, size_t kv_head_stride_v_bytes, int n_swa, int kv_type);
__global__ void picolm_gpu_attention_prefill_warpgrp_kernel( float *xb_out,  const float *q_dev,  const uint16_t *kv_k,  const uint16_t *kv_v,  int layer_ordinal, int start_pos, int n_tokens, int n_heads, int n_kv_heads, int head_dim, int max_seq_len, size_t kv_pos_stride_bytes, size_t kv_head_stride_bytes, size_t kv_head_stride_v_bytes, int tile_q, int n_swa, int kv_type);

/* dot2 variant: same signature, only defined when FAST_FP16_AVAILABLE
 * (see backend_gpu_common.cuh). Not bit-exact -- see kernel comment in
 * backend_gpu_kernels.cu. Declared unconditionally here so host dispatch
 * code compiles on all platforms; guard the *call site*, not this
 * declaration, with #ifdef GPU_FP16_DOT2_AVAILABLE. */
/* Always declare for cudafe stub generation (body is conditional). */
extern __global__ void picolm_gpu_attention_prefill_warpgrp_dot2_kernel( float *xb_out,  const float *q_dev,  const uint16_t *kv_k,  const uint16_t *kv_v,  int layer_ordinal, int start_pos, int n_tokens, int n_heads, int n_kv_heads, int head_dim, int max_seq_len, size_t kv_pos_stride_bytes, size_t kv_head_stride_bytes, size_t kv_head_stride_v_bytes, int tile_q, int n_swa, int kv_type);

/* FP16 Tensor Core Flash Attention 2 Prefill kernel.
 * Uses mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 for Q@K scoring.
 * NOT bit-exact with scalar kernel. head_dim must be multiple of 16. */
#define FA2_TILE_Q 16
#ifdef PICOLM_IMMA_W16
#define FA2_TILE_K 32
#else
#define FA2_TILE_K 16
#endif

__global__ void picolm_gpu_attention_prefill_fa2_kernel(
    float *xb_out, const float *q_dev,
    const uint16_t *kv_k, const uint16_t *kv_v,
    int layer_ordinal, int start_pos, int n_tokens,
    int n_heads, int n_kv_heads, int head_dim, int max_seq_len,
    size_t kv_pos_stride_bytes, size_t kv_head_stride_bytes, size_t kv_head_stride_v_bytes, int n_swa, int kv_type);

/* FA3 prefill attention: tensor-core QK^T and P@V, O accumulator in registers
 * (kernel + design notes in backend_gpu_attn_fa3.cuh). head_dim 64/128/256, KV
 * cache F16/Q8_0/Q4_0 with K and V independent (kt/vt = 0/1/2), causal with an
 * optional sliding window. Needs sm_80+. Returns 1 if it launched, 0 if the
 * shape/format/alignment is unsupported or does not fit in shared memory, in
 * which case the caller must use another kernel. NOT bit-identical to the CPU
 * reference (P is rounded to fp16); validate with tolerance. */
int picolm_gpu_attention_prefill_fa3_launch(
        gpuStream_t stream, float *out, const float *q, const void *kv_k, const void *kv_v,
        int layer_ordinal, int start_pos, int n_tokens, int n_heads, int n_kv_heads,
        int head_dim, int max_seq_len,
        size_t k_pos_stride, size_t k_head_stride, size_t v_pos_stride, size_t v_head_stride,
        int n_swa, int kt, int vt);
/* Span variant for KV streaming (see the definition in backend_gpu_kernels.cu). span_lo < 0 == the call above. */
int picolm_gpu_attention_prefill_fa3_launch_ex(
        gpuStream_t stream, float *out, const float *q, const void *kv_k, const void *kv_v,
        int layer_ordinal, int start_pos, int n_tokens, int n_heads, int n_kv_heads,
        int head_dim, int max_seq_len,
        size_t k_pos_stride, size_t k_head_stride, size_t v_pos_stride, size_t v_head_stride,
        int n_swa, int kt, int vt,
        int span_lo, int span_hi, float *wstate, int wflags);

/* Prefill GEMM Y[s][o] = sum_k X[s][k] * W[o][k] for quantised weights, fp16 tensor cores with fp32
 * accumulation (kernel + design notes in backend_gpu_gemm_f16.cuh). fmt: 5 = Q5_K, 6 = Q6_K,
 * 8 = Q8_0. x is fp32 [S][I] (stride x_stride floats, 0 = I), y fp32 [S][O] (stride y_stride, 0 = O).
 * Needs sm_80+. Returns 1 if it launched, 0 if the shape/format/alignment is unsupported or does
 * not fit in shared memory, in which case the caller must use another kernel. NOT bit-identical to
 * the int8 kernels (no activation quantisation: more accurate). */
int picolm_gpu_gemm_f16_launch(gpuStream_t stream, int fmt, float *y, const float *x, const void *w,
                               int S, int I, int O, size_t row_bytes, int x_stride, int y_stride);

/* ---- SSM alpha/beta batched vec_dot kernel ----
 * Each thread block handles one head. Weights: column-major
 * [dim, n_heads], each column is a quantized row.
 *
 * Thread-0 sequential accumulation to bit-match the CPU scalar
 * reference (model.c ssm_forward, steps 9-10). IMPORTANT: for
 * Q8_0/Q4_0-weight heads the CPU reference does NOT multiply the raw
 * float activation against the dequantized weight -- it quantizes xb
 * to Q8_0 ONCE per token (quantize_row_q8_0) and reuses that quantized
 * copy for every head's dot product via vec_dot_q8_0_q8_0_deltas
 * (Q8_0 weights) or vec_dot_q4_0_q8_0 (Q4_0 weights), both of which are
 * genuine int8 x int8 MACs. Multiplying the un-quantized float x
 * against the dequantized weight (the previous version of this kernel,
 * and thread-0 across accumulation order alone) is a DIFFERENT,
 * strictly more precise computation than what the CPU actually does,
 * and will not reproduce the CPU's output bit-for-bit -- the int8
 * round-trip on x is lossy and that lossiness is part of the reference.
 * We replicate that quantization here, redundantly once per head-block
 * (dim is at most a few thousand elements, this is cheap relative to
 * the model as a whole), so the GPU path takes the same lossy path the
 * CPU does. Only the F32 weight case multiplies against x directly,
 * matching vec_dot_f32_f32's scalar fallback. */
#define PICOLM_SSM_VECDOT_MAX_DIM 8192


__global__ void picolm_ssm_vecdot_kernel(float *out, const float *x, const void *weights, gguf_type_t qtype, int dim, int n_v_heads, int row_bytes, const int *head_map);

#define VEC_WARP_HEADS 1   /* was 4: 8 blocks for 32 heads; each warp computes the same either way */

/* Warp-per-head variant of the above. Same result to within summation order;
 * launch with VEC_WARP_HEADS warps (128 threads) per block and grid =
 * ceil(n_v_heads / VEC_WARP_HEADS). The serial kernel above leaves 255 of
 * every 256 threads idle and was measured at 4.6 GB/s. */
__global__ void picolm_ssm_vecdot_warp_kernel(float *out, const float *x, const void *weights, gguf_type_t qtype, int dim, int n_v_heads, int row_bytes, const int *head_map);

/* Batched-over-tokens version of the above: identical per-(token,head)
 * computation (including the same redundant per-block re-quantization
 * of x into Q8_0 -- kept for simplicity/correctness parity with the
 * per-token kernel; x is small enough that this isn't the bottleneck).
 * x is [n_tokens][dim], out is [n_tokens][n_v_heads]. */

__global__ void picolm_ssm_vecdot_batch_kernel(float *out, const float *x, const void *weights, gguf_type_t qtype, int dim, int n_v_heads, int n_tokens, int row_bytes, const int *head_map, int in_stride, int out_stride);

/* Batched warp-per-(head,token) variant: 32 lanes split dim, butterfly reduce.
 * The scalar version isolates each dot on one thread with 255 idle. */
#define VECB_WARPS 8
__global__ void picolm_ssm_vecdot_batch_warp_kernel(float *out, const float *x, const void *weights, gguf_type_t qtype, int dim, int n_v_heads, int n_tokens, int row_bytes, const int *head_map, int in_stride, int out_stride);

/* ---- SSM causal conv1d + state shift (fused) ----
 * Direct port of the CPU reference (ssm_forward, conv1d section): for
 * each channel co, sum d_conv taps (d_conv-1 from history in
 * conv_state, the newest tap from new_input), SiLU-activate, then
 * shift conv_state left and append new_input as the newest row.
 *
 * Embarrassingly parallel across conv_dim channels -- each thread
 * owns one channel end-to-end (read old state, compute, write output,
 * shift its own channel's history), no shared memory, no
 * synchronization needed at all. Genuinely new: no GPU conv1d existed
 * before this (CPU always did this step). */

__global__ void picolm_gpu_ssm_conv1d_kernel(float *conv_output, float *conv_state, const float *new_input, const float *conv1d_w, int conv_dim, int d_conv);

/* Host wrapper is below, after helper functions (find_ctx, gpu_ok, select_ctx).
 * See picolm_gpu_ssm_conv1d_dev definition further down. */

/* ---- SSM causal conv1d + state shift, BATCHED over tokens ----
 * Same computation as picolm_gpu_ssm_conv1d_kernel above, called
 * conceptually n_tokens times in sequence -- but each channel-thread
 * keeps its own small history window in registers across all n_tokens
 * instead of round-tripping through conv_state in global memory once
 * per token. conv_state is read once at the start and written once at
 * the end. d_conv is always small in practice (4 is typical for this
 * family of models); PICOLM_SSM_CONV_MAX_D_CONV is a generous cap --
 * the host wrapper below refuses to dispatch (returns 0, caller falls
 * back to the CPU/per-token path) if d_conv exceeds it, rather than
 * silently truncating history.
 *
 * Bit-exact with the per-token kernel run n_tokens times: hist[] is
 * updated with the identical shift-then-append order conv_state itself
 * would be, and the tap sum is accumulated in the identical order
 * (d=0..n_state_rows-1 then the new-sample tap), so this produces the
 * same float sequence, not just a mathematically equivalent one. */
#define PICOLM_SSM_CONV_MAX_D_CONV 16


__global__ void picolm_gpu_ssm_conv1d_batch_kernel(float *conv_output,  float *conv_state,  const float *new_input,  const float *conv1d_w,  int conv_dim, int d_conv, int n_tokens, int stride);

/* Host wrapper for the batched conv1d kernel is below, next to
 * picolm_gpu_ssm_conv1d_dev, for the same reason (needs find_ctx/gpu_ok). */

/* ---- SSM recurrence kernel ----
 *
 * One thread block per head, 256 threads per block.
 * Each head independently processes its d_state x d_state state block.
 * d_state can be up to 256 -> d_state^2 = 65536 elements.
 *
 * Steps per head:
 * 1. Decay: state *= gate_exp
 * 2. sk = state @ k (matrix-vector)
 * 3. d = (v - sk) * beta
 * 4. state += k * d^T (outer product)
 * 5. output = state @ q (matrix-vector), written dim-major
 */

/* ---- Warp-shuffle SSM recurrence kernel ----
 *
 * Row-parallel: each warp processes one row of the d_state x d_state
 * state matrix. Lanes within the warp distribute columns, and warp
 * shuffles perform the matvec reduction.
 *
 * Grid: (n_v_heads, 1, d_state/num_warps)
 * Block: (GPU_WARP_SIZE, num_warps, 1)
 * On CUDA (warp=32): block=(32,4,1)=128 threads, grid.z=32 for d_state=128
 * On HIP/gfx906 (wave=64): block=(64,4,1)=256 threads, grid.z=32 for d_state=128
 *
 * No shared memory, no syncthreads. All state in registers + warp shuffles.
 *
 * XOR shuffle: handled by gpu_shfl_xor_sync() wrapper, not via macro,
 * because HIP's __shfl_xor has different signature than CUDA's
 * __shfl_xor_sync. ROCm 6.x hipShflXorSync is only available when
 * HIP_ENABLE_WARP_SYNC_BUILTINS is defined. */

#if !defined(__HIP__)
__device__ inline float
gpu_shfl_xor_sync(float var, int laneMask, int width) {
    return __shfl_xor_sync(0xffffffff, var, laneMask, width);
}
#else
__device__ inline float
gpu_shfl_xor_sync(float var, int laneMask, int width) {
    return __shfl_xor(var, laneMask, width);
}
#endif

template <int warp_size>
__device__ inline float
picolm_warp_reduce_sum(float val) {
    for (int offset = warp_size / 2; offset > 0; offset >>= 1) {
        val += gpu_shfl_xor_sync(val, offset, warp_size);
    }
    return val;
}

/* NOTE (2026-08-11): This kernel was previously (32 lanes = 32 disjoint
 * column-blocks, one row per warp, XOR-shuffle tree reduction over all
 * 32 partials) row-parallel but used a completely different summation
 * tree from the CPU NEON reference (picolm_ssm_recurrence_kernel below):
 * NEON accumulates 4 *strided* partial sums (columns cb+0, cb+4, cb+8...
 * go into s0; cb+1,cb+5,... into s1; etc.) via serial fmaf, then combines
 * with exactly two pairwise adds: (s0+s1)+(s2+s3). A 32-wide tree over
 * differently-grouped partials is bit-different from that, and the
 * ~1e-7 per-row error it introduces compounds over 48 SSM layers into
 * wrong hidden states (see ssm_recurrence_verify.c / ssmreport.txt in
 * project notes -- gpu_fp64 vs cpu_neon was ALSO ~1.7e-7 off, proving
 * this is an order-of-operations mismatch, not a precision one).
 *
 * Fixed design: instead of 32 lanes cooperating on one row, split the
 * warp into GROUPS_PER_WARP groups of exactly 4 lanes each and give
 * every group its own row. Within a group, sub-lane `sub` (0..3) plays
 * the role of the CPU's s{sub} accumulator: it strides over columns
 * `vv*4 + sub` for vv in [0, S_v/4), doing the *same sequence* of fmaf
 * calls in the *same order* as the CPU loop. The two-step XOR-shuffle
 * reduction below (mask 1, then mask 2, both width-4) computes exactly
 * (s0+s1)+(s2+s3): float addition is commutative bit-for-bit (only
 * associativity/grouping affects rounding), so pairing lane 0 with lane
 * 1 first (mask=1) and then combining with the {2,3} pair (mask=2)
 * reproduces the CPU's exact grouping in every one of the 4 lanes.
 * This is bit-exact with the thread-0 kernel/CPU NEON path while still
 * processing GROUPS_PER_WARP rows concurrently per warp (8x on a
 * 32-wide warp) instead of thread-0's single-row-at-a-time serial loop
 * over all S_v rows in one thread.
 *
 * MUST be re-validated against ssm_recurrence_verify.c (gpu_fixed_step)
 * on real hardware before this dispatches in production -- this rewrite
 * has not been compiled/run on a GPU in this session. */
template <int S_v>
__global__ void
picolm_ssm_recurrence_warp_kernel(float *state,
                                   const float *q_conv,
                                   const float *k_conv,
                                   const float *v_conv,
                                   const float *gate_exp,
                                   const float *beta,
                                   float *ssm_output,
                                   int n_v_heads, int repeat) {
    constexpr int GROUP = 4;
    constexpr int GROUPS_PER_WARP = GPU_WARP_SIZE / GROUP;
    constexpr int d4 = S_v / GROUP;

    const int head = gpuBlockIdx_x;
    const int lane = gpuThreadIdx_x;
    const int group_in_warp = lane / GROUP;
    const int sub = lane % GROUP;
    const int row = (gpuBlockIdx_z * gpuBlockDim_y + gpuThreadIdx_y) * GROUPS_PER_WARP
                     + group_in_warp;
    if (head >= n_v_heads || row >= S_v) return;

    const int kh = head / repeat;
    const float ge = gate_exp[head];
    const float bh = beta[head];

    float *st = state + (size_t)head * S_v * S_v + (size_t)row * S_v;
    const float *khv = k_conv + (size_t)kh * S_v;
    const float *qh  = q_conv + (size_t)kh * S_v;
    const float v0 = v_conv[(size_t)head * S_v + row];

    float s_acc = 0.0f;
    for (int vv = 0; vv < d4; vv++) {
        int c = vv * GROUP + sub;
        float r = st[c] * ge;
        st[c] = r;
        s_acc = fmaf(r, khv[c], s_acc);
    }
    float t1 = s_acc + gpu_shfl_xor_sync(s_acc, 1, GROUP);
    float sk_row = t1 + gpu_shfl_xor_sync(t1, 2, GROUP);

    const float dv = (v0 - sk_row) * bh;

    float o_acc = 0.0f;
    for (int vv = 0; vv < d4; vv++) {
        int c = vv * GROUP + sub;
        float r = fmaf(khv[c], dv, st[c]);
        st[c] = r;
        o_acc = fmaf(r, qh[c], o_acc);
    }
    float u1 = o_acc + gpu_shfl_xor_sync(o_acc, 1, GROUP);
    float out_row = u1 + gpu_shfl_xor_sync(u1, 2, GROUP);

    if (sub == 0) {
        ssm_output[(size_t)row * n_v_heads + head] = out_row;
    }
}

/* Old thread-0 kernel (fallback for unsupported d_state values):
 * One thread block per head, 256 threads per block.
 */

__global__ void picolm_ssm_recurrence_kernel(float *state, const float *q_conv, const float *k_conv, const float *v_conv, const float *gate_exp, const float *beta, float *ssm_output, int n_v_heads, int d_state, int head_v_dim, int repeat);

/* ---- w4a16_matmul kernel (Tensor Core path) ----
 *
 * NVIDIA: WMMA via nvcuda::wmma namespace (sm_70+, CUDA 10+)
 * AMD: hipWMMA via wmma namespace (gfx940+, ROCm 6.x)
 *
 * On chips without Tensor Cores (e.g. gfx906, sm_60), these kernels
 * are simply not compiled. picolm_gpu_w4a16_mlp() returns 0 and the
 * caller falls back to quant_matmul.
 *
 * Four warps share one A tile and compute 16x64 outputs.
 * Grid: [ceil(N/64), ceil(M/16)], Block: 256 threads (4 warps)
 *
 * Weights are in GGUF block_q4_0 format (18 bytes per 32 values).
 * Dequant on-the-fly to FP16 for the WMMA B tile.
 */

/* HIP WMMA: only on CDNA2+ (gfx940, gfx941, gfx942). gfx906/908 have no WMMA.
 * The hip/wmma/wmma.h header is only available in ROCm >= 6.4. On older
 * ROCm releases WMMA is silently disabled so the non-WMA path is used. */
#ifdef __HIP_DEVICE_COMPILE__
#if defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__)
#ifdef __has_include
#if __has_include(<hip/wmma/wmma.h>)
#define PICOLM_GPU_WMMA_AVAILABLE 1
#include <hip/wmma/wmma.h>
#endif
#endif
#endif
#endif

/* CUDA WMMA: sm_70+ (Volta and newer)
 * Guard must exclude host compilation phase to avoid CUDAFE stub generation
 * failures (wmma types are device-only). Host gets a forward declaration. */
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
#define PICOLM_GPU_WMMA_AVAILABLE 1
#endif

/* Forward declarations for host compilation (stubs only, no body) */
#ifndef PICOLM_GPU_WMMA_AVAILABLE
__global__ void picolm_w4a16_matmul(float *y, const float *x, const void *weights, int M, int K, int N, int block_size);
__global__ void picolm_w4a16_gate_up(float *gate, float *up, const float *x, const void *gate_weights, const void *up_weights, int M, int K, int N, int block_size);
#else /* PICOLM_GPU_WMMA_AVAILABLE */
/* WMMA kernel definitions stay in backend_gpu_kernels.cu */
__global__ void picolm_w4a16_matmul(float *y, const float *x, const void *weights, int M, int K, int N, int block_size);
__global__ void picolm_w4a16_gate_up(float *gate, float *up, const float *x, const void *gw, const void *uw, int M, int K, int N, int block_size);
#endif /* PICOLM_GPU_WMMA_AVAILABLE */

/* ---- Host-side data structures ---- */

struct picolm_gpu_tensor {
    void *weights;
    gguf_type_t qtype;
    int I, O, device;
    size_t row_bytes;
    int block_size;  /* bytes per quant block (18 for q4_0, 34 for q8_0, etc.) */
    int tracked;
    int zero_copy;   /* 1 if using cudaHostRegister (unified memory), 0 if copied */
};

 /* Forward declarations for __global__ kernels defined in host_ssm.cu
 * (needed by host_misc.cu which calls them) */
__global__ void picolm_gpu_ssm_gate_beta_kernel(float *, float *, const float *, const float *, const float *, const float *, int);
__global__ void picolm_gpu_ssm_l2norm_kernel(float *, int, int, float, float);
__global__ void picolm_gpu_ssm_l2norm_batch_kernel(float *, int, int, int, int, float, float);
__global__ void picolm_gpu_ssm_head_permute_kernel(float *, const float *, const int *, int, int);
__global__ void picolm_gpu_ssm_gated_norm_kernel(float *, const float *, const float *, const float *, const int *, int, int, float);
__global__ void picolm_gpu_ssm_gated_norm_batch_kernel(float *, const float *, const float *, const float *, const int *, int, int, int, float);
__global__ void picolm_gpu_ssm_prefill_gated_norm_kernel(float *, const float *, const float *, int, int, int, float, int, int);
__global__ void ssm_chunk_gather_qk_kernel(float *, float *, const float *, int, int, int, int, int, int);
__global__ void ssm_chunk_gather_v_kernel(float *, float *, float *, const float *, const float *, const float *, int, int, int, int, int, int, int);
__global__ void ssm_chunk_decay_kernel(float *, float *, float *, const float *, int, int, int);
__global__ void ssm_chunk_masked_gemm_kernel(float *, const float *, const float *, const float *, int, int, int, int);
__global__ void ssm_chunk_matvec_kernel(float *, const float *, const float *, int, int, int, int);
__global__ void ssm_chunk_veff_kernel(float *, const float *, const float *, const float *, const float *, int, int, int);
__global__ void ssm_chunk_trisolve_kernel(float *, const float *, const float *, const float *, int, int, int);
__global__ void ssm_chunk_output_kernel(float *, const float *, const float *, const float *, const float *, int, int, int);
__global__ void ssm_chunk_state_update_kernel(float *, const float *, const float *, const float *, int, int, int, int);
__global__ void ssm_chunk_scatter_kernel(float *, const float *, int, int, int, int, int);

#endif /* BACKEND_GPU_KERNELS_CUH */
