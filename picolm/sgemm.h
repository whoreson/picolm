#ifndef PICOLM_SGEMM_H
#define PICOLM_SGEMM_H

/*
 * Port of llama.cpp llamafile/sgemm.cpp tinyBLAS tiled GEMM to C.
 * MIT License (Copyright 2024 Mozilla Foundation).
 *
 * Tiled GEMM: C[n x m] = A^T[m x k] * B[k x n]
 * Column-major semantics.
 * Returns 1 if handled, 0 if caller should fall back to gemv.
 *
 * Quantized GEMM support:
 *   Atype=GGUF_TYPE_Q8_0, Btype=GGUF_TYPE_Q8_0 -> AVX2 sign-trick + maddubs/dpbusd
 *   Atype=GGUF_TYPE_Q4_0, Btype=GGUF_TYPE_Q8_0 -> AVX2 nibble dequant + maddubs
 *   Atype=GGUF_TYPE_Q5_0, Btype=GGUF_TYPE_Q8_0 -> AVX2 Q5 dequant + maddubs
 *   k is number of blocks (each block = 32 values).
 */

#include "quant.h"

#ifdef __cplusplus
extern "C" {
#endif

int picolm_sgemm(int m, int n, int k,
                 const void *A, int lda,
                 const void *B, int ldb,
                 float *C, int ldc,
                 int Atype, int Btype,
                 int ith, int nth);

/* ---- BF16 weights: optional pre-converted activation panel -----------------
 *
 * Some ARM cores have the BF16 vector-FMA extension (vbfmlalbq_f32 /
 * vbfmlaltq_f32: 8 bf16 MACs per instruction into fp32 accumulators, and no
 * weight conversion at all, because the weights are already bf16 in memory).
 * It is only a win if the *activation* block is converted f32->bf16 ONCE for
 * the whole GEMM and shared by every thread tile: converting per k-step inside
 * the kernel costs more than the saved FMAs and measured SLOWER than the plain
 * f32 path (21.5 vs 28.9 GFLOP/s on Cortex-A7xx), while a shared panel measured
 * 1.28x faster (35.4 vs 27.7 GFLOP/s).
 *
 * A panel is therefore caller-owned scratch, and the three calls below let a
 * caller opt in. Everything degrades to the ordinary path when the panel is
 * NULL, when the build/CPU lacks BF16 arithmetic, or when the shape does not
 * fit the kernel -- so a caller never has to know whether the panel is useful.
 *
 * Typical use (see matmul_batch in tensor.c):
 *   size_t bytes = picolm_sgemm_bf16_panel_bytes(n, k);
 *   if (bytes && scratch_fits(bytes)) {
 *       if (picolm_sgemm_bf16_panel_build(panel, B, n, k, ldb, ith, nth))
 *           use picolm_sgemm_bf16_panel(..., panel, ...);
 *   }
 */

/* Bytes of scratch a panel for an n x k activation block needs, or 0 when this
 * build cannot use a panel (then ignore all of the below). */
size_t picolm_sgemm_bf16_panel_bytes(int n, int k);

/* Convert n rows of k fp32 activations to bf16 into panel (row stride k
 * elements, i.e. a densely packed n x k bf16 block). Thread-safe: each thread
 * converts only the rows it is given, split as rows*ith/nth .. rows*(ith+1)/nth,
 * so callers drive it with tensor_parallel_for exactly like the GEMM itself.
 * Returns 1 on success, 0 if this build cannot build a panel. */
int picolm_sgemm_bf16_panel_build(void *panel, const float *B, int n, int k, int ldb,
                                  int ith, int nth);

/* BF16-weight x F32-activation GEMM using a pre-built panel instead of B.
 * Falls back to the plain path (and returns 0 if no kernel applies at all),
 * so callers may use this unconditionally when they have a panel. */
int picolm_sgemm_bf16_panel(int m, int n, int k,
                            const void *A, int lda,
                            const void *panel,
                            float *C, int ldc,
                            int ith, int nth);

/* Quantized GEMM with pre-converted activation deltas.
 * B_d is float32 delta array, ldb_d stride in floats per activation row. */
int picolm_sgemm_d(int m, int n, int k_blocks,
                   const void *A, int lda,
                   const block_q8_0 *B, int ldb,
                   const float *B_d, int ldb_d,
                   float *C, int ldc,
                   int Atype,
                   int ith, int nth);

/* Per-block fp32 activation deltas for the Q8_0-family GEMMs (Q8_0/Q4_0/Q5_0/
 * IQ4_NL). picolm_sgemm_d() needs this array separately from the block headers
 * because the fp16 header scale is lossy; this reproduces matmul()'s amax/127
 * convention from the int8 payload. `act` is n_batch rows of block_q8_0,
 * `d` receives n_batch*(n/32) floats. */
void sgemm_q8_0_act_deltas(const void *act, int n_batch, int n, float *d);

/* Table fn_gemm adapters, for tensor_matmul_batch_multi()'s uniform
 * "compute these rows, return nrows" contract. These exist because the types
 * below either had fn_gemm == NULL (their GEMM lives in picolm_sgemm_d) or
 * exposed only a 0/1 "handled" helper (Q4_K). See the comment block in
 * sgemm_iq6_k.c. */
int sgemm_q4_k_q8_k_table(int nrows, int ncols, int k, const void *vx, const void *vy,
                          float *out, size_t bs, int ith, int nth);
int sgemm_q8_0_q8_0_table(int nrows, int ncols, int k, const void *vx, const void *vy,
                          float *out, size_t bs, int ith, int nth);
int sgemm_q4_0_q8_0_table(int nrows, int ncols, int k, const void *vx, const void *vy,
                          float *out, size_t bs, int ith, int nth);
int sgemm_q5_0_q8_0_table(int nrows, int ncols, int k, const void *vx, const void *vy,
                          float *out, size_t bs, int ith, int nth);
int sgemm_iq4_nl_q8_0_table(int nrows, int ncols, int k, const void *vx, const void *vy,
                            float *out, size_t bs, int ith, int nth);
int sgemm_mxfp4_q8_0_table(int nrows, int ncols, int k, const void *vx, const void *vy,
                           float *out, size_t bs, int ith, int nth);

/* Q4_K x Q8_K GEMM (AVX2): C[n][m] = B[n][k] @ A^T[m][k]
 * m = weight rows (d), n = activation rows (n_batch)
 * k_blocks_q4k = k / 256 (number of block_q4_K per row) */
int picolm_sgemm_d_q4k(int m, int n, int k_blocks_q4k,
                       const void *A, int lda_q4k,
                       const void *B, int ldb_q8k,
                       float *C, int ldc, int ith, int nth);

/* Interleaved Q4_0_8_8 GEMM: C[nr][nc] = A[nr][k] @ B[nc][k]^T
 * nr = activation rows (n_batch), nc = weight rows (d), k = shared dim
 * Returns number of rows computed (aligned to 16). */
int sgemm_q4_0x8_q8_0x4(int nr, int nc, int k,
        const void *vx, const void *vy, float *s, size_t bs,
        int ith, int nth);

/* Q4I_0_8_8 GEMM (pre-dequantized int8): same interface, type 34 */
int sgemm_q4i_0x8_q8_0x4(int nr, int nc, int k,
        const void *vx, const void *vy, float *s, size_t bs,
        int ith, int nth);

/* IQ4_K plain x Q8_K tiled GEMM (AVX2) */
int sgemm_iq4_k_q8_k_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* IQ4_K_R4 x Q8_K tiled GEMM (AVX2): 4 weight rows x N activation cols */
int sgemm_iq4_k_r4_q8_k_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q6_K x Q8_K tiled NEON GEMM (ARM): same ABI as the sgemm_*_best() table fns. */
int sgemm_q6_k_q8_k_neon(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q3_K x Q8_K tiled NEON GEMM (ARM). */
int sgemm_q3_k_q8_k_neon(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q4_K x Q8_K NEON GEMM adapter with the sgemm_*_best() table ABI
 * (wraps picolm_sgemm_d_q4k so Q4_K can take the fused dual-GEMM path). */
int sgemm_q4_k_q8_k_best_neon(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q2_K x Q8_K tiled NEON GEMM (ARM): C[ncols][nrows] = act @ W^T.
 * Same ABI as the sgemm_*_best() table functions. Returns rows computed. */
/* Q2_K x Q8_K NEON GEMM, no per-sub-block horizontal sums
 * (sgemm_k_q8k_neon_fast.c). Same ABI as sgemm_q2_k_q8_k_neon. */
int sgemm_q2_k_q8_k_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q4_K x Q8_K NEON GEMM, no per-sub-block horizontal sums, 8x4 tiles
 * (sgemm_k_q8k_neon_fast.c). Same ABI as the sgemm_*_best() table functions. */
int sgemm_q4_k_q8_k_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q8_0 / Q4_0 / Q5_0 / Q5_1 x Q8_0 NEON GEMM (sgemm_q0_neon_fast.c).
 * Same ABI as picolm_sgemm_d. Q5_1 had no NEON path at all before this. */
int sgemm_q8_0_q8_0_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, const float *vy_d,
        float *out, size_t bs, int ith, int nth);
int sgemm_q4_0_q8_0_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, const float *vy_d,
        float *out, size_t bs, int ith, int nth);
int sgemm_q5_0_q8_0_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, const float *vy_d,
        float *out, size_t bs, int ith, int nth);
int sgemm_q5_1_q8_0_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, const float *vy_d,
        float *out, size_t bs, int ith, int nth);

/* Q2_K_R4 x Q8_K NEON GEMM (sgemm_q2_k_r4_neon.c). 4-row interleaved weights,
 * so all four rows share one decode. Same ABI as the sgemm_*_best() functions. */
int sgemm_q2_k_r4_q8_k_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* IQ4_NL x Q8_0 NEON GEMM: DOTPROD/I8MM with the per-block int->float
 * conversion hoisted, 12 weight rows x 22 activation rows.
 * Same ABI as picolm_sgemm_d (B_d carries the per-block activation deltas). */
int sgemm_iq4_nl_q8_0_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, const float *vy_d,
        float *out, size_t bs, int ith, int nth);

/* Q5_K x Q8_K NEON GEMM, no per-sub-block horizontal sums, 8x16 tiles.
 * Only built when the int8 core can apply a scale in-lane (DOTPROD or plain
 * NEON); the I8MM-only configuration falls back to the per-column dot. */
#if defined(__ARM_FEATURE_DOTPROD) || !defined(__ARM_FEATURE_MATMUL_INT8)
int sgemm_q5_k_q8_k_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);
#endif

/* Q6_K x Q8_K NEON GEMM, no per-sub-block horizontal sums, 8x16 tiles. */
int sgemm_q6_k_q8_k_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q3_K x Q8_K NEON GEMM, no per-sub-block horizontal sums, 8x16 tiles. */
int sgemm_q3_k_q8_k_neon_fast(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q2_K x Q8_K NEON GEMM (previous implementation, kept for A/B testing). */
int sgemm_q2_k_q8_k_neon(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* IQ4_XS x Q8_K tiled GEMM (AVX2): C[n][m] = B[n][k] @ A^T[m][k]
 * m = weight rows (d), n = activation rows (n_batch)
 * k_blocks_q4xs = k / 256 (number of block_iq4_xs per row) */
int picolm_sgemm_d_iq4xs(int m, int n, int k_blocks_q4xs,
                         const void *A, int lda_q4xs,
                         const void *B, int ldb_q8k,
                         float *C, int ldc, int ith, int nth);

/* Standard GEMM signature: nrows weight rows x ncols activation columns.
 * Returns rows processed (multiple of rows_per_block), or 0 if unsupported. */

/* IQ2_K x Q8_K tiled GEMM */
int sgemm_iq2_k_q8_k_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* IQ2_K_R4 x Q8_K tiled GEMM (4-row interleaved) */
int sgemm_iq2_k_r4_q8_k_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* IQ3_K x Q8_K tiled GEMM */
int sgemm_iq3_k_q8_k_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* IQ3_K_R4 x Q8_K tiled GEMM (4-row interleaved) */
int sgemm_iq3_k_r4_q8_k_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* IQ6_K x Q8_K tiled GEMM */
int sgemm_iq6_k_q8_k_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* IQ4_K x Q8_K tiled GEMM (plain) */
int sgemm_iq4_k_q8_k_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q4_K_R4 x Q8_K tiled GEMM (4-row interleaved) */
int sgemm_q4_k_r4_q8_k_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q6_K_R4 x Q8_K tiled GEMM (4-row interleaved) */
int sgemm_q6_k_r4_q8_k(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* IQ4_NL_R4 x Q8_0 tiled GEMM (4-row interleaved) */
int sgemm_iq4_nl_r4_q8_0_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q4_0_R8 x Q8_2 tiled GEMM (8-row interleaved) */
int sgemm_q4_0_r8_q8_2_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q8_0_R8 x Q8_0 tiled GEMM (8-row interleaved) */
int sgemm_q8_0_r8_q8_0_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* Q8_0_R8 x Q8_0 tiled GEMM with caller-supplied activation deltas.
 * vy_d may be NULL (use the fp16 block scales). vy_d[c*vy_d_stride + block]
 * matches picolm_sgemm_d's B_d convention. Serial when ith=0, nth=1. */
int sgemm_q8_0_r8_q8_0_d_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy,
        const float *vy_d, int vy_d_stride,
        float *out, size_t bs, int ith, int nth);
/* 8 weight rows x 1 activation row, with optional deltas (q_d may be NULL). */
void vec_dot_q8_0_r8_q8_0_d_avx2(const void *vx, const void *wy, const float *q_d,
        int n, float *out, int nrows);

/* Q8_K_R8 x Q8_K tiled GEMM (8-row interleaved) */
int sgemm_q8_k_r8_q8_k_avx2(int nrows, int ncols, int k,
        const void *vx, const void *vy, float *out, size_t bs,
        int ith, int nth);

/* AVX-512VL VNNI Q8_0 GEMM (returns 0 when unavailable/unsupported so callers fall back).
 * Plain Q8_0 weights: repacks each 8-row group into an L2 scratch on the fly (no model-format
 * change); C[c*ldc + r] like picolm_sgemm_d; m % 8 == 0. See sgemm_q8_0_r8.c. */
int picolm_sgemm_q8_0_vnni(int m, int n, int k_blocks, const void *A, int lda,
                           const void *B, int ldb, float *C, int ldc, int ith, int nth);

#ifdef __cplusplus
}
#endif

#endif
