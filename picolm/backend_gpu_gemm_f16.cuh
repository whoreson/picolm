#ifndef BACKEND_GPU_GEMM_F16_CUH
#define BACKEND_GPU_GEMM_F16_CUH
/* ---------------------------------------------------------------------------
 * Prefill GEMM for quantised weights:  Y[s][o] = sum_k X[s][k] * W[o][k]
 *   X  fp32 [S][I]   activations (row stride x_stride floats)
 *   W  Q5_K / Q6_K / Q8_0, native GGUF layout, row o at w + o*row_bytes
 *   Y  fp32 [S][O]   (row stride y_stride floats)
 *
 * Why this and not another int8 kernel.  The int8 kernels it replaces issue one
 * m16n8k32 mma per 32 K-values and then run a float epilogue (scale, min
 * correction, I2F, accumulate) around every one of them, plus a decode that
 * reads weight bytes one at a time. Counting instructions, that is 70+ non-tensor
 * instructions per mma, so they are issue-bound at a few percent of int8 peak.
 * Here the quantised weight tile is dequantised ONCE per block tile into fp16 in
 * shared memory and the inner loop is nothing but ldmatrix + mma.m16n8k16 with
 * fp32 accumulation across the whole of K. There is no per-sub-block epilogue,
 * activations stay fp16 (no Q8_0 activation quantisation, so it is more accurate
 * than the path it replaces), and one kernel serves every quant format: only the
 * decode routine differs.
 *
 * Tiling.  A block computes BM outputs x BN tokens, 8 warps arranged 2 (tokens)
 * x 4 (outputs); with BM=BN=128 each warp owns 64 tokens x 32 outputs = 4x4
 * m16n8 tiles = 64 fp32 accumulators per lane. K is walked in slabs of 64.
 * Both operands are "row-major with k contiguous", so this is the same
 * ldmatrix/mma mapping as Q.K^T in the FA3 kernel (X plays Q, W plays K).
 *
 * Weights are fetched raw with cp.async, double-buffered one STAGE ahead:
 *   Q5_K / Q6_K: a stage is one 256-value superblock (4 slabs), 176 / 210 bytes
 *                per row. Q6_K superblocks are only 2-byte aligned, so they are
 *                copied through a 4-byte-aligned window (see issue_raw).
 *   Q8_0:        a stage is one slab (2 blocks of 34 bytes = 68 bytes per row).
 * Each slab is then decoded smem->smem into an XOR-swizzled fp16 tile; the
 * activation tile is converted fp32->fp16 on the way in (register-prefetched one
 * slab ahead, saturated to +-65504 so an outlier cannot become inf).
 *
 * Numerics: the weight decode uses the same fp32 formulas as the CPU
 * dequantize_row_* reference (then rounds once to fp16: relative error 2^-11,
 * far below the 2^-8 of the Q8_0 activation quantisation it removes). mma
 * accumulates in fp32. NOT bit-identical to the int8 kernels or the CPU.
 *
 * The same source is executed on the CPU by tests/gemm_emu.cpp
 * (-DPICOLM_FA3_EMU) so the real kernel logic is verified without a GPU.
 * ------------------------------------------------------------------------- */
#include "backend_gpu_mma.cuh"

#define GEMMF_THREADS 256
#define GEMMF_BK      64

enum { GEMMF_Q5_K = 5, GEMMF_IQ6_K = 7, GEMMF_Q6_K = 6, GEMMF_Q8_0 = 8,
       GEMMF_IQ4_K = 9, GEMMF_IQ3_XXS = 10, GEMMF_IQ4_XS = 11, GEMMF_IQ3_K = 12,
       GEMMF_IQ2_K = 13, GEMMF_IQ3_S = 14, GEMMF_IQ2_XS = 15 };

/* smem bytes per row per raw stage (includes Q6_K's alignment window; IQ6_K
 * blocks are 212 bytes too, but 4-byte aligned so no window is needed.
 * IQ3_XXS is 98 bytes = Q6_K's 210 mod 4 situation: blocks are 2-aligned only,
 * so 98 + 2 window slack). */
static inline FA3_HD int gemmf_stage_bytes(int fmt) {
    return fmt == GEMMF_Q5_K ? 176 : (fmt == GEMMF_Q6_K || fmt == GEMMF_IQ6_K) ? 212
         : fmt == GEMMF_IQ4_K ? 144 : fmt == GEMMF_IQ3_XXS ? 100
         : fmt == GEMMF_IQ4_XS ? 136 : fmt == GEMMF_IQ3_K ? 112
         : fmt == GEMMF_IQ2_K ? 76 : fmt == GEMMF_IQ3_S ? 112
         : fmt == GEMMF_IQ2_XS ? 76 : 68;
}
/* 64-wide K slabs per raw stage */
static inline FA3_HD int gemmf_slabs_per_stage(int fmt) { return fmt == GEMMF_Q8_0 ? 1 : 4; }
/* smem: X16 tile | W16 tile | 2 raw stages, tiles are rows of 64 fp16 = 128 bytes */
static inline FA3_HD size_t gemmf_smem_bytes(int fmt, int bm, int bn) {
    return (size_t)(bn + bm) * 128 + (size_t)2 * bm * gemmf_stage_bytes(fmt);
}

#if FA3_ENABLED

__device__ static inline uint32_t gemmf_ld16(const uint8_t *p) { return *(const uint16_t *)p; }
__device__ static inline float    gemmf_u8f(uint32_t w, int e) { return (float)((w >> (8 * e)) & 0xFFu); }

/* IQ6_K non-linear 6-bit LUT: the same 64 bytes as iq6nl_lut[] in quant.c (the
 * kernel devalues them by 128 at use, exactly like the CPU dequantiser). The
 * nvcc build does NOT define the table here -- a file-scope __device__ array
 * referenced from a __global__ *template* makes nvcc's cudafe MSVC host pass
 * fail with "C2039: is not a member of `global namespace'" -- instead it uses
 * iq6nl_lut_dev from backend_gpu_dequant.cuh, which backend_gpu_kernels.cu
 * includes (via backend_gpu_kernels.cuh) before this header, and which is
 * already proven to compile in that position (picolm_iq6_K_gemv uses it).
 * Only the emulator (tests/gemm_emu.cpp, standalone, PICOLM_FA3_EMU) needs its
 * own copy; it verifies the table against quant.c bit for bit. */
#ifdef PICOLM_FA3_EMU
static const uint8_t gemmf_iq6k_lut[64] = {
       1,   7,  13,  19,  24,  30,  35,  40,  44,  49,  54,  58,  62,  66,  70,  74,
      77,  81,  84,  88,  91,  94,  97, 100, 103, 106, 109, 112, 115, 117, 120, 123,
     126, 128, 131, 134, 137, 140, 142, 145, 148, 151, 155, 158, 161, 164, 168, 172,
     175, 179, 183, 187, 191, 196, 200, 205, 210, 215, 220, 226, 231, 237, 243, 249,
};
#else
#define gemmf_iq6k_lut iq6nl_lut_dev
#endif

/* IQ4_K 32-entry LUT (iq4k_values in quant.c): same proven pattern as the
 * IQ6_K table above -- alias the device copy in backend_gpu_dequant.cuh for
 * the nvcc build, local static copy for the standalone emulator. */
#ifdef PICOLM_FA3_EMU
static const int8_t gemmf_iq4k_lut[32] = {
   -127, -104,  -83,  -65,  -49,  -35,  -22,  -10,    1,   13,   25,   38,   53,   69,   89,  113,
   -123, -100,  -79,  -61,  -45,  -31,  -18,   -6,    5,   17,   29,   42,   57,   73,   93,  117,
};
#else
#define gemmf_iq4k_lut iq4k_values_dev
#endif

/* IQ4_XS 16-entry LUT (kvalues_iq4nl in quant.c): same aliasing pattern. */
#ifdef PICOLM_FA3_EMU
static const int8_t gemmf_iq4nl_lut[16] = {
   -127, -104,  -83,  -65,  -49,  -35,  -22,  -10,
      1,   13,   25,   38,   53,   69,   89,  113,
};
#else
#define gemmf_iq4nl_lut kvalues_iq4nl_dev
#endif

/* IQ3_K 16-entry LUT (iq3nl_values in quant.c): the per-sub-block `extra`
 * bit selects between the first and second 8-entry half (tb*8 base). */
#ifdef PICOLM_FA3_EMU
static const int8_t gemmf_iq3k_lut[16] = {
   -63,  -40,  -23,  -10,    1,   13,   28,   47,
   -59,  -36,  -19,   -6,    5,   17,   32,   51,
};
#else
#define gemmf_iq3k_lut iq3nl_values_dev
#endif

/* IQ3_S grid access: the emulator links quant.c and pulls the 512-entry
 * packed grid through its accessor (same pattern as the IQ3_XXS tables);
 * the device build aliases the __device__ copy in backend_gpu_dequant.cuh. */
#ifdef PICOLM_FA3_EMU
static const uint32_t *const gemmf_iq3sg_grid = picolm_iq3s_grid();
#else
#define gemmf_iq3sg_grid picolm_iq3s_grid_dev
#endif

/* IQ2_XS tables: the 512-entry packed 8-byte grid (iq2xs_grid in quant.c,
 * byte j of the uint64 = value j) and the 128-entry sign-byte table
 * (ksigns_iq2xs, bit j of the looked-up byte = sign of value j). The device
 * build aliases the __device__ copies in backend_gpu_dequant.cuh; the
 * emulator has no __device__ and no dequant.cuh include, and quant.c's
 * tables are static (no accessor for these two), so it carries its own
 * copies (verified byte-identical to quant.c's by the identity test). */
#ifdef PICOLM_FA3_EMU
#include <stdint.h>
static const uint8_t gemmf_iq2xsgs[128] = {
      0, 129, 130,   3, 132,   5,   6, 135, 136,   9,  10, 139,  12, 141, 142,  15,
    144,  17,  18, 147,  20, 149, 150,  23,  24, 153, 154,  27, 156,  29,  30, 159,
    160,  33,  34, 163,  36, 165, 166,  39,  40, 169, 170,  43, 172,  45,  46, 175,
     48, 177, 178,  51, 180,  53,  54, 183, 184,  57,  58, 187,  60, 189, 190,  63,
    192,  65,  66, 195,  68, 197, 198,  71,  72, 201, 202,  75, 204,  77,  78, 207,
     80, 209, 210,  83, 212,  85,  86, 215, 216,  89,  90, 219,  92, 221, 222,  95,
     96, 225, 226,  99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};
static const uint64_t gemmf_iq2xsg[512] = {
    0x0808080808080808ull, 0x080808080808082bull,
    0x0808080808081919ull, 0x0808080808082b08ull,
    0x0808080808082b2bull, 0x0808080808190819ull,
    0x0808080808191908ull, 0x080808080819192bull,
    0x0808080808192b19ull, 0x08080808082b0808ull,
    0x08080808082b082bull, 0x08080808082b1919ull,
    0x08080808082b2b08ull, 0x0808080819080819ull,
    0x0808080819081908ull, 0x080808081908192bull,
    0x0808080819082b19ull, 0x0808080819190808ull,
    0x080808081919082bull, 0x0808080819191919ull,
    0x0808080819192b08ull, 0x08080808192b0819ull,
    0x08080808192b1908ull, 0x080808082b080808ull,
    0x080808082b08082bull, 0x080808082b081919ull,
    0x080808082b082b08ull, 0x080808082b190819ull,
    0x080808082b191908ull, 0x080808082b192b19ull,
    0x080808082b2b0808ull, 0x0808081908080819ull,
    0x0808081908081908ull, 0x080808190808192bull,
    0x0808081908082b19ull, 0x0808081908190808ull,
    0x080808190819082bull, 0x0808081908191919ull,
    0x0808081908192b08ull, 0x0808081908192b2bull,
    0x08080819082b0819ull, 0x08080819082b1908ull,
    0x0808081919080808ull, 0x080808191908082bull,
    0x0808081919081919ull, 0x0808081919082b08ull,
    0x0808081919190819ull, 0x0808081919191908ull,
    0x08080819192b0808ull, 0x08080819192b2b08ull,
    0x080808192b080819ull, 0x080808192b081908ull,
    0x080808192b190808ull, 0x0808082b08080808ull,
    0x0808082b0808082bull, 0x0808082b08081919ull,
    0x0808082b08082b08ull, 0x0808082b08190819ull,
    0x0808082b08191908ull, 0x0808082b082b0808ull,
    0x0808082b19080819ull, 0x0808082b19081908ull,
    0x0808082b19190808ull, 0x0808082b19191919ull,
    0x0808082b2b080808ull, 0x0808082b2b082b2bull,
    0x0808190808080819ull, 0x0808190808081908ull,
    0x080819080808192bull, 0x0808190808082b19ull,
    0x0808190808190808ull, 0x080819080819082bull,
    0x0808190808191919ull, 0x0808190808192b08ull,
    0x08081908082b0819ull, 0x08081908082b1908ull,
    0x0808190819080808ull, 0x080819081908082bull,
    0x0808190819081919ull, 0x0808190819082b08ull,
    0x0808190819190819ull, 0x0808190819191908ull,
    0x080819081919192bull, 0x08081908192b0808ull,
    0x080819082b080819ull, 0x080819082b081908ull,
    0x080819082b190808ull, 0x0808191908080808ull,
    0x080819190808082bull, 0x0808191908081919ull,
    0x0808191908082b08ull, 0x0808191908190819ull,
    0x0808191908191908ull, 0x08081919082b0808ull,
    0x0808191919080819ull, 0x0808191919081908ull,
    0x0808191919190808ull, 0x08081919192b0819ull,
    0x080819192b080808ull, 0x0808192b08080819ull,
    0x0808192b08081908ull, 0x0808192b08190808ull,
    0x0808192b082b192bull, 0x0808192b19080808ull,
    0x0808192b1908082bull, 0x0808192b2b081908ull,
    0x08082b0808080808ull, 0x08082b080808082bull,
    0x08082b0808081919ull, 0x08082b0808082b08ull,
    0x08082b0808082b2bull, 0x08082b0808190819ull,
    0x08082b0808191908ull, 0x08082b08082b0808ull,
    0x08082b08082b1919ull, 0x08082b0819080819ull,
    0x08082b0819081908ull, 0x08082b0819190808ull,
    0x08082b0819192b08ull, 0x08082b082b080808ull,
    0x08082b082b2b0808ull, 0x08082b082b2b2b2bull,
    0x08082b1908080819ull, 0x08082b1908081908ull,
    0x08082b1908190808ull, 0x08082b1919080808ull,
    0x08082b192b080819ull, 0x08082b192b082b19ull,
    0x08082b2b08080808ull, 0x08082b2b082b0808ull,
    0x08082b2b082b2b08ull, 0x08082b2b2b19192bull,
    0x08082b2b2b2b0808ull, 0x0819080808080819ull,
    0x0819080808081908ull, 0x081908080808192bull,
    0x0819080808082b19ull, 0x0819080808190808ull,
    0x081908080819082bull, 0x0819080808191919ull,
    0x0819080808192b08ull, 0x08190808082b0819ull,
    0x08190808082b1908ull, 0x0819080819080808ull,
    0x081908081908082bull, 0x0819080819081919ull,
    0x0819080819082b08ull, 0x0819080819190819ull,
    0x0819080819191908ull, 0x08190808192b0808ull,
    0x08190808192b2b2bull, 0x081908082b080819ull,
    0x081908082b081908ull, 0x081908082b190808ull,
    0x0819081908080808ull, 0x081908190808082bull,
    0x0819081908081919ull, 0x0819081908082b08ull,
    0x0819081908190819ull, 0x0819081908191908ull,
    0x08190819082b0808ull, 0x0819081919080819ull,
    0x0819081919081908ull, 0x0819081919190808ull,
    0x081908192b080808ull, 0x081908192b191908ull,
    0x081908192b19192bull, 0x0819082b08080819ull,
    0x0819082b08081908ull, 0x0819082b0808192bull,
    0x0819082b08190808ull, 0x0819082b19080808ull,
    0x0819082b192b0808ull, 0x0819190808080808ull,
    0x081919080808082bull, 0x0819190808081919ull,
    0x0819190808082b08ull, 0x0819190808190819ull,
    0x0819190808191908ull, 0x08191908082b0808ull,
    0x0819190819080819ull, 0x0819190819081908ull,
    0x0819190819082b19ull, 0x0819190819190808ull,
    0x08191908192b1908ull, 0x081919082b080808ull,
    0x0819191908080819ull, 0x0819191908081908ull,
    0x0819191908190808ull, 0x0819191919080808ull,
    0x0819192b08080808ull, 0x0819192b08191908ull,
    0x0819192b19082b19ull, 0x08192b0808080819ull,
    0x08192b0808081908ull, 0x08192b0808190808ull,
    0x08192b080819082bull, 0x08192b0819080808ull,
    0x08192b0819191908ull, 0x08192b082b08192bull,
    0x08192b1908080808ull, 0x08192b1908081919ull,
    0x08192b19192b192bull, 0x08192b2b19190819ull,
    0x08192b2b2b2b2b19ull, 0x082b080808080808ull,
    0x082b08080808082bull, 0x082b080808081919ull,
    0x082b080808082b08ull, 0x082b080808082b2bull,
    0x082b080808190819ull, 0x082b080808191908ull,
    0x082b0808082b0808ull, 0x082b080819080819ull,
    0x082b080819081908ull, 0x082b080819190808ull,
    0x082b08082b080808ull, 0x082b08082b2b0808ull,
    0x082b081908080819ull, 0x082b081908081908ull,
    0x082b081908190808ull, 0x082b081919080808ull,
    0x082b081919082b08ull, 0x082b0819192b1919ull,
    0x082b082b08080808ull, 0x082b082b082b082bull,
    0x082b082b2b080808ull, 0x082b082b2b2b2b08ull,
    0x082b190808080819ull, 0x082b190808081908ull,
    0x082b190808190808ull, 0x082b1908082b2b19ull,
    0x082b190819080808ull, 0x082b191908080808ull,
    0x082b191919080819ull, 0x082b19191919082bull,
    0x082b19192b192b19ull, 0x082b192b08080819ull,
    0x082b192b08192b2bull, 0x082b192b2b2b192bull,
    0x082b2b0808080808ull, 0x082b2b0808082b08ull,
    0x082b2b0808082b2bull, 0x082b2b08082b0808ull,
    0x082b2b0819191919ull, 0x082b2b082b082b08ull,
    0x082b2b082b2b082bull, 0x082b2b19192b2b08ull,
    0x082b2b192b190808ull, 0x082b2b2b08082b08ull,
    0x082b2b2b082b0808ull, 0x082b2b2b2b08082bull,
    0x082b2b2b2b082b08ull, 0x082b2b2b2b082b2bull,
    0x1908080808080819ull, 0x1908080808081908ull,
    0x190808080808192bull, 0x1908080808082b19ull,
    0x1908080808190808ull, 0x190808080819082bull,
    0x1908080808191919ull, 0x1908080808192b08ull,
    0x19080808082b0819ull, 0x19080808082b1908ull,
    0x1908080819080808ull, 0x190808081908082bull,
    0x1908080819081919ull, 0x1908080819082b08ull,
    0x1908080819082b2bull, 0x1908080819190819ull,
    0x1908080819191908ull, 0x19080808192b0808ull,
    0x19080808192b1919ull, 0x190808082b080819ull,
    0x190808082b081908ull, 0x190808082b190808ull,
    0x1908081908080808ull, 0x190808190808082bull,
    0x1908081908081919ull, 0x1908081908082b08ull,
    0x1908081908190819ull, 0x1908081908191908ull,
    0x19080819082b0808ull, 0x1908081919080819ull,
    0x1908081919081908ull, 0x1908081919190808ull,
    0x190808192b080808ull, 0x190808192b081919ull,
    0x190808192b2b082bull, 0x1908082b08080819ull,
    0x1908082b08081908ull, 0x1908082b08190808ull,
    0x1908082b0819082bull, 0x1908082b082b2b19ull,
    0x1908082b19080808ull, 0x1908190808080808ull,
    0x190819080808082bull, 0x1908190808081919ull,
    0x1908190808082b08ull, 0x1908190808190819ull,
    0x1908190808191908ull, 0x1908190808192b19ull,
    0x19081908082b0808ull, 0x1908190819080819ull,
    0x1908190819081908ull, 0x1908190819190808ull,
    0x190819082b080808ull, 0x190819082b191908ull,
    0x1908191908080819ull, 0x1908191908081908ull,
    0x1908191908190808ull, 0x19081919082b1908ull,
    0x1908191919080808ull, 0x190819192b192b2bull,
    0x1908192b08080808ull, 0x1908192b08082b2bull,
    0x1908192b19081908ull, 0x1908192b19190808ull,
    0x19082b0808080819ull, 0x19082b0808081908ull,
    0x19082b0808190808ull, 0x19082b0819080808ull,
    0x19082b0819081919ull, 0x19082b0819191908ull,
    0x19082b08192b082bull, 0x19082b1908080808ull,
    0x19082b1908190819ull, 0x19082b1919081908ull,
    0x19082b1919190808ull, 0x19082b19192b2b19ull,
    0x19082b2b08081908ull, 0x1919080808080808ull,
    0x191908080808082bull, 0x1919080808081919ull,
    0x1919080808082b08ull, 0x1919080808190819ull,
    0x1919080808191908ull, 0x19190808082b0808ull,
    0x19190808082b2b08ull, 0x1919080819080819ull,
    0x1919080819081908ull, 0x1919080819190808ull,
    0x191908082b080808ull, 0x1919081908080819ull,
    0x1919081908081908ull, 0x1919081908190808ull,
    0x1919081908191919ull, 0x1919081919080808ull,
    0x191908191908082bull, 0x1919082b08080808ull,
    0x1919082b19081908ull, 0x1919082b2b2b2b2bull,
    0x1919190808080819ull, 0x1919190808081908ull,
    0x1919190808190808ull, 0x19191908082b0819ull,
    0x1919190819080808ull, 0x19191908192b0808ull,
    0x191919082b080819ull, 0x191919082b2b0819ull,
    0x1919191908080808ull, 0x1919191908082b08ull,
    0x191919192b080808ull, 0x191919192b082b08ull,
    0x1919192b082b0819ull, 0x1919192b192b2b08ull,
    0x1919192b2b2b0819ull, 0x19192b0808080808ull,
    0x19192b0808191908ull, 0x19192b0819080819ull,
    0x19192b0819190808ull, 0x19192b082b192b19ull,
    0x19192b1908192b2bull, 0x19192b1919080808ull,
    0x19192b191908082bull, 0x19192b2b2b081919ull,
    0x192b080808080819ull, 0x192b080808081908ull,
    0x192b080808190808ull, 0x192b080819080808ull,
    0x192b080819191908ull, 0x192b0808192b082bull,
    0x192b08082b08192bull, 0x192b08082b2b2b19ull,
    0x192b081908080808ull, 0x192b082b082b1908ull,
    0x192b082b19082b2bull, 0x192b082b2b19082bull,
    0x192b190808080808ull, 0x192b19080819192bull,
    0x192b191908190808ull, 0x192b191919080808ull,
    0x192b191919081919ull, 0x192b19192b2b1908ull,
    0x192b2b0808080819ull, 0x192b2b08192b2b2bull,
    0x192b2b19082b1919ull, 0x192b2b2b0808192bull,
    0x192b2b2b19191908ull, 0x192b2b2b192b082bull,
    0x2b08080808080808ull, 0x2b0808080808082bull,
    0x2b08080808081919ull, 0x2b08080808082b08ull,
    0x2b08080808190819ull, 0x2b08080808191908ull,
    0x2b080808082b0808ull, 0x2b080808082b2b2bull,
    0x2b08080819080819ull, 0x2b08080819081908ull,
    0x2b08080819190808ull, 0x2b0808082b080808ull,
    0x2b0808082b08082bull, 0x2b0808082b2b2b08ull,
    0x2b0808082b2b2b2bull, 0x2b08081908080819ull,
    0x2b08081908081908ull, 0x2b0808190808192bull,
    0x2b08081908190808ull, 0x2b08081919080808ull,
    0x2b08081919190819ull, 0x2b08081919192b19ull,
    0x2b08082b08080808ull, 0x2b08082b082b0808ull,
    0x2b08082b2b080808ull, 0x2b08082b2b08082bull,
    0x2b08082b2b2b0808ull, 0x2b08082b2b2b2b08ull,
    0x2b08190808080819ull, 0x2b08190808081908ull,
    0x2b08190808190808ull, 0x2b0819080819082bull,
    0x2b08190808191919ull, 0x2b08190819080808ull,
    0x2b081908192b0808ull, 0x2b0819082b082b19ull,
    0x2b08191908080808ull, 0x2b08191919081908ull,
    0x2b0819192b2b1919ull, 0x2b08192b08192b08ull,
    0x2b08192b192b2b2bull, 0x2b082b0808080808ull,
    0x2b082b0808082b08ull, 0x2b082b08082b1919ull,
    0x2b082b0819192b2bull, 0x2b082b082b080808ull,
    0x2b082b082b08082bull, 0x2b082b082b2b2b08ull,
    0x2b082b190808192bull, 0x2b082b2b082b082bull,
    0x2b082b2b2b080808ull, 0x2b082b2b2b082b08ull,
    0x2b082b2b2b19192bull, 0x2b082b2b2b2b2b08ull,
    0x2b19080808080819ull, 0x2b19080808081908ull,
    0x2b19080808190808ull, 0x2b19080819080808ull,
    0x2b1908081919192bull, 0x2b1908082b081908ull,
    0x2b19081908080808ull, 0x2b190819082b082bull,
    0x2b190819192b1908ull, 0x2b19082b1919192bull,
    0x2b19082b2b082b19ull, 0x2b19190808080808ull,
    0x2b19190808081919ull, 0x2b19190819081908ull,
    0x2b19190819190808ull, 0x2b19190819192b08ull,
    0x2b191919082b2b19ull, 0x2b1919192b190808ull,
    0x2b1919192b19082bull, 0x2b19192b19080819ull,
    0x2b192b0819190819ull, 0x2b192b082b2b192bull,
    0x2b192b1919082b19ull, 0x2b192b2b08191919ull,
    0x2b192b2b192b0808ull, 0x2b2b080808080808ull,
    0x2b2b08080808082bull, 0x2b2b080808082b08ull,
    0x2b2b080808082b2bull, 0x2b2b0808082b0808ull,
    0x2b2b0808082b2b2bull, 0x2b2b08082b2b0808ull,
    0x2b2b081919190819ull, 0x2b2b081919192b19ull,
    0x2b2b08192b2b192bull, 0x2b2b082b08080808ull,
    0x2b2b082b0808082bull, 0x2b2b082b08082b08ull,
    0x2b2b082b082b2b2bull, 0x2b2b082b2b080808ull,
    0x2b2b082b2b2b0808ull, 0x2b2b190819080808ull,
    0x2b2b19082b191919ull, 0x2b2b192b192b1919ull,
    0x2b2b192b2b192b08ull, 0x2b2b2b0808082b2bull,
    0x2b2b2b08082b0808ull, 0x2b2b2b08082b082bull,
    0x2b2b2b08082b2b08ull, 0x2b2b2b082b2b0808ull,
    0x2b2b2b082b2b2b08ull, 0x2b2b2b1908081908ull,
    0x2b2b2b192b081908ull, 0x2b2b2b192b08192bull,
    0x2b2b2b2b082b2b08ull, 0x2b2b2b2b082b2b2bull,
    0x2b2b2b2b2b190819ull, 0x2b2b2b2b2b2b2b2bull,
};
#else
#define gemmf_iq2xsg picolm_iq2xs_grid_dev
#define gemmf_iq2xsgs picolm_ksigns_iq2xs_dev
#endif

/* IQ2_K 8-entry LUT (iq2nl_values in quant.c): the per-sub-block `extra`
 * bit selects between the first and second 4-entry half (tb*4 base). */
#ifdef PICOLM_FA3_EMU
static const int8_t gemmf_iq2k_lut[8] = {
   -31,  -13,    1,   17,  -26,   -8,    6,   22,
};
#else
#define gemmf_iq2k_lut iq2nl_values_dev
#endif

/* IQ3_XXS tables: the 1 KiB packed 4-value grid plus the 128-entry sign-byte
 * table. The device build aliases the __device__ copies in
 * backend_gpu_dequant.cuh; the emulator has no __device__ and no dequant.cuh
 * include, but it links quant.c, so it pulls the tables through that TU's
 * existing accessors (picolm_iq3xxs_grid / picolm_iq3xxs_ksigns, quant.h) --
 * pointers to static storage, initialised before main(), read-only after. */
#ifdef PICOLM_FA3_EMU
static const uint32_t *const gemmf_iq3g  = picolm_iq3xxs_grid();
static const uint8_t  *const gemmf_iq3sg = picolm_iq3xxs_ksigns();
#else
#define gemmf_iq3g  picolm_iq3xxs_grid_dev
#define gemmf_iq3sg picolm_ksigns_iq2xs_dev
#endif

template <int FMT, int BM, int BN>
__global__ void __launch_bounds__(GEMMF_THREADS, 1)
picolm_gpu_gemm_f16_kernel(float *__restrict__ y, const float *__restrict__ x,
                           const uint8_t *__restrict__ w,
                           int S, int I, int O, size_t row_bytes, int x_stride, int y_stride)
{
    static_assert(BM == 64 || BM == 128, "BM");
    static_assert(BN == 32 || BN == 64 || BN == 128, "BN");
    constexpr int MT = BN / 32;                       /* m16 token tiles per warp */
    constexpr int NT = BM / 32;                       /* n8 output tiles per warp */
    constexpr int XU = BN * 8 / GEMMF_THREADS;        /* X chunks (8 values) per thread per slab */
    constexpr int WU = BM * 8 / GEMMF_THREADS;        /* W chunks per thread per slab */
    constexpr int CB = FMT == GEMMF_Q5_K ? 176 : (FMT == GEMMF_Q6_K || FMT == GEMMF_IQ6_K) ? 212
                 : FMT == GEMMF_IQ4_K ? 144 : FMT == GEMMF_IQ3_XXS ? 100
                 : FMT == GEMMF_IQ4_XS ? 136 : FMT == GEMMF_IQ3_K ? 112
                 : FMT == GEMMF_IQ2_K ? 76 : FMT == GEMMF_IQ3_S ? 112
                 : FMT == GEMMF_IQ2_XS ? 76 : 68;
    constexpr int SPS = FMT == GEMMF_Q8_0 ? 1 : 4;    /* slabs per raw stage */

    FA3_DYN_SMEM_PTR(sm);
    uint4  *X4  = (uint4 *)sm;
    uint4  *W4  = X4 + BN * 8;
    uint8_t *raw = sm + (size_t)(BN + BM) * 128;

    const int tid = threadIdx.x, warp = tid >> 5, lane = tid & 31;
    const int g = lane >> 2, tg = lane & 3;
    const int wsx = warp & 1, wox = warp >> 1;        /* token half, output quarter */
    const int tile_s0 = blockIdx.x * BN, tile_o0 = blockIdx.y * BM;
    const int xs = x_stride > 0 ? x_stride : I;
    const int ys = y_stride > 0 ? y_stride : O;
    const int n_slabs = I / GEMMF_BK;
    const int n_stages = n_slabs / SPS;

    /* zero the raw staging area once: rows past O are never fetched, and a stale NaN
     * pattern there would otherwise be decoded (harmless to valid outputs, since each
     * output depends only on its own weight row, but it keeps the data defined) */
    for (int i = tid; i < (int)((size_t)2 * BM * CB / 16); i += GEMMF_THREADS)
        ((uint4 *)raw)[i] = make_uint4(0u, 0u, 0u, 0u);
    __syncthreads();

    /* ---- raw weight stage -> smem (async) ---- */
    auto issue_raw = [&](int c, int buf) {
        uint8_t *dst0 = raw + (size_t)buf * BM * CB;
        if (FMT == GEMMF_Q5_K) {
            for (int u = tid; u < BM * 11; u += GEMMF_THREADS) {
                const int r = u / 11, k = u - r * 11, o = tile_o0 + r;
                if (o < O) fa3_cp16(dst0 + r * CB + k * 16, w + (size_t)o * row_bytes + (size_t)c * 176 + k * 16);
            }
        } else if (FMT == GEMMF_Q8_0) {
            for (int u = tid; u < BM * 17; u += GEMMF_THREADS) {
                const int r = u / 17, k = u - r * 17, o = tile_o0 + r;
                if (o < O) fa3_cp4(dst0 + r * CB + k * 4, w + (size_t)o * row_bytes + (size_t)c * 68 + k * 4);
            }
        } else if (FMT == GEMMF_IQ6_K) {
            /* IQ6_K block = 212 bytes = 53 four-byte chunks. 212 and row_bytes
             * (= n_blocks * 212) are multiples of 4, so every chunk is naturally
             * 4-byte aligned (the launcher guards the base pointer) and the plain
             * Q8_0-style cp4 loop covers the whole stage -- no Q6_K-style window. */
            for (int u = tid; u < BM * 53; u += GEMMF_THREADS) {
                const int r = u / 53, k = u - r * 53, o = tile_o0 + r;
                if (o < O) fa3_cp4(dst0 + r * CB + k * 4, w + (size_t)o * row_bytes + (size_t)c * 212 + k * 4);
            }
        } else if (FMT == GEMMF_IQ4_K) {
            /* IQ4_K block = 144 bytes = 36 four-byte chunks, every chunk
             * 4-byte aligned (144 = 16*9, so row_bytes is 16-aligned when the
             * base pointer is). */
            for (int u = tid; u < BM * 36; u += GEMMF_THREADS) {
                const int r = u / 36, k = u - r * 36, o = tile_o0 + r;
                if (o < O) fa3_cp4(dst0 + r * CB + k * 4, w + (size_t)o * row_bytes + (size_t)c * 144 + k * 4);
            }
        } else if (FMT == GEMMF_IQ4_XS) {
            /* IQ4_XS block = 136 bytes = 34 four-byte chunks, 4-byte aligned
             * (136 = 8*17, so row_bytes is 8-aligned whenever I % 256 == 0). */
            for (int u = tid; u < BM * 34; u += GEMMF_THREADS) {
                const int r = u / 34, k = u - r * 34, o = tile_o0 + r;
                if (o < O) fa3_cp4(dst0 + r * CB + k * 4, w + (size_t)o * row_bytes + (size_t)c * 136 + k * 4);
            }
        } else if (FMT == GEMMF_IQ3_K) {
            /* IQ3_K block = 110 bytes at a 2-byte-aligned address only
             * (110 = 2*55): same Q6_K/IQ3_XXS-style alignment window with
             * 110 in place of 98/210. Payload lands at stage offset (A & 3);
             * CB = 112 covers the worst case (A&3)==2 (112 = 2 (mod 4) keeps
             * A&3 in {0, 2} for every row and chunk). */
            for (int u = tid; u < BM * 28; u += GEMMF_THREADS) {
                const int r = u / 28, k = u - r * 28, o = tile_o0 + r;
                if (o < O) {
                    const size_t A = (size_t)o * row_bytes + (size_t)c * 110;
                    const size_t wa = A & ~(size_t)3;
                    const int nb = (int)(A & 3) + 110, fw = nb >> 2;
                    if (k < fw) fa3_cp4(dst0 + r * CB + k * 4, w + wa + k * 4);
                    else if ((nb & 3) && k == fw)
                        *(uint16_t *)(dst0 + r * CB + k * 4) = *(const uint16_t *)(w + wa + k * 4);
                }
            }
        } else if (FMT == GEMMF_IQ2_K) {
            /* IQ2_K block = 76 bytes = 19 four-byte chunks, 4-byte aligned
             * (76 = 4*19, so row_bytes is 4-aligned whenever I % 256 == 0). */
            for (int u = tid; u < BM * 19; u += GEMMF_THREADS) {
                const int r = u / 19, k = u - r * 19, o = tile_o0 + r;
                if (o < O) fa3_cp4(dst0 + r * CB + k * 4, w + (size_t)o * row_bytes + (size_t)c * 76 + k * 4);
            }
        } else if (FMT == GEMMF_IQ3_S) {
            /* IQ3_S block = 110 bytes at a 2-byte-aligned address only
             * (110 = 2*55): same Q6_K/IQ3_XXS/IQ3_K-style alignment window
             * with 110 in place of 98/210. Payload lands at stage offset
             * (A & 3); CB = 112 covers the worst case (A&3)==2. */
            for (int u = tid; u < BM * 28; u += GEMMF_THREADS) {
                const int r = u / 28, k = u - r * 28, o = tile_o0 + r;
                if (o < O) {
                    const size_t A = (size_t)o * row_bytes + (size_t)c * 110;
                    const size_t wa = A & ~(size_t)3;
                    const int nb = (int)(A & 3) + 110, fw = nb >> 2;
                    if (k < fw) fa3_cp4(dst0 + r * CB + k * 4, w + wa + k * 4);
                    else if ((nb & 3) && k == fw)
                        *(uint16_t *)(dst0 + r * CB + k * 4) = *(const uint16_t *)(w + wa + k * 4);
                }
            }
        } else if (FMT == GEMMF_IQ2_XS) {
            /* IQ2_XS block = 74 bytes = 18 four-byte chunks + 2 tail bytes,
             * 2-byte aligned only (74 = 2*37): Q6_K-style alignment window,
             * payload at stage offset (A & 3). CB = 76 covers the worst case
             * (A&3)==2. */
            for (int u = tid; u < BM * 19; u += GEMMF_THREADS) {
                const int r = u / 19, k = u - r * 19, o = tile_o0 + r;
                if (o < O) {
                    const size_t A = (size_t)o * row_bytes + (size_t)c * 74;
                    const size_t wa = A & ~(size_t)3;
                    const int nb = (int)(A & 3) + 74, fw = nb >> 2;
                    if (k < fw) fa3_cp4(dst0 + r * CB + k * 4, w + wa + k * 4);
                    else if ((nb & 3) && k == fw)
                        *(uint16_t *)(dst0 + r * CB + k * 4) = *(const uint16_t *)(w + wa + k * 4);
                }
            }
        } else if (FMT == GEMMF_IQ3_XXS) {
            /* IQ3_XXS block = 98 bytes at a 2-byte-aligned address only
             * (98 = 2*49): the Q6_K-style alignment window with 98 in place
             * of 210. Payload lands at stage offset (A & 3); CB = 100 covers
             * the worst case (A&3)==2 since 98 = 2 (mod 4) keeps A&3 in
             * {0, 2} for every row and chunk. */
            for (int u = tid; u < BM * 25; u += GEMMF_THREADS) {
                const int r = u / 25, k = u - r * 25, o = tile_o0 + r;
                if (o < O) {
                    const size_t A = (size_t)o * row_bytes + (size_t)c * 98;
                    const size_t wa = A & ~(size_t)3;
                    const int nb = (int)(A & 3) + 98, fw = nb >> 2;
                    if (k < fw) fa3_cp4(dst0 + r * CB + k * 4, w + wa + k * 4);
                    else if ((nb & 3) && k == fw)
                        *(uint16_t *)(dst0 + r * CB + k * 4) = *(const uint16_t *)(w + wa + k * 4);
                }
            }
        } else {
            /* Q6_K superblock = 210 bytes at a 2-byte-aligned address: copy through a
             * 4-byte-aligned window starting at A & ~3. The payload then sits at
             * offset (A & 3) inside the row's smem stage. The last 2 bytes of a
             * window that starts aligned are copied with a plain load/store so the
             * copy never reads past the end of the tensor. */
            for (int u = tid; u < BM * 53; u += GEMMF_THREADS) {
                const int r = u / 53, k = u - r * 53, o = tile_o0 + r;
                if (o < O) {
                    const size_t A = (size_t)o * row_bytes + (size_t)c * 210;
                    const size_t wa = A & ~(size_t)3;
                    const int nb = (int)(A & 3) + 210, fw = nb >> 2;
                    if (k < fw) fa3_cp4(dst0 + r * CB + k * 4, w + wa + k * 4);
                    else if ((nb & 3) && k == fw)
                        *(uint16_t *)(dst0 + r * CB + k * 4) = *(const uint16_t *)(w + wa + k * 4);
                }
            }
        }
    };

    /* ---- activation slab: fp32 global -> registers (prefetch), then -> fp16 smem ---- */
    float4 xr[XU][2];
    auto load_x = [&](int slab) {
        const int k0 = slab * GEMMF_BK;
        for (int i = 0; i < XU; i++) {
            const int u = tid + i * GEMMF_THREADS, r = u >> 3, c = u & 7, s = tile_s0 + r;
            if (s < S) {
                const float4 *p = (const float4 *)(x + (size_t)s * xs + k0 + c * 8);
                xr[i][0] = p[0]; xr[i][1] = p[1];
            } else {
                xr[i][0] = make_float4(0.f, 0.f, 0.f, 0.f); xr[i][1] = xr[i][0];
            }
        }
    };
    auto sat = [](float v) { return fminf(fmaxf(v, -65504.f), 65504.f); };   /* NaN propagates */
    auto store_x = [&]() {
        for (int i = 0; i < XU; i++) {
            const int u = tid + i * GEMMF_THREADS, r = u >> 3, c = u & 7;
            X4[FA3_SW(r, c, 8)] = make_uint4(
                fa3_pack2(sat(xr[i][0].x), sat(xr[i][0].y)), fa3_pack2(sat(xr[i][0].z), sat(xr[i][0].w)),
                fa3_pack2(sat(xr[i][1].x), sat(xr[i][1].y)), fa3_pack2(sat(xr[i][1].z), sat(xr[i][1].w)));
        }
    };

    /* ---- weight slab: raw smem -> fp16 swizzled tile. `sub` = slab within the stage ---- */
    auto decode = [&](int c, int sub, int buf) {
        const uint8_t *rawb = raw + (size_t)buf * BM * CB;
        for (int i = 0; i < WU; i++) {
            const int u = tid + i * GEMMF_THREADS, r = u >> 3, c8 = u & 7;
            const uint8_t *rr = rawb + (size_t)r * CB;
            uint32_t o4[4];
            if (FMT == GEMMF_Q5_K) {
                /* values 0..31 of the slab = low nibbles of qs[32*sub + l] (sub-block 2*sub),
                 * values 32..63 = high nibbles (sub-block 2*sub+1); the 5th bit of value l in
                 * sub-block jj is bit jj of qh[l]. */
                const int half = c8 >> 2, l0 = (c8 & 3) * 8, jj = 2 * sub + half;
                const uint2 qs = *(const uint2 *)(rr + 48 + 32 * sub + l0);
                const uint2 qh = *(const uint2 *)(rr + 16 + l0);
                const uint32_t sh = 4u * (uint32_t)half, bp = (uint32_t)jj;
                const uint32_t qa = ((qs.x >> sh) & 0x0F0F0F0Fu) | (((qh.x >> bp) & 0x01010101u) << 4);
                const uint32_t qb = ((qs.y >> sh) & 0x0F0F0F0Fu) | (((qh.y >> bp) & 0x01010101u) << 4);
                const uint8_t *p = rr + 4;                         /* 12 packed 6-bit scales/mins */
                uint32_t sc, mn;
                if (jj < 4) { sc = p[jj] & 63u; mn = p[jj + 4] & 63u; }
                else {
                    sc = (uint32_t)((p[jj + 4] & 0xF) | ((p[jj - 4] >> 6) << 4));
                    mn = (uint32_t)((p[jj + 4] >> 4) | ((p[jj] >> 6) << 4));
                }
                const float d  = fa3_f16_to_f32(gemmf_ld16(rr)), dm = fa3_f16_to_f32(gemmf_ld16(rr + 2));
                const float sa = d * (float)sc, sb = dm * (float)mn;
                o4[0] = fa3_pack2(sa * gemmf_u8f(qa, 0) - sb, sa * gemmf_u8f(qa, 1) - sb);
                o4[1] = fa3_pack2(sa * gemmf_u8f(qa, 2) - sb, sa * gemmf_u8f(qa, 3) - sb);
                o4[2] = fa3_pack2(sa * gemmf_u8f(qb, 0) - sb, sa * gemmf_u8f(qb, 1) - sb);
                o4[3] = fa3_pack2(sa * gemmf_u8f(qb, 2) - sb, sa * gemmf_u8f(qb, 3) - sb);
            } else if (FMT == GEMMF_Q8_0) {
                const uint8_t *bp = rr + (c8 >> 2) * 34;            /* 2 blocks per slab */
                const int l0 = (c8 & 3) * 8;
                const float d = fa3_f16_to_f32(gemmf_ld16(bp));
                float v[8];
                for (int e = 0; e < 4; e++) {
                    const uint32_t q = gemmf_ld16(bp + 2 + l0 + 2 * e);
                    v[2 * e]     = d * (float)(int)(int8_t)(uint8_t)(q & 0xFFu);
                    v[2 * e + 1] = d * (float)(int)(int8_t)(uint8_t)(q >> 8);
                }
                for (int e = 0; e < 4; e++) o4[e] = fa3_pack2(v[2 * e], v[2 * e + 1]);
            } else if (FMT == GEMMF_IQ6_K) {
                /* IQ6_K (GGUF 141): 212-byte block per 256 values = 4 slabs of 64.
                 * block_iq6_k layout: d(2) extra(2) scales[16] qs[128] qh[64].
                 * dequantize_row_iq6_k() fills dst[j], dst[j+16], dst[j+32],
                 * dst[j+48] of sub-block `sub` from groups g=0..3:
                 *   g=0: qs[j]    low nibble, qh[j]    bits shift..shift+1
                 *   g=1: qs[j+16] low nibble, qh[j+16] bits shift..shift+1
                 *   g=2: qs[j]    high nibble, qh[j]    bits shift+2..shift+3
                 *   g=3: qs[j+16] high nibble, qh[j+16] bits shift+2..shift+3
                 * with shift = 4*(sub&1) and the qh base advanced by 32 for sub>=2;
                 * q = nibble | hi2<<4, value = d*scales[4*sub+g] * (lut[q]-128+m),
                 * m = bit (4*sub+g) of the uint16 `extra` at byte 2.
                 * The thread's 8 values (c8*8..c8*8+7) share one group g = c8>>1
                 * and j0 = (c8&1)*8, and the qs/qh BYTE index is the same
                 * (j0 + t + 16*(g&1)) for both, so two uint32 loads cover them.
                 * Same fp32 op order as the reference (d*sc first, then one
                 * multiply by lut-128+m), so the emulator's identity test
                 * matches dequantize_row_iq6_k bit for bit. */
                const int g = c8 >> 1, j0 = (c8 & 1) * 8;
                const float d = fa3_f16_to_f32(gemmf_ld16(rr));
                const float dl = d * (float)(int8_t)rr[4 + 4 * sub + g];
                const int eb = 4 * sub + g;
                const int m = (int)((rr[2 + (eb >> 3)] >> (eb & 7)) & 1u);
                const int shn = (g & 2) ? 4 : 0;          /* low vs high nibble */
                const int shh = 4 * (sub & 1) + (g & 2);  /* 2-bit field in qh   */
                const int qo = 20 + 32 * sub + 16 * (g & 1) + j0;
                const int ho = 148 + 32 * (sub >> 1) + 16 * (g & 1) + j0;
                const uint32_t qs0 = *(const uint32_t *)(rr + qo);
                const uint32_t qs1 = *(const uint32_t *)(rr + qo + 4);
                const uint32_t qh0 = *(const uint32_t *)(rr + ho);
                const uint32_t qh1 = *(const uint32_t *)(rr + ho + 4);
                const uint32_t qa = ((qs0 >> shn) & 0x0F0F0F0Fu) | (((qh0 >> shh) & 0x03030303u) << 4);
                const uint32_t qb = ((qs1 >> shn) & 0x0F0F0F0Fu) | (((qh1 >> shh) & 0x03030303u) << 4);
                const uint32_t qs4[2] = { qa, qb };
                float v[8];
                for (int t = 0; t < 8; t++) {
                    const uint32_t q = (qs4[t >> 2] >> (8 * (t & 3))) & 0xFFu;
                    v[t] = dl * (float)((int)gemmf_iq6k_lut[q] - 128 + m);
                }
                for (int e = 0; e < 4; e++) o4[e] = fa3_pack2(v[2 * e], v[2 * e + 1]);
            } else if (FMT == GEMMF_IQ4_K) {
                /* IQ4_K (GGUF 139): 144-byte block per 256 values = 4 slabs of
                 * 64. block_iq4_k layout: d(2) extra(2) scales_h[4] scales_l[8]
                 * qs[128]. dequantize_row_iq4_k() per 32-value sub-block jj:
                 *   sh  = scales_h[jj/2] >> (4*(jj%2))         (low 2 bits used)
                 *   dl1 = d * (((scales_l[jj] & 0xf) | ((sh << 4) & 0x30)) - 32)
                 *   dl2 = d * (((scales_l[jj] >> 4)   | ((sh << 2) & 0x30)) - 32)
                 *   values  0..15 = dl1 * lut[(extra>>(2*jj)   & 1)*16 + qs[j]&0xf]
                 *   values 16..31 = dl2 * lut[(extra>>(2*jj+1) & 1)*16 + qs[j]>>4]
                 * lut = iq4k_values (32 entries), qs advances 16 bytes per
                 * sub-block. Thread mapping: within the sub-block, elements
                 * 0..15 are the LOW nibbles of qs[0..15] and 16..31 the HIGH
                 * nibbles of the SAME 16 bytes (unlike Q5_K, whose halves use
                 * different bytes). Thread c8 covers slab values 8*c8..8*c8+7:
                 *   jj = 2*sub + (c8>>2)   sub-block
                 *   lo = (c8>>1)&1         low/high nibble half
                 *   bo = (c8&1)*8          byte offset 0 or 8 in qs[16*jj..]
                 * so the 8 values are one nibble of each of 8 consecutive
                 * bytes = two uint32 loads. All 16 bytes are covered because
                 * bo spans 0,8 within each half. */
                const int jj = 2 * sub + (c8 >> 2);
                const int lo = (c8 >> 1) & 1, bo = (c8 & 1) * 8;
                const float d = fa3_f16_to_f32(gemmf_ld16(rr));
                const uint8_t shb = rr[4 + (jj >> 1)], slb = rr[8 + jj];
                /* 4-bit window for sub-block jj; scale1 (lo=0) takes its bits
                 * 0-1, scale2 (lo=1) its bits 2-3 (matches (sh<<4)&0x30 and
                 * (sh<<2)&0x30 in dequantize_row_iq4_k) */
                const uint32_t shw = (uint32_t)(shb >> (4 * (jj & 1))) & 0xFu;
                const uint32_t sc = lo ? ((slb >> 4) | ((shw & 0xCu) << 2))
                                       : ((slb & 0xfu) | ((shw & 3u) << 4));
                const float dl = d * (float)((int)sc - 32);
                const int tb = (int)((gemmf_ld16(rr + 2) >> (2 * jj + lo)) & 1u) << 4;
                const uint32_t qa = *(const uint32_t *)(rr + 16 + 16 * jj + bo);
                const uint32_t qb = *(const uint32_t *)(rr + 16 + 16 * jj + bo + 4);
                const uint32_t qs4[2] = { qa, qb };
                float v[8];
                for (int t = 0; t < 8; t++) {
                    const uint32_t byte = (qs4[t >> 2] >> (8 * (t & 3))) & 0xFFu;
                    v[t] = dl * (float)(int)gemmf_iq4k_lut[tb + ((byte >> (4 * lo)) & 0xFu)];
                }
                for (int e = 0; e < 4; e++) o4[e] = fa3_pack2(v[2 * e], v[2 * e + 1]);
            } else if (FMT == GEMMF_IQ3_XXS) {
                /* IQ3_XXS (GGUF 18): 98-byte block per 256 values = 4 slabs of
                 * 64, staged through the alignment window, so the payload
                 * starts at rr + (A & 3) with A recomputed per row exactly as
                 * in issue_raw. block_iq3_xxs layout: d(2) qs[96], qs[0..63]
                 * grid indices, qs[64..95] scales_and_signs. Per 32-value
                 * sub-block ib32:
                 *   aux32 = u32 at sas + 4*ib32 (LE)
                 *   db    = d * (0.5f + (aux32 >> 28)) * 0.5f
                 *   l = 0..3: signs = ksigns_iq2xs[(aux32 >> 7*l) & 127]
                 *             g1 = grid[qs[8*ib32 + 2*l]] (4 int8 values)
                 *             g2 = grid[qs[8*ib32 + 2*l + 1]]
                 *             values 8l..8l+3   = db * g1[j] * (signs>>j    &1 ? -1 : 1)
                 *             values 8l+4..8l+7 = db * g2[j] * (signs>>j+4 &1 ? -1 : 1)
                 * Thread c8 covers slab values 8*c8..8*c8+7 = exactly one
                 * l-group: ib32 = 2*sub + (c8>>2), l = c8&3. Its two grid
                 * bytes sit at qs[8*ib32 + 2*l] and +1 (one uint16 load);
                 * grid entry bytes j = 0..3 little-endian give values j. */
                const int ib32 = 2 * sub + (c8 >> 2), l = c8 & 3;
                const size_t A3 = (size_t)(tile_o0 + r) * row_bytes + (size_t)c * 98;
                const uint8_t *r3 = rr + (A3 & 3);          /* payload start in the window */
                const float d = fa3_f16_to_f32(gemmf_ld16(r3));
                const uint32_t aux32 = (uint32_t)r3[66 + 4 * ib32]
                                     | ((uint32_t)r3[67 + 4 * ib32] << 8)
                                     | ((uint32_t)r3[68 + 4 * ib32] << 16)
                                     | ((uint32_t)r3[69 + 4 * ib32] << 24);
                const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
                const uint32_t signs = gemmf_iq3sg[(aux32 >> (7 * l)) & 127u];
                const uint32_t g1 = gemmf_iq3g[r3[2 + 8 * ib32 + 2 * l]];
                const uint32_t g2 = gemmf_iq3g[r3[2 + 8 * ib32 + 2 * l + 1]];
                float v[8];
                for (int j = 0; j < 4; j++) {
                    const float s1 = ((signs >> j) & 1u) ? -1.f : 1.f;
                    const float s2 = ((signs >> (j + 4)) & 1u) ? -1.f : 1.f;
                    v[j]     = db * (float)(int)(uint8_t)(g1 >> (8 * j)) * s1;
                    v[j + 4] = db * (float)(int)(uint8_t)(g2 >> (8 * j)) * s2;
                }
                for (int e = 0; e < 4; e++) o4[e] = fa3_pack2(v[2 * e], v[2 * e + 1]);
            } else if (FMT == GEMMF_IQ4_XS) {
                /* IQ4_XS (GGUF 23): 136-byte block per 256 values = 4 slabs of
                 * 64. block_iq4_xs layout: d(2) scales_h(2, uint16)
                 * scales_l[4] qs[128]. Same nibble geometry as IQ4_K -- per
                 * 32-value sub-block, elements 0..15 are the LOW nibbles of
                 * qs[0..15] and 16..31 the HIGH nibbles of the SAME bytes --
                 * but a single 16-entry LUT (kvalues_iq4nl, no extra-bit table
                 * select) and ONE 6-bit scale per sub-block assembled from
                 * scales_l[jj/2] nibble (selected by jj parity, NOT by the
                 * low/high value half) plus 2 bits from scales_h at bit
                 * 2*jj: ls = sl_nib | (shw << 4), dl = d * (ls - 32).
                 * Thread mapping identical to IQ4_K: jj = 2*sub + (c8>>2),
                 * lo = (c8>>1)&1, bo = (c8&1)*8, two uint32 loads. */
                const int jj = 2 * sub + (c8 >> 2);
                const int lo = (c8 >> 1) & 1, bo = (c8 & 1) * 8;
                const float d = fa3_f16_to_f32(gemmf_ld16(rr));
                const uint32_t sh16 = gemmf_ld16(rr + 2);
                const uint8_t slb = rr[4 + (jj >> 1)];
                const uint32_t shw = (sh16 >> (2 * jj)) & 3u;
                /* scales_l nibble selected by sub-block parity, NOT by the
                 * low/high value half -- both halves of sub-block jj share
                 * one 6-bit scale (unlike IQ4_K's two scales per byte). */
                const uint32_t sc = (((jj & 1) ? (uint32_t)(slb >> 4) : (slb & 0xfu)) | (shw << 4));
                const float dl = d * (float)((int)sc - 32);
                const uint32_t qa = *(const uint32_t *)(rr + 8 + 16 * jj + bo);
                const uint32_t qb = *(const uint32_t *)(rr + 8 + 16 * jj + bo + 4);
                const uint32_t qs4[2] = { qa, qb };
                float v[8];
                for (int t = 0; t < 8; t++) {
                    const uint32_t byte = (qs4[t >> 2] >> (8 * (t & 3))) & 0xFFu;
                    v[t] = dl * (float)(int)gemmf_iq4nl_lut[(byte >> (4 * lo)) & 0xFu];
                }
                for (int e = 0; e < 4; e++) o4[e] = fa3_pack2(v[2 * e], v[2 * e + 1]);
            } else if (FMT == GEMMF_IQ3_K) {
                /* IQ3_K (GGUF 138): 110-byte block per 256 values = 4 slabs
                 * of 64. block_iq3_k layout: d(2) extra(2) scales_h(2)
                 * scales_l[8] qs[64] qh[32]. Per 32-value sub-block ib32:
                 *   dl1 = d * (2*(scales_l[ib32] & 0xf)+1) * (sh bit 2*ib32   ? -1 : 1)
                 *   dl2 = d * (2*(scales_l[ib32] >> 4)   +1) * (sh bit 2*ib32+1 ? -1 : 1)
                 *   LUT base for values 0..15  = extra bit 2*ib32   ? lut+8 : lut
                 *   LUT base for values 16..31 = extra bit 2*ib32+1 ? lut+8 : lut
                 * (sh and extra are consumed 2 bits per sub-block.)
                 *   value 32*ib32 + j    (j 0..15) = dl1 * lut3[3-bit code]
                 *   value 32*ib32 + j+16          = dl2 * lut3[3-bit code]
                 * 3-bit code = ((qs >> shift_l) & 3) | (qh bit << 2) with
                 * shift_l = 2*(ib32 & 3), shift_h = ib32 & 7. qs bytes: the
                 * 64-byte qs area is two 32-byte chunks (chunk g = ib32>>2,
                 * advanced when shift_l wraps); within a chunk, bytes 0..15
                 * hold the dl1 half and 16..31 the dl2 half. qh byte j holds
                 * the high bit of value 32*ib32 + j for ALL 8 sub-blocks
                 * (bit ib32) -- qh is NOT advanced per sub-block; qh bytes
                 * 16..31 serve the dl2 half.
                 * Thread mapping: ib32 = 2*sub + (c8>>2), lo = (c8>>1)&1
                 * selects the dl1/dl2 half (scale nibble, extra bit, qh half
                 * AND qs half together), bo = (c8&1)*8, two uint32 loads. */
                const int ib32 = 2 * sub + (c8 >> 2);
                const int lo = (c8 >> 1) & 1, bo = (c8 & 1) * 8;
                const size_t A3 = (size_t)(tile_o0 + r) * row_bytes + (size_t)c * 110;
                const uint8_t *rk = rr + (A3 & 3);          /* payload start in the window */
                const float d = fa3_f16_to_f32(gemmf_ld16(rk));
                const uint32_t extra = gemmf_ld16(rk + 2);
                const uint32_t sh16 = gemmf_ld16(rk + 4);
                const uint8_t slb = rk[6 + ib32];
                const int shb = 2 * ib32 + lo;
                const float dl = d * (float)((2 * (int)((slb >> (4 * lo)) & 0xFu) + 1) *
                                             (((sh16 >> shb) & 1u) ? -1 : 1));
                const int tb = (int)((extra >> shb) & 1u) * 8;
                /* rk is only 2-aligned (window staging), so all 4-byte reads
                 * are pairs of 2-aligned uint16 loads (same as Q6_K's ql/qh) */
                const int qo = 14 + 32 * (ib32 >> 2) + 16 * lo + bo;
                const int ho = 78 + 16 * lo + bo;
                const uint32_t qa = gemmf_ld16(rk + qo)     | (gemmf_ld16(rk + qo + 2) << 16);
                const uint32_t qb = gemmf_ld16(rk + qo + 4) | (gemmf_ld16(rk + qo + 6) << 16);
                const uint32_t ha = gemmf_ld16(rk + ho)     | (gemmf_ld16(rk + ho + 2) << 16);
                const uint32_t hb = gemmf_ld16(rk + ho + 4) | (gemmf_ld16(rk + ho + 6) << 16);
                const uint32_t qs4[2] = { qa, qb }, qh4[2] = { ha, hb };
                const int shift_l = 2 * (ib32 & 3), shift_h = ib32 & 7;
                float v[8];
                for (int t = 0; t < 8; t++) {
                    const uint32_t qby = (qs4[t >> 2] >> (8 * (t & 3))) & 0xFFu;
                    const uint32_t hby = (qh4[t >> 2] >> (8 * (t & 3))) & 0xFFu;
                    const int idx = (int)((qby >> shift_l) & 3u) | (int)((hby >> shift_h) & 1u) << 2;
                    v[t] = dl * (float)(int)gemmf_iq3k_lut[tb + idx];
                }
                for (int e = 0; e < 4; e++) o4[e] = fa3_pack2(v[2 * e], v[2 * e + 1]);
            } else if (FMT == GEMMF_IQ2_K) {
                /* IQ2_K (GGUF 137): 76-byte block per 256 values = 4 slabs
                 * of 64. block_iq2_k layout: d(2) extra(2) scales[8] qs[64].
                 * Per 32-value sub-block ib32:
                 *   dl1 = d * ((scales[ib32] & 0xf) - 8)   -- values 0..15
                 *   dl2 = d * ((scales[ib32] >> 4)    - 8) -- values 16..31
                 *   LUT half for values 0..15  = extra bit 2*ib32
                 *   LUT half for values 16..31 = extra bit 2*ib32+1
                 *   (4-entry halves of iq2nl_values, 2-bit codes 0..3)
                 *   value 32*ib32 + j    = dl1 * lut2[tb1 + ((qs[j] >> shift) & 3)]
                 *   value 32*ib32 + j+16 = dl2 * lut2[tb2 + ((qs[j+16] >> shift) & 3)]
                 * with shift = 2*(ib32 & 3); qs chunk g = ib32>>2 advances 32
                 * bytes (bytes 0..15 = dl1 half, 16..31 = dl2 half).
                 * Thread mapping identical to IQ3_K: ib32 = 2*sub + (c8>>2),
                 * lo = (c8>>1)&1 selects the dl1/dl2 half (scale nibble,
                 * extra bit AND qs half together), bo = (c8&1)*8, two
                 * uint32 loads (12 + 32*(ib32>>2) + 16*lo + bo is 4-aligned). */
                const int ib32 = 2 * sub + (c8 >> 2);
                const int lo = (c8 >> 1) & 1, bo = (c8 & 1) * 8;
                const float d = fa3_f16_to_f32(gemmf_ld16(rr));
                const uint32_t extra = gemmf_ld16(rr + 2);
                const uint8_t slb = rr[4 + ib32];
                const float dl = d * (float)((int)((slb >> (4 * lo)) & 0xFu) - 8);
                const int tb = (int)((extra >> (2 * ib32 + lo)) & 1u) * 4;
                const int qo = 12 + 32 * (ib32 >> 2) + 16 * lo + bo;
                const uint32_t qa = *(const uint32_t *)(rr + qo);
                const uint32_t qb = *(const uint32_t *)(rr + qo + 4);
                const uint32_t qs4[2] = { qa, qb };
                const int shift = 2 * (ib32 & 3);
                float v[8];
                for (int t = 0; t < 8; t++) {
                    const uint32_t qby = (qs4[t >> 2] >> (8 * (t & 3))) & 0xFFu;
                    v[t] = dl * (float)(int)gemmf_iq2k_lut[tb + (int)((qby >> shift) & 3u)];
                }
                for (int e = 0; e < 4; e++) o4[e] = fa3_pack2(v[2 * e], v[2 * e + 1]);
            } else if (FMT == GEMMF_IQ3_S) {
                /* IQ3_S (GGUF 21): 110-byte block per 256 values = 4 slabs
                 * of 64, staged through the alignment window (payload at
                 * rr + (A & 3), recomputed per row exactly as in issue_raw).
                 * block_iq3_s layout: d(2) qs[64] qh[8] signs[32] scales[4].
                 * dequantize_row_iq3_s() processes sub-block PAIRS p = 0..3
                 * (64 values per pair):
                 *   db1 = d * (1 + 2*(scales[p] & 0xf))  -- first half (32 vals)
                 *   db2 = d * (1 + 2*(scales[p] >> 4))   -- second half
                 *   first half:  qh byte 2p,   signs bytes 8p+0..3
                 *   second half: qh byte 2p+1, signs bytes 8p+4..7
                 *   per l-group l = 0..3 (8 values): grid indices
                 *     g1i = qs[16p + 2l]     | ((qh_byte << (8-2l)) & 256)
                 *     g2i = qs[16p + 2l + 1] | ((qh_byte << (7-2l)) & 256)
                 *     values 8l..8l+3   = db * grid1[j] * (signs[l]>>j    &1 ? -1:1)
                 *     values 8l+4..8l+7 = db * grid2[j] * (signs[l]>>j+4 &1 ? -1:1)
                 * grid = iq3s_grid (512 packed uint32, byte j = value j).
                 * Thread mapping: p = sub, lo = c8>>2 selects the half
                 * (scale nibble, qh byte AND signs quarter together),
                 * l = c8&3 selects the l-group, bo = (c8&1)*8 splits each
                 * l-group's 8 values into two 4-value loads (grid1/grid2
                 * are the two uint32s). All loads uint16/byte (payload is
                 * only 2-aligned). */
                const int p = sub, lo = c8 >> 2, l = c8 & 3;
                const size_t A3 = (size_t)(tile_o0 + r) * row_bytes + (size_t)c * 110;
                const uint8_t *rk = rr + (A3 & 3);          /* payload start in the window */
                const float d = fa3_f16_to_f32(gemmf_ld16(rk));
                const uint8_t slb = rk[106 + p];
                const float db = d * (float)(1 + 2 * (int)((slb >> (4 * lo)) & 0xFu));
                const uint8_t qhb = rk[66 + 2 * p + lo];
                const int qbase = 2 + 16 * p + 8 * lo + 2 * l;
                const int so = 74 + 8 * p + 4 * lo + l;
                const uint32_t g1i = (uint32_t)rk[qbase] | ((uint32_t)(qhb << (8 - 2 * l)) & 256u);
                const uint32_t g2i = (uint32_t)rk[qbase + 1] | ((uint32_t)(qhb << (7 - 2 * l)) & 256u);
                const uint32_t g1 = gemmf_iq3sg_grid[g1i], g2 = gemmf_iq3sg_grid[g2i];
                const uint8_t sg = rk[so];
                float v[8];
                for (int t = 0; t < 4; t++) {
                    const float s1 = ((sg >> t) & 1u) ? -1.f : 1.f;
                    const float s2 = ((sg >> (t + 4)) & 1u) ? -1.f : 1.f;
                    v[t]     = db * (float)(int)(uint8_t)(g1 >> (8 * t)) * s1;
                    v[t + 4] = db * (float)(int)(uint8_t)(g2 >> (8 * t)) * s2;
                }
                for (int e = 0; e < 4; e++) o4[e] = fa3_pack2(v[2 * e], v[2 * e + 1]);
            } else if (FMT == GEMMF_IQ2_XS) {
                /* IQ2_XS (GGUF 17): 74-byte block per 256 values = 4 slabs
                 * of 64, staged through the alignment window (payload at
                 * rr + (A & 3), recomputed per row exactly as in issue_raw).
                 * block_iq2_xs layout: d(2) qs[32] as uint16 codes (2)
                 * scales[8] (66).
                 * dequantize_row_iq2_xs() processes 32-value sub-blocks
                 * ib32 = 0..7:
                 *   db0 = d * (0.5 + (scales[ib32] & 0xf)) * 0.25  -- vals 0..15
                 *   db1 = d * (0.5 + (scales[ib32] >> 4))   * 0.25  -- vals 16..31
                 *   per l-group l = 0..3 (8 values):
                 *     code = uint16 qs[4*ib32 + l]  (grid idx low 9 bits,
                 *            sign-byte idx high 7 bits)
                 *     grid = iq2xs_grid[gidx] (512-entry uint64 table, byte
                 *            j of the entry = value j)
                 *     signs = ksigns_iq2xs[sidx], value j sign = bit j
                 *     value 8l+j = db[l/2] * grid_byte_j * sign_j
                 * Thread mapping: ib32 = 2*sub + (c8>>2), l = c8&3,
                 * lo = l>>1 selects the scale nibble half (db[l/2]).
                 * All loads uint16/byte (payload is only 2-aligned). */
                const int ib32 = 2 * sub + (c8 >> 2), l = c8 & 3, lo = l >> 1;
                const size_t A2 = (size_t)(tile_o0 + r) * row_bytes + (size_t)c * 74;
                const uint8_t *rk = rr + (A2 & 3);          /* payload start in the window */
                const float d = fa3_f16_to_f32(gemmf_ld16(rk));
                const uint8_t slb = rk[66 + ib32];
                const float db = d * (0.5f + (float)((lo ? (slb >> 4) : slb) & 0xFu)) * 0.25f;
                const int qo = 2 + 2 * (4 * ib32 + l);
                const uint16_t code = (uint16_t)(rk[qo] | ((uint16_t)rk[qo + 1] << 8));
                const uint64_t g = gemmf_iq2xsg[code & 511u];
                const uint8_t sg = gemmf_iq2xsgs[(code >> 9) & 127u];
                float v[8];
                for (int t = 0; t < 8; t++)
                    v[t] = db * (float)(int)(uint8_t)(g >> (8 * t)) *
                           (((sg >> t) & 1u) ? -1.f : 1.f);
                for (int e = 0; e < 4; e++) o4[e] = fa3_pack2(v[2 * e], v[2 * e + 1]);
            } else {
                /* Q6_K: slab = 64 values = two 32-groups of one 128-half. gg = group + 2*pr
                 * selects y[l + 32*gg] of the reference: ql nibble (lo for gg<2, hi for gg>=2),
                 * ql byte offset 32*(gg&1), qh bits 2*gg..2*gg+1, scale index 8h + 2*gg + l/16. */
                const int h = sub >> 1, pr = sub & 1, group = c8 >> 2, l0 = (c8 & 3) * 8, gg = group + 2 * pr;
                const size_t A = (size_t)(tile_o0 + r) * row_bytes + (size_t)c * 210;
                const uint8_t *r6 = rr + (A & 3);                   /* payload start inside the window */
                const uint8_t *qlp = r6 + 64 * h + 32 * group + l0;
                const uint8_t *qhp = r6 + 128 + 32 * h + l0;
                const uint32_t ql0 = gemmf_ld16(qlp)     | (gemmf_ld16(qlp + 2) << 16);
                const uint32_t ql1 = gemmf_ld16(qlp + 4) | (gemmf_ld16(qlp + 6) << 16);
                const uint32_t qh0 = gemmf_ld16(qhp)     | (gemmf_ld16(qhp + 2) << 16);
                const uint32_t qh1 = gemmf_ld16(qhp + 4) | (gemmf_ld16(qhp + 6) << 16);
                const uint32_t ns = pr ? 4u : 0u, hs = 2u * (uint32_t)gg;
                const uint32_t qa = ((ql0 >> ns) & 0x0F0F0F0Fu) | (((qh0 >> hs) & 0x03030303u) << 4);
                const uint32_t qb = ((ql1 >> ns) & 0x0F0F0F0Fu) | (((qh1 >> hs) & 0x03030303u) << 4);
                const int sci = (int)(int8_t)r6[192 + 8 * h + 2 * gg + (l0 >> 4)];
                const float d = fa3_f16_to_f32(gemmf_ld16(r6 + 208));
                const float ds = d * (float)sci;                    /* d * sc, then * q (reference order) */
                o4[0] = fa3_pack2(ds * (gemmf_u8f(qa, 0) - 32.f), ds * (gemmf_u8f(qa, 1) - 32.f));
                o4[1] = fa3_pack2(ds * (gemmf_u8f(qa, 2) - 32.f), ds * (gemmf_u8f(qa, 3) - 32.f));
                o4[2] = fa3_pack2(ds * (gemmf_u8f(qb, 0) - 32.f), ds * (gemmf_u8f(qb, 1) - 32.f));
                o4[3] = fa3_pack2(ds * (gemmf_u8f(qb, 2) - 32.f), ds * (gemmf_u8f(qb, 3) - 32.f));
            }
            W4[FA3_SW(r, c8, 8)] = make_uint4(o4[0], o4[1], o4[2], o4[3]);
        }
    };

    float acc[MT][NT][4];
#pragma unroll
    for (int a = 0; a < MT; a++)
#pragma unroll
        for (int b = 0; b < NT; b++) { acc[a][b][0] = acc[a][b][1] = acc[a][b][2] = acc[a][b][3] = 0.f; }

    /* ldmatrix lane addressing: A = X rows (like Q in FA3), B = W rows (like K in FA3) */
    const int lj = lane >> 3, lr = lane & 7;
    const int a_row0 = wsx * (BN / 2) + (lj & 1) * 8 + lr;       /* + mt*16 */
    const int b_row0 = wox * (BM / 4) + (lj >> 1) * 8 + lr;      /* + np*16 */

    issue_raw(0, 0);
    fa3_cp_commit();
    load_x(0);

    for (int c = 0; c < n_stages; c++) {
        if (c + 1 < n_stages) issue_raw(c + 1, (c + 1) & 1);
        fa3_cp_commit();                 /* always commit so wait_group counting stays uniform */
        fa3_cp_wait1();                  /* this thread's copies for stage c have landed */
        __syncthreads();                 /* ...and everyone's are visible */

        for (int sub = 0; sub < SPS; sub++) {
            const int slab = c * SPS + sub;
            decode(c, sub, c & 1);
            store_x();
            if (slab + 1 < n_slabs) load_x(slab + 1);   /* prefetch next slab; consumed after the barriers */
            __syncthreads();

#pragma unroll
            for (int ks = 0; ks < GEMMF_BK / 16; ks++) {
                uint32_t a[MT][4];
#pragma unroll
                for (int mt = 0; mt < MT; mt++)
                    fa3_ldsm_x4(a[mt], &X4[(a_row0 + mt * 16) * 8 + ((2 * ks + (lj >> 1)) ^ lr)]);
#pragma unroll
                for (int np = 0; np < NT / 2; np++) {
                    uint32_t b[4];
                    fa3_ldsm_x4(b, &W4[(b_row0 + np * 16) * 8 + ((2 * ks + (lj & 1)) ^ lr)]);
#pragma unroll
                    for (int mt = 0; mt < MT; mt++) {
                        fa3_mma(acc[mt][2 * np],     a[mt], b[0], b[1]);
                        fa3_mma(acc[mt][2 * np + 1], a[mt], b[2], b[3]);
                    }
                }
            }
            __syncthreads();             /* all warps done with this slab before it is overwritten */
        }
    }

    /* ---- epilogue: C fragment -> y (rows g / g+8, columns 2*tg, 2*tg+1) ---- */
#pragma unroll
    for (int mt = 0; mt < MT; mt++) {
        const int s0 = tile_s0 + wsx * (BN / 2) + mt * 16 + g;
#pragma unroll
        for (int nt = 0; nt < NT; nt++) {
            const int o = tile_o0 + wox * (BM / 4) + nt * 8 + tg * 2;
            if (o < O) {
                if (s0 < S)     *(float2 *)(y + (size_t)s0 * ys + o)       = make_float2(acc[mt][nt][0], acc[mt][nt][1]);
                if (s0 + 8 < S) *(float2 *)(y + (size_t)(s0 + 8) * ys + o) = make_float2(acc[mt][nt][2], acc[mt][nt][3]);
            }
        }
    }
}

#else  /* !FA3_ENABLED: host pass / pre-sm_80 device pass: empty stub so the launcher links */
template <int FMT, int BM, int BN>
__global__ void picolm_gpu_gemm_f16_kernel(float *__restrict__, const float *__restrict__,
                                           const uint8_t *__restrict__,
                                           int, int, int, size_t, int, int) {}
#endif /* FA3_ENABLED */

#endif /* BACKEND_GPU_GEMM_F16_CUH */
