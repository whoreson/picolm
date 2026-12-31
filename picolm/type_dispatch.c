/*
 * type_dispatch.c - Unified type descriptor table population.
 *
 * One entry per GGUF quantization type. The table is indexed by type ID
 * (sparse, up to GGUF_TYPE_COUNT=400).
 *
 * Wrapper functions normalize the diverse vec_dot signatures in quant.c
 * to the uniform type_gemv_fn signature: (w, a, n, out, nrows).
 *
 * IMPORTANT -- fn_gemm guards and cross-target linking
 * ----------------------------------------------------
 * Several sources listed in SGEMM_SRCS are NEON-only and compile to NOTHING on
 * x86 (they wrap their whole body in #if defined(__ARM_NEON)):
 *
 *     sgemm_k_q8k_neon_fast.c   sgemm_q2_k_r4_neon.c
 *     sgemm_q0_neon_fast.c      sgemm_iq4nl_neon_fast.c
 *     sgemm_k_q8k_neon.c        sgemm_q2_k_neon.c
 *
 * So any fn_gemm that points at a symbol from those files MUST be guarded by
 * #if defined(__ARM_NEON), not by a combined ARM-or-AVX condition. Getting this
 * wrong is not a compile error -- it is an undefined reference at link time on
 * x86 only, which is exactly how the AVX CI broke once (Q4_K pointed at
 * sgemm_q4_k_q8_k_neon_fast under `__ARM_NEON || (__AVX2__ && __F16C__)`).
 *
 * On x86 the K-quants have their own GEMMs (_best, via sgemm_iq6_k.c), and
 * Q4_K additionally has a dedicated branch in matmul_batch() that calls
 * picolm_sgemm_d_q4k(). Q4_K therefore keeps fn_gemm = NULL off ARM.
 *
 * To check after editing: preprocess this file as x86 and look for _neon
 * symbols in fn_gemm initialisers:
 *
 *   clang --target=x86_64-linux-gnu -E -std=c11 -D_GNU_SOURCE -I. \
 *         -mavx2 -mf16c -DPICOLM_AVX2 -c type_dispatch.c \
 *     | grep -oE 'fn_gemm = [a-z0-9_]+' | grep neon    # must print nothing
 */
#include "type_dispatch.h"
#include "sgemm.h"
#include <stddef.h>
#include <stdlib.h>
#include <string.h>

/* sgemm_iq4_xs.c */
extern int sgemm_iq4_xs_q8k_best(int nrows, int ncols, int k, const void *w, const void *a,
                                  float *out, size_t bs, int ith, int nth);

/* ---- GEMV wrappers for float-returning vec_dot functions ---- */

/* Q8_0 with FP32 deltas: qx_d is appended after the Q8_0 blocks.
 * The activation pointer a points to block_q8_0 array, deltas follow at
 * offset (n/32)*sizeof(block_q8_0). */
static void gemv_q8_0_deltas(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows; /* always 1 for plain Q8_0 */
    int nb = n / 32;
    const float *qx_d = (const float *)((const char *)a + (size_t)nb * sizeof(block_q8_0));
    *out = vec_dot_q8_0_q8_0_deltas(a, qx_d, w, n);
}

static void gemv_q4_0(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q4_0_q8_0(w, a, n);
}

static void gemv_iq4_nl(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_iq4_nl_q8_0(w, a, n);
}

static void gemv_q4_1(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q4_1_q8_0(w, a, n);
}

static void gemv_q5_1(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q5_1_q8_0(w, a, n);
}

/* Q5_0: takes Q8_0 activations like every other fn_gemv. Portable scalar, so a
 * DOS / no-SIMD build can read Q5_0 tensors. */
static void gemv_q5_0(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q5_0_q8_0(w, a, n);
}

static void gemv_q4_K(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q4_K_q8_K(w, a, n);
}

static void gemv_q5_K(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q5_K_q8_K(w, a, n);
}

static void gemv_q6_K(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q6_K_q8_K(w, a, n);
}

static void gemv_q3_K(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q3_K_q8_K(w, a, n);
}

static void gemv_q2_K(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q2_K_q8_K(w, a, n);
}

static void gemv_q1_0(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q1_0_q8_0(w, a, n);
}

static void gemv_q2_0(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q2_0_q8_0(w, a, n);
}

static void gemv_q6_0(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_q6_0_q8_0(w, a, n);
}

static void gemv_mxfp4(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_mxfp4_q8_0(w, a, n);
}

static void gemv_iq2_k(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_iq2_k_q8_k(w, a, n);
}

static void gemv_iq3_k(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_iq3_k_q8_k(w, a, n);
}

static void gemv_iq4_k(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_iq4_k_q8_k(w, a, n);
}

static void gemv_iq6_k(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_iq6_k_q8_k(w, a, n);
}

static void gemv_iq5_k(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_iq5_k_q8_k(w, a, n);
}

static void gemv_iq4_xs(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_iq4_xs_q8_k(w, a, n);
}

/* ---- R4 wrappers: batch4 functions have matching signature ---- */

/* R4 batch4 functions already have (vx, vy, n, out) writing 4 floats.
 * We need to add the nrows parameter. */

static void gemv_iq2_k_r4(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    vec_dot_iq2_k_r4_q8_k_batch4(w, a, n, out);
}

static void gemv_iq3_k_r4(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    vec_dot_iq3_k_r4_q8_k_batch4(w, a, n, out);
}

static void gemv_iq4_k_r4(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    vec_dot_iq4_k_r4_q8_k_batch4(w, a, n, out);
}

static void gemv_iq5_k_r4(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    vec_dot_iq5_k_r4_q8_k_batch4(w, a, n, out);
}

static void gemv_iq4_nl_r4(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    vec_dot_iq4_nl_r4_q8_0_batch4(w, a, n, out);
}

/* Q2_K_R4: 4 rows per block; fill out[0..3] with the four rows' dots. */
/* Q2_K_R4 single-column GEMV.
 *
 * The scalar dequantise-then-dot body that used to live here is what made
 * Fimbulvetr-Q2_K_R4 prefill take 186-250 s: it is called once per (4-row
 * block, activation column) and ran a float dequantise plus a scalar FMA loop
 * each time. The NEON GEMM in sgemm_q2_k_r4_neon.c handles n=1 directly and
 * measured 12.2 GFLOPS against 3.3 here, so delegate to it and keep the scalar
 * body only as a fallback for builds without it.
 */
static void gemv_q2_k_r4(const void *w, const void *a, int n, float *out, int nrows) {
#if defined(__ARM_NEON)
    if (nrows == 4 && (n % QK_K) == 0 &&
        sgemm_q2_k_r4_q8_k_neon_fast(4, 1, n, w, a, out, 4, 0, 1)) {
        return;
    }
#endif
    (void)nrows;
    const block_q8_K *y = (const block_q8_K *)a;
    const int nb = n / QK_K;
    /* n is the full row length, which can be far larger than any fixed stack
     * buffer (n_ffn is 14336 in these models), so size the scratch exactly. */
    float stackbuf[1024];
    float *tmp = (n <= 1024) ? stackbuf : (float *)malloc((size_t)n * sizeof(float));
    if (!tmp) { for (int r = 0; r < 4; r++) out[r] = 0.0f; return; }
    for (int r = 0; r < 4; r++) {
        dequantize_row_q2_k_r4_single((const block_q2_k_r4 *)w, tmp, n, r);
        float acc = 0.0f;
        for (int ib = 0; ib < nb; ib++) {
            float b = 0.0f;
            for (int i = 0; i < QK_K; i++)
                b += tmp[ib * QK_K + i] * (float)y[ib].qs[i];
            acc += b * y[ib].d;   /* activation delta is per Q8_K block */
        }
        out[r] = acc;
    }
    if (tmp != stackbuf) free(tmp);
}

/* IQ3_XXS: single row per block. */
static void gemv_iq3_xxs(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    *out = vec_dot_iq3_xxs_q8_k(w, a, n);
}

/* Standard GGUF IQ grid quants (ids 16/17/19/21/22/29). Dequantise-then-dot
 * against Q8_K: exact, and slow (no fused MAC, 256-float staging buffer per
 * block). Correctness reference first; a fused/tiled GEMM is a separate
 * measurable change. */
static void gemv_iq2_xxs(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows; *out = vec_dot_iq2_xxs_q8_k(w, a, n);
}
static void gemv_iq2_xs(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows; *out = vec_dot_iq2_xs_q8_k(w, a, n);
}
static void gemv_iq1_s(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows; *out = vec_dot_iq1_s_q8_k(w, a, n);
}
static void gemv_iq3_s(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows; *out = vec_dot_iq3_s_q8_k(w, a, n);
}
static void gemv_iq2_s(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows; *out = vec_dot_iq2_s_q8_k(w, a, n);
}
static void gemv_iq1_m(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows; *out = vec_dot_iq1_m_q8_k(w, a, n);
}

static void gemv_q4_k_r4(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    vec_dot_q4_k_r4_q8_k_batch4(w, a, n, out);
}

static void gemv_q6_k_r4(const void *w, const void *a, int n, float *out, int nrows) {
    (void)nrows;
    vec_dot_q6_K_R4_q8_K(w, a, n, out);
}

/* Q5_K_R4: 4 rows per block group. No fused GEMM yet, so decode the row and dot. */
static void gemv_q5_k_r4(const void *w, const void *a, int n, float *out, int nrows) {
    const block_q8_K *y = (const block_q8_K *)a;
    const int nb = n / QK_K;
    /* Byte stride: consecutive interleaved groups are sizeof(block) apart,
     * which already covers all 4 rows. `blocks + i` would step 4x too far. */
    const size_t block_stride = sizeof(block_q5_k_r4);
    const char *wp = (const char *)w;
    const int nr = (nrows > 0 && nrows < 4) ? nrows : 4;
    float wbuf[QK_K];
    for (int r = 0; r < nr; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < nb; ++i) {
            dequantize_row_q5_k_r4_single((const block_q5_k_r4 *)(wp + (size_t)i * block_stride),
                                          wbuf, QK_K, r);
            float s = 0.0f;
            for (int j = 0; j < QK_K; ++j) s += wbuf[j] * (float)y[i].qs[j];
            acc += s * y[i].d;
        }
        out[r] = acc;
    }
}

/* ---- Row-interleaved types without a fused GEMM -------------------------
 *
 * Q5_K_R4 / IQ3_XXS_R4 / IQ4_XS_R8 have a correct per-row GEMV but no tiled
 * GEMM. Their fn_gemm used to be NULL, which pushed every batched matmul to
 * matmul_batch()'s generic "threaded_worker" path and every fused gate+up pair
 * to dual_fallback (two barrier dispatches, activations quantised twice).
 *
 * These wrappers give them a table GEMM that is simply the verified GEMV run
 * per (row, column) over this thread's share. That is not a fast kernel -- a
 * real tiled one is the obvious next step -- but it is exact, it removes the
 * fallback warnings, and it lets the fused dual path (and any future caller of
 * fn_gemm) work. The work unit is (row-group, column) so a thread always takes
 * whole 4-row groups, which is what the GEMV decodes at once.
 */
typedef void (*r4_gemv_fn)(const void *w, const void *a, int n, float *out, int nrows);

static int r4_gemm_generic(r4_gemv_fn gemv, int rpb, size_t block_bytes,
                           int nrows, int ncols, int k, const void *w, const void *a,
                           float *out, size_t bs, int ith, int nth) {
    if (nrows < 1 || ncols < 1 || k <= 0 || (k % QK_K) != 0 || nth < 1) return 0;
    const int nb = k / QK_K;
    const size_t wrow = (size_t)nb * block_bytes;       /* bytes per logical row */
    const size_t arow = (size_t)nb * sizeof(block_q8_K);
    const int groups = (nrows + rpb - 1) / rpb;
    const int gpt = (groups + nth - 1) / nth;
    const int g0 = ith * gpt;
    int g1 = (ith + 1) * gpt; if (g1 > groups) g1 = groups;
    if (g0 >= g1) return nrows;                         /* valid empty share */
    for (int g = g0; g < g1; ++g) {
        const int row0 = g * rpb;
        const int nr = (row0 + rpb <= nrows) ? rpb : (nrows - row0);
        const void *wg = (const char *)w + (size_t)g * wrow * rpb;
        for (int c = 0; c < ncols; ++c) {
            float res[8];
            /* Ask for exactly nr rows: the GEMVs honour nrows, so a tail group
             * (nrows not a multiple of rpb) does not write past its lane. */
            gemv(wg, (const char *)a + (size_t)c * arow, k, res, nr);
            for (int r = 0; r < nr; ++r)
                out[(size_t)c * bs + row0 + r] = res[r];
        }
    }
    return nrows;
}

static int gemm_q5_k_r4(int m, int n, int k, const void *w, const void *a,
                        float *out, size_t bs, int ith, int nth) {
    return r4_gemm_generic(gemv_q5_k_r4, 4, sizeof(block_q5_k_r4) / 4, m, n, k, w, a, out, bs, ith, nth);
}
static int gemm_iq3_xxs_r4(int m, int n, int k, const void *w, const void *a,
                           float *out, size_t bs, int ith, int nth) {
    return r4_gemm_generic(vec_dot_iq3_xxs_r4_q8_k, 4, sizeof(block_iq3_xxs_r4) / 4, m, n, k, w, a, out, bs, ith, nth);
}
static int gemm_iq4_xs_r8(int m, int n, int k, const void *w, const void *a,
                          float *out, size_t bs, int ith, int nth) {
    return r4_gemm_generic(vec_dot_iq4_xs_r8_q8_k, 8, sizeof(block_iq4_xs_r8) / 8, m, n, k, w, a, out, bs, ith, nth);
}

/* ---- R8 wrappers: already have matching (vx, wy, n, out, nrows) signature ---- */
/* vec_dot_q4_0_r8_q8_2_avx2, vec_dot_q8_k_r8_q8_k_avx2, vec_dot_q4_0x8_q8_0_avx2
 * all match type_gemv_fn directly. */

/* ---- Q4_0_4_4 / Q4_0_4_8 wrappers (4 rows, (vx, wy, n, out, nrows)) ---- */
/* vec_dot_q4_0x4_q8_0 and vec_dot_q4_0x4_4x8_q8_0 already match type_gemv_fn. */

/* ---- Q4I_0_8_8 ---- */
/* vec_dot_q4i_0x8_q8_0 has (vx, wy, n, out, nrows) signature. */

/* ---- F32/F16: no GEMV (use generic vec_dot fallback) ---- */

/* ---- The table ---- */

#ifndef _MSC_VER
#define PICOLM_ALIGNED8 __attribute__((aligned(8)))
#else
#define PICOLM_ALIGNED8 __declspec(align(8))
#endif

PICOLM_ALIGNED8 const type_info_t type_info_table[] = {
    /* Q8_0: plain, Q8_0 activations with FP32 deltas */
    [GGUF_TYPE_Q8_0] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 1,
        .fn_gemv = gemv_q8_0_deltas,
        /* Row-sliced table GEMM (see sgemm_iq6_k.c's adapter block) so the MoE
         * multi-job engine can batch Q8_0 experts. picolm_sgemm_d remains the
         * path matmul_batch takes for a single job. */
        .fn_gemm = sgemm_q8_0_q8_0_table,
        .has_qgemm_d = 1,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 1,
    },
    /* Q4_0: plain, Q8_0 activations */
    [GGUF_TYPE_Q4_0] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 1,
        .fn_gemv = gemv_q4_0,
        .fn_gemm = sgemm_q4_0_q8_0_table,   /* see Q8_0 above */
        .has_qgemm_d = 1,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 1,
    },
    /* Q4_1: plain, Q8_0 activations. Was MISSING from this table entirely,
     * so it fell through to vec_dot() with a quantized buffer. */
    [GGUF_TYPE_Q4_1] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 1,
        .fn_gemv = gemv_q4_1,
        .fn_gemm = NULL,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* IQ4_NL: plain, Q8_0 activations. Uses threaded_worker with fn_gemv. */
    [GGUF_TYPE_IQ4_NL] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 1,
        .fn_gemv = gemv_iq4_nl,
        .fn_gemm = sgemm_iq4_nl_q8_0_table,   /* see Q8_0's entry */
        .has_qgemm_d = 1,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* Q5_1: plain, Q8_0 activations */
    [GGUF_TYPE_Q5_1] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 1,
        .fn_gemv = gemv_q5_1,
        .fn_gemm = NULL,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* Q1_0: plain, Q8_0 activations */
    [GGUF_TYPE_Q1_0] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 1,
        .fn_gemv = gemv_q1_0,
        .fn_gemm = NULL,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 1,
    },
    /* Q2_0: plain, Q8_0 activations */
    [GGUF_TYPE_Q2_0] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 1,
        .fn_gemv = gemv_q2_0,
        .fn_gemm = NULL,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 1,
    },
    /* Q6_0: plain, Q8_0 activations */
    [GGUF_TYPE_Q6_0] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 1,
        .fn_gemv = gemv_q6_0,
        .fn_gemm = NULL,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* MXFP4 (GGUF type 39): plain, Q8_0 activations. E8M0 byte scale + E2M1
     * LUT nibbles, 17 bytes per 32 values. Same family as Q4_0/IQ4_NL. */
    [GGUF_TYPE_MXFP4] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 1,
        .fn_gemv = gemv_mxfp4,
        /* Table GEMM: sgemm_mxfp4_q8_0_table -> picolm_sgemm_d (AVX2/F16C
         * QGEMM tiles with an E8M0 delta loader). has_qgemm_d stays 0 so the
         * picolm_sgemm_d fast-path gates (which assume a NEON kernel and a
         * different delta layout) do not fire on builds without one; the
         * GEMM_table path handles it, and on builds where picolm_sgemm_d
         * cannot run MXFP4 the table call site is compiled out anyway. */
        .fn_gemm = sgemm_mxfp4_q8_0_table,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* Q4_K: plain, Q8_K activations. GEMM uses picolm_sgemm_d_q4k via the
     * sgemm_q4_k_q8_k_best_neon adapter (same Q8_K ABI as the table GEMMs).
     * Leaving fn_gemm NULL made matmul_dual_batch() reject Q4_K from the fused
     * path, so every Q2_K gate + Q4_K up pair fell back to two matmul_batch()
     * calls. */
    [GGUF_TYPE_Q4_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_q4_K,
#if defined(__ARM_NEON)
        /* sgemm_k_q8k_neon_fast.c is NEON-only, so this symbol exists only on
         * ARM. Referencing it under an AVX guard is a link error -- it broke the
         * x86 CI once. */
        .fn_gemm = sgemm_q4_k_q8_k_neon_fast,
#else
        /* Non-NEON: the row-sliced adapter wraps picolm_sgemm_d_q4k(), which
         * covers AVX2 / AVX1 / scalar. Before this the entry was NULL, so Q4_K
         * MoE experts could not use the multi-job engine at all. */
        .fn_gemm = sgemm_q4_k_q8_k_table,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* Q5_K: plain, Q8_K activations */
    [GGUF_TYPE_Q5_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_q5_K,
#if defined(__AVX2__)
        .fn_gemm = sgemm_q5_k_q8_k_best,   /* decode-once R8 GEMM (VNNI/AVX2) for big shapes, per-column dot otherwise */
#elif defined(__ARM_NEON) && (defined(__ARM_FEATURE_DOTPROD) || !defined(__ARM_FEATURE_MATMUL_INT8))
        .fn_gemm = sgemm_q5_k_q8_k_neon_fast, /* 8x16 NEON/DOTPROD, no per-sub-block hsums */
#else
        .fn_gemm = NULL,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 1,
    },
    /* Q6_K: plain, Q8_K activations */
    [GGUF_TYPE_Q6_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_q6_K,
#if defined(__AVX2__)
        .fn_gemm = sgemm_q6_k_q8_k_best,   /* decode-once R8 GEMM (VNNI/AVX2) for big shapes, per-column dot otherwise */
#elif defined(__ARM_NEON)
        .fn_gemm = sgemm_q6_k_q8_k_neon_fast, /* 8x16 NEON/DOTPROD/I8MM, no per-sub-block hsums */
#else
        .fn_gemm = NULL,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 1,
    },
    /* Q3_K: plain, Q8_K activations */
    [GGUF_TYPE_Q3_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_q3_K,
#if defined(__AVX2__)
        .fn_gemm = sgemm_q3_k_q8_k_best,   /* decode-once R8 GEMM (VNNI/AVX2) for big shapes, per-column dot otherwise */
#elif defined(__ARM_NEON)
        .fn_gemm = sgemm_q3_k_q8_k_neon_fast, /* 8x16 NEON/DOTPROD/I8MM, no per-sub-block hsums */
#else
        .fn_gemm = NULL,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 1,
    },
    /* Q2_K: plain, Q8_K activations */
    [GGUF_TYPE_Q2_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_q2_K,
#if defined(__AVX2__)
        .fn_gemm = sgemm_q2_k_q8_k_best,   /* decode-once R8 GEMM (VNNI/AVX2) for big shapes, per-column dot otherwise */
#elif defined(__ARM_NEON)
        .fn_gemm = sgemm_q2_k_q8_k_neon_fast, /* 8x4 NEON/DOTPROD/I8MM, no per-sub-block hsums */
#else
        .fn_gemm = NULL,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 1,
    },
    /* IQ4_XS: plain, Q8_K activations */
    [GGUF_TYPE_IQ4_XS] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_iq4_xs,
        .fn_gemm = sgemm_iq4_xs_q8k_best,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* IQ2_K: plain, Q8_K activations */
    [GGUF_TYPE_IQ2_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_iq2_k,
        .fn_gemm = sgemm_iq2_k_q8_k_best,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* IQ3_K: plain, Q8_K activations */
    [GGUF_TYPE_IQ3_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_iq3_k,
        .fn_gemm = sgemm_iq3_k_q8_k_best,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* IQ4_K: plain, Q8_K activations */
    [GGUF_TYPE_IQ4_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_iq4_k,
        .fn_gemm = sgemm_iq4_k_q8_k_best,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* IQ5_K: plain, Q8_K activations */
    [GGUF_TYPE_IQ5_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_iq5_k,
        .fn_gemm = sgemm_iq5_k_q8_k_best,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* IQ6_K: plain, Q8_K activations */
    [GGUF_TYPE_IQ6_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_iq6_k,
        .fn_gemm = sgemm_iq6_k_q8_k_best,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* ---- R4 interleaved types ---- */
    [GGUF_TYPE_IQ2_K_R4] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 4,
        .fn_gemv = gemv_iq2_k_r4,
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        /* NULL: the ARM iq2_k_r4_q8_k GEMM kernels disagree with their own
         * dequantizer (verified at batch=6, error ~1e3), so fall back to the
         * verified per-row fn_gemv path. Restore when they are fixed. */
        .fn_gemm = NULL,
#else
        .fn_gemm = sgemm_iq2_k_r4_q8_k_best,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = (type_dequant_single_fn)dequantize_row_iq2_k_r4_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_IQ3_K_R4] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 4,
        .fn_gemv = gemv_iq3_k_r4,
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        /* NULL: the ARM iq3_k_r4_q8_k GEMM kernels disagree with their own
         * dequantizer (verified at batch=6, error ~1e3), so fall back to the
         * verified per-row fn_gemv path. Restore when they are fixed. */
        .fn_gemm = NULL,
#else
        .fn_gemm = sgemm_iq3_k_r4_q8_k_best,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = (type_dequant_single_fn)dequantize_row_iq3_k_r4_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_IQ4_K_R4] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 4,
        .fn_gemv = gemv_iq4_k_r4,
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        /* NULL: the ARM iq4_k_r4_q8_k GEMM kernels disagree with their own
         * dequantizer (verified at batch=6, error ~1e3), so fall back to the
         * verified per-row fn_gemv path. Restore when they are fixed. */
        .fn_gemm = NULL,
#else
        .fn_gemm = sgemm_iq4_k_r4_q8_k_best,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = (type_dequant_single_fn)dequantize_row_iq4_k_r4_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_IQ5_K_R4] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 4,
        .fn_gemv = gemv_iq5_k_r4,
#if defined(__AVX2__)
        .fn_gemm = sgemm_iq5_k_r4_q8_k_best,
#else
        /* No ARM GEMM yet: scalar dequant GEMV path only. */
        .fn_gemm = NULL,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = (type_dequant_single_fn)dequantize_row_iq5_k_r4_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_IQ4_NL_R4] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 4,
        .fn_gemv = gemv_iq4_nl_r4,
        .fn_gemm = sgemm_iq4_nl_r4_q8_0_best,
        .has_qgemm_d = 0,
        .fn_dequant_single = (type_dequant_single_fn)dequantize_row_iq4_nl_r4_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_Q5_K_R4] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 4,
        .fn_gemv = gemv_q5_k_r4,
        .fn_gemm = gemm_q5_k_r4,  /* per-row GEMV over this thread's share (exact, no tiled kernel yet) */
        .has_qgemm_d = 0,
        .fn_dequant_single = (type_dequant_single_fn)dequantize_row_q5_k_r4_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_Q4_K_R4] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 4,
        .fn_gemv = gemv_q4_k_r4,
#if defined(__ARM_NEON) || defined(__ARM_NEON__)
        /* NULL: the ARM q4_k_r4_q8_k GEMM kernels disagree with their own
         * dequantizer (verified at batch=6, error ~1e3), so fall back to the
         * verified per-row fn_gemv path. Restore when they are fixed. */
        .fn_gemm = NULL,
#else
        .fn_gemm = sgemm_q4_k_r4_q8_k_best,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = (type_dequant_single_fn)dequantize_row_q4_k_r4_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* Q2_K_R4: 4-row interleaved Q2_K (GGUF type 210). No batched NEON GEMM yet;
     * fn_gemm is left NULL so prefill uses the per-row GEMV path. */
    [GGUF_TYPE_Q2_K_R4] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 4,
        .fn_gemv = gemv_q2_k_r4,
#if defined(__ARM_NEON)
        .fn_gemm = sgemm_q2_k_r4_q8_k_neon_fast, /* 4x8 NEON/DOTPROD, one decode per 4 rows */
#else
        .fn_gemm = NULL,
#endif
        .has_qgemm_d = 0,
        .fn_dequant_single = (type_dequant_single_fn)dequantize_row_q2_k_r4_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* IQ3_XXS: single-row 3-bit grid quant (ggml type 18).
     * GEMV: SIMD grid kernel (AVX2/AVX/NEON) - q2 = iq3xxs_grid[idx] as u8,
     *       signs applied to the Q8_K activations, exact integer dot.
     * GEMM: decode-once R8 into the iq6t int8 scratch (VNNI / AVX2), the same
     *       engine Q6_K / IQ4_XS / IQ3_K use, else the GEMV per column. */
    [GGUF_TYPE_IQ3_XXS] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = gemv_iq3_xxs,
        .fn_gemm = sgemm_iq3_xxs_q8_k_best,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 1,
    },
    /* Standard GGUF IQ grid quants: dequantise-then-dot GEMV vs Q8_K.
     * fn_gemm is NULL, so batched matmul takes the row-parallel GEMV path
     * (correct at any batch, no fast kernel yet). fn_dequant_single is NULL
     * because the dequantize_row_iq*() entry points take the block size from
     * the type table (quant_size), not from a per-row helper. */
    [GGUF_TYPE_IQ2_XXS] = {
        .act_fmt = ACT_FMT_Q8_K, .rows_per_block = 1, .fn_gemv = gemv_iq2_xxs,
        /* Decode-once fused multi-column GEMM (sgemm_iq2_xxs_q8_k_best): shares
         * the IQ2_XXS grid/sign/scale decode across activation columns so the
         * MoE prefill streams the expert weights once per expert instead of
         * once per token. Bit-identical to the per-row GEMV. */
        .fn_gemm = sgemm_iq2_xxs_q8_k_best, .has_qgemm_d = 0, .fn_dequant_single = NULL,
        .needs_qx = 1, .use_repacked = 0, .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_IQ2_XS] = {
        .act_fmt = ACT_FMT_Q8_K, .rows_per_block = 1, .fn_gemv = gemv_iq2_xs,
        /* Decode-once fused multi-column GEMM (vec_dot_iq2_xs_q8_k_cols). It did
         * not exist, so fn_gemm was NULL and every IQ2_XS expert in a MoE
         * prefill ran the row-parallel GEMV: a full weight decode per (row,
         * token). DeepSeek-V4.1's routed experts are a mix of IQ1_S, IQ2_XXS,
         * IQ2_XS and IQ2_S, and IQ2_XS was the largest remaining prefill cost. */
        .fn_gemm = sgemm_iq2_xs_q8_k_best, .has_qgemm_d = 0, .fn_dequant_single = NULL,
        .needs_qx = 1, .use_repacked = 0, .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_IQ1_S] = {
        .act_fmt = ACT_FMT_Q8_K, .rows_per_block = 1, .fn_gemv = gemv_iq1_s,
        /* Fused multi-column GEMM (decode-once across <=4 activation columns);
         * bit-identical to the per-row GEMV, which it replaces for prefill. */
        .fn_gemm = sgemm_iq1_s_q8_k_best, .has_qgemm_d = 0, .fn_dequant_single = NULL,
        .needs_qx = 1, .use_repacked = 0, .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_IQ3_S] = {
        .act_fmt = ACT_FMT_Q8_K, .rows_per_block = 1, .fn_gemv = gemv_iq3_s,
        .fn_gemm = sgemm_iq3_s_q8_k_best, .has_qgemm_d = 0, .fn_dequant_single = NULL,
        .needs_qx = 1, .use_repacked = 0, .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_IQ2_S] = {
        .act_fmt = ACT_FMT_Q8_K, .rows_per_block = 1, .fn_gemv = gemv_iq2_s,
        /* Decode-once fused multi-column GEMM (sgemm_iq2_s_q8_k_best); the expert
         * prefill streams each expert's weights once per token block instead of
         * once per token. Bit-identical to the per-row GEMV. */
        .fn_gemm = sgemm_iq2_s_q8_k_best, .has_qgemm_d = 0, .fn_dequant_single = NULL,
        .needs_qx = 1, .use_repacked = 0, .has_dual_scalar_path = 0,
    },
    /* IQ1_M: 8 three-bit sub-scales per 256-value block, no fused MAC yet.
     * Dequantise-then-dot is exact; a VNNI/AVX2 vec_dot and a decode-once GEMM
     * are the obvious next steps (bench before optimising: at 1.6 bit/value
     * this is bandwidth territory, not compute). */
    [GGUF_TYPE_IQ1_M] = {
        .act_fmt = ACT_FMT_Q8_K, .rows_per_block = 1, .fn_gemv = gemv_iq1_m,
        /* Same fused GEMM as IQ1_S. Hoisting the IQ1_M scale unpack + the
         * per-8 delta masks out of the column loop is what makes this worth
         * having: they are much more expensive than the grid gather. */
        .fn_gemm = sgemm_iq1_m_q8_k_best, .has_qgemm_d = 0, .fn_dequant_single = NULL,
        .needs_qx = 1, .use_repacked = 0, .has_dual_scalar_path = 0,
    },
    /* IQ3_XXS_R4 / IQ4_XS_R8: row-interleaved variants of IQ3_XXS / IQ4_XS.
     * GEMV decodes the row and dots against Q8_K (one decode path, verified
     * against the F16 source). fn_gemm is the per-column GEMV in
     * type_dispatch.c (exact, no tiled kernel yet). */
    [GGUF_TYPE_IQ3_XXS_R4] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 4,
        .fn_gemv = vec_dot_iq3_xxs_r4_q8_k,
        .fn_gemm = gemm_iq3_xxs_r4,
        .has_qgemm_d = 0,
        .fn_dequant_single = (type_dequant_single_fn)dequantize_row_iq3_xxs_r4_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_IQ4_XS_R8] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 8,
        .fn_gemv = vec_dot_iq4_xs_r8_q8_k,
        .fn_gemm = gemm_iq4_xs_r8,
        .has_qgemm_d = 0,
        .fn_dequant_single = (type_dequant_single_fn)dequantize_row_iq4_xs_r8_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_Q6_K_R4] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 4,
        .fn_gemv = gemv_q6_k_r4,
        .fn_gemm = sgemm_q6_k_r4_q8_k_best,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL, /* no _single variant; use full-block dequant */
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* ---- R8 interleaved types ---- */
    [GGUF_TYPE_Q4_0_R8] = {
        .act_fmt = ACT_FMT_Q8_2,
        .rows_per_block = 8,
        .fn_gemv = vec_dot_q4_0_r8_q8_2_avx2,
        .fn_gemm = sgemm_q4_0_r8_q8_2_avx2,
        .has_qgemm_d = 0,
        .fn_dequant_single = dequantize_row_q4_0_r8_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_Q8_K_R8] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 8,
        .fn_gemv = vec_dot_q8_k_r8_q8_k_avx2,
        .fn_gemm = sgemm_q8_k_r8_q8_k_avx2,
        .has_qgemm_d = 0,
        .fn_dequant_single = dequantize_row_q8_k_r8_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* ---- Q4_0_4_4 / Q4_0_4_8: 4-row interleaved (DOTPROD/AVX2) ---- */
    [GGUF_TYPE_Q4_0_4_4] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 4,
        .fn_gemv = vec_dot_q4_0x4_q8_0,
        .fn_gemm = NULL,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL, /* handled in worker */
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_Q4_0_4_8] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 4,
        .fn_gemv = vec_dot_q4_0x4_4x8_q8_0,
        .fn_gemm = NULL,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL, /* handled in worker */
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* Q4_0_8_8: 8-row interleaved. GEMM uses special block_q8_0x4 activation format
     * (not block_q8_0), so it cannot use the unified quant_activations_ex() path.
     * Falls back to old matmul_batch for batched path. */
    [GGUF_TYPE_Q4_0_8_8] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 8,
        .fn_gemv = vec_dot_q4_0x8_q8_0_avx2,
        .fn_gemm = NULL, /* block_q8_0x4 activation, not unified */
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 1,
        .has_dual_scalar_path = 0,
    },
    /* Q4I_0_8_8: 8-row pre-dequantized int8. Same GEMM issue as Q4_0_8_8.
     * has_dual_scalar_path = 0: dual_q8_row_task calls vec_dot() directly
     * which aborts for interleaved types. The matmul_batch sgemm path handles
     * Q4I_0_8_8 in dual-batch scenarios; single-batch falls back to fn_gemv. */
    [GGUF_TYPE_Q4I_0_8_8] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 8,
        .fn_gemv = vec_dot_q4i_0x8_q8_0,
        .fn_gemm = NULL, /* block_q8_0x4 activation, not unified */
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* ---- F32/F16: no quantization, no GEMV wrapper (use generic fallback) ---- */
    [GGUF_TYPE_F32] = {
        .act_fmt = ACT_FMT_F32,
        .rows_per_block = 1,
        .fn_gemv = NULL, /* generic vec_dot */
        .fn_gemm = NULL, /* uses picolm_sgemm */
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 0,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_F16] = {
        .act_fmt = ACT_FMT_F32,
        .rows_per_block = 1,
        .fn_gemv = NULL, /* generic vec_dot */
        .fn_gemm = NULL, /* uses picolm_sgemm */
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 0,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    [GGUF_TYPE_BF16] = {
        .act_fmt = ACT_FMT_F32,
        .rows_per_block = 1,
        .fn_gemv = NULL,
        .fn_gemm = NULL,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 0,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* Q5_0: plain, Q8_0 activations (generic fallback in matmul, sgemm in batch) */
    [GGUF_TYPE_Q5_0] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 1,
        .fn_gemv = gemv_q5_0, /* portable Q5_0 x Q8_0 scalar dot */
        .fn_gemm = sgemm_q5_0_q8_0_table,   /* see Q8_0's entry */
        .has_qgemm_d = 1, /* picolm_sgemm_d supports Q5_0 */
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* Q8_K: plain, Q8_K activations (generic fallback in matmul) */
    [PICOLM_ACT_Q8_K] = {
        .act_fmt = ACT_FMT_Q8_K,
        .rows_per_block = 1,
        .fn_gemv = NULL, /* no dedicated GEMV wrapper in tensor.c */
        .fn_gemm = NULL,
        .has_qgemm_d = 0,
        .fn_dequant_single = NULL,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
    /* Q8_0_R8: batch GEMM goes through GEMM_table; fn_gemm picks the AVX-512 VNNI kernel when
     * compiled in (else AVX2). Decode uses the AVX2 GEMV. */
    [GGUF_TYPE_Q8_0_R8] = {
        .act_fmt = ACT_FMT_Q8_0,
        .rows_per_block = 8,
        .fn_gemv = vec_dot_q8_0_r8_q8_0_avx2,
        .fn_gemm = sgemm_q8_0_r8_q8_0_best,
        .has_qgemm_d = 0,
        .fn_dequant_single = dequantize_row_q8_0_r8_single,
        .needs_qx = 1,
        .use_repacked = 0,
        .has_dual_scalar_path = 0,
    },
};

/* ---- quant_activations implementation ---- */

/* Compute FP32 deltas from the quantized Q8_0 blocks (FP16 delta round-trip).
 * This matches the old matmul_batch behavior: dbuf[i] = fp16_to_fp32(blk[i].d)
 * The deltas are appended after the Q8_0 blocks in the buffer. */
static void compute_q8_0_deltas(const void *qblocks, int n, float *deltas) {
    int nb = n / 32;
    const block_q8_0 *blk = (const block_q8_0 *)qblocks;
    for (int bi = 0; bi < nb; bi++) {
        deltas[bi] = fp16_to_fp32(blk[bi].d);
    }
}

quant_buf_t quant_activations(gguf_type_t wtype, const float *x, int n_batch, int n,
                               void *scratch, size_t scratch_size) {
    /* Default: batched mode uses fp16 round-trip deltas */
    return quant_activations_ex(wtype, x, n_batch, n, scratch, scratch_size, 0);
}

/* TODO(activation-quant-precision): this is the dominant source of PicoLM's
 * remaining logit difference from ik_llama on Qwen3.6-27B, and it is *not a
 * bug* -- do not "fix" it by changing the rounding.
 *
 * Measured on Qwen3.6-27B-Q8_0_R8, 5-token prompt:
 *   - int8 round-trip of one activation vector: 9.06e-03 relative
 *   - the same measured against a scalar dequantise-and-dot of the SAME
 *     weights: 4.68e-03, versus the theoretical uniform-int8 floor of
 *     4.81e-03 for a 32-element block. So the quantiser is at the optimum.
 *   - projected into logits: 5.92e-03 relative rms error (max abs 0.078),
 *     about half of PicoLM's total ~1.17e-02 gap from ik at that position.
 *   - replacing int8 activations with exact f32 moves the end-to-end rmsdiff
 *     from 1.012e-02 to 9.10e-03, i.e. only ~10% of the gap.
 *
 * The scale stored in each block is an fp16 round-trip of amax/127 while the
 * quantiser divides by the *unrounded* amax (`id = 127/amax`, PicoLM) or by the
 * rounded value (`id = 1/d`, ik). Both were measured: 4.7705e-03 vs 4.7679e-03
 * mean error, so matching ik's exact convention is worth ~0.05% and is not the
 * difference. The residual gap is inherent to 8-bit activations.
 *
 * If this ever needs to be smaller, the answer is a richer activation format
 * (ik uses GGML_TYPE_Q8_2_X4 for Q8_0 weights: unsigned 8-bit + per-block
 * offset term, rather than signed Q8_0), not tuning this function. Benchmark
 * carefully: Q8_2 needs matching kernels and its extra `s` term costs an
 * FMA per block. */

/* ---- Batched activation quantization: rows are independent, so spread them over the pool. ----
 * This used to be a serial loop on the calling thread: for a 547-token prefill the Q8_K quantizer
 * alone cost ~40 ms per layer (IQ6_K weights) while 23 workers idled. tensor_parallel_for runs
 * serially when nested (inside a worker) or single-threaded, so this is safe from any caller. */
int tensor_get_n_threads(void);
void tensor_parallel_for(int count, void (*fn)(int idx, void *ctx), void *ctx);
#define QROWS_PAR_MIN 16

typedef struct { const float *x; int n; char *qbuf; size_t qstride; float *dbuf; int use_amax; } q8_0_rows_t;
static void q8_0_row_task(int b, void *p) {
    const q8_0_rows_t *c = (const q8_0_rows_t *)p;
    const float *xb = c->x + (size_t)b * c->n;
    block_q8_0 *dst = (block_q8_0 *)(c->qbuf + (size_t)b * c->qstride);
    quantize_row_q8_0(xb, dst, c->n);
    float *deltas = c->dbuf + (size_t)b * (c->n / 32);
    if (c->use_amax) {
        /* Decode path: compute from amax (matches old matmul() behavior) */
        int nb = c->n / 32;
        for (int bi = 0; bi < nb; bi++) {
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                float v = xb[bi * 32 + j];
                if (v < 0) v = -v;
                if (v > amax) amax = v;
            }
            deltas[bi] = amax / 127.0f;
        }
    } else {
        /* Batched path: use fp16 round-trip (matches old matmul_batch behavior) */
        compute_q8_0_deltas(dst, c->n, deltas);
    }
}
typedef struct { const float *x; int n; char *qbuf; size_t qstride; } q8_k_rows_t;
static void q8_k_row_task(int b, void *p) {
    const q8_k_rows_t *c = (const q8_k_rows_t *)p;
    quantize_row_q8_K(c->x + (size_t)b * c->n, c->qbuf + (size_t)b * c->qstride, c->n);
}
static void quant_rows(int n_batch, void (*task)(int, void *), void *ctx) {
    if (n_batch >= QROWS_PAR_MIN && tensor_get_n_threads() > 1) tensor_parallel_for(n_batch, task, ctx);
    else for (int b = 0; b < n_batch; b++) task(b, ctx);
}

quant_buf_t quant_activations_ex(gguf_type_t wtype, const float *x, int n_batch, int n,
                                  void *scratch, size_t scratch_size, int use_amax_deltas) {
    quant_buf_t qb = {0};
    const type_info_t *ti = typeinfo(wtype);
    if (!ti || !ti->needs_qx) {
        qb.fmt = ACT_FMT_F32;
        return qb;
    }

    qb.fmt = ti->act_fmt;
    qb.n_batch = n_batch;
    qb.n = n;

    switch (qb.fmt) {
    case ACT_FMT_Q8_0: {
        size_t blocks_size = (size_t)n_batch * (n / 32) * sizeof(block_q8_0);
        size_t deltas_size = (size_t)n_batch * (n / 32) * sizeof(float);
        size_t total = blocks_size + deltas_size;
        qb.qstride = (n / 32) * sizeof(block_q8_0);
        qb.total_stride = qb.qstride + (n / 32) * sizeof(float);

        if (scratch && total <= scratch_size) {
            qb.qbuf = scratch;
            qb.owned = 0;
        } else {
            qb.qbuf = malloc(total);
            qb.owned = 1;
        }
        if (!qb.qbuf) return qb;

        qb.dbuf = (float *)((char *)qb.qbuf + blocks_size);
        {
            q8_0_rows_t rc = { x, n, (char *)qb.qbuf, qb.qstride, qb.dbuf, use_amax_deltas };
            quant_rows(n_batch, q8_0_row_task, &rc);
        }
        break;
    }
    case ACT_FMT_Q8_K: {
        /* Q8_K: blocks only, no deltas */
        qb.qstride = (n / 256) * sizeof(block_q8_K);
        qb.total_stride = qb.qstride;
        size_t total = (size_t)n_batch * qb.qstride;

        if (scratch && total <= scratch_size) {
            qb.qbuf = scratch;
            qb.owned = 0;
        } else {
            qb.qbuf = malloc(total);
            qb.owned = 1;
        }
        if (!qb.qbuf) return qb;

        {
            q8_k_rows_t rc = { x, n, (char *)qb.qbuf, qb.qstride };
            quant_rows(n_batch, q8_k_row_task, &rc);
        }
        break;
    }
    case ACT_FMT_Q8_2: {
        /* Q8_2: blocks only (contains FP16 delta + int16 sum) */
        qb.qstride = (n / 32) * sizeof(block_q8_2);
        qb.total_stride = qb.qstride;
        size_t total = (size_t)n_batch * qb.qstride;

        if (scratch && total <= scratch_size) {
            qb.qbuf = scratch;
            qb.owned = 0;
        } else {
            qb.qbuf = malloc(total);
            qb.owned = 1;
        }
        if (!qb.qbuf) return qb;

        for (int b = 0; b < n_batch; b++) {
            const float *xb = x + (size_t)b * n;
            block_q8_2 *dst = (block_q8_2 *)((char *)qb.qbuf + (size_t)b * qb.qstride);
            quantize_row_q8_2(xb, dst, n);
        }
        break;
    }
    case ACT_FMT_F32:
    default:
        /* No quantization */
        qb.fmt = ACT_FMT_F32;
        break;
    }

    return qb;
}

void free_quant_buf(quant_buf_t *qb, void *scratch) {
    if (qb->qbuf && qb->owned && qb->qbuf != scratch) {
        free(qb->qbuf);
    }
    qb->qbuf = NULL;
    qb->dbuf = NULL;
    qb->owned = 0;
}
