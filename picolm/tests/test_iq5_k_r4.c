/* IQ5_K_R4 (GGUF type 340) correctness test.
 * Builds R4 blocks by quantizing 4 plain rows and repacking them with the
 * scalar repack from ik_llama.cpp (repack_iq5_k), then checks:
 *  1. dequantize_row_iq5_k_r4_single vs plain dequantize_row_iq5_k
 *  2. vec_dot_iq5_k_r4_q8_k_batch4 (AVX2) vs dequant+F32 reference
 *  3. sgemm_iq5_k_r4_q8_k_best vs dequant+F32 reference
 * Run: ./test_iq5_k_r4 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "quant.h"

static unsigned rng_state = 12345;
static float rndf(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return ((rng_state >> 8) & 0xffffff) / 16777216.0f - 0.5f;
}
static double rel_err(double a, double b) {
    double d = fabs(a - b), s = fabs(b);
    return s > 1e-12 ? d / s : d;
}
extern void fp16_table_init(void);

/* Scalar repack of 4 plain IQ5_K rows into one R4 block, ported from
 * ik_llama.cpp repack_iq5_k(). */
static void convert_iq5_k(const block_iq5_k *x, uint8_t *L) {
    const uint8_t *qs = x->qs;
    const uint8_t *qh = x->qh;
    int shift = 0;
    for (int ib64 = 0; ib64 < QK_K / 64; ++ib64) {
        for (int j = 0; j < 16; ++j) {
            L[j +  0] = (qs[j +  0] & 0xf) | (((qh[j +  0] >> shift) & 1) << 4);
            L[j + 16] = (qs[j + 16] & 0xf) | (((qh[j + 16] >> shift) & 1) << 4);
            L[j + 32] = (qs[j +  0] >>  4) | (((qh[j +  0] >> shift) & 2) << 3);
            L[j + 48] = (qs[j + 16] >>  4) | (((qh[j + 16] >> shift) & 2) << 3);
        }
        L += 64; qs += 32; shift += 2;
        if (shift == 8) { qh += 32; shift = 0; }
    }
}

static void repack_iq5_k_test(const block_iq5_k *x4, block_iq5_k_r4 *y, int nblock) {
    uint8_t L[QK_K];
    for (int ibl = 0; ibl < nblock; ++ibl) {
        memset(y[ibl].extra, 0, 8);
        memset(y[ibl].scales_l, 0, QK_K / 8);
        memset(y[ibl].scales_h, 0, QK_K / 16);
        for (int k = 0; k < 4; ++k) {
            y[ibl].d[k] = x4[k * nblock + ibl].d;
            uint16_t extra = x4[k * nblock + ibl].extra;
            convert_iq5_k(&x4[k * nblock + ibl], L);
            for (int ib = 0; ib < QK_K / 32; ++ib) {
                if (extra & 1) y[ibl].extra[k + 0] |= (1 << ib);
                if (extra & 2) y[ibl].extra[k + 4] |= (1 << ib);
                extra >>= 2;
                uint8_t sl1 = x4[k * nblock + ibl].scales_l[ib] & 0xf;
                uint8_t sl2 = x4[k * nblock + ibl].scales_l[ib] >> 4;
                uint8_t sh = x4[k * nblock + ibl].scales_h[ib / 2] >> (4 * (ib % 2));
                uint8_t sh1 = (sh >> 0) & 3, sh2 = (sh >> 2) & 3;
                int i = 8 * ib + k;
                y[ibl].scales_l[i % 32] |= (uint8_t)(sl1 << (4 * (i / 32)));
                y[ibl].scales_h[i % 16] |= (uint8_t)(sh1 << (2 * (i / 16)));
                i += 4;
                y[ibl].scales_l[i % 32] |= (uint8_t)(sl2 << (4 * (i / 32)));
                y[ibl].scales_h[i % 16] |= (uint8_t)(sh2 << (2 * (i / 16)));
                for (int j = 0; j < 4; ++j) {
                    y[ibl].qs[64 * ib + 4 * k + j +  0] = (uint8_t)((L[32 * ib + j +  0] & 0xf) | ((L[32 * ib + j +  8] & 0xf) << 4));
                    y[ibl].qs[64 * ib + 4 * k + j + 16] = (uint8_t)((L[32 * ib + j + 16] & 0xf) | ((L[32 * ib + j + 24] & 0xf) << 4));
                    y[ibl].qs[64 * ib + 4 * k + j + 32] = (uint8_t)((L[32 * ib + j +  4] & 0xf) | ((L[32 * ib + j + 12] & 0xf) << 4));
                    y[ibl].qs[64 * ib + 4 * k + j + 48] = (uint8_t)((L[32 * ib + j + 20] & 0xf) | ((L[32 * ib + j + 28] & 0xf) << 4));
                    y[ibl].qh[16 * ib + 4 * k + j] = (uint8_t)(((L[32 * ib + j +  0] >> 4) << 0) | ((L[32 * ib + j +  8] >> 4) << 1)
                                                            | ((L[32 * ib + j + 16] >> 4) << 2) | ((L[32 * ib + j + 24] >> 4) << 3)
                                                            | ((L[32 * ib + j +  4] >> 4) << 4) | ((L[32 * ib + j + 12] >> 4) << 5)
                                                            | ((L[32 * ib + j + 20] >> 4) << 6) | ((L[32 * ib + j + 28] >> 4) << 7));
                }
            }
        }
    }
}

int main(void) {
    fp16_table_init();
    int fails = 0;
    const int ns[] = {256, 512, 1024, 4096};
    for (int ni = 0; ni < 4; ni++) {
        int n = ns[ni], nb = n / QK_K;
        float *x = malloc((size_t)4 * n * sizeof(float));
        float *dq = malloc(n * sizeof(float));
        block_iq5_k *plain = malloc((size_t)4 * nb * sizeof(block_iq5_k));
        block_iq5_k_r4 *r4 = malloc((size_t)nb * sizeof(block_iq5_k_r4));
        float *a = malloc(n * sizeof(float));
        block_q8_K *qa = malloc((size_t)nb * sizeof(block_q8_K));
        for (int i = 0; i < 4 * n; i++) x[i] = rndf() * 2.0f;
        for (int r = 0; r < 4; r++) quantize_row_iq5_k(x + (size_t)r * n, plain + (size_t)r * nb, n);
        repack_iq5_k_test(plain, r4, nb);
        /* 1. dequant single vs plain dequant */
        double maxre = 0;
        for (int r = 0; r < 4; r++) {
            dequantize_row_iq5_k_r4_single(r4, dq, n, r);
            float *ref = malloc(n * sizeof(float));
            dequantize_row_iq5_k(plain + (size_t)r * nb, ref, n);
            for (int i = 0; i < n; i++) { double e = rel_err(dq[i], ref[i]); if (e > maxre) maxre = e; }
            free(ref);
        }
        printf("n=%4d dequant_r4 max rel err %.2e\n", n, maxre);
        if (maxre > 1e-6) { printf("  FAIL: dequant mismatch\n"); fails++; }
        /* 2. batch4 vec_dot vs dequant+F32 reference */
        for (int i = 0; i < n; i++) a[i] = rndf() * 1.5f;
        quantize_row_q8_K(a, qa, n);
        float got[4];
        vec_dot_iq5_k_r4_q8_k_batch4(r4, qa, n, got);
        for (int r = 0; r < 4; r++) {
            dequantize_row_iq5_k_r4_single(r4, dq, n, r);
            float ref = 0;
            for (int i = 0; i < n; i++) ref += dq[i] * qa[i / QK_K].qs[i % QK_K] * qa[i / QK_K].d;
            double e = rel_err(got[r], ref);
            printf("n=%4d row %d vec_dot got %.6f ref %.6f rel %.2e\n", n, r, got[r], ref, e);
            if (e > 1e-4) { printf("  FAIL: vec_dot mismatch\n"); fails++; }
        }
        /* 3. sgemm_best vs reference, 8 rows x 3 cols */
        int nrows = 8, ncols = 3;
        block_iq5_k_r4 *W = malloc((size_t)(nrows / 4) * nb * sizeof(block_iq5_k_r4));
        block_q8_K *A = malloc((size_t)ncols * nb * sizeof(block_q8_K));
        float *out = malloc((size_t)ncols * nrows * sizeof(float));
        for (int g = 0; g < nrows / 4; g++) {
            for (int r = 0; r < 4; r++) {
                for (int i = 0; i < n; i++) x[i] = rndf() * 2.0f;
                quantize_row_iq5_k(x, plain, n);
                /* repack this group of 4 into W[g] */
                block_iq5_k *pg = malloc((size_t)4 * nb * sizeof(block_iq5_k));
                for (int rr = 0; rr < 4; rr++) {
                    for (int i = 0; i < n; i++) x[i] = rndf() * 2.0f;
                    quantize_row_iq5_k(x, pg + (size_t)rr * nb, n);
                }
                repack_iq5_k_test(pg, W + (size_t)g * nb, nb);
                free(pg);
                break;
            }
        }
        for (int c = 0; c < ncols; c++) {
            for (int i = 0; i < n; i++) a[i] = rndf() * 1.5f;
            quantize_row_q8_K(a, A + (size_t)c * nb, n);
        }
        int rc = sgemm_iq5_k_r4_q8_k_best(nrows, ncols, n, W, A, out, nrows, 0, 1);
        if (rc != nrows) { printf("n=%4d FAIL: sgemm returned %d\n", n, rc); fails++; }
        else {
            double mre = 0;
            for (int r = 0; r < nrows; r++) {
                dequantize_row_iq5_k_r4_single(W + (size_t)(r / 4) * nb, dq, n, r % 4);
                for (int c = 0; c < ncols; c++) {
                    float ref = 0;
                    for (int i = 0; i < n; i++) ref += dq[i] * A[(size_t)c * nb + i / QK_K].qs[i % QK_K] * A[(size_t)c * nb + i / QK_K].d;
                    double e = rel_err(out[(size_t)c * nrows + r], ref);
                    if (e > mre) mre = e;
                }
            }
            printf("n=%4d sgemm max rel err %.2e\n", n, mre);
            if (mre > 1e-4) { printf("  FAIL: sgemm mismatch\n"); fails++; }
        }
        free(x); free(dq); free(plain); free(r4); free(a); free(qa); free(W); free(A); free(out);
    }
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}