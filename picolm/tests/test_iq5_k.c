/* IQ5_K (GGUF type 140) correctness test.
 * Quantizes random f32 rows -> IQ5_K, then checks:
 *  1. dequantize_row_iq5_k round-trip error vs the source.
 *  2. vec_dot_iq5_k_q8_k (scalar/AVX2/AVX-512 dispatch) vs dequant+F32 dot
 *     against Q8_K-quantized activations.
 *  3. sgemm_iq5_k_q8_k_best vs dequant+F32 reference.
 *  4. quantize_row_iq5_k -> dequantize error is finite and bounded.
 * Run: ./test_iq5_k  (built by `make test_iq5_k`) */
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

int main(void) {
    fp16_table_init();
    int fails = 0;
    const int ns[] = {256, 512, 1024, 4096};
    for (int ni = 0; ni < 4; ni++) {
        int n = ns[ni];
        float *x = malloc(n * sizeof(float));
        float *dq = malloc(n * sizeof(float));
        block_iq5_k *q = malloc((size_t)(n / 256) * sizeof(block_iq5_k));
        float *a = malloc(n * sizeof(float));
        block_q8_K *qa = malloc((size_t)(n / 256) * sizeof(block_q8_K));
        for (int i = 0; i < n; i++) { x[i] = rndf() * 2.0f; a[i] = rndf() * 1.5f; }

        quantize_row_iq5_k(x, q, n);
        dequantize_row_iq5_k(q, dq, n);
        double maxe = 0;
        for (int i = 0; i < n; i++) if (fabs(dq[i] - x[i]) > maxe) maxe = fabs(dq[i] - x[i]);
        printf("n=%4d quantize->dequant max abs err %.4f\n", n, maxe);
        if (maxe > 0.5) { printf("  FAIL: dequant error too large\n"); fails++; }

        quantize_row_q8_K(a, qa, n);
        float got = vec_dot_iq5_k_q8_k(q, qa, n);
        dequantize_row_iq5_k(q, dq, n);
        float ref = 0;
        for (int i = 0; i < n; i++) {
            /* dequantized Q8_K activation: qs * d/127 per block */
            int ib = i / 256, io = i % 256;
            ref += dq[i] * qa[ib].qs[io] * qa[ib].d;
        }
        printf("n=%4d vec_dot got %.6f ref %.6f rel %.2e\n", n, got, ref, rel_err(got, ref));
        if (rel_err(got, ref) > 1e-4) { printf("  FAIL: vec_dot mismatch\n"); fails++; }

        /* GEMM: 8 rows x 4 cols */
        block_iq5_k *W = malloc(8 * (size_t)(n / 256) * sizeof(block_iq5_k));
        block_q8_K *A = malloc(4 * (size_t)(n / 256) * sizeof(block_q8_K));
        float *out = malloc(4 * 8 * sizeof(float));
        for (int r = 0; r < 8; r++) {
            for (int i = 0; i < n; i++) x[i] = rndf() * 2.0f;
            quantize_row_iq5_k(x, W + (size_t)r * (n / 256), n);
        }
        for (int c = 0; c < 4; c++) {
            for (int i = 0; i < n; i++) a[i] = rndf() * 1.5f;
            quantize_row_q8_K(a, A + (size_t)c * (n / 256), n);
        }
        int rc = sgemm_iq5_k_q8_k_best(8, 4, n, W, A, out, 8, 0, 1);
        if (rc != 1 && rc != 8) { printf("  FAIL: sgemm returned %d\n", rc); fails++; }
        else {
            double maxre = 0;
            for (int r = 0; r < 8; r++) {
                dequantize_row_iq5_k(W + (size_t)r * (n / 256), dq, n);
                for (int c = 0; c < 4; c++) {
                    float refc = 0;
                    for (int i = 0; i < n; i++) {
                        int ib = i / 256, io = i % 256;
                        refc += dq[i] * A[(size_t)c * (n / 256) + ib].qs[io] * A[(size_t)c * (n / 256) + ib].d;
                    }
                    double e = rel_err(out[(size_t)c * 8 + r], refc);
                    if (e > maxre) maxre = e;
                }
            }
            printf("n=%4d sgemm max rel err %.2e\n", n, maxre);
            if (maxre > 1e-4) { printf("  FAIL: sgemm mismatch\n"); fails++; }
        }
        free(x); free(dq); free(q); free(a); free(qa); free(W); free(A); free(out);
    }
    printf(fails ? "FAIL (%d)\n" : "PASS\n", fails);
    return fails ? 1 : 0;
}