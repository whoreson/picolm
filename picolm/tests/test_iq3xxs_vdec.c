/* test_iq3xxs_vdec: the vectorized IQ3_XXS group decode used by the R8 engines
 * (sgemm_iq3_xxs_q8_k_r8v / _r8t) must produce BYTE-IDENTICAL GEMM output to the reference
 * scalar decode, for every column count and several K / row counts. Random weight bits are
 * legal IQ3_XXS data (any grid index, any sign index, any scale nibble); the fp16 block scale
 * is set sane so outputs are finite and non-trivial (the test also asserts that).
 *
 *   make check-iq3xxs-vdec */
#include "quant.h"
#include "tensor.h"
#include "type_dispatch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

int sgemm_iq3_xxs_q8_k_r8v(int nrows, int ncols, int k, const void *vx, const void *vy,
                           float *out, size_t bs, int ith, int nth);
int sgemm_iq3_xxs_q8_k_r8t(int nrows, int ncols, int k, const void *vx, const void *vy,
                           float *out, size_t bs, int ith, int nth);

static uint32_t rs = 0xBADC0DEu;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }

typedef int (*gemm_fn)(int, int, int, const void *, const void *, float *, size_t, int, int);

static int run(const char *nm, gemm_fn fn, int k, int rows, int ncols)
{
    const gguf_type_t T = GGUF_TYPE_IQ3_XXS;
    const size_t rb = gguf_type_row_size(T, k), bb = rb / (size_t)(k / 256);
    const size_t qs = (size_t)(k / 256) * sizeof(block_q8_K);
    uint8_t *W = (uint8_t *)malloc(rb * (size_t)rows);
    float *x = (float *)malloc((size_t)ncols * k * sizeof(float));
    char *q = (char *)malloc(qs * (size_t)ncols);
    float *o0 = (float *)calloc((size_t)ncols * rows, sizeof(float));
    float *o1 = (float *)calloc((size_t)ncols * rows, sizeof(float));
    if (!W || !x || !q || !o0 || !o1) return 1;
    for (size_t i = 0; i < rb * (size_t)rows; i++) W[i] = (uint8_t)rnd();
    const uint16_t sc = 0x2C00;
    for (int r = 0; r < rows; r++)
        for (size_t o = 0; o + bb <= rb; o += bb) memcpy(W + (size_t)r * rb + o, &sc, 2);
    for (size_t i = 0; i < (size_t)ncols * k; i++) x[i] = ((int)(rnd() % 20001) - 10000) / 3333.0f;
    for (int c = 0; c < ncols; c++) quantize_row_q8_K(x + (size_t)c * k, q + c * qs, k);

    picolm_iq3xxs_vdec_set(0);
    int r0 = fn(rows, ncols, k, W, q, o0, (size_t)rows, 0, 1);
    picolm_iq3xxs_vdec_set(1);
    int r1 = fn(rows, ncols, k, W, q, o1, (size_t)rows, 0, 1);
    int bad = 0; double mag = 0;
    if (r0 != r1) bad++;
    if (r0 == 0) { free(W); free(x); free(q); free(o0); free(o1); return 0; }   /* kernel unavailable in this build */
    for (size_t i = 0; i < (size_t)ncols * rows; i++) {
        if (memcmp(&o0[i], &o1[i], 4)) bad++;
        mag += fabs(o0[i]);
    }
    if (!(mag > 0.0) || !isfinite(mag)) { printf("  %s k=%d rows=%d ncols=%d: VACUOUS/NaN\n", nm, k, rows, ncols); bad++; }
    if (bad) printf("  %s k=%d rows=%d ncols=%d FAIL: %d differences\n", nm, k, rows, ncols, bad);
    free(W); free(x); free(q); free(o0); free(o1);
    return bad != 0;
}

int main(void)
{
    fp16_table_init();
    int fails = 0, cases = 0, avail_v = 0, avail_t = 0;
    const int ks[] = { 256, 768, 7168 };
    const int rowsv[] = { 8, 24, 64 };
    for (unsigned a = 0; a < 3; a++)
        for (unsigned b = 0; b < 3; b++)
            for (int nc = 1; nc <= 40; nc++) {
                fails += run("r8v", sgemm_iq3_xxs_q8_k_r8v, ks[a], rowsv[b], nc);
                fails += run("r8t", sgemm_iq3_xxs_q8_k_r8t, ks[a], rowsv[b], nc);
                cases += 2;
            }
    (void)avail_v; (void)avail_t;
    printf("test_iq3xxs_vdec: %d cases, %d failed\n", cases, fails);
    return fails != 0;
}
