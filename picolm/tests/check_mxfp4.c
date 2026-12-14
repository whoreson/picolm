/* check_mxfp4.c -- differential test for the MXFP4 (GGUF type 39) kernels.
 *
 * Compares vec_dot_mxfp4_q8_0 (all SIMD tiers compiled in this build) and
 * vec_dot_mxfp4_f32 against an independent scalar oracle derived from
 * dequantize_row_mxfp4: random bit patterns are valid MXFP4 data (any nibble
 * indexes the E2M1 LUT, any byte is an E8M0 exponent), so synthetic blocks
 * exercise every path.
 *
 * Also verifies the block layout constants (17 bytes, 32 values) and the
 * E8M0 decoder against known powers of two.
 *
 * USAGE: make check-mxfp4
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "quant.h"

void fp16_table_init(void);

static unsigned rng_state = 20251214u;
static unsigned rnd(void) {
    rng_state = rng_state * 1664525u + 1013904223u;
    return rng_state >> 8;
}

/* Independent scalar oracle: dequantize weights and activations, then dot. */
static float oracle_q8_0(const block_mxfp4 *x, const block_q8_0 *y, int nb) {
    float sum = 0.0f;
    for (int i = 0; i < nb; i++) {
        float d = picolm_e8m0_to_fp32_half(x[i].e) * fp16_to_fp32_lookup(y[i].d);
        for (int j = 0; j < 16; j++) {
            float v0 = (float)kvalues_mxfp4[x[i].qs[j] & 0x0F];
            float v1 = (float)kvalues_mxfp4[x[i].qs[j] >> 4];
            sum += d * (v0 * (float)y[i].qs[j] + v1 * (float)y[i].qs[j + 16]);
        }
    }
    return sum;
}

static int check_e8m0(void) {
    /* e=127 -> 0.5, e=128 -> 1.0, e=129 -> 2.0, e=0 -> 2^-128 */
    float v0 = picolm_e8m0_to_fp32_half(127);
    float v1 = picolm_e8m0_to_fp32_half(128);
    float v2 = picolm_e8m0_to_fp32_half(129);
    float v3 = picolm_e8m0_to_fp32_half(0);
    float v4 = picolm_e8m0_to_fp32_half(1);
    if (fabsf(v0 - 0.5f) > 1e-7f || fabsf(v1 - 1.0f) > 1e-7f ||
        fabsf(v2 - 2.0f) > 1e-7f || !(v3 > 0.0f && v3 < 1e-37f) ||
        fabsf(v4 / v3 - 2.0f) > 1e-5f) {
        fprintf(stderr, "FAIL e8m0 decode: %.9g %.9g %.9g %.9g %.9g\n",
                v0, v1, v2, v3, v4);
        return 1;
    }
    if (sizeof(block_mxfp4) != 17 || gguf_type_block_size(GGUF_TYPE_MXFP4) != 32 ||
        gguf_type_quant_size(GGUF_TYPE_MXFP4) != 17) {
        fprintf(stderr, "FAIL layout: sizeof=%zu bs=%d qs=%d\n",
                sizeof(block_mxfp4), gguf_type_block_size(GGUF_TYPE_MXFP4),
                gguf_type_quant_size(GGUF_TYPE_MXFP4));
        return 1;
    }
    return 0;
}

int main(void) {
    fp16_table_init();
    int fails = 0;
    if (check_e8m0()) fails++;

    const int nbs[] = { 1, 2, 3, 4, 7, 16, 33, 64 };
    for (size_t t = 0; t < sizeof(nbs) / sizeof(nbs[0]); t++) {
        const int nb = nbs[t];
        const int n = nb * 32;
        block_mxfp4 *x = (block_mxfp4 *)calloc((size_t)nb, sizeof(block_mxfp4));
        block_q8_0 *y = (block_q8_0 *)calloc((size_t)nb, sizeof(block_q8_0));
        float *xf = (float *)calloc((size_t)n, sizeof(float));
        float *wf = (float *)calloc((size_t)n, sizeof(float));
        if (!x || !y || !xf || !wf) { fprintf(stderr, "OOM\n"); return 2; }

        for (int i = 0; i < nb; i++) {
            for (int j = 0; j < 16; j++) x[i].qs[j] = (uint8_t)(rnd() & 0xFF);
            /* Keep exponents in a sane range so results do not overflow. */
            x[i].e = (uint8_t)(110 + (rnd() % 40));
            for (int j = 0; j < 32; j++) y[i].qs[j] = (int8_t)((int)(rnd() % 255) - 127);
            y[i].d = fp32_to_fp16(0.001f + (float)(rnd() & 255) * 1e-5f);
        }
        for (int j = 0; j < n; j++) xf[j] = ((float)(int)(rnd() % 2001) - 1000.0f) / 1000.0f;

        float got = vec_dot_mxfp4_q8_0(x, y, n);
        float ref = oracle_q8_0(x, y, nb);
        float denom = fabsf(ref) > 1e-6f ? fabsf(ref) : 1.0f;
        float rel = fabsf(got - ref) / denom;
        if (rel > 1e-4f) {
            fprintf(stderr, "FAIL vec_dot_mxfp4_q8_0 nb=%d: got=%g ref=%g rel=%g\n",
                    nb, got, ref, rel);
            fails++;
        }

        dequantize_row_mxfp4(x, wf, n);
        float gotf = vec_dot_mxfp4_f32(x, xf, n);
        float reff = 0.0f;
        for (int j = 0; j < n; j++) reff += wf[j] * xf[j];
        denom = fabsf(reff) > 1e-6f ? fabsf(reff) : 1.0f;
        rel = fabsf(gotf - reff) / denom;
        if (rel > 1e-6f) {
            fprintf(stderr, "FAIL vec_dot_mxfp4_f32 nb=%d: got=%g ref=%g rel=%g\n",
                    nb, gotf, reff, rel);
            fails++;
        }

        free(x); free(y); free(xf); free(wf);
    }

    if (fails) {
        fprintf(stderr, "check_mxfp4: %d FAILED\n", fails);
        return 1;
    }
    printf("check_mxfp4: OK\n");
    return 0;
}
