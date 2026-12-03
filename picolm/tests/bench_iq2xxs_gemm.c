/* bench_iq2_xxs_gemm: time sgemm_iq2_xxs_q8_k_best() vs the per-row GEMV
 * (threaded_worker path) for the Ergo expert up-projection shapes.
 * Build/run: make bench_iq2xxs_gemm && ./bench_iq2xxs_gemm */
#include "quant.h"
#include "tensor.h"
#include "type_dispatch.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <time.h>

static uint32_t rs = 0x12345678u;
static uint32_t rnd(void) { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static double now(void) { struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t); return t.tv_sec + t.tv_nsec*1e-9; }

int main(void)
{
    fp16_table_init();
    const gguf_type_t T = GGUF_TYPE_IQ2_XXS;
    const type_info_t *ti = typeinfo(T);
    int ns[]   = { 8192, 8192, 4096 };
    int ds[]   = { 4096, 4096, 8192 };
    int ncs[]  = { 1, 8, 15, 32, 64 };
    for (int ci = 0; ci < 3; ci++) {
        int n = ns[ci], d = ds[ci];
        size_t rb = gguf_type_row_size(T, n), bb = rb / (size_t)(n/256);
        size_t qs = (size_t)(n/256)*sizeof(block_q8_K);
        uint8_t *W = malloc(rb*(size_t)d);
        for (size_t i = 0; i < rb*(size_t)d; i++) W[i] = (uint8_t)rnd();
        const uint16_t sc = 0x2C00;
        for (int r = 0; r < d; r++) for (size_t o = 0; o+bb <= rb; o += bb) memcpy(W+(size_t)r*rb+o,&sc,2);
        for (int bi = 0; bi < (int)(sizeof(ncs)/sizeof(*ncs)); bi++) {
            int ncols = ncs[bi];
            float *x = malloc((size_t)ncols*n*sizeof(float));
            char *q = malloc(qs*(size_t)ncols);
            float *out = malloc((size_t)ncols*d*sizeof(float));
            for (size_t i = 0; i < (size_t)ncols*n; i++) x[i] = ((int)(rnd()%20001)-10000)/3333.0f;
            for (int c = 0; c < ncols; c++) quantize_row_q8_K(x+(size_t)c*n, q+(size_t)c*qs, n);
            /* GEMM (fn_gemm, 1 thread) */
            double t0 = now(); int reps = 3;
            for (int r = 0; r < reps; r++) ti->fn_gemm(d, ncols, n, W, q, out, (size_t)d, 0, 1);
            double tg = (now()-t0)/reps;
            /* GEMV reference: per row per column dot (what threaded_worker does per row) */
            t0 = now();
            for (int i = 0; i < d; i++) for (int c = 0; c < ncols; c++)
                out[(size_t)c*d+i] = vec_dot_iq2_xxs_q8_k(W+(size_t)i*rb, q+(size_t)c*qs, n);
            double tv = now()-t0;
            double gb = (double)rb*d/1e9;
            printf("IQ2_XXS n=%-5d d=%-5d ncols=%-3d  gemm %7.1f ms (%6.2f GB/s)  per-col-dot %7.1f ms  speedup %.2fx\n",
                   n, d, ncols, tg*1e3, gb/tg, tv*1e3, tv/tg);
            free(x); free(q); free(out);
        }
        free(W);
    }
    return 0;
}
