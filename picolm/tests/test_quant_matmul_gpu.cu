/* test_quant_matmul_gpu: the per-element fallback picolm_quant_matmul against
 * quant.c's dequantize_row (double-precision dot). Random blocks with sane fp16
 * scales.  make test-quant-matmul-gpu && ./test_quant_matmul_gpu */
#include "backend_gpu_kernels.cuh"
#include <cuda_fp16.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include <vector>
extern "C" {
#include "quant.h"
}
extern "C" int picolm_iq3xxs_vdec_enabled(void) { return 1; }
static uint32_t rs = 4242;
static uint32_t rnd() { rs ^= rs << 13; rs ^= rs >> 17; rs ^= rs << 5; return rs; }
static uint16_t f2h(float f) { __half h = __float2half(f); return *(uint16_t *)&h; }

static int run(int qt, const char *name, int bpb, int I, int O, int S) {
    const int rb = I / 256 * bpb;
    std::vector<uint8_t> w((size_t)O * rb);
    for (auto &b : w) b = (uint8_t)(rnd() >> 11);
    for (int o = 0; o < O; o++) for (int bi = 0; bi < I / 256; bi++) {
        uint8_t *blk = &w[(size_t)o * rb + (size_t)bi * bpb];
        uint16_t d = f2h(0.01f + (rnd() % 100) * 1e-4f); memcpy(blk, &d, 2);
        if (qt == 12) { uint16_t m = f2h(0.005f); memcpy(blk + 2, &m, 2); }
    }
    std::vector<float> x((size_t)S * I), y((size_t)S * O), wf(I);
    for (auto &v : x) v = (rnd() % 20001) / 10000.0f - 1.0f;
    std::vector<double> ref((size_t)S * O);
    for (int o = 0; o < O; o++) {
        dequantize_row(&w[(size_t)o * rb], wf.data(), I, (gguf_type_t)qt);
        for (int s = 0; s < S; s++) { double a = 0; for (int i = 0; i < I; i++) a += (double)wf[i] * x[(size_t)s * I + i]; ref[(size_t)s * O + o] = a; }
    }
    void *dw; float *dx, *dy;
    cudaMalloc(&dw, w.size()); cudaMalloc(&dx, x.size() * 4); cudaMalloc(&dy, y.size() * 4);
    cudaMemcpy(dw, w.data(), w.size(), cudaMemcpyHostToDevice);
    cudaMemcpy(dx, x.data(), x.size() * 4, cudaMemcpyHostToDevice);
    cudaMemset(dy, 0xff, y.size() * 4);
    picolm_quant_matmul<<<dim3(O, S), 256>>>(dy, dx, dw, (gguf_type_t)qt, S, I, O, rb, I, O);
    cudaError_t e = cudaDeviceSynchronize();
    cudaMemcpy(y.data(), dy, y.size() * 4, cudaMemcpyDeviceToHost);
    double md = 0, mr = 0;
    for (size_t k = 0; k < y.size(); k++) { md = fmax(md, fabs(y[k] - ref[k])); mr = fmax(mr, fabs(ref[k])); }
    const double rel = mr > 0 ? md / mr : md; const int ok = e == cudaSuccess && rel < 1e-4;
    printf("%-4s %-8s I=%-6d O=%-5d S=%d  rel_err %.2e  (|ref|max %.3g) %s\n", ok ? "ok" : "FAIL", name, I, O, S, rel, mr,
           e == cudaSuccess ? "" : cudaGetErrorString(e));
    cudaFree(dw); cudaFree(dx); cudaFree(dy);
    return !ok;
}
int main(void) {
    fp16_table_init();
    int f = 0;
    for (int S = 1; S <= 5; S += 4) {
        f |= run(12, "Q4_K", 144, 5120, 256, S);      /* control */
        f |= run(21, "IQ3_S", 110, 5120, 256, S);
        f |= run(21, "IQ3_S", 110, 17408, 64, S);
        f |= run(18, "IQ3_XXS", 98, 5120, 256, S);
        f |= run(23, "IQ4_XS", 136, 5120, 256, S);
        f |= run(17, "IQ2_XS", 74, 5120, 256, S);
        f |= run(22, "IQ2_S", 82, 5120, 256, S);
        f |= run(16, "IQ2_XXS", 66, 5120, 256, S);
        f |= run(138, "IQ3_K", 110, 5120, 256, S);
        f |= run(137, "IQ2_K", 76, 5120, 256, S);
        f |= run(139, "IQ4_K", 144, 5120, 256, S);
        f |= run(141, "IQ6_K", 212, 5120, 256, S);
    }
    printf(f ? "FAILED\n" : "all ok\n");
    return f;
}
