/* Standalone check: adw_load_tq<DPL> (warp-cooperative) vs tq4_dequant_block /
 * tq3_dequant_block (reference, array-based) on a synthetic TQ block. */
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <cmath>
#include "backend_gpu_common.cuh"
#include "backend_gpu_dequant.cuh"

__global__ void test_tq_kernel(const uint8_t *blk, float *out, int kv_type) {
    int lane = threadIdx.x; /* one warp, one block */
    float dst[4];
    adw_load_tq<4>(dst, blk, kv_type, lane, 128);
    /* lane covers dims lane*4..lane*4+3 of block 0 only; other blocks unused here */
    if (lane < 8) {
        for (int i = 0; i < 4; i++) out[lane * 4 + i] = dst[i];
    }
}

__global__ void test_butterfly_kernel(float *out) {
    int lane = threadIdx.x;
    float val = (float)lane; /* identity input */
    for (int step = 1; step < 32; step <<= 1) {
        float other = gpuShflXorSync(0xFFFFFFFFu, val, step);
        val = (lane & step) ? (val - other) : (val + other);
    }
    out[lane] = val;
}

int main(int argc, char **argv) {
    if (argc > 2 && !strcmp(argv[2], "butterfly")) {
        float *d; cudaMalloc(&d, 32 * 4);
        test_butterfly_kernel<<<1, 32>>>(d);
        cudaDeviceSynchronize();
        float h[32]; cudaMemcpy(h, d, 32 * 4, cudaMemcpyDeviceToHost);
        /* CPU reference butterfly on identity */
        float r[32]; for (int i = 0; i < 32; i++) r[i] = i;
        for (int step = 1; step < 32; step <<= 1)
            for (int i = 0; i < 32; i += step << 1)
                for (int j = i; j < i + step; j++) {
                    float a = r[j], b = r[j + step];
                    r[j] = a + b; r[j + step] = a - b;
                }
        for (int i = 0; i < 32; i++) printf("dim %2d ref %+.1f got %+.1f\n", i, r[i], h[i]);
        return 0;
    }
    int kv_type = argc > 1 ? atoi(argv[1]) : 4;
    /* Synthetic block: scale 1.0 (fp16 0x3C00), all indices = 8 (TQ4) / 4 (TQ3) */
    uint8_t blk[18];
    memset(blk, 0, sizeof(blk));
    blk[0] = 0x00; blk[1] = 0x3C; /* fp16 1.0 */
    if (kv_type == 4) {
        /* nibble k = k % 16 (varied) */
        for (int k = 0; k < 32; k++) {
            uint8_t *byte = &blk[2 + k / 2];
            if (k & 1) *byte |= (uint8_t)((k % 16) << 4);
            else *byte |= (uint8_t)(k % 16);
        }
    } else {
        /* index k = k % 8, packed LSB-first into a 96-bit stream */
        for (int k = 0; k < 32; k++) {
            int bp = k * 3;
            blk[2 + bp / 8] |= (uint8_t)((k % 8) << (bp % 8));
            if (bp % 8 > 5) blk[2 + bp / 8 + 1] |= (uint8_t)((k % 8) >> (8 - (bp % 8)));
        }
    }
    /* Host reference: same algorithm as tq3/tq4_dequant_block (device-only). */
    static const float cb4[16] = {-2.7326f,-2.0690f,-1.6180f,-1.2562f,-0.9423f,-0.6568f,-0.3880f,-0.1284f,0.1284f,0.3880f,0.6568f,0.9423f,1.2562f,1.6180f,2.0690f,2.7326f};
    static const float cb3[8] = {-2.1519f,-1.3439f,-0.7560f,-0.2451f,0.2451f,0.7560f,1.3439f,2.1519f};
    static const float signs[32] = {1,-1,1,-1,1,1,-1,1,-1,-1,1,-1,1,1,-1,1,-1,-1,1,-1,1,-1,-1,1,-1,1,1,-1,1,-1,-1,1};
    float rot[32];
    if (kv_type == 4) {
        for (int k = 0; k < 32; k++) {
            uint8_t byte = blk[2 + k / 2];
            rot[k] = cb4[(k & 1) ? (byte >> 4) : (byte & 0xF)];
        }
    } else {
        for (int k = 0; k < 32; k++) {
            int bp = k * 3;
            uint32_t w = (uint32_t)blk[2 + bp / 8] | ((uint32_t)blk[2 + bp / 8 + 1] << 8);
            rot[k] = cb3[(w >> (bp % 8)) & 7];
        }
    }
    float out32[32];
    for (int i = 0; i < 32; i++) out32[i] = rot[i];
    for (int step = 1; step < 32; step <<= 1)
        for (int i = 0; i < 32; i += step << 1)
            for (int j = i; j < i + step; j++) {
                float a = out32[j], b = out32[j + step];
                out32[j] = a + b; out32[j + step] = a - b;
            }
    float ref[32];
    for (int i = 0; i < 32; i++) ref[i] = out32[i] * (1.0f / 5.656854249f) * signs[i];

    uint8_t *d_blk; float *d_out;
    cudaMalloc(&d_blk, 18); cudaMalloc(&d_out, 32 * 4);
    cudaMemcpy(d_blk, blk, 18, cudaMemcpyHostToDevice);
    test_tq_kernel<<<1, 32>>>(d_blk, d_out, kv_type);
    auto err = cudaDeviceSynchronize();
    if (err) { printf("CUDA error: %s\n", cudaGetErrorString(err)); return 1; }
    float got[32];
    cudaMemcpy(got, d_out, 32 * 4, cudaMemcpyDeviceToHost);
    float maxerr = 0;
    for (int i = 0; i < 32; i++) {
        float r = ref[i];
        printf("dim %2d ref %+.6f got %+.6f diff %+.6f\n", i, r, got[i], got[i] - r);
        if (fabsf(got[i] - r) > maxerr) maxerr = fabsf(got[i] - r);
    }
    printf("MAXERR %f\n", maxerr);
    return maxerr > 1e-4f;
}
