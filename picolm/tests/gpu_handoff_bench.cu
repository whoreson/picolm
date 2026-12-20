/* gpu_handoff_bench: what does ONE CPU<->GPU hand-off cost?
 *
 * CPU cold attention needs, per attention layer and decode step:
 *     GPU: produce q  ->  D2H copy of q (24 KB)  ->  CPU waits for it  ->  [CPU computes the cold partial]
 *          ->  H2D copy of the partial (25 KB)  ->  GPU: merge + continue
 * The CPU compute is measured by cpuattn_bench; THIS measures everything else (copies, wake-up, launch latency) with the
 * CPU compute set to zero, so it is the pure per-layer overhead. Multiply by 16 attention layers.
 *
 *   nvcc -O2 tests/gpu_handoff_bench.cu -o gpu_handoff_bench
 *   ./gpu_handoff_bench            default CUDA scheduling
 *   ./gpu_handoff_bench spin       cudaDeviceScheduleSpin  (lowest wake-up latency, burns a core while waiting)
 *   ./gpu_handoff_bench yield      cudaDeviceScheduleYield
 * Each mode prints microseconds per round trip for (a) blocking wait (cudaEventSynchronize) and (b) polling
 * cudaEventQuery. */
#include <cuda_runtime.h>
#include <cstdio>
#include <cstring>
#include <chrono>

__global__ void produce(float *q, int n, int it) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) q[i] = (float)(i + it); }
__global__ void consume(const float *p, float *out, int n) { const int i = blockIdx.x * blockDim.x + threadIdx.x; if (i < n) out[i] += p[i]; }

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { fprintf(stderr, "%s failed: %s\n", #x, cudaGetErrorString(e_)); return 1; } } while (0)

static double now_us() { return std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

int main(int argc, char **argv)
{
    unsigned flags = cudaDeviceScheduleAuto; const char *mode = "auto";
    if (argc > 1 && !strcmp(argv[1], "spin"))  { flags = cudaDeviceScheduleSpin;  mode = "spin"; }
    if (argc > 1 && !strcmp(argv[1], "yield")) { flags = cudaDeviceScheduleYield; mode = "yield"; }
    CK(cudaSetDeviceFlags(flags));
    const int nq = 24 * 256, np = 24 * 258;                         /* q for 24 heads; partial = 24 x (head_dim + max + sum) */
    float *dq, *dp, *dout, *hq, *hp;
    CK(cudaMalloc(&dq, nq * 4)); CK(cudaMalloc(&dp, np * 4)); CK(cudaMalloc(&dout, np * 4)); CK(cudaMemset(dout, 0, np * 4));
    CK(cudaMallocHost(&hq, nq * 4)); CK(cudaMallocHost(&hp, np * 4)); memset(hp, 0, np * 4);
    cudaStream_t s; CK(cudaStreamCreateWithFlags(&s, cudaStreamNonBlocking)); cudaEvent_t ev; CK(cudaEventCreateWithFlags(&ev, cudaEventDisableTiming));
    cudaDeviceProp prop; CK(cudaGetDeviceProperties(&prop, 0));
    printf("%s, schedule=%s\n", prop.name, mode);
    for (int poll = 0; poll < 2; poll++) {
        const int warm = 300, iters = 3000; double t0 = 0;
        for (int it = 0; it < warm + iters; it++) {
            if (it == warm) t0 = now_us();
            produce<<<(nq + 255) / 256, 256, 0, s>>>(dq, nq, it);
            CK(cudaMemcpyAsync(hq, dq, nq * 4, cudaMemcpyDeviceToHost, s));
            CK(cudaEventRecord(ev, s));
            if (poll) { while (cudaEventQuery(ev) == cudaErrorNotReady) { } } else CK(cudaEventSynchronize(ev));
            /* ... the CPU would compute the cold partial here (0 us in this benchmark) ... */
            CK(cudaMemcpyAsync(dp, hp, np * 4, cudaMemcpyHostToDevice, s));
            consume<<<(np + 255) / 256, 256, 0, s>>>(dp, dout, np);
        }
        CK(cudaStreamSynchronize(s));
        const double us = (now_us() - t0) / iters;
        printf("  %-28s %7.1f us per hand-off  -> x16 layers = %.2f ms per decode token\n", poll ? "polling cudaEventQuery:" : "blocking cudaEventSynchronize:", us, us * 16 / 1000.0);
    }
    return 0;
}
