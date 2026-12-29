#ifndef BACKEND_GPU_COMMON_CUH
#define BACKEND_GPU_COMMON_CUH

/* backend_gpu.cu
 *
 * CUDA/HIP backend for PicoLM. Single source compiled with hipcc (ROCm) or
 * nvcc (CUDA). The .cu extension is standard for both - hipcc accepts .cu
 * natively, and nvcc of course requires it.
 *
 * Quantization format: uses PicoLM's GGUF block layouts (block_q4_0, block_q8_0,
 * block_q4_K) rather than Colibri's raw-packed nibbles. Each block has its own
 * per-block scale (FP16).
 *
 * The quant_matmul kernel handles all quant types via a device-side dequant
 * helper. It's not bandwidth-optimal but is correct and simple.
 *
 * The w4a16_matmul kernel uses Tensor Cores (WMMA on CUDA, hipWMMA on ROCm)
 * for int4 weights + FP16 activations. Only enabled on sm_70+/gfx9+.
 *
 * Platform detection:
 *   __HIP__             -> HIP device code (both AMD and NVIDIA HIPC)
 *   __HIP_PLATFORM_AMD__ -> ROCm/AMD specifically
 *   __CUDA_ARCH__        -> CUDA device code
 */

#include "backend_gpu.h"
#include <stdlib.h> /* setenv() */

#ifdef __HIP__
#include <hip/hip_runtime.h>
/* hipWMMA: available on CDNA2+ (gfx940+, gfx941+, gfx942+).
 * RDNA2 (gfx1030+) has limited WMMA. gfx906/908 (RDNA2) do NOT have hipWMMA.
 * For chips without WMMA, picolm_w4a16_mlp() returns 0 and the caller
 * falls back to the quant_matmul path (which is correct, just slower). */
#else
/* NVIDIA CUDA */
#include <cuda_runtime.h>
#include <mma.h>
#include <sm_61_intrinsics.h> /* __dp4a: 4-way int8 MAC, sm_61+ */
#endif

#include <stdlib.h>
#include <string.h>
#include <stdio.h>



#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#include <synchapi.h>
#else
#include <pthread.h>
#endif

/* ---- Platform abstraction ---- */

#ifdef __HIP_PLATFORM_AMD__
#define gpuSuccess hipSuccess
#define gpuError_t hipError_t
#define gpuGetErrorString hipGetErrorString
#define gpuSetDevice hipSetDevice
#define gpuGetDeviceCount hipGetDeviceCount
#define gpuGetDeviceProperties hipGetDeviceProperties
#define gpuDeviceProp hipDeviceProp_t
#define gpuMalloc hipMalloc
#define gpuFree hipFree
#define gpuMemcpy hipMemcpy
/* gpuMemcpy2D: CUDA and HIP do NOT agree on this one.
 *
 *   cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind)
 *   hipMemcpy2D (dst, dpitch, src, spitch, width, height, kind)
 *
 * The argument ORDER is the same, but hipMemcpy2D's `kind` is hipMemcpyKind
 * and its width/height are size_t on every ROCm the tree builds against --
 * while the CUDA one takes size_t for the pitches and width/height. Passing
 * our size_t pitches straight through therefore compiles on both today, but
 * the two APIs have diverged before (hipMemcpy2DAsync swapped its kind and
 * stream arguments between ROCm 4 and 5), so route it through a wrapper that
 * names every parameter explicitly. If a ROCm version changes order again the
 * fix is one line here instead of a silent transpose at every call site. */
static inline hipError_t picolm_hipMemcpy2D(void *dst, size_t dpitch,
                                            const void *src, size_t spitch,
                                            size_t width, size_t height,
                                            hipMemcpyKind kind) {
    return hipMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}
#define gpuMemcpy2D picolm_hipMemcpy2D
#define gpuMemcpy2DAsync hipMemcpy2DAsync
#define gpuMemcpyKind hipMemcpyKind
#define gpuMemcpyHostToDevice hipMemcpyHostToDevice
#define gpuMemcpyDeviceToHost hipMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice hipMemcpyDeviceToDevice
#define gpuMemcpyDefault hipMemcpyDefault
#define gpuMemcpyAsync hipMemcpyAsync
#define gpuMemcpyToSymbol hipMemcpyToSymbol
#define gpuStream_t hipStream_t
#define gpuStreamCreateWithFlags hipStreamCreateWithFlags
#define gpuStreamNonBlocking hipStreamNonBlocking
#define gpuStreamDestroy hipStreamDestroy
#define gpuStreamSynchronize hipStreamSynchronize
#define gpuMemGetInfo hipMemGetInfo
#define gpuMallocHost hipHostMalloc
#define gpuFreeHost hipHostFree
#define gpuEvent_t hipEvent_t
#define gpuEventCreate hipEventCreate
#define gpuEventDestroy hipEventDestroy
#define gpuEventRecord hipEventRecord
#define gpuEventSynchronize hipEventSynchronize
#define gpuEventElapsedTime hipEventElapsedTime
#define gpuGetLastError hipGetLastError
#define gpuLaunchBlockPerMultiprocessor hipDeviceAttributeMaxThreadsPerMultiProcessor
#define gpuSyncthreads __syncthreads
/* HIP: no __syncwarp; AMD warp-synchronous model makes it a no-op */
#define gpuSyncwarp() do {} while(0)
/*
 * HIP warp shuffles.
 *
 * ROCm 6.3.3 DOES provide the non-`_sync` shuffle builtins
 * (__shfl / __shfl_up / __shfl_down / __shfl_xor). The `_sync` variants
 * (__shfl_xor_sync etc.) only exist when HIP_ENABLE_WARP_SYNC_BUILTINS is
 * defined, and they require a 64-bit mask -- so the non-sync builtins are
 * what we use here. The CUDA active-mask argument is ignored on HIP (a
 * wavefront is implicitly convergent in the AMD model).
 *
 * THE WIDTH ARGUMENT MATTERS. These wrappers defaulted `width` to 0, and
 * HIP's __shfl_xor computes the group base as
 *     base = (self + width) & ~(width - 1)
 * so width=0 gives base 0 for every lane... except only because ~(0-1) is 0,
 * the condition `index >= base ? self : index` picks `self` ALWAYS: the
 * shuffle became a no-op and every butterfly reduction returned its own
 * lane's value. That silently corrupted all decode GEMVs (e.g.
 * q8_0_gemv_row) while prefill (which does not shuffle there) stayed right.
 *
 * The kernels are written for CUDA's 32-lane warp model (lane = tid & 31,
 * warp = tid >> 5, shared [warps][32] reductions), even on CDNA where
 * warpSize is 64. So the default width must be 32 -- NOT warpSize. Callers
 * that need sub-warp groups (width=4 for the 4-lane mma groups) pass it
 * explicitly and that is honoured. Callers written for the real wavefront
 * width (picolm_warp_reduce_sum<warp_size> in backend_gpu_kernels.cuh)
 * also pass it explicitly.
 */
#define GPU_SHFL_WIDTH_DEFAULT 32
__device__ inline float gpuShflSync(unsigned mask, float var, int srcLane, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl(var, srcLane, width);
}
__device__ inline int gpuShflSync(unsigned mask, int var, int srcLane, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl(var, srcLane, width);
}
__device__ inline unsigned int gpuShflSync(unsigned mask, unsigned int var, int srcLane, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl(var, srcLane, width);
}
__device__ inline double gpuShflSync(unsigned mask, double var, int srcLane, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl(var, srcLane, width);
}
__device__ inline float gpuShflUpSync(unsigned mask, float var, int lane_delta, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl_up(var, (unsigned int)lane_delta, width);
}
__device__ inline int gpuShflUpSync(unsigned mask, int var, int lane_delta, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl_up(var, (unsigned int)lane_delta, width);
}
__device__ inline float gpuShflDownSync(unsigned mask, float var, int lane_delta, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl_down(var, (unsigned int)lane_delta, width);
}
__device__ inline int gpuShflDownSync(unsigned mask, int var, int lane_delta, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl_down(var, (unsigned int)lane_delta, width);
}
__device__ inline unsigned int gpuShflDownSync(unsigned mask, unsigned int var, int lane_delta, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl_down(var, (unsigned int)lane_delta, width);
}
__device__ inline double gpuShflDownSync(unsigned mask, double var, int lane_delta, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl_down(var, (unsigned int)lane_delta, width);
}
/* XOR butterfly shuffle: every lane ends with the reduction of the whole
 * group, which __shfl_down does not give (it leaves partial sums in lanes
 * other than 0). Used by the quantized KV store reduction. */
__device__ inline float gpuShflXorSync(unsigned mask, float var, int lane_mask, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl_xor(var, lane_mask, width);
}
__device__ inline int gpuShflXorSync(unsigned mask, int var, int lane_mask, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl_xor(var, lane_mask, width);
}
__device__ inline unsigned int gpuShflXorSync(unsigned mask, unsigned int var, int lane_mask, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl_xor(var, lane_mask, width);
}
__device__ inline double gpuShflXorSync(unsigned mask, double var, int lane_mask, int width = GPU_SHFL_WIDTH_DEFAULT) {
    (void)mask; return __shfl_xor(var, lane_mask, width);
}
#define gpuDeviceSynchronize hipDeviceSynchronize
typedef hipDeviceProp_t gpuDeviceProp_t;
typedef hipError_t gpuError_t;
typedef hipStream_t gpuStream_t;
typedef hipEvent_t gpuEvent_t;
#define gpuDevice hipDevice
#define gpuThreadIdx_x hipThreadIdx_x
#define gpuThreadIdx_y hipThreadIdx_y
#define gpuBlockIdx_x hipBlockIdx_x
#define gpuBlockIdx_y hipBlockIdx_y
#define gpuBlockIdx_z hipBlockIdx_z
#define gpuBlockDim_x hipBlockDim_x
#define gpuBlockDim_y hipBlockDim_y
#define gpuBlockDim_z hipBlockDim_z
#define gpuGridDim_x hipGridDim_x
#define gpuGridDim_y hipGridDim_y
#define gpuGridDim_z hipGridDim_z
#define gpuHostRegister hipHostRegister
#define gpuHostUnregister hipHostUnregister
#define gpuHostRegisterPortable hipHostRegisterPortable
#define gpuStreamWaitEvent hipStreamWaitEvent
#define gpuEventCreateWithFlags hipEventCreateWithFlags
#define gpuEventDisableTiming hipEventDisableTiming
#define gpuMallocManaged hipMallocManaged
#define gpuMemset hipMemset
#define gpuMemsetAsync hipMemsetAsync
#define gpuFuncSetAttribute hipFuncSetAttribute
#define gpuFuncAttributeMaxDynamicSharedMemorySize hipFuncAttributeMaxDynamicSharedMemorySize
#define gpuDeviceGetAttribute hipDeviceGetAttribute
/* HIP doesn't have MaxSharedMemoryPerBlockOptin; use the regular one.
 * The opt-in variant exists on CUDA (for >48KB blocks) but on HIP the
 * regular attribute reports the true maximum including opt-in. */
#define gpuDeviceAttributeMaxSharedMemoryPerBlockOptin hipDeviceAttributeMaxSharedMemoryPerBlock
#define gpuDeviceAttributeMaxSharedMemoryPerMultiprocessor hipDeviceAttributeMaxSharedMemoryPerMultiprocessor
#define gpuDeviceAttributeMaxBlocksPerMultiprocessor hipDeviceAttributeMaxBlocksPerMultiProcessor
/* HIP: no hipMemAdvise equivalent; unified memory is automatic on HIP */
#ifdef __CUDA_ARCH__
#define GPU_WARP_SIZE __AMDGCN_WAVEFRONT_SIZE
#else
/* hipcc host pass: __AMDGCN_WAVEFRONT_SIZE is device-only (HIP defines
 * __CUDA_ARCH__ in the device pass; ROCm 7.x also defines
 * __HIP_DEVICE_COMPILE__/__AMDGCN__ in the host pass, so neither is a
 * usable guard). gfx90x targets have 64-wide wavefronts.
 *
 * TODO(WARP_SIZE_RDNA): this is hardcoded to 64 (CDNA/gfx9). RDNA GPUs
 * (gfx103x, gfx11xx) have 32-wide wavefronts; the SSM kernels that use
 * GPU_WARP_SIZE in their host-side launch config will overallocate
 * threads on those targets. Fix requires a runtime wavefront query or
 * compile-time -D for RDNA targets. */
#define GPU_WARP_SIZE 64
#endif
#else
/* NVIDIA CUDA */
#define gpuSuccess cudaSuccess
#define gpuError_t cudaError_t
#define gpuGetErrorString cudaGetErrorString
#define gpuSetDevice cudaSetDevice
#define gpuGetDeviceCount cudaGetDeviceCount
#define gpuGetDeviceProperties cudaGetDeviceProperties
#define gpuDeviceProp cudaDeviceProp
#define gpuMalloc cudaMalloc
#define gpuFree cudaFree
#define gpuMemcpy cudaMemcpy
static inline cudaError_t picolm_cudaMemcpy2D(void *dst, size_t dpitch,
                                              const void *src, size_t spitch,
                                              size_t width, size_t height,
                                              cudaMemcpyKind kind) {
    return cudaMemcpy2D(dst, dpitch, src, spitch, width, height, kind);
}
#define gpuMemcpy2D picolm_cudaMemcpy2D
#define gpuMemcpy2DAsync cudaMemcpy2DAsync
#define gpuMemcpyKind cudaMemcpyKind
#define gpuMemcpyHostToDevice cudaMemcpyHostToDevice
#define gpuMemcpyDeviceToHost cudaMemcpyDeviceToHost
#define gpuMemcpyDeviceToDevice cudaMemcpyDeviceToDevice
#define gpuMemcpyDefault cudaMemcpyDefault
#define gpuMemcpyAsync cudaMemcpyAsync
#define gpuMemcpyToSymbol cudaMemcpyToSymbol
#define gpuStream_t cudaStream_t
#define gpuStreamCreateWithFlags cudaStreamCreateWithFlags
#define gpuStreamNonBlocking cudaStreamNonBlocking
#define gpuStreamDestroy cudaStreamDestroy
#define gpuStreamSynchronize cudaStreamSynchronize
#define gpuMemGetInfo cudaMemGetInfo
#define gpuFuncSetAttribute cudaFuncSetAttribute
#define gpuFuncAttributeMaxDynamicSharedMemorySize cudaFuncAttributeMaxDynamicSharedMemorySize
#define gpuDeviceGetAttribute cudaDeviceGetAttribute
#define gpuDeviceAttributeMaxSharedMemoryPerBlockOptin cudaDevAttrMaxSharedMemoryPerBlockOptin
#define gpuDeviceAttributeMaxSharedMemoryPerMultiprocessor cudaDevAttrMaxSharedMemoryPerMultiprocessor
#define gpuDeviceAttributeMaxBlocksPerMultiprocessor cudaDevAttrMaxBlocksPerMultiprocessor
#define gpuMallocHost cudaMallocHost
#define gpuFreeHost cudaFreeHost
#define gpuEvent_t cudaEvent_t
#define gpuEventCreate cudaEventCreate
#define gpuEventDestroy cudaEventDestroy
#define gpuEventRecord cudaEventRecord
#define gpuEventSynchronize cudaEventSynchronize
#define gpuEventElapsedTime cudaEventElapsedTime
#define gpuGetLastError cudaGetLastError
#define gpuSyncthreads __syncthreads
#define gpuSyncwarp() __syncwarp()
#define gpuThreadIdx_x threadIdx.x
#define gpuThreadIdx_y threadIdx.y
#define gpuBlockIdx_x blockIdx.x
#define gpuBlockIdx_y blockIdx.y
#define gpuBlockIdx_z blockIdx.z
#define gpuBlockDim_x blockDim.x
#define gpuBlockDim_y blockDim.y
#define gpuBlockDim_z blockDim.z
#define gpuGridDim_x gridDim.x
#define gpuGridDim_y gridDim.y
#define gpuGridDim_z gridDim.z
#define gpuDeviceSynchronize cudaDeviceSynchronize
#define gpuShflSync __shfl_sync
#define gpuShflUpSync __shfl_up_sync

/* __shfl_down_sync: available on NVIDIA CUDA and ROCm >= 6.4.
 * On older ROCm (e.g. 6.3.3), only __shfl_down exists.
 * The sync variant adds an explicit active mask; using 0xffffffff
 * covers the full warp/wavefront, equivalent to the non-sync version. */
/* HIP path: gpuShflDownSync inline overloads are already defined in the
 * top-level HIP section above (__HIP_PLATFORM_AMD__). They map to
 * __shfl_down(var, lane_delta, width) ignoring the mask.
 * CUDA path: __shfl_down_sync exists natively with the 4-arg signature. */
#ifndef __HIP_PLATFORM_AMD__
#define gpuShflDownSync __shfl_down_sync
#define gpuShflXorSync __shfl_xor_sync
#endif
#define gpuLaunchBlockPerMultiprocessor cudaDevAttrMaxThreadsPerMultiProcessor
#define gpuDevice cudaDevice
#define gpuHostRegister cudaHostRegister
#define gpuHostUnregister cudaHostUnregister
#define gpuHostRegisterPortable cudaHostRegisterPortable
#define gpuStreamWaitEvent cudaStreamWaitEvent
#define gpuEventCreateWithFlags cudaEventCreateWithFlags
#define gpuEventDisableTiming cudaEventDisableTiming
#define gpuMallocManaged cudaMallocManaged
#define gpuMemset cudaMemset
#define gpuMemsetAsync cudaMemsetAsync
#define gpuMemAdvise cudaMemAdvise
#define gpuMemLocation cudaMemLocation
#define gpuMemLocationType cudaMemLocationType
#define gpuCudaMemLocationTypeDevice cudaMemLocationTypeDevice
#define gpuCudaMemLocationTypecpu cudaMemLocationTypecpu
#define gpuCudaMemAdviseSetPreferredLocation cudaMemAdviseSetPreferredLocation
#define GPU_WARP_SIZE 32
#endif

/* Cross-platform unused attribute */
#if defined(_MSC_VER)
#define PICOLM_UNUSED
#elif defined(__clang__) || defined(__GNUC__)
#define PICOLM_UNUSED __attribute__((unused))
#else
#define PICOLM_UNUSED
#endif

/* ---- Device-side FP16 helpers ---- */

/* FAST_FP16_AVAILABLE: native FP16 arithmetic (half2 mul/add).
 * AMD HIP has fast native FP16 on all architectures.
 * CUDA has it on Pascal+ (sm_60+). Only sm_61 (Pascal) lacks it
 * due to missing native FP16 instructions. */
#if defined(__HIP__) || (defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 600 && __CUDA_ARCH__ != 610)
#define FAST_FP16_AVAILABLE
#endif

#ifdef __HIP_PLATFORM_AMD__
#ifdef __HIP__
#include <hip/hip_fp16.h>
__host__ __device__ static inline float gpu_fp16_to_fp32(uint16_t h) {
#ifdef __HIP_DEVICE_COMPILE__
    return (float)__ushort_as_half(h);
#else
    /* Host-side: __ushort_as_half is device-only. Use IEEE 754 conversion. */
    union { uint16_t u; uint8_t b[2]; } s = { h };
    uint32_t sign = (s.b[1] >> 7) & 1;
    int exp = ((s.b[1] >> 2) & 0x1f);
    int mant = ((s.b[1] & 0x03) << 8) | s.b[0];
    if (exp == 0) {
        if (mant == 0) { uint32_t r = sign << 31; return *(float*)&r; }
        while ((mant & 0x400) == 0) { mant <<= 1; exp--; }
        exp++; mant &= 0x3ff;
    }
    uint32_t r = (sign << 31) | ((exp + 127 - 15) << 23) | (mant << 13);
    return *(float*)&r;
#endif
}
__host__ __device__ static inline uint16_t gpu_fp32_to_fp16(float f) {
#ifdef __HIP_DEVICE_COMPILE__
    return __half_as_ushort(__float2half(f));
#else
    (void)f; return 0;
#endif
}

/* Native FP16 FMA: acc += v * u, operating on half2 pairs.
 * On HIP, native FP16 arithmetic is fast on all architectures. */
#ifdef FAST_FP16_AVAILABLE
__device__ static inline void gpu_fp16_mad(float &acc, const half2 v, const half2 u) {
    const float2 tmp = __half22float2(v * u);
    acc += tmp.x + tmp.y;
}
__device__ static inline void gpu_fp16_mad(half2 &acc, const half2 v, const half2 u) {
    acc += v * u;
}

/* GPU_FP16_DOT2_AVAILABLE: v_dot2_f32_f16 is available on gfx906 (Vega20),
 * all CDNA, RDNA2/3/4. Defined here at host-visible scope so the dispatch
 * code in backend_gpu_host_misc.cu can gate on it. The actual __device__
 * function is further down inside __HIP__ device-only scope.
 * HIP/AMDGPU only -- no NVIDIA equivalent. */
#if defined(__HIP_PLATFORM_AMD__) && defined(__HIP_DEVICE_COMPILE__) && \
    (defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || \
     defined(__gfx941__) || defined(__gfx942__) || defined(__gfx1030__) || defined(__gfx1031__) || \
     defined(__gfx1032__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__) || defined(CDNA) || defined(RDNA2) || defined(RDNA3) || defined(RDNA4))
#define GPU_FP16_DOT2_AVAILABLE
__device__ static inline void gpu_fp16_dot2(float &acc, const half2 v, const half2 u) {
    asm volatile("v_dot2_f32_f16 %0, %1, %2, %0" : "+v"(acc) : "v"(v), "v"(u));
}
#endif

/* Host-visible predefine for the dispatch code. v_dot2_f32_f16 does NOT
 * exist on gfx900/gfx900a (the assembler rejects it), so gate on the same
 * arch list as the __device__ definition above. */
#if defined(__HIP_PLATFORM_AMD__) && \
    (defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || defined(__gfx940__) || \
     defined(__gfx941__) || defined(__gfx942__) || defined(__gfx1030__) || defined(__gfx1031__) || \
     defined(__gfx1032__) || defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
     defined(__gfx1103__))
#define GPU_FP16_DOT2_AVAILABLE
#endif

/* Host-parse forward declaration: hipcc needs to see the function signature
 * during the initial host compilation pass, even though the body is
 * __device__-only. */
#ifdef GPU_FP16_DOT2_AVAILABLE
__device__ static inline void gpu_fp16_dot2(float &acc, const half2 v, const half2 u);
#endif
#endif
#else
__host__ __device__ static inline float gpu_fp16_to_fp32(uint16_t h) {
    return (float)__half_raw(h);
}
__host__ __device__ static inline uint16_t gpu_fp32_to_fp16(float f) {
    return __half_as_ushort(__float2half(f));
}
#ifdef FAST_FP16_AVAILABLE
__device__ static inline void gpu_fp16_mad(float &acc, const half2 v, const half2 u) {
    const float2 tmp = __half22float2(v * u);
    acc += tmp.x + tmp.y;
}
__device__ static inline void gpu_fp16_mad(half2 &acc, const half2 v, const half2 u) {
    acc += v * u;
}
#endif
#endif
#else
/* CUDA: __half is a native type */
__host__ __device__ static inline float gpu_fp16_to_fp32(unsigned short h) {
    return __half2float(__ushort_as_half(h));
}
__host__ __device__ PICOLM_UNUSED static inline unsigned short gpu_fp32_to_fp16(float f) {
    return __half_as_ushort(__float2half(f));
}
#ifdef FAST_FP16_AVAILABLE
__device__ static inline void gpu_fp16_mad(float &acc, const half2 v, const half2 u) {
    const float2 tmp = __half22float2(v * u);
    acc += tmp.x + tmp.y;
}
__device__ static inline void gpu_fp16_mad(half2 &acc, const half2 v, const half2 u) {
    acc += v * u;
}

/* No gpu_fp16_dot2 on CUDA: there is no PTX equivalent of GCN's
 * v_dot2_f32_f16 (that mnemonic is raw AMDGPU ISA, not valid PTX --
 * pasting it into an nvcc asm volatile block fails to assemble).
 * NVIDIA's packed dot-accumulate instructions (__dp2a_lo/hi, __dp4a)
 * are integer-only; the real FP16x2->FP32 fast path on NVIDIA is the
 * tensor core (mma.sync), which needs a warp-cooperative tile layout,
 * not a per-thread scalar accumulate -- this project already has that
 * as the FA2 kernel. GPU_FP16_DOT2_AVAILABLE is intentionally left
 * undefined here so the dot2 kernel's existing `#ifdef
 * GPU_FP16_DOT2_AVAILABLE ... #else gpu_fp16_mad ... #endif` falls
 * back correctly. In practice this never matters at runtime: any CUDA
 * device with has_imma takes the FA2 path and never reaches the
 * warpgrp/dot2 fallback at all. */
#endif
#endif

/* ---- Device-side quantization block dequantization ----
 *
 * These mirror PicoLM's block layouts in quant.h.
 * All blocks have FP16 scales (uint16_t d field).
 */

/* Block sizes in bytes (from quant.h structs) */
#define GPU_BLOCK_Q4_0_SIZE  18  /* uint16_t d + uint8_t qs[16] */
#define GPU_BLOCK_Q4_1_SIZE  20  /* uint16_t d + uint16_t m + uint8_t qs[16] */
#define GPU_BLOCK_Q2_K_SIZE  84  /* block_q2_K: scales[16]+qs[64]+d+dm */
#define GPU_BLOCK_Q3_K_SIZE  110 /* block_q3_K: hmask[32]+qs[64]+scales[12]+d[2] */
#define GPU_BLOCK_IQ6_K_SIZE 212 /* block_iq6_k: d+extra+scales[16]+qs[128]+qh[64] */
#define GPU_BLOCK_Q4_K_SIZE  144 /* block_q4_K from quant.h */
#define GPU_BLOCK_Q5_K_SIZE  176 /* block_q5_K: d+dm+scales[12]+qh[32]+qs[128] */
#define GPU_BLOCK_Q6_K_SIZE  210 /* block_q6_K: ql[128]+qh[64]+scales[16]+d[2] */
#define GPU_BLOCK_Q1_0_SIZE  18  /* uint16_t d + uint8_t qs[16]  (128 values) */
#define GPU_BLOCK_Q2_0_SIZE  34  /* uint16_t d + uint8_t qs[32]  (128 values) */
#define GPU_BLOCK_Q8_0_SIZE  34  /* uint16_t d + int8_t qs[32] */

/* block_q4_0: 18 bytes = 2B scale(FP16) + 16B qs (32 values)
 * GGUF nibble layout (per vec_dot_q4_0_f32 in quant.c):
 *   qs[0..15] low nibble  -> values 0..15  (qs[j] & 0xF)
 *   qs[0..15] high nibble -> values 16..31  (qs[j] >> 4)
 * This is NOT interleaved! All low nibbles come first, then high nibbles.
 * The old interleaved reading (low0,high0,low1,high1,...) was WRONG
 * and produced garbage output. */

/* ---- Forward declarations for cross-module host calls ---- */
typedef struct {
    int device; int compute_major, compute_minor;
    /* Platform capabilities: set at init time.
     * has_imma: NVIDIA Turing+ (sm_80+) INT8 Tensor Cores (m16n8k32).
     *   Not available on HIP or Metal (no PTX). */
    int has_imma;
    /* has_hmma: Volta (sm_70) fp16 Tensor Cores (mma.m8n8k4), for Q8_0 prefill. */
    int has_hmma;
    float *x, *y, *gate, *up;
    size_t x_cap, y_cap, gate_cap, up_cap;
    float *host_x, *host_y;
    size_t host_x_cap, host_y_cap;
    int8_t *q8_xq; float *q8_xd;
    size_t q8_xq_cap, q8_xd_cap;
    /* Q8_K activation scratch: q8_xq holds qs[(S)*(I/256)][256], q8_xd holds
     * d[(S)*(I/256)], and this holds bsums[(S)*(I/256)][16]. Separate from the
     * Q8_0 scratch above because the block sizes differ (256 vs 32 values). */
    int16_t *q8_k_bsums; size_t q8_k_bsums_cap;
    /* Split-K partial sums of a short-chunk matmul: [splits][S][O]. */
    float *splitk; size_t splitk_cap;
    gpuStream_t stream;
    size_t tensor_count, tensor_bytes;
    float *pipe_x, *pipe_xb, *pipe_q, *pipe_k, *pipe_v,
          *pipe_attn_out, *pipe_ffn_norm, *pipe_gate, *pipe_up,
          *pipe_logits;
    int pipe_ready;
    float *attn_partial; size_t attn_partial_cap;
    float *pipe_x_b, *pipe_xb_b, *pipe_q_b, *pipe_k_b, *pipe_v_b,
          *pipe_attn_out_b, *pipe_ffn_norm_b, *pipe_gate_b, *pipe_up_b;
    int pipe_b_ready;
    float *ssm_qkv_raw, *ssm_conv_out, *ssm_xb2, *ssm_xb2_remap,
          *ssm_v_remap, *ssm_alpha_raw, *ssm_beta_raw, *ssm_gate_exp,
          *ssm_beta, *ssm_output, *ssm_final_output;
    int ssm_ready;
    float *ssm_prefill_scratch; size_t ssm_prefill_scratch_cap;
    void *rmsnorm_w_dev[64]; const void *rmsnorm_w_keys[64];
    int rmsnorm_w_n;
} gpu_device_ctx_t;
extern gpu_device_ctx_t g_gpu_ctx[PICOLM_GPU_MAX_DEVICES];
extern int g_nctx;
static inline int gpu_ok(gpuError_t err, const char *what) {
    if (err != gpuSuccess) {
        fprintf(stderr, "[GPU] %s: %d %s\n", what, (int)err, gpuGetErrorString(err));
        return 0;
    }
    return 1;
}

static inline gpu_device_ctx_t *find_ctx(int device) {
    for (int i = 0; i < g_nctx; i++)
        if (g_gpu_ctx[i].device == device) return &g_gpu_ctx[i];
    return NULL;
}

/* Bind the device and make its stream current.
 *
 * gpuSetDevice() is a driver call that takes an internal lock (~5-10 us on
 * Windows). It is called from every matmul dispatch -- ~350 times per decode
 * token -- where it is almost always a no-op because the device has not
 * changed since the previous call. Track the last device we selected and skip
 * the call when it is already current; that removes one of the four driver
 * round-trips that were making each launch cost ~49 us of host CPU. */
extern int g_gpu_selected_device;   /* defined in backend_gpu_host_core.cu */

static inline int select_ctx(gpu_device_ctx_t *ctx) {
    if (!ctx) return 0;
    if (ctx->device == g_gpu_selected_device) return 1;
    if (gpuSetDevice(ctx->device) != gpuSuccess) return 0;
    g_gpu_selected_device = ctx->device;
    return 1;
}

/* ---- Mutex for device context scratch buffer resize ---- */
#ifdef _WIN32
extern SRWLOCK g_resize_mutex;
#define gpu_mutex_lock()   AcquireSRWLockExclusive(&g_resize_mutex)
#define gpu_mutex_unlock() ReleaseSRWLockExclusive(&g_resize_mutex)
#else
extern pthread_mutex_t g_resize_mutex;
#define gpu_mutex_lock()   pthread_mutex_lock(&g_resize_mutex)
#define gpu_mutex_unlock() pthread_mutex_unlock(&g_resize_mutex)
#endif

/* ---- Forward declarations for cross-module host functions ---- */
extern int reserve(float **ptr, size_t *cap, size_t bytes);
PICOLM_UNUSED extern int reserve_pinned(float **ptr, size_t *cap, size_t bytes);
extern int reserve_i8(int8_t **ptr, size_t *cap, size_t bytes);
extern int ssm_batch_scratch_ensure(void **buf, size_t *cap, size_t need);

/* ================================================================
 * gpu_dot4_i8: 4-way int8 dot-accumulate (DP4A on NVIDIA, SDOT on AMD)
 * ================================================================
 *
 * Used by the quantised GEMV kernels (decode, S=1). At S=1 a tensor-core
 * mma tile is 16 rows for 1 useful row, so tensor cores are the wrong tool
 * and the right one is stream-the-weights-once with packed byte dot products.
 * This is that instruction, behind one name for both vendors.
 *
 * Why a shim rather than calling __dp4a directly: this tree also compiles for
 * DJGPP/BE targets (which never reach GPU code) and for HIP, and __dp4a is
 * NVIDIA-only -- AMD has no such intrinsic. Naming it once means a kernel is
 * written a single time and still gets the fast instruction on both GPUs this
 * project actually tests on (RTX 4090 = DP4A, MI50/gfx906 = SDOT), with a
 * correct scalar fallback everywhere else.
 */
/* Portable 4-byte int8 dot-accumulate. The scalar branch produces IDENTICAL
 * results to the hardware instruction (int32 sum of four sign-extended byte
 * products), which is what lets the GEMV be validated bit-for-bit against the
 * existing picolm_q8_q8_matmul reference kernel. */
__device__ static inline int gpu_dp4a_fallback(const int8_t *a, const int8_t *b, int acc) {
    return acc + (int)a[0] * (int)b[0]
               + (int)a[1] * (int)b[1]
               + (int)a[2] * (int)b[2]
               + (int)a[3] * (int)b[3];
}

/* gpu_dot4_i8: the interface the GEMV kernels call.
 *
 * The arch decision lives INSIDE this function rather than in a GPU_DP4A_*
 * macro. Reason: nvcc compiles every .cu twice (host pass then device pass)
 * and __CUDA_ARCH__ is only defined in the latter, so a macro that claims
 * "available" during the host pass references a __device__ function that does
 * not exist in that pass -- which is exactly how this failed to build the
 * first time. Keeping the #if inside a __device__ function body means the
 * host pass never has to resolve it.
 *
 * AMD note: __builtin_amdgcn_sdot4 is a compiler builtin, not inline asm for
 * a raw AMDGPU mnemonic. That matters -- hand-written asm for gfx-specific
 * instructions is what breaks when hipcc targets an unexpected arch. gfx906
 * (MI50) has SDOT natively; architectures without it take the scalar path --
 * EXCEPT gfx900/909/90c (GCN5 without V_DOT4) and RDNA1 (gfx1010/12/13),
 * which get the GCN asm emulation below.
 *
 * NVIDIA note (measured, see picolm_q8_q8_matmul): __dp4a requires sm_61 and
 * is CORRECT on every newer part, but ptxas lowers it to scalar IMAD on
 * GB10/sm_121. So this is the right source formulation, not a guarantee of
 * 4x. PICOLM_NO_DP4A forces the scalar path for A/B measurement. */
__device__ static inline int gpu_dot4_i8_packed(int a, int b, int acc);
__device__ static inline int gpu_dot4_i8(const int8_t *a, const int8_t *b, int acc) {
#if defined(PICOLM_NO_DP4A)
    return gpu_dp4a_fallback(a, b, acc);
#elif defined(__HIP_PLATFORM_AMD__)
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || \
    defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__)
    int ai, bi;
    memcpy(&ai, a, 4);
    memcpy(&bi, b, 4);
    return __builtin_amdgcn_sdot4(ai, bi, acc, false);
#elif defined(__gfx900__) || defined(__gfx909__) || defined(__gfx90c__) || \
      defined(__gfx1010__) || defined(__gfx1012__) || defined(__gfx1013__)
    /* GCN5/RDNA1 asm emulation -- see gpu_dot4_i8_packed. */
    int ai, bi;
    memcpy(&ai, a, 4);
    memcpy(&bi, b, 4);
    return gpu_dot4_i8_packed(ai, bi, acc);
#else
    return gpu_dp4a_fallback(a, b, acc);
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    int ai, bi;
    memcpy(&ai, a, 4);
    memcpy(&bi, b, 4);
    return __dp4a(ai, bi, acc);
#else
    return gpu_dp4a_fallback(a, b, acc);
#endif
}

/* Same instruction, but on values the caller has ALREADY loaded as packed
 * ints. That is the shape DP4A/SDOT actually take, and it is what the GEMV
 * inner loop wants: the quants arrive as two 16-bit reads combined into one
 * int, so re-splitting them into a byte pointer just to have the intrinsic
 * re-pack them would be wasted work (and an extra register round-trip). */
__device__ static inline int gpu_dot4_i8_packed(int a, int b, int acc) {
#if defined(PICOLM_NO_DP4A)
    const int8_t *a8 = (const int8_t *)&a;
    const int8_t *b8 = (const int8_t *)&b;
    return acc + (int)a8[0] * (int)b8[0]
               + (int)a8[1] * (int)b8[1]
               + (int)a8[2] * (int)b8[2]
               + (int)a8[3] * (int)b8[3];
#elif defined(__HIP_PLATFORM_AMD__)
#if defined(__gfx906__) || defined(__gfx908__) || defined(__gfx90a__) || \
    defined(__gfx940__) || defined(__gfx941__) || defined(__gfx942__) || \
    defined(__gfx1030__) || defined(__gfx1031__) || defined(__gfx1032__) || \
    defined(__gfx1100__) || defined(__gfx1101__) || defined(__gfx1102__) || \
    defined(__gfx1103__) || defined(__gfx1200__) || defined(__gfx1201__)
    return __builtin_amdgcn_sdot4(a, b, acc, false);
#elif defined(__gfx900__) || defined(__gfx909__) || defined(__gfx90c__) || \
      defined(__gfx1010__) || defined(__gfx1012__) || defined(__gfx1013__)
    /* GCN5 (Vega 10) and RDNA1: no V_DOT4_I32_I8 instruction. Emulate it
     * with the GCN asm llama.cpp uses for the same arches (ggml-cuda/
     * common.cuh ggml_cuda_dp4a): v_mul_i32_i24 with src_sel BYTE_0..3
     * sign-extends the selected byte for free as part of the operand, and
     * v_add3_u32 is a 3-input add. 7 VALU ops per 4-byte dot vs ~12+ from
     * the scalar C fallback, where the compiler emits explicit byte
     * extracts (s_bfe/shift+and) that the src selectors make unnecessary.
     *
     * Exactness: sext(byte) fits i24 by construction, |byte_a*byte_b| <=
     * 128*128 = 16384 < 2^22, so each v_mul_i32_i24 product is exact; the
     * two v_add3_u32 adds are plain i32 -- identical result to __dp4a. */
    int tmp1, tmp2;
    asm("\n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_0 src1_sel:BYTE_0 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_1 src1_sel:BYTE_1 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        v_mul_i32_i24 %1, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_2 src1_sel:BYTE_2 \n \
        v_mul_i32_i24 %2, sext(%3), sext(%4) dst_sel:DWORD dst_unused:UNUSED_PAD src0_sel:BYTE_3 src1_sel:BYTE_3 \n \
        v_add3_u32 %0, %1, %2, %0 \n \
        "
        : "+v"(acc), "=&v"(tmp1), "=&v"(tmp2)
        : "v"(a), "v"(b)
    );
    return acc;
#else
    const int8_t *a8 = (const int8_t *)&a;
    const int8_t *b8 = (const int8_t *)&b;
    return acc + (int)a8[0] * (int)b8[0]
               + (int)a8[1] * (int)b8[1]
               + (int)a8[2] * (int)b8[2]
               + (int)a8[3] * (int)b8[3];
#endif
#elif defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 610
    return __dp4a(a, b, acc);
#else
    const int8_t *a8 = (const int8_t *)&a;
    const int8_t *b8 = (const int8_t *)&b;
    return acc + (int)a8[0] * (int)b8[0]
               + (int)a8[1] * (int)b8[1]
               + (int)a8[2] * (int)b8[2]
               + (int)a8[3] * (int)b8[3];
#endif
}

#endif /* BACKEND_GPU_COMMON_CUH */
