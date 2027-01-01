// backend_gpu_host_core.cu - GPU initialization, memory, tensor, matmul, expert MLP
#include "backend_gpu_kernels.cuh"
/* y[s][o] = W[o] . x[s] for F32 W [O][I]: block s, x row in shared memory, warp per output,
 * double accumulation. */
__global__ void __launch_bounds__(256)
picolm_f32_gemm_rows(float *y, const float *x, const float *w, int I, int O, int xs, int ys) {
    extern __shared__ float xr[];
    const int s = (int)gpuBlockIdx_x, tid = (int)gpuThreadIdx_x, lane = tid & 31, warp = tid >> 5;
    const float4 *x4 = (const float4 *)(x + (size_t)s * xs);
    for (int i = tid; i < I / 4; i += 256) ((float4 *)xr)[i] = x4[i];
    gpuSyncthreads();
    for (int o = warp; o < O; o += 8) {
        const float4 *w4 = (const float4 *)(w + (size_t)o * I);
        /* double accumulation, as picolm_quant_matmul: router logits sit on
         * near-ties, and a float sum flips experts (PPL +0.2% on a Qwen MoE) */
        double a = 0.0;
        for (int i = lane; i < I / 4; i += 32) {
            const float4 wv = w4[i], xv = ((const float4 *)xr)[i];
            a += (double)(wv.x * xv.x) + (double)(wv.y * xv.y) + (double)(wv.z * xv.z) + (double)(wv.w * xv.w);
        }
        for (int m = 16; m > 0; m >>= 1) a += gpuShflXorSync(0xFFFFFFFFu, a, m);
        if (lane == 0) y[(size_t)s * ys + o] = (float)a;
    }
}

/* Upload IQ4_NL as is (no Q8_0 conversion): the VRAM-resident MoE experts,
 * which only the IQ expert kernels read. */
static int g_upload_native;
extern "C" void picolm_gpu_upload_native(int on) { g_upload_native = on; }

/* PICOLM_GPU_PROF hooks (implemented in backend_gpu_host_misc.cu). */
extern "C" int  picolm_gpu_prof_slot(const char *name);
extern "C" void picolm_gpu_prof_begin(int device);
extern "C" void picolm_gpu_prof_end(int slot);
extern "C" void picolm_gpu_launch_tmr_report(void);


/* Win32 API forward declarations for CUDA_DEVICE_MAX_CONNECTIONS env var
 * management on Windows. Avoids pulling in <windows.h> (min/max/byte macro
 * pollution) into a .cu file compiled by nvcc with CUDA/C++ headers.
 * kernel32.lib is part of MSVC's default link libraries. */
#ifdef _WIN32
extern "C" {
    __declspec(dllimport) unsigned long __stdcall
        GetEnvironmentVariableA(const char *, char *, unsigned long);
    __declspec(dllimport) int __stdcall
        SetEnvironmentVariableA(const char *, const char *);
}
#endif

/* Phase 8: forward declare for nvcc/MSVC cross-TU kernel launch.
 * The .cuh declaration isn't picked up by MSVC's C++ front-end. */
__global__ void picolm_q8_q8_matmul_imma_smw16(float *, const int8_t *, const float *,
                                                const void *, int, int, int, int, int);

/* PICOLM_GEMV_DBG: the layer whose decode/prefill pass is currently running.
 * Set by the layer loops in model_ssm.c purely so the GEMV debug line can be
 * attributed to a layer. Zero when nothing has set it. */
int picolm_gpu_dbg_layer = -1;
extern "C" void picolm_gpu_set_dbg_layer(int l) { picolm_gpu_dbg_layer = l; }

static void gpu_dispatch_print(const char *name) {
    /* Called on EVERY kernel launch (~350 per decode token). Only print when
     * PICOLM_DISPATCH is set to a non-zero value. Once all 64 slots are used
     * there is provably nothing left to print, so bail immediately instead of
     * running 64 strcmp()s per launch. This is not a micro optimisation: at
     * 350 launches/token the scan alone was measurable next to the launch cost. */
    const char *d = getenv("PICOLM_DISPATCH");
    if (!d || d[0] == '0') return;
    static char seen[64][64] = {0};
    static int  filled = 0;
    static int  full = 0;
    if (full) return;
    for (int i = 0; i < filled; i++) {
        if (strcmp(seen[i], name) == 0) return;
    }
    snprintf(seen[filled], 64, "%s", name);
    fprintf(stderr, "[GPU] kernel: %s\n", name);
    if (++filled == 64) full = 1;
}

/* Cached PICOLM_NO_IMMA check. getenv() is O(n) in env list and not
 * thread-safe on all platforms; cache the result on first call. */
static int picolm_gpu_no_imma(void) {
    static int cached = -1;
    if (cached < 0) cached = getenv("PICOLM_NO_IMMA") ? 1 : 0;
    return cached;
}

/* Same argument for the other per-launch switches. These are read on EVERY
 * matmul dispatch -- ~350 launches per decode token -- and MSVC's getenv()
 * walks the whole environment block with strcmp each time. Measured on the
 * 4090: ~71 us of host CPU per launch, of which these getenv() calls were the
 * dominant non-CUDA cost (a launch should be ~3-5 us). Cached once, exactly
 * like PICOLM_NO_IMMA above.
 *
 * None of these are expected to change at runtime; an env var that could be
 * toggled mid-process would be a different design. */
static int picolm_gpu_env_flag(const char *name) {
    return getenv(name) ? 1 : 0;
}
static int picolm_gpu_no_gemv(void) {
    static int cached = -1;
    if (cached < 0) cached = picolm_gpu_env_flag("PICOLM_NO_GEMV");
    return cached;
}

/* K-quant (and IQ6_K) decode GEMV for this type, 0 if none. These kernels
 * are plain CUDA (DP4A), no IMMA needed. */
static int kquant_which(gguf_type_t qt) {
    switch ((int)qt) {
    case GGUF_TYPE_Q2_K: return 2;
    case GGUF_TYPE_Q3_K: return 3;
    case GGUF_TYPE_Q4_K: return 4;
    case GGUF_TYPE_Q5_K: return 5;
    case GGUF_TYPE_Q6_K: return 6;
    case GGUF_TYPE_IQ6_K: return 141;
    /* IQ types with native GEMVs (picolm_iq_gemv_launch). Q8_K
     * activations for all of them; IQ4_NL (20) is NOT in this set --
     * its activation format is Q8_0, handled by iq4nl_gemv_dev. */
    case GGUF_TYPE_IQ4_K: return 139;
    case GGUF_TYPE_IQ5_K: return 140;
    case GGUF_TYPE_IQ4_XS: return 23;
    case GGUF_TYPE_IQ3_XXS: return 18;
    case GGUF_TYPE_IQ3_K: return 138;
    case GGUF_TYPE_IQ2_K: return 137;
    case GGUF_TYPE_IQ3_S: return 21;
    case GGUF_TYPE_IQ2_XS: return 17;
    case GGUF_TYPE_IQ2_S: return 22;
    case GGUF_TYPE_IQ2_XXS: return 16;
    case GGUF_TYPE_IQ1_S: return 19;
    /* IQ4_NL joins the GEMV set too, but its activation format is Q8_0
     * (32-value blocks), not Q8_K -- kquant_gemv_dev branches on it before
     * the Q8_K quantize. */
    case GGUF_TYPE_IQ4_NL: return 20;
    default: return 0;
    }
}
static int kquant_gemv_dev(gpu_device_ctx_t *ctx, picolm_gpu_tensor_t *t, float *y_dev,
                           const float *x_dev, int I, int O, int ys, int x_stride, int which, int quantize);
static int picolm_gpu_no_sm_imma(void) {
    static int cached = -1;
    if (cached < 0) cached = picolm_gpu_env_flag("PICOLM_NO_SM_IMMA");
    return cached;
}
/* Q8_0 prefill without IMMA: the DP4A GEMM, unless PICOLM_NO_Q8_DP4A asks
 * for the old tiled kernel (same output, bit for bit). CUDA only: the
 * kernel is written for 32-lane warps. */
/* PICOLM_NO_Q8_HMMA: on Volta, use the DP4A kernel instead of the tensor
 * core one for Q8_0 prefill. */
static int picolm_gpu_q8_hmma(void) {
    static int cached = -1;
    if (cached < 0) cached = !picolm_gpu_env_flag("PICOLM_NO_Q8_HMMA");
    return cached;
}
/* Q8_0 prefill via the DP4A GEMM. CUDA only (32-lane warps).
 *
 * NOTE this predicate does NOT look at the architecture, only the env flag.
 * Its callers all sit AFTER the has_imma branch, so on Turing/Ampere/Ada the
 * IMMA kernel returns first and this never fires -- correct, but only
 * positionally. Making it depend on the device keeps that true by
 * construction rather than by branch order. */
static int picolm_gpu_q8_dp4a(gpu_device_ctx_t *ctx) {
#ifdef __HIP__
    (void)ctx;
    return 0;
#else
    static int cached = -1;
    if (cached < 0) cached = !picolm_gpu_env_flag("PICOLM_NO_Q8_DP4A");
    return cached && ctx && !ctx->has_imma;
#endif
}

/* ================================================================
 * Q8_0 matmul kernel selection -- ONE place, used by all three callers
 * ================================================================
 *
 * The Q8_0 dispatch used to be written out three times:
 *     picolm_gpu_matmul()  (host pointers, does its own H2D/D2H)
 *     matmul_dev_impl()    (device pointers, no sync)
 *     imma_dev_q8()        (device pointers already quantised, used by the
 *                           fused QKV / gate-up paths)
 * with subtly different thresholds, and they had already drifted:
 *
 *     path            smw16          tiled fallback gate
 *     host            MISSING        S > 1
 *     dev             S>=32&&O>=16   S >= Q8_TILE_S   <- different!
 *     imma_dev_q8     S>=32&&O>=16   S >= Q8_TILE_S   <- different!
 *
 * The dev chains therefore sent every 2..31-row matmul to the SCALAR kernel
 * that the host chain happily ran tiled. That is a silent slowdown on the
 * hottest path in the backend, and exactly the class of bug the duplication
 * invites.
 *
 * Now: q8mm_pick() decides, q8mm_launch() launches. The callers pass the same
 * (xq, xd, weights, S, I, O, row_bytes, ys) they always had; only their
 * own scratch-buffer names differ, which is why the launcher takes those
 * directly rather than a ctx.
 *
 * Review concern #2 is also resolved here: picolm_gpu_q8_dp4a()'s
 * "!ctx->has_imma" precondition is tested INSIDE q8mm_pick(), which runs
 * before every branch, so reordering the chain can no longer silently
 * dead-code the DP4A path.
 */
typedef enum {
    Q8MM_GEMV = 0,      /* S==1 decode, warps cooperate on one row   */
    Q8MM_SMW16,         /* shared-memory staged IMMA, 32x16 tiles    */
    Q8MM_IMMA_W16,
    Q8MM_IMMA,
    Q8MM_HMMA,          /* Volta fp16 tensor cores                   */
    Q8MM_DP4A,          /* Volta/Pascal int8 dot                     */
    Q8MM_TILED,
    Q8MM_SCALAR
} q8mm_kind_t;

/* Pick the kernel. `allow_gemv` is false for the host path, which uploads its
 * activation panel once and always wants a tile kernel. */
static q8mm_kind_t q8mm_pick(gpu_device_ctx_t *ctx, int S, int O,
                             size_t row_bytes, int allow_gemv) {
    if (allow_gemv && S == 1 && O >= 1 && !picolm_gpu_no_gemv())
        return Q8MM_GEMV;

#ifndef __HIP__
    /* Shared-memory staged IMMA. Needs 544 B of dynamic shared memory and a
     * full 32-row tile to be worth the setup. */
    if (!picolm_gpu_no_sm_imma() && ctx->has_imma && !picolm_gpu_no_imma()
        && S >= 32 && O >= 16)
        return Q8MM_SMW16;
#endif
#if defined(PICOLM_IMMA_W16)
    if (ctx->has_imma && !picolm_gpu_no_imma() && S >= 16 && O >= 16)
        return Q8MM_IMMA_W16;
#endif
    if (ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8)
        return Q8MM_IMMA;
    if (S > 1 && ctx->has_hmma && picolm_gpu_q8_hmma())
        return Q8MM_HMMA;
    if (S > 1 && picolm_gpu_q8_dp4a(ctx))
        return Q8MM_DP4A;
    /* S > 1, not S >= Q8_TILE_S: the tiled kernel handles short batches fine
     * and the scalar kernel is much slower. This is the threshold the host
     * chain always used; the dev chains were the ones that disagreed. */
    if (S > 1 && row_bytes + 2048 <= 49152)
        return Q8MM_TILED;
    return Q8MM_SCALAR;
}

/* Launch the chosen kernel. Returns 0 if the launch itself failed, so the
 * callers can fall through to what they did before. */
static int q8mm_launch(q8mm_kind_t kind, gpu_device_ctx_t *ctx,
                       float *y, const int8_t *xq, const float *xd,
                       const picolm_gpu_tensor_t *t, int S, int I, int O,
                       int row_bytes, int ys) {
    switch (kind) {
    case Q8MM_SMW16: {
        gpu_dispatch_print("matmul_imma_smw16");
        dim3 grid((unsigned)((O + 15) / 16), (unsigned)((S + 31) / 32));
        int smem = 16 * GPU_BLOCK_Q8_0_SIZE;
        picolm_q8_q8_matmul_imma_smw16<<<grid, 64, smem, ctx->stream>>>(
            y, xq, xd, t->weights, S, I, O, row_bytes, ys);
        break;
    }
#if defined(PICOLM_IMMA_W16)
    case Q8MM_IMMA_W16: {
        gpu_dispatch_print("matmul_imma_w16");
        dim3 grid((unsigned)((O + 15) / 16), (unsigned)((S + 15) / 16));
        picolm_q8_q8_matmul_imma_w16<<<grid, 32, 0, ctx->stream>>>(
            y, xq, xd, t->weights, S, I, O, row_bytes, ys);
        break;
    }
#endif
    case Q8MM_IMMA: {
        gpu_dispatch_print("matmul_imma");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q8_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            y, xq, xd, t->weights, S, I, O, row_bytes, ys);
        break;
    }
    case Q8MM_HMMA: {
        gpu_dispatch_print("matmul_hmma");
        dim3 grid((unsigned)((O + 63) / 64), (unsigned)((S + 127) / 128));
        /* A short chunk (one 128-token tile) leaves O/64 blocks, too few
         * for the card: split I across ~320 blocks, >= 16 Q8_0 blocks each.
         * Cydonia-24B, 27 tokens: the matmuls ran at ~110 GB/s. */
        int splits = 1;
        const unsigned nb = grid.x * grid.y;
        if (nb < 320) {
            splits = (int)((320 + nb - 1) / nb);
            if (splits > I / 32 / 16) splits = I / 32 / 16;
            if (splits < 1) splits = 1;
        }
        if (splits > 1 && reserve(&ctx->splitk, &ctx->splitk_cap, (size_t)splits * S * O * sizeof(float))) {
            grid.z = (unsigned)splits;
            picolm_q8_q8_matmul_hmma<<<grid, 128, 0, ctx->stream>>>(
                ctx->splitk, xq, xd, t->weights, S, I, O, row_bytes, O);
            const size_t n = (size_t)S * O;
            picolm_splitk_reduce<<<(unsigned)((n + 255) / 256 < 1024 ? (n + 255) / 256 : 1024), 256, 0, ctx->stream>>>(
                y, ctx->splitk, splits, S, O, ys);
            break;
        }
        picolm_q8_q8_matmul_hmma<<<grid, 128, 0, ctx->stream>>>(
            y, xq, xd, t->weights, S, I, O, row_bytes, ys);
        break;
    }
    case Q8MM_DP4A: {
        gpu_dispatch_print("matmul_dp4a");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 7) / 8));
        picolm_q8_q8_matmul_dp4a<<<grid, 256, 0, ctx->stream>>>(
            y, xq, xd, t->weights, S, I, O, row_bytes, ys);
        break;
    }
    case Q8MM_TILED: {
        gpu_dispatch_print("matmul_tiled");
        dim3 grid((unsigned)O, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
        picolm_q8_q8_matmul_tiled<<<grid, 256, (unsigned)row_bytes, ctx->stream>>>(
            y, xq, xd, t->weights, S, I, O, row_bytes, ys);
        break;
    }
    case Q8MM_SCALAR: {
        gpu_dispatch_print("matmul_scalar");
        dim3 grid((unsigned)O, (unsigned)S);
        picolm_q8_q8_matmul<<<grid, 256, 0, ctx->stream>>>(
            y, xq, xd, t->weights, S, I, O, row_bytes, ys);
        break;
    }
    case Q8MM_GEMV:
    default:
        return 0;   /* callers handle GEMV themselves (needs its own args) */
    }
    return gpu_ok(gpuGetLastError(), "q8 matmul launch");
}

static int picolm_gpu_force_f32(void) {
    static int cached = -1;
    if (cached < 0) cached = picolm_gpu_env_flag("PICOLM_FORCE_F32_MATMUL");
    return cached;
}
static int picolm_gpu_no_fused_qkv(void) {
    static int cached = -1;
    if (cached < 0) cached = picolm_gpu_env_flag("PICOLM_NO_FUSED_QKV");
    return cached;
}

gpu_device_ctx_t g_gpu_ctx[PICOLM_GPU_MAX_DEVICES];
int g_nctx;

/* Last device passed to gpuSetDevice() through select_ctx(). See the comment
 * on select_ctx() in backend_gpu_common.cuh for why this is cached. Any code
 * that calls gpuSetDevice() directly must reset this to -1. */
int g_gpu_selected_device = -1;

/* Mutex protecting g_gpu_ctx scratch buffer resize (reserve/reserve_pinned). */
#ifdef _WIN32
SRWLOCK g_resize_mutex = SRWLOCK_INIT;
#else
pthread_mutex_t g_resize_mutex = PTHREAD_MUTEX_INITIALIZER;
#endif

/* Grow-only device buffer helper, mirroring model.c ssm_mm_alloc /
 * the existing g_ssm_mm_*_dev pattern used for the decode-path GPU
 * matmul scratch buffers. The batched SSM prefill wrappers below
 * (conv1d_batch, l2norm_batch, vecdot_batch, prefill_gated_norm,
 * chunked_recurrence) originally did a fresh gpuMalloc/gpuFree on
 * EVERY call -- since ssm_prefill_layer runs once per layer, that
 * is 30-40 cudaMalloc/cudaFree pairs per layer, ~1500-2000 per
 * prompt for a typical model. Profiling showed cudaMalloc alone
 * costing multiple seconds (individual calls up to several hundred
 * ms, consistent with allocator fragmentation from repeated alloc/
 * free of varying sizes) and cudaMemcpy costing tens of seconds
 * (individual calls blocking for seconds, consistent with waiting
 * behind queued work rather than pure PCIe transfer time) --
 * exactly what shows up in perf as unresolved 0x... addresses
 * inside the driver. Buffers allocated via this helper are grown
 * as needed and never freed until the device changes, eliminating
 * that overhead from the hot path entirely. */

int ssm_batch_scratch_ensure(void **buf, size_t *cap, size_t need) {
    if (*buf && *cap >= need) return 1;
    if (*buf) { gpuDeviceSynchronize(); gpuFree(*buf); *buf = NULL; *cap = 0; }
    if (!gpu_ok(gpuMalloc(buf, need), "ssm batch scratch grow")) {
        { size_t fb=0,tb=0; gpuMemGetInfo(&fb,&tb);
          fprintf(stderr,"[GPU] ssm_batch_scratch_ensure OOM: need=%zu KB, gpu_free=%.1f MB, gpu_total=%.1f MB\n",
              need/1024, fb/(1024.0*1024), tb/(1024.0*1024)); }
        *cap = 0; return 0;
    }
    *cap = need;
    return 1;
}

int reserve(float **ptr, size_t *cap, size_t bytes) {
    gpu_mutex_lock();
    if (*cap >= bytes) { gpu_mutex_unlock(); return 1; }
    if (*ptr) { gpuDeviceSynchronize(); gpuFree(*ptr); }
    *ptr = NULL; *cap = 0;
    /* Use device memory for scratch buffers.
     * cpu writes via explicit cudaMemcpyAsync H2D, gpu reads from device mem,
     * gpu writes to device mem, then cpu reads via explicit cudaMemcpyAsync D2H.
     * This avoids cudaMallocManaged page-fault overhead and err=1 issues
     * seen on GB10 (sm_121) with CUDA 13.0 where managed memory mixed with
     * device memory in kernel arguments causes cudaErrorInvalidValue on first
     * kernel launches. */
    gpuError_t err = gpuMalloc(ptr, bytes);
    if (!gpu_ok(err, "scratch allocation")) {
        { size_t fb=0,tb=0; gpuMemGetInfo(&fb,&tb);
          fprintf(stderr,"[GPU] reserve OOM: need=%zu KB, gpu_free=%.1f MB, gpu_total=%.1f MB\n",
              bytes/1024, fb/(1024.0*1024), tb/(1024.0*1024)); }
        gpu_mutex_unlock();
        return 0;
    }
    /* Zero-init: GB10 cudaMalloc returns stale VRAM contents causing
     * non-determinism in kernels that read before writing all elements. */
    if (*ptr) gpuMemset(*ptr, 0, bytes);
    *cap = bytes;
    gpu_mutex_unlock();
    return 1;
}

PICOLM_UNUSED int reserve_pinned(float **ptr, size_t *cap, size_t bytes) {
    gpu_mutex_lock();
    if (*cap >= bytes) { gpu_mutex_unlock(); return 1; }
    if (*ptr) gpuFreeHost(*ptr);
    *ptr = NULL; *cap = 0;
    if (!gpu_ok(gpuMallocHost(ptr, bytes), "pinned staging allocation")) {
        gpu_mutex_unlock();
        return 0;
    }
    *cap = bytes;
    gpu_mutex_unlock();
    return 1;
}

/* Reserve int8_t device buffer (for Q8_0 quantized activations) */
int reserve_i8(int8_t **ptr, size_t *cap, size_t bytes) {
    gpu_mutex_lock();
    if (*cap >= bytes) { gpu_mutex_unlock(); return 1; }
    /* MUST synchronize with GPU before freeing, otherwise a kernel
     * launched on ctx->stream may still be reading from the old buffer
     * when gpuFree releases it. This causes non-deterministic memory
     * corruption that varies across runs. */
    if (*ptr) { gpuDeviceSynchronize(); gpuFree(*ptr); }
    *ptr = NULL; *cap = 0;
    gpuError_t err = gpuMalloc(ptr, bytes);
    if (!gpu_ok(err, "int8 scratch allocation")) {
        { size_t fb=0,tb=0; gpuMemGetInfo(&fb,&tb);
          fprintf(stderr,"[GPU] reserve_i8 OOM: need=%zu KB, gpu_free=%.1f MB, gpu_total=%.1f MB\n",
              bytes/1024, fb/(1024.0*1024), tb/(1024.0*1024)); }
        gpu_mutex_unlock();
        return 0;
    }
    *cap = bytes;
    gpu_mutex_unlock();
    return 1;
}

/* Forward declarations for CPU dequant/quant functions (from quant.c).
 * These are extern "C" in quant.c, linked from the .cu object file. */
extern void dequantize_row_q2_K(const void *, float *, int);
extern void dequantize_row_q3_K(const void *, float *, int);
extern void dequantize_row_q4_K(const void *, float *, int);
extern void dequantize_row_q5_K(const void *, float *, int);
extern void dequantize_row_q6_K(const void *, float *, int);
extern void dequantize_row_iq4_nl(const void *, float *, int);
extern void quantize_row_q8_0(const float *, void *, int);

/* ---- Public API ---- */

extern "C"
int picolm_gpu_init(const int *devices, int count) {
    int available = 0;
    if (!devices || count < 1 || count > PICOLM_GPU_MAX_DEVICES) return 0;
#ifndef __HIP__
    /* Windows WDDM: On Windows, the default-stream gpuMemcpy() may return
     * before the data is actually readable by device kernels on ctx->stream.
     * The host-path matmul (picolm_gpu_matmul) works around this with explicit
     * gpuDeviceSynchronize() after each H2D. For safety, also reduce the
     * number of hardware work queues to 1 for more deterministic scheduling.
     *
     * On Windows: _putenv_s() crashes because this TU (compiled by nvcc/MSVC)
     * may use a different CRT instance than the one the CUDA driver queries
     * getenv() through. Mixing CRT-owned environment blocks corrupts the
     * process env block. SetEnvironmentVariableA writes the OS-level process
     * environment block directly, visible to all CRTs and the CUDA driver.
     * We forward-declare the Win32 APIs to avoid pulling in <windows.h>
     * (min/max/byte macro pollution) into a .cu file with CUDA/C++ headers.
     * See also: picolm.c uses the same SetEnvironmentVariableA pattern. */
#ifdef _WIN32
    {
        char existing[8];
        if (GetEnvironmentVariableA("CUDA_DEVICE_MAX_CONNECTIONS", existing, sizeof(existing)) == 0) {
            SetEnvironmentVariableA("CUDA_DEVICE_MAX_CONNECTIONS", "1");
        }
    }
#else
    setenv("CUDA_DEVICE_MAX_CONNECTIONS", "1", 0);
#endif
#endif
    if (!gpu_ok(gpuGetDeviceCount(&available), "device discovery")) return 0;
    g_nctx = 0;
    for (int i = 0; i < count; i++) {
        int device = devices[i];
        if (device < 0 || device >= available) {
            fprintf(stderr, "[GPU] invalid device %d (available: 0..%d)\n", device, available - 1);
            g_nctx = 0; return 0;
        }
        if (find_ctx(device)) {
            fprintf(stderr, "[GPU] duplicate device %d\n", device);
            g_nctx = 0; return 0;
        }
        gpu_device_ctx_t *ctx = &g_gpu_ctx[g_nctx];
        memset(ctx, 0, sizeof(*ctx));
        ctx->device = device;
        if (!select_ctx(ctx)) { g_nctx = 0; return 0; }
        gpuDeviceProp prop;
        if (!gpu_ok(gpuGetDeviceProperties(&prop, device), "device properties")) {
            g_nctx = 0; return 0;
        }
        ctx->compute_major = prop.major;
        ctx->compute_minor = prop.minor;
#ifdef __HIP__
        ctx->has_imma = 0;  /* HIP: no NVIDIA PTX IMMA support */
#else
        ctx->has_imma = (prop.major >= 8);  /* NVIDIA: Turing+ sm_80 */
        ctx->has_hmma = (prop.major == 7 && prop.minor == 0);  /* Volta */
#endif
        if (!gpu_ok(gpuStreamCreateWithFlags(&ctx->stream,
#ifdef __HIP__
                                              hipStreamNonBlocking
#else
                                              cudaStreamNonBlocking
#endif
                                              ), "stream creation")) {
            g_nctx = 0; return 0;
        }
        /* On Windows WDDM, force CUDA context creation early to avoid TDR timeout */
        { void *tmp; if (gpuMalloc(&tmp, 256) == gpuSuccess) gpuFree(tmp); }

        g_nctx++;
        fprintf(stderr, "[GPU] device %d: %s, %.1f GB VRAM, sm_%d%d\n",
                device, prop.name, prop.totalGlobalMem / 1e9,
                prop.major, prop.minor);
    }
    return 1;
}

extern "C"
void picolm_gpu_shutdown(void) {
    /* Resolve and print PICOLM_GPU_PROF totals before tearing anything down. */
    { extern void picolm_gpu_prof_report(void); picolm_gpu_prof_report(); }
    { picolm_gpu_launch_tmr_report(); }
    /* Free KV cache allocations */
    picolm_gpu_kv_free();
    /* Free pipeline buffers */
    picolm_gpu_pipeline_free();
    for (int i = 0; i < g_nctx; i++) {
        gpu_device_ctx_t *ctx = &g_gpu_ctx[i];
        if (!select_ctx(ctx)) continue;
        /* Free cached RMSNorm weights */
        for (int j = 0; j < ctx->rmsnorm_w_n; j++) {
            if (ctx->rmsnorm_w_dev[j]) gpuFree(ctx->rmsnorm_w_dev[j]);
        }
        ctx->rmsnorm_w_n = 0;
        if (ctx->x) gpuFree(ctx->x);
        if (ctx->y) gpuFree(ctx->y);
        if (ctx->gate) gpuFree(ctx->gate);
        if (ctx->up) gpuFree(ctx->up);
        if (ctx->q8_xq) gpuFree(ctx->q8_xq);
        if (ctx->q8_xd) gpuFree(ctx->q8_xd);
        if (ctx->host_x) gpuFreeHost(ctx->host_x);
        if (ctx->host_y) gpuFreeHost(ctx->host_y);
        if (ctx->stream) gpuStreamDestroy(ctx->stream);
        ctx->x = ctx->y = ctx->gate = ctx->up = NULL;
        ctx->q8_xq = NULL;
        ctx->q8_xd = NULL;
        ctx->host_x = ctx->host_y = NULL;
        ctx->x_cap = ctx->y_cap = ctx->gate_cap = ctx->up_cap = 0;
        ctx->q8_xq_cap = ctx->q8_xd_cap = 0;
        ctx->host_x_cap = ctx->host_y_cap = 0;
        ctx->stream = NULL;
    }
    g_nctx = 0;
}

extern "C"
int picolm_gpu_device_count(void) { return g_nctx; }

extern "C"
int picolm_gpu_device_at(int index) {
    return index >= 0 && index < g_nctx ? g_gpu_ctx[index].device : -1;
}

extern "C"
int picolm_gpu_mem_info(int device, size_t *free_bytes, size_t *total_bytes) {
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!free_bytes || !total_bytes || !select_ctx(ctx)) return 0;
    size_t fb = 0, tb = 0;
    return gpu_ok(gpuMemGetInfo(&fb, &tb), "memory info") && (*free_bytes = fb, *total_bytes = tb, 1);
}

/* Map GGUF_TYPE to block size and values per block.
 * F32 (0), F16 (1), BF16 (30): no blocks, each is an individual element.
 *
 * IMPORTANT: When adding a new quantization format, this function MUST be
 * updated, or GPU tensor uploads will silently fail (return 0 from
 * gguf_block_size -> upload function returns 0 -> NULL weight pointers ->
 * garbled GPU output). See also picolm_quant_matmul kernel switch and
 * picolm_gpu_upload_f32 for F32 tensors. */
static int gguf_block_size(gguf_type_t qtype) {
    switch (qtype) {
    case 0:  return 0;    /* F32: no blocks */
    case 1:  return 0;    /* F16: no blocks */
    case 30: return 0;    /* BF16: no blocks */
    case 2:  return 18;   /* Q4_0: 18 bytes per 32 values */
    case 3:  return 20;   /* Q4_1: 20 bytes per 32 values */
    case 8:  return GPU_BLOCK_Q8_0_SIZE; /* Q8_0: 34 bytes per 32 values */
    case 10: return 84;    /* Q2_K: 84 bytes per 256 values */
    case 11: return GPU_BLOCK_Q3_K_SIZE;  /* Q3_K: 110 bytes per 256 values */
    case 12: return GPU_BLOCK_Q4_K_SIZE;  /* Q4_K: 144 bytes per 256 values */
    case 13: return GPU_BLOCK_Q5_K_SIZE;  /* Q5_K: 176 bytes per 256 values */
    case 14: return GPU_BLOCK_Q6_K_SIZE;  /* Q6_K: 210 bytes per 256 values */
    case 20: return 18;   /* IQ4_NL: 18 bytes per 32 values (LUT-based, same layout as Q4_0) */
    case 41: return 18;   /* Q1_0: 18 bytes per 128 values */
    case 42: return 34;   /* Q2_0: 34 bytes per 128 values */
    case 133: return 26;  /* Q6_0: 26 bytes per 32 values (F16 d + 8 qh + 16 qs) */
    case 6:  return 22;   /* Q5_0: 22 bytes per 32 values (F16 d + 4 qh + 16 qs) */
    case 7:  return 24;   /* Q5_1: 24 bytes per 32 values (F16 d, m + 4 qh + 16 qs) */
    /* Q8_0_R8 is 8 rows interleaved into 272 bytes, i.e. 34 bytes per row per
     * 32 values -- the same per-row density as Q8_0. It has no native GPU
     * kernel; picolm_gpu_tensor_upload repacks it to Q8_0 on the way in (see
     * the Q8_0_R8 branch there), so it runs the ordinary Q8_0 kernels. */
    case 203: return 34;
    case 141: return GPU_BLOCK_IQ6_K_SIZE; /* IQ6_K: 212 bytes per 256 values */
    case 139: return 144;  /* IQ4_K: d(2)+extra(2)+scales_h(4)+scales_l(8)+qs(128) per 256 */
    case 140: return 176;  /* IQ5_K: d(2)+extra(2)+scales_h(4)+scales_l(8)+qs(128)+qh(32) per 256 */
    case 18: return 98;    /* IQ3_XXS: d(2)+qs(96) per 256 -- 64 grid + 32 scale/sign */
    case 23: return 136;  /* IQ4_XS: d(2)+scales_h(2)+scales_l(4)+qs(128) per 256 */
    case 138: return 110; /* IQ3_K: d(2)+extra(2)+scales_h(2)+scales_l(8)+qs(64)+qh(32) per 256 */
    case 137: return 76;  /* IQ2_K: d(2)+extra(2)+scales(8)+qs(64) per 256 */
    case 21: return 110;  /* IQ3_S: d(2)+qs(64)+qh(8)+signs(32)+scales(4) per 256 */
    case 17: return 74;   /* IQ2_XS: d(2)+qs[32]u16(64)+scales(8) per 256 */
    case 22: return 82;   /* IQ2_S: d(2)+qs(64)+qh(8)+scales(8) per 256 */
    case 16: return 66;   /* IQ2_XXS: d(2)+qs[32]u16(64) per 256 */
    case 19: return 50;   /* IQ1_S: d(2)+qs(32)+qh[8]u16(16) per 256 */
    default: return 0;
    }
}

/* ---- Layer weight stash (GLM-5 -ngl streaming) ----
 *
 * When a stash is bound, picolm_gpu_tensor_upload() carves the device memory of
 * its uploads out of one reusable buffer instead of gpuMalloc()ing each tensor,
 * so a layer's weights can be streamed through the GPU for one prefill chunk
 * (-ngl 0: no resident layers; -ngl N: layers [N, n) streamed) and discarded by
 * the next bound layer. The tensor structs are ordinary picolm_gpu_tensor_t
 * with tracked = 0; the caller frees only the struct (the memory is the
 * stash's). Not thread safe: one binding at a time (the prefill orchestrator). */
static uint8_t *g_stash_base;
static size_t   g_stash_cap, g_stash_off;
static int      g_stash_on, g_stash_overflow;
static gpuStream_t g_stash_stream;
extern "C" void picolm_gpu_stash_begin(void *base, size_t bytes, int device) {
    g_stash_base = (uint8_t *)base; g_stash_cap = bytes; g_stash_off = 0;
    g_stash_on = 1; g_stash_overflow = 0;
    gpu_device_ctx_t *ctx = find_ctx(device);
    g_stash_stream = ctx ? ctx->stream : (gpuStream_t)0;
}
extern "C" size_t picolm_gpu_stash_used(void) {
    return g_stash_off;
}
extern "C" int picolm_gpu_stash_overflowed(void) {
    return g_stash_overflow;
}
extern "C" void picolm_gpu_stash_end(void) {
    g_stash_on = 0; g_stash_base = NULL; g_stash_cap = 0; g_stash_off = 0;
}
/* Device pointer for `bytes` of a tensor upload: from the stash when bound
 * (H2D on the default stream), else a fresh gpuMalloc + copy. */
static int g5u_tensor_mem(void **dev, const void *src, size_t bytes, const char *what) {
    if (g_stash_on) {
        const size_t off = (g_stash_off + 255) & ~(size_t)255;
        if (off + bytes > g_stash_cap) {
            if (!g_stash_overflow++)
                fprintf(stderr, "[GPU] stash too small: %s needs %zu bytes, %zu left of %zu\n",
                        what, bytes, g_stash_cap > off ? g_stash_cap - off : 0, g_stash_cap);
            g_stash_overflow = 1;
            return 0;
        }
        *dev = g_stash_base + off;
        g_stash_off = off + bytes;
        /* Ordered on the device stream the prefill's kernels use: the default
         * stream does NOT order against ctx->stream (cudaStreamNonBlocking), so
         * a blocking gpuMemcpy() could overwrite the previous layer's weights
         * while its kernels were still reading them. */
        return gpu_ok(gpuMemcpyAsync(*dev, src, bytes, gpuMemcpyHostToDevice, g_stash_stream), what);
    }
    if (!gpu_ok(gpuMalloc(dev, bytes), what)) return 0;
    if (!gpu_ok(gpuMemcpy(*dev, src, bytes, gpuMemcpyHostToDevice), what)) {
        gpuFree(*dev); *dev = NULL; return 0;
    }
    return 1;
}
/* Release a tensor's memory unless it lives in the stash (then only the
 * struct is freed). For the stash views picolm_gpu_tensor_free(t) is NOT
 * called: it would gpuFree() the stash pointer. */
extern "C" void picolm_gpu_stash_view_free(picolm_gpu_tensor_t *t) {
    if (!t) return;
    free(t);
}

extern "C"
int picolm_gpu_tensor_upload(void **tensor,
                              const void *weights,
                              gguf_type_t qtype, int I, int O, int device) {
    if (!tensor || !weights || I < 1 || O < 1) return 0;
    picolm_gpu_tensor_t **tp = (picolm_gpu_tensor_t **)tensor;
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    int bs = gguf_block_size(qtype);
    if (!bs && qtype != 0 && qtype != 1 && qtype != 30) {
        fprintf(stderr, "[GPU] upload FAIL: unsupported quantization type %d (I=%d O=%d)\n"
                "  FIX: add case %d: return <block_size>; to gguf_block_size() in backend_gpu_host_core.cu\n"
                "  Also: add dequant case to picolm_quant_matmul in backend_gpu_kernels.cu\n",
                (int)qtype, I, O, (int)qtype);
        return 0;
    }
    if (*tp) return 1; /* idempotent */

    /* Compute row bytes */
    size_t row_bytes;
    int vals_per_block;
    if (qtype == 0) {
        row_bytes = (size_t)I * sizeof(float);
        vals_per_block = 1;
    } else if (qtype == 1 || qtype == 30) {
        row_bytes = (size_t)I * sizeof(uint16_t);
        vals_per_block = 1;
    } else if (qtype == 10 || qtype == 11 || qtype == 12 || qtype == 13 || qtype == 14 || qtype == 141 ||
               qtype == 139 || qtype == 140 || qtype == 18 || qtype == 23 || qtype == 138 || qtype == 137 ||
               qtype == 21 || qtype == 17 || qtype == 22 || qtype == 16 || qtype == 19) {
        vals_per_block = 256;
        row_bytes = (size_t)((I + vals_per_block - 1) / vals_per_block) * bs;
    } else if (qtype == 41 || qtype == 42) {
        vals_per_block = 128;
        row_bytes = (size_t)((I + vals_per_block - 1) / vals_per_block) * bs;
    } else {
        vals_per_block = 32;
        row_bytes = (size_t)((I + vals_per_block - 1) / vals_per_block) * bs;
    }
    /* Q8_0_R8 -> Q8_0 repack on upload.
     *
     * block_q8_0_r8 is 272 bytes: uint16 d[8] then int8 qs[256] holding 8 rows
     * of 32 values interleaved. The GPU has no _R8 kernel and does not need
     * one: the CPU keeps using the interleaved form (its AVX2/VNNI GEMV wants
     * it), while the GPU gets plain Q8_0 and runs the existing kernels, so a
     * mixed model like IQ6_K + Q8_0_R8 gets the CPU fast path AND full GPU
     * coverage instead of the whole pipeline being vetoed as "unsupported".
     *
     * The conversion is a pure permutation -- no arithmetic, and d is already
     * FP16 exactly as block_q8_0 stores it. Per row r, the 32 int8 values are
     *   qs[m]      = b->qs[32*l + 4*r + i]        m = 4*l + i,      l<4, i<4
     *   qs[m + 16] = b->qs[32*l + 4*r + i + 128]  (same l, i)
     * which is what dequantize_row_q8_0_r8_single() reads. */
    if (qtype == 203) {
        if ((I % 32) != 0) return 0;
        const int nb = I / 32;                    /* _R8 blocks per row */
        size_t out_row_bytes = (size_t)nb * 34;   /* block_q8_0 row */
        size_t out_total = out_row_bytes * (size_t)O;
        uint8_t *packed = (uint8_t *)malloc(out_total);
        if (!packed) return 0;
        const uint8_t *src = (const uint8_t *)weights;
        /* one physical _R8 group covers 8 logical rows */
        for (int og = 0; og < (O + 7) / 8; og++) {
            for (int r = 0; r < 8; r++) {
                const int row = og * 8 + r;
                if (row >= O) break;
                for (int ib = 0; ib < nb; ib++) {
                    const uint8_t *b = src + ((size_t)og * nb + ib) * 272;
                    uint8_t *o = packed + (size_t)row * out_row_bytes + (size_t)ib * 34;
                    uint16_t d = (uint16_t)(b[2*r] | ((uint16_t)b[2*r + 1] << 8));
                    o[0] = (uint8_t)(d & 0xFF);
                    o[1] = (uint8_t)(d >> 8);
                    const uint8_t *q = b + 16;
                    for (int l = 0; l < 4; l++) {
                        for (int i = 0; i < 4; i++) {
                            o[2 + 4*l + i]      = (uint8_t)q[32*l + 4*r + i];
                            o[2 + 4*l + i + 16] = (uint8_t)q[32*l + 4*r + i + 128];
                        }
                    }
                }
            }
        }
        picolm_gpu_tensor_t *tr = (picolm_gpu_tensor_t *)calloc(1, sizeof(*tr));
        if (!tr) { free(packed); return 0; }
        tr->qtype = (gguf_type_t)8;              /* now ordinary Q8_0 */
        tr->I = I; tr->O = O; tr->device = device;
        tr->row_bytes = out_row_bytes;
        tr->block_size = 34;
        if (!g5u_tensor_mem(&tr->weights, packed, out_total, "tensor upload (q8_0_r8 repack)")) {
            free(packed); if (!g_stash_on && tr->weights) gpuFree(tr->weights); free(tr); return 0;
        }
        free(packed);
        tr->zero_copy = 0;
        tr->tracked = g_stash_on ? 0 : 1;   /* stash views are not tracked: the memory is the stash's */
        if (!g_stash_on) { ctx->tensor_count++;
        ctx->tensor_bytes += out_total; }
        {
            static int r8_print = 1;
            if (r8_print) {
                r8_print = 0;
                fprintf(stderr, "[GPU] upload: Q8_0_R8 (type 203) repacked to Q8_0 "
                                "(%d rows x %d blocks, %zu MB) -- CPU keeps the _R8 form\n",
                        O, nb, out_total / (1024*1024));
            }
        }
        *tp = tr;
        return 1;
    }

    size_t total = row_bytes * (size_t)O;

    picolm_gpu_tensor_t *t = (picolm_gpu_tensor_t *)calloc(1, sizeof(*t));
    if (!t) return 0;
    t->qtype = qtype; t->I = I; t->O = O; t->device = device;
    t->row_bytes = row_bytes; t->block_size = bs;

    /* Native K-quant upload path. All K-quant types (Q2_K through Q6_K)
     * use native IMMA fast path when eligible. Fall back to scalar
     * dequant when IMMA cannot fire (small S/O, non-256-aligned I). */
    if ((qtype == 10 || qtype == 11 || qtype == 12 || qtype == 13 || qtype == 14 || qtype == 141 || qtype == 140 || qtype == 139 || qtype == 18 || qtype == 23 || qtype == 138 || qtype == 137 || qtype == 21 || qtype == 17 || qtype == 16 || qtype == 19 || qtype == 22 || qtype == 20) && (I % 256) == 0 && O >= 8) {
        size_t blk_size = (qtype == 141) ? GPU_BLOCK_IQ6_K_SIZE :
                          (qtype == 139) ? 144 :
                          (qtype == 140) ? 176 :
                          (qtype == 18) ? 98 :
                          (qtype == 23) ? 136 :
                          (qtype == 138) ? 110 :
                          (qtype == 137) ? 76 :
                          (qtype == 21) ? 110 :
                          (qtype == 17) ? 74 :
                          (qtype == 22) ? 82 :
                          (qtype == 16) ? 66 :
                          (qtype == 19) ? 50 :
                          (qtype == 20) ? 144 :  /* IQ4_NL: 8 blocks x 18 bytes per 256 */
                          (qtype == 14) ? GPU_BLOCK_Q6_K_SIZE :
                          (qtype == 13) ? GPU_BLOCK_Q5_K_SIZE :
                          (qtype == 12) ? GPU_BLOCK_Q4_K_SIZE :
                          (qtype == 11) ? GPU_BLOCK_Q3_K_SIZE :
                                          GPU_BLOCK_Q2_K_SIZE;
        size_t qk_total = (size_t)I / 256 * blk_size * (size_t)O;
        if (!g5u_tensor_mem(&t->weights, weights, qk_total, "tensor upload (qk)")) {
            if (!g_stash_on && t->weights) gpuFree(t->weights); free(t); return 0;
        }
        t->qtype = (gguf_type_t)qtype;
        t->block_size = blk_size;
        t->row_bytes = (size_t)I / 256 * blk_size;
        t->zero_copy = 0;
        t->tracked = g_stash_on ? 0 : 1;   /* stash views are not tracked: the memory is the stash's */
        if (!g_stash_on) { ctx->tensor_count++;
        ctx->tensor_bytes += qk_total; }
        {
            static int first_print = 1;
            if (first_print) {
                const char *qname = (qtype == 10) ? "Q2_K" :
                                    (qtype == 11) ? "Q3_K" :
                                    (qtype == 12) ? "Q4_K" :
                                    (qtype == 13) ? "Q5_K" :
                                    (qtype == 139) ? "IQ4_K" :
                                    (qtype == 140) ? "IQ5_K" :
                                    (qtype == 18) ? "IQ3_XXS" :
                                    (qtype == 23) ? "IQ4_XS" :
                                    (qtype == 138) ? "IQ3_K" :
                                    (qtype == 137) ? "IQ2_K" :
                                    (qtype == 21) ? "IQ3_S" :
                                    (qtype == 17) ? "IQ2_XS" :
                                    (qtype == 22) ? "IQ2_S" :
                                    (qtype == 16) ? "IQ2_XXS" :
                                    (qtype == 19) ? "IQ1_S" :
                                    (qtype == 20) ? "IQ4_NL" :
                                    (qtype == 141) ? "IQ6_K" : "Q6_K";
                /* Check if IMMA is available on this GPU */
                const char *path = "GPU dequant + IMMA";
                if (!ctx->has_imma) path = "GPU dequant (no IMMA, scalar fallback)";
                fprintf(stderr,
                    "[GPU] upload mode: %s native (%s, %zu MB)\n",
                    qname, path, qk_total / (1024*1024));
                first_print = 0;
            }
        }
        *tp = t;
        return 1;
    }
    if (qtype == 10 || qtype == 11 || qtype == 12 || qtype == 13 || qtype == 14) {
        /* Fallback for K-quantized types when native path unavailable:
         * dequant to F32, requant to Q8_0 */
        float *f32_buf = (float *)calloc(I * O, sizeof(float));
        if (!f32_buf) { gpuFree(t->weights); free(t); return 0; }

        /* Dequant each row */
        int nb = I / 256;
        int blk_bytes;
        if (qtype == 10) blk_bytes = 84;
        else if (qtype == 11) blk_bytes = 110;
        else if (qtype == 12) blk_bytes = 144;
        else if (qtype == 13) blk_bytes = 176;
        else blk_bytes = 210; /* qtype == 14 */
        for (int row = 0; row < O; row++) {
            float *dst = f32_buf + row * I;
            const uint8_t *row_start = (const uint8_t *)weights + row * nb * blk_bytes;
            if (qtype == 10)
                dequantize_row_q2_K(row_start, dst, I);
            else if (qtype == 11)
                dequantize_row_q3_K(row_start, dst, I);
            else if (qtype == 12)
                dequantize_row_q4_K(row_start, dst, I);
            else if (qtype == 13)
                dequantize_row_q5_K(row_start, dst, I);
            else
            dequantize_row_q6_K(row_start, dst, I);
        }

        /* Requant to Q8_0 */
        size_t q8_total = (size_t)O * ((I + 31) / 32) * 34;  /* 34 bytes per Q8_0 block */
        uint8_t *q8_buf = (uint8_t *)calloc(q8_total, 1);
        if (!q8_buf) { free(f32_buf); gpuFree(t->weights); free(t); return 0; }

        for (int row = 0; row < O; row++) {
            const float *src = f32_buf + row * I;
            block_q8_0 *q8_blocks = (block_q8_0 *)(q8_buf + row * ((I + 31) / 32) * 34);
            quantize_row_q8_0(src, q8_blocks, I);
        }

        free(f32_buf);

        /* Upload Q8_0 bytes, record as Q8_0 type */
        if (!g5u_tensor_mem(&t->weights, q8_buf, q8_total, "tensor upload (q8)")) {
            free(q8_buf); if (!g_stash_on && t->weights) gpuFree(t->weights); free(t); return 0;
        }
        free(q8_buf);

        t->qtype = (gguf_type_t)8;  /* Now Q8_0 for the fast path */
        t->block_size = 34;
        t->row_bytes = ((I + 31) / 32) * 34;
        t->zero_copy = 0;
        t->tracked = g_stash_on ? 0 : 1;   /* stash views are not tracked: the memory is the stash's */
        if (!g_stash_on) { ctx->tensor_count++;
        ctx->tensor_bytes += q8_total; }
        {
            static int first_print = 1;
            if (first_print) {
                const char *qname = (qtype == 10) ? "Q2_K" :
                                    (qtype == 11) ? "Q3_K" :
                                    (qtype == 12) ? "Q4_K" :
                                    (qtype == 13) ? "Q5_K" : "Q6_K";
                size_t native_mb = (size_t)O * row_bytes / (1024*1024);
                size_t q8_mb = q8_total / (1024*1024);
                fprintf(stderr,
                    "[GPU] K-quant fallback: %s -> Q8_0 "
                    "(I%%256!=0 or O<8: I=%d O=%d) "
                    "VRAM %zu->%zu MB (%.0f%% of native)\n",
                    qname, I, O, native_mb, q8_mb,
                    (double)q8_total / (row_bytes * (size_t)O) * 100.0);
                first_print = 0;
            }
        }
        *tp = t;
        return 1;
    }

    /* IQ4_NL (type 20) fallback: convert to Q8_0 at upload time. Reached
     * only when the native branch above declined the tensor (I%256 != 0
     * or O < 8) -- shape-eligible type 20 uploads native bytes since the
     * fp16 tensor-core GEMM (GEMMF_IQ4_NL) handles it directly, and the
     * +89% VRAM overhead of the Q8_0 repack (34 vs 18 bytes per 32 values)
     * can OOM large models that fit natively. On GPUs without IMMA/MFMA
     * (e.g. MI50) the scalar picolm_quant_matmul dequant path with LUT is
     * extremely slow; the Q8_0 repack keeps those usable (faster scalar
     * int8 MAC path), which is why this branch is still here at all. */
    if (qtype == 20 && !g_upload_native) {
        float *f32_buf = (float *)calloc(I * O, sizeof(float));
        if (!f32_buf) { gpuFree(t->weights); free(t); return 0; }

        /* Dequant IQ4_NL to F32 on CPU */
        for (int row = 0; row < O; row++) {
            float *dst = f32_buf + row * I;
            const void *row_start = (const uint8_t *)weights + row * ((I + 31) / 32) * 18;
            dequantize_row_iq4_nl(row_start, dst, I);
        }

        /* Requant to Q8_0 */
        size_t q8_total = (size_t)O * ((I + 31) / 32) * 34;
        uint8_t *q8_buf = (uint8_t *)calloc(q8_total, 1);
        if (!q8_buf) { free(f32_buf); gpuFree(t->weights); free(t); return 0; }

        for (int row = 0; row < O; row++) {
            const float *src = f32_buf + row * I;
            block_q8_0 *q8_blocks = (block_q8_0 *)(q8_buf + row * ((I + 31) / 32) * 34);
            quantize_row_q8_0(src, q8_blocks, I);
        }
        free(f32_buf);

        if (!g5u_tensor_mem(&t->weights, q8_buf, q8_total, "tensor upload (iq4_nl->q8)")) {
            free(q8_buf); if (!g_stash_on && t->weights) gpuFree(t->weights); free(t); return 0; }
        free(q8_buf);

        t->qtype = (gguf_type_t)8;
        t->block_size = 34;
        t->row_bytes = ((I + 31) / 32) * 34;
        t->zero_copy = 0;
        t->tracked = g_stash_on ? 0 : 1;   /* stash views are not tracked: the memory is the stash's */
        if (!g_stash_on) { ctx->tensor_count++;
        ctx->tensor_bytes += q8_total; }
        static int iq4nl_print = 1;
        if (iq4nl_print) {
            size_t native_mb = ((I + 31) / 32) * 18 * (size_t)O / (1024*1024);
            size_t q8_mb = q8_total / (1024*1024);
            fprintf(stderr, "[GPU] IQ4_NL -> Q8_0 conversion: %zu MB native -> %zu MB Q8_0 (%.0f%% overhead, scalar LUT dequant too slow on GPU)\n",
                    native_mb, q8_mb, (double)q8_total / (((I + 31) / 32) * 18 * (size_t)O) * 100.0);
            iq4nl_print = 0;
        }
        *tp = t;
        return 1;
    }

    /* Try zero-copy first: register CPU memory with GPU (unified memory SoC) */
    /* NOTE: mmap'd file-backed memory can cause zero-copy to silently produce
     * wrong results on some platforms. cudaHostRegister may succeed but the GPU
     * sees stale or unmapped pages. We use cudaHostRegister with
     * cudaHostRegisterPortable and verify the upload works.
     *
     * For now, skip zero-copy and always copy. The copy happens once at model
     * load time, and on SoC systems with unified memory the effective cost is
     * just a page-table walk, not a real data copy. */
    if (!g5u_tensor_mem(&t->weights, weights, total, "tensor upload")) {
        if (!g_stash_on)
            fprintf(stderr, "[GPU] OOM: I=%d O=%d qtype=%d total=%zu MB (gpu_used=%.1f MB)\n",
                    I, O, qtype, total/(1024*1024), ctx->tensor_bytes/(1024.0*1024));
        if (!g_stash_on && t->weights) gpuFree(t->weights);
        free(t); return 0;
    }
    t->zero_copy = 0;
    t->tracked = g_stash_on ? 0 : 1;
    if (!g_stash_on) { ctx->tensor_count++;
    ctx->tensor_bytes += total; }

    /* Per-quant-type upload summary (printed once per type) */
    {
        static int seen_types[32] = {0};
        static int seen_count = 0;
        int idx = -1;
        if (qtype < 32) {
            if (!seen_types[qtype]) {
                seen_types[qtype] = 1;
                idx = qtype;
            }
        }
        if (idx >= 0 && seen_count < 4) {
            const char *qname = "???";
            switch (qtype) {
                case 0: qname = "F32"; break;
                case 1: qname = "F16"; break;
                case 2: qname = "Q4_0"; break;
                case 8: qname = "Q8_0"; break;
                case 30: qname = "BF16"; break;
                case 41: qname = "Q1_0"; break;
                case 42: qname = "Q2_0"; break;
            }
            /* Print the real size. Integer MB truncation made a 256-byte F32
             * vector print as "0 MB", which reads like a bug in the upload. */
            if (total >= 1024 * 1024 || getenv("PICOLM_UPLOAD_DBG"))
                fprintf(stderr, "[GPU] upload: %s (type %d) native, copied to GPU (%.2f MB, %zu bytes)\n",
                        qname, qtype, (double)total / (1024.0 * 1024.0), total);
            else
                fprintf(stderr, "[GPU] upload: %s (type %d) native, copied to GPU (%zu bytes)\n",
                        qname, qtype, total);
            seen_count++;
        }
    }
    /* PICOLM_IQ5K_DBG: dequantize the first few IQ5_K blocks on the device
     * and compare against the CPU dequantize_row_iq5_k(). */
    if (qtype == 140 && getenv("PICOLM_IQ5K_DBG")) {
        static int dbg_done = 0;
        if (!dbg_done) {
            dbg_done = 1;
            const int nblk = 2;
            float *dev_out = NULL, *host_out = (float *)malloc((size_t)nblk * 256 * sizeof(float));
            float cpu_out[512];
            if (host_out && gpuMalloc((void **)&dev_out, (size_t)nblk * 256 * sizeof(float)) == gpuSuccess) {
                if (picolm_gpu_dbg_dequant_iq5_k(ctx->stream, t->weights, dev_out, nblk)) {
                    gpuStreamSynchronize(ctx->stream);
                    gpuMemcpy(host_out, dev_out, (size_t)nblk * 256 * sizeof(float), gpuMemcpyDeviceToHost);
                    dequantize_row_iq5_k(weights, cpu_out, nblk * 256);
                    {
                        const unsigned char *rb = (const unsigned char *)weights;
                        fprintf(stderr, "[IQ5K_DBG] raw blk0:");
                        for (int k = 0; k < 176; k++) fprintf(stderr, " %02x", rb[k]);
                        fprintf(stderr, "\n");
                    }
                    int bad = 0; float maxdiff = 0.0f;
                    for (int k = 0; k < nblk * 256; k++) {
                        float d = host_out[k] - cpu_out[k]; if (d < 0) d = -d;
                        if (d > maxdiff) maxdiff = d;
                        if (d > 1e-4f) { if (bad < 8) fprintf(stderr, "[IQ5K_DBG] idx %d gpu=%g cpu=%g\n", k, host_out[k], cpu_out[k]); bad++; }
                    }
                    fprintf(stderr, "[IQ5K_DBG] I=%d O=%d nblk=%d mismatches=%d/%d maxdiff=%g\n", I, O, nblk, bad, nblk*256, maxdiff);
                }
                gpuFree(dev_out);
            }
            free(host_out);
        }
    }
    *tp = t;
    return 1;
}

#ifdef PICOLM_SSM_VERIFY
extern "C" void picolm_gpu_debug_tensor(const char *name, void *tp, int device, int layer, int dump_weights) {
    picolm_gpu_tensor_t *t = (picolm_gpu_tensor_t *)tp;
    if (!t) return;
    fprintf(stderr, "[DBG l%d] %s tensor: qtype=%d I=%d O=%d row_bytes=%zu\n",
        layer, name, (int)t->qtype, t->I, t->O, t->row_bytes);
    if (dump_weights && t->weights) {
        /* Dequantize first 64 floats */
        float wbuf[64] = {0};
        if (t->qtype == 0) {
            /* F32: D2H direct */
            cudaSetDevice(device);
            cudaMemcpy(wbuf, t->weights, 64 * sizeof(float), cudaMemcpyDeviceToHost);
        } else if (t->qtype == 2) {
            /* Q8_0: dump raw blocks then dequantize */
            unsigned char raw[66]; /* 2 blocks: 32+1 + 32+1 = 66 */
            cudaSetDevice(device);
            cudaMemcpy(raw, t->weights, 66, cudaMemcpyDeviceToHost);
            float sc0 = *(const float *)(raw + 32);
            for (int i = 0; i < 32; i++) wbuf[i] = (raw[i] - 128) * sc0;
            float sc1 = *(const float *)(raw + 64);
            for (int i = 0; i < 32; i++) wbuf[32 + i] = (raw[33 + i] - 128) * sc1;
        } else if (t->qtype == 8) {
            /* BF16: D2H and convert */
            unsigned short b16[64];
            cudaSetDevice(device);
            cudaMemcpy(b16, t->weights, 64 * 2, cudaMemcpyDeviceToHost);
            for (int i = 0; i < 64; i++) {
                unsigned int bits = (unsigned int)b16[i] << 16;
                float f; memcpy(&f, &bits, 4);
                wbuf[i] = f;
            }
        }
        fprintf(stderr, "[DBG l%d] %s_w[0][:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
            layer, name, wbuf[0],wbuf[1],wbuf[2],wbuf[3],wbuf[4],wbuf[5],wbuf[6],wbuf[7]);
        double wr = 0; for (int i = 0; i < 64; i++) wr += wbuf[i] * wbuf[i];
        fprintf(stderr, "[DBG l%d] %s_w rms64=%.6f\n", layer, name, sqrt(wr / 64));
    }
}
#endif /* PICOLM_SSM_VERIFY */

extern "C"
void picolm_gpu_tensor_free(picolm_gpu_tensor_t *t) {
    if (!t) return;
    gpu_device_ctx_t *ctx = find_ctx(t->device);
    if (ctx && t->tracked) {
        if (select_ctx(ctx)) {
            ctx->tensor_count--;
            ctx->tensor_bytes -= t->row_bytes * (size_t)t->O;
        }
    }
    if (t->weights) {
        if (t->zero_copy) {
            gpuHostUnregister(t->weights);
        } else {
            gpuFree(t->weights);
        }
        t->weights = NULL;
    }
    free(t);
}

extern "C"
size_t picolm_gpu_tensor_bytes(const picolm_gpu_tensor_t *t) {
    return t ? t->row_bytes * (size_t)t->O : 0;
}

extern "C"
int picolm_gpu_tensor_device(const picolm_gpu_tensor_t *t) {
    return t ? t->device : -1;
}
const void *picolm_gpu_tensor_weights(const picolm_gpu_tensor_t *t) {
    return t ? t->weights : NULL;
}

/* Upload a plain host F32 vector (norm weights, RoPE cos/sin tables --
 * anything that isn't a quantized matmul weight matrix, so
 * picolm_gpu_tensor_upload doesn't apply) to a freshly allocated device
 * buffer. Caller owns the returned pointer and must gpuFree() it (or
 * just leak it for the lifetime of the process, same as other one-time
 * per-model uploads here). Returns NULL on failure. */
extern "C" float *
picolm_gpu_upload_f32(const float *host, size_t n, int device) {
    if (!host || n < 1) return NULL;
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return NULL;

    float *dev = NULL;
    size_t bytes = n * sizeof(float);
    if (!gpu_ok(gpuMalloc(&dev, bytes), "f32 vector allocation")) return NULL;
    if (!gpu_ok(gpuMemcpy(dev, host, bytes, gpuMemcpyHostToDevice), "f32 vector upload")) {
        gpuFree(dev);
        return NULL;
    }
    return dev;
}

/* Generic device memory allocation. Returns NULL on failure. */
void *picolm_gpu_alloc_device(size_t bytes, int device) {
    if (bytes < 1) return NULL;
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return NULL;
    void *ptr = NULL;
    if (!gpu_ok(gpuMalloc(&ptr, bytes), "device alloc")) return NULL;
    return ptr;
}

extern "C" void picolm_gpu_free_device(void *p) {
    if (p) gpuFree(p);
}

/* Device memory set to value. Uses gpuMemset (zero-fill). */
extern "C"
int picolm_gpu_device_memset(void *dev_ptr, int value, size_t bytes, int device) {
    if (!dev_ptr || bytes < 1) return 0;
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    return gpu_ok(gpuMemset(dev_ptr, value, bytes), "device memset");
}

/* Upload a host int32 array to device. Returns device pointer or NULL. */
void *picolm_gpu_upload_int(const int *host, size_t n, int device) {
    if (!host || n < 1) return NULL;
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return NULL;
    void *dev = NULL;
    size_t bytes = n * sizeof(int);
    if (!gpu_ok(gpuMalloc(&dev, bytes), "int vector allocation")) return NULL;
    if (!gpu_ok(gpuMemcpy(dev, host, bytes, gpuMemcpyHostToDevice), "int vector upload")) {
        gpuFree(dev);
        return NULL;
    }
    return dev;
}

static int matmul_host_impl(picolm_gpu_tensor_t *t, float *y, const float *x, int S, int device) {
    if (!t || !y || !x || S < 1) return 0;
    /* Minimum I for GPU to be worthwhile vs CPU kernel launch overhead.
     * Smaller tensors: kernel launch (~200us) dominates compute. */
    if (t->I < 512) return 0;  /* O gate removed: blocked K/V projections with O<256 */
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;

    int I = t->I, O = t->O;
    size_t xb = (size_t)S * I * sizeof(float);
    size_t yb = (size_t)S * O * sizeof(float);
    if (!reserve(&ctx->x, &ctx->x_cap, xb) ||
        !reserve(&ctx->y, &ctx->y_cap, yb)) return 0;

    /* ---- Q8_0 special path: quantize x to Q8_0 on GPU, then int8 MAC ----
     * This matches the CPU path in tensor.c exactly:
     *   1. quantize_row_q8_0(x) -> int8 qs + float d per 32-block
     *   2. vec_dot_q8_0_q8_0_deltas(int8_x, float_xd, int8_w, fp16_wd)
     * GPU quantize kernel outputs d as FP32 directly (matching CPU's
     * pre-converted qx_d array), avoiding an extra FP16->FP32 conversion
     * step. The matmul kernel then does pure int8 MAC with fp32 scales. */
    if (t->qtype == GGUF_TYPE_Q8_0) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0; /* must be aligned */

        /* Upload fp32 input */
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();
        /* TODO(optimization): This per-matmul H2D + sync + D2H cycle is ~50ms
         * overhead per layer on the host path. With NGL=1, prefill drops to
         * ~20 tok/s vs ~287 tok/s CPU-only. The real fix is to route NGL
         * through the device path (picolm_gpu_matmul_dev) with device-resident
         * buffers, eliminating per-matmul H2D/D2H entirely. See also:
         * picolm_gpu_matmul_dev() below and model_forward_prefill_gpu(). */

        /* Allocate quantized input buffers: qs (int8_t[S*I]) + d (float[S*n_blocks])
         * Round S up to multiple of 16 for IMMA kernel (reads up to S+15 in tail tile).
         * The quantize kernel writes exactly S rows; the IMMA kernel reads up to S+15
         * but only writes output for rows < S. Padding prevents OOB reads. */
        int S_padded = (S + 15) & ~15;
        /* TODO(rc1): The quantize kernel (picolm_quantize_q8_0) computes
         * n_blocks = (I+31)/32 and writes S * n_blocks * 32 bytes to qs_out.
         * xq_bytes = S_padded * I is correct when I%32==0 (always guaranteed
         * by caller guards: I%32!=0 or I%256==0). If any caller ever passes
         * non-32-aligned I, this becomes an OOB write. Consider using
         * xq_bytes = S_padded * n_blocks * 32 for defensive correctness.
         * Applies to all xq_bytes allocations in this file (24 sites). */
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        /* Zero-fill before quantize (matches device path: gpuMemsetAsync).
         * reserve() only zeros on initial allocation. On reuse, stale data
         * from a larger previous S can leak into IMMA tail tiles. */
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);

        /* Step 1: Quantize x to Q8_0 on GPU */
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;

        /* One selector for all three chains -- see q8mm_pick(). The host path
         * never uses the GEMV (it uploads a full activation panel), and it now
         * gets the smw16 kernel it was previously missing. */
        if (!q8mm_launch(q8mm_pick(ctx, S, O, t->row_bytes, 0), ctx,
                         ctx->y, ctx->q8_xq, ctx->q8_xd, t, S, I, O,
                         (int)t->row_bytes, O)) return 0;
        if (!gpu_ok(gpuGetLastError(), "q8 matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 matmul sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q4_0 / IQ4_NL x Q8_0 tiled path (host) -- device-path counterpart is
     * the same branch in matmul_dev_impl; see the comment there. */
    if ((t->qtype == GGUF_TYPE_Q4_0 || t->qtype == GGUF_TYPE_IQ4_NL) &&
        !ctx->has_imma && !ctx->has_hmma && !picolm_gpu_force_f32() &&
        /* IQ4_NL S==1 already has its own GEMV (kquant_gemv_dev, lower down);
         * Q4_0 has none, so this branch is its decode path too. */
        (S > 1 || t->qtype == GGUF_TYPE_Q4_0) &&
        O >= 1 && (I % 32) == 0 &&
        t->row_bytes + 2048 <= 49152) {
        int n_blocks = I / 32;
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        gpuDeviceSynchronize();
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;
        gpu_dispatch_print("matmul_q4_0_tiled_host");
        dim3 grid((unsigned)O, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
        if (S >= 8) {
            dim3 gdp((unsigned)((O + 7) / 8), (unsigned)((S + 7) / 8));
            if (t->qtype == GGUF_TYPE_IQ4_NL)
                picolm_iq4nl_q8_matmul_dp4a<<<gdp, 256, 0, ctx->stream>>>(
                    ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
            else
                picolm_q4_0_q8_matmul_dp4a<<<gdp, 256, 0, ctx->stream>>>(
                    ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        } else if (t->qtype == GGUF_TYPE_IQ4_NL)
            picolm_iq4nl_q8_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
                ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        else
            picolm_q4_0_q8_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
                ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "q4_0 tiled matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q4_0 tiled matmul sync")) return 0;
        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q4_0 x Q8_0 IMMA path (host) */
    if (t->qtype == GGUF_TYPE_Q4_0 && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;

        gpu_dispatch_print("matmul_q4_0_imma_host");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q4_0_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "q4_0 matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q4_0 matmul sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q4_1 x Q8_0 IMMA path (host) */
    if (t->qtype == GGUF_TYPE_Q4_1 && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);

    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;

        gpu_dispatch_print("matmul_q4_1_imma_host");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q4_1_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "q4_1 matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q4_1 matmul sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* TODO: Q6_K decode warp-shuffle path (S=1) -- DISABLED: out-of-bounds ql read
     *
     * Root cause (2025-08-31): The kernel's nested loop structure (half/sub_chunk/sc_half/sub_l)
     * caused ql_c[sub_l+32] reads to exceed the 64-byte per-half ql window when sc_half=1
     * (sub_l=16..47, so sub_l+32=48..79). For half=1, ql_c=ql+64, meaning ql[143] was read
     * past the 128-byte ql array into qh memory, producing garbage dequant values.
     *
     * A fix was attempted by restructuring the loop to match the CPU reference exactly,
     * but the kernel remained broken. The scalar fallback path (picolm_quant_matmul)
     * produces correct output for Q6_K decode, so the decode warp is left disabled.
     * The warp approach is only useful as a speedup for S=1 decode; correctness comes
     * from the scalar path. See /data4/work/notes/picolm/q6k-decode-warp-bug.md */
    if (0 && t->qtype == GGUF_TYPE_Q6_K && S == 1 && I % 256 == 0) {
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

        gpu_dispatch_print("matmul_q6_decode_host");
        dim3 grid((unsigned)O);
        picolm_q6_k_decode_warp<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->x, t->weights, I, O, (int)t->row_bytes);
        if (!gpu_ok(gpuGetLastError(), "q6 decode warp") ||
            !gpu_ok(gpuDeviceSynchronize(), "q6 decode warp sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q2_0 x Q8_0 IMMA path (host) */
    if (t->qtype == GGUF_TYPE_Q2_0 && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);

    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;

        gpu_dispatch_print("matmul_q2_0_imma_host");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q2_0_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "q2_0 matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q2_0 matmul sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q1_0 x Q8_0 IMMA path (host) */
    if (t->qtype == GGUF_TYPE_Q1_0 && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);

    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;

        gpu_dispatch_print("matmul_q1_0_imma_host");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q1_0_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "q1_0 matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q1_0 matmul sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* K-quant decode (S == 1) on the GEMVs. They used to be reachable only
     * through the has_imma branches, so a GPU without IMMA ran K-quant decode
     * on the per-element dequant matmul. IMMA GPUs keep their IMMA path here. */
    if (!ctx->has_imma && S == 1 && O >= 8 && I % 256 == 0 && kquant_which(t->qtype) && !picolm_gpu_no_gemv()) {
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        if (kquant_gemv_dev(ctx, t, ctx->y, ctx->x, I, O, O, 0, kquant_which(t->qtype), 1)) {
            if (!gpu_ok(gpuStreamSynchronize(ctx->stream), "kquant gemv sync") ||
                !gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
            return 1;
        }
    }

    /* IQ6_K prefill on GPUs without tensor cores (host-pointer variant of the
     * branch in matmul_dev_impl): Q8_K activations + tiled Q8_K GEMM. */
    if (!ctx->has_imma && !ctx->has_hmma && t->qtype == GGUF_TYPE_IQ6_K &&
        S > 1 && O >= 8 && I % 256 == 0 && !picolm_gpu_force_f32() &&
        (int)t->row_bytes + 2048 <= 49152) {
        const int n_super = I / 256;
        size_t qs_bytes    = (size_t)S * I;
        size_t d_bytes     = (size_t)S * n_super * sizeof(float);
        size_t bsums_bytes = (size_t)S * n_super * 16 * sizeof(int16_t);
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        gpuDeviceSynchronize();
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, qs_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, d_bytes)) return 0;
        if (ctx->q8_k_bsums_cap < bsums_bytes) {
            if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
            if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
                ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
            }
            ctx->q8_k_bsums_cap = bsums_bytes;
        }
        picolm_quantize_q8_K<<<dim3((unsigned)n_super, (unsigned)S), 256, 0, ctx->stream>>>(
            ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, ctx->x, I, S, 0);
        if (!gpu_ok(gpuGetLastError(), "q8_K quantize (iq6_k tiled host)") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8_K quantize sync")) return 0;
        if (S >= 4) {
            gpu_dispatch_print("matmul_iq6_dp4a_host");
            dim3 grid_dp((unsigned)((O + 7) / 8), (unsigned)((S + 7) / 8));
            picolm_iq6_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(
                ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        } else {
            gpu_dispatch_print("matmul_iq6_tiled_host");
            dim3 grid((unsigned)O, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
            picolm_iq6_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
                ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        }
        if (!gpu_ok(gpuGetLastError(), "iq6_k matmul (host)") ||
            !gpu_ok(gpuDeviceSynchronize(), "iq6_k matmul sync")) return 0;
        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q6_K prefill on GPUs without tensor cores: host-pointer variant of the
     * Q6_K branch in matmul_dev_impl (Q8_K activations + tiled/DP4A-tile Q6_K). */
    if (!ctx->has_imma && !ctx->has_hmma && t->qtype == GGUF_TYPE_Q6_K &&
        S > 1 && O >= 8 && I % 256 == 0 && !picolm_gpu_force_f32() &&
        (int)t->row_bytes + 2048 <= 49152) {
        const int n_super = I / 256;
        size_t qs_bytes    = (size_t)S * I;
        size_t d_bytes     = (size_t)S * n_super * sizeof(float);
        size_t bsums_bytes = (size_t)S * n_super * 16 * sizeof(int16_t);
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        gpuDeviceSynchronize();
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, qs_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, d_bytes)) return 0;
        if (ctx->q8_k_bsums_cap < bsums_bytes) {
            if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
            if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
                ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
            }
            ctx->q8_k_bsums_cap = bsums_bytes;
        }
        picolm_quantize_q8_K<<<dim3((unsigned)n_super, (unsigned)S), 256, 0, ctx->stream>>>(
            ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, ctx->x, I, S, 0);
        if (!gpu_ok(gpuGetLastError(), "q8_K quantize (q6_k tiled host)") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8_K quantize sync")) return 0;
        if (S >= 4) {
            gpu_dispatch_print("matmul_q6_dp4a_host");
            dim3 grid_dp((unsigned)((O + 7) / 8), (unsigned)((S + 7) / 8));
            picolm_q6_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(
                ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        } else {
            gpu_dispatch_print("matmul_q6_tiled_host");
            dim3 grid((unsigned)O, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
            picolm_q6_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
                ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        }
        if (!gpu_ok(gpuGetLastError(), "q6_k matmul (host)") ||
            !gpu_ok(gpuDeviceSynchronize(), "q6_k matmul sync")) return 0;
        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q2_K / Q3_K / Q4_K / Q5_K prefill on GPUs without tensor cores: the
     * host-pointer variant of the branch in matmul_dev_impl. */
    if (!ctx->has_imma && !ctx->has_hmma && !picolm_gpu_force_f32() &&
        (t->qtype == GGUF_TYPE_Q2_K || t->qtype == GGUF_TYPE_Q3_K ||
         t->qtype == GGUF_TYPE_Q4_K || t->qtype == GGUF_TYPE_Q5_K) &&
        S > 1 && O >= 8 && I % 256 == 0 && (int)t->row_bytes + 2048 <= 49152) {
        const int n_super = I / 256;
        const int which = kquant_which(t->qtype);
        size_t qs_bytes    = (size_t)S * I;
        size_t d_bytes     = (size_t)S * n_super * sizeof(float);
        size_t bsums_bytes = (size_t)S * n_super * 16 * sizeof(int16_t);
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        gpuDeviceSynchronize();
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, qs_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, d_bytes)) return 0;
        if (ctx->q8_k_bsums_cap < bsums_bytes) {
            if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
            if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
                ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
            }
            ctx->q8_k_bsums_cap = bsums_bytes;
        }
        picolm_quantize_q8_K<<<dim3((unsigned)n_super, (unsigned)S), 256, 0, ctx->stream>>>(
            ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, ctx->x, I, S, 0);
        if (!gpu_ok(gpuGetLastError(), "q8_K quantize (kquant tiled host)") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8_K quantize sync")) return 0;
        if (S >= 4) {
            gpu_dispatch_print("matmul_kquant_dp4a_host");
            dim3 grid_dp((unsigned)((O + 7) / 8), (unsigned)((S + 7) / 8));
            if (which == 2) picolm_q2_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(ctx->y, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, O);
            else if (which == 3) picolm_q3_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(ctx->y, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, O);
            else if (which == 4) picolm_q4_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(ctx->y, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, O);
            else picolm_q5_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(ctx->y, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, O);
        } else {
            gpu_dispatch_print("matmul_kquant_tiled_host");
            dim3 grid((unsigned)O, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
            if (which == 2) picolm_q2_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(ctx->y, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, O);
            else if (which == 3) picolm_q3_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(ctx->y, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, O);
            else if (which == 4) picolm_q4_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(ctx->y, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, O);
            else picolm_q5_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(ctx->y, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, O);
        }
        if (!gpu_ok(gpuGetLastError(), "kquant matmul (host)") ||
            !gpu_ok(gpuDeviceSynchronize(), "kquant matmul sync")) return 0;
        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q6_K x Q8_0 IMMA path: quantize activations to Q8_0, native Q6_K weights. */
    if (t->qtype == GGUF_TYPE_Q6_K && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8 && I % 256 == 0) {
        int n_blocks = I / 32;
        if (n_blocks < 1) return 0;

        /* Upload fp32 input */
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

        /* Quantize x to Q8_0 on GPU (same as Q8_0 path) */
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);

    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;

        gpu_dispatch_print("matmul_q6_imma_host");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q6_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "q6 matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q6 matmul sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q2_K x Q8_0 IMMA path: quantize activations to Q8_0, native Q2_K weights. */
    if (t->qtype == GGUF_TYPE_Q2_K && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8 && I % 256 == 0) {
        int n_blocks = I / 32;
        if (n_blocks < 1) return 0;

        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);

    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;

        gpu_dispatch_print("matmul_q2_imma_host");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q2_k_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "q2 matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q2 matmul sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q3_K x Q8_0 IMMA path: quantize activations to Q8_0, native Q3_K weights. */
    if (t->qtype == GGUF_TYPE_Q3_K && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8 && I % 256 == 0) {
        int n_blocks = I / 32;
        if (n_blocks < 1) return 0;

        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);

    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;

        gpu_dispatch_print("matmul_q3_imma_host");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q3_k_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "q3 matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q3 matmul sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q5_K x Q8_0 IMMA path: quantize activations to Q8_0, native Q5_K weights. */
    if (t->qtype == GGUF_TYPE_Q5_K && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8 && I % 256 == 0) {
        int n_blocks = I / 32;
        if (n_blocks < 1) return 0;

        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);

    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;

        gpu_dispatch_print("matmul_q5_imma_host");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q5_k_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "q5 matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q5 matmul sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Q4_K x Q8_0 IMMA host path: ENABLED (device-side disabled). */
    if (t->qtype == GGUF_TYPE_Q4_K && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8 && I % 256 == 0) {
        int n_blocks = I / 32;
        if (n_blocks < 1) return 0;

        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);

    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, ctx->x, I, S);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize") ||
            !gpu_ok(gpuDeviceSynchronize(), "q8 quantize sync")) return 0;

        gpu_dispatch_print("matmul_q4_imma_host");

        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q4_k_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "q4 matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "q4 matmul sync")) return 0;

        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* FP16/BF16 tiled path: load weight row into shared memory once per
     * tile of F16_TILE_S positions, reducing global weight reads by
     * S/TILE_S. Falls back to picolm_quant_matmul for small S or
     * when shared memory is insufficient. */
    if ((t->qtype == GGUF_TYPE_F16 || t->qtype == GGUF_TYPE_BF16) &&
        S >= F16_TILE_S && (int)t->row_bytes + 2048 <= 49152) {
        if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();
        dim3 grid((unsigned)O, (unsigned)((S + F16_TILE_S - 1) / F16_TILE_S));
        unsigned smem = (unsigned)(t->row_bytes + 256 * sizeof(double));
        if (t->qtype == GGUF_TYPE_F16) {
            gpu_dispatch_print("matmul_f16_tiled_host");
            picolm_f16_f16_matmul_tiled<<<grid, 256, smem, ctx->stream>>>(
                ctx->y, ctx->x, (const uint16_t *)t->weights, S, I, O,
                (int)t->row_bytes, O);
        } else {
            gpu_dispatch_print("matmul_bf16_tiled_host");
            picolm_bf16_f32_matmul_tiled<<<grid, 256, smem, ctx->stream>>>(
                ctx->y, ctx->x, (const uint16_t *)t->weights, S, I, O,
                (int)t->row_bytes, O);
        }
        if (!gpu_ok(gpuGetLastError(), "f16 tiled matmul") ||
            !gpu_ok(gpuDeviceSynchronize(), "f16 tiled matmul sync")) return 0;
        if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
        return 1;
    }

    /* Generic path for all other quant types */
    /* Scratch buffers are in device memory. Explicit H2D copy needed. */
    if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "input upload")) return 0;
        /* WDDM: default-stream H2D may return before device reads */
        gpuDeviceSynchronize();

    gpu_dispatch_print("matmul_quant_host");
    dim3 grid((unsigned)O, (unsigned)S);
    picolm_quant_matmul<<<grid, 256, 0, ctx->stream>>>(ctx->y, ctx->x, t->weights,
                                        t->qtype, S, I, O,
                                        (int)t->row_bytes, 0, 0);
    if (!gpu_ok(gpuGetLastError(), "matmul launch") ||
        !gpu_ok(gpuDeviceSynchronize(), "matmul sync")) return 0;

    /* Scratch buffers are in device memory. Explicit D2H copy needed. */
    if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "output download")) return 0;
    return 1;
}

/* Profiled wrapper for the HOST matmul path.
 *
 * The dev wrapper (matmul_dev_impl) has per-quant slots; this one had NONE, and
 * prefill uses both. That is how q6_K's prefill cost became invisible while
 * matmul_q6_imma_mt_dev was still running: the FFN down projection dispatches
 * here, not through the dev path. Same slot names, so a quant type reports one
 * line whichever path served it -- add "_host" only if the split is needed.
 *
 * NOTE the slot is taken with S as passed, so this uses the same decode/prefill
 * split as matmul_dev_prof_slot(): S<=1 is decode and is already covered by the
 * GEMV slots inside the branches, so only S>1 is timed here. */
static int matmul_dev_prof_slot(const picolm_gpu_tensor_t *t, int S);

extern "C" int
picolm_gpu_matmul(picolm_gpu_tensor_t *t, float *y, const float *x, int S, int device) {
    int ps = (t && S > 1) ? matmul_dev_prof_slot(t, S) : -1;
    if (ps >= 0) picolm_gpu_prof_begin(device);
    int rc = matmul_host_impl(t, y, x, S, device);
    if (ps >= 0) picolm_gpu_prof_end(ps);
    return rc;
}

/* Device-native matmul: x_dev and y_dev are already device-resident
 * pointers owned by the caller (Phase 2 pipeline buffers) -- no H2D, no
 * D2H, no gpuDeviceSynchronize(). Mirrors picolm_gpu_matmul() exactly
 * (same eligibility checks, same kernels, same Q8_0 special-case path)
 * except for the copies and the per-step sync.
 *
 * Safe to omit the sync here: all kernels below are launched on
 * ctx->stream, and CUDA guarantees in-order execution of work queued to
 * the same stream, so the q8 quantize kernel is guaranteed complete
 * before the q8_q8 matmul kernel reads its output, with no explicit sync
 * needed in between. The caller (model_forward_gpu) must call
 * gpuDeviceSynchronize() exactly once, after the very last op of the
 * whole forward pass and before reading any result back via D2H -- not
 * after each layer or each matmul. That single sync is what actually
 * eliminates the ~14-syncs/layer overhead Phase 2 exists to remove.
 *
 * x_dev/y_dev must NOT alias ctx->x/ctx->y/ctx->q8_xq/ctx->q8_xd (those
 * are still used internally here as Q8_0 quantize scratch) -- pass
 * dedicated pipeline buffers. */
/* Q8_K activation scratch + one GEMV launch, shared by the Q5_K and Q6_K
 * decode paths. Returns 1 on success, 0 to let the caller fall back to the
 * IMMA tile paths (which still use Q8_0 activations). */
/* Q4_K/Q5_K/Q6_K prefill on Volta tensor cores: Q8_K-quantise the S activation
 * rows (same quantiser as the GEMV; x_stride for rows of a wider buffer, as
 * the SSM prefill passes), then picolm_kq_q8_K_matmul_hmma. Short chunks
 * split I over super-blocks so the grid fills the card (picolm_splitk_reduce
 * sums the partials). */
static int
kquant_hmma_dev(gpu_device_ctx_t *ctx, picolm_gpu_tensor_t *t, float *y_dev,
               const float *x_dev, int S, int I, int O, int ys, int x_stride) {
    const int n_super = I / 256;
    size_t qs_bytes    = (size_t)S * I;
    size_t d_bytes     = (size_t)S * n_super * sizeof(float);
    size_t bsums_bytes = (size_t)S * n_super * 16 * sizeof(int16_t);
    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, qs_bytes) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, d_bytes)) return 0;
    if (ctx->q8_k_bsums_cap < bsums_bytes) {
        if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
        if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
            ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
        }
        ctx->q8_k_bsums_cap = bsums_bytes;
    }
    picolm_quantize_q8_K<<<dim3((unsigned)n_super, (unsigned)S), 256, 0, ctx->stream>>>(
        ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, x_dev, I, S, x_stride);
    if (!gpu_ok(gpuGetLastError(), "q8_K quantize (k-quant hmma)")) return 0;
    gpu_dispatch_print("matmul_kq_hmma_dev");
    dim3 grid((unsigned)((O + 63) / 64), (unsigned)((S + 127) / 128));
    /* Short chunk: split I as for Q8MM_HMMA (>= 4 super-blocks each). */
    int splits = 1;
    if (grid.x * grid.y < 320) {
        splits = (int)((320 + grid.x * grid.y - 1) / (grid.x * grid.y));
        if (splits > n_super / 4) splits = n_super / 4;
        if (splits < 1) splits = 1;
    }
    if (splits > 1 && reserve(&ctx->splitk, &ctx->splitk_cap, (size_t)splits * S * O * sizeof(float))) {
        grid.z = (unsigned)splits;
        picolm_kq_q8_K_matmul_hmma_launch((int)t->qtype, grid, ctx->stream,
            ctx->splitk, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights,
            S, I, O, (int)t->row_bytes, O);
        const size_t n = (size_t)S * O;
        picolm_splitk_reduce<<<(unsigned)((n + 255) / 256 < 1024 ? (n + 255) / 256 : 1024), 256, 0, ctx->stream>>>(
            y_dev, ctx->splitk, splits, S, O, ys);
    } else {
        picolm_kq_q8_K_matmul_hmma_launch((int)t->qtype, grid, ctx->stream,
            y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights,
            S, I, O, (int)t->row_bytes, ys);
    }
    return gpu_ok(gpuGetLastError(), "k-quant matmul hmma (dev)");
}

/* IQ6_K prefill on Volta tensor cores: Q8_K-quantise the S activation rows
 * (same quantiser as the GEMV), then picolm_iq6_k_q8_K_matmul_hmma. */
static int
iq6_k_hmma_dev(gpu_device_ctx_t *ctx, picolm_gpu_tensor_t *t, float *y_dev,
               const float *x_dev, int S, int I, int O, int ys, int x_stride) {
    const int n_super = I / 256;
    size_t qs_bytes    = (size_t)S * I;
    size_t d_bytes     = (size_t)S * n_super * sizeof(float);
    size_t bsums_bytes = (size_t)S * n_super * 16 * sizeof(int16_t);
    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, qs_bytes) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, d_bytes)) return 0;
    if (ctx->q8_k_bsums_cap < bsums_bytes) {
        if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
        if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
            ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
        }
        ctx->q8_k_bsums_cap = bsums_bytes;
    }
    picolm_quantize_q8_K<<<dim3((unsigned)n_super, (unsigned)S), 256, 0, ctx->stream>>>(
        ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, x_dev, I, S, x_stride);
    if (!gpu_ok(gpuGetLastError(), "q8_K quantize (iq6_k hmma)")) return 0;
    gpu_dispatch_print("matmul_iq6_hmma_dev");
    dim3 grid((unsigned)((O + 63) / 64), (unsigned)((S + 127) / 128));
    picolm_iq6_k_q8_K_matmul_hmma<<<grid, 128, 0, ctx->stream>>>(
        y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
    return gpu_ok(gpuGetLastError(), "iq6_k matmul hmma (dev)");
}

/* IQ6_K prefill without tensor cores (HIP/CDNA, Pascal): Q8_K-quantise the
 * S activation rows (same quantiser as the GEMV / hmma path), then the tiled
 * Q8_K GEMM picolm_iq6_k_q8_K_matmul_tiled. On GPUs without IMMA/FA3/h16 every
 * S>1 IQ6_K matmul otherwise falls through to the per-element dequant
 * picolm_quant_matmul: 25 ms/call on the MI50 (Muse-Glimmer IQ6_K prefill
 * was 93% IQ6_K matmul). */
static int
iq6_k_q8_K_tiled_dev(gpu_device_ctx_t *ctx, picolm_gpu_tensor_t *t, float *y_dev,
                     const float *x_dev, int S, int I, int O, int ys, int x_stride) {
    const int n_super = I / 256;
    size_t qs_bytes    = (size_t)S * I;
    size_t d_bytes     = (size_t)S * n_super * sizeof(float);
    size_t bsums_bytes = (size_t)S * n_super * 16 * sizeof(int16_t);
    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, qs_bytes) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, d_bytes)) return 0;
    if (ctx->q8_k_bsums_cap < bsums_bytes) {
        if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
        if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
            ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
        }
        ctx->q8_k_bsums_cap = bsums_bytes;
    }
    picolm_quantize_q8_K<<<dim3((unsigned)n_super, (unsigned)S), 256, 0, ctx->stream>>>(
        ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, x_dev, I, S, x_stride);
    if (!gpu_ok(gpuGetLastError(), "q8_K quantize (iq6_k tiled)")) return 0;
    /* The DP4A-tile kernel (8 rows x 8 tokens, a lane per 16-value group) is
     * 2.4-3x faster than the tiled one once there is a token tile to fill;
     * at S<4 the tiled kernel wins. Bit-identical output. */
    if (S >= 4) {
        gpu_dispatch_print("matmul_iq6_dp4a_dev");
        dim3 grid_dp((unsigned)((O + 7) / 8), (unsigned)((S + 7) / 8));
        picolm_iq6_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        return gpu_ok(gpuGetLastError(), "iq6_k dp4a matmul (dev)");
    }
    gpu_dispatch_print("matmul_iq6_tiled_dev");
    dim3 grid((unsigned)O, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
    picolm_iq6_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
        y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
    return gpu_ok(gpuGetLastError(), "iq6_k tiled matmul (dev)");
}

/* Q6_K prefill without tensor cores (HIP/CDNA, Pascal): the same Q8_K +
 * tiled/DP4A-tile shape as iq6_k_q8_K_tiled_dev, with the Q6_K sub-block
 * decode. Without it every S>1 Q6_K matmul falls through to the per-element
 * picolm_quant_matmul (29 ms/call on the MI50). */
static int
q6_k_q8_K_tiled_dev(gpu_device_ctx_t *ctx, picolm_gpu_tensor_t *t, float *y_dev,
                    const float *x_dev, int S, int I, int O, int ys, int x_stride) {
    const int n_super = I / 256;
    size_t qs_bytes    = (size_t)S * I;
    size_t d_bytes     = (size_t)S * n_super * sizeof(float);
    size_t bsums_bytes = (size_t)S * n_super * 16 * sizeof(int16_t);
    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, qs_bytes) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, d_bytes)) return 0;
    if (ctx->q8_k_bsums_cap < bsums_bytes) {
        if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
        if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
            ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
        }
        ctx->q8_k_bsums_cap = bsums_bytes;
    }
    picolm_quantize_q8_K<<<dim3((unsigned)n_super, (unsigned)S), 256, 0, ctx->stream>>>(
        ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, x_dev, I, S, x_stride);
    if (!gpu_ok(gpuGetLastError(), "q8_K quantize (q6_k tiled)")) return 0;
    if (S >= 4) {
        gpu_dispatch_print("matmul_q6_dp4a_dev");
        dim3 grid_dp((unsigned)((O + 7) / 8), (unsigned)((S + 7) / 8));
        picolm_q6_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        return gpu_ok(gpuGetLastError(), "q6_k dp4a matmul (dev)");
    }
    gpu_dispatch_print("matmul_q6_tiled_dev");
    dim3 grid((unsigned)O, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
    picolm_q6_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
        y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
    return gpu_ok(gpuGetLastError(), "q6_k tiled matmul (dev)");
}

/* Q2_K / Q3_K / Q4_K / Q5_K prefill without tensor cores (HIP/CDNA, Pascal):
 * the Q8_K + tiled/DP4A-tile shape of the Q6_K / IQ6_K helpers, with the
 * per-type unit decode (kq_decode_unit in backend_gpu_kernels.cu; Q2_K and
 * Q5_K/Q4_K use the Q8_K bsums for their affine min term). which = 2/3/4/5. */
static int
kquant_q8_K_tiled_dev(gpu_device_ctx_t *ctx, picolm_gpu_tensor_t *t, float *y_dev,
                      const float *x_dev, int S, int I, int O, int ys, int x_stride, int which) {
    const int n_super = I / 256;
    size_t qs_bytes    = (size_t)S * I;
    size_t d_bytes     = (size_t)S * n_super * sizeof(float);
    size_t bsums_bytes = (size_t)S * n_super * 16 * sizeof(int16_t);
    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, qs_bytes) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, d_bytes)) return 0;
    if (ctx->q8_k_bsums_cap < bsums_bytes) {
        if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
        if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
            ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
        }
        ctx->q8_k_bsums_cap = bsums_bytes;
    }
    picolm_quantize_q8_K<<<dim3((unsigned)n_super, (unsigned)S), 256, 0, ctx->stream>>>(
        ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, x_dev, I, S, x_stride);
    if (!gpu_ok(gpuGetLastError(), "q8_K quantize (kquant tiled)")) return 0;
    if (S >= 4) {
        gpu_dispatch_print("matmul_kquant_dp4a_dev");
        dim3 grid_dp((unsigned)((O + 7) / 8), (unsigned)((S + 7) / 8));
        if (which == 2)
            picolm_q2_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(
                y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, ys);
        else if (which == 3)
            picolm_q3_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(
                y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, ys);
        else if (which == 4)
            picolm_q4_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(
                y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, ys);
        else
            picolm_q5_k_q8_K_matmul_dp4a<<<grid_dp, 256, 0, ctx->stream>>>(
                y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, ys);
        return gpu_ok(gpuGetLastError(), "kquant dp4a matmul (dev)");
    }
    gpu_dispatch_print("matmul_kquant_tiled_dev");
    dim3 grid((unsigned)O, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
    if (which == 2)
        picolm_q2_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, ys);
    else if (which == 3)
        picolm_q3_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, ys);
    else if (which == 4)
        picolm_q4_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, ys);
    else
        picolm_q5_k_q8_K_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights, S, I, O, (int)t->row_bytes, ys);
    return gpu_ok(gpuGetLastError(), "kquant tiled matmul (dev)");
}

static int
kquant_gemv_dev(gpu_device_ctx_t *ctx, picolm_gpu_tensor_t *t, float *y_dev,
                const float *x_dev, int I, int O, int ys, int x_stride,
                int which /* 2..6, 141, or the IQ ids 16..23 */, int quantize /* 0: reuse ctx's Q8_K x */) {

    /* IQ4_NL (20): activations are Q8_0 (32-value blocks), not Q8_K --
     * quantize with picolm_quantize_q8_0 and run the dedicated GEMV.
     * Everything else below quantizes Q8_K (256-value super-blocks). */
    if (which == 20) {
        /* TODO: this branch ignores `quantize`. IQ4_NL activations are Q8_0
         * (32-value blocks), not Q8_K, so it re-quantises into the shared
         * ctx->q8_xq / ctx->q8_xd buffers unconditionally. That is only
         * correct because no caller currently passes quantize == 0 for
         * which == 20: kquant_which() excludes IQ4_NL, kquant_gemv_shared()
         * rejects any set containing it, and the SwiGLU fuse only accepts
         * which 2..6. If a shared-quantise caller ever routes an IQ4_NL
         * tensor through here with quantize == 0, this clobbers the Q8_K
         * activation the other GEMVs are about to read. Fix by giving the
         * Q8_0 quantise its own scratch (or quantising only when the
         * buffer is not already Q8_0 for this x). Warn once if it happens. */
        if (!quantize) {
            static int warned = 0;
            if (!warned) {
                warned = 1;
                fprintf(stderr,
                    "WARNING: kquant_gemv_dev IQ4_NL called with quantize=0: "
                    "re-quantising into the shared Q8_K buffers, see TODO above\n");
            }
        }
        if (I % 32 != 0) return 0;
        if (x_stride > 0 && x_stride != I) return 0;
        const int n_blocks = I / 32;
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, (size_t)I) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, (size_t)n_blocks * sizeof(float)))
            return 0;
        if (getenv("PICOLM_GEMV_DBG"))
            fprintf(stderr, "[GEMV] L=%d which=20 I=%d O=%d row_bytes=%d\n",
                    picolm_gpu_dbg_layer, I, O, (int)t->row_bytes);
        int _psn = picolm_gpu_prof_slot("gemv_iq4_NL");
        picolm_gpu_prof_begin(ctx->device);
        picolm_quantize_q8_0<<<dim3((unsigned)n_blocks, 1), 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, x_dev, I, 1);
        if (!gpu_ok(gpuGetLastError(), "q8_0 quantize (iq4nl gemv)")) return 0;
        if (!picolm_iq4nl_gemv_launch(ctx->stream, y_dev, ctx->q8_xq, ctx->q8_xd,
                                      t->weights, I, O, (int)t->row_bytes))
            return 0;
        picolm_gpu_prof_end(_psn);
        return gpu_ok(gpuGetLastError(), "iq4nl gemv (dev)");
    }

    const int n_super = I / 256;
    if (n_super < 1 || I % 256 != 0) return 0;
    if (x_stride > 0 && x_stride != I) return 0;   /* GEMV assumes packed x */

    dim3 q_grid((unsigned)n_super, 1);
    size_t qs_bytes    = (size_t)n_super * 256;
    size_t d_bytes     = (size_t)n_super * sizeof(float);
    size_t bsums_bytes = (size_t)n_super * 16 * sizeof(int16_t);
    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, qs_bytes) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, d_bytes)) return 0;
    if (ctx->q8_k_bsums_cap < bsums_bytes) {
        if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
        if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
            ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
        }
        ctx->q8_k_bsums_cap = bsums_bytes;
    }

    dim3 grid((unsigned)O);
    /* PICOLM_GEMV_DBG=1: one line per K-quant GEMV launch, with the layer it
     * belongs to, so per-token weight traffic can be attributed to individual
     * shapes. Use this rather than dividing a whole-run call count by the
     * token count: that mixes in prefill and overstates the per-token work. */
    if (getenv("PICOLM_GEMV_DBG"))
        fprintf(stderr, "[GEMV] L=%d which=%d I=%d O=%d row_bytes=%d\n",
                picolm_gpu_dbg_layer, which, I, O, (int)t->row_bytes);
    int _ps = picolm_gpu_prof_slot(which == 141 ? "gemv_iq6_K" : which == 2 ? "gemv_q2_K" : which == 3 ? "gemv_q3_K" : which == 4 ? "gemv_q4_K" : which == 5 ? "gemv_q5_K" : which == 139 ? "gemv_iq4_K" : which == 140 ? "gemv_iq5_K" : which == 23 ? "gemv_iq4_XS" : which == 18 ? "gemv_iq3_XXS" : which == 138 ? "gemv_iq3_K" : which == 137 ? "gemv_iq2_K" : which == 21 ? "gemv_iq3_S" : which == 17 ? "gemv_iq2_XS" : which == 22 ? "gemv_iq2_S" : which == 16 ? "gemv_iq2_XXS" : which == 19 ? "gemv_iq1_S" : "gemv_q6_K");
    /* The begin must cover the activation quantize too: it is a real kernel on
     * this stream and, at one launch per matmul call, it is part of the cost
     * being attributed. This used to pass device 0 unconditionally as well,
     * which times the wrong context on a multi-device setup. */
    if (quantize) {
      int _psq = picolm_gpu_prof_slot("quantize_q8");
      picolm_gpu_prof_begin(ctx->device);
      picolm_quantize_q8_K<<<q_grid, 256, 0, ctx->stream>>>(
          ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, x_dev, I, 1, 0);
      picolm_gpu_prof_end(_psq);
      if (!gpu_ok(gpuGetLastError(), "q8_K quantize (dev)")) return 0;
    }
    picolm_gpu_prof_begin(ctx->device);
    if (which == 141) {
        gpu_dispatch_print("matmul_iq6_gemv_dev");
        picolm_iq6_K_gemv<<<grid, 32 * GEMV_WARPS, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights,
            I, O, (int)t->row_bytes, ys);
    } else if (which == 2) {
        gpu_dispatch_print("matmul_q2_gemv_dev");
        picolm_q2_K_gemv<<<grid, 32 * GEMV_WARPS, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights,
            I, O, (int)t->row_bytes, ys);
    } else if (which == 3) {
        gpu_dispatch_print("matmul_q3_gemv_dev");
        picolm_q3_K_gemv<<<grid, 32 * GEMV_WARPS, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, ctx->q8_k_bsums, t->weights,
            I, O, (int)t->row_bytes, ys);
    } else if (which >= 16) {
        /* Unified IQ GEMV: one templated kernel, per-type group dequant.
         * which is the GGUF type id here (139/23/18/138/137/21/17/22/16/19);
         * the K-quants (2..6) and IQ6_K (141) are handled above. */
        gpu_dispatch_print("matmul_iq_gemv_dev");
        if (!picolm_iq_gemv_launch(which, ctx->stream, y_dev, ctx->q8_xq, ctx->q8_xd,
                                   t->weights, I, O, (int)t->row_bytes))
            return 0;
    } else {
        gpu_dispatch_print(which == 4 ? "matmul_q4_gemv_dev" : which == 5 ? "matmul_q5_gemv_dev" : "matmul_q6_gemv_dev");
        picolm_kquant_gemv_w_launch(which, ctx->stream, y_dev, ctx->q8_xq, ctx->q8_xd,
                                    t->weights, I, O, (int)t->row_bytes);
    }
    picolm_gpu_prof_end(_ps);
    return gpu_ok(gpuGetLastError(), "kquant gemv (dev)");
}

/* n K-quant or n Q8_0 GEMVs (decode, S=1) on the same input: quantise x once.
 * The separate picolm_gpu_matmul_dev calls quantised it once each -- on
 * Moistral-11B Q4_K_M that was 7 launches per layer and ~10% of a token. */
static int
kquant_gemv_shared(gpu_device_ctx_t *ctx, picolm_gpu_tensor_t **t, float **y, int n,
                   const float *x_dev, int x_stride) {
    const int I = t[0]->I;
    if (picolm_gpu_no_gemv() || (x_stride > 0 && x_stride != I)) return 0;
    int all_q8 = 1;
    for (int i = 0; i < n; i++)
        if (!t[i] || !y[i] || t[i]->I != I || t[i]->qtype != GGUF_TYPE_Q8_0) all_q8 = 0;
    if (all_q8 && I % 32 == 0 && n <= 3) {   /* Q8_0: one quantise, one GEMV launch */
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, (size_t)I) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, (size_t)(I / 32) * sizeof(float))) return 0;
        picolm_quantize_q8_0<<<dim3((unsigned)(I / 32), 1), 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, x_dev, I, 1);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (shared)")) return 0;
        picolm_gemv_rows_t rows;   /* one launch over all n matrices */
        int end = 0;
        for (int i = 0; i < 3; i++) {
            rows.w[i] = i < n ? t[i]->weights : NULL;
            rows.y[i] = i < n ? y[i] : NULL;
            if (i < n) end += t[i]->O;
            rows.o_end[i] = end;
        }
        rows.n = n;
        int _ps = picolm_gpu_prof_slot("gemv_q8_0");
        picolm_gpu_prof_begin(ctx->device);
        picolm_q8_0_gemv_rows<<<dim3((unsigned)end), 32 * GEMV_WARPS, 0, ctx->stream>>>(
            rows, ctx->q8_xq, ctx->q8_xd, I, (int)t[0]->row_bytes);
        picolm_gpu_prof_end(_ps);
        return gpu_ok(gpuGetLastError(), "q8 gemv (shared)");
    }
    if (I % 256 != 0) return 0;
    for (int i = 0; i < n; i++)
        if (!t[i] || !y[i] || t[i]->I != I || t[i]->O < 8 || !kquant_which(t[i]->qtype)) return 0;
    for (int i = 0; i < n; i++)
        if (!kquant_gemv_dev(ctx, t[i], y[i], x_dev, I, t[i]->O, t[i]->O, x_stride,
                             kquant_which(t[i]->qtype), i == 0)) return 0;
    return 1;
}

/* PICOLM_LAUNCH_TMR=1: accumulate the CPU wall time spent inside
 * picolm_gpu_matmul_dev itself (i.e. enqueue cost, NOT GPU execution), and
 * report it at exit. This is the number that decides whether a decode token is
 * launch-bound; PICOLM_GPU_PROF cannot see it because its events measure the
 * stream, not the host. */
static double g_launch_ms = 0.0;
static long   g_launch_n  = 0;
static int    g_launch_on = -1;
static double lt_now(void)
{
#if defined(_WIN32)
    LARGE_INTEGER f, t;
    QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (double)t.QuadPart * 1000.0 / (double)f.QuadPart;
#else
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
#endif
}
/* Volta prefill takes the dequantise + fp16 GEMM path (picolm_h16_gemm_launch) for
 * batches of at least PICOLM_H16_MIN tokens (default 128); PICOLM_H16_GEMM=0 turns it off. */
static int h16_prefill_wanted(const gpu_device_ctx_t *ctx, int S) {
    static int h16 = -1, h16_min = 128;
    if (h16 < 0) {
        const char *e = getenv("PICOLM_H16_GEMM"), *m = getenv("PICOLM_H16_MIN");
        h16 = !(e && atoi(e) == 0);
        if (m && atoi(m) > 0) h16_min = atoi(m);
    }
    return h16 && ctx->has_hmma && S >= h16_min;
}

/* The IQ grid types (IQ2_XXS / IQ2_XS / IQ3_XXS / IQ2_S) have only the one-token
 * GEMV and the generic picolm_quant_matmul below the h16 threshold, and the
 * generic kernel is far slower than dequantising once (~35 ms vs ~1 ms for a
 * 60-token 4096 x 12288 IQ2_S projection): they take the h16 GEMM from two
 * tokens on, unless PICOLM_H16_MIN is set. */
static int h16_prefill_wanted_t(const gpu_device_ctx_t *ctx, int S, int qt) {
    if (h16_prefill_wanted(ctx, S)) return 1;
    const int iq_grid = qt == GGUF_TYPE_IQ2_XXS || qt == GGUF_TYPE_IQ2_XS || qt == GGUF_TYPE_IQ3_XXS ||
                        qt == GGUF_TYPE_IQ2_S;
    static int min_set = -1;
    if (min_set < 0) min_set = getenv("PICOLM_H16_MIN") ? 1 : 0;
    return iq_grid && S >= 2 && !min_set && h16_prefill_wanted(ctx, 1 << 30);
}

/* On Volta prefill the fp16 GEMM (picolm_h16_gemm_volta_t or cuBLAS) beats the
 * int8 IMMA/HMMA kernels the fused Q8_0 QKV and gate+up calls use, so those
 * calls decline and the callers run the projections one by one through
 * picolm_gpu_matmul_dev. */
static int q8_fused_declines(const gpu_device_ctx_t *ctx, int S, int I) {
    return h16_prefill_wanted(ctx, S) && I % 256 == 0;
}

extern "C" void picolm_gpu_launch_tmr_report(void) {
    if (g_launch_on != 1 || g_launch_n == 0) return;
    fprintf(stderr, "[LNTMR] %ld matmul_dev calls, %.1f ms total, %.1f us/call (HOST side only)\n",
            g_launch_n, g_launch_ms, 1000.0 * g_launch_ms / (double)g_launch_n);
}

static int
matmul_dev_impl(picolm_gpu_tensor_t *t, float *y_dev, const float *x_dev,
                int S, int device, int y_stride, int x_stride) {
    if (!t || !y_dev || !x_dev || S < 1) return 0;
    if (t->I < 64) return 0;  /* O gate removed: blocked K/V projections with O<256 */
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;

    int I = t->I, O = t->O;
    int ys = y_stride > 0 ? y_stride : O;

    /* One token through an IQ grid type (IQ2_XS / IQ3_XXS / IQ2_S): float-activation
     * GEMV, several rows per warp. The generic picolm_quant_matmul fallback took
     * ~0.65 ms for a 4096 x 12288 IQ2_S projection. */
    if (S == 1 && (t->qtype == GGUF_TYPE_IQ2_XS || t->qtype == GGUF_TYPE_IQ3_XXS || t->qtype == GGUF_TYPE_IQ2_S) &&
        !picolm_gpu_force_f32() && !getenv("PICOLM_NO_IQ_GEMV") &&
        picolm_iq_f32_gemv_launch((int)t->qtype, ctx->stream, y_dev, x_dev, t->weights, I, O, (int)t->row_bytes)) {
        gpu_dispatch_print("matmul_iq_gemv_dev");
        return gpu_ok(gpuGetLastError(), "iq gemv (dev)");
    }

    /* Volta prefill (has_hmma, S >= PICOLM_H16_MIN, default 128): the weights are
     * dequantised to fp16 once per call, the activations converted to fp16, and one
     * dense tensor-core GEMM (picolm_h16_gemm_volta_t) does the product. The fused
     * kernels below decode every weight once per 128-token tile. Q4_K/Q5_K/Q6_K/
     * Q8_0/IQ3_S (and the IQ grid types/IQ4_NL for glm4moe experts);
     * PICOLM_H16_GEMM=0 keeps the fused kernels. */
    {
        if (h16_prefill_wanted_t(ctx, S, (int)t->qtype) && picolm_h16_supported((int)t->qtype) &&
            (I % 256 == 0 || (t->qtype == GGUF_TYPE_IQ4_NL && I % 32 == 0)) &&
            (x_stride <= 0 || x_stride >= I) && !picolm_gpu_force_f32()) {
            static __half *wbuf[PICOLM_GPU_MAX_DEVICES], *xbuf[PICOLM_GPU_MAX_DEVICES];
            static size_t wcap[PICOLM_GPU_MAX_DEVICES], xcap[PICOLM_GPU_MAX_DEVICES];
            const int di = ctx->device >= 0 && ctx->device < PICOLM_GPU_MAX_DEVICES ? ctx->device : 0;
            const size_t wn = (size_t)O * I, xn = (size_t)S * I + (size_t)2 * S + 64;   /* + per-row scales */
            int ok = 1;
            if (wcap[di] < wn) {
                if (wbuf[di]) gpuFree(wbuf[di]);
                wbuf[di] = NULL; wcap[di] = 0;
                if (gpuMalloc((void **)&wbuf[di], wn * sizeof(__half)) == gpuSuccess) wcap[di] = wn;
                else { (void)gpuGetLastError(); ok = 0; }
            }
            if (ok && xcap[di] < xn) {
                if (xbuf[di]) gpuFree(xbuf[di]);
                xbuf[di] = NULL; xcap[di] = 0;
                if (gpuMalloc((void **)&xbuf[di], xn * sizeof(__half)) == gpuSuccess) xcap[di] = xn;
                else { (void)gpuGetLastError(); ok = 0; }
            }
            if (ok) {
                gpu_dispatch_print("matmul_h16_volta_dev");
                float *xsc = (float *)(xbuf[di] + (((size_t)S * I + 63) & ~(size_t)63));
                if (picolm_dequant_f16_launch(ctx->stream, wbuf[di], t->weights, (int)t->qtype, I, O, (int)t->row_bytes) &&
                    picolm_f32_to_f16_launch(ctx->stream, xbuf[di], xsc, x_dev, S, I, x_stride) &&
                    picolm_h16_gemm_launch(ctx->stream, y_dev, wbuf[di], xbuf[di], xsc, S, I, O, ys))
                    return gpu_ok(gpuGetLastError(), "h16 gemm (dev)");
                (void)gpuGetLastError();
            }
        }
    }

    /* fp16 tensor-core GEMM with in-smem dequant (Q5_K / Q6_K / IQ6_K / IQ4_K /
     * IQ5_K / IQ4_XS / IQ3_XXS / IQ3_K / IQ2_K / IQ3_S / IQ2_XS / IQ2_S /
     * IQ2_XXS / IQ1_S / IQ4_NL / Q8_0) for prefill batches. No Q8_0 activation
     * quantisation and no per-sub-block
     * epilogue; see backend_gpu_gemm_f16.cuh. Enabled by default; opt out
     * with PICOLM_F16_GEMM=0.
     * PICOLM_F16_GEMM_MIN_S sets the smallest batch it takes (default 32);
     * PICOLM_GEMM_F16_TILE=BMxBN forces a tile shape. Falls through to the int8 kernels
     * whenever the launcher declines (alignment, shape, shared memory).
     * Q8_0_R8 (type 203) tensors are repacked to plain Q8_0 at upload time, so they
     * arrive here as GGUF_TYPE_Q8_0 and take this path for free. IQ6_K (141) and
     * IQ4_K (139) need S >= f16g_min_s to beat their int8 paths (S==1 keeps the
     * GEMV below). */
    {
        static int f16g = -1, f16g_min_s = 2;
        if (f16g < 0) {
            const char *e = getenv("PICOLM_F16_GEMM");
            f16g = (!e || atoi(e)) ? 1 : 0;
            const char *m = getenv("PICOLM_F16_GEMM_MIN_S");
            if (m && atoi(m) > 0) f16g_min_s = atoi(m);
        }
        if (f16g && ctx->has_imma && !picolm_gpu_no_imma() && S >= f16g_min_s) {
            const int fmt = t->qtype == GGUF_TYPE_Q5_K ? 5 : t->qtype == GGUF_TYPE_Q6_K ? 6
                          : t->qtype == GGUF_TYPE_IQ6_K ? 7
                          : t->qtype == GGUF_TYPE_Q8_0 ? 8
                          : t->qtype == GGUF_TYPE_IQ4_K ? 9
                          : t->qtype == GGUF_TYPE_IQ3_XXS ? 10
                          : t->qtype == GGUF_TYPE_IQ4_XS ? 11
                          : t->qtype == GGUF_TYPE_IQ3_K ? 12
                          : t->qtype == GGUF_TYPE_IQ2_K ? 13
                          : t->qtype == GGUF_TYPE_IQ3_S ? 14
                          : t->qtype == GGUF_TYPE_IQ2_XS ? 15
                          : t->qtype == GGUF_TYPE_IQ2_S ? 16
                          : t->qtype == GGUF_TYPE_IQ2_XXS ? 17
                          : t->qtype == GGUF_TYPE_IQ1_S ? 18
                          : t->qtype == GGUF_TYPE_IQ4_NL ? 19
                          : t->qtype == GGUF_TYPE_IQ5_K ? 20 : 0;
            if (fmt && picolm_gpu_gemm_f16_launch(ctx->stream, fmt, y_dev, x_dev, t->weights,
                                                  S, I, O, (size_t)t->row_bytes, x_stride, y_stride)) {
                gpu_dispatch_print("matmul_f16_gemm_dev");
                return 1;
            }
        }
    }

    if (t->qtype == GGUF_TYPE_Q8_0 && !picolm_gpu_force_f32()) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        /* The zero-fill only exists for the IMMA tile tail: those kernels read
         * S_padded rows and would otherwise pick up stale data from a previous,
         * larger S. The GEMV (S==1) reads exactly I values and touches no
         * padding, so it does not need it -- and at ~350 launches per decode
         * token, two extra driver calls per launch is real CPU time on the
         * critical path. Decided once, used by both this and the dispatch. */
        const int gemv_path = (S == 1 && O >= 1 && !picolm_gpu_no_gemv());
        if (!gemv_path) {
            gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
            gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
        }
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;

        /* Decode fast path: a real GEMV, one warp per weight row.
         *
         * Taken only at S==1. Everything below shapes a tensor-core tile, and
         * at S=1 that means 16 rows of mma for 1 useful row (94% waste) with
         * one 32-thread block per 8 output columns. GEMV streams each weight
         * row exactly once and does no padding work.
         *
         * PICOLM_NO_GEMV=1 forces the IMMA path back on, for A/B measurement
         * and for bisecting any numerical difference to a single kernel.
         * (PICOLM_NO_DP4A=1 separately forces the scalar int8 dot inside the
         * GEMV, so the two switches isolate the kernel shape from the ISA.) */
        if (gemv_path) {
            gpu_dispatch_print("matmul_q8_gemv_dev");
            /* One output row per block; all GEMV_WARPS warps of the block
             * cooperate on it (see the kernel comment for why cooperating on
             * one row beats assigning one row per warp). */
            dim3 grid((unsigned)O);
            if (getenv("PICOLM_GEMV_DBG"))
                fprintf(stderr, "[GEMV] L=%d which=8 I=%d O=%d row_bytes=%d\n",
                        picolm_gpu_dbg_layer, I, O, (int)t->row_bytes);
            int _ps = picolm_gpu_prof_slot("gemv_q8_0");
            picolm_gpu_prof_begin(device);
            picolm_q8_0_gemv<<<grid, 32 * GEMV_WARPS, 0, ctx->stream>>>(
                y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, I, O, (int)t->row_bytes, ys);
            picolm_gpu_prof_end(_ps);
            if (gpu_ok(gpuGetLastError(), "q8 gemv (dev)")) return 1;
            /* fall through to the tile paths if the GEMV launch failed */
        }

        /* Same selector as the host path. GEMV was already tried above, so
         * allow_gemv=0 here; everything else is shared. */
        if (!q8mm_launch(q8mm_pick(ctx, S, O, t->row_bytes, 0), ctx,
                         y_dev, ctx->q8_xq, ctx->q8_xd, t, S, I, O,
                         (int)t->row_bytes, ys)) return 0;
        if (!gpu_ok(gpuGetLastError(), "q8 matmul (dev)")) return 0;
        return 1;
    }

    /* Q4_0 / IQ4_NL x Q8_0 tiled path (device) -- the non-tensor-core
     * counterpart of the Q8_0 tiled kernel above.
     *
     * Without IMMA/FA3/h16 (HIP/CDNA, Pascal) Q4_0 and IQ4_NL had no fast
     * kernel at all: prefill and decode both fell through to the per-element
     * picolm_quant_matmul, 20-30x slower (2.9 ms vs ~0.1 ms for a 4096x6656
     * Q4_0 call on the MI50; a Muse-Glimmer prefill was 57% Q4_0 and a
     * Fimbulvetr IQ4_NL prefill 99%). Same Q8_0 activations as the Q8_0
     * branch, same tiling as picolm_q8_q8_matmul_tiled, weight block of 18
     * bytes (fp16 d + 16 nibbles) decoded on the fly.
     *
     * has_imma/has_hmma keep the tensor-core GPUs on their existing kernels;
     * row_bytes+2048 <= 49152 is the shared-memory limit the Q8_0 tiled
     * kernel uses (the weight row is staged in dynamic shared memory). */
    if ((t->qtype == GGUF_TYPE_Q4_0 || t->qtype == GGUF_TYPE_IQ4_NL) &&
        !ctx->has_imma && !ctx->has_hmma && !picolm_gpu_force_f32() &&
        /* IQ4_NL S==1 already has its own GEMV (kquant_gemv_dev, lower down);
         * Q4_0 has none, so this branch is its decode path too. */
        (S > 1 || t->qtype == GGUF_TYPE_Q4_0) &&
        O >= 1 && (I % 32) == 0 &&
        t->row_bytes + 2048 <= 49152) {
        int n_blocks = I / 32;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;
        gpu_dispatch_print("matmul_q4_0_tiled_dev");
        dim3 grid((unsigned)O, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
        /* The DP4A-tile kernel (8 rows x 8 tokens per block) is 2-3x faster
         * than the tiled one once there is a full token tile to fill; at
         * S < 8 most of its tile is empty and the tiled kernel wins. Both
         * give the same (bit-identical) result, see the kernel comments. */
        if (S >= 8) {
            dim3 gdp((unsigned)((O + 7) / 8), (unsigned)((S + 7) / 8));
            if (t->qtype == GGUF_TYPE_IQ4_NL)
                picolm_iq4nl_q8_matmul_dp4a<<<gdp, 256, 0, ctx->stream>>>(
                    y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
            else
                picolm_q4_0_q8_matmul_dp4a<<<gdp, 256, 0, ctx->stream>>>(
                    y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        } else if (t->qtype == GGUF_TYPE_IQ4_NL)
            picolm_iq4nl_q8_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
                y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        else
            picolm_q4_0_q8_matmul_tiled<<<grid, 256, (unsigned)t->row_bytes, ctx->stream>>>(
                y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q4_0 tiled matmul (dev)")) return 0;
        return 1;
    }

    /* Q4_0 x Q8_0 IMMA path (device) */
    if (t->qtype == GGUF_TYPE_Q4_0 && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;
        gpu_dispatch_print("matmul_q4_0_imma_dev");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q4_0_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q4_0 matmul (dev)")) return 0;
        return 1;
    }

    /* Q4_1 x Q8_0 IMMA path (device) */
    if (t->qtype == GGUF_TYPE_Q4_1 && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;
        gpu_dispatch_print("matmul_q4_1_imma_dev");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q4_1_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q4_1 matmul (dev)")) return 0;
        return 1;
    }

    /* TODO: Q6_K decode warp-shuffle path (device, S=1) -- DISABLED: out-of-bounds ql read
     * Same root cause as host path above. See comment at line ~701 and
     * /data4/work/notes/picolm/q6k-decode-warp-bug.md for details. */
    if (0 && t->qtype == GGUF_TYPE_Q6_K && S == 1 && I % 256 == 0) {
        gpu_dispatch_print("matmul_q6_decode_dev");
        dim3 grid((unsigned)O);
        picolm_q6_k_decode_warp<<<grid, 32, 0, ctx->stream>>>(
            y_dev, x_dev, t->weights, I, O, (int)t->row_bytes);
        if (!gpu_ok(gpuGetLastError(), "q6 decode warp (dev)")) return 0;
        return 1;
    }

    /* Q2_0 x Q8_0 IMMA path (device) */
    if (t->qtype == GGUF_TYPE_Q2_0 && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;
        gpu_dispatch_print("matmul_q2_0_imma_dev");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q2_0_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q2_0 matmul (dev)")) return 0;
        return 1;
    }

    /* Q1_0 x Q8_0 IMMA path (device) */
    if (t->qtype == GGUF_TYPE_Q1_0 && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;
        gpu_dispatch_print("matmul_q1_0_imma_dev");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q1_0_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q1_0 matmul (dev)")) return 0;
        return 1;
    }

    /* Q2_K x Q8_0 IMMA path (device) */
    /* IQ6_K: decode GEMV against Q8_K (mirrors the CPU, whose IQ6_K vec_dot
     * also consumes Q8_K). Guarded on (I % 256) == 0 like the other K-quants.
     * The generic picolm_quant_matmul fallback below has no IQ6_K dequant case,
     * so without this an IQ6_K tensor simply declines (returns 0) and the
     * caller falls back to the CPU. */
    if (t->qtype == GGUF_TYPE_IQ6_K && S >= 1 && O >= 8 && I % 256 == 0) {
        /* S==1 -> the purpose-built GEMV. Anything else falls through to the
         * generic picolm_quant_matmul below, which now has a case 141
         * per-element dequant. (An earlier version returned 0 here, which
         * looked safe but silently disabled IQ6_K for ALL of prefill: the
         * dequant case could never be reached.) */
        if (S == 1 && !picolm_gpu_no_gemv() && kquant_gemv_dev(ctx, t, y_dev, x_dev, I, O, ys, x_stride, 141, 1))
            return 1;
        /* S > 1 on Volta: tensor cores. PICOLM_NO_Q8_HMMA=1 keeps the dequant path. */
        if (S > 1 && ctx->has_hmma && picolm_gpu_q8_hmma() &&
            iq6_k_hmma_dev(ctx, t, y_dev, x_dev, S, I, O, ys, x_stride))
            return 1;
        /* S > 1 without tensor cores (HIP/CDNA, Pascal), and the Volta
         * fallback when hmma is off: the tiled Q8_K GEMM. Guarded like the
         * other tiled kernels (the weight row is staged in dynamic shared
         * memory; row_bytes+2048 is the same limit picolm_q8_q8_matmul_tiled
         * is dispatched under). */
        if (S > 1 && !picolm_gpu_force_f32() &&
            (int)t->row_bytes + 2048 <= 49152 &&
            iq6_k_q8_K_tiled_dev(ctx, t, y_dev, x_dev, S, I, O, ys, x_stride))
            return 1;
    }

    /* K-quant decode on the GEMVs on any GPU; the has_imma branches below
     * used to be the only way in (see the host path). */
    if (S == 1 && O >= 8 && I % 256 == 0 && kquant_which(t->qtype) && !picolm_gpu_no_gemv() &&
        kquant_gemv_dev(ctx, t, y_dev, x_dev, I, O, ys, x_stride, kquant_which(t->qtype), 1))
        return 1;
    /* K-quant prefill (S > 1) on Volta tensor cores. PICOLM_NO_Q8_HMMA=1
     * keeps the paths below. */
    if (S > 1 && ctx->has_hmma && picolm_gpu_q8_hmma() && O >= 8 && I % 256 == 0 &&
        (t->qtype == GGUF_TYPE_Q4_K || t->qtype == GGUF_TYPE_Q5_K || t->qtype == GGUF_TYPE_Q6_K) &&
        kquant_hmma_dev(ctx, t, y_dev, x_dev, S, I, O, ys, x_stride))
        return 1;

    /* Q6_K prefill without tensor cores (HIP/CDNA, Pascal): tiled Q8_K GEMM
     * against the native Q6_K blocks. !has_imma: on Turing+ the Q6_K IMMA
     * branch below (and the f16 GEMM) keep ownership. */
    if (S > 1 && t->qtype == GGUF_TYPE_Q6_K && !ctx->has_imma && !picolm_gpu_force_f32() &&
        (int)t->row_bytes + 2048 <= 49152 &&
        q6_k_q8_K_tiled_dev(ctx, t, y_dev, x_dev, S, I, O, ys, x_stride))
        return 1;

    /* Q2_K / Q3_K / Q4_K / Q5_K prefill without tensor cores (HIP/CDNA,
     * Pascal): same idea with the per-type unit decode. !has_imma so the
     * IMMA branches below (and the f16 GEMM) keep the tensor-core GPUs. */
    if (S > 1 && !ctx->has_imma && !picolm_gpu_force_f32() &&
        (t->qtype == GGUF_TYPE_Q2_K || t->qtype == GGUF_TYPE_Q3_K ||
         t->qtype == GGUF_TYPE_Q4_K || t->qtype == GGUF_TYPE_Q5_K) &&
        (int)t->row_bytes + 2048 <= 49152 &&
        kquant_q8_K_tiled_dev(ctx, t, y_dev, x_dev, S, I, O, ys, x_stride, kquant_which(t->qtype)))
        return 1;

    if (t->qtype == GGUF_TYPE_Q2_K && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8 && I % 256 == 0) {
        if (S == 1 && !picolm_gpu_no_gemv() && kquant_gemv_dev(ctx, t, y_dev, x_dev, I, O, ys, x_stride, 2, 1))
            return 1;
        int n_blocks = I / 32;
        if (n_blocks < 1) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;
        gpu_dispatch_print("matmul_q2_imma_dev");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q2_k_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q2 matmul (dev)")) return 0;
        return 1;
    }

    /* Q3_K x Q8_0 IMMA path (device) */
    if (t->qtype == GGUF_TYPE_Q3_K && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8 && I % 256 == 0) {
        if (S == 1 && !picolm_gpu_no_gemv() && kquant_gemv_dev(ctx, t, y_dev, x_dev, I, O, ys, x_stride, 3, 1))
            return 1;
        int n_blocks = I / 32;
        if (n_blocks < 1) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;
        gpu_dispatch_print("matmul_q3_imma_dev");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q3_k_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q3 matmul (dev)")) return 0;
        return 1;
    }

    /* Q6_K x Q8_0 IMMA path (device): quantize activations to Q8_0, native Q6_K weights.
     * Uses picolm_q6_q8_matmul_imma (m16n8k32 tensor cores, 2 IMMA per K-step). */
    if (t->qtype == GGUF_TYPE_Q6_K && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8 && I % 256 == 0) {
        /* Decode fast path: Q6_K GEMV against Q8_K activations. */
        if (S == 1 && !picolm_gpu_no_gemv() && kquant_gemv_dev(ctx, t, y_dev, x_dev, I, O, ys, x_stride, 6, 1))
            return 1;
        int n_blocks = I / 32;
        if (n_blocks < 1) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32*sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32*sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;
        /* Multi-tile: see picolm_q6_k_q8_matmul_imma_mt. Weights were being
         * re-read once per 16-token block, exactly as Q5_K was.
         * PICOLM_NO_MT_Q6K=1 restores the single-tile kernel for A/B. */
        static int no_mt_q6k = -1;
        if (no_mt_q6k < 0) no_mt_q6k = getenv("PICOLM_NO_MT_Q6K") ? 1 : 0;
        if (!no_mt_q6k && S > 16) {
            gpu_dispatch_print("matmul_q6_imma_mt_dev");
            /* Same stride rule as the Q5_K launch above: blockIdx.y maps to
             * 16*Q6K_TILES_S rows, so the grid must divide by that. */
            dim3 grid((unsigned)((O + 7) / 8),
                      (unsigned)((S + 16 * Q6K_TILES_S - 1) / (16 * Q6K_TILES_S)));
            int smt = Q6K_TILES_S * 32 * 4 * (int)sizeof(float);
            picolm_q6_k_q8_matmul_imma_mt<<<grid, 32, smt, ctx->stream>>>(
                y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
            if (gpu_ok(gpuGetLastError(), "q6 matmul mt (dev)")) return 1;
        }
        gpu_dispatch_print("matmul_q6_imma_dev");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q6_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q6 matmul (dev)")) return 0;

        return 1;
    }

    /* Q5_K x Q8_0 IMMA path (device) -- ENABLED */
    if (t->qtype == GGUF_TYPE_Q5_K && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8 && I % 256 == 0) {
        /* Decode fast path: Q5_K GEMV against Q8_K activations, matching the
         * CPU's activation format for K-quant weights. */
        if (S == 1 && !picolm_gpu_no_gemv() && kquant_gemv_dev(ctx, t, y_dev, x_dev, I, O, ys, x_stride, 5, 1))
            return 1;
        int n_blocks = I / 32;
        if (n_blocks < 1) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;
        /* Multi-tile kernel: decode the weight fragment once per k-block and
         * reuse it across Q5K_TILES_S 16-row tiles. The single-tile kernel
         * re-streams every weight byte once per 16-token block, which at a
         * 512-token ubatch is a 32x read amplification -- measured as kernel
         * time scaling exactly linearly with token count (1.03/2.10/4.27 ms
         * per call at 128/256/512 tokens).
         * PICOLM_NO_MT_Q5K=1 restores the single-tile kernel for A/B. */
        static int no_mt_q5k = -1;
        if (no_mt_q5k < 0) no_mt_q5k = getenv("PICOLM_NO_MT_Q5K") ? 1 : 0;
        /* Multi-warp kernel first: 8 warps per block instead of 1. The
         * single-warp multi-tile kernel measured 4% of bandwidth and 3.4% of
         * int8 peak simultaneously, i.e. occupancy-bound, which a 32-thread
         * block cannot fix. PICOLM_NO_W8_Q5K=1 falls back to it. */
        static int no_w8_q5k = -1;
        if (no_w8_q5k < 0) no_w8_q5k = getenv("PICOLM_NO_W8_Q5K") ? 1 : 0;
        if (!no_w8_q5k && !no_mt_q5k && S > 16) {
            unsigned gy = (unsigned)((S + 16 * Q5K_TILES_S - 1) / (16 * Q5K_TILES_S));
            unsigned gx = (unsigned)((O + 8 * Q5KW_WARPS - 1) / (8 * Q5KW_WARPS));
            int smt = 0;   /* register accumulators now; no dynamic shared memory */

            /* Superblock-unrolled inner loop: 8 back-to-back mma into
             * independent accumulators, then 8 epilogues, instead of
             * one mma alternating with scalar work.
             * PICOLM_NO_SB_Q5K=1 selects the plain w8 kernel for A/B. */
            static int no_sb_q5k = -1;
            if (no_sb_q5k < 0) no_sb_q5k = getenv("PICOLM_NO_SB_Q5K") ? 1 : 0;
            if (!no_sb_q5k && (I % 256) == 0) {
                gpu_dispatch_print("matmul_q5_imma_sb_dev");
                picolm_q5_k_q8_matmul_imma_sb<<<dim3(gx, gy), 32 * Q5KW_WARPS, 0, ctx->stream>>>(
                    y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
                gpuError_t sbe = gpuGetLastError();
                if (sbe == gpuSuccess) return 1;
                fprintf(stderr, "ERROR: q5 sb kernel LAUNCH FAILED (%d)\n", (int)sbe);
                gpuGetLastError();
            }
            gpu_dispatch_print("matmul_q5_imma_w8_dev");
            picolm_q5_k_q8_matmul_imma_w8<<<dim3(gx, gy), 32 * Q5KW_WARPS, smt, ctx->stream>>>(
                y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
            if (gpu_ok(gpuGetLastError(), "q5 matmul w8 (dev)")) return 1;
        }
        if (!no_mt_q5k && S > 16) {
            gpu_dispatch_print("matmul_q5_imma_mt_dev");
            /* Cap the tile count so short chunks stay wide: with a fixed 32
             * tiles a 64-token ubatch would launch O/8 blocks of which each
             * uses 4 tiles, wasting 87% of the accumulator work. Using
             * ceil(S/16) when that is smaller keeps the grid shape matched
             * to the work actually present. */
            /* The kernel derives tile_s0 = blockIdx.y * 16 * Q5K_TILES_S from
             * the COMPILE-TIME constant, so the grid must use that same
             * stride. Capping the stride here (while the kernel kept using
             * Q5K_TILES_S) made the blocks overlap and skip rows, which is
             * what produced a different argmax at 423 tokens. Cap the ROW
             * COUNT per block of the grid instead: with tiles_s < Q5K_TILES_S
             * every block still owns Q5K_TILES_S tiles-worth of stride and
             * simply processes fewer of them, which the kernel already
             * handles through n_tiles. */
            dim3 grid((unsigned)((O + 7) / 8),
                      (unsigned)((S + 16 * Q5K_TILES_S - 1) / (16 * Q5K_TILES_S)));
            int smt = Q5K_TILES_S * 32 * 4 * (int)sizeof(float);
            picolm_q5_k_q8_matmul_imma_mt<<<grid, 32, smt, ctx->stream>>>(
                y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
            if (gpu_ok(gpuGetLastError(), "q5 matmul mt (dev)")) return 1;
        }
        gpu_dispatch_print("matmul_q5_imma_dev");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q5_k_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q5 matmul (dev)")) return 0;
        return 1;
    }

    /* Q4_K x Q8_0 IMMA path (device) -- ENABLED */
    if (t->qtype == GGUF_TYPE_Q4_K && ctx->has_imma && !picolm_gpu_no_imma() && S >= 1 && O >= 8 && I % 256 == 0) {
        if (S == 1 && !picolm_gpu_no_gemv() && kquant_gemv_dev(ctx, t, y_dev, x_dev, I, O, ys, x_stride, 4, 1))
            return 1;
        int n_blocks = I / 32;
        if (n_blocks < 1) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        if (x_stride > 0) {
            picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        } else {
            picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
                ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
        }
        if (!gpu_ok(gpuGetLastError(), "q8 quantize (dev)")) return 0;

        gpu_dispatch_print("matmul_q4_imma_dev");
        dim3 grid((unsigned)((O + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q4_k_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q4 matmul (dev)")) return 0;
        return 1;
    }

    /* FP16/BF16 tiled path for device-resident tensors.
     * Tiled kernel assumes contiguous x (stride == I); fall through to
     * generic path when x_stride is set and differs from I. */
    if ((t->qtype == GGUF_TYPE_F16 || t->qtype == GGUF_TYPE_BF16) &&
        (x_stride <= 0 || x_stride == I) &&
        S >= F16_TILE_S && (int)t->row_bytes + 2048 <= 49152) {
        dim3 grid((unsigned)O, (unsigned)((S + F16_TILE_S - 1) / F16_TILE_S));
        unsigned smem = (unsigned)(t->row_bytes + 256 * sizeof(double));
        if (t->qtype == GGUF_TYPE_F16) {
            gpu_dispatch_print("matmul_f16_tiled_dev");
            picolm_f16_f16_matmul_tiled<<<grid, 256, smem, ctx->stream>>>(
                y_dev, x_dev, (const uint16_t *)t->weights, S, I, O,
                (int)t->row_bytes, ys);
        } else {
            gpu_dispatch_print("matmul_bf16_tiled_dev");
            picolm_bf16_f32_matmul_tiled<<<grid, 256, smem, ctx->stream>>>(
                y_dev, x_dev, (const uint16_t *)t->weights, S, I, O,
                (int)t->row_bytes, ys);
        }
        if (!gpu_ok(gpuGetLastError(), "f16 tiled matmul (dev)")) return 0;
        return 1;
    }

    if (t->qtype == GGUF_TYPE_Q8_0) {
        /* Fallback: use per-thread F32 dequant for Q8_0 */
        gpu_dispatch_print("matmul_quant_dev_fallback");
        dim3 grid((unsigned)O, (unsigned)S);
        picolm_quant_matmul<<<grid, 256, 0, ctx->stream>>>(y_dev, x_dev, t->weights,
                                            t->qtype, S, I, O,
                                            (int)t->row_bytes, x_stride, ys);
        if (!gpu_ok(gpuGetLastError(), "q8 matmul f32 fallback (dev)")) return 0;
        return 1;
    }
    /* F32 single row (the MoE router at decode): float4 loads, a block per
     * output. picolm_quant_matmul took 9.5 us for 256 x 2048. */
    if (t->qtype == GGUF_TYPE_F32 && S == 1 && I % 4 == 0 && (x_stride <= 0 || x_stride == I)) {
        gpu_dispatch_print("matmul_f32_gemv_dev");
        picolm_f32_gemv_block<<<(unsigned)O, 128, 0, ctx->stream>>>(y_dev, x_dev, (const float *)t->weights, I, O, NULL);
        if (!gpu_ok(gpuGetLastError(), "f32 gemv (dev)")) return 0;
        return 1;
    }
    /* F32 batch (the MoE router in prefill: 4096 x 128 at S = 2048 took 5.4 ms
     * through picolm_quant_matmul): a block per token, its row in shared memory,
     * a warp per output, float4 loads. */
    if (t->qtype == GGUF_TYPE_F32 && S > 1 && I % 4 == 0 && I <= 8192 && O <= 4096 &&
        !((uintptr_t)x_dev & 15) && (x_stride <= 0 || x_stride % 4 == 0)) {
        gpu_dispatch_print("matmul_f32_rows_dev");
        picolm_f32_gemm_rows<<<(unsigned)S, 256, (size_t)I * sizeof(float), ctx->stream>>>(
            y_dev, x_dev, (const float *)t->weights, I, O, x_stride > 0 ? x_stride : I, ys);
        if (!gpu_ok(gpuGetLastError(), "f32 rows (dev)")) return 0;
        return 1;
    }
    /* Non-Q8_0 types: use per-thread dequant + F32 accumulation */
    gpu_dispatch_print("matmul_quant_dev");
    dim3 grid((unsigned)O, (unsigned)S);
    picolm_quant_matmul<<<grid, 256, 0, ctx->stream>>>(y_dev, x_dev, t->weights,
                                        t->qtype, S, I, O,
                                        (int)t->row_bytes, x_stride, ys);
    if (!gpu_ok(gpuGetLastError(), "matmul launch (dev)")) return 0;
    /* Debug removed: was reading y_dev on default stream while kernel ran on ctx->stream */
    return 1;
}

/* Slot name for one matmul_dev call, split by S.
 *
 * Every quant type has its own 30-line copy-pasted activation-quantize block
 * inside matmul_dev_impl (the survey counted ten), so instrumenting each call
 * site would mean touching ten places and would still miss the next one added.
 * Doing it at the wrapper means every path is covered by construction.
 *
 * The S split matters: S==1 takes the GEMV kernels (which have their own,
 * more detailed slots inside kquant_gemv_dev / the Q8_0 GEMV branch), while
 * S>=2 is prefill and a completely different set of tile kernels
 * (matmul_q5_imma_dev, matmul_q6_imma_dev, matmul_imma_smw16_dev...) that had
 * no slot at all. Prefill is the slower of the two paths and was therefore
 * the one with no visibility.
 */
static int matmul_dev_prof_slot(const picolm_gpu_tensor_t *t, int S) {
    if (S <= 1) return -1;   /* decode: already instrumented at the kernels */
    switch (t->qtype) {
    case GGUF_TYPE_Q8_0: return picolm_gpu_prof_slot("pf_matmul_q8_0");
    case GGUF_TYPE_Q6_K: return picolm_gpu_prof_slot("pf_matmul_q6_K");
    case GGUF_TYPE_Q5_K: return picolm_gpu_prof_slot("pf_matmul_q5_K");
    case GGUF_TYPE_Q4_K: return picolm_gpu_prof_slot("pf_matmul_q4_K");
    case GGUF_TYPE_IQ6_K: return picolm_gpu_prof_slot("pf_matmul_iq6_K");
    case GGUF_TYPE_Q3_K: return picolm_gpu_prof_slot("pf_matmul_q3_K");
    case GGUF_TYPE_Q2_K: return picolm_gpu_prof_slot("pf_matmul_q2_K");
    case GGUF_TYPE_Q4_0: return picolm_gpu_prof_slot("pf_matmul_q4_0");
    case GGUF_TYPE_IQ4_NL: return picolm_gpu_prof_slot("pf_matmul_iq4_nl");
    case GGUF_TYPE_IQ5_K: return picolm_gpu_prof_slot("pf_matmul_iq5_K");
    case PICOLM_ACT_Q8_K: return picolm_gpu_prof_slot("pf_matmul_q8_K");
    case GGUF_TYPE_F16:  return picolm_gpu_prof_slot("pf_matmul_f16");
    case GGUF_TYPE_BF16: return picolm_gpu_prof_slot("pf_matmul_bf16");
    case GGUF_TYPE_F32:  return picolm_gpu_prof_slot("pf_matmul_f32");
    default:             return picolm_gpu_prof_slot("pf_matmul_other");
    }
}

extern "C" int
picolm_gpu_matmul_dev(picolm_gpu_tensor_t *t, float *y_dev, const float *x_dev,
                       int S, int device, int y_stride, int x_stride) {
    if (g_launch_on < 0) g_launch_on = getenv("PICOLM_LAUNCH_TMR") ? 1 : 0;

    int ps = t ? matmul_dev_prof_slot(t, S) : -1;
    if (ps >= 0) picolm_gpu_prof_begin(device);

    int rc;
    if (!g_launch_on) {
        rc = matmul_dev_impl(t, y_dev, x_dev, S, device, y_stride, x_stride);
    } else {
        double t0 = lt_now();
        rc = matmul_dev_impl(t, y_dev, x_dev, S, device, y_stride, x_stride);
        g_launch_ms += lt_now() - t0;
        g_launch_n++;
    }

    if (ps >= 0) picolm_gpu_prof_end(ps);
    return rc;
}

/* Decode FFN down projection with the SwiGLU folded into its activation
 * quantiser: gate = silu(gate) * up, y = t_down * gate. At S == 1 for a Q8_0
 * or Q2_K..Q6_K down matrix this is one fused silu+quantise launch plus the
 * GEMV that picolm_gpu_matmul_dev would have run, instead of silu_mul +
 * quantise + GEMV; same ops in the same order, so the same bits. Anything
 * else (other types, S > 1, PICOLM_NO_GEMV, forced f32) runs the plain
 * picolm_gpu_silu_mul_dev + picolm_gpu_matmul_dev pair. gate is left holding
 * the SwiGLU output either way. */
extern "C" int
picolm_gpu_matmul_dev_swiglu(picolm_gpu_tensor_t *t, float *y_dev, float *gate_dev, const float *up_dev,
                             int S, int device) {
    gpu_device_ctx_t *ctx = t ? find_ctx(device) : NULL;
    const int I = t ? t->I : 0, O = t ? t->O : 0;
    const int which = t ? kquant_which(t->qtype) : 0;
    const int fuse = ctx && S == 1 && I >= 64 && !picolm_gpu_no_gemv() && !picolm_gpu_force_f32() &&
                     !h16_prefill_wanted_t(ctx, S, (int)t->qtype) &&
                     ((t->qtype == GGUF_TYPE_Q8_0 && I % 32 == 0 && O >= 1) ||
                      (which >= 2 && which <= 6 && I % 256 == 0 && O >= 8));
    if (!fuse || !select_ctx(ctx)) {
        if (!picolm_gpu_silu_mul_dev(gate_dev, up_dev, (size_t)S * I, device)) return 0;
        return picolm_gpu_matmul_dev(t, y_dev, gate_dev, S, device, 0, 0);
    }
    if (t->qtype == GGUF_TYPE_Q8_0) {
        const int n_blocks = I / 32;
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, (size_t)16 * I) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, (size_t)16 * n_blocks * sizeof(float))) return 0;
        picolm_silu_mul_quantize_q8_0<<<dim3((unsigned)n_blocks, 1), 32, 0, ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, gate_dev, up_dev, I, 1);
        if (!gpu_ok(gpuGetLastError(), "silu+q8_0 quantize (dev)")) return 0;
        gpu_dispatch_print("matmul_q8_gemv_swiglu_dev");
        picolm_q8_0_gemv<<<dim3((unsigned)O), 32 * GEMV_WARPS, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, I, O, (int)t->row_bytes, O);
        return gpu_ok(gpuGetLastError(), "q8 gemv swiglu (dev)");
    }
    const int n_super = I / 256;
    const size_t bsums_bytes = (size_t)n_super * 16 * sizeof(int16_t);
    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, (size_t)n_super * 256) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, (size_t)n_super * sizeof(float))) return 0;
    if (ctx->q8_k_bsums_cap < bsums_bytes) {
        if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
        if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
            ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
        }
        ctx->q8_k_bsums_cap = bsums_bytes;
    }
    picolm_silu_mul_quantize_q8_K<<<dim3((unsigned)n_super, 1), 256, 0, ctx->stream>>>(
        ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, gate_dev, up_dev, I, 1);
    if (!gpu_ok(gpuGetLastError(), "silu+q8_K quantize (dev)")) return 0;
    return kquant_gemv_dev(ctx, t, y_dev, gate_dev, I, O, O, 0, which, 0);
}

/* --gpu-q8diff: compare the GPU activation quantiser against the CPU's.
 *
 * Decides whether the next large piece of work is a correctness fix or only a
 * performance change. See the comment on the CLI side for the reasoning.
 * Returns 0 when the int8 payloads are identical.
 */
extern "C" int picolm_gpu_q8_quant_diff(int I);
extern "C" int picolm_gpu_q8_quant_diff(int I) {
    if (I <= 0 || (I % 32) != 0) { fprintf(stderr, "I must be a positive multiple of 32\n"); return 1; }
    int nb = I / 32;

    float *x = (float *)malloc((size_t)I * sizeof(float));
    int8_t *cpu_row = (int8_t *)malloc((size_t)nb * 34);
    if (!x || !cpu_row) { fprintf(stderr, "OOM\n"); return 1; }

    /* Deterministic pseudo-random activations with a realistic dynamic range;
     * a block whose values are all equal cannot distinguish rounding. */
    unsigned st = 1234u;
    for (int i = 0; i < I; i++) {
        st = st * 1664525u + 1013904223u;
        x[i] = ((float)((st >> 8) & 0xFFFF) / 32768.0f - 1.0f) * 8.0f;
    }

    /* CPU reference: same function the CPU matmul path uses. */
    extern void quantize_row_q8_0(const float *x, void *y, int k);
    quantize_row_q8_0(x, cpu_row, I);

    { int dev0 = 0;
      if (!picolm_gpu_init(&dev0, 1)) { fprintf(stderr, "GPU init failed\n"); free(x); free(cpu_row); return 1; } }
    gpu_device_ctx_t *ctx = find_ctx(0);
    if (!ctx || !select_ctx(ctx)) { fprintf(stderr, "no ctx\n"); return 1; }

    int8_t *d_qs = NULL; float *d_d = NULL, *d_x = NULL;
    size_t qs_bytes = (size_t)nb * 32, d_bytes = (size_t)nb * sizeof(float);
    if (!gpu_ok(gpuMalloc((void **)&d_qs, qs_bytes), "q8diff qs") ||
        !gpu_ok(gpuMalloc((void **)&d_d, d_bytes), "q8diff d") ||
        !gpu_ok(gpuMalloc((void **)&d_x, (size_t)I * sizeof(float)), "q8diff x")) {
        fprintf(stderr, "gpuMalloc failed\n"); return 1;
    }
    gpuMemcpy(d_x, x, (size_t)I * sizeof(float), gpuMemcpyHostToDevice);
    /* One block of 32 threads per 32-value block, exactly as the real dispatch
     * does (q_grid = (n_blocks, S)). */
    dim3 grid((unsigned)nb, 1);
    picolm_quantize_q8_0<<<grid, 32, 32 * sizeof(float), ctx->stream>>>(d_qs, d_d, d_x, I, 1);
    if (!gpu_ok(gpuGetLastError(), "q8diff kernel")) return 1;
    gpuDeviceSynchronize();

    int8_t *gpu_qs = (int8_t *)malloc(qs_bytes);
    float *gpu_d = (float *)malloc(d_bytes);
    if (!gpu_qs || !gpu_d) { fprintf(stderr, "OOM\n"); return 1; }
    gpuMemcpy(gpu_qs, d_qs, qs_bytes, gpuMemcpyDeviceToHost);
    gpuMemcpy(gpu_d, d_d, d_bytes, gpuMemcpyDeviceToHost);

    int qs_bad = 0, d_bad = 0, max_qd = 0;
    double max_dd = 0.0, sum_abs_dd = 0.0;
    for (int b = 0; b < nb; b++) {
        const uint8_t *blk = (const uint8_t *)cpu_row + (size_t)b * 34;
        uint16_t d16 = (uint16_t)(blk[0] | ((uint16_t)blk[1] << 8));
        float cd = gpu_fp16_to_fp32((int)d16);
        double dd = (double)cd - (double)gpu_d[b];
        if (dd < 0) dd = -dd;
        sum_abs_dd += dd;
        if (cd != gpu_d[b]) { d_bad++; if (dd > max_dd) max_dd = dd; }
        for (int j = 0; j < 32; j++) {
            int cq = (int8_t)blk[2 + j];
            int gq = (int)gpu_qs[b * 32 + j];
            if (cq != gq) {
                qs_bad++;
                int q = cq - gq; if (q < 0) q = -q;
                if (q > max_qd) max_qd = q;
            }
        }
    }

    fprintf(stderr, "\n[Q8DIFF] I=%d  blocks=%d\n", I, nb);
    fprintf(stderr, "  int8 payload : %d / %d differ   (max |dq| = %d)\n", qs_bad, nb * 32, max_qd);
    fprintf(stderr, "  d scale      : %d / %d blocks differ (max |dd| = %.9g, mean %.3g)\n",
            d_bad, nb, max_dd, nb ? sum_abs_dd / (double)nb : 0.0);
    fprintf(stderr, "  VERDICT: %s\n",
            (qs_bad == 0 && d_bad == 0)
              ? "GPU and CPU Q8_0 agree EXACTLY -- the Q8_0 quantiser is not the long-context divergence"
              : "they DIFFER -- the quantiser is a genuine divergence source");

    free(x); free(cpu_row); free(gpu_qs); free(gpu_d);
    gpuFree(d_qs); gpuFree(d_d); gpuFree(d_x);
    return (qs_bad == 0 && d_bad == 0) ? 0 : 2;
}

/* picolm_gpu_matmul_logits: output projection (lm_head) on GPU.
 * Specialized for S=1 (single token), Q8_0 weights.
 * Takes input from device, writes logits to device.
 * Avoids the D2H+H2D round-trip of picolm_gpu_matmul. */
extern "C"
int picolm_gpu_matmul_logits(picolm_gpu_tensor_t *t, float *logits_dev,
                              const float *x_dev, int device) {
    if (!t || !logits_dev || !x_dev) return 0;
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;

    int I = t->I, O = t->O;

    if (t->qtype == GGUF_TYPE_Q8_0) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;

        /* Quantize F32 input [I] to Q8_0 on GPU */
        size_t xq_bytes = (size_t)I;
        size_t xd_bytes = (size_t)n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

        const int gemv = !picolm_gpu_no_gemv();
        if (!gemv) {   /* only the scalar kernel below reads padding */
            gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
            gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
        }

        dim3 q_grid((unsigned)n_blocks, (unsigned)1);
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, x_dev, I, 1);
        if (!gpu_ok(gpuGetLastError(), "logits q8 quantize")) return 0;

        /* S=1: the decode GEMV, as for every other Q8_0 matmul. The scalar
         * kernel (one block per logit) took 2.7 ms on Cydonia-24B's 131072 x
         * 5120 lm_head on a V100, the GEMV 0.9 -- ~7% of a token. */
        if (gemv) {
            gpu_dispatch_print("matmul_logits_gemv_dev");
            picolm_q8_0_gemv<<<dim3((unsigned)O), 32 * GEMV_WARPS, 0, ctx->stream>>>(
                logits_dev, ctx->q8_xq, ctx->q8_xd, t->weights, I, O, (int)t->row_bytes, O);
            if (gpu_ok(gpuGetLastError(), "logits q8 gemv")) return 1;
            return 0;
        }
        /* S=1: can't use IMMA (needs S>=16) or tiled (needs S>=Q8_TILE_S).
         * Use scalar kernel with O blocks, each computing one logit. */
        gpu_dispatch_print("matmul_logits_dev");
        dim3 grid((unsigned)O, (unsigned)1);
        picolm_q8_q8_matmul<<<grid, 256, 0, ctx->stream>>>(
            logits_dev, ctx->q8_xq, ctx->q8_xd, t->weights,
            1, I, O, (int)t->row_bytes, O);
        if (!gpu_ok(gpuGetLastError(), "logits matmul")) return 0;
        return 1;
    }

    /* IQ6_K lm_head. Needed because the caller's fallback path installs this
     * tensor as a GPU handle and then calls the CPU matmul(), which routes
     * straight back to picolm_quant_matmul -- whose switch has no IQ6_K case
     * and therefore ZEROES the logits, poisoning every later token. Reusing
     * kquant_gemv_dev (Q8_K quantise + IQ6_K GEMV) avoids that entirely. */
    if (kquant_which(t->qtype) && (I % 256) == 0 && O >= 8) {   /* and the other K-quants */
        if (kquant_gemv_dev(ctx, t, logits_dev, x_dev, I, O, O, 0, kquant_which(t->qtype), 1)) return 1;
        return 0;
    }
    return 0; /* unsupported type */
}

/* Strided variant: x_stride > 0 overrides default I stride.
 * Only called for SSM output projection where pipe buffer stride != value_dim. */
extern "C" int
picolm_gpu_matmul_dev_strided(picolm_gpu_tensor_t *t, float *y_dev,
                               const float *x_dev, int S, int device, int x_stride, int y_stride) {
    if (!t || !y_dev || !x_dev || S < 1 || x_stride <= 0) return 0;
    if (t->I < 64) return 0;  /* O gate removed: blocked K/V projections with O<256 */
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    int I = t->I, O = t->O;
    int ys = y_stride > 0 ? y_stride : O;
    if (t->qtype == GGUF_TYPE_Q8_0) {
        int n_blocks = I / 32;
        if (n_blocks < 1 || I % 32 != 0) return 0;
        int S_padded = (S + 15) & ~15;
        size_t xq_bytes = (size_t)S_padded * I;
        size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;
        gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
        gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
        picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
        if (!gpu_ok(gpuGetLastError(), "q8 quantize strided (dev)")) return 0;
        /* No gpuDeviceSynchronize() needed: stream ordering guarantees correctness. */
        gpu_dispatch_print("matmul_scalar_strided_dev");
        dim3 grid((unsigned)O, (unsigned)S);
        picolm_q8_q8_matmul<<<grid, 256, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, S, I, O, (int)t->row_bytes, ys);
        if (!gpu_ok(gpuGetLastError(), "q8 matmul strided (dev)")) return 0;
        return 1;
    }
    /* FP16/BF16 tiled path for strided tensors (only when x is contiguous) */
    if ((t->qtype == GGUF_TYPE_F16 || t->qtype == GGUF_TYPE_BF16) &&
        x_stride == I && S >= F16_TILE_S && (int)t->row_bytes + 2048 <= 49152) {
        dim3 grid((unsigned)O, (unsigned)((S + F16_TILE_S - 1) / F16_TILE_S));
        unsigned smem = (unsigned)(t->row_bytes + 256 * sizeof(double));
        if (t->qtype == GGUF_TYPE_F16) {
            gpu_dispatch_print("matmul_f16_tiled_strided_dev");
            picolm_f16_f16_matmul_tiled<<<grid, 256, smem, ctx->stream>>>(
                y_dev, x_dev, (const uint16_t *)t->weights, S, I, O,
                (int)t->row_bytes, ys);
        } else {
            gpu_dispatch_print("matmul_bf16_tiled_strided_dev");
            picolm_bf16_f32_matmul_tiled<<<grid, 256, smem, ctx->stream>>>(
                y_dev, x_dev, (const uint16_t *)t->weights, S, I, O,
                (int)t->row_bytes, ys);
        }
        if (!gpu_ok(gpuGetLastError(), "f16 tiled matmul strided (dev)")) return 0;
        return 1;
    }
    gpu_dispatch_print("matmul_quant_strided_dev");
    dim3 grid((unsigned)O, (unsigned)S);
    picolm_quant_matmul<<<grid, 256, 0, ctx->stream>>>(y_dev, x_dev, t->weights,
                                        t->qtype, S, I, O, (int)t->row_bytes, x_stride, ys);
    if (!gpu_ok(gpuGetLastError(), "matmul strided (dev)")) return 0;
    return 1;
}

/* ================================================================
 * Phase 1: Fused QKV activation quantization + IMMA matmuls
 * ================================================================
 * Quantize x_dev once to Q8_0, then run Q, K, V IMMA matmuls
 * sharing the same quantized activation buffer. This eliminates 2
 * redundant quantize kernel launches and associated memset/reads
 * per layer (96 fewer kernel launches across 48 layers).
 * ================================================================ */

static int imma_dev_q8(picolm_gpu_tensor_t *t, float *y_dev,
    const int8_t *xq, const float *xd, int S, int I, int O,
    int ys, gpu_device_ctx_t *ctx) {
    return q8mm_launch(q8mm_pick(ctx, S, O, t->row_bytes, 0), ctx,
                       y_dev, xq, xd, t, S, I, O, (int)t->row_bytes, ys);
}

extern "C"
int picolm_gpu_matmul_dev_qkv(picolm_gpu_tensor_t *tq, picolm_gpu_tensor_t *tk, picolm_gpu_tensor_t *tv,
                               float *bq, float *bk, float *bv,
                               const float *x_dev, int S, int device,
                               int y_stride_q, int y_stride_kv, int x_stride) {
    if (!tq || !tk || !tv || !bq || !bk || !bv || !x_dev || S < 1) return 0;
    if (tq->I < 512 || tk->I < 512 || tv->I < 512) return 0;
    if (tq->I != tk->I || tq->I != tv->I) return 0;
    if (picolm_gpu_force_f32()) return 0;
    if (S == 1) {   /* decode: K-quant / Q8_0 GEMVs on one quantize; else the separate calls */
        gpu_device_ctx_t *ctx = find_ctx(device);
        if (!select_ctx(ctx)) return 0;
        picolm_gpu_tensor_t *t[3] = { tq, tk, tv };
        float *y[3] = { bq, bk, bv };
        return kquant_gemv_shared(ctx, t, y, 3, x_dev, x_stride);
    }
    if (tq->qtype != GGUF_TYPE_Q8_0 || tk->qtype != GGUF_TYPE_Q8_0 || tv->qtype != GGUF_TYPE_Q8_0)
        return 0;

    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    if (q8_fused_declines(ctx, S, tq->I)) return 0;

    int I = tq->I;
    int n_blocks = I / 32;
    if (n_blocks < 1 || I % 32 != 0) return 0;

    int S_padded = (S + 15) & ~15;
    size_t xq_bytes = (size_t)S_padded * I;
    size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

    /* Quantize F32 input [I*S] to Q8_0 ONCE */
    gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
    gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
    if (x_stride > 0 && x_stride != I) {
        picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
    } else {
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
    }
    if (!gpu_ok(gpuGetLastError(), "q8 quantize QKV (dev)")) return 0;

    static int qkv_info = 1;
    int ys_q = y_stride_q > 0 ? y_stride_q : tq->O;
    int ys_kv = y_stride_kv > 0 ? y_stride_kv : tk->O;

    /* Phase 4: try fused QKV IMMA W16 kernel (single launch for all 3, 16x16 tiles).
     * Only on CUDA sm_80+ where IMMA is available. Falls back to 3x separate IMMA. */
#ifdef PICOLM_CUDA
    if (ctx->has_imma && !picolm_gpu_no_imma() && S >= 16 && tq->O >= 8 && tk->O >= 8 && tv->O >= 8 &&
        !picolm_gpu_no_fused_qkv()) {
        int max_o = tq->O;
        if (tk->O > max_o) max_o = tk->O;
        if (tv->O > max_o) max_o = tv->O;
        dim3 grid((unsigned)((max_o + 15) / 16), (unsigned)((S + 15) / 16));
        picolm_q8_q8_matmul_imma_qkv<<<grid, 32, 0, ctx->stream>>>(
            bq, bk, bv,
            ctx->q8_xq, ctx->q8_xd,
            tq->weights, tk->weights, tv->weights,
            S, I, tq->O, tk->O, tv->O,
            (int)tq->row_bytes, ys_q, ys_kv);
        if (gpu_ok(gpuGetLastError(), "q8 fused qkv imma w16 (dev)")) {
            gpu_dispatch_print("matmul_imma_qkv_w16_dev");
            static int fused_info = 1;
            if (fused_info) { fused_info = 0; fprintf(stderr, "INFO: QKV fused IMMA W16 (1 launch, 1 quantize, S=%d)\n", S); }
            return 1;
        }
    }
#endif

    /* Fallback: 3 separate IMMA matmuls. */
    if (!imma_dev_q8(tq, bq, ctx->q8_xq, ctx->q8_xd, S, I, tq->O, ys_q, ctx)) return 0;
    if (!imma_dev_q8(tk, bk, ctx->q8_xq, ctx->q8_xd, S, I, tk->O, ys_kv, ctx)) return 0;
    if (!imma_dev_q8(tv, bv, ctx->q8_xq, ctx->q8_xd, S, I, tv->O, ys_kv, ctx)) return 0;

    if (qkv_info) { qkv_info = 0; fprintf(stderr, "INFO: QKV matmul fused (1 quantize, 3x IMMA, S=%d)\n", S); }
    return 1;
}

/* ================================================================
 * Phase 7: Fused RMSNorm + Quantize + QKV IMMA
 * ================================================================
 * Replaces: rmsnorm_batched_dev() + quantize() + fused QKV IMMA
 * Reads bx[S][xb_stride] directly, does per-row RMSNorm with the
 * attention norm weight, quantizes to Q8_0, then runs fused QKV
 * IMMA. Eliminates the F32 bxb intermediate buffer entirely.
 * ================================================================ */

extern "C"
int picolm_gpu_rmsnorm_matmul_dev_qkv(picolm_gpu_tensor_t *tq, picolm_gpu_tensor_t *tk, picolm_gpu_tensor_t *tv,
                                       float *bq, float *bk, float *bv,
                                       const float *bx, const float *rmsnorm_w,
                                       int dim, float eps, int S, int xb_stride,
                                       int device, int y_stride_q, int y_stride_kv) {
    if (!tq || !tk || !tv || !bq || !bk || !bv || !bx || S < 1) return 0;
    if (tq->I < 512 || tk->I < 512 || tv->I < 512) return 0;
    if (tq->I != tk->I || tq->I != tv->I) return 0;
    if (tq->qtype != GGUF_TYPE_Q8_0 || tk->qtype != GGUF_TYPE_Q8_0 || tv->qtype != GGUF_TYPE_Q8_0)
        return 0;
    if (picolm_gpu_force_f32()) return 0;

    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    if (!ctx->has_imma || q8_fused_declines(ctx, S, tq->I)) return 0;
    int I = tq->I;
    int n_blocks = I / 32;
    if (n_blocks < 1 || I % 32 != 0) return 0;

    int S_padded = (S + 15) & ~15;
    size_t xq_bytes = (size_t)S_padded * I;
    size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

    gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
    gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);

    /* Phase 7: fused RMSNorm + quantize (one kernel, no F32 bxb). */
    {
        int n_threads = min(dim, 256);
        dim3 grid((unsigned)S, 1, 1);
        picolm_rmsnorm_quantize_q8_0_kernel<<<grid, n_threads, 0, ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, bx, rmsnorm_w,
            dim, eps, S, xb_stride);
        if (!gpu_ok(gpuGetLastError(), "rmsnorm+quantize fused (dev)")) return 0;
    }

    int ys_q = y_stride_q > 0 ? y_stride_q : tq->O;
    int ys_kv = y_stride_kv > 0 ? y_stride_kv : tk->O;

#ifdef PICOLM_CUDA
    if (ctx->has_imma && !picolm_gpu_no_imma() && S >= 16 && tq->O >= 8 && tk->O >= 8 && tv->O >= 8 &&
        !picolm_gpu_no_fused_qkv()) {
        int max_o = tq->O;
        if (tk->O > max_o) max_o = tk->O;
        if (tv->O > max_o) max_o = tv->O;
        dim3 grid((unsigned)((max_o + 15) / 16), (unsigned)((S + 15) / 16));
        picolm_q8_q8_matmul_imma_qkv<<<grid, 32, 0, ctx->stream>>>(
            bq, bk, bv,
            ctx->q8_xq, ctx->q8_xd,
            tq->weights, tk->weights, tv->weights,
            S, I, tq->O, tk->O, tv->O,
            (int)tq->row_bytes, ys_q, ys_kv);
        if (gpu_ok(gpuGetLastError(), "q8 fused qkv imma w16 (rmsnorm)")) {
            static int ph7_info = 1;
            if (ph7_info) { ph7_info = 0; fprintf(stderr, "INFO: Phase 7 active: RMSNorm+quantize+QKV fused (S=%d)\n", S); }
            return 1;
        }
    }
#endif

    /* Fallback: 3 separate IMMA. */
    if (!imma_dev_q8(tq, bq, ctx->q8_xq, ctx->q8_xd, S, I, tq->O, ys_q, ctx)) return 0;
    if (!imma_dev_q8(tk, bk, ctx->q8_xq, ctx->q8_xd, S, I, tk->O, ys_kv, ctx)) return 0;
    if (!imma_dev_q8(tv, bv, ctx->q8_xq, ctx->q8_xd, S, I, tv->O, ys_kv, ctx)) return 0;
    return 1;
}

/* ================================================================
 * Phase 2: Fused gate+up activation quantization + IMMA matmuls
 * ================================================================
 * Quantize x_dev once to Q8_0, then run gate+up IMMA matmuls
 * sharing the same quantized activation buffer.
 * ================================================================ */

extern "C"
int picolm_gpu_matmul_dev_gu(picolm_gpu_tensor_t *tg, picolm_gpu_tensor_t *tu,
                              float *bgate, float *bup,
                              const float *x_dev, int S, int device,
                              int y_stride, int x_stride) {
    if (!tg || !tu || !bgate || !bup || !x_dev || S < 1) return 0;
    if (tg->I < 512 || tu->I < 512) return 0;
    if (tg->I != tu->I) return 0;
    if (picolm_gpu_force_f32()) return 0;
    if (S == 1) {   /* decode: K-quant / Q8_0 GEMVs on one quantize; else the separate calls */
        gpu_device_ctx_t *ctx = find_ctx(device);
        if (!select_ctx(ctx)) return 0;
        picolm_gpu_tensor_t *t[2] = { tg, tu };
        float *y[2] = { bgate, bup };
        return kquant_gemv_shared(ctx, t, y, 2, x_dev, x_stride);
    }
    if (tg->qtype != GGUF_TYPE_Q8_0 || tu->qtype != GGUF_TYPE_Q8_0) return 0;

    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;
    if (q8_fused_declines(ctx, S, tg->I)) return 0;

    int I = tg->I;
    int n_blocks = I / 32;
    if (n_blocks < 1 || I % 32 != 0) return 0;

    int S_padded = (S + 15) & ~15;
    size_t xq_bytes = (size_t)S_padded * I;
    size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_bytes) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_bytes)) return 0;

    /* Quantize F32 input [I*S] to Q8_0 ONCE */
    gpuMemsetAsync(ctx->q8_xq, 0, xq_bytes, ctx->stream);
    gpuMemsetAsync(ctx->q8_xd, 0, xd_bytes, ctx->stream);
    dim3 q_grid((unsigned)n_blocks, (unsigned)S);
    if (x_stride > 0 && x_stride != I) {
        picolm_quantize_q8_0_strided<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, x_dev, I, S, x_stride);
    } else {
        picolm_quantize_q8_0<<<q_grid, 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, x_dev, I, S);
    }
    if (!gpu_ok(gpuGetLastError(), "q8 quantize GU (dev)")) return 0;

    static int gu_info = 1;
    /* bgate = tg @ xq */
    int ys = y_stride > 0 ? y_stride : tg->O;
    if (!imma_dev_q8(tg, bgate, ctx->q8_xq, ctx->q8_xd, S, I, tg->O, ys, ctx)) return 0;
    /* bup = tu @ xq (same quantized activation) */
    if (!imma_dev_q8(tu, bup, ctx->q8_xq, ctx->q8_xd, S, I, tu->O, ys, ctx)) return 0;

    if (gu_info) { gu_info = 0; fprintf(stderr, "INFO: Gate+Up matmul fused (1 quantize, 2x IMMA, S=%d)\n", S); }
    return 1;
}

extern "C"
int picolm_gpu_expert_mlp(picolm_gpu_tensor_t *gate, picolm_gpu_tensor_t *up,
                           picolm_gpu_tensor_t *down, float *y, const float *x, int S) {
    if (!gate || !up || !down || !x || !y || S < 1 ||
        gate->device != up->device || gate->device != down->device ||
        gate->I != up->I || gate->O != up->O ||
        down->I != gate->O || down->O != gate->I) return 0;

    /* Only Q8_0 int8-MAC and FP16/BF16 tiled paths are implemented here.
     * For all other types (F32, Q4_K etc.), return 0
     * so the caller falls back to the per-matmul CPU path. */
    int is_f16 = (gate->qtype == GGUF_TYPE_F16 || gate->qtype == GGUF_TYPE_BF16);
    int is_q80 = (gate->qtype == GGUF_TYPE_Q8_0);
    if (!(is_f16 || is_q80)) return 0;
    if (gate->qtype != up->qtype || gate->qtype != down->qtype) return 0;

    gpu_device_ctx_t *ctx = find_ctx(gate->device);
    if (!select_ctx(ctx)) return 0;

    int D = gate->I, I = gate->O;
    size_t xb = (size_t)S * D * sizeof(float);
    size_t ib = (size_t)S * I * sizeof(float);
    if (!reserve(&ctx->x, &ctx->x_cap, xb) ||
        !reserve(&ctx->y, &ctx->y_cap, xb) ||
        !reserve(&ctx->gate, &ctx->gate_cap, ib) ||
        !reserve(&ctx->up, &ctx->up_cap, ib)) return 0;

    if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "expert input")) return 0;
    gpuDeviceSynchronize(); /* WDDM: H2D may return early */

    /* ---- FP16/BF16 tiled path ----
     * Direct F32 x FP16/BF16 matmul with tiled weight loading.
     * No quantization needed. */
    if (is_f16 && S >= F16_TILE_S &&
        (int)gate->row_bytes + 2048 <= 49152 &&
        (int)up->row_bytes + 2048 <= 49152 &&
        (int)down->row_bytes + 2048 <= 49152) {
        unsigned smem = (unsigned)(gate->row_bytes + 256 * sizeof(double));

        /* Step 1: gate = f16 tiled(input, gate_weights) -> F32[I*S] */
        dim3 grid_g((unsigned)I, (unsigned)((S + F16_TILE_S - 1) / F16_TILE_S));
        if (gate->qtype == GGUF_TYPE_F16) {
            gpu_dispatch_print("expert_mlp_gate_f16_tiled_host");
            picolm_f16_f16_matmul_tiled<<<grid_g, 256, smem, ctx->stream>>>(
                ctx->gate, ctx->x, (const uint16_t *)gate->weights, S, D, I,
                (int)gate->row_bytes, I);
        } else {
            gpu_dispatch_print("expert_mlp_gate_bf16_tiled_host");
            picolm_bf16_f32_matmul_tiled<<<grid_g, 256, smem, ctx->stream>>>(
                ctx->gate, ctx->x, (const uint16_t *)gate->weights, S, D, I,
                (int)gate->row_bytes, I);
        }
        if (!gpu_ok(gpuGetLastError(), "expert f16 gate")) return 0;

        /* Step 2: up = f16 tiled(input, up_weights) -> F32[I*S] */
        unsigned smem_up = (unsigned)(up->row_bytes + 256 * sizeof(double));
        if (up->qtype == GGUF_TYPE_F16) {
            gpu_dispatch_print("expert_mlp_up_f16_tiled_host");
            picolm_f16_f16_matmul_tiled<<<grid_g, 256, smem_up, ctx->stream>>>(
                ctx->up, ctx->x, (const uint16_t *)up->weights, S, D, I,
                (int)up->row_bytes, I);
        } else {
            gpu_dispatch_print("expert_mlp_up_bf16_tiled_host");
            picolm_bf16_f32_matmul_tiled<<<grid_g, 256, smem_up, ctx->stream>>>(
                ctx->up, ctx->x, (const uint16_t *)up->weights, S, D, I,
                (int)up->row_bytes, I);
        }
        if (!gpu_ok(gpuGetLastError(), "expert f16 up")) return 0;

        /* Step 3: silu(gate) * up -> ctx->gate */
        size_t n = (size_t)S * I;
        picolm_silu_mul<<<(unsigned)((n + 255) / 256), 256, 0, ctx->stream>>>(ctx->gate, ctx->up, n);
        if (!gpu_ok(gpuGetLastError(), "expert silu")) return 0;

        /* Step 4: y = f16 tiled(silu*up, down_weights) -> F32[D*S] */
        unsigned smem_dn = (unsigned)(down->row_bytes + 256 * sizeof(double));
        dim3 grid_d((unsigned)D, (unsigned)((S + F16_TILE_S - 1) / F16_TILE_S));
        if (down->qtype == GGUF_TYPE_F16) {
            gpu_dispatch_print("expert_mlp_down_f16_tiled_host");
            picolm_f16_f16_matmul_tiled<<<grid_d, 256, smem_dn, ctx->stream>>>(
                ctx->y, ctx->gate, (const uint16_t *)down->weights, S, I, D,
                (int)down->row_bytes, D);
        } else {
            gpu_dispatch_print("expert_mlp_down_bf16_tiled_host");
            picolm_bf16_f32_matmul_tiled<<<grid_d, 256, smem_dn, ctx->stream>>>(
                ctx->y, ctx->gate, (const uint16_t *)down->weights, S, I, D,
                (int)down->row_bytes, D);
        }
        if (!gpu_ok(gpuGetLastError(), "expert f16 down")) return 0;

        if (!gpu_ok(gpuDeviceSynchronize(), "expert f16 MLP sync")) return 0;
        return gpu_ok(gpuMemcpy(y, ctx->y, xb, gpuMemcpyDeviceToHost), "expert output");
    }

    /* ---- Q8_0 fast path: quantize F32 input to Q8_0, then int8 MAC ----
     * All 3 projections (gate, up, down) use Q8_0 weights. The input to
     * gate+up is the same F32 vector, so we quantize it once and reuse
     * the Q8_0 copy for both. The input to down is silu(gate)*up (F32),
     * which we quantize again before the down projection.
     * This replaces the slow per-block picolm_quant_matmul kernel with
     * the fast picolm_q8_q8_matmul_tiled kernel that tiles the Q8_0
     * weight row in shared memory across 32 query positions. */
    int d_blocks = D / 32;
    int i_blocks = I / 32;
    if (d_blocks < 1 || i_blocks < 1) return 0; /* must be aligned */

    /* Round S up for IMMA kernel tail-tile reads */
    int S_padded = (S + 15) & ~15;
    size_t xq_d_bytes = (size_t)S_padded * D;
    size_t xd_d_bytes = (size_t)S_padded * d_blocks * sizeof(float);
    size_t xq_i_bytes = (size_t)S_padded * I;
    size_t xd_i_bytes = (size_t)S_padded * i_blocks * sizeof(float);

    if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, xq_d_bytes > xq_i_bytes ? xq_d_bytes : xq_i_bytes) ||
        !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, xd_d_bytes > xd_i_bytes ? xd_d_bytes : xd_i_bytes)) return 0;

    /* Step 1: Quantize F32 input [D*S] to Q8_0 */
    dim3 q_grid_d((unsigned)d_blocks, (unsigned)S);
    picolm_quantize_q8_0<<<q_grid_d, 32, 32 * sizeof(float), ctx->stream>>>(
        ctx->q8_xq, ctx->q8_xd, ctx->x, D, S);
    if (!gpu_ok(gpuGetLastError(), "expert q8 quantize input")) return 0;

    /* Step 2: gate = q8_q8 matmul(input_q8, gate_weights) -> F32[I*S] */
#if defined(PICOLM_IMMA_W16)
    if (ctx->has_imma && S >= 16 && I >= 16) {
        gpu_dispatch_print("expert_mlp_gate_imma_w16_host");
        dim3 grid((unsigned)((I + 15) / 16), (unsigned)((S + 15) / 16));
        picolm_q8_q8_matmul_imma_w16<<<grid, 32, 0, ctx->stream>>>(
            ctx->gate, ctx->q8_xq, ctx->q8_xd, gate->weights, S, D, I, (int)gate->row_bytes, I);
    } else
#endif
    if (ctx->has_imma && S >= 16 && I >= 8) {
        gpu_dispatch_print("expert_mlp_gate_imma_host");
        dim3 grid((unsigned)((I + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q8_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->gate, ctx->q8_xq, ctx->q8_xd, gate->weights, S, D, I, (int)gate->row_bytes, I);
    } else if (S > 1 && gate->row_bytes + 2048 <= 49152) {
        gpu_dispatch_print("expert_mlp_gate_tiled_host");
        dim3 grid((unsigned)I, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
        picolm_q8_q8_matmul_tiled<<<grid, 256, (unsigned)gate->row_bytes, ctx->stream>>>(
            ctx->gate, ctx->q8_xq, ctx->q8_xd, gate->weights, S, D, I, (int)gate->row_bytes, I);
    } else {
        gpu_dispatch_print("expert_mlp_gate_scalar_host");
        dim3 grid((unsigned)I, (unsigned)S);
        picolm_q8_q8_matmul<<<grid, 256, 0, ctx->stream>>>(
            ctx->gate, ctx->q8_xq, ctx->q8_xd, gate->weights, S, D, I, (int)gate->row_bytes, I);
    }
    if (!gpu_ok(gpuGetLastError(), "expert q8 gate")) return 0;

    /* Step 3: up = q8_q8 matmul(input_q8, up_weights) -> F32[I*S] */
#if defined(PICOLM_IMMA_W16)
    if (ctx->has_imma && S >= 16 && I >= 16) {
        gpu_dispatch_print("expert_mlp_up_imma_w16_host");
        dim3 grid((unsigned)((I + 15) / 16), (unsigned)((S + 15) / 16));
        picolm_q8_q8_matmul_imma_w16<<<grid, 32, 0, ctx->stream>>>(
            ctx->up, ctx->q8_xq, ctx->q8_xd, up->weights, S, D, I, (int)up->row_bytes, I);
    } else
#endif
    if (ctx->has_imma && S >= 16 && I >= 8) {
        gpu_dispatch_print("expert_mlp_up_imma_host");
        dim3 grid((unsigned)((I + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q8_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->up, ctx->q8_xq, ctx->q8_xd, up->weights, S, D, I, (int)up->row_bytes, I);
    } else if (S > 1 && up->row_bytes + 2048 <= 49152) {
        gpu_dispatch_print("expert_mlp_up_tiled_host");
        dim3 grid((unsigned)I, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
        picolm_q8_q8_matmul_tiled<<<grid, 256, (unsigned)up->row_bytes, ctx->stream>>>(
            ctx->up, ctx->q8_xq, ctx->q8_xd, up->weights, S, D, I, (int)up->row_bytes, I);
    } else {
        gpu_dispatch_print("expert_mlp_up_scalar_host");
        dim3 grid((unsigned)I, (unsigned)S);
        picolm_q8_q8_matmul<<<grid, 256, 0, ctx->stream>>>(
            ctx->up, ctx->q8_xq, ctx->q8_xd, up->weights, S, D, I, (int)up->row_bytes, I);
    }
    if (!gpu_ok(gpuGetLastError(), "expert q8 up")) return 0;

    /* Step 4: silu(gate) * up -> ctx->gate (in-place, F32[I*S]) */
    size_t n = (size_t)S * I;
    picolm_silu_mul<<<(unsigned)((n + 255) / 256), 256, 0, ctx->stream>>>(ctx->gate, ctx->up, n);
    if (!gpu_ok(gpuGetLastError(), "expert silu")) return 0;

    /* Step 5: Quantize F32 silu*up [I*S] to Q8_0 for down projection */
    dim3 q_grid_i((unsigned)i_blocks, (unsigned)S);
    picolm_quantize_q8_0<<<q_grid_i, 32, 32 * sizeof(float), ctx->stream>>>(
        ctx->q8_xq, ctx->q8_xd, ctx->gate, I, S);
    if (!gpu_ok(gpuGetLastError(), "expert q8 quantize hidden")) return 0;

    /* Step 6: y = q8_q8 matmul(hidden_q8, down_weights) -> F32[D*S] */
#if defined(PICOLM_IMMA_W16)
    if (ctx->has_imma && S >= 16 && D >= 16) {
        gpu_dispatch_print("expert_mlp_down_imma_w16_host");
        dim3 grid((unsigned)((D + 15) / 16), (unsigned)((S + 15) / 16));
        picolm_q8_q8_matmul_imma_w16<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, down->weights, S, I, D, (int)down->row_bytes, D);
    } else
#endif
    if (ctx->has_imma && S >= 16 && D >= 8) {
        gpu_dispatch_print("expert_mlp_down_imma_host");
        dim3 grid((unsigned)((D + 7) / 8), (unsigned)((S + 15) / 16));
        picolm_q8_q8_matmul_imma<<<grid, 32, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, down->weights, S, I, D, (int)down->row_bytes, D);
    } else if (S > 1 && down->row_bytes + 2048 <= 49152) {
        gpu_dispatch_print("expert_mlp_down_tiled_host");
        dim3 grid((unsigned)D, (unsigned)((S + Q8_TILE_S - 1) / Q8_TILE_S));
        picolm_q8_q8_matmul_tiled<<<grid, 256, (unsigned)down->row_bytes, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, down->weights, S, I, D, (int)down->row_bytes, D);
    } else {
        gpu_dispatch_print("expert_mlp_down_scalar_host");
        dim3 grid((unsigned)D, (unsigned)S);
        picolm_q8_q8_matmul<<<grid, 256, 0, ctx->stream>>>(
            ctx->y, ctx->q8_xq, ctx->q8_xd, down->weights, S, I, D, (int)down->row_bytes, D);
    }
    if (!gpu_ok(gpuGetLastError(), "expert q8 down")) return 0;

    if (!gpu_ok(gpuDeviceSynchronize(), "expert MLP sync")) return 0;
    return gpu_ok(gpuMemcpy(y, ctx->y, xb, gpuMemcpyDeviceToHost), "expert output");
}

extern "C"
int picolm_gpu_w4a16_mlp(picolm_gpu_tensor_t *gate, picolm_gpu_tensor_t *up,
                          picolm_gpu_tensor_t *down, float *y, const float *x, int S) {
#ifdef PICOLM_GPU_WMMA_AVAILABLE
    if (!gate || !up || !down || !x || !y || S < 1) return 0;
    if (gate->qtype != 2 || up->qtype != 2 || down->qtype != 2) return 0; /* Q4_0 only */
    if (gate->device != up->device || gate->device != down->device) return 0;
    if (gate->I != up->I || gate->O != up->O || down->I != gate->O || down->O != gate->I)
        return 0;

    gpu_device_ctx_t *ctx = find_ctx(gate->device);
    if (!select_ctx(ctx)) return 0;

    int D = gate->I, I = gate->O;
    size_t xb = (size_t)S * D * sizeof(float);
    size_t ib = (size_t)S * I * sizeof(float);

    if (!reserve(&ctx->x, &ctx->x_cap, xb) ||
        !reserve(&ctx->gate, &ctx->gate_cap, ib) ||
        !reserve(&ctx->up, &ctx->up_cap, ib) ||
        !reserve(&ctx->y, &ctx->y_cap, xb)) return 0;

    if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "w4a16 input")) return 0;
    gpuDeviceSynchronize(); /* WDDM: H2D may return early */

    /* fused gate+up via WMMA */
    dim3 hidden((unsigned)((I + 63) / 64), (unsigned)((S + 15) / 16));
    picolm_w4a16_gate_up<<<hidden, 256>>>(ctx->gate, ctx->up, ctx->x,
        gate->weights, up->weights, S, D, I, gate->block_size);
    /* silu(gate) * up */
    size_t n = (size_t)S * I;
    picolm_silu_mul<<<(unsigned)((n + 255) / 256), 256>>>(ctx->gate, ctx->up, n);
    /* down via WMMA */
    dim3 output((unsigned)((D + 63) / 64), (unsigned)((S + 15) / 16));
    picolm_w4a16_matmul<<<output, 256>>>(ctx->y, ctx->gate, down->weights, S, I, D, down->block_size);

    if (!gpu_ok(gpuGetLastError(), "w4a16 launch")) return 0;
#ifdef __HIP__
    if (!gpu_ok(gpuMemcpy(y, ctx->y, xb, gpuMemcpyDeviceToHost), "w4a16 output")) return 0;
#else
    memcpy(y, ctx->y, xb);
#endif
    return 1;
#else
    (void)gate; (void)up; (void)down; (void)y; (void)x; (void)S;
    return 0; /* WMMA not available on this arch */
#endif
}

/* General-purpose WMMA matmul for Q4_0 weights.
 * Handles any tensor, not just expert MLP.
 * M = rows (S in our convention), K = columns (I), N = output (O)
 * Returns 1 on success, 0 to fall back to quant_matmul.
 * Constraints: qtype must be Q4_0, N%64==0, M%16==0, K%32==0. */
extern "C"
int picolm_gpu_w4a16_matmul(picolm_gpu_tensor_t *t, float *y, const float *x, int S, int device) {
#ifdef PICOLM_GPU_WMMA_AVAILABLE
    if (!t || !y || !x || S < 1 || t->qtype != 2) return 0; /* Q4_0 only */
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!select_ctx(ctx)) return 0;

    int M = S, K = t->I, N = t->O;
    /* WMMA is only worthwhile for large batch sizes.
     * Small M wastes SM resources (16x64 tile for a 1-row output).
     * N must be at least 64 (one grid-x tile). */
    if (M < 16 || N < 64 || K < 64) return 0;

    size_t xb = (size_t)M * K * sizeof(float);
    size_t yb = (size_t)M * N * sizeof(float);
    if (!reserve(&ctx->x, &ctx->x_cap, xb) ||
        !reserve(&ctx->y, &ctx->y_cap, yb)) return 0;

    if (!gpu_ok(gpuMemcpy(ctx->x, x, xb, gpuMemcpyHostToDevice), "w4a16 input")) return 0;
    gpuDeviceSynchronize(); /* WDDM: H2D may return early */

    dim3 grid((unsigned)((N + 63) / 64), (unsigned)((M + 15) / 16));
    picolm_w4a16_matmul<<<grid, 256>>>(ctx->y, ctx->x, t->weights, M, K, N, t->block_size);
    if (!gpu_ok(gpuGetLastError(), "w4a16 matmul") ||
        !gpu_ok(gpuDeviceSynchronize(), "w4a16 sync")) return 0;

    if (!gpu_ok(gpuMemcpy(y, ctx->y, yb, gpuMemcpyDeviceToHost), "w4a16 output")) return 0;
    return 1;
#else
    (void)t; (void)y; (void)x; (void)S; (void)device;
    return 0;
#endif
}

/* ---- Weight streaming API (stub) ----
 *
 * TODO(STREAMING): Implement picolm_gpu_stream_* for CUDA/HIP.
 * The Vulkan backend already has a working implementation.
 * See backend_gpu.h for the API contract and backend_vulkan.c
 * for the reference implementation.
 *
 * For now all functions return 0/NOOP so the caller falls back
 * to the non-streamed (CPU tail) path. */
extern "C" size_t picolm_gpu_tensor_device_bytes(gguf_type_t qtype, int I, int O) {
    (void)qtype; (void)I; (void)O;
    return 0; /* unsupported */
}
extern "C" int picolm_gpu_stream_init(int n_slots, size_t slot_bytes, int device) {
    (void)n_slots; (void)slot_bytes; (void)device;
    return 0; /* unsupported */
}
extern "C" void picolm_gpu_stream_shutdown(int device) {
    (void)device;
}
extern "C" int picolm_gpu_stream_begin(int slot, int device) {
    (void)slot; (void)device;
    return 0;
}
extern "C" int picolm_gpu_stream_end(int slot, int device) {
    (void)slot; (void)device;
    return 0;
}
extern "C" int picolm_gpu_stream_wait(int slot, int device) {
    (void)slot; (void)device;
    return 0;
}
extern "C" void picolm_gpu_stream_release(int slot, int device) {
    (void)slot; (void)device;
}

/* ---- SSM recurrence API ---- */

/* ---- MoE routed experts of a chunk, streamed from host RAM ---- */

/* Clamped SwiGLU: g = silu(clamp(g)) * clamp(u). clamp_v = 0 is plain SwiGLU
 * (the Qwen MoE path). */
__global__ void picolm_glm5_swiglu_kernel(float *g, const float *u, size_t n, float clamp_v) {
    for (size_t i = gpuBlockIdx_x * (size_t)gpuBlockDim_x + gpuThreadIdx_x; i < n;
         i += (size_t)gpuGridDim_x * gpuBlockDim_x) {
        float gv = g[i], uv = u[i];
        if (clamp_v > 0.0f) { gv = fminf(gv, clamp_v); uv = fminf(fmaxf(uv, -clamp_v), clamp_v); }
        g[i] = gv / (1.0f + expf(-gv)) * uv;
    }
}

/* Page-lock a host range (a model file mapping) for direct DMA, read-only.
 * Returns 1 on success; on failure the range stays pageable. */
extern "C" int picolm_gpu_pin_host(const void *p, size_t n) {
    if (!p || !n) return 0;
#ifdef _WIN32
    /* cudaHostRegisterReadOnly is not supported on Windows (the call fails
     * with "out of memory"); the mapping stays pageable and the DMA still
     * works, slower. Say nothing: this is not an error worth a line per tensor. */
    return 0;
#else
    const uintptr_t a = (uintptr_t)p & ~(uintptr_t)4095, b = ((uintptr_t)p + n + 4095) & ~(uintptr_t)4095;
#ifdef __HIP__
    const unsigned fl = hipHostRegisterReadOnly;
#else
    const unsigned fl = cudaHostRegisterReadOnly;
#endif
    if (gpuHostRegister((void *)a, b - a, fl) != gpuSuccess) {
        fprintf(stderr, "[GPU] could not pin %.1f GB of host memory (%s)\n", (b - a) / 1e9,
                gpuGetErrorString(gpuGetLastError()));
        (void)gpuGetLastError();
        return 0;
    }
    return 1;
#endif
}

/* Expert types the grouped GEMMs (and the per-expert streaming path) can use.
 * These are DEVICE-layout types: what the MoE expert streaming
 * (picolm_gpu_moe_experts: the expert tensor's bytes are copied into a device
 * buffer raw -- no picolm_gpu_tensor_upload, no repack), the grouped per-head
 * GEMV and the MoE expert loops multiply.  Checked on the uploaded tensor's
 * qtype (Q8_0_R8 (203) is Q8_0 (8) after the upload), not on the GGUF type.
 * Must stay a SUPERSET of what picolm_gpu_moe_decode_supported() accepts:
 * model_load only uploads an expert tensor to VRAM if the decode accepts it,
 * and then both prefill and decode must be able to run it (IQ6_K (141) is in
 * kquant_which()'s list, so it is here too). */
static int moe_plain_type(int qt) {
    return qt == 0 || qt == 1 || qt == 2 || qt == 8 || qt == 10 || qt == 11 ||
           qt == 12 || qt == 13 || qt == 14 || qt == 141;   /* 141: IQ6_K (GLM-5.3-Flash IQ6_K experts) */
}
/* Expert types only the fp16 path of moe_expert_loop runs (Volta tensor cores):
 * IQ2_XXS / IQ2_XS / IQ3_XXS / IQ4_NL / IQ2_S. */
static int moe_h16_type(int qt) { return qt == 16 || qt == 17 || qt == 18 || qt == 20 || qt == 22; }
static int moe_types_ok(gpu_device_ctx_t *ctx, int g, int u, int d) {
    if (moe_plain_type(g) && moe_plain_type(u) && moe_plain_type(d)) return 1;
    return ctx && ctx->has_hmma && (moe_plain_type(g) || moe_h16_type(g)) && (moe_plain_type(u) || moe_h16_type(u)) &&
           (moe_plain_type(d) || moe_h16_type(d)) && picolm_h16_supported(g) && picolm_h16_supported(u) &&
           picolm_h16_supported(d);
}

/* The per-expert part of the expert streaming: for every expert with rows, its
 * gate/up/down weights go up from host RAM on a copy stream, then gate/up on
 * its rows of dxg, the (clamped) SwiGLU and down into its rows of ddwn, all
 * queued on ctx->stream. dg/du/dd: device weight staging, dgu/dgu2: [pairs][FF]
 * scratch. resident: dg/du/dd already hold this layer's experts (uploaded at
 * load; the caller made ctx->stream wait for them), no copies. No sync. */
/* The expert-weight copy stream (and its event), per device. */
static gpuStream_t g_moe_cs[PICOLM_GPU_MAX_DEVICES];
static gpuEvent_t g_moe_cev[PICOLM_GPU_MAX_DEVICES];
gpuStream_t picolm_moe_copy_stream(int di) { return g_moe_cs[di]; }

static int
moe_expert_loop(gpu_device_ctx_t *ctx, int device, int di, int NE, const int *count, const int *cursor,
                int D, int FF, const float *dxg, float *dgu, float *dgu2, float *ddwn,
                uint8_t *dg, uint8_t *du, uint8_t *dd,
                const void *gate_w, const void *up_w, const void *down_w,
                int qt_gate, int qt_up, int qt_down,
                size_t gate_stride, size_t down_stride, float clamp_v, int resident = 0, int allow_grouped = 0) {
    /* resident: dg/du/dd already hold this layer's experts (VRAM upload or
     * prefetch; the caller made ctx->stream wait for them). */
    /* Weights go up on a second stream, one expert at a time, so expert e's
     * GEMMs run while e+1 is in flight, and only experts this chunk routes to.
     * At full PCIe speed when the model mapping is pinned (picolm_gpu_pin_host),
     * ~5 GB/s from pageable mmap'd memory otherwise. */
    gpuStream_t *cs = g_moe_cs;
    gpuEvent_t *cev = g_moe_cev;
    if (!cs[di] && (!gpu_ok(gpuStreamCreateWithFlags(&cs[di], gpuStreamNonBlocking), "moe copy stream") ||
                    !gpu_ok(gpuEventCreateWithFlags(&cev[di], gpuEventDisableTiming), "moe copy event"))) {
        cs[di] = 0; return 0;
    }
    /* The staging buffers are reused by the next call: its weight copies must not
     * start before this stream's earlier GEMMs (a previous layer) have read them. */
    static gpuEvent_t rev[PICOLM_GPU_MAX_DEVICES];
    if (!rev[di] && !gpu_ok(gpuEventCreateWithFlags(&rev[di], gpuEventDisableTiming), "moe reuse event")) return 0;
    if (!resident && (!gpu_ok(gpuEventRecord(rev[di], ctx->stream), "moe reuse record") ||
                      !gpu_ok(gpuStreamWaitEvent(cs[di], rev[di], 0), "moe reuse wait"))) return 0;

    /* Grouped path (Volta tensor cores, Q4_K/Q5_K/Q6_K experts): instead of a
     * quantise + GEMM launch per expert and projection (each GEMM only
     * ceil(O/64) blocks wide, the experts one after another), the rows are
     * quantised to Q8_K once per projection and one grouped launch covers all
     * experts: tile blockIdx.y = {expert, rows [s0, s1)} of the expert-grouped
     * rows, the weights the expert's slice of the staging buffer. All of the
     * chunk's expert weights are copied first. PICOLM_MOE_GROUPED=0 keeps the
     * per-expert loop. */
    static int grouped = -1;
    if (grouped < 0) { const char *e = getenv("PICOLM_MOE_GROUPED"); grouped = !(e && atoi(e) == 0); }
    /* Only the routed (Qwen) path asks for it: it prefetches the next layer, so
     * copying all of a chunk's experts before the grouped GEMMs costs nothing
     * there. picolm_gpu_moe_experts (GLM-5) has no prefetch and keeps the
     * per-expert loop, whose copies overlap the GEMMs (grouped: 191 -> 173). */
    const int use_grouped = grouped && allow_grouped;
    const int kq3 = (qt_gate == 12 || qt_gate == 13 || qt_gate == 14) &&
                    (qt_up == 12 || qt_up == 13 || qt_up == 14) &&
                    (qt_down == 12 || qt_down == 13 || qt_down == 14);
    /* resident: the caller already has this layer's experts in dg/du/dd (the
     * VRAM-resident tensors, or a prefetched slot). The prefetch only happens
     * when the grouped path can run (pf_ok requires it), so no extra gate is
     * needed here: the per-expert loop below also handles resident weights
     * (it skips the copies). */
    if (use_grouped && kq3 && ctx->has_hmma && picolm_gpu_q8_hmma() && D % 256 == 0 && FF % 256 == 0) {
        const int TS = 128;   /* == I6H_TS, the kernel's token tile */
        int pairs = 0, nt = 0;
        for (int e = 0; e < NE; e++) { pairs += count[e]; nt += (count[e] + TS - 1) / TS; }
        if (pairs < 1) return 1;
        static int *h_tiles; static size_t h_cap;
        static int *d_tiles[PICOLM_GPU_MAX_DEVICES]; static size_t d_cap[PICOLM_GPU_MAX_DEVICES];
        if (h_cap < (size_t)nt * 3) { free(h_tiles); h_tiles = (int *)malloc((size_t)nt * 3 * sizeof(int)); h_cap = h_tiles ? (size_t)nt * 3 : 0; }
        if (!h_tiles) return 0;
        if (d_cap[di] < (size_t)nt * 3) {
            if (d_tiles[di]) gpuFree(d_tiles[di]);
            d_tiles[di] = NULL; d_cap[di] = 0;
            if (!gpu_ok(gpuMalloc((void **)&d_tiles[di], (size_t)nt * 3 * sizeof(int)), "moe tiles")) return 0;
            d_cap[di] = (size_t)nt * 3;
        }
        int k = 0;
        for (int e = 0; e < NE; e++)
            for (int s0 = cursor[e]; s0 < cursor[e] + count[e]; s0 += TS) {
                h_tiles[3 * k] = e; h_tiles[3 * k + 1] = s0;
                h_tiles[3 * k + 2] = s0 + TS < cursor[e] + count[e] ? s0 + TS : cursor[e] + count[e];
                k++;
            }
        if (!gpu_ok(gpuMemcpyAsync(d_tiles[di], h_tiles, (size_t)nt * 3 * sizeof(int), gpuMemcpyHostToDevice, ctx->stream), "moe H2D tiles"))
            return 0;
        for (int e = 0; e < NE && !resident; e++) {
            if (!count[e]) continue;
            if (!gpu_ok(gpuMemcpyAsync(dg + e * gate_stride, (const uint8_t *)gate_w + e * gate_stride, gate_stride,
                                       gpuMemcpyHostToDevice, cs[di]), "moe H2D gate") ||
                !gpu_ok(gpuMemcpyAsync(du + e * gate_stride, (const uint8_t *)up_w + e * gate_stride, gate_stride,
                                       gpuMemcpyHostToDevice, cs[di]), "moe H2D up") ||
                !gpu_ok(gpuMemcpyAsync(dd + e * down_stride, (const uint8_t *)down_w + e * down_stride, down_stride,
                                       gpuMemcpyHostToDevice, cs[di]), "moe H2D down"))
                return 0;
        }
        /* Q8_K of the gathered rows (shared by gate and up) while the weights copy */
        const int maxI = D > FF ? D : FF;
        const size_t nsb = (size_t)pairs * (maxI / 256);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, (size_t)pairs * maxI) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, nsb * sizeof(float))) return 0;
        if (ctx->q8_k_bsums_cap < nsb * 16 * sizeof(int16_t)) {
            if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
            if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, nsb * 16 * sizeof(int16_t)), "moe q8_K bsums")) {
                ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
            }
            ctx->q8_k_bsums_cap = nsb * 16 * sizeof(int16_t);
        }
        int16_t *bs = (int16_t *)ctx->q8_k_bsums;
        picolm_quantize_q8_K<<<dim3((unsigned)(D / 256), (unsigned)pairs), 256, 0, ctx->stream>>>(
            ctx->q8_xd, ctx->q8_xq, bs, dxg, D, pairs, 0);
        if (!resident && (!gpu_ok(gpuEventRecord(cev[di], cs[di]), "moe copy record") ||
                          !gpu_ok(gpuStreamWaitEvent(ctx->stream, cev[di], 0), "moe copy wait"))) return 0;
        const dim3 g1((unsigned)((FF + 63) / 64), (unsigned)nt), g2((unsigned)((D + 63) / 64), (unsigned)nt);
        if (!picolm_kq_q8_K_matmul_hmma_grouped_launch(qt_gate, g1, ctx->stream, dgu, ctx->q8_xq, ctx->q8_xd, bs,
                dg, pairs, D, FF, (int)(gate_stride / FF), FF, d_tiles[di], gate_stride) ||
            !picolm_kq_q8_K_matmul_hmma_grouped_launch(qt_up, g1, ctx->stream, dgu2, ctx->q8_xq, ctx->q8_xd, bs,
                du, pairs, D, FF, (int)(gate_stride / FF), FF, d_tiles[di], gate_stride)) return 0;
        const size_t m = (size_t)pairs * FF;
        unsigned nb = (unsigned)((m + 255) / 256); if (nb > 4096) nb = 4096;
        picolm_glm5_swiglu_kernel<<<nb, 256, 0, ctx->stream>>>(dgu, dgu2, m, clamp_v);
        picolm_quantize_q8_K<<<dim3((unsigned)(FF / 256), (unsigned)pairs), 256, 0, ctx->stream>>>(
            ctx->q8_xd, ctx->q8_xq, bs, dgu, FF, pairs, 0);
        if (!picolm_kq_q8_K_matmul_hmma_grouped_launch(qt_down, g2, ctx->stream, ddwn, ctx->q8_xq, ctx->q8_xd, bs,
                dd, pairs, FF, D, (int)(down_stride / D), D, d_tiles[di], down_stride)) return 0;
        return gpu_ok(gpuGetLastError(), "moe grouped");
    }
    /* fp16 path (Volta tensor cores; the IQ expert types have no int8 kernels):
     * every routed row converted to fp16 once per projection, each expert's
     * weights dequantised to fp16 and one dense GEMM per expert and projection.
     * Copies (not resident) run ahead on the copy stream, one event per expert. */
    if (ctx->has_hmma && (moe_h16_type(qt_gate) || moe_h16_type(qt_up) || moe_h16_type(qt_down)) &&
        picolm_h16_supported(qt_gate) && picolm_h16_supported(qt_up) && picolm_h16_supported(qt_down) &&
        D % picolm_h16_block(qt_gate) == 0 && D % picolm_h16_block(qt_up) == 0 && FF % picolm_h16_block(qt_down) == 0 &&
        D % 32 == 0 && FF % 32 == 0) {
        int pairs = 0;
        for (int e = 0; e < NE; e++) pairs += count[e];
        if (pairs < 1) return 1;
        static __half *hw[PICOLM_GPU_MAX_DEVICES], *hx[PICOLM_GPU_MAX_DEVICES];
        static size_t hw_cap[PICOLM_GPU_MAX_DEVICES], hx_cap[PICOLM_GPU_MAX_DEVICES];
        const size_t wn = (size_t)2 * D * FF;   /* two weight slots: dequant of the next overlaps nothing, but keeps WAR simple */
        const int maxI = D > FF ? D : FF;
        const size_t xn = (size_t)pairs * maxI + (size_t)2 * pairs + 64;
        if (hw_cap[di] < wn) {
            if (hw[di]) gpuFree(hw[di]);
            hw[di] = NULL; hw_cap[di] = 0;
            if (!gpu_ok(gpuMalloc((void **)&hw[di], wn * sizeof(__half)), "moe h16 w")) return 0;
            hw_cap[di] = wn;
        }
        if (hx_cap[di] < xn) {
            if (hx[di]) gpuFree(hx[di]);
            hx[di] = NULL; hx_cap[di] = 0;
            if (!gpu_ok(gpuMalloc((void **)&hx[di], xn * sizeof(__half)), "moe h16 x")) return 0;
            hx_cap[di] = xn;
        }
        __half *W0 = hw[di];
        __half *X = hx[di];
        float *xsc = (float *)(X + (((size_t)pairs * maxI + 63) & ~(size_t)63));
        /* copies of every routed expert first, on the copy stream (in expert order) */
        if (!resident) {
            for (int e = 0; e < NE; e++) {
                if (!count[e]) continue;
                if (!gpu_ok(gpuMemcpyAsync(dg + e * gate_stride, (const uint8_t *)gate_w + e * gate_stride, gate_stride,
                                           gpuMemcpyHostToDevice, cs[di]), "moe H2D gate") ||
                    !gpu_ok(gpuMemcpyAsync(du + e * gate_stride, (const uint8_t *)up_w + e * gate_stride, gate_stride,
                                           gpuMemcpyHostToDevice, cs[di]), "moe H2D up") ||
                    !gpu_ok(gpuMemcpyAsync(dd + e * down_stride, (const uint8_t *)down_w + e * down_stride, down_stride,
                                           gpuMemcpyHostToDevice, cs[di]), "moe H2D down"))
                    return 0;
            }
        }
        if (!picolm_f32_to_f16_launch(ctx->stream, X, xsc, dxg, pairs, D, 0)) return 0;
        if (!resident && (!gpu_ok(gpuEventRecord(cev[di], cs[di]), "moe copy record") ||
                          !gpu_ok(gpuStreamWaitEvent(ctx->stream, cev[di], 0), "moe copy wait"))) return 0;
        const int rg = (int)(gate_stride / FF), rd = (int)(down_stride / D);
        for (int e = 0; e < NE; e++) {
            if (!count[e]) continue;
            const int pos = cursor[e], n = count[e];
            if (!picolm_dequant_f16_launch(ctx->stream, W0, dg + (size_t)e * gate_stride, qt_gate, D, FF, rg) ||
                !picolm_h16_gemm_launch(ctx->stream, dgu + (size_t)pos * FF, W0, X + (size_t)pos * D, xsc + pos, n, D, FF, FF) ||
                !picolm_dequant_f16_launch(ctx->stream, W0, du + (size_t)e * gate_stride, qt_up, D, FF, rg) ||
                !picolm_h16_gemm_launch(ctx->stream, dgu2 + (size_t)pos * FF, W0, X + (size_t)pos * D, xsc + pos, n, D, FF, FF))
                return 0;
        }
        {
            const size_t m = (size_t)pairs * FF;
            unsigned nb = (unsigned)((m + 255) / 256); if (nb > 4096) nb = 4096;
            picolm_glm5_swiglu_kernel<<<nb, 256, 0, ctx->stream>>>(dgu, dgu2, m, clamp_v);
        }
        if (!picolm_f32_to_f16_launch(ctx->stream, X, xsc, dgu, pairs, FF, 0)) return 0;
        for (int e = 0; e < NE; e++) {
            if (!count[e]) continue;
            const int pos = cursor[e], n = count[e];
            if (!picolm_dequant_f16_launch(ctx->stream, W0, dd + (size_t)e * down_stride, qt_down, FF, D, rd) ||
                !picolm_h16_gemm_launch(ctx->stream, ddwn + (size_t)pos * D, W0, X + (size_t)pos * FF, xsc + pos, n, FF, D, D))
                return 0;
        }
        return gpu_ok(gpuGetLastError(), "moe h16");
    }
    /* Few rows per expert (short prompts, chat turns): one float-activation IQ
     * GEMV launch per projection over all routed rows (slot p reads its expert's
     * weights through a pointer table) instead of a dequantise + fp16 GEMM per
     * expert and projection. Those GEMMs are only O/64 blocks wide and cost
     * about the same for 4 rows as for 64; the GEMV reads the quantised weights
     * once per row. Up to MOE_IQV_ROWS rows per routed expert on average. */
    {
        auto iqv_t = [](int q) { return q == 17 || q == 18 || q == 22; };
        int active = 0, iq_pairs = 0;
        for (int e = 0; e < NE; e++) { active += count[e] > 0; iq_pairs += count[e]; }
        const int MOE_IQV_ROWS = 24;
        const size_t us = gate_stride;   /* up stride == gate stride in moe_expert_loop */
        if (iqv_t(qt_gate) && iqv_t(qt_up) && (iqv_t(qt_down) || qt_down == GGUF_TYPE_IQ4_NL) && D % 256 == 0 &&
            (qt_down == GGUF_TYPE_IQ4_NL ? FF % 32 == 0 : FF % 256 == 0) && FF % 4 == 0 && iq_pairs <= 65535 &&
            iq_pairs <= MOE_IQV_ROWS * active) {
            static const void **htab; static size_t htab_cap;
            static const void **dtab[PICOLM_GPU_MAX_DEVICES]; static size_t dtab_cap[PICOLM_GPU_MAX_DEVICES];
            const size_t tn = (size_t)3 * iq_pairs;
            if (htab_cap < tn) {
                const void **nt = (const void **)realloc(htab, tn * sizeof(void *));
                if (!nt) return 0;
                htab = nt; htab_cap = tn;
            }
            if (dtab_cap[di] < tn) {
                if (dtab[di]) gpuFree(dtab[di]);
                dtab[di] = NULL; dtab_cap[di] = 0;
                if (!gpu_ok(gpuMalloc((void **)&dtab[di], tn * sizeof(void *)), "moe iqv tables")) return 0;
                dtab_cap[di] = tn;
            }
            for (int e = 0; e < NE; e++)
                for (int p = cursor[e]; p < cursor[e] + count[e]; p++) {
                    htab[p] = dg + (size_t)e * gate_stride;
                    htab[iq_pairs + p] = du + (size_t)e * us;
                    htab[2 * (size_t)iq_pairs + p] = dd + (size_t)e * down_stride;
                }
            const void *const *tg = dtab[di], *const *tu = tg + iq_pairs, *const *td = tu + iq_pairs;
            if (!gpu_ok(gpuMemcpyAsync(dtab[di], htab, tn * sizeof(void *), gpuMemcpyHostToDevice, ctx->stream), "moe iqv H2D") ||
                (!resident && (!gpu_ok(gpuEventRecord(cev[di], cs[di]), "moe copy record") ||
                               !gpu_ok(gpuStreamWaitEvent(ctx->stream, cev[di], 0), "moe copy wait"))))
                return 0;
            if (!picolm_iq_gemv_moe_launch(qt_gate, ctx->stream, dgu, dxg, tg, D, FF, (int)(gate_stride / FF), iq_pairs, 0) ||
                !picolm_iq_gemv_moe_launch(qt_up, ctx->stream, dgu2, dxg, tu, D, FF, (int)(us / FF), iq_pairs, 0))
                return 0;
            const size_t m = (size_t)iq_pairs * FF;
            unsigned nb = (unsigned)((m + 255) / 256); if (nb > 4096) nb = 4096;
            picolm_glm5_swiglu_kernel<<<nb, 256, 0, ctx->stream>>>(dgu, dgu2, m, clamp_v);
            if (!picolm_iq_gemv_moe_launch(qt_down, ctx->stream, ddwn, dgu, td, FF, D, (int)(down_stride / D), iq_pairs, 0))
                return 0;
            return gpu_ok(gpuGetLastError(), "moe iqv");
        }
    }
    picolm_gpu_tensor_t tg, tu, td;
    memset(&tg, 0, sizeof tg); tg.qtype = (gguf_type_t)qt_gate; tg.I = D; tg.O = FF; tg.device = device;
    tg.row_bytes = gate_stride / FF; tg.block_size = gguf_block_size((gguf_type_t)qt_gate);
    tu = tg; tu.qtype = (gguf_type_t)qt_up; tu.block_size = gguf_block_size((gguf_type_t)qt_up);
    memset(&td, 0, sizeof td); td.qtype = (gguf_type_t)qt_down; td.I = FF; td.O = D; td.device = device;
    td.row_bytes = down_stride / D; td.block_size = gguf_block_size((gguf_type_t)qt_down);
    for (int e = 0; e < NE; e++) {
        if (!count[e]) continue;
        const size_t pos = (size_t)cursor[e], n = (size_t)count[e];
        if (!resident && (!gpu_ok(gpuMemcpyAsync(dg + e * gate_stride, (const uint8_t *)gate_w + e * gate_stride, gate_stride,
                                   gpuMemcpyHostToDevice, cs[di]), "moe H2D gate") ||
            !gpu_ok(gpuMemcpyAsync(du + e * gate_stride, (const uint8_t *)up_w + e * gate_stride, gate_stride,
                                   gpuMemcpyHostToDevice, cs[di]), "moe H2D up") ||
            !gpu_ok(gpuMemcpyAsync(dd + e * down_stride, (const uint8_t *)down_w + e * down_stride, down_stride,
                                   gpuMemcpyHostToDevice, cs[di]), "moe H2D down") ||
            !gpu_ok(gpuEventRecord(cev[di], cs[di]), "moe copy record") ||
            !gpu_ok(gpuStreamWaitEvent(ctx->stream, cev[di], 0), "moe copy wait")))
            return 0;
        tg.weights = dg + (size_t)e * gate_stride;
        tu.weights = du + (size_t)e * gate_stride;
        td.weights = dd + (size_t)e * down_stride;
        if (!picolm_gpu_matmul_dev(&tg, dgu + pos * FF, dxg + pos * D, (int)n, device, 0, 0) ||
            !picolm_gpu_matmul_dev(&tu, dgu2 + pos * FF, dxg + pos * D, (int)n, device, 0, 0)) return 0;
        const size_t m = n * FF;
        unsigned nb = (unsigned)((m + 255) / 256); if (nb > 4096) nb = 4096;
        picolm_glm5_swiglu_kernel<<<nb, 256, 0, ctx->stream>>>(dgu + pos * FF, dgu2 + pos * FF, m, clamp_v);
        if (!gpu_ok(gpuGetLastError(), "moe swiglu")) return 0;
        if (!picolm_gpu_matmul_dev(&td, ddwn + pos * D, dgu + pos * FF, (int)n, device, 0, 0)) return 0;
    }
    return 1;
}

/* Device weight staging and activation scratch for the expert streaming, grown on demand. */
static int
moe_buffers(int di, size_t wbytes, size_t abytes, uint8_t **w, float **a) {
    static uint8_t *wbuf[PICOLM_GPU_MAX_DEVICES]; static size_t wcap[PICOLM_GPU_MAX_DEVICES];
    static float *abuf[PICOLM_GPU_MAX_DEVICES]; static size_t acap[PICOLM_GPU_MAX_DEVICES];
    if (wcap[di] < wbytes) {
        if (wbuf[di]) gpuFree(wbuf[di]);
        wbuf[di] = NULL; wcap[di] = 0;
        if (!gpu_ok(gpuMalloc((void **)&wbuf[di], wbytes), "moe experts weight buffer")) return 0;
        wcap[di] = wbytes;
    }
    if (acap[di] < abytes) {
        if (abuf[di]) gpuFree(abuf[di]);
        abuf[di] = NULL; acap[di] = 0;
        if (!gpu_ok(gpuMalloc((void **)&abuf[di], abytes), "moe experts act buffer")) return 0;
        acap[di] = abytes;
    }
    *w = wbuf[di]; *a = abuf[di];
    return 1;
}

/* y = a * y + x over n floats (MoE decode: gated shared expert + routed experts). */
__global__ void picolm_scale_add_kernel(float *y, const float *x, float a, int n) {
    for (int i = (int)(gpuBlockIdx_x * gpuBlockDim_x + gpuThreadIdx_x); i < n; i += (int)(gpuGridDim_x * gpuBlockDim_x))
        y[i] = a * y[i] + x[i];
}

extern "C" int picolm_gpu_scale_add_dev(float *y, const float *x, float a, int n, int device) {
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx) || n < 1) return 0;
    picolm_scale_add_kernel<<<(unsigned)((n + 255) / 256), 256, 0, ctx->stream>>>(y, x, a, n);
    return gpu_ok(gpuGetLastError(), "scale_add");
}

/* Gather: row p of xg = row src[p] of x (x_stride floats apart). */
__global__ void picolm_moe_gather_kernel(float *xg, const float *x, const int *src, int D, int x_stride) {
    const int p = (int)gpuBlockIdx_x;
    const float *r = x + (size_t)src[p] * x_stride;
    float *o = xg + (size_t)p * D;
    for (int d = (int)gpuThreadIdx_x; d < D; d += (int)gpuBlockDim_x) o[d] = r[d];
}

/* Weighted reduce: out row t = sum_i w[t*K+i] * dwn row slot[t*K+i], in order i,
 * plus sh row t when sh is not NULL. */
__global__ void picolm_moe_reduce_kernel(float *out, int out_stride, const float *dwn, const int *slot,
                                         const float *w, const float *sh, int K, int D) {
    const int t = (int)gpuBlockIdx_x;
    for (int d = (int)gpuThreadIdx_x; d < D; d += (int)gpuBlockDim_x) {
        float acc = 0.0f;
        for (int i = 0; i < K; i++) {
            const float wi = w[(size_t)t * K + i];   /* 0: a pair with no row (computed elsewhere) */
            if (wi != 0.0f) acc += wi * dwn[(size_t)slot[(size_t)t * K + i] * D + d];
        }
        if (sh) acc += sh[(size_t)t * D + d];
        out[(size_t)t * out_stride + d] = acc;
    }
}

/* MoE FFN of n tokens whose normed rows are already on the device: x_dev rows
 * x_stride floats apart, routed on the host to K experts each. src[pairs] is the
 * token of each expert-grouped row (count/cursor: the expert-grouped rows),
 * slot[n*K] and w[n*K] the grouped row and weight of each (token, k). pairs may
 * be below n*K when the caller computes some experts itself: their (token, k)
 * entries have w 0 and no row. Gathers on
 * the device, runs the experts streamed from host RAM, and queues nothing else:
 * picolm_gpu_moe_ffn_reduce writes the result. Avoids the [pairs][D] round trip.
 * Returns 0 (nothing queued that matters) on failure. */
static struct { float *dwn; int *slot; float *w; float *sh; int n, K, D; } g_moe_pend[PICOLM_GPU_MAX_DEVICES];

extern "C" int
picolm_gpu_moe_ffn_routed(int device, int NE, const int *count, const int *cursor, int pairs,
                          int n, int K, int D, int FF, const float *x_dev, int x_stride,
                          const int *src, const int *slot, const float *w,
                          const void *gate_w, const void *up_w, const void *down_w,
                          int qt_gate, int qt_up, int qt_down,
                          size_t gate_stride, size_t down_stride,
                          const void *next_gate, const void *next_up, const void *next_down,
                          size_t next_gate_stride, size_t next_down_stride, int on_device) {
    if (NE < 1 || pairs < 1 || n < 1 || K < 1 || D < 1 || FF < 1 || pairs > n * K) return 0;
    const int np = n * K;   /* (token, k) entries of slot and w; pairs is the expert rows */
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    if (!moe_types_ok(ctx, qt_gate, qt_up, qt_down)) return 0;
    const int di = device < PICOLM_GPU_MAX_DEVICES ? device : 0;
    const size_t wbytes = on_device ? 0 : (size_t)NE * (2 * gate_stride + down_stride);
    /* xg, gu, gu2, dwn, then src/slot/w and the shared-expert rows */
    const size_t fl = (size_t)pairs * (2 * (size_t)D + 2 * (size_t)FF) + (size_t)pairs + 2 * (size_t)np + (size_t)n * D;
    /* the slots must also hold the next layer, whose types (strides) may differ */
    const size_t nbytes = (on_device || !next_gate) ? 0 : (size_t)NE * (2 * next_gate_stride + next_down_stride);
    const size_t slot_bytes = wbytes > nbytes ? wbytes : nbytes;
    uint8_t *wb; float *ab;
    if (!moe_buffers(di, slot_bytes, fl * sizeof(float), &wb, &ab)) return 0;
    static uint8_t *wb_seen[PICOLM_GPU_MAX_DEVICES];
    /* Two weight slots for prefetching the next layer's experts during this
     * one (the chunk routes to practically every expert at >= 256 tokens, so
     * the whole next layer goes up in three large copies). slot 0 is wb; slot 1
     * is allocated on first use; without it there is no prefetch.
     * on_device (the experts are VRAM-resident from load): no slots or prefetch,
     * dg/du/dd are the VRAM tensors themselves. */
    static uint8_t *slot1[PICOLM_GPU_MAX_DEVICES]; static size_t slot1_cap[PICOLM_GPU_MAX_DEVICES];
    static const void *owner[PICOLM_GPU_MAX_DEVICES][2];
    static gpuEvent_t ready_ev[PICOLM_GPU_MAX_DEVICES][2], done_ev[PICOLM_GPU_MAX_DEVICES][2];
    static int done_rec[PICOLM_GPU_MAX_DEVICES][2], ev_ok[PICOLM_GPU_MAX_DEVICES];
    static int pf_min = 0;
    /* Default: prefetch once the chunk routes about four rows per expert (all but
     * ~2% of the experts get rows, so copying the whole next layer wastes little);
     * 128 tokens for 128 experts top-8, where a fixed 256 left chat turns without it. */
    static int pf_set = -1;   /* PICOLM_MOE_PREFETCH_MIN: tokens (0: never) instead of the default */
    if (pf_set < 0) { const char *e = getenv("PICOLM_MOE_PREFETCH_MIN"); pf_set = e ? 1 : 0; pf_min = e ? atoi(e) : 0; }
    const int pf_n = pf_set ? (pf_min > 0 ? pf_min : 1 << 30) : (4 * NE + K - 1) / K;
    if (!ev_ok[di]) {
        ev_ok[di] = 1;
        for (int i = 0; i < 2; i++)
            if (gpuEventCreateWithFlags(&ready_ev[di][i], gpuEventDisableTiming) != gpuSuccess ||
                gpuEventCreateWithFlags(&done_ev[di][i], gpuEventDisableTiming) != gpuSuccess) ev_ok[di] = -1;
    }
    const int kq3 = (qt_gate == 12 || qt_gate == 13 || qt_gate == 14) &&
                    (qt_up == 12 || qt_up == 13 || qt_up == 14) &&
                    (qt_down == 12 || qt_down == 13 || qt_down == 14);
    /* the fp16 expert path (IQ types) also reads whole layers from the slots */
    const int h16x = ctx->has_hmma && (moe_h16_type(qt_gate) || moe_h16_type(qt_up) || moe_h16_type(qt_down)) &&
                     picolm_h16_supported(qt_gate) && picolm_h16_supported(qt_up) && picolm_h16_supported(qt_down) &&
                     D % 256 == 0 && FF % 32 == 0;
    const int pf_ok = !on_device && ev_ok[di] == 1 && n >= pf_n &&
                      ((kq3 && ctx->has_hmma && picolm_gpu_q8_hmma() && D % 256 == 0 && FF % 256 == 0 &&
                        !(getenv("PICOLM_MOE_GROUPED") && atoi(getenv("PICOLM_MOE_GROUPED")) == 0)) || h16x);
    if (!on_device) {
        if (wb != wb_seen[di]) { owner[di][0] = NULL; wb_seen[di] = wb; }   /* slot 0 was reallocated */
        if (pf_ok && slot1_cap[di] < slot_bytes) {
            if (slot1[di]) gpuFree(slot1[di]);
            slot1[di] = NULL; slot1_cap[di] = 0; owner[di][1] = NULL;
            if (gpuMalloc((void **)&slot1[di], slot_bytes) == gpuSuccess) slot1_cap[di] = slot_bytes;
            else (void)gpuGetLastError();
        }
    }
    uint8_t *slots[2] = { wb, slot1[di] };
    int cur = -1, resident = 0;
    uint8_t *dg, *du, *dd;
    if (on_device) {
        /* gate_w/up_w/down_w are the VRAM-resident stacked expert tensors (device
         * pointers); moe_expert_loop's resident branch indexes dg/du/dd, so hand
         * it those, not the (unallocated) staging buffer. */
        dg = (uint8_t *)gate_w; du = (uint8_t *)up_w; dd = (uint8_t *)down_w;
        resident = 1; cur = 0;
    } else {
        if (pf_ok && slot1[di]) {
            for (int i = 0; i < 2; i++) if (owner[di][i] == gate_w) { cur = i; resident = 1; }
            if (cur < 0) cur = (owner[di][0] == next_gate) ? 1 : 0;
        } else {
            cur = 0; owner[di][0] = owner[di][1] = NULL;   /* plain path: slot 0, nothing resident */
        }
        if (!resident) owner[di][cur] = NULL;   /* overwritten by this call's copies */
        dg = slots[cur]; du = dg + (size_t)NE * gate_stride; dd = du + (size_t)NE * gate_stride;
    }
    float *dxg = ab, *dgu = dxg + (size_t)pairs * D, *dgu2 = dgu + (size_t)pairs * FF,
          *ddwn = dgu2 + (size_t)pairs * FF;
    int *dsrc = (int *)(ddwn + (size_t)pairs * D), *dslot = dsrc + pairs;
    float *dw = (float *)(dslot + np), *dsh = dw + np;
    if (!gpu_ok(gpuMemcpyAsync(dsrc, src, (size_t)pairs * sizeof(int), gpuMemcpyHostToDevice, ctx->stream), "moe H2D src") ||
        !gpu_ok(gpuMemcpyAsync(dslot, slot, (size_t)np * sizeof(int), gpuMemcpyHostToDevice, ctx->stream), "moe H2D slot") ||
        !gpu_ok(gpuMemcpyAsync(dw, w, (size_t)np * sizeof(float), gpuMemcpyHostToDevice, ctx->stream), "moe H2D w"))
        return 0;
    picolm_moe_gather_kernel<<<(unsigned)pairs, 256, 0, ctx->stream>>>(dxg, x_dev, dsrc, D, x_stride > 0 ? x_stride : D);
    if (!gpu_ok(gpuGetLastError(), "moe gather")) return 0;
    if (resident && !on_device && !gpu_ok(gpuStreamWaitEvent(ctx->stream, ready_ev[di][cur], 0), "moe prefetch wait")) return 0;
    /* this layer's copies (when not prefetched) are queued on the copy stream first */
    if (!moe_expert_loop(ctx, device, di, NE, count, cursor, D, FF, dxg, dgu, dgu2, ddwn, dg, du, dd,
                         gate_w, up_w, down_w, qt_gate, qt_up, qt_down, gate_stride, down_stride, 0.0f, resident, 1))
        return 0;
    if (pf_ok && slot1[di]) {
        if (!resident) owner[di][cur] = NULL;   /* slot cur holds only this chunk's routed experts */
        if (!gpu_ok(gpuEventRecord(done_ev[di][cur], ctx->stream), "moe done record")) return 0;
        done_rec[di][cur] = 1;
        /* prefetch the next layer into the other slot once its last compute is done */
        const int o = 1 - cur;
        gpuStream_t cs = picolm_moe_copy_stream(di);
        if (next_gate && next_up && next_down && cs && owner[di][o] != next_gate) {
            uint8_t *pg = slots[o], *pu = pg + (size_t)NE * next_gate_stride, *pd = pu + (size_t)NE * next_gate_stride;
            if ((done_rec[di][o] && !gpu_ok(gpuStreamWaitEvent(cs, done_ev[di][o], 0), "moe prefetch slot wait")) ||
                !gpu_ok(gpuMemcpyAsync(pg, next_gate, (size_t)NE * next_gate_stride, gpuMemcpyHostToDevice, cs), "moe prefetch gate") ||
                !gpu_ok(gpuMemcpyAsync(pu, next_up, (size_t)NE * next_gate_stride, gpuMemcpyHostToDevice, cs), "moe prefetch up") ||
                !gpu_ok(gpuMemcpyAsync(pd, next_down, (size_t)NE * next_down_stride, gpuMemcpyHostToDevice, cs), "moe prefetch down") ||
                !gpu_ok(gpuEventRecord(ready_ev[di][o], cs), "moe prefetch record")) { owner[di][o] = NULL; return 0; }
            owner[di][o] = next_gate;
        }
    }
    g_moe_pend[di].dwn = ddwn; g_moe_pend[di].slot = dslot; g_moe_pend[di].w = dw; g_moe_pend[di].sh = dsh;
    g_moe_pend[di].n = n; g_moe_pend[di].K = K; g_moe_pend[di].D = D;
    return 1;
}

/* Finish picolm_gpu_moe_ffn_routed: out_dev rows (out_stride floats apart) = the
 * weighted expert sum, plus sh_host rows (n x D, packed; NULL: none). */
extern "C" int
picolm_gpu_moe_ffn_reduce(int device, float *out_dev, int out_stride, const float *sh_host) {
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    const int di = device < PICOLM_GPU_MAX_DEVICES ? device : 0;
    const int n = g_moe_pend[di].n, K = g_moe_pend[di].K, D = g_moe_pend[di].D;
    if (n < 1) return 0;
    if (sh_host && !gpu_ok(gpuMemcpyAsync(g_moe_pend[di].sh, sh_host, (size_t)n * D * sizeof(float),
                                          gpuMemcpyHostToDevice, ctx->stream), "moe H2D shexp")) return 0;
    picolm_moe_reduce_kernel<<<(unsigned)n, 256, 0, ctx->stream>>>(out_dev, out_stride > 0 ? out_stride : D,
        g_moe_pend[di].dwn, g_moe_pend[di].slot, g_moe_pend[di].w, sh_host ? g_moe_pend[di].sh : NULL, K, D);
    g_moe_pend[di].n = 0;
    return gpu_ok(gpuGetLastError(), "moe reduce");
}

/* Weighted reduce with the shared expert on the device: out row t = sum_i
 * w * dwn + sigmoid(gv[t]) * sh row t (gv NULL: gate 1). */
__global__ void picolm_moe_reduce_dev_kernel(float *out, int out_stride, const float *dwn, const int *slot,
                                             const float *w, const float *sh, const float *gv, int K, int D) {
    const int t = (int)gpuBlockIdx_x;
    const float g = gv ? 1.0f / (1.0f + expf(-gv[t])) : 1.0f;
    for (int d = (int)gpuThreadIdx_x; d < D; d += (int)gpuBlockDim_x) {
        float acc = 0.0f;
        for (int i = 0; i < K; i++) {
            const float wi = w[(size_t)t * K + i];   /* 0: a pair the caller computes elsewhere (no row) */
            if (wi != 0.0f) acc += wi * dwn[(size_t)slot[(size_t)t * K + i] * D + d];
        }
        out[(size_t)t * out_stride + d] = acc + g * sh[(size_t)t * D + d];
    }
}

extern "C" int
picolm_gpu_moe_ffn_reduce_dev(int device, float *out_dev, int out_stride, const float *sh_dev, const float *gv_dev) {
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    const int di = device < PICOLM_GPU_MAX_DEVICES ? device : 0;
    const int n = g_moe_pend[di].n, K = g_moe_pend[di].K, D = g_moe_pend[di].D;
    if (n < 1 || !sh_dev) return 0;
    picolm_moe_reduce_dev_kernel<<<(unsigned)n, 256, 0, ctx->stream>>>(out_dev, out_stride > 0 ? out_stride : D,
        g_moe_pend[di].dwn, g_moe_pend[di].slot, g_moe_pend[di].w, sh_dev, gv_dev, K, D);
    g_moe_pend[di].n = 0;
    return gpu_ok(gpuGetLastError(), "moe reduce dev");
}

/* Device pointer of a resident tensor (the stacked MoE experts). */
/* 1 when the device takes the Volta tensor-core paths (has_hmma). */
extern "C" int picolm_gpu_device_has_hmma(int device) {
    gpu_device_ctx_t *ctx = find_ctx(device);
    return ctx && ctx->has_hmma;
}

extern "C" void *picolm_gpu_tensor_data(void *t) { return t ? ((picolm_gpu_tensor_t *)t)->weights : NULL; }

/* Can picolm_gpu_moe_decode_dev() run a MoE decode with these expert types and
 * shapes? This is the ONLY definition of "what the fused VRAM MoE decode can
 * consume": model_load asks before it uploads an expert tensor to VRAM, and
 * picolm_gpu_moe_decode_dev() asks at entry. Keeping one predicate means an
 * expert tensor can never end up resident in VRAM while the decode still
 * reads it from host RAM (that combination slows EVERYTHING down: the upload
 * has evicted the model's page cache, and every decode token then streams the
 * experts back off disk -- the exact bug this predicate exists to prevent).
 * If the decode is taught a new expert type (IQ types etc.), it is ONE edit
 * here and the upload automatically follows. */
extern "C" int
picolm_gpu_moe_decode_supported(int qt_gate, int qt_up, int qt_down,
                                int NE, int K, int D, int FF) {
    if (K < 1 || K > 16 || NE < K || NE > 1024 || D % 256 || FF % 256) return 0;
    /* which: kquant_which()'s vocabulary (2..6 K-quants, 141 IQ6_K, the IQ ids).
     * picolm_moe_gemv_supported() is the launcher's own dispatch list, so this
     * predicate cannot drift from what the decode can actually launch. */
    int w[3] = { kquant_which((gguf_type_t)qt_gate), kquant_which((gguf_type_t)qt_up),
                 kquant_which((gguf_type_t)qt_down) };
    for (int i = 0; i < 3; i++) if (!picolm_moe_gemv_supported(w[i])) return 0;
    return 1;
}

/* MoE decode step from VRAM-resident experts (one token), all on the stream:
 * top-K of the router logits (+ the shared gate sigmoid(x . gi)), gate and up
 * of all slots in one GEMV launch, SwiGLU, down in one launch, then out =
 * sum_k w_k * down_k + gate * shared. Any expert type picolm_gpu_moe_decode_supported()
 * accepts (the K-quants Q2_K..Q6_K and the Q8_K-activation IQ types, through
 * picolm_moe_gemv_launch). With sh_gate/sh_up/sh_down of the routed experts'
 * shapes and types (Qwen3.5/3.6), the shared expert is slot K of the same
 * launches; otherwise (NULL) out holds the shared expert's output on entry.
 * gi NULL: gate 1. */
extern "C" int
picolm_gpu_moe_decode_dev(int device, void *gate_t, void *up_t, void *down_t, void *gi_t,
                          void *sh_gate_t, void *sh_up_t, void *sh_down_t,
                          const float *logits_dev, const float *x_dev, float *out_dev,
                          int NE, int K, int D, int FF) {
    picolm_gpu_tensor_t *tg = (picolm_gpu_tensor_t *)gate_t, *tu = (picolm_gpu_tensor_t *)up_t,
                        *td = (picolm_gpu_tensor_t *)down_t, *gi = (picolm_gpu_tensor_t *)gi_t;
    picolm_gpu_tensor_t *sg_t = (picolm_gpu_tensor_t *)sh_gate_t, *su_t = (picolm_gpu_tensor_t *)sh_up_t,
                        *sd_t = (picolm_gpu_tensor_t *)sh_down_t;
    if (!tg || !tu || !td || !picolm_gpu_moe_decode_supported((int)tg->qtype, (int)tu->qtype, (int)td->qtype,
                                                              NE, K, D, FF) || (gi && gi->qtype != 0)) return 0;
    const int wg = kquant_which(tg->qtype), wu = kquant_which(tu->qtype), wd = kquant_which(td->qtype);
    /* the slot tables hold a stride per projection: gate and up share the type
     * for the single fused launch (gate and up of every slot in one launch),
     * else the two projections take their own launches; the shared expert,
     * when fused in as slot K, must match the routed experts' types and shapes */
    const int gu_same = wg == wu;
    const int fused = sg_t && su_t && sd_t &&
                      sg_t->qtype == tg->qtype && su_t->qtype == tu->qtype &&
                      sd_t->qtype == td->qtype && sg_t->I == D && sg_t->O == FF &&
                      su_t->I == D && su_t->O == FF && sd_t->I == FF && sd_t->O == D;
    if (sg_t && !fused) return 0;   /* the caller computes the shared expert itself */
    const int S = K + (fused ? 1 : 0);
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    const int di = device < PICOLM_GPU_MAX_DEVICES ? device : 0;
    /* Q8_K xq [D], hq [S][FF] first (8-byte loads) | tables tab_gu[2S] tab_d[S] | ids[16] w[16] sg[4] |
     * gate, up [S][FF] (up right after gate: one launch writes both) | down [S][D] | xd, hd, bsums */
    const size_t nsx = D / 256, nsh = (size_t)S * FF / 256;
    const size_t bytes = (size_t)D + (size_t)S * FF + 3 * 17 * sizeof(void *) + 36 * 4 +
                         ((size_t)2 * S * FF + (size_t)S * D + nsx + nsh) * 4 + (nsx > nsh ? nsx : nsh) * 32 + 64;
    static uint8_t *buf[PICOLM_GPU_MAX_DEVICES]; static size_t cap[PICOLM_GPU_MAX_DEVICES];
    if (cap[di] < bytes) {
        if (buf[di]) gpuFree(buf[di]);
        buf[di] = NULL; cap[di] = 0;
        if (!gpu_ok(gpuMalloc((void **)&buf[di], bytes), "moe decode buffer")) return 0;
        cap[di] = bytes;
    }
    int8_t *xq = (int8_t *)buf[di], *hq = xq + D;
    const void **tab_gu = (const void **)(hq + (size_t)S * FF);
    const void **tab_d = tab_gu + 2 * S;
    int *ids = (int *)(tab_d + S);
    float *w = (float *)(ids + 16), *sg = w + 16, *dg = sg + 4, *du = dg + (size_t)S * FF, *dn = du + (size_t)S * FF;
    float *xd = dn + (size_t)S * D, *hd = xd + nsx;
    int16_t *bs = (int16_t *)(hd + nsh);
    const size_t gstride = (size_t)FF * tg->row_bytes, ustride = (size_t)FF * tu->row_bytes,
                 dstride = (size_t)D * td->row_bytes;
    const float *giw = gi ? (const float *)gi->weights : NULL;
    /* block 0: top-K; blocks 1..nsx: x to Q8_K (xd, xq, bs) in the same launch */
#define MOE_TOPK(NV) picolm_moe_topk_kernel<NV><<<(unsigned)(1 + nsx), 256, 0, ctx->stream>>>(logits_dev, NE, K, x_dev, giw, D, \
        ids, w, sg, (const uint8_t *)tg->weights, (const uint8_t *)tu->weights, (const uint8_t *)td->weights, gstride, dstride, \
        fused ? sg_t->weights : NULL, fused ? su_t->weights : NULL, fused ? sd_t->weights : NULL, tab_gu, tab_d, xd, xq, bs)
    if (NE <= 256) MOE_TOPK(8); else MOE_TOPK(32);
#undef MOE_TOPK
    /* gate and up of every slot in one launch: tab_gu[0..S) gate -> dg, [S..2S) up -> du */
    if (!picolm_kquant_gemv_moe_launch(wg, ctx->stream, dg, xq, xd, tab_gu, D, FF, (int)tg->row_bytes, 2 * S, 1))
        return 0;
    /* SwiGLU and its Q8_K quantisation in one launch */
    picolm_silu_mul_quantize_q8_K<<<dim3((unsigned)(FF / 256), (unsigned)S), 256, 0, ctx->stream>>>(hd, hq, bs, dg, du, FF, S);
    if (!picolm_kquant_gemv_moe_launch(wd, ctx->stream, dn, hq, hd, tab_d, FF, D, (int)td->row_bytes, S, 0))
        return 0;
    picolm_moe_combine_kernel<<<(unsigned)((D + 255) / 256), 256, 0, ctx->stream>>>(out_dev, dn, w, sg, K, D, fused);
    return gpu_ok(gpuGetLastError(), "moe decode (dev)");
}

/* MoE decode step from VRAM-resident experts of the IQ types (IQ2_XS / IQ2_S /
 * IQ3_XXS gate/up, IQ4_NL down; one type per projection), sigmoid router with
 * expert bias (glm4moe): top-K on the device, gate and up of the K slots in one
 * float-activation GEMV launch each, SwiGLU, down, then out = sum_k w_k *
 * down_k + out (out holds the shared expert's output on entry). */
extern "C" int
picolm_gpu_moe_decode_iq_dev(int device, void *gate_t, void *up_t, void *down_t, const float *bias_dev,
                             float scale, int norm, const float *logits_dev, const float *x_dev, float *out_dev,
                             int NE, int K, int D, int FF) {
    picolm_gpu_tensor_t *tg = (picolm_gpu_tensor_t *)gate_t, *tu = (picolm_gpu_tensor_t *)up_t,
                        *td = (picolm_gpu_tensor_t *)down_t;
    if (!tg || !tu || !td || K < 1 || K > 16 || NE < K || NE > 1024) return 0;
    auto gu_ok = [](int q) { return q == 17 || q == 18 || q == 22; };
    if (!gu_ok((int)tg->qtype) || !gu_ok((int)tu->qtype) || td->qtype != GGUF_TYPE_IQ4_NL) return 0;
    if (D % 256 || FF % 32) return 0;
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    const int di = device < PICOLM_GPU_MAX_DEVICES ? device : 0;
    /* tables tab_gu[2K] tab_d[K] | ids[16] w[16] sg[4] | gate, up [K][FF] | down [K][D] */
    const size_t bytes = 3 * 17 * sizeof(void *) + 36 * 4 + ((size_t)2 * K * FF + (size_t)K * D) * 4 + 64;
    static uint8_t *buf[PICOLM_GPU_MAX_DEVICES]; static size_t cap[PICOLM_GPU_MAX_DEVICES];
    if (cap[di] < bytes) {
        if (buf[di]) gpuFree(buf[di]);
        buf[di] = NULL; cap[di] = 0;
        if (!gpu_ok(gpuMalloc((void **)&buf[di], bytes), "moe iq decode buffer")) return 0;
        cap[di] = bytes;
    }
    /* float rows first (16-byte aligned for the GEMVs' float4 loads), then the small stuff */
    float *dg = (float *)buf[di], *du = dg + (size_t)K * FF, *dn = du + (size_t)K * FF;
    const void **tab_gu = (const void **)(dn + (size_t)K * D), **tab_d = tab_gu + 2 * K;
    int *ids = (int *)(tab_gu + 3 * 17);
    float *w = (float *)(ids + 16), *sg = w + 16;
    const size_t gstride = (size_t)FF * tg->row_bytes, dstride = (size_t)D * td->row_bytes;
    if (!picolm_moe_topk_sig_launch(ctx->stream, logits_dev, bias_dev, NE, K, scale, norm, ids, w, sg,
                                    (const uint8_t *)tg->weights, (const uint8_t *)tu->weights, (const uint8_t *)td->weights,
                                    gstride, dstride, tab_gu, tab_d))
        return 0;
    if (((uintptr_t)x_dev & 15) || (FF & 3)) return 0;
    if (!picolm_iq_gemv_moe_launch((int)tg->qtype, ctx->stream, dg, x_dev, tab_gu, D, FF, (int)tg->row_bytes, K, 1) ||
        !picolm_iq_gemv_moe_launch((int)tu->qtype, ctx->stream, du, x_dev, tab_gu + K, D, FF, (int)tu->row_bytes, K, 1))
        return 0;
    const size_t m = (size_t)K * FF;
    picolm_silu_mul<<<(unsigned)((m + 255) / 256), 256, 0, ctx->stream>>>(dg, du, m);
    if (!picolm_iq_gemv_moe_launch(GGUF_TYPE_IQ4_NL, ctx->stream, dn, dg, tab_d, FF, D, (int)td->row_bytes, K, 0))
        return 0;
    picolm_moe_combine_kernel<<<(unsigned)((D + 255) / 256), 256, 0, ctx->stream>>>(out_dev, dn, w, sg, K, D, 0);
    return gpu_ok(gpuGetLastError(), "moe iq decode (dev)");
}

/* Decode, experts in (page-locked) host RAM: n of the token's routed experts
 * computed on the GPU while the host does the others. Their weights go up on
 * ctx->stream (async from pinned memory), then gate/up GEMVs, SwiGLU, down and
 * out += sum_k w_k * down_k. gate_h/up_h/down_h: host pointers of the experts'
 * slices. IQ2_XS / IQ3_XXS / IQ2_S gate/up, IQ4_NL down (picolm_iqv). */
extern "C" int
picolm_gpu_moe_part_dev(int device, int n, const void *const *gate_h, const void *const *up_h,
                        const void *const *down_h, int qt_g, int qt_u, int qt_d, size_t gstride, size_t dstride,
                        const float *w_host, const float *x_dev, float *out_dev, int D, int FF) {
    if (n < 1 || n > 8 || D % 256 || FF % 32 || ((uintptr_t)x_dev & 15)) return 0;
    auto gu_ok = [](int q) { return q == 17 || q == 18 || q == 22; };
    if (!gu_ok(qt_g) || !gu_ok(qt_u) || qt_d != GGUF_TYPE_IQ4_NL) return 0;
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    const int di = device < PICOLM_GPU_MAX_DEVICES ? device : 0;
    /* weights [8][gate|up|down] | floats gate, up [8][FF], down [8][D] | tables, w, one */
    const size_t wslot = 2 * gstride + dstride, wbytes = (8 * wslot + 255) & ~(size_t)255;
    const size_t fbytes = ((size_t)2 * 8 * FF + (size_t)8 * D) * 4;
    const size_t bytes = wbytes + fbytes + 3 * 8 * sizeof(void *) + 16 * 4 + 64;
    static uint8_t *buf[PICOLM_GPU_MAX_DEVICES]; static size_t cap[PICOLM_GPU_MAX_DEVICES];
    static uint8_t *hb[PICOLM_GPU_MAX_DEVICES];   /* pinned host staging for the tables and weights */
    if (cap[di] < bytes) {
        if (buf[di]) gpuFree(buf[di]);
        buf[di] = NULL; cap[di] = 0;
        if (!gpu_ok(gpuMalloc((void **)&buf[di], bytes), "moe part buffer")) return 0;
        cap[di] = bytes;
    }
    if (!hb[di] && !gpu_ok(gpuMallocHost((void **)&hb[di], 4096), "moe part host staging")) { hb[di] = NULL; return 0; }
    uint8_t *wst = buf[di];
    float *dg = (float *)(wst + wbytes), *du = dg + (size_t)8 * FF, *dn = du + (size_t)8 * FF;
    const void **tab = (const void **)(dn + (size_t)8 * D);
    float *wd = (float *)(tab + 3 * 8), *one = wd + 8;
    /* the host staging may still feed the previous call's copy: wait for it */
    static gpuEvent_t hev[PICOLM_GPU_MAX_DEVICES]; static int hev_rec[PICOLM_GPU_MAX_DEVICES];
    if (!hev[di] && !gpu_ok(gpuEventCreateWithFlags(&hev[di], gpuEventDisableTiming), "moe part event")) return 0;
    if (hev_rec[di] && !gpu_ok(gpuEventSynchronize(hev[di]), "moe part staging wait")) return 0;
    const void **htab = (const void **)hb[di];
    float *hw = (float *)(htab + 3 * 8);
    for (int k = 0; k < n; k++) {
        uint8_t *slot = wst + (size_t)k * wslot;
        htab[k] = slot; htab[n + k] = slot + gstride; htab[2 * n + k] = slot + 2 * gstride;
        hw[k] = w_host[k];
    }
    hw[8] = 1.0f;
    if (!gpu_ok(gpuMemcpyAsync(tab, htab, 3 * 8 * sizeof(void *) + 9 * sizeof(float), gpuMemcpyHostToDevice, ctx->stream), "moe part tables") ||
        !gpu_ok(gpuEventRecord(hev[di], ctx->stream), "moe part event record"))
        return 0;
    hev_rec[di] = 1;
    for (int k = 0; k < n; k++) {
        uint8_t *slot = wst + (size_t)k * wslot;
        if (!gpu_ok(gpuMemcpyAsync(slot, gate_h[k], gstride, gpuMemcpyHostToDevice, ctx->stream), "moe part gate") ||
            !gpu_ok(gpuMemcpyAsync(slot + gstride, up_h[k], gstride, gpuMemcpyHostToDevice, ctx->stream), "moe part up") ||
            !gpu_ok(gpuMemcpyAsync(slot + 2 * gstride, down_h[k], dstride, gpuMemcpyHostToDevice, ctx->stream), "moe part down"))
            return 0;
    }
    if (!picolm_iq_gemv_moe_launch(qt_g, ctx->stream, dg, x_dev, tab, D, FF, (int)(gstride / FF), n, 1) ||
        !picolm_iq_gemv_moe_launch(qt_u, ctx->stream, du, x_dev, tab + n, D, FF, (int)(gstride / FF), n, 1))
        return 0;
    const size_t m = (size_t)n * FF;
    picolm_silu_mul<<<(unsigned)((m + 255) / 256), 256, 0, ctx->stream>>>(dg, du, m);
    if (!picolm_iq_gemv_moe_launch(qt_d, ctx->stream, dn, dg, tab + 2 * n, FF, D, (int)(dstride / D), n, 0))
        return 0;
    picolm_moe_combine_kernel<<<(unsigned)((D + 255) / 256), 256, 0, ctx->stream>>>(out_dev, dn, wd, one, n, D, 0);
    return gpu_ok(gpuGetLastError(), "moe part (dev)");
}

/* ================================================================
 * GLM-5 routed experts of a prefill chunk on the GPU
 * ================================================================
 *
 * glm5_moe_ffn_batch_ep() routes and gathers the chunk's (token, slot) rows
 * sorted by expert: expert e owns rows [cursor[e], cursor[e] + count[e]) of
 * xg. This uploads the layer's three expert tensors (weights stay in host RAM
 * between chunks: it streams them, about 4 GB per layer at GLM-5.3-Flash Q4)
 * and the rows, runs gate/up, the clamped SwiGLU and down per expert on views
 * into the uploaded tensors, and returns the down rows in the same order, so
 * the CPU reduce and shared expert run unchanged. Only types whose GPU layout
 * is a plain copy of the GGUF one; returns 0 (CPU path) otherwise. */
extern "C" int
picolm_gpu_moe_experts(int device, int NE, const int *count, const int *cursor, int pairs,
                       int D, int FF, const float *xg,
                       const void *gate_w, const void *up_w, const void *down_w,
                       int qt_gate, int qt_up, int qt_down,
                       size_t gate_stride, size_t down_stride, float clamp_v, float *dwn) {
    if (NE < 1 || pairs < 1 || D < 1 || FF < 1) return 0;
    if (!moe_plain_type(qt_gate) || !moe_plain_type(qt_up) || !moe_plain_type(qt_down)) return 0;
    if (!gguf_block_size((gguf_type_t)qt_gate) && qt_gate > 1) return 0;
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    const size_t wbytes = (size_t)NE * (2 * gate_stride + down_stride);
    const size_t abytes = ((size_t)pairs * (2 * (size_t)D + 2 * (size_t)FF)) * sizeof(float);
    static uint8_t *wbuf[PICOLM_GPU_MAX_DEVICES]; static size_t wcap[PICOLM_GPU_MAX_DEVICES];
    static float *abuf[PICOLM_GPU_MAX_DEVICES]; static size_t acap[PICOLM_GPU_MAX_DEVICES];
    const int di = device < PICOLM_GPU_MAX_DEVICES ? device : 0;
    if (wcap[di] < wbytes) {
        if (wbuf[di]) gpuFree(wbuf[di]);
        wbuf[di] = NULL; wcap[di] = 0;
        if (!gpu_ok(gpuMalloc((void **)&wbuf[di], wbytes), "moe experts weight buffer")) return 0;
        wcap[di] = wbytes;
    }
    if (acap[di] < abytes) {
        if (abuf[di]) gpuFree(abuf[di]);
        abuf[di] = NULL; acap[di] = 0;
        if (!gpu_ok(gpuMalloc((void **)&abuf[di], abytes), "moe experts act buffer")) return 0;
        acap[di] = abytes;
    }
    uint8_t *dg = wbuf[di], *du = dg + (size_t)NE * gate_stride, *dd = du + (size_t)NE * gate_stride;
    float *dxg = abuf[di], *dgu = dxg + (size_t)pairs * D, *dgu2 = dgu + (size_t)pairs * FF,
          *ddwn = dgu2 + (size_t)pairs * FF;
    /* Weights go up on a second stream, one expert at a time, so expert e's
     * GEMMs run while e+1 is in flight, and only experts this chunk routes to.
     * At full PCIe speed when the model mapping is pinned (picolm_gpu_pin_host),
     * ~5 GB/s from pageable mmap'd memory otherwise. */
    static gpuStream_t cs[PICOLM_GPU_MAX_DEVICES];
    static gpuEvent_t cev[PICOLM_GPU_MAX_DEVICES];
    if (!cs[di] && (!gpu_ok(gpuStreamCreateWithFlags(&cs[di], gpuStreamNonBlocking), "moe copy stream") ||
                    !gpu_ok(gpuEventCreateWithFlags(&cev[di], gpuEventDisableTiming), "moe copy event"))) {
        cs[di] = 0; return 0;
    }
    if (!gpu_ok(gpuMemcpyAsync(dxg, xg, (size_t)pairs * D * sizeof(float), gpuMemcpyHostToDevice, ctx->stream), "moe H2D x"))
        return 0;
    picolm_gpu_tensor_t tg, tu, td;
    memset(&tg, 0, sizeof tg); tg.qtype = (gguf_type_t)qt_gate; tg.I = D; tg.O = FF; tg.device = device;
    tg.row_bytes = gate_stride / FF; tg.block_size = gguf_block_size((gguf_type_t)qt_gate);
    tu = tg; tu.qtype = (gguf_type_t)qt_up; tu.block_size = gguf_block_size((gguf_type_t)qt_up);
    memset(&td, 0, sizeof td); td.qtype = (gguf_type_t)qt_down; td.I = FF; td.O = D; td.device = device;
    td.row_bytes = down_stride / D; td.block_size = gguf_block_size((gguf_type_t)qt_down);
    for (int e = 0; e < NE; e++) {
        if (!count[e]) continue;
        const size_t pos = (size_t)cursor[e], n = (size_t)count[e];
        if (!gpu_ok(gpuMemcpyAsync(dg + e * gate_stride, (const uint8_t *)gate_w + e * gate_stride, gate_stride,
                                   gpuMemcpyHostToDevice, cs[di]), "moe H2D gate") ||
            !gpu_ok(gpuMemcpyAsync(du + e * gate_stride, (const uint8_t *)up_w + e * gate_stride, gate_stride,
                                   gpuMemcpyHostToDevice, cs[di]), "moe H2D up") ||
            !gpu_ok(gpuMemcpyAsync(dd + e * down_stride, (const uint8_t *)down_w + e * down_stride, down_stride,
                                   gpuMemcpyHostToDevice, cs[di]), "moe H2D down") ||
            !gpu_ok(gpuEventRecord(cev[di], cs[di]), "moe copy record") ||
            !gpu_ok(gpuStreamWaitEvent(ctx->stream, cev[di], 0), "moe copy wait"))
            return 0;
        tg.weights = dg + (size_t)e * gate_stride;
        tu.weights = du + (size_t)e * gate_stride;
        td.weights = dd + (size_t)e * down_stride;
        if (!picolm_gpu_matmul_dev(&tg, dgu + pos * FF, dxg + pos * D, (int)n, device, 0, 0) ||
            !picolm_gpu_matmul_dev(&tu, dgu2 + pos * FF, dxg + pos * D, (int)n, device, 0, 0)) return 0;
        const size_t m = n * FF;
        unsigned nb = (unsigned)((m + 255) / 256); if (nb > 4096) nb = 4096;
        picolm_glm5_swiglu_kernel<<<nb, 256, 0, ctx->stream>>>(dgu + pos * FF, dgu2 + pos * FF, m, clamp_v);
        if (!gpu_ok(gpuGetLastError(), "moe swiglu")) return 0;
        if (!picolm_gpu_matmul_dev(&td, ddwn + pos * D, dgu + pos * FF, (int)n, device, 0, 0)) return 0;
    }
    if (!gpu_ok(gpuStreamSynchronize(ctx->stream), "moe sync")) return 0;
    return gpu_ok(gpuMemcpy(dwn, ddwn, (size_t)pairs * D * sizeof(float), gpuMemcpyDeviceToHost), "moe D2H");
}

/* G independent decode products back to back: t holds G*Og rows of I (a 3-D
 * per-head weight such as GLM-5's attn_k_b uploaded whole), group g multiplies
 * rows [g*Og, (g+1)*Og) by x[g*I..] into y[g*Og..]. Q8_0 is one quantise and
 * one grouped GEMV launch; other plain-layout types run per group on views.
 * Device pointers, no sync. 0 if the type is not a plain copy. */
/* S tokens of the same: token rows of x every x_stride floats (group g at
 * g*I within the row), of y every y_stride (group g at g*Og). */
extern "C" int
picolm_gpu_matmul_dev_grouped_s(picolm_gpu_tensor_t *t, float *y_dev, const float *x_dev, int G, int S,
                                int x_stride, int y_stride, int device) {
    if (!t || G < 1 || S < 1 || t->O % G || !moe_plain_type((int)t->qtype)) return 0;
    const int I = t->I, Og = t->O / G;
    picolm_gpu_tensor_t v = *t;
    v.O = Og;
    for (int g = 0; g < G; g++) {
        v.weights = (uint8_t *)t->weights + (size_t)g * Og * t->row_bytes;
        if (!picolm_gpu_matmul_dev(&v, y_dev + (size_t)g * Og, x_dev + (size_t)g * I, S, device,
                                   y_stride, x_stride)) return 0;
    }
    return 1;
}

extern "C" int
picolm_gpu_matmul_dev_grouped(picolm_gpu_tensor_t *t, float *y_dev, const float *x_dev, int G, int device) {
    if (!t || G < 1 || t->O % G || !moe_plain_type((int)t->qtype)) return 0;
    const int I = t->I, Og = t->O / G;
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    if (t->qtype == GGUF_TYPE_Q8_0 && I % 32 == 0 && !picolm_gpu_force_f32() && !picolm_gpu_no_gemv()) {
        const int nb = G * I / 32;
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, (size_t)G * I) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, (size_t)nb * sizeof(float))) return 0;
        picolm_quantize_q8_0<<<dim3((unsigned)nb, 1), 32, 32 * sizeof(float), ctx->stream>>>(
            ctx->q8_xq, ctx->q8_xd, x_dev, G * I, 1);
        if (!gpu_ok(gpuGetLastError(), "grouped q8 quantize")) return 0;
        picolm_q8_0_gemv<<<dim3((unsigned)Og, (unsigned)G), 32 * GEMV_WARPS, 0, ctx->stream>>>(
            y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, I, Og, (int)t->row_bytes, Og);
        return gpu_ok(gpuGetLastError(), "grouped q8 gemv");
    }
    /* K-quants (MLA k_b/v_b in a Q4_K_M): one Q8_K quantise of all G inputs
     * (I is a multiple of 256, so the superblocks fall per group) and one
     * GEMV launch over all heads, instead of 2 * G launches. */
    const int kq = t->qtype == GGUF_TYPE_Q4_K ? 4 : t->qtype == GGUF_TYPE_Q5_K ? 5 :
                   t->qtype == GGUF_TYPE_Q6_K ? 6 : (int)t->qtype == 10 ? 2 : (int)t->qtype == 11 ? 3 : 0;
    static int kq_off = -1;
    if (kq_off < 0) kq_off = getenv("PICOLM_GPU_NO_KQ_GROUP") ? 1 : 0;   /* A/B: per-head loop */
    if (kq && !kq_off && I % 256 == 0 && !picolm_gpu_no_gemv()) {
        const int n_super = G * I / 256;
        const size_t bsums_bytes = (size_t)n_super * 16 * sizeof(int16_t);
        if (!reserve_i8(&ctx->q8_xq, &ctx->q8_xq_cap, (size_t)n_super * 256) ||
            !reserve(&ctx->q8_xd, &ctx->q8_xd_cap, (size_t)n_super * sizeof(float))) return 0;
        if (ctx->q8_k_bsums_cap < bsums_bytes) {
            if (ctx->q8_k_bsums) gpuFree(ctx->q8_k_bsums);
            if (!gpu_ok(gpuMalloc(&ctx->q8_k_bsums, bsums_bytes), "q8_k bsums alloc")) {
                ctx->q8_k_bsums = NULL; ctx->q8_k_bsums_cap = 0; return 0;
            }
            ctx->q8_k_bsums_cap = bsums_bytes;
        }
        picolm_quantize_q8_K<<<dim3((unsigned)n_super, 1), 256, 0, ctx->stream>>>(
            ctx->q8_xd, ctx->q8_xq, ctx->q8_k_bsums, x_dev, G * I, 1, 0);
        if (!gpu_ok(gpuGetLastError(), "grouped q8_K quantize")) return 0;
        const dim3 grid((unsigned)Og, (unsigned)G);
        const int rb = (int)t->row_bytes;
        int16_t *bs = (int16_t *)ctx->q8_k_bsums;
        switch (kq) {
        case 2: picolm_q2_K_gemv<<<grid, 32 * GEMV_WARPS, 0, ctx->stream>>>(y_dev, ctx->q8_xq, ctx->q8_xd, bs, t->weights, I, Og, rb, Og); break;
        case 3: picolm_q3_K_gemv<<<grid, 32 * GEMV_WARPS, 0, ctx->stream>>>(y_dev, ctx->q8_xq, ctx->q8_xd, bs, t->weights, I, Og, rb, Og); break;
        default: picolm_kquant_gemv_w_launch_g(kq, ctx->stream, y_dev, ctx->q8_xq, ctx->q8_xd, t->weights, I, Og, rb, G); break;
        }
        return gpu_ok(gpuGetLastError(), "grouped K-quant gemv");
    }
    picolm_gpu_tensor_t v = *t;
    v.O = Og;
    for (int g = 0; g < G; g++) {
        v.weights = (uint8_t *)t->weights + (size_t)g * Og * t->row_bytes;
        if (!picolm_gpu_matmul_dev(&v, y_dev + (size_t)g * Og, x_dev + (size_t)g * I, 1, device, 0, 0)) return 0;
    }
    return 1;
}
