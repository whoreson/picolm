#define _POSIX_C_SOURCE 199309L
// backend_vulkan.c
//
// Vulkan compute backend for PicoLM. Implements the backend_gpu.h C ABI using
// the Vulkan loader library (no SDK needed at runtime; just the driver-shipped
// vulkan-1.dll / libvulkan.so).
//
// Build:  make vulkan
//   Requires: vulkan loader headers, glslc (shaderc) for shader compilation.
//   Link:     -lvulkan
//
// The matmul kernels are hand-written GLSL compute shaders (compiled to SPIR-V
// with glslc). The device-side dequant matches PicoLM's CPU reference in quant.c.
//
// Memory: HOST_VISIBLE|HOST_COHERENT mapped buffers. On discrete GPUs all data
// crosses PCIe. On APUs with unified memory this can be zero-copy.
//
// Supported quants (Phase 1): F32, F16, Q4_0, Q8_0.
// All other backend_gpu.h functions return 0 (fall back to CPU).

#include "backend_gpu.h"  // includes quant.h (gguf_type_t enum); extern "C" ABI

#include <vulkan/vulkan.h>

#include <stdlib.h>
#include <string.h>
#include <stdio.h>
#include <time.h>
#include <math.h>

#ifdef _WIN32
#include <windows.h>
static double _vk_now(void) {
    static double freq = 0;
    if (!freq) {
        LARGE_INTEGER f; QueryPerformanceFrequency(&f); freq = (double)f.QuadPart;
    }
    LARGE_INTEGER t; QueryPerformanceCounter(&t);
    return (double)t.QuadPart / freq * 1000.0;
}
#define vk_now() _vk_now()
#else
static double vk_now(void) {
    struct timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1000.0 + t.tv_nsec / 1e6;
}
#endif

#define VKCHECK(x, what) do { VkResult _r = (x); if (_r != VK_SUCCESS) { \
    fprintf(stderr, "[VK] %s:%d %s failed: %s (%d)\n", __FILE__, __LINE__, what, vk_result_str(_r), (int)_r); \
    return 0; } } while (0)

// Forward decls for shutdown cleanup
static VkBuffer unwrap_buf_offset(const void *p, VkDeviceSize *out_off);
static void free_dev_buf(void *p);
static uint16_t f32tof16_cpu(float v);

// ---------------------------------------------------------------------------
// Global state
// ---------------------------------------------------------------------------

typedef struct {
    VkBuffer buf; VkDeviceMemory mem; void *ptr; size_t cap;
} Scratch;

struct picolm_gpu_tensor {
    VkBuffer wbuf; VkDeviceMemory wmem;
    gguf_type_t qtype;
    int I, O, device;
    size_t row_bytes;   // bytes per weight row on CPU side
    size_t row_words;   // uint32 words per weight row on GPU side (padded)
    size_t wbytes;      // total GPU weight buffer size
    int stream_view;    // 1 = non-owning view into a stream slot (see picolm_gpu_stream_*)
};

typedef struct VkWArena {
    VkDeviceMemory mem; uint8_t *base;
    size_t cap, off;
    struct VkWArena *next;
} VkWArena;

#define VK_WARENA_BLOCK ((size_t)256 << 20)

// Human-readable Vulkan result string
static const char *vk_result_str(VkResult r) {
    switch ((int)r) {
        case VK_SUCCESS: return "VK_SUCCESS";
        case VK_NOT_READY: return "VK_NOT_READY";
        case VK_TIMEOUT: return "VK_TIMEOUT";
        case VK_EVENT_SET: return "VK_EVENT_SET";
        case VK_EVENT_RESET: return "VK_EVENT_RESET";
        case VK_INCOMPLETE: return "VK_INCOMPLETE";
        case VK_ERROR_OUT_OF_HOST_MEMORY: return "VK_ERROR_OUT_OF_HOST_MEMORY";
        case VK_ERROR_OUT_OF_DEVICE_MEMORY: return "VK_ERROR_OUT_OF_DEVICE_MEMORY";
        case VK_ERROR_INITIALIZATION_FAILED: return "VK_ERROR_INITIALIZATION_FAILED";
        case VK_ERROR_DEVICE_LOST: return "VK_ERROR_DEVICE_LOST";
        case VK_ERROR_MEMORY_MAP_FAILED: return "VK_ERROR_MEMORY_MAP_FAILED";
        case VK_ERROR_LAYER_NOT_PRESENT: return "VK_ERROR_LAYER_NOT_PRESENT";
        case VK_ERROR_EXTENSION_NOT_PRESENT: return "VK_ERROR_EXTENSION_NOT_PRESENT";
        case VK_ERROR_FEATURE_NOT_PRESENT: return "VK_ERROR_FEATURE_NOT_PRESENT";
        case VK_ERROR_INCOMPATIBLE_DRIVER: return "VK_ERROR_INCOMPATIBLE_DRIVER";
        case VK_ERROR_TOO_MANY_OBJECTS: return "VK_ERROR_TOO_MANY_OBJECTS";
        case VK_ERROR_FORMAT_NOT_SUPPORTED: return "VK_ERROR_FORMAT_NOT_SUPPORTED";
        case VK_ERROR_FRAGMENTED_POOL: return "VK_ERROR_FRAGMENTED_POOL";
        case VK_ERROR_OUT_OF_POOL_MEMORY: return "VK_ERROR_OUT_OF_POOL_MEMORY";
        case VK_ERROR_SURFACE_LOST_KHR: return "VK_ERROR_SURFACE_LOST_KHR";
        case VK_ERROR_NATIVE_WINDOW_IN_USE_KHR: return "VK_ERROR_NATIVE_WINDOW_IN_USE_KHR";
        case VK_SUBOPTIMAL_KHR: return "VK_SUBOPTIMAL_KHR";
        case VK_ERROR_OUT_OF_DATE_KHR: return "VK_ERROR_OUT_OF_DATE_KHR";
        case VK_ERROR_INCOMPATIBLE_DISPLAY_KHR: return "VK_ERROR_INCOMPATIBLE_DISPLAY_KHR";
        case VK_ERROR_VALIDATION_FAILED_EXT: return "VK_ERROR_VALIDATION_FAILED_EXT";
        case VK_ERROR_INVALID_SHADER_NV: return "VK_ERROR_INVALID_SHADER_NV";
        default: return "(unknown)";
    }
}

static struct {
    int ready;
    int devices[PICOLM_GPU_MAX_DEVICES];
    int device_count;

    VkInstance inst;
    VkPhysicalDevice phys;
    VkDevice dev;
    VkQueue queue;
    uint32_t qfam;
    uint32_t memtype;
    uint32_t memtype_cached;
    uint32_t memtype_local;    // DEVICE_LOCAL memory type for pipeline buffers
    uint32_t memtype_staging;  // HOST_VISIBLE for H2D staging

    // Unified pipeline layout (shared by ALL shaders to fix RADV push constant bug)
    VkDescriptorSetLayout dsl_unified;
    VkPipelineLayout plyt_unified;

    // Matmul pipeline
    VkPipeline pipe;
    VkShaderModule shader;
    VkDescriptorPool dpool;
    VkDescriptorSet dset[256];

    // Per-ring descriptor set indices (independent counters per ring to avoid
    // cross-ring wrap-around within large batches). Each ring has 256 sets,
    // so the counter wraps at 256. With independent counters, each ring
    // independently cycles through its 256 sets without interference.
    uint32_t dset_idx;           // legacy/shared (matmul ring via wr_desc_ring)
    uint32_t dset_idx_quantize;  // quantize ring
    uint32_t dset_idx_q8q8;      // q8q8 ring
    uint32_t dset_idx_nrm;       // rmsnorm ring
    uint32_t dset_idx_elem;      // elementwise ring
    uint32_t dset_idx_kv;        // kv_store ring

    // Dynamically loaded extension function pointers
    PFN_vkCmdPushDescriptorSetKHR vkCmdPushDescriptorSetKHR_fn;
    int push_desc_supported;     // 0 when VK_KHR_push_descriptor unavailable

    // RMSNorm pipeline
    VkShaderModule shader_nrm;
    VkPipeline pipe_nrm;
    VkDescriptorPool dpool_nrm;
    VkDescriptorSet dset_nrm;
    VkDescriptorPool dpool_nrm_ring;
    VkDescriptorSet dset_nrm_ring[256];  // ring buffer for batched prefill

    // LayerNorm pipeline (mean + bias)
    VkShaderModule shader_ln;
    VkPipeline pipe_ln;
    // Push constant staging buffer (legacy, not used with unified layout)
    VkBuffer buf_pc_nrm;
    VkDeviceMemory mem_pc_nrm;

    // Elementwise pipeline (residual_add, silu_mul, rope, f16pack)
    VkShaderModule shader_elem;
    VkPipeline pipe_elem;
    VkDescriptorPool dpool_elem;
    VkDescriptorSet dset_elem;
    VkDescriptorPool dpool_elem_ring;
    VkDescriptorSet dset_elem_ring[256];  // ring buffer for batched prefill

    // Attention decode pipeline
    VkShaderModule shader_attn_dec;
    VkPipeline pipe_attn_dec;
    VkDescriptorPool dpool_attn_dec;
    VkDescriptorSet dset_attn_dec;

    // Attention prefill pipeline
    VkShaderModule shader_attn_prefill;
    VkPipeline pipe_attn_prefill;
    VkDescriptorPool dpool_attn_prefill;
    VkDescriptorSet dset_attn_prefill;

    // F16 KV-cache attention (reads uint16 from KV cache, not F32 pipe buffers)
    VkShaderModule shader_attn_f16;
    VkPipeline pipe_attn_f16;
    VkDescriptorPool dpool_attn_f16;
    VkDescriptorSet dset_attn_f16;

    // Q8_0 quantize pipeline (F32->Q8_0 on device)
    VkShaderModule shader_quantize;
    VkPipeline pipe_quantize;
    VkDescriptorPool dpool_quantize;
    VkDescriptorSet dset_quantize;
    VkDescriptorSet dset_quantize_ring[256];

    // Q8_0 x Q8_0 matmul pipeline (pre-quantized activations)
    VkShaderModule shader_q8q8, shader_q2k, shader_iq4nl, shader_q3k, shader_q6k, shader_q4k;
    VkPipeline pipe_q8q8, pipe_q2k, pipe_iq4nl, pipe_q3k, pipe_q6k, pipe_q4k;
    VkDescriptorPool dpool_q2k, dpool_iq4nl, dpool_q3k, dpool_q6k, dpool_q4k;
    VkDescriptorSet dset_q2k_ring[256], dset_iq4nl_ring[256], dset_q3k_ring[256], dset_q6k_ring[256], dset_q4k_ring[256];
    VkDescriptorPool dpool_q8q8;
    VkDescriptorSet dset_q8q8;
    VkDescriptorSet dset_q8q8_ring[256];

    // Batch descriptor pool for push_desc ring-buffer fallback (no push descriptors)
    VkDescriptorPool dpool_batch;
    VkDescriptorSet dset_batch_ring[2048];
    uint32_t dset_batch_idx;

    // F16 pack: shares elementwise resources (shader, pipeline, dpool, dset)
    VkShaderModule shader_f16pack;
    VkPipeline pipe_f16pack;
    VkDescriptorPool dpool_f16pack;
    VkDescriptorSet dset_f16pack;

    // KV cache store (device-side F32->F16 pack)
    VkShaderModule shader_kv_store;
    VkPipeline pipe_kv_store;
    VkDescriptorPool dpool_kv_store;
    VkDescriptorSet dset_kv_store_ring[256];

    // Fused QKV pipeline (8 bindings, separate DSL)
    VkDescriptorSetLayout dsl_qkv;
    VkPipelineLayout plyt_qkv;
    VkShaderModule shader_qkv;
    VkPipeline pipe_qkv;
    VkDescriptorPool dpool_qkv;
    VkDescriptorSet dset_qkv;

    // Fused GU pipeline (6 bindings, separate DSL)
    VkDescriptorSetLayout dsl_gu;
    VkPipelineLayout plyt_gu;
    VkShaderModule shader_gu;
    VkPipeline pipe_gu;
    VkDescriptorPool dpool_gu;
    VkDescriptorSet dset_gu;

    VkCommandPool cpool;
    VkCommandBuffer cmd;       // Phase 1: single-command sync
    VkCommandBuffer cmd_nrm;   // RMSNorm host-facing

    // Phase 2: device-native pipeline command buffers
    VkCommandBuffer cmd_dev;   // Accumulates device-native work
    VkCommandBuffer cmd_xfer;  // Transfer commands (staging H2D)
    VkCommandPool cpool_xfer;  // Separate pool for transfer CBs (KAVERI WA)
    VkFence fence;             // Phase 1 sync fence
    VkFence fence_dev;         // Phase 2 sync fence (for picolm_gpu_sync)
    VkFence fence_xfer;        // Transfer fence

    Scratch x_buf, y_buf;      // Phase 1 scratch (HOST_VISIBLE)

    // Phase 2: device-local pipeline buffers
    int pipe_ready;
    VkBuffer pipe_x, pipe_xb, pipe_q, pipe_k, pipe_v,
             pipe_attn_out, pipe_ffn_norm, pipe_gate, pipe_up;
    VkDeviceMemory pipe_x_m, pipe_xb_m, pipe_q_m, pipe_k_m, pipe_v_m,
                   pipe_attn_out_m, pipe_ffn_norm_m, pipe_gate_m, pipe_up_m;
    size_t pipe_dim, pipe_q_dim, pipe_kv_dim, pipe_ffn_hidden;
    /* Cached vk_dev_buf_t* wrappers for pipe accessors (avoids realloc + list growth) */
    void *pipe_x_d, *pipe_xb_d, *pipe_q_d, *pipe_k_d, *pipe_v_d,
          *pipe_attn_out_d, *pipe_ffn_norm_d, *pipe_gate_d, *pipe_up_d;

    // Phase 2: batch pipeline buffers (prefill)
    int pipe_b_ready;
    VkBuffer pipe_x_b, pipe_xb_b, pipe_q_b, pipe_k_b, pipe_v_b,
             pipe_attn_out_b, pipe_ffn_norm_b, pipe_gate_b, pipe_up_b;
    VkDeviceMemory pipe_x_b_m, pipe_xb_b_m, pipe_q_b_m, pipe_k_b_m, pipe_v_b_m,
                   pipe_attn_out_b_m, pipe_ffn_norm_b_m, pipe_gate_b_m, pipe_up_b_m;
    VkBuffer pipe_logits_buf; VkDeviceMemory pipe_logits_m;
    void *pipe_logits_mapped;  /* mapped pointer for CPU readback */
    size_t pipe_b_max_seq_len, pipe_b_xb_stride;
    /* Cached wrappers for batch pipes */
    void *pipe_x_b_d, *pipe_xb_b_d, *pipe_q_b_d, *pipe_k_b_d, *pipe_v_b_d,
          *pipe_attn_out_b_d, *pipe_ffn_norm_b_d, *pipe_gate_b_d, *pipe_up_b_d, *pipe_logits_d;

    // Phase 2: KV cache on device
    VkBuffer kv_k_buf, kv_v_buf;
    VkDeviceMemory kv_k_mem, kv_v_mem;
    size_t kv_k_bytes, kv_v_bytes;
    void *kv_k_d, *kv_v_d;  /* cached wrappers */
    void *kv_k_mapped, *kv_v_mapped;  /* CPU-mapped for readback */
    // Mapped pipe buffers (for direct CPU readback on llvmpipe/RADV)
    void *pipe_k_b_mapped, *pipe_v_b_mapped, *pipe_x_b_mapped;
    // KV staging buffer (device-local, for KAVERI shader read workaround)
    VkBuffer kv_staging_buf;
    VkDeviceMemory kv_staging_mem;
    size_t kv_staging_cap;

    // Phase 2: staging buffer for H2D transfers
    VkBuffer staging_buf;
    VkDeviceMemory staging_mem;
    void *staging_ptr;
    size_t staging_cap;

    // Phase 2: quantize scratch buffers (for matmul_dev Q8 path)
    VkBuffer q8_xq_buf, q8_xd_buf;
    VkDeviceMemory q8_xq_mem, q8_xd_mem;
    size_t q8_xq_cap, q8_xd_cap;
    /* Cached wrappers for q8 scratch */
    void *q8_xq_d, *q8_xd_d;

    // Command caching for matmul
    picolm_gpu_tensor_t *bound_tensor;
    int bound_S, bound_I, bound_O;
    VkBuffer bound_xbuf, bound_ybuf;
    int cmd_ready;

    // Command caching for rmsnorm
    int nrm_cmd_ready;
    int nrm_bound_S, nrm_bound_D;

    VkWArena *warena;
    size_t used_bytes;

    int in_batch;   // Phase 1 refactor: non-zero when recording into a single cmd buffer

    // Timestamp profiling support
    int ts_supported;
    VkQueryPool ts_query;
    uint64_t ts_period;  // nanoseconds per timestamp tick
    int ts_write_idx;
    #define PICOLM_VK_TS_SLOTS 128

    char device_name[256];
    VkPhysicalDeviceMemoryProperties mem_props;
    VkPhysicalDeviceProperties dev_props;
    int subgroup_size;
    int gcn1;  // GCN1 detected (KAVERI/HAINAN/KALINDI)
    VkPipeline bound_pipe;
} G;

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

static long g_vk_spin_us = -1;
static int _g_dispatch_cnt = 0, _g_barrier_cnt = 0;
// PICOLM_DISPATCH: print first 100 dispatches, then every 100th
static int _g_dispatch_logged = 0;

/* GPU dispatch print: like CUDA/HIP gpu_dispatch_print, prints kernel name
 * on first use. Only when PICOLM_DISPATCH is set; otherwise silent. */
static void gpu_dispatch_print(const char *name) {
    const char *d = getenv("PICOLM_DISPATCH");
    if (!d || d[0] == '0') return;
    static char seen[64][64] = {0};
    static int filled = 0, full = 0;
    if (full) return;
    for (int i = 0; i < filled; i++) {
        if (strcmp(seen[i], name) == 0) return;
    }
    snprintf(seen[filled], 64, "%s", name);
    fprintf(stderr, "[VK] kernel: %s\n", name);
    if (++filled == 64) full = 1;
}

static VkResult vk_fence_wait(VkDevice dev, VkFence f) {
    if (g_vk_spin_us < 0) {
        const char *e = getenv("PICOLM_VK_SPIN_US");
        g_vk_spin_us = e ? atol(e) : 300;
        if (g_vk_spin_us < 0) g_vk_spin_us = 0;
    }
    if (g_vk_spin_us > 0) {
        double t0 = vk_now();
        do {
            VkResult r = vkGetFenceStatus(dev, f);
            if (r != VK_NOT_READY) return r;
        } while ((vk_now() - t0) * 1000.0 < (double)g_vk_spin_us);
    }
    // 20s timeout. llvmpipe can be extremely slow for large dispatches.
    // TODO: Make timeout adaptive or per-backend. A slow weight upload
    // can cause fence timeouts here, which currently disables GPU entirely.
    return vkWaitForFences(dev, 1, &f, VK_TRUE, 20000000000ULL);
}

static VkResult vk_fence_wait_timeout(VkDevice dev, VkFence f, uint64_t timeout_ns) {
    if (g_vk_spin_us > 0) {
        double t0 = vk_now();
        do {
            VkResult r = vkGetFenceStatus(dev, f);
            if (r != VK_NOT_READY) return r;
        } while ((vk_now() - t0) * 1000.0 < (double)g_vk_spin_us);
    }
    VkResult r = vkWaitForFences(dev, 1, &f, VK_TRUE, timeout_ns);
    if (r != VK_SUCCESS && r != VK_TIMEOUT) { fprintf(stderr, "[VK] fence error %d\n", (int)r); }
    return r;
}

static int pick_memtype(VkPhysicalDevice phys) {
    VkPhysicalDeviceMemoryProperties m;
    vkGetPhysicalDeviceMemoryProperties(phys, &m);
    int best = -1;
    for (uint32_t i = 0; i < m.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = m.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT)) {
            if (f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) return (int)i;
            if (best < 0) best = (int)i;
        }
    }
    return best;
}

static int pick_memtype_cached(VkPhysicalDevice phys) {
    VkPhysicalDeviceMemoryProperties m;
    vkGetPhysicalDeviceMemoryProperties(phys, &m);
    for (uint32_t i = 0; i < m.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = m.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            (f & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT) &&
            (f & VK_MEMORY_PROPERTY_HOST_CACHED_BIT)) return (int)i;
    }
    return pick_memtype(phys);
}

static int pick_memtype_local(VkPhysicalDevice phys) {
    VkPhysicalDeviceMemoryProperties m;
    vkGetPhysicalDeviceMemoryProperties(phys, &m);
    // Find the largest device-local heap index
    uint32_t best_heap = (uint32_t)-1;
    size_t best_heap_size = 0;
    for (uint32_t i = 0; i < m.memoryHeapCount; i++) {
        if (m.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT) {
            if (m.memoryHeaps[i].size > best_heap_size) {
                best_heap_size = m.memoryHeaps[i].size;
                best_heap = i;
            }
        }
    }
    if (best_heap == (uint32_t)-1) return -1;
    // Prefer DEVICE_LOCAL + HOST_VISIBLE types (for direct CPU readback)
    for (uint32_t i = 0; i < m.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = m.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
            (f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) &&
            m.memoryTypes[i].heapIndex == best_heap) {
            return (int)i;
        }
    }
    // Pick the first DEVICE_LOCAL memory type backed by the largest heap
    for (uint32_t i = 0; i < m.memoryTypeCount; i++) {
        VkMemoryPropertyFlags f = m.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) &&
            m.memoryTypes[i].heapIndex == best_heap) {
            return (int)i;
        }
    }
    // Fallback: any device-local type
    for (uint32_t i = 0; i < m.memoryTypeCount; i++) {
        if (m.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)
            return (int)i;
    }
    return -1;
}

static int alloc_device_local(size_t bytes, VkBuffer *buf, VkDeviceMemory *mem) {
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    VKCHECK(vkCreateBuffer(G.dev, &bi, NULL, buf), "vkCreateBuffer(dev)");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(G.dev, *buf, &req);
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = G.memtype_local};
    VkResult r = vkAllocateMemory(G.dev, &ai, NULL, mem);
    if (r != VK_SUCCESS) {
        // Fallback: try any other DEVICE_LOCAL memory type
        for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
            if (!(req.memoryTypeBits & (1u << i))) continue;
            if (G.mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) {
                ai.memoryTypeIndex = i;
                if ((r = vkAllocateMemory(G.dev, &ai, NULL, mem)) == VK_SUCCESS) break;
            }
        }
    }
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[VK] alloc_device_local FAILED: bytes=%zu req.size=%zu error=%d\n",
                bytes, (size_t)req.size, (int)r);
        vkDestroyBuffer(G.dev, *buf, NULL); *buf = VK_NULL_HANDLE;
        return 0;
    }
    VKCHECK(vkBindBufferMemory(G.dev, *buf, *mem, 0), "vkBindBufferMemory(dev)");
    return 1;
}

static int alloc_hostvis_mt(size_t bytes, VkBuffer *buf, VkDeviceMemory *mem,
                            void **ptr, uint32_t memtype) {
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    VKCHECK(vkCreateBuffer(G.dev, &bi, NULL, buf), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(G.dev, *buf, &req);
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = memtype};
    VkDeviceMemory hv_mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(G.dev, &ai, NULL, &hv_mem) != VK_SUCCESS) {
        for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
            if (!(req.memoryTypeBits & (1u << i))) continue;
            if (G.mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
                ai.memoryTypeIndex = i;
                if (vkAllocateMemory(G.dev, &ai, NULL, &hv_mem) == VK_SUCCESS) break;
            }
        }
    }
    if (!hv_mem) { vkDestroyBuffer(G.dev, *buf, NULL); *buf = VK_NULL_HANDLE; return 0; }
    *mem = hv_mem;
    VKCHECK(vkBindBufferMemory(G.dev, *buf, *mem, 0), "vkBindBufferMemory");
    if (ptr) {
        VKCHECK(vkMapMemory(G.dev, *mem, 0, bytes, 0, ptr), "vkMapMemory");
            }
    return 1;
}

static int alloc_hostvis_mt2(size_t bytes, VkBuffer *buf, VkDeviceMemory *mem,
                            void **ptr, uint32_t memtype, VkBufferUsageFlags usage) {
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes, .usage = usage,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    VKCHECK(vkCreateBuffer(G.dev, &bi, NULL, buf), "vkCreateBuffer(hv2)");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(G.dev, *buf, &req);
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = memtype};
    VkDeviceMemory hv2_mem = VK_NULL_HANDLE;
    if (vkAllocateMemory(G.dev, &ai, NULL, &hv2_mem) != VK_SUCCESS) {
        for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
            if (!(req.memoryTypeBits & (1u << i))) continue;
            if (G.mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT) {
                ai.memoryTypeIndex = i;
                if (vkAllocateMemory(G.dev, &ai, NULL, &hv2_mem) == VK_SUCCESS) break;
            }
        }
    }
    if (!hv2_mem) { vkDestroyBuffer(G.dev, *buf, NULL); *buf = VK_NULL_HANDLE; return 0; }
    *mem = hv2_mem;
    VKCHECK(vkBindBufferMemory(G.dev, *buf, *mem, 0), "vkBindBufferMemory(hv2)");
    if (ptr) {
        VKCHECK(vkMapMemory(G.dev, *mem, 0, bytes, 0, ptr), "vkMapMemory(hv2)");
            }
    return 1;
}

static int alloc_hostvis(size_t bytes, VkBuffer *buf, VkDeviceMemory *mem, void **ptr) {
    return alloc_hostvis_mt(bytes, buf, mem, ptr, G.memtype);
}

static int scratch_reserve_mt(Scratch *s, size_t bytes, uint32_t memtype) {
    if (s->cap >= bytes) return 1;
    if (s->buf) {
        if (s->ptr) vkUnmapMemory(G.dev, s->mem);
        vkDestroyBuffer(G.dev, s->buf, NULL);
        vkFreeMemory(G.dev, s->mem, NULL);
    }
    s->buf = VK_NULL_HANDLE; s->cap = 0; s->ptr = NULL;
    if (!alloc_hostvis_mt(bytes, &s->buf, &s->mem, &s->ptr, memtype)) return 0;
    s->cap = bytes;
    return 1;
}

static int scratch_reserve(Scratch *s, size_t bytes) {
    return scratch_reserve_mt(s, bytes, G.memtype);
}

// ---------------------------------------------------------------------------
// GGUF row size helpers
// ---------------------------------------------------------------------------

static size_t gguf_row_bytes(gguf_type_t q, int I) {
    switch (q) {
        case GGUF_TYPE_F32:    return (size_t)I * 4;
        case GGUF_TYPE_F16:    return (size_t)I * 2;
        case GGUF_TYPE_Q8_0:   return (size_t)((I + 31) / 32) * 34;
        case GGUF_TYPE_Q4_0:   return (size_t)((I + 31) / 32) * 18;
        case GGUF_TYPE_Q5_0:   return (size_t)((I + 31) / 32) * 22;
        case GGUF_TYPE_Q5_1:   return (size_t)((I + 31) / 32) * 24;
        case GGUF_TYPE_IQ4_NL: return (size_t)((I + 31) / 32) * 18;
        case GGUF_TYPE_Q1_0:   return (size_t)((I + 127) / 128) * 18;
        case GGUF_TYPE_Q2_0:   return (size_t)((I + 127) / 128) * 34;
        case GGUF_TYPE_Q4_K:   return (size_t)((I + 255) / 256) * 144;
        case GGUF_TYPE_Q5_K:   return (size_t)((I + 255) / 256) * 176;
        case GGUF_TYPE_Q6_K:   return (size_t)((I + 255) / 256) * 210;
        case GGUF_TYPE_Q6_0:   return (size_t)((I + 31) / 32) * 26;
        case GGUF_TYPE_Q2_K:   return (size_t)((I + 255) / 256) * 84;
        case GGUF_TYPE_Q3_K:   return (size_t)((I + 255) / 256) * 110;
        case GGUF_TYPE_BF16:   return (size_t)I * 2;
        case GGUF_TYPE_Q4_0_4_4: return (size_t)((I + 31) / 32) * 18;
        case GGUF_TYPE_Q4_0_4_8: return (size_t)((I + 31) / 32) * 18;
        /* IQ K-style (256-val blocks) */
        case GGUF_TYPE_IQ2_K:  return (size_t)((I + 255) / 256) * 76;
        case GGUF_TYPE_IQ3_K:  return (size_t)((I + 255) / 256) * 110;
        case GGUF_TYPE_IQ4_K:  return (size_t)((I + 255) / 256) * 144;
        case GGUF_TYPE_IQ6_K:  return (size_t)((I + 255) / 256) * 212;
        /* IQ K-style XS/XXS/S (256-val blocks) */
        case GGUF_TYPE_IQ4_XS:  return (size_t)((I + 255) / 256) * 136;
        case GGUF_TYPE_IQ3_XXS: return (size_t)((I + 255) / 256) * 98;
        case GGUF_TYPE_IQ2_XXS: return (size_t)((I + 255) / 256) * 66;
        case GGUF_TYPE_IQ2_XS:  return (size_t)((I + 255) / 256) * 74;
        case GGUF_TYPE_IQ1_S:   return (size_t)((I + 255) / 256) * 50;
        case GGUF_TYPE_IQ3_S:   return (size_t)((I + 255) / 256) * 110;
        case GGUF_TYPE_IQ2_S:   return (size_t)((I + 255) / 256) * 82;
        case GGUF_TYPE_IQ1_M:   return (size_t)((I + 255) / 256) * 56;
        default: return 0;
    }
}

// ---------------------------------------------------------------------------
// Weight arena suballocator
// ---------------------------------------------------------------------------

static int arena_suballoc(size_t bytes, VkBuffer *buf, void **ptr) {
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    VKCHECK(vkCreateBuffer(G.dev, &bi, NULL, buf), "vkCreateBuffer");
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(G.dev, *buf, &req);

    // Try primary memory type (DEVICE_LOCAL|HOST_VISIBLE, heap=1) first.
    // If allocation fails (heap exhausted), fall back to HOST_VISIBLE heap=0.
    // Priority: DEVICE_LOCAL-only -> unified (DEVICE_LOCAL|HOST_VISIBLE) -> HOST_VISIBLE-only
    // On KAVERI RADV, unified memory (memtype 3) has a coherency bug where
    // CPU mapped writes are not visible to GPU through buffer bindings.
    // Try DEVICE_LOCAL-only first (memtype 0 on KAVERI).
    uint32_t mt_primary = G.memtype; // unified (memtype 3)
    uint32_t mt_local = (uint32_t)-1; // find DEVICE_LOCAL-only
    for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
        uint32_t f = G.mem_props.memoryTypes[i].propertyFlags;
        if ((f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT) && !(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) {
            mt_local = i;
            break;
        }
    }
    VkDeviceMemory mem = VK_NULL_HANDLE;
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size};
    // Try primary (unified) first for small allocations (fast path)
    ai.memoryTypeIndex = mt_primary;
    if (vkAllocateMemory(G.dev, &ai, NULL, &mem) != VK_SUCCESS) {
        // Fallback: try DEVICE_LOCAL-only, then HOST_VISIBLE-only
        if (mt_local != (uint32_t)-1) {
            ai.memoryTypeIndex = mt_local;
            if (vkAllocateMemory(G.dev, &ai, NULL, &mem) != VK_SUCCESS) {
                // Last resort: any HOST_VISIBLE
                for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
                    if (!(req.memoryTypeBits & (1u << i))) continue;
                    uint32_t f = G.mem_props.memoryTypes[i].propertyFlags;
                    if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
                    ai.memoryTypeIndex = i;
                    if (vkAllocateMemory(G.dev, &ai, NULL, &mem) == VK_SUCCESS) break;
                }
            }
        } else {
            for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
                if (!(req.memoryTypeBits & (1u << i))) continue;
                uint32_t f = G.mem_props.memoryTypes[i].propertyFlags;
                if (!(f & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT)) continue;
                ai.memoryTypeIndex = i;
                if (vkAllocateMemory(G.dev, &ai, NULL, &mem) == VK_SUCCESS) break;
            }
        }
    }
    if (!mem) { vkDestroyBuffer(G.dev, *buf, NULL); *buf = VK_NULL_HANDLE; return 0; }

    VKCHECK(vkBindBufferMemory(G.dev, *buf, mem, 0), "vkBindBufferMemory");
    VkWArena *a = calloc(1, sizeof(*a));
    if (!a) {
        vkFreeMemory(G.dev, mem, NULL);
        vkDestroyBuffer(G.dev, *buf, NULL); *buf = VK_NULL_HANDLE; return 0;
    }
    a->mem = mem;
    a->cap = req.size;
    if (ptr) {
        VKCHECK(vkMapMemory(G.dev, mem, 0, VK_WHOLE_SIZE, 0, (void **)&a->base), "vkMapMemory");
        *ptr = a->base;
    }
    a->next = G.warena; G.warena = a;
    return 1;
}

// ---------------------------------------------------------------------------
// SPIR-V shader loading
// ---------------------------------------------------------------------------

static VkShaderModule load_spv(VkDevice dev, const char *basename) {
    // Search paths: PICOLM_VK_SHADER_DIR, ./shaders/, shaders/, basename
    static char path[512];
    const char *sd = getenv("PICOLM_VK_SHADER_DIR");
    if (sd) {
        snprintf(path, sizeof(path), "%s/%s", sd, basename);
        FILE *f = fopen(path, "rb");
        if (f) { fclose(f); goto try_load; }
    }
    snprintf(path, sizeof(path), "shaders/%s", basename);
    { FILE *f = fopen(path, "rb"); if (f) { fclose(f); goto try_load; } }
    snprintf(path, sizeof(path), "./shaders/%s", basename);
    { FILE *f = fopen(path, "rb"); if (f) { fclose(f); goto try_load; } }
    snprintf(path, sizeof(path), "%s", basename);

try_load:
    FILE *f = fopen(path, "rb");
    if (!f) { fprintf(stderr, "[VK] cannot open %s\n", basename); return VK_NULL_HANDLE; }
    fseek(f, 0, SEEK_END); long n = ftell(f); fseek(f, 0, SEEK_SET);
    if (n <= 0 || n % 4 != 0) {
        fprintf(stderr, "[VK] bad SPIR-V size %ld in %s\n", n, path);
        fclose(f); return VK_NULL_HANDLE;
    }
    uint32_t *code = malloc((size_t)n);
    if (!code) { fclose(f); return VK_NULL_HANDLE; }
    if (fread(code, 1, (size_t)n, f) != (size_t)n) {
        fclose(f); free(code); return VK_NULL_HANDLE;
    }
    fclose(f);
    VkShaderModuleCreateInfo si = {.sType = VK_STRUCTURE_TYPE_SHADER_MODULE_CREATE_INFO,
        .codeSize = (size_t)n, .pCode = code};
    VkShaderModule m;
    VkResult r = vkCreateShaderModule(dev, &si, NULL, &m);
    free(code);
    return r == VK_SUCCESS ? m : VK_NULL_HANDLE;
}

// ---------------------------------------------------------------------------
// Pipeline builder (nbind storage buffers, pc_size push constants)
// ---------------------------------------------------------------------------

// Build pipeline using a SHARED descriptor set layout + pipeline layout.
// All shaders share G.dsl_unified (4 bindings) and G.plyt_unified (48-byte PC range).
// Each shader gets its own VkPipeline and VkDescriptorSet.
static int build_pipeline_unified(VkDevice dev, VkShaderModule shader,
                                  VkPipeline *pipe, VkDescriptorPool *dpool,
                                  VkDescriptorSet *dset, int nsets) {
    // Create compute pipeline using the unified layout
    VkComputePipelineCreateInfo cpi = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
        .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = shader, .pName = "main"},
        .layout = G.plyt_unified};
    VKCHECK(vkCreateComputePipelines(dev, VK_NULL_HANDLE, 1, &cpi, NULL, pipe), "pipeline");
    // Descriptor pool + set(s) for this shader
    // Allocate one at a time to avoid RADV KAVERI pool fragmentation bug
    int ndesc = nsets * 4;  // 4 bindings per set
    VkDescriptorPoolSize ps = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = (uint32_t)ndesc};
    VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = (uint32_t)nsets, .poolSizeCount = 1, .pPoolSizes = &ps};
    VKCHECK(vkCreateDescriptorPool(dev, &dpi, NULL, dpool), "descPool");
    for (int si = 0; si < nsets; si++) {
        VkDescriptorSetAllocateInfo dsa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
            .descriptorPool = *dpool, .descriptorSetCount = 1, .pSetLayouts = &G.dsl_unified};
        VkResult aret = vkAllocateDescriptorSets(dev, &dsa, &dset[si]);
        if (aret != VK_SUCCESS) {
            fprintf(stderr, "[VK] allocDescSet[%d](%d sets, %d desc) failed: %d\n",
                    si, nsets, ndesc, (int)aret);
            VKCHECK(aret, "allocDescSet");
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Forward declarations
// ---------------------------------------------------------------------------
static int staging_ensure(size_t bytes);
static VkBuffer unwrap_buf_offset(const void *ptr, VkDeviceSize *out_off);
static VkDescriptorBufferInfo desc_buf_info(const void *ptr);
int picolm_gpu_batch_begin(int device);
int picolm_gpu_batch_end(int device);

// ---------------------------------------------------------------------------
// Descriptor update
// ---------------------------------------------------------------------------

// Write descriptors into a descriptor set (used by non-batched paths only).
// Batched device-native path uses push descriptors instead (see push_desc()).
static void wr_desc(VkDescriptorSet set, int n, const VkDescriptorBufferInfo *bi) {
    VkWriteDescriptorSet w[8];
    for (int i = 0; i < n; i++) w[i] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
        .dstBinding = (uint32_t)i, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]};
    vkUpdateDescriptorSets(G.dev, (uint32_t)n, w, 0, NULL);
}

// Push descriptors directly into the command buffer. Snapshotted at record
// time, so multiple dispatches in the same command buffer see different
// descriptors without needing separate descriptor sets or ring buffers.
// Falls back to ring-buffer descriptors when push descriptors unavailable (WDDM).
static void push_desc(VkCommandBuffer cmd, int n, const VkDescriptorBufferInfo *bi) {
    if (G.push_desc_supported && G.vkCmdPushDescriptorSetKHR_fn) {
        VkWriteDescriptorSet w[8];
        for (int i = 0; i < n; i++) w[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = VK_NULL_HANDLE,
            .dstBinding = (uint32_t)i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]};
        G.vkCmdPushDescriptorSetKHR_fn(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                       G.plyt_unified, 0, (uint32_t)n, w);
    } else {
        // Prevent ring wraparound within a batch
        if (G.in_batch && G.dset_batch_idx > 0 && (G.dset_batch_idx % 2048) == 0) {
            fprintf(stderr, "[VK] descriptor ring wraparound: forcing batch boundary\n");
            picolm_gpu_batch_end(0);
            VkCommandBufferBeginInfo _vbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkResetCommandBuffer(G.cmd_dev, 0);
            vkBeginCommandBuffer(G.cmd_dev, &_vbi);
            G.in_batch = 1; G.bound_pipe = VK_NULL_HANDLE;
        }
        int idx = G.dset_batch_idx % 2048;
        VkDescriptorSet set = G.dset_batch_ring[idx];
        VkWriteDescriptorSet w[8];
        for (int i = 0; i < n; i++) w[i] = (VkWriteDescriptorSet){
            .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = set,
            .dstBinding = (uint32_t)i, .descriptorCount = 1,
            .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]};
        vkUpdateDescriptorSets(G.dev, (uint32_t)n, w, 0, NULL);
        vkCmdBindDescriptorSets(cmd, VK_PIPELINE_BIND_POINT_COMPUTE, G.plyt_unified, 0, 1, &set, 0, NULL);
        G.dset_batch_idx++;
    }
}

static void push_desc_8(VkCommandBuffer cmd, int n, const VkDescriptorBufferInfo *bi) {
    if (!G.push_desc_supported) return;
    VkWriteDescriptorSet w[8];
    for (int i = 0; i < n; i++) w[i] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = VK_NULL_HANDLE,
        .dstBinding = (uint32_t)i, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]};
    G.vkCmdPushDescriptorSetKHR_fn(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   G.plyt_qkv, 0, (uint32_t)n, w);
}

static void push_desc_6(VkCommandBuffer cmd, int n, const VkDescriptorBufferInfo *bi) {
    if (!G.push_desc_supported) return;
    VkWriteDescriptorSet w[6];
    for (int i = 0; i < n; i++) w[i] = (VkWriteDescriptorSet){
        .sType = VK_STRUCTURE_TYPE_WRITE_DESCRIPTOR_SET, .dstSet = VK_NULL_HANDLE,
        .dstBinding = (uint32_t)i, .descriptorCount = 1,
        .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .pBufferInfo = &bi[i]};
    G.vkCmdPushDescriptorSetKHR_fn(cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                   G.plyt_gu, 0, (uint32_t)n, w);
}

// Legacy ring-buffer descriptor set update for matmul path (non-batched).
// Each call advances G.dset_idx, ensuring the GPU sees a fresh set.
static void wr_desc_ring(int n, const VkDescriptorBufferInfo *bi) {
    VkDescriptorSet set = G.dset[G.dset_idx % 256];
    G.dset_idx++;
    wr_desc(set, n, bi);
}

// ---------------------------------------------------------------------------
// INIT / SHUTDOWN
// ---------------------------------------------------------------------------

int picolm_gpu_init(const int *devices, int count) {
    if (G.ready) return 1;
    (void)devices; (void)count;

    VkApplicationInfo app = {.sType = VK_STRUCTURE_TYPE_APPLICATION_INFO,
        .pApplicationName = "PicoLM", .applicationVersion = VK_MAKE_VERSION(1,0,0),
        .pEngineName = "PicoLM", .engineVersion = VK_MAKE_VERSION(1,0,0),
        .apiVersion = VK_API_VERSION_1_2};
    VkInstanceCreateInfo ici = {.sType = VK_STRUCTURE_TYPE_INSTANCE_CREATE_INFO,
        .pApplicationInfo = &app};
    VKCHECK(vkCreateInstance(&ici, NULL, &G.inst), "vkCreateInstance");

    uint32_t nd = 0;
    vkEnumeratePhysicalDevices(G.inst, &nd, NULL);
    if (!nd) { fprintf(stderr, "[VK] no physical devices\n"); return 0; }
    VkPhysicalDevice devs[16]; if (nd > 16) nd = 16;
    vkEnumeratePhysicalDevices(G.inst, &nd, devs);

    G.phys = devs[0];
    int bestrank = -1;
    for (uint32_t i = 0; i < nd; i++) {
        VkPhysicalDeviceProperties p;
        vkGetPhysicalDeviceProperties(devs[i], &p);
        int rank = (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU)   ? 4 :
                   (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU) ? 3 :
                   (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU)    ? 2 :
                   (p.deviceType == VK_PHYSICAL_DEVICE_TYPE_OTHER)          ? 1 : 0;
        if (rank > bestrank) { bestrank = rank; G.phys = devs[i]; }
    }

    uint32_t nq = 0;
    vkGetPhysicalDeviceQueueFamilyProperties(G.phys, &nq, NULL);
    VkQueueFamilyProperties qf[32]; if (nq > 32) nq = 32;
    vkGetPhysicalDeviceQueueFamilyProperties(G.phys, &nq, qf);
    G.qfam = UINT32_MAX;
    for (uint32_t i = 0; i < nq; i++)
        if (qf[i].queueFlags & VK_QUEUE_COMPUTE_BIT) { G.qfam = i; break; }
    if (G.qfam == UINT32_MAX) { fprintf(stderr, "[VK] no compute queue\n"); return 0; }

    float prio = 1.0f;
    VkDeviceQueueCreateInfo qi = {.sType = VK_STRUCTURE_TYPE_DEVICE_QUEUE_CREATE_INFO,
        .queueFamilyIndex = G.qfam, .queueCount = 1, .pQueuePriorities = &prio};
    // Try VK_KHR_push_descriptor first. On WDDM (Windows AMD drivers), this
    // extension is not available, so we fall back to ring-buffer descriptors.
    const char *dev_exts[] = { VK_KHR_PUSH_DESCRIPTOR_EXTENSION_NAME };
    VkDeviceCreateInfo di = {.sType = VK_STRUCTURE_TYPE_DEVICE_CREATE_INFO,
        .queueCreateInfoCount = 1, .pQueueCreateInfos = &qi,
        .enabledExtensionCount = 1, .ppEnabledExtensionNames = dev_exts};
    VkResult r = vkCreateDevice(G.phys, &di, NULL, &G.dev);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[VK] push descriptors not supported (err=%d), retrying without\n", (int)r);
        di.enabledExtensionCount = 0;
        di.ppEnabledExtensionNames = NULL;
        r = vkCreateDevice(G.phys, &di, NULL, &G.dev);
        if (r != VK_SUCCESS) {
            fprintf(stderr, "[VK] vkCreateDevice failed: %s (%d)\n", vk_result_str(r), (int)r);
            return 0;
        }
        G.push_desc_supported = 0;
        fprintf(stderr, "[VK] NOTE: batched GPU dispatch requires push descriptors.\n");
        fprintf(stderr, "[VK] On WDDM (Windows) without push descriptors, GPU inference\n");
        fprintf(stderr, "[VK] will be catastrophically slow due to per-dispatch context switches.\n");
        fprintf(stderr, "[VK] Falling back to ring buffers -- expect severe slowdown on large models.\n");
    } else {
        G.push_desc_supported = 1;
    }
    vkGetDeviceQueue(G.dev, G.qfam, 0, &G.queue);

    // Load VK_KHR_push_descriptor functions dynamically
    if (G.push_desc_supported) {
        G.vkCmdPushDescriptorSetKHR_fn = (PFN_vkCmdPushDescriptorSetKHR)
            vkGetDeviceProcAddr(G.dev, "vkCmdPushDescriptorSetKHR");
    }

    // Print device limits for debugging
    VkPhysicalDeviceProperties pdev;
    vkGetPhysicalDeviceProperties(G.phys, &pdev);
    fprintf(stderr, "[VK] limits: maxSharedMem=%u maxWGSize=%u maxWGCount=%u maxStorageBuf=%u\n",
            (unsigned)pdev.limits.maxComputeSharedMemorySize,
            (unsigned)pdev.limits.maxComputeWorkGroupSize[0],
            (unsigned)pdev.limits.maxComputeWorkGroupCount[0],
            (unsigned)pdev.limits.maxStorageBufferRange);

    int mt = pick_memtype(G.phys);
    if (mt < 0) { fprintf(stderr, "[VK] no host-visible memory\n"); return 0; }
    G.memtype = (uint32_t)mt;
    G.memtype_cached = (uint32_t)pick_memtype_cached(G.phys);
    vkGetPhysicalDeviceMemoryProperties(G.phys, &G.mem_props);

    // Device-local memory for pipeline buffers
    int mtl = pick_memtype_local(G.phys);
    if (mtl < 0) {
        fprintf(stderr, "[VK] no device-local memory, falling back to host-visible\n");
        G.memtype_local = G.memtype;
    } else {
        G.memtype_local = (uint32_t)mtl;
    }

    // WA for RADV+amdgpu (Mesa 22.3.6) on VEGA20: D2D copy from
    // host-visible staging (type[3]) to device-local (type[0]) produces
    // garbage data. Force pipeline buffers to use host-visible memory
    // so H2D is a direct memcpy instead of D2D copy.
    // Detect by checking if device-local heap != host-visible heap
    // and the driver is RADV with old Mesa.
    {
        VkPhysicalDeviceMemoryProperties mp;
        vkGetPhysicalDeviceMemoryProperties(G.phys, &mp);
        // If type[0] (device-local) and type[3] (host-vis) are on
        // different heaps, and we have RADV, use host-visible for
        // pipeline buffers to avoid the D2D copy bug.
        uint32_t local_heap = mp.memoryTypes[G.memtype_local].heapIndex;
        uint32_t hvis_heap = mp.memoryTypes[G.memtype].heapIndex;
        if (local_heap != hvis_heap) {
            // Check device name for VEGA/raven/raven2/renoir
            VkPhysicalDeviceProperties pdp;
            vkGetPhysicalDeviceProperties(G.phys, &pdp);
            char name[256];
            strncpy(name, pdp.deviceName, 255);
            name[255] = 0;
            if (strstr(name, "VEGA") || strstr(name, "raven") ||
                strstr(name, "Raven") || strstr(name, "renoir") ||
                strstr(name, " Renoir")) {
                fprintf(stderr, "[VK] WA: VEGA/raven detected, using host-visible pipeline buffers (D2D copy bug)\n");
                G.memtype_local = G.memtype;
            }
        }
    }
    // Print heap info for debugging
    fprintf(stderr, "[VK] memory heaps: %u types, %u heaps\n",
            (unsigned)G.mem_props.memoryTypeCount, (unsigned)G.mem_props.memoryHeapCount);
    for (uint32_t i = 0; i < G.mem_props.memoryHeapCount; i++) {
        fprintf(stderr, "[VK]   heap[%u]: %zu MB, flags=%u (device_local=%d)\n",
            i, G.mem_props.memoryHeaps[i].size / (1024*1024),
            (unsigned)G.mem_props.memoryHeaps[i].flags,
            !!(G.mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT));
    }
    for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
        fprintf(stderr, "[VK]   type[%u]: heap=%u flags=%u (dev_local=%d host_vis=%d coherent=%d)\n",
            i, G.mem_props.memoryTypes[i].heapIndex,
            (unsigned)G.mem_props.memoryTypes[i].propertyFlags,
            !!(G.mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT),
            !!(G.mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT),
            !!(G.mem_props.memoryTypes[i].propertyFlags & VK_MEMORY_PROPERTY_HOST_COHERENT_BIT));
    }
    G.memtype_staging = G.memtype;
    /* Prefer HOST_VISIBLE-only (system RAM) for staging.
     * On KAVERI RADV, memtype 3 (unified) has a coherency bug where
     * CPU writes to mapped memory are not visible to the GPU through
     * buffer bindings or vkCmdCopyBuffer. HOST_VISIBLE-only types
     * (e.g., memtype 2 on heap 1) don't have this issue. */
    {
        uint32_t mt = G.memtype;
        for (uint32_t i = 0; i < G.mem_props.memoryTypeCount; i++) {
            uint32_t f = G.mem_props.memoryTypes[i].propertyFlags;
            if ((f & (VK_MEMORY_PROPERTY_HOST_VISIBLE_BIT | VK_MEMORY_PROPERTY_HOST_COHERENT_BIT))
                && !(f & VK_MEMORY_PROPERTY_DEVICE_LOCAL_BIT)) {
                mt = i;
                break;
            }
        }
        G.memtype_staging = mt;
        fprintf(stderr, "[VK] staging memory type=%u\n", mt);
    }

    vkGetPhysicalDeviceProperties(G.phys, &G.dev_props);
    // Subgroup size: AMD GCN = 64, NVIDIA = 32. Use vendor ID to detect.
    if (G.dev_props.vendorID == 0x1002) G.subgroup_size = 64;  // AMD
    else if (G.dev_props.vendorID == 0x10DE) G.subgroup_size = 32;  // NVIDIA
    else G.subgroup_size = 32;  // default

    // Detect GCN1 (KAVERI/HAINAN/KALINDI) -- fused shaders regress on GCN1
    // because fewer dispatches = worse GPU scheduling
    // KAVERI: 0x9901-0x991F, 0x9920-0x9940, 0x9948-0x994F, 0x9960-0x997F
    // HAINAN: 0x9830-0x983F, 0x9840-0x984F
    // KALINDI: 0x9850-0x985F, 0x9860-0x986F
    G.gcn1 = (G.dev_props.deviceID >= 0x9830 && G.dev_props.deviceID <= 0x997F) ||
             (G.dev_props.deviceID >= 0x1600 && G.dev_props.deviceID <= 0x164F);
    if (G.gcn1)
        fprintf(stderr, "[VK] detected GCN1 (0x%04X), fused shaders disabled\n",
                G.dev_props.deviceID);

    // Timestamp query pool for profiling
    // timestampPeriod is in VkPhysicalDeviceProperties (Vulkan 1.0+).
    // timestampComputeAndGraphics is in VkPhysicalDeviceFeatures (Vulkan 1.1+).
    // On RADV/GCN1, timestamps are supported but the feature field may not be set.
    // We try to create the query pool regardless.
    G.ts_period = (uint64_t)G.dev_props.limits.timestampPeriod;
    {
        VkQueryPoolCreateInfo qpci = {.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO,
            .queryType = VK_QUERY_TYPE_TIMESTAMP,
            .queryCount = PICOLM_VK_TS_SLOTS};
        VkResult ts_r = vkCreateQueryPool(G.dev, &qpci, NULL, &G.ts_query);
        if (ts_r == VK_SUCCESS) {
            G.ts_supported = 1;
            fprintf(stderr, "[VK] timestamps enabled (period=%.1f ns)\n", (double)G.ts_period);
        } else {
            fprintf(stderr, "[VK] timestamp query pool creation failed: %d\n", (int)ts_r);
        }
    }
    if (!G.ts_supported) {
        fprintf(stderr, "[VK] timestamps not supported by device\n");
    }

    // ============================================================
// UNIFIED PIPELINE LAYOUT (Fixes RADV push constant bug)
// All shaders share one DSL (4 bindings) and one pipeline layout (48-byte PC).
// This avoids the RADV bug where independent pipeline layouts corrupt
// push constants beyond byte 7 on KAVERI (GCN1).
// ============================================================
    {
        VkDescriptorSetLayoutBinding b[4];
        for (int i = 0; i < 4; i++) b[i] = (VkDescriptorSetLayoutBinding){
            .binding = (uint32_t)i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
            .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT};
        VkDescriptorSetLayoutCreateInfo dsli = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
            .flags = G.push_desc_supported ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0,
            .bindingCount = 4, .pBindings = b};
        VKCHECK(vkCreateDescriptorSetLayout(G.dev, &dsli, NULL, &G.dsl_unified), "unifiedDSL");
        VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 48};
        VkPipelineLayoutCreateInfo pli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
            .setLayoutCount = 1, .pSetLayouts = &G.dsl_unified,
            .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
        VKCHECK(vkCreatePipelineLayout(G.dev, &pli, NULL, &G.plyt_unified), "unifiedPlyt");
    }

    // Fused QKV shader: disabled on GCN1 (regresses due to dispatch-count sensitivity)
    // 8-binding DSL for fused QKV (bindings 0-7)
    if (!G.gcn1) {
    { VkDescriptorSetLayoutBinding b[8] = {};
      for (int _bi = 0; _bi < 8; _bi++) {
          b[_bi].binding = _bi;
          b[_bi].descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER;
          b[_bi].descriptorCount = 1;
          b[_bi].stageFlags = VK_SHADER_STAGE_COMPUTE_BIT;
          b[_bi].pImmutableSamplers = NULL;
      }
      VkDescriptorSetLayoutCreateInfo dsli = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
          .flags = G.push_desc_supported ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0,
          .bindingCount = 8, .pBindings = b};
      VkResult dsli_r = vkCreateDescriptorSetLayout(G.dev, &dsli, NULL, &G.dsl_qkv);
      VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 48};
      VkPipelineLayoutCreateInfo pli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
          .setLayoutCount = 1, .pSetLayouts = &G.dsl_qkv,
          .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
      VkResult pli_r = vkCreatePipelineLayout(G.dev, &pli, NULL, &G.plyt_qkv);
      if (dsli_r == VK_SUCCESS && pli_r == VK_SUCCESS) {
          // Load fused QKV shader
          G.shader_qkv = load_spv(G.dev, "q8_q8_qkv3_vk.spv");
          if (G.shader_qkv) {
              VkPipelineShaderStageCreateInfo ps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = G.shader_qkv, .pName = "main"};
              VkComputePipelineCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                  .layout = G.plyt_qkv, .stage = ps};
              VkResult pi_r = vkCreateComputePipelines(G.dev, VK_NULL_HANDLE, 1, &pci, NULL, &G.pipe_qkv);
              if (pi_r != VK_SUCCESS) {
                  fprintf(stderr, "[VK] fused QKV pipeline creation failed: %d\n", (int)pi_r);
                  vkDestroyShaderModule(G.dev, G.shader_qkv, NULL);
                  G.shader_qkv = VK_NULL_HANDLE;
              } else {
                  // Descriptor pool for fused QKV
                  VkDescriptorPoolSize ps2 = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 8};
                  VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                      .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps2};
                  vkCreateDescriptorPool(G.dev, &dpi, NULL, &G.dpool_qkv);
                  VkDescriptorSetAllocateInfo dsa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                      .descriptorPool = G.dpool_qkv, .descriptorSetCount = 1, .pSetLayouts = &G.dsl_qkv};
                  vkAllocateDescriptorSets(G.dev, &dsa, &G.dset_qkv);
                  fprintf(stderr, "[VK] fused QKV pipeline ready (8 bindings)\n");
              }
          } else {
              fprintf(stderr, "[VK] fused QKV shader not found, using separate matmul\n");
          }
      } else {
          fprintf(stderr, "[VK] 8-binding DSL creation failed, using separate matmul\n");
      }
    }
    } // end !G.gcn1 (fused QKV)

    // Fused GU pipeline (6 bindings: XQ, XD, WG, WU, YG, YU)
    if (!G.gcn1) {
    { VkDescriptorSetLayoutBinding b[6];
      for (int i = 0; i < 6; i++) b[i] = (VkDescriptorSetLayoutBinding){
          .binding = i, .descriptorType = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER,
          .descriptorCount = 1, .stageFlags = VK_SHADER_STAGE_COMPUTE_BIT };
      VkDescriptorSetLayoutCreateInfo dsli = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_LAYOUT_CREATE_INFO,
          .flags = G.push_desc_supported ? VK_DESCRIPTOR_SET_LAYOUT_CREATE_PUSH_DESCRIPTOR_BIT_KHR : 0,
          .bindingCount = 6, .pBindings = b};
      VkResult dsli_r = vkCreateDescriptorSetLayout(G.dev, &dsli, NULL, &G.dsl_gu);
      VkPushConstantRange pcr = {.stageFlags = VK_SHADER_STAGE_COMPUTE_BIT, .offset = 0, .size = 48};
      VkPipelineLayoutCreateInfo pli = {.sType = VK_STRUCTURE_TYPE_PIPELINE_LAYOUT_CREATE_INFO,
          .setLayoutCount = 1, .pSetLayouts = &G.dsl_gu,
          .pushConstantRangeCount = 1, .pPushConstantRanges = &pcr};
      VkResult pli_r = vkCreatePipelineLayout(G.dev, &pli, NULL, &G.plyt_gu);
      if (dsli_r == VK_SUCCESS && pli_r == VK_SUCCESS) {
          G.shader_gu = load_spv(G.dev, "q8_q8_gu3_vk.spv");
          if (G.shader_gu) {
              VkPipelineShaderStageCreateInfo ps = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                  .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = G.shader_gu, .pName = "main"};
              VkComputePipelineCreateInfo pci = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
                  .layout = G.plyt_gu, .stage = ps};
              VkResult pi_r = vkCreateComputePipelines(G.dev, VK_NULL_HANDLE, 1, &pci, NULL, &G.pipe_gu);
              if (pi_r != VK_SUCCESS) {
                  vkDestroyShaderModule(G.dev, G.shader_gu, NULL);
                  G.shader_gu = VK_NULL_HANDLE;
              } else {
                  VkDescriptorPoolSize ps2 = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 6};
                  VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
                      .maxSets = 1, .poolSizeCount = 1, .pPoolSizes = &ps2};
                  vkCreateDescriptorPool(G.dev, &dpi, NULL, &G.dpool_gu);
                  VkDescriptorSetAllocateInfo dsa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
                      .descriptorPool = G.dpool_gu, .descriptorSetCount = 1, .pSetLayouts = &G.dsl_gu};
                  vkAllocateDescriptorSets(G.dev, &dsa, &G.dset_gu);
                  fprintf(stderr, "[VK] fused GU pipeline ready (6 bindings)\n");
              }
          }
      }
    }
    } // end !G.gcn1 (fused GU)

    // Load matmul shader
    G.shader = load_spv(G.dev, "qmatmul_vk.spv");
    if (!G.shader) { fprintf(stderr, "[VK] failed to load qmatmul_vk.spv\n"); return 0; }
    if (!build_pipeline_unified(G.dev, G.shader, &G.pipe, &G.dpool, G.dset, 256)) return 0;

    // Dedicated shaders (avoid KAVERI hang from monolithic shader)
    #define LOAD_DED_SHADER(name, spv_file) do { \
        G.shader_##name = load_spv(G.dev, spv_file); \
        if (G.shader_##name) { \
            if (!build_pipeline_unified(G.dev, G.shader_##name, &G.pipe_##name, &G.dpool_##name, G.dset_##name##_ring, 256)) { \
                G.shader_##name = VK_NULL_HANDLE; \
            } \
        } \
    } while(0)
    LOAD_DED_SHADER(q2k, "q2k_matmul_vk.spv");
    LOAD_DED_SHADER(iq4nl, "iq4nl_matmul_vk.spv");
    LOAD_DED_SHADER(q3k, "q3k_matmul_vk.spv");
    LOAD_DED_SHADER(q6k, "q6k_matmul_vk.spv");
    LOAD_DED_SHADER(q4k, "q4k_matmul_vk.spv");

    // RMSNorm shader (push: int S, int D, float eps, int x_stride = 16 bytes)
    G.shader_nrm = load_spv(G.dev, "rmsnorm_vk.spv");
    if (!G.shader_nrm) {
        fprintf(stderr, "FATAL: [VK] missing rmsnorm_vk.spv -- GPU backend unusable\n");
        goto init_fail;
    }
    if (!build_pipeline_unified(G.dev, G.shader_nrm, &G.pipe_nrm, &G.dpool_nrm, &G.dset_nrm, 1)) {
        G.shader_nrm = VK_NULL_HANDLE;
        fprintf(stderr, "FATAL: [VK] failed to build rmsnorm pipeline\n");
        goto init_fail;
    }
    // LayerNorm shader (mean + bias)
    G.shader_ln = load_spv(G.dev, "layernorm_vk.spv");
    if (G.shader_ln) {
        VkComputePipelineCreateInfo cpi = {.sType = VK_STRUCTURE_TYPE_COMPUTE_PIPELINE_CREATE_INFO,
            .stage = {.sType = VK_STRUCTURE_TYPE_PIPELINE_SHADER_STAGE_CREATE_INFO,
                      .stage = VK_SHADER_STAGE_COMPUTE_BIT, .module = G.shader_ln, .pName = "main"},
            .layout = G.plyt_unified};
        VkResult lnrc = vkCreateComputePipelines(G.dev, VK_NULL_HANDLE, 1, &cpi, NULL, &G.pipe_ln);
        if (lnrc != VK_SUCCESS) {
            fprintf(stderr, "[VK] LayerNorm pipeline creation failed: %d, disabling\n", (int)lnrc);
            vkDestroyShaderModule(G.dev, G.shader_ln, NULL);
            G.shader_ln = VK_NULL_HANDLE;
        }
    }
    // Build ring buffer for RMSNorm (avoids singleton descriptor aliasing)
    { VkDescriptorPoolSize ps = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 256*4};
      VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 256, .poolSizeCount = 1, .pPoolSizes = &ps};
      VKCHECK(vkCreateDescriptorPool(G.dev, &dpi, NULL, &G.dpool_nrm_ring), "nrm_ring_pool");
      for (int _si = 0; _si < 256; _si++) {
        VkDescriptorSetAllocateInfo dsa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
          .descriptorPool = G.dpool_nrm_ring, .descriptorSetCount = 1, .pSetLayouts = &G.dsl_unified};
        vkAllocateDescriptorSets(G.dev, &dsa, &G.dset_nrm_ring[_si]);
      }
    }

    // Command pool + buffer
    VkCommandPoolCreateInfo cpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = G.qfam};
    VKCHECK(vkCreateCommandPool(G.dev, &cpci, NULL, &G.cpool), "cmdPool");
    VkCommandBufferAllocateInfo cbi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = G.cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VKCHECK(vkAllocateCommandBuffers(G.dev, &cbi, &G.cmd), "cmdBuf");
    VKCHECK(vkAllocateCommandBuffers(G.dev, &cbi, &G.cmd_nrm), "cmdBufNrm");

    VkFenceCreateInfo fi = {.sType = VK_STRUCTURE_TYPE_FENCE_CREATE_INFO,
        .flags = VK_FENCE_CREATE_SIGNALED_BIT};
    VKCHECK(vkCreateFence(G.dev, &fi, NULL, &G.fence), "fence");
    // Phase 2 fences
    VKCHECK(vkCreateFence(G.dev, &fi, NULL, &G.fence_dev), "fenceDev");
    VKCHECK(vkCreateFence(G.dev, &fi, NULL, &G.fence_xfer), "fenceXfer");

    // Phase 2: device-native command buffer
    VkCommandBufferAllocateInfo cbi2 = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = G.cpool, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VKCHECK(vkAllocateCommandBuffers(G.dev, &cbi2, &G.cmd_dev), "cmdBufDev");
    // Separate command pool for transfer CBs (KAVERI RADV WA: interleaved
    // reset/record/submit on same pool causes D2H fence timeout)
    VkCommandPoolCreateInfo xpci = {.sType = VK_STRUCTURE_TYPE_COMMAND_POOL_CREATE_INFO,
        .flags = VK_COMMAND_POOL_CREATE_RESET_COMMAND_BUFFER_BIT, .queueFamilyIndex = G.qfam};
    VKCHECK(vkCreateCommandPool(G.dev, &xpci, NULL, &G.cpool_xfer), "cmdPoolXfer");
    VkCommandBufferAllocateInfo cbix = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_ALLOCATE_INFO,
        .commandPool = G.cpool_xfer, .level = VK_COMMAND_BUFFER_LEVEL_PRIMARY, .commandBufferCount = 1};
    VKCHECK(vkAllocateCommandBuffers(G.dev, &cbix, &G.cmd_xfer), "cmdBufXfer");

    // Phase 2: staging buffer (HOST_VISIBLE, growable)
    G.staging_cap = 0;

    // Load elementwise shader (residual_add, silu_mul, rope, f16pack)
    G.shader_elem = load_spv(G.dev, "elementwise_vk.spv");
    if (!G.shader_elem) {
        fprintf(stderr, "FATAL: [VK] missing elementwise_vk.spv -- GPU backend unusable\n");
        goto init_fail;
    }
    if (!build_pipeline_unified(G.dev, G.shader_elem, &G.pipe_elem, &G.dpool_elem, &G.dset_elem, 1)) {
        G.shader_elem = VK_NULL_HANDLE;
        fprintf(stderr, "FATAL: [VK] failed to build elementwise pipeline\n");
        goto init_fail;
    }
    // Build ring buffer for elementwise (avoids singleton descriptor aliasing)
    { VkDescriptorPoolSize ps = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 256*4};
      VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 256, .poolSizeCount = 1, .pPoolSizes = &ps};
      VKCHECK(vkCreateDescriptorPool(G.dev, &dpi, NULL, &G.dpool_elem_ring), "elem_ring_pool");
      for (int _si = 0; _si < 256; _si++) {
        VkDescriptorSetAllocateInfo dsa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
          .descriptorPool = G.dpool_elem_ring, .descriptorSetCount = 1, .pSetLayouts = &G.dsl_unified};
        VkResult ar = vkAllocateDescriptorSets(G.dev, &dsa, &G.dset_elem_ring[_si]);
        if (ar != VK_SUCCESS) {
          fprintf(stderr, "[VK] elem_ring alloc[%d] failed: %s (%d)\n", _si, vk_result_str(ar), (int)ar);
          break;
        }
      }
    }

    // Load attention decode shader
    G.shader_attn_dec = load_spv(G.dev, "attn_decode_vk.spv");
    if (G.shader_attn_dec) {
        if (!build_pipeline_unified(G.dev, G.shader_attn_dec, &G.pipe_attn_dec, &G.dpool_attn_dec, &G.dset_attn_dec, 1)) {
            G.shader_attn_dec = VK_NULL_HANDLE;
        }
    }

    // Load attention prefill shader
    G.shader_attn_prefill = load_spv(G.dev, "attn_prefill_vk.spv");
    if (!G.shader_attn_prefill) {
        fprintf(stderr, "FATAL: [VK] missing attn_prefill_vk.spv -- GPU backend unusable\n");
        goto init_fail;
    }
    if (!build_pipeline_unified(G.dev, G.shader_attn_prefill, &G.pipe_attn_prefill, &G.dpool_attn_prefill, &G.dset_attn_prefill, 1)) {
        G.shader_attn_prefill = VK_NULL_HANDLE;
        fprintf(stderr, "FATAL: [VK] failed to build attn_prefill pipeline\n");
        goto init_fail;
    }

    // F16 KV-cache attention (optional, reads from F16 KV cache buffer)
    G.shader_attn_f16 = load_spv(G.dev, "attn_prefill_f16vk.spv");
    if (G.shader_attn_f16) {
        if (!build_pipeline_unified(G.dev, G.shader_attn_f16, &G.pipe_attn_f16, &G.dpool_attn_f16, &G.dset_attn_f16, 1)) {
            G.shader_attn_f16 = VK_NULL_HANDLE;
        }
    }

    // Load Q8_0 quantize shader (F32->Q8_0 on device)
    G.shader_quantize = load_spv(G.dev, "quantize_q8_vk.spv");
    if (G.shader_quantize) {
        if (!build_pipeline_unified(G.dev, G.shader_quantize, &G.pipe_quantize, &G.dpool_quantize, G.dset_quantize_ring, 256)) {
            G.shader_quantize = VK_NULL_HANDLE;
        }
        }

    // Load Q8_0 x Q8_0 matmul shader
    G.shader_q8q8 = load_spv(G.dev, "q8_q8_matmul_vk.spv");
    if (G.shader_q8q8) {
        if (!build_pipeline_unified(G.dev, G.shader_q8q8, &G.pipe_q8q8, &G.dpool_q8q8, G.dset_q8q8_ring, 256)) {
            G.shader_q8q8 = VK_NULL_HANDLE;
        }
        }

    // F16 pack: reuse elementwise shader + pipeline (op=3), no separate pipeline needed
    G.shader_f16pack = G.shader_elem;
    G.pipe_f16pack = G.pipe_elem;
    G.dpool_f16pack = G.dpool_elem;
    G.dset_f16pack = G.dset_elem;

    // KV cache store shader (device-side F32->F16)
    G.shader_kv_store = load_spv(G.dev, "kv_store_vk.spv");
    if (G.shader_kv_store) {
        if (!build_pipeline_unified(G.dev, G.shader_kv_store, &G.pipe_kv_store, &G.dpool_kv_store, G.dset_kv_store_ring, 256)) {
            G.shader_kv_store = VK_NULL_HANDLE;
        }
    }

    // Batch descriptor pool for push_desc ring-buffer fallback
    { VkDescriptorPoolSize ps = {.type = VK_DESCRIPTOR_TYPE_STORAGE_BUFFER, .descriptorCount = 2048 * 4};
      VkDescriptorPoolCreateInfo dpi = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_POOL_CREATE_INFO,
        .maxSets = 2048, .poolSizeCount = 1, .pPoolSizes = &ps};
      VKCHECK(vkCreateDescriptorPool(G.dev, &dpi, NULL, &G.dpool_batch), "batch_ring_pool");
      for (int _si = 0; _si < 2048; _si++) {
        VkDescriptorSetAllocateInfo dsa = {.sType = VK_STRUCTURE_TYPE_DESCRIPTOR_SET_ALLOCATE_INFO,
          .descriptorPool = G.dpool_batch, .descriptorSetCount = 1, .pSetLayouts = &G.dsl_unified};
        VkResult ar = vkAllocateDescriptorSets(G.dev, &dsa, &G.dset_batch_ring[_si]);
        if (ar != VK_SUCCESS) {
          fprintf(stderr, "[VK] batch_ring alloc[%d] failed\n", _si);
          break;
        }
      }
      G.dset_batch_idx = 0;
    }

    G.ready = 1;

    init_fail:
    if (!G.ready) {
        picolm_gpu_shutdown();
        return 0;
    }
    G.device_count = 1;
    G.devices[0] = 0;

    VkPhysicalDeviceProperties p;
    vkGetPhysicalDeviceProperties(G.phys, &p);
    strncpy(G.device_name, p.deviceName, sizeof(G.device_name) - 1);
    G.device_name[sizeof(G.device_name) - 1] = '\0';

    fprintf(stderr, "[VK] ready: %s, compute qfam %u, memtype %u%s%s, local=%u, sg=%d\n",
            G.device_name, G.qfam, G.memtype,
            G.shader_nrm ? ", rmsnorm" : "",
            G.shader_ln ? ", layernorm" : "",
            G.memtype_local, G.subgroup_size);
    return 1;
}

void picolm_gpu_shutdown(void) {
    if (!G.ready) return;
    vkDeviceWaitIdle(G.dev);

    if (G.x_buf.ptr) vkUnmapMemory(G.dev, G.x_buf.mem);
    if (G.y_buf.ptr) vkUnmapMemory(G.dev, G.y_buf.mem);
    if (G.x_buf.buf) vkDestroyBuffer(G.dev, G.x_buf.buf, NULL);
    if (G.x_buf.mem) vkFreeMemory(G.dev, G.x_buf.mem, NULL);
    if (G.y_buf.buf) vkDestroyBuffer(G.dev, G.y_buf.buf, NULL);
    if (G.y_buf.mem) vkFreeMemory(G.dev, G.y_buf.mem, NULL);

    if (G.dset[0])  vkFreeDescriptorSets(G.dev, G.dpool, 1, G.dset);
    if (G.dpool) vkDestroyDescriptorPool(G.dev, G.dpool, NULL);
    if (G.pipe)  vkDestroyPipeline(G.dev, G.pipe, NULL);
    if (G.shader) vkDestroyShaderModule(G.dev, G.shader, NULL);

    if (G.dset_nrm)  vkFreeDescriptorSets(G.dev, G.dpool_nrm, 1, &G.dset_nrm);
    for (int _i = 0; _i < 256 && G.dset_nrm_ring[_i]; _i++)
        vkFreeDescriptorSets(G.dev, G.dpool_nrm_ring, 1, &G.dset_nrm_ring[_i]);
    if (G.dpool_nrm) vkDestroyDescriptorPool(G.dev, G.dpool_nrm, NULL);
    if (G.dpool_nrm_ring) vkDestroyDescriptorPool(G.dev, G.dpool_nrm_ring, NULL);
    if (G.pipe_nrm)  vkDestroyPipeline(G.dev, G.pipe_nrm, NULL);
    if (G.pipe_ln)   vkDestroyPipeline(G.dev, G.pipe_ln, NULL);
    if (G.shader_nrm) vkDestroyShaderModule(G.dev, G.shader_nrm, NULL);
    if (G.shader_ln) vkDestroyShaderModule(G.dev, G.shader_ln, NULL);
    if (G.buf_pc_nrm) vkDestroyBuffer(G.dev, G.buf_pc_nrm, NULL);
    if (G.mem_pc_nrm) vkFreeMemory(G.dev, G.mem_pc_nrm, NULL);

    // Fused QKV
    if (G.dset_qkv) vkFreeDescriptorSets(G.dev, G.dpool_qkv, 1, &G.dset_qkv);
    if (G.dpool_qkv) vkDestroyDescriptorPool(G.dev, G.dpool_qkv, NULL);
    if (G.pipe_qkv)  vkDestroyPipeline(G.dev, G.pipe_qkv, NULL);
    if (G.shader_qkv) vkDestroyShaderModule(G.dev, G.shader_qkv, NULL);
    if (G.plyt_qkv)  vkDestroyPipelineLayout(G.dev, G.plyt_qkv, NULL);
    if (G.dsl_qkv)   vkDestroyDescriptorSetLayout(G.dev, G.dsl_qkv, NULL);

    // Fused GU
    if (G.dset_gu) vkFreeDescriptorSets(G.dev, G.dpool_gu, 1, &G.dset_gu);
    if (G.dpool_gu) vkDestroyDescriptorPool(G.dev, G.dpool_gu, NULL);
    if (G.pipe_gu)  vkDestroyPipeline(G.dev, G.pipe_gu, NULL);
    if (G.shader_gu) vkDestroyShaderModule(G.dev, G.shader_gu, NULL);
    if (G.plyt_gu)  vkDestroyPipelineLayout(G.dev, G.plyt_gu, NULL);
    if (G.dsl_gu)   vkDestroyDescriptorSetLayout(G.dev, G.dsl_gu, NULL);

    if (G.dset_elem)  vkFreeDescriptorSets(G.dev, G.dpool_elem, 1, &G.dset_elem);
    for (int _i = 0; _i < 256 && G.dset_elem_ring[_i]; _i++)
        vkFreeDescriptorSets(G.dev, G.dpool_elem_ring, 1, &G.dset_elem_ring[_i]);
    if (G.dpool_elem) vkDestroyDescriptorPool(G.dev, G.dpool_elem, NULL);
    if (G.dpool_elem_ring) vkDestroyDescriptorPool(G.dev, G.dpool_elem_ring, NULL);
    if (G.dpool_batch) vkDestroyDescriptorPool(G.dev, G.dpool_batch, NULL);
    if (G.pipe_elem)  vkDestroyPipeline(G.dev, G.pipe_elem, NULL);
    if (G.shader_elem) vkDestroyShaderModule(G.dev, G.shader_elem, NULL);

    if (G.dset_attn_dec)  vkFreeDescriptorSets(G.dev, G.dpool_attn_dec, 1, &G.dset_attn_dec);
    if (G.dpool_attn_dec) vkDestroyDescriptorPool(G.dev, G.dpool_attn_dec, NULL);
    if (G.pipe_attn_dec)  vkDestroyPipeline(G.dev, G.pipe_attn_dec, NULL);
    if (G.shader_attn_dec) vkDestroyShaderModule(G.dev, G.shader_attn_dec, NULL);

    if (G.dset_attn_prefill)  vkFreeDescriptorSets(G.dev, G.dpool_attn_prefill, 1, &G.dset_attn_prefill);
    if (G.dpool_attn_prefill) vkDestroyDescriptorPool(G.dev, G.dpool_attn_prefill, NULL);
    if (G.pipe_attn_prefill)  vkDestroyPipeline(G.dev, G.pipe_attn_prefill, NULL);
    if (G.shader_attn_prefill) vkDestroyShaderModule(G.dev, G.shader_attn_prefill, NULL);

    if (G.dset_attn_f16)  vkFreeDescriptorSets(G.dev, G.dpool_attn_f16, 1, &G.dset_attn_f16);
    if (G.dpool_attn_f16) vkDestroyDescriptorPool(G.dev, G.dpool_attn_f16, NULL);
    if (G.pipe_attn_f16)  vkDestroyPipeline(G.dev, G.pipe_attn_f16, NULL);
    if (G.shader_attn_f16) vkDestroyShaderModule(G.dev, G.shader_attn_f16, NULL);

    if (G.dpool_quantize) {
        // Free all quantize ring descriptor sets (however many were allocated)
        for (int _i = 0; _i < 256 && G.dset_quantize_ring[_i]; _i++)
            vkFreeDescriptorSets(G.dev, G.dpool_quantize, 1, &G.dset_quantize_ring[_i]);
        vkDestroyDescriptorPool(G.dev, G.dpool_quantize, NULL);
    }
    if (G.pipe_quantize)  vkDestroyPipeline(G.dev, G.pipe_quantize, NULL);
    if (G.shader_quantize) vkDestroyShaderModule(G.dev, G.shader_quantize, NULL);

    if (G.dpool_q8q8) {
        for (int _i = 0; _i < 256 && G.dset_q8q8_ring[_i]; _i++)
            vkFreeDescriptorSets(G.dev, G.dpool_q8q8, 1, &G.dset_q8q8_ring[_i]);
        vkDestroyDescriptorPool(G.dev, G.dpool_q8q8, NULL);
    }
    if (G.pipe_q8q8)  vkDestroyPipeline(G.dev, G.pipe_q8q8, NULL);
    if (G.shader_q8q8) vkDestroyShaderModule(G.dev, G.shader_q8q8, NULL);

    // f16pack shares elementwise resources - skip
    // KV store cleanup
    if (G.dpool_kv_store) {
        for (int _i = 0; _i < 256 && G.dset_kv_store_ring[_i]; _i++)
            vkFreeDescriptorSets(G.dev, G.dpool_kv_store, 1, &G.dset_kv_store_ring[_i]);
        vkDestroyDescriptorPool(G.dev, G.dpool_kv_store, NULL);
    }
    if (G.pipe_kv_store) vkDestroyPipeline(G.dev, G.pipe_kv_store, NULL);
    if (G.shader_kv_store) vkDestroyShaderModule(G.dev, G.shader_kv_store, NULL);

    // Destroy unified layout (shared by all pipelines)
    if (G.plyt_unified) vkDestroyPipelineLayout(G.dev, G.plyt_unified, NULL);
    if (G.dsl_unified)  vkDestroyDescriptorSetLayout(G.dev, G.dsl_unified, NULL);

    if (G.cmd)   vkFreeCommandBuffers(G.dev, G.cpool, 1, &G.cmd);
    if (G.cmd_nrm) vkFreeCommandBuffers(G.dev, G.cpool, 1, &G.cmd_nrm);
    if (G.cmd_dev) vkFreeCommandBuffers(G.dev, G.cpool, 1, &G.cmd_dev);
    if (G.cmd_xfer) vkFreeCommandBuffers(G.dev, G.cpool_xfer, 1, &G.cmd_xfer);
    if (G.cpool) vkDestroyCommandPool(G.dev, G.cpool, NULL);
    if (G.cpool_xfer) vkDestroyCommandPool(G.dev, G.cpool_xfer, NULL);
    if (G.fence) vkDestroyFence(G.dev, G.fence, NULL);
    if (G.fence_dev) vkDestroyFence(G.dev, G.fence_dev, NULL);
    if (G.fence_xfer) vkDestroyFence(G.dev, G.fence_xfer, NULL);

    // Free staging buffer
    if (G.staging_ptr) vkUnmapMemory(G.dev, G.staging_mem);
    if (G.staging_buf) vkDestroyBuffer(G.dev, G.staging_buf, NULL);
    if (G.staging_mem) vkFreeMemory(G.dev, G.staging_mem, NULL);

    // Free quantize scratch buffers
    if (G.q8_xq_buf) vkDestroyBuffer(G.dev, G.q8_xq_buf, NULL);
    if (G.q8_xq_mem) vkFreeMemory(G.dev, G.q8_xq_mem, NULL);
    if (G.q8_xd_buf) vkDestroyBuffer(G.dev, G.q8_xd_buf, NULL);
    if (G.q8_xd_mem) vkFreeMemory(G.dev, G.q8_xd_mem, NULL);

    // Free pipeline buffers
    #define FREE_PIPE_BUF(b, m) do { if (G.b) { vkDestroyBuffer(G.dev, G.b, NULL); G.b = VK_NULL_HANDLE; } \
        if (G.m) { vkFreeMemory(G.dev, G.m, NULL); G.m = VK_NULL_HANDLE; } } while(0)
    if (G.pipe_ready) {
        FREE_PIPE_BUF(pipe_x, pipe_x_m); FREE_PIPE_BUF(pipe_xb, pipe_xb_m);
        FREE_PIPE_BUF(pipe_q, pipe_q_m); FREE_PIPE_BUF(pipe_k, pipe_k_m);
        FREE_PIPE_BUF(pipe_v, pipe_v_m); FREE_PIPE_BUF(pipe_attn_out, pipe_attn_out_m);
        FREE_PIPE_BUF(pipe_ffn_norm, pipe_ffn_norm_m);
        FREE_PIPE_BUF(pipe_gate, pipe_gate_m); FREE_PIPE_BUF(pipe_up, pipe_up_m);
    }
    if (G.pipe_b_ready) {
        FREE_PIPE_BUF(pipe_x_b, pipe_x_b_m); FREE_PIPE_BUF(pipe_xb_b, pipe_xb_b_m);
        FREE_PIPE_BUF(pipe_q_b, pipe_q_b_m); FREE_PIPE_BUF(pipe_k_b, pipe_k_b_m);
        FREE_PIPE_BUF(pipe_v_b, pipe_v_b_m); FREE_PIPE_BUF(pipe_attn_out_b, pipe_attn_out_b_m);
        FREE_PIPE_BUF(pipe_ffn_norm_b, pipe_ffn_norm_b_m);
        FREE_PIPE_BUF(pipe_gate_b, pipe_gate_b_m); FREE_PIPE_BUF(pipe_up_b, pipe_up_b_m);
        if (G.pipe_logits_mapped) { vkUnmapMemory(G.dev, G.pipe_logits_m); G.pipe_logits_mapped = NULL; }
        if (G.pipe_logits_d) { free_dev_buf(G.pipe_logits_d); G.pipe_logits_d = NULL; }
        if (G.pipe_logits_buf) { vkDestroyBuffer(G.dev, G.pipe_logits_buf, NULL); vkFreeMemory(G.dev, G.pipe_logits_m, NULL); G.pipe_logits_buf = VK_NULL_HANDLE; }
    }
    #undef FREE_PIPE_BUF

    // Free KV cache
    if (G.kv_k_buf) vkDestroyBuffer(G.dev, G.kv_k_buf, NULL);
    if (G.kv_k_mem) vkFreeMemory(G.dev, G.kv_k_mem, NULL);
    if (G.kv_v_buf) vkDestroyBuffer(G.dev, G.kv_v_buf, NULL);
    if (G.kv_v_mem) vkFreeMemory(G.dev, G.kv_v_mem, NULL);

    VkWArena *a = G.warena;
    while (a) {
        VkWArena *nx = a->next;
        if (a->base) vkUnmapMemory(G.dev, a->mem);
        vkFreeMemory(G.dev, a->mem, NULL);
        free(a);
        a = nx;
    }

    if (G.dev)  vkDestroyDevice(G.dev, NULL);
    if (G.inst) vkDestroyInstance(G.inst, NULL);

    memset(&G, 0, sizeof(G));
}

int picolm_gpu_device_count(void) { return G.ready ? G.device_count : 0; }
int picolm_gpu_has_push_descriptors(void) { return G.ready ? G.push_desc_supported : 0; }
int picolm_gpu_has_layernorm(int device) { return G.ready && G.shader_ln != VK_NULL_HANDLE && device == 0 ? 1 : 0; }

int picolm_gpu_device_at(int index) {
    if (index < 0 || index >= G.device_count) return -1;
    return G.devices[index];
}

int picolm_gpu_mem_info(int device, size_t *free_bytes, size_t *total_bytes) {
    if (!G.ready || device != 0) return 0;
    (void)free_bytes;
    if (total_bytes) {
        size_t total = 0;
        for (uint32_t i = 0; i < G.mem_props.memoryHeapCount; i++) {
            if (G.mem_props.memoryHeaps[i].flags & VK_MEMORY_HEAP_DEVICE_LOCAL_BIT)
                total += (size_t)G.mem_props.memoryHeaps[i].size;
        }
        *total_bytes = total;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// TENSOR UPLOAD
// ---------------------------------------------------------------------------

// ---- device layout of one weight tensor (shared by resident + streamed uploads)
//
// Q8_0: repack 34 bytes/block -> 36 bytes/block for word alignment. The WDDM
// driver (Vulkan 1.2) has a shader compiler bug that fails on the non-uniform
// byte-straddling pattern of 34-byte blocks; 36 bytes per block ensures each
// block starts at a 4-byte boundary.
// Returns 0 for unsupported quantization types.
static int vk_tensor_layout(gguf_type_t qtype, int I, int O, size_t *rb_out,
                            size_t *padded_rb_out, size_t *rw_out,
                            size_t *stride_out, size_t *total_out) {
    size_t rb = gguf_row_bytes(qtype, I);
    if (rb == 0) return 0;
    size_t padded_rb = rb;
    if (qtype == GGUF_TYPE_Q8_0) {
        int nblocks = (I + 31) / 32;
        padded_rb = (size_t)nblocks * 36;
    }
    size_t rw = (padded_rb + 3) / 4;
    size_t stride = rw * 4;
    *rb_out = rb; *padded_rb_out = padded_rb; *rw_out = rw;
    *stride_out = stride; *total_out = stride * (size_t)O;
    return 1;
}

static void vk_pack_rows(uint8_t *wptr, const void *weights, gguf_type_t qtype,
                         int I, int O, size_t rb, size_t gpu_stride) {
    for (int o = 0; o < O; o++) {
        uint8_t *dst = wptr + (size_t)o * gpu_stride;
        const uint8_t *src = (const uint8_t *)weights + (size_t)o * rb;
        if (qtype == GGUF_TYPE_Q8_0) {
            // Repack: 34 -> 36 bytes per block (2 padding bytes)
            int nblocks = (I + 31) / 32;
            for (int bi = 0; bi < nblocks; bi++) {
                memcpy(dst + bi * 36, src + bi * 34, 34);
                dst[bi * 36 + 34] = 0;
                dst[bi * 36 + 35] = 0;
            }
        } else {
            memcpy(dst, src, rb);
        }
    }
}

// ---- weight streaming slots (see backend_gpu.h) -----------------------------
//
// One host-visible VkDeviceMemory per slot. Every streamed tensor gets its own
// VkBuffer bound at an aligned offset inside it, so the shaders/dispatch code
// (which always bind {wbuf, 0, VK_WHOLE_SIZE}) are untouched.
//
// ORDERING (v1): weights are written with a host memcpy at *record* time while
// the dispatches that read them execute at batch_end(). A slot therefore must
// not be refilled until the batch that used it has been submitted and retired.
// stream_begin() enforces that by flushing the open batch (submit + fence wait)
// whenever the slot has been released since it was last filled. There is no
// copy/compute overlap on this backend yet; for host-visible memory on an
// integrated GPU there is nothing to overlap anyway.
#define VK_STREAM_MAX_SLOTS   4
#define VK_STREAM_MAX_VIEWS   48
#define VK_STREAM_ALIGN       256

typedef struct {
    VkBuffer base; VkDeviceMemory mem; uint8_t *ptr;
    size_t cap, off, align;
    int in_flight;                       // released and not yet retired by a flush
    int overflow;                        // an upload did not fit during this fill
    int n_views;
    picolm_gpu_tensor_t *views[VK_STREAM_MAX_VIEWS];
} VkStreamSlot;

static struct { int n; int cur; size_t cap; VkStreamSlot s[VK_STREAM_MAX_SLOTS]; } SS = { .cur = -1 };

static size_t vk_align_up(size_t v, size_t a) { return (v + a - 1) / a * a; }

size_t picolm_gpu_tensor_device_bytes(gguf_type_t qtype, int I, int O) {
    size_t rb, prb, rw, stride, total;
    if (!vk_tensor_layout(qtype, I, O, &rb, &prb, &rw, &stride, &total)) return 0;
    return vk_align_up(total, VK_STREAM_ALIGN) + VK_STREAM_ALIGN;
}

static void vk_stream_retire_views(VkStreamSlot *sl) {
    for (int i = 0; i < sl->n_views; i++) {
        picolm_gpu_tensor_t *t = sl->views[i];
        if (!t) continue;
        if (G.bound_tensor == t) G.bound_tensor = NULL;   // pointer-keyed descriptor cache
        if (t->wbuf) vkDestroyBuffer(G.dev, t->wbuf, NULL);
        free(t);
        sl->views[i] = NULL;
    }
    sl->n_views = 0;
    G.bound_tensor = NULL;   // a recycled malloc address must never hit the cache
}

int picolm_gpu_stream_init(int n_slots, size_t slot_bytes, int device) {
    if (!G.ready || device != 0 || n_slots < 1 || slot_bytes == 0) return 0;
    if (n_slots > VK_STREAM_MAX_SLOTS) n_slots = VK_STREAM_MAX_SLOTS;
    if (SS.n) return 1;
    slot_bytes = vk_align_up(slot_bytes, 4096);
    for (int i = 0; i < n_slots; i++) {
        VkStreamSlot *sl = &SS.s[i];
        void *ptr = NULL;
        if (!alloc_hostvis(slot_bytes, &sl->base, &sl->mem, &ptr)) {
            fprintf(stderr, "WARN: [VK] stream slot %d allocation failed (%zu MB)\n",
                    i, slot_bytes >> 20);
            for (int j = 0; j < i; j++) {
                vkDestroyBuffer(G.dev, SS.s[j].base, NULL);
                vkFreeMemory(G.dev, SS.s[j].mem, NULL);
                memset(&SS.s[j], 0, sizeof(SS.s[j]));
            }
            return 0;
        }
        VkMemoryRequirements req;
        vkGetBufferMemoryRequirements(G.dev, sl->base, &req);
        sl->ptr = (uint8_t *)ptr; sl->cap = slot_bytes;
        sl->align = req.alignment > VK_STREAM_ALIGN ? req.alignment : VK_STREAM_ALIGN;
    }
    SS.n = n_slots; SS.cap = slot_bytes; SS.cur = -1;
    return 1;
}

void picolm_gpu_stream_shutdown(int device) {
    if (!G.ready || device != 0 || !SS.n) return;
    picolm_gpu_batch_end(0);
    picolm_gpu_sync(0);
    for (int i = 0; i < SS.n; i++) {
        vk_stream_retire_views(&SS.s[i]);
        vkDestroyBuffer(G.dev, SS.s[i].base, NULL);
        vkFreeMemory(G.dev, SS.s[i].mem, NULL);
    }
    memset(&SS, 0, sizeof(SS)); SS.cur = -1;
}

int picolm_gpu_stream_begin(int slot, int device) {
    if (!G.ready || device != 0 || slot < 0 || slot >= SS.n || SS.cur >= 0) return 0;
    VkStreamSlot *sl = &SS.s[slot];
    if (sl->in_flight) {
        // The recorded batch still reads this slot: submit + retire it first,
        // then reopen so the caller's batch bracket stays balanced.
        if (G.in_batch) { picolm_gpu_batch_end(0); picolm_gpu_batch_begin(0); }
        else picolm_gpu_sync(0);
        for (int i = 0; i < SS.n; i++) SS.s[i].in_flight = 0;   // flush retired everything
    }
    vk_stream_retire_views(sl);
    sl->off = 0; sl->overflow = 0;
    SS.cur = slot;
    return 1;
}

int picolm_gpu_stream_end(int slot, int device) {
    (void)device;
    if (slot < 0 || slot >= SS.n || SS.cur != slot) return 0;
    SS.cur = -1;
    return !SS.s[slot].overflow;
}

int picolm_gpu_stream_wait(int slot, int device) {
    // Host-visible memory + in-order queue: copies are the host memcpy done in
    // upload(), already visible to the later submission. Nothing to order.
    (void)slot; (void)device;
    return 1;
}

void picolm_gpu_stream_release(int slot, int device) {
    (void)device;
    if (slot >= 0 && slot < SS.n) SS.s[slot].in_flight = 1;
}

static int vk_stream_upload(picolm_gpu_tensor_t **out, const void *weights,
                            gguf_type_t qtype, int I, int O, int device,
                            size_t rb, size_t padded_rb, size_t rw,
                            size_t stride, size_t total) {
    VkStreamSlot *sl = &SS.s[SS.cur];
    size_t off = vk_align_up(sl->off, sl->align);
    if (off + total > sl->cap || sl->n_views >= VK_STREAM_MAX_VIEWS) {
        sl->overflow = 1;
        static int warned = 0;
        if (!warned++)
            fprintf(stderr, "WARN: [VK] stream slot too small (need %zu MB more than %zu MB)\n",
                    (off + total - sl->cap) >> 20, sl->cap >> 20);
        return 0;
    }
    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = total, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    VkBuffer vb = VK_NULL_HANDLE;
    if (vkCreateBuffer(G.dev, &bi, NULL, &vb) != VK_SUCCESS) { sl->overflow = 1; return 0; }
    if (vkBindBufferMemory(G.dev, vb, sl->mem, off) != VK_SUCCESS) {
        vkDestroyBuffer(G.dev, vb, NULL); sl->overflow = 1; return 0;
    }
    picolm_gpu_tensor_t *t = calloc(1, sizeof(*t));
    if (!t) { vkDestroyBuffer(G.dev, vb, NULL); sl->overflow = 1; return 0; }
    vk_pack_rows(sl->ptr + off, weights, qtype, I, O, rb, stride);
    t->wbuf = vb; t->wmem = VK_NULL_HANDLE;
    t->qtype = qtype; t->I = I; t->O = O; t->device = device;
    t->row_bytes = padded_rb; t->row_words = rw; t->wbytes = total;
    t->stream_view = 1;
    sl->off = off + total;
    sl->views[sl->n_views++] = t;
    *out = t;
    return 1;
}

int picolm_gpu_tensor_upload(void **tensor, const void *weights,
                              gguf_type_t qtype, int I, int O, int device) {
    if (!G.ready || !weights || !tensor || device != 0) return 0;

    picolm_gpu_tensor_t **slot = (picolm_gpu_tensor_t **)tensor;
    if (*slot) {
        picolm_gpu_tensor_t *t = *slot;
        return (t->qtype == qtype && t->I == I && t->O == O);
    }

    size_t rb, padded_rb, rw, gpu_stride, total;
    if (!vk_tensor_layout(qtype, I, O, &rb, &padded_rb, &rw, &gpu_stride, &total)) {
        static int warned = 0;
        if (!warned++) {
            fprintf(stderr, "WARN: [VK] unsupported quantization type %d -- "
                    "skipping tensor upload (GPU backend limitation)\n", qtype);
        }
        return 0;
    }

    // A stream slot is bound: place the tensor there as a non-owning view.
    if (SS.cur >= 0)
        return vk_stream_upload(slot, weights, qtype, I, O, device,
                                rb, padded_rb, rw, gpu_stride, total);

    void *wptr;
    VkBuffer wbuf;
    if (!arena_suballoc(total, &wbuf, &wptr)) {
                return 0;
    }

    vk_pack_rows((uint8_t *)wptr, weights, qtype, I, O, rb, gpu_stride);

    picolm_gpu_tensor_t *t = calloc(1, sizeof(*t));
    if (!t) { vkDestroyBuffer(G.dev, wbuf, NULL); return 0; }
    t->wbuf = wbuf; t->wmem = VK_NULL_HANDLE;
    t->qtype = qtype; t->I = I; t->O = O; t->device = device;
    t->row_bytes = padded_rb; t->row_words = rw; t->wbytes = total;

    G.used_bytes += total;
    *slot = t;

    return 1;
}

void picolm_gpu_tensor_free(picolm_gpu_tensor_t *tensor) {
    if (!tensor) return;
    if (tensor->stream_view) return;   // owned by its stream slot
    if (tensor->wbuf) vkDestroyBuffer(G.dev, tensor->wbuf, NULL);
    if (tensor->wmem) vkFreeMemory(G.dev, tensor->wmem, NULL);
    G.used_bytes -= tensor->wbytes;
    free(tensor);
}

size_t picolm_gpu_tensor_bytes(const picolm_gpu_tensor_t *tensor) {
    return tensor ? tensor->wbytes : 0;
}

int picolm_gpu_tensor_device(const picolm_gpu_tensor_t *tensor) {
    return tensor ? tensor->device : -1;
}

const void *picolm_gpu_tensor_weights(const picolm_gpu_tensor_t *tensor) {
    (void)tensor; return NULL;
}

// ---------------------------------------------------------------------------
// MATMUL: host-facing (H2D, D2H, sync)
// ---------------------------------------------------------------------------

// Push constant struct for qmatmul shader:
//   int fmt, int S, int I, int O, int rowWords, int x_stride, int y_stride
// Must match shader push_constant layout (28 bytes, within 48-byte PC range)
typedef struct {
    int fmt;       // GGUF_TYPE enum value
    int S, I, O;
    int rowWords;  // uint32 words per weight row
    int x_stride;  // activation stride (0 = I)
    int y_stride;  // output stride (0 = O)
} PC_Matmul;

int picolm_gpu_matmul(picolm_gpu_tensor_t *t, float *y, const float *x,
                       int S, int device) {
    if (!G.ready || !t || device != 0 || S < 1) return 0;

    size_t xb = (size_t)S * t->I * sizeof(float);
    size_t yb = (size_t)S * t->O * sizeof(float);

    if (!scratch_reserve(&G.x_buf, xb)) { fprintf(stderr, "[VK] matmul: x scratch failed %zu\n", xb); return 0; }
    if (!scratch_reserve_mt(&G.y_buf, yb, G.memtype)) { fprintf(stderr, "[VK] matmul: y scratch failed %zu\n", yb); return 0; }

    memcpy(G.x_buf.ptr, x, xb);

    int rebind = G.bound_tensor != t || G.x_buf.buf != G.bound_xbuf ||
                 G.y_buf.buf != G.bound_ybuf;
    if (rebind) {
        VkDescriptorBufferInfo bi[3] = {
            {G.x_buf.buf, 0, VK_WHOLE_SIZE},
            {t->wbuf, 0, VK_WHOLE_SIZE},
            {G.y_buf.buf, 0, VK_WHOLE_SIZE}
        };
        wr_desc_ring(3, bi);
        G.bound_tensor = t; G.bound_xbuf = G.x_buf.buf; G.bound_ybuf = G.y_buf.buf;
    }

    // Always re-record command buffer: host-visible scratch buffer contents change
    // every call, and some drivers (RADV on older AMD) don't properly see updated
    // HOST_COHERENT memory on command buffer replay without explicit barriers.
    gpu_dispatch_print("matmul_scalar_host");
    {
        VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        VKCHECK(vkResetCommandBuffer(G.cmd, 0), "resetCmd");
        VKCHECK(vkBeginCommandBuffer(G.cmd, &begin), "beginCmd");
        VkDescriptorSet cur_dset = G.dset[(G.dset_idx - 1) % 256];
        vkCmdBindPipeline(G.cmd, VK_PIPELINE_BIND_POINT_COMPUTE, G.pipe);
        vkCmdBindDescriptorSets(G.cmd, VK_PIPELINE_BIND_POINT_COMPUTE,
                                G.plyt_unified, 0, 1, &cur_dset, 0, NULL);
        PC_Matmul pc = {t->qtype, S, t->I, t->O, (int)t->row_words};
        vkCmdPushConstants(G.cmd, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
        // One workgroup per output row per sequence
        vkCmdDispatch(G.cmd, (uint32_t)((t->O + 31) / 32), (uint32_t)S, 1);
        VKCHECK(vkEndCommandBuffer(G.cmd), "endCmd");
        G.cmd_ready = 1; G.bound_S = S; G.bound_I = t->I; G.bound_O = t->O;
    }

    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &G.cmd};
    VKCHECK(vkResetFences(G.dev, 1, &G.fence), "resetFence");
    VKCHECK(vkQueueSubmit(G.queue, 1, &si, G.fence), "queueSubmit");
    VkResult wr = vk_fence_wait(G.dev, G.fence);
    if (wr != VK_SUCCESS) {
        fprintf(stderr, "[VK] fence wait failed: %d -- disabling GPU offload\n", (int)wr);
        G.ready = 0;
        return 0;
    }
    memcpy(y, G.y_buf.ptr, yb);
    return 1;
}

// ---------------------------------------------------------------------------
// Device buffer wrapper (used by host-facing functions above)
// ---------------------------------------------------------------------------

typedef struct vk_dev_buf {
    VkBuffer buf;
    VkDeviceMemory mem;
    size_t off, sz;
    int idx;
    struct vk_dev_buf *next;  /* linked list for offset lookup */
} vk_dev_buf_t;

static vk_dev_buf_t *g_dev_buf_list = NULL;
static int g_dev_buf_count = 1; /* Start at 1 so idx==0 doesn't produce NULL pointer */

static VkDescriptorBufferInfo desc_buf_info(const void *p);

// ---------------------------------------------------------------------------
// RMSNorm: host-facing
// ---------------------------------------------------------------------------

// PC_RmsNorm replaced by inline struct in dispatch functions

int picolm_gpu_rmsnorm(float *out, const float *x, const float *weight,
                        int dim, float eps, int device) {
    return picolm_gpu_rmsnorm_batched(out, x, weight, dim, eps, 1, dim, device);
}

int picolm_gpu_rmsnorm_batched(float *out, const float *x, const float *weight,
                                int dim, float eps, int S, int x_stride, int device) {
    if (!G.ready || device != 0 || S < 1) return 0;
    /* Detect device pointers: if unwrap_buf_offset finds a known buffer,
     * this is a device-native call (from model_forward_gpu). Dispatch to _dev. */
    VkDeviceSize off;
    if (unwrap_buf_offset(x, &off) || unwrap_buf_offset(weight, &off)) {
        return picolm_gpu_rmsnorm_batched_dev(out, x, weight, dim, eps, S, x_stride, device);
    }
    /* Host pointer path: allocate temp buffers, copy, dispatch */
    if (!G.shader_nrm) return 0;
    size_t xb = (size_t)S * x_stride * sizeof(float);
    size_t wb = (size_t)dim * sizeof(float);
    size_t yb = (size_t)S * x_stride * sizeof(float);
    VkBuffer xbuf, wbuf, ybuf;
    VkDeviceMemory xmem, wmem, ymem;
    void *xptr = NULL, *wptr = NULL, *yptr = NULL;
    if (!alloc_hostvis(xb, &xbuf, &xmem, &xptr)) return 0;
    if (!alloc_hostvis(wb, &wbuf, &wmem, &wptr)) return 0;
    if (!alloc_hostvis_mt(yb, &ybuf, &ymem, &yptr, G.memtype_cached)) return 0;
    memcpy(xptr, x, xb);
    memcpy(wptr, weight, wb);
    VkDescriptorBufferInfo bi[3] = {
        {xbuf, 0, VK_WHOLE_SIZE}, {wbuf, 0, VK_WHOLE_SIZE}, {ybuf, 0, VK_WHOLE_SIZE}
    };
    wr_desc(G.dset_nrm, 3, bi);

    VKCHECK(vkResetCommandBuffer(G.cmd_nrm, 0), "resetCmd");
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    VKCHECK(vkBeginCommandBuffer(G.cmd_nrm, &begin), "beginCmd");
    vkCmdBindPipeline(G.cmd_nrm, VK_PIPELINE_BIND_POINT_COMPUTE, G.pipe_nrm);
    vkCmdBindDescriptorSets(G.cmd_nrm, VK_PIPELINE_BIND_POINT_COMPUTE,
                            G.plyt_unified, 0, 1, &G.dset_nrm, 0, NULL);
    PC_Matmul pc_nrm = {0, S, dim, 0, x_stride};
    memcpy(&pc_nrm.O, &eps, sizeof(float)); // bitcast eps into O field
    vkCmdPushConstants(G.cmd_nrm, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc_nrm), &pc_nrm);
    vkCmdDispatch(G.cmd_nrm, (uint32_t)S, 1, 1);
    VKCHECK(vkEndCommandBuffer(G.cmd_nrm), "endCmd");

    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &G.cmd_nrm};
    VKCHECK(vkResetFences(G.dev, 1, &G.fence), "resetFence");
    VKCHECK(vkQueueSubmit(G.queue, 1, &si, G.fence), "queueSubmit");
    if (vk_fence_wait(G.dev, G.fence) != VK_SUCCESS) {
        vkDestroyBuffer(G.dev, xbuf, NULL); vkFreeMemory(G.dev, xmem, NULL);
        vkDestroyBuffer(G.dev, wbuf, NULL); vkFreeMemory(G.dev, wmem, NULL);
        vkDestroyBuffer(G.dev, ybuf, NULL); vkFreeMemory(G.dev, ymem, NULL);
        return 0;
    }
    memcpy(out, yptr, yb);

    vkUnmapMemory(G.dev, xmem);
    vkUnmapMemory(G.dev, wmem);
    vkUnmapMemory(G.dev, ymem);
    vkDestroyBuffer(G.dev, xbuf, NULL); vkFreeMemory(G.dev, xmem, NULL);
    vkDestroyBuffer(G.dev, wbuf, NULL); vkFreeMemory(G.dev, wmem, NULL);
    vkDestroyBuffer(G.dev, ybuf, NULL); vkFreeMemory(G.dev, ymem, NULL);
    return 1;
}

// ---------------------------------------------------------------------------
// UPLOAD F32 (for norm weights, rope tables, etc.)
// ---------------------------------------------------------------------------

float *picolm_gpu_upload_f32(const float *host, size_t n, int device) {
    if (!G.ready || device != 0 || n == 0) return NULL;
    size_t bytes = n * sizeof(float);
    VkBuffer wbuf; void *wptr;
    if (!arena_suballoc(bytes, &wbuf, &wptr)) {
        // Fallback: device-local + staging copy
        void *dst = picolm_gpu_alloc_device(bytes, device);
        if (!dst) return NULL;
        if (!picolm_gpu_memcpy_async(dst, host, bytes, 1, device)) {
            vk_dev_buf_t *d = (vk_dev_buf_t *)dst;
            vkDestroyBuffer(G.dev, d->buf, NULL);
            vkFreeMemory(G.dev, d->mem, NULL);
            free(d);
            return NULL;
        }
        picolm_gpu_sync(device);
        return (float *)dst;
    }
    // Direct write to host-visible memory
    memcpy(wptr, host, bytes);
    /* Wrap as device pointer */
    vk_dev_buf_t *d = malloc(sizeof(*d));
    if (!d) { vkDestroyBuffer(G.dev, wbuf, NULL); return NULL; }
    d->buf = wbuf; d->mem = VK_NULL_HANDLE; d->off = 0; d->sz = bytes;
    d->next = g_dev_buf_list; d->idx = g_dev_buf_count;
    g_dev_buf_list = d; g_dev_buf_count++;
    void *dst = (void*)((uintptr_t)d->idx << 48);
    return (float *)dst;
}

// ---------------------------------------------------------------------------
// DEVICE MEMORY
// ---------------------------------------------------------------------------

/* Synthetic device pointers: encode buffer index in bits 48-63,
 * byte offset in bits 0-47. On 64-bit systems, user-space addresses
 * use only 48 bits, so bits 48-63 are always zero for real pointers.
 * This makes our synthetic pointers distinguishable and immune to
 * pointer arithmetic corruption. */

#define DEV_PTR_MASK ((1ULL << 48) - 1)

static void *wrap_buf(VkBuffer b, VkDeviceMemory m, size_t off, size_t sz) {
    vk_dev_buf_t *d = malloc(sizeof(*d));
    if (!d) return NULL;
    d->buf = b; d->mem = m; d->off = off; d->sz = sz;
    d->next = g_dev_buf_list;
    d->idx = g_dev_buf_count;
    g_dev_buf_list = d;
    g_dev_buf_count++;
    return (void*)((uintptr_t)d->idx << 48);
}

/* Remove a vk_dev_buf_t from the global list and free it.
 * Used when a temporary device buffer is no longer needed. */
static void free_dev_buf(void *p) {
    if (!p) return;
    int idx = (int)((uintptr_t)p >> 48);
    vk_dev_buf_t **pp = &g_dev_buf_list;
    while (*pp) {
        if ((*pp)->idx == idx) {
            vk_dev_buf_t *d = *pp;
            *pp = d->next;
            g_dev_buf_count--;
            free(d);
            return;
        }
        pp = &(*pp)->next;
    }
}

/* Unwrap a device pointer to get (VkBuffer, offset).
 * Handles offset pointers from CUDA-style pointer arithmetic:
 * (float*)base + N produces an address = base + N*4 bytes.
 * We find the base vk_dev_buf_t by searching our list for an entry
 * whose address is <= the given pointer, then compute the byte offset. */
static VkBuffer unwrap_buf_offset(const void *p, VkDeviceSize *out_off) {
    uintptr_t addr = (uintptr_t)p;
    if (!addr) { *out_off = 0; return VK_NULL_HANDLE; }
    int idx = (int)(addr >> 48);
    VkDeviceSize byte_offset = addr & DEV_PTR_MASK;
    for (vk_dev_buf_t *d = g_dev_buf_list; d; d = d->next) {
        if (d->idx == idx) {
            *out_off = d->off + byte_offset;
            return d->buf;
        }
    }
    *out_off = 0;
    return VK_NULL_HANDLE;
}

/* Get the VkDeviceMemory for a buffer in the device buffer list */
static VkDeviceMemory unwrap_mem(VkBuffer target_buf) {
    for (vk_dev_buf_t *d = g_dev_buf_list; d; d = d->next) {
        if (d->buf == target_buf) return d->mem;
    }
    return VK_NULL_HANDLE;
}

static VkBuffer unwrap_buf(const void *p) {
    VkDeviceSize off;
    return unwrap_buf_offset(p, &off);
}

/* Create a VkDescriptorBufferInfo with proper offset handling */
static VkDescriptorBufferInfo desc_buf_info(const void *p) {
    VkDeviceSize off = 0;
    VkBuffer b = unwrap_buf_offset(p, &off);
    return (VkDescriptorBufferInfo){b, off, VK_WHOLE_SIZE};
}

static VkDescriptorBufferInfo desc_tensor_info(picolm_gpu_tensor_t *t) {
    return (VkDescriptorBufferInfo){t->wbuf, 0, VK_WHOLE_SIZE};
}

void *picolm_gpu_alloc_device(size_t bytes, int device) {
    if (!G.ready || device != 0 || bytes < 1) return NULL;
    VkBuffer buf; VkDeviceMemory mem;
    if (!alloc_device_local(bytes, &buf, &mem)) return NULL;
    return wrap_buf(buf, mem, 0, bytes);
}

/* Release a pointer from picolm_gpu_alloc_device(). Safe on NULL and on
 * pointers not returned by picolm_gpu_alloc_device() (no-op). The buffer and
 * its memory are destroyed, not just unlinked: callers (e.g. the
 * model_forward_prefill_gpu_impl all-logits epilogue) free per-ubatch
 * scratch immediately after use, so this must actually reclaim the GPU
 * allocation. gpuFree() synchronizes the device before freeing; do the
 * same with vkDeviceWaitIdle() before destroying the buffer. */
void picolm_gpu_free_device(void *p) {
    if (!p) return;
    int idx = (int)((uintptr_t)p >> 48);
    vk_dev_buf_t **pp = &g_dev_buf_list;
    while (*pp) {
        if ((*pp)->idx == idx) {
            vk_dev_buf_t *d = *pp;
            *pp = d->next;
            g_dev_buf_count--;
            if (G.ready && d->mem != VK_NULL_HANDLE) {
                vkDeviceWaitIdle(G.dev);
                vkDestroyBuffer(G.dev, d->buf, NULL);
                vkFreeMemory(G.dev, d->mem, NULL);
            }
            free(d);
            return;
        }
        pp = &(*pp)->next;
    }
}

int picolm_gpu_device_memset(void *dev_ptr, int value, size_t bytes, int device) {
    if (!G.ready || !dev_ptr || bytes < 1 || device != 0) return 0;
    VkBuffer buf = unwrap_buf(dev_ptr);
    if (!buf) return 0;
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkResetCommandBuffer(G.cmd_xfer, 0);
    vkBeginCommandBuffer(G.cmd_xfer, &begin);
    vkCmdFillBuffer(G.cmd_xfer, buf, 0, VK_WHOLE_SIZE, (uint32_t)value);
    vkEndCommandBuffer(G.cmd_xfer);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
    vkResetFences(G.dev, 1, &G.fence_xfer);
    vkQueueSubmit(G.queue, 1, &si, G.fence_xfer);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    return 1;
}

void *picolm_gpu_upload_int(const int *host, size_t n, int device) {
    if (!G.ready || !host || n == 0 || device != 0) return NULL;
    size_t bytes = n * sizeof(int);
    void *dst = picolm_gpu_alloc_device(bytes, device);
    if (!dst) return NULL;
    if (!picolm_gpu_memcpy_async(dst, host, bytes, 1, device)) {
        vk_dev_buf_t *d = (vk_dev_buf_t *)dst;
        vkDestroyBuffer(G.dev, d->buf, NULL);
        vkFreeMemory(G.dev, d->mem, NULL);
        free(d);
        return NULL;
    }
    picolm_gpu_sync(device);
    return dst;
}

// ---------------------------------------------------------------------------
// STAGING BUFFER + MEMCPY
// ---------------------------------------------------------------------------

static int staging_ensure(size_t bytes) {
    if (G.staging_cap >= bytes) return 1;
    // Destroy in reverse order: unmap, free mem, destroy buf
    if (G.staging_ptr) vkUnmapMemory(G.dev, G.staging_mem);
    if (G.staging_mem) { vkFreeMemory(G.dev, G.staging_mem, NULL); G.staging_mem = VK_NULL_HANDLE; }
    if (G.staging_buf) { vkDestroyBuffer(G.dev, G.staging_buf, NULL); G.staging_buf = VK_NULL_HANDLE; }
    G.staging_ptr = NULL; G.staging_cap = 0;

    VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
        .size = bytes, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT |
                    VK_BUFFER_USAGE_TRANSFER_SRC_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT,
        .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
    if (vkCreateBuffer(G.dev, &bi, NULL, &G.staging_buf) != VK_SUCCESS) return 0;
    VkMemoryRequirements req;
    vkGetBufferMemoryRequirements(G.dev, G.staging_buf, &req);
    VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
        .allocationSize = req.size, .memoryTypeIndex = G.memtype_staging};
    if (vkAllocateMemory(G.dev, &ai, NULL, &G.staging_mem) != VK_SUCCESS) {
        vkDestroyBuffer(G.dev, G.staging_buf, NULL); G.staging_buf = VK_NULL_HANDLE; return 0;
    }
    vkBindBufferMemory(G.dev, G.staging_buf, G.staging_mem, 0);
    VkResult mr = vkMapMemory(G.dev, G.staging_mem, 0, VK_WHOLE_SIZE, 0, &G.staging_ptr);
    if (mr != VK_SUCCESS) { vkFreeMemory(G.dev, G.staging_mem, NULL); vkDestroyBuffer(G.dev, G.staging_buf, NULL); G.staging_mem = VK_NULL_HANDLE; G.staging_buf = VK_NULL_HANDLE; return 0; }
    G.staging_cap = bytes;
    return 1;
}

int picolm_gpu_memcpy(void *dst, const void *src, size_t bytes, int dir, int device) {
    if (!G.ready || !dst || !src || bytes < 1 || device != 0) return 0;
    if (!picolm_gpu_memcpy_async(dst, src, bytes, dir, device)) return 0;
    return picolm_gpu_sync(device);
}

int picolm_gpu_memcpy_async(void *dst, const void *src, size_t bytes, int dir, int device) {
    if (!G.ready || !dst || !src || bytes < 1 || device != 0) return 0;
    if (dir == 1) { /* H2D: try direct mapped write first, fall back to staging */
        VkDeviceSize dst_off = 0;
        VkBuffer dst_buf = unwrap_buf_offset(dst, &dst_off);
        if (!dst_buf) return 0;
        /* Try direct mapped write for HOST_VISIBLE memory (pipeline buffers on KAVERI use memtype 3) */
        {
            vk_dev_buf_t *db = NULL;
            for (vk_dev_buf_t *d = g_dev_buf_list; d; d = d->next) {
                if (d->buf == dst_buf) { db = d; break; }
            }
            if (db) {
                void *m = NULL;
                if (vkMapMemory(G.dev, db->mem, db->off + dst_off, bytes, 0, &m) == VK_SUCCESS) {
                    memcpy(m, src, bytes);
                    vkUnmapMemory(G.dev, db->mem);
                    return 1;
                }
            }
        }
        /* Fall back to staging buffer */
        if (!staging_ensure(bytes)) return 0;
        memcpy(G.staging_ptr, src, bytes);
        /* RADV KAVERI WA: vkFlushMappedMemoryRanges is ineffective for 
         * memtype 3 (unified). Workaround: unmap+remap to push CPU writes 
         * to the GPU-visible side of unified memory. */
        vkUnmapMemory(G.dev, G.staging_mem);
        { VkResult mr = vkMapMemory(G.dev, G.staging_mem, 0, VK_WHOLE_SIZE, 0, &G.staging_ptr);
          if (mr != VK_SUCCESS) { fprintf(stderr, "[VK] staging remap H2D failed: %d\n", (int)mr); return 0; } }
        /* Ensure prior xfer is done before reusing cmd_xfer */
        vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
        VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkResetCommandBuffer(G.cmd_xfer, 0);
        vkBeginCommandBuffer(G.cmd_xfer, &begin);
        VkBufferCopy bc = {0, dst_off, bytes};
        vkCmdCopyBuffer(G.cmd_xfer, G.staging_buf, dst_buf, 1, &bc);
        vkEndCommandBuffer(G.cmd_xfer);
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
        vkResetFences(G.dev, 1, &G.fence_xfer);
        vkQueueSubmit(G.queue, 1, &si, G.fence_xfer);
        return 1;
    }
    if (dir == -1) { /* D2H via staging */
        if (!staging_ensure(bytes)) return 0;
        VkDeviceSize src_off = 0;
        VkBuffer src_buf = unwrap_buf_offset(src, &src_off);
        if (!src_buf) return 0;
        /* If in a batch, flush it first so GPU has executed the dispatches */
        if (G.in_batch) picolm_gpu_batch_end(0);
        /* Now wait on both fences: fence_dev for compute completion, fence_xfer for xfer completion */
        vk_fence_wait_timeout(G.dev, G.fence_dev, 10ULL*1000*1000*1000);
        vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
        VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkResetCommandBuffer(G.cmd_xfer, 0);
        vkBeginCommandBuffer(G.cmd_xfer, &begin);
        VkBufferCopy bc = {src_off, 0, bytes};
        vkCmdCopyBuffer(G.cmd_xfer, src_buf, G.staging_buf, 1, &bc);
        vkEndCommandBuffer(G.cmd_xfer);
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
            .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
        vkResetFences(G.dev, 1, &G.fence_xfer);
        vkQueueSubmit(G.queue, 1, &si, G.fence_xfer);
        vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
        /* RADV KAVERI bug: COHERENT mapping not flushed after GPU write.
         * Workaround: unmap + remap to force CPU cache invalidation. */
        vkUnmapMemory(G.dev, G.staging_mem);
        VkResult mr = vkMapMemory(G.dev, G.staging_mem, 0, VK_WHOLE_SIZE, 0, &G.staging_ptr);
        if (mr != VK_SUCCESS) {
            fprintf(stderr, "[VK] staging remap failed: %d\n", (int)mr);
            return 0;
        }
        memcpy(dst, G.staging_ptr, bytes);
        return 1;
    }
    if (dir == 0) { /* D2D copy via vkCmdCopyBuffer */
        VkDeviceSize src_off = 0;
        VkBuffer src_buf = unwrap_buf_offset(src, &src_off);
        VkDeviceSize dst_off = 0;
        VkBuffer dst_buf = unwrap_buf_offset(dst, &dst_off);
        if (!src_buf || !dst_buf) return 0;

        /* Inline VK_BATCH_DISPATCH_PRE */
        if (!G.in_batch) {
            vk_fence_wait_timeout(G.dev, G.fence_dev, 10ULL*1000*1000*1000);
            VkCommandBufferBeginInfo _vb = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
            vkResetCommandBuffer(G.cmd_dev, 0);
            vkBeginCommandBuffer(G.cmd_dev, &_vb);
            G.bound_pipe = VK_NULL_HANDLE;
        }
        /* Barrier: compute shader write -> transfer read.
         * Scoped to the copied region only (not whole buffer).
         * This manifested as wrong K/V values for GPT-2 fused QKV split. */
        { VkBufferMemoryBarrier mb = {
            .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
            .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
            .dstAccessMask = VK_ACCESS_TRANSFER_READ_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
            .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
            .buffer = src_buf, .offset = src_off, .size = (VkDeviceSize)bytes,
        };
        vkCmdPipelineBarrier(G.cmd_dev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
            VK_PIPELINE_STAGE_TRANSFER_BIT, 0, 0, NULL, 1, &mb, 0, NULL);
        }
        VkBufferCopy bc = {src_off, dst_off, bytes};
        vkCmdCopyBuffer(G.cmd_dev, src_buf, dst_buf, 1, &bc);
        /* Inline VK_BATCH_DISPATCH_POST */
        if (!G.in_batch) {
            vkEndCommandBuffer(G.cmd_dev);
            VkSubmitInfo _vsi = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
                .commandBufferCount = 1, .pCommandBuffers = &G.cmd_dev};
            vkResetFences(G.dev, 1, &G.fence_dev);
            vkQueueSubmit(G.queue, 1, &_vsi, G.fence_dev);
            vk_fence_wait_timeout(G.dev, G.fence_dev, 10ULL*1000*1000*1000);
        }
        return 1;
    }
    return 0;
}

float *picolm_gpu_staging_host(int device, size_t bytes) {
    if (!G.ready || device != 0) return NULL;
    if (!staging_ensure(bytes)) return NULL;
    return (float *)G.staging_ptr;
}

int picolm_gpu_sync(int device) {
    if (!G.ready || device != 0) return 0;
    if (G.in_batch) picolm_gpu_batch_end(device);
    vk_fence_wait_timeout(G.dev, G.fence_dev, 5ULL*1000*1000*1000);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 5ULL*1000*1000*1000);
    return 1;
}

// ---------------------------------------------------------------------------
// PHASE 1: SINGLE COMMAND BUFFER (batch begin/end)
// ---------------------------------------------------------------------------
// All dispatch functions within a batch record into a single command buffer.
// One submit + one fence wait at the end. Eliminates ~470 CPU<->GPU round-trips.

// Helper: if NOT in batch, do fence_wait + reset + begin on cmd_dev
#define VK_BATCH_DISPATCH_PRE() do { \
    if (!G.in_batch) { \
        vk_fence_wait_timeout(G.dev, G.fence_dev, 10ULL*1000*1000*1000); \
        VkCommandBufferBeginInfo _vb = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO}; \
        vkResetCommandBuffer(G.cmd_dev, 0); \
        vkBeginCommandBuffer(G.cmd_dev, &_vb); \
        G.bound_pipe = VK_NULL_HANDLE; \
    } \
} while(0)

// Conditional pipeline bind: skip if already bound to the same pipeline.
// Saves ~1500+ vkCmdBindPipeline calls during prefill. Vulkan pipeline state is sticky.
#define VK_BATCH_BIND(pipe) do { \
    if (G.bound_pipe != (pipe)) { \
        vkCmdBindPipeline(G.cmd_dev, VK_PIPELINE_BIND_POINT_COMPUTE, (pipe)); \
        G.bound_pipe = (pipe); \
    } \
} while(0)

// Helper: if NOT in batch, do end + submit + fence_wait on cmd_dev
#define VK_BATCH_DISPATCH_POST() do { \
    if (!G.in_batch) { \
        vkEndCommandBuffer(G.cmd_dev); \
        VkSubmitInfo _vsi = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, \
            .commandBufferCount = 1, .pCommandBuffers = &G.cmd_dev}; \
        vkResetFences(G.dev, 1, &G.fence_dev); \
        vkQueueSubmit(G.queue, 1, &_vsi, G.fence_dev); \
        vk_fence_wait_timeout(G.dev, G.fence_dev, 10ULL*1000*1000*1000); \
    } \
} while(0)

// Helper: barrier between dispatches (only needed if NOT in batch, or always for safety)
// In a batch, Vulkan guarantees in-order compute shader execution on same queue.
// But we still need a memory barrier for shader_write->shader_read between
// different dispatches that share buffers.
#define VK_BATCH_BARRIER() do { \
    VkMemoryBarrier _mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER, \
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT, \
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT}; \
    vkCmdPipelineBarrier(G.cmd_dev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, \
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &_mb, 0, NULL, 0, NULL); \
    _g_barrier_cnt++; \
} while(0)

// Scoped barrier: only syncs specific buffers (read inputs).
// Forward declarations
static void _kv_d2h_copy(VkBuffer src_buf, VkDeviceSize src_off, size_t total_f32);
// buf = device pointer to sync (the buffer being READ by the next dispatch).
// sz = byte size of the region to sync (0 = full buffer).
static void _batch_barrier_buf(const void *buf, size_t sz) {
    VkBuffer b;
    VkDeviceSize off;
    unwrap_buf_offset(buf, &off);
    b = unwrap_buf(buf);
    /* Guard against BOTH a prior compute-shader write AND a prior D2D
     * transfer write (picolm_gpu_memcpy_async dir=0, e.g. GPT-2's fused
     * QKV split). CUDA/HIP get this ordering for free via stream
     * semantics; Vulkan does not -- a transfer-write-then-shader-read
     * with no TRANSFER stage in the barrier is a real, silent race. */
    VkBufferMemoryBarrier bm = {
        .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
        .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
        .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
        .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
        .buffer = b, .offset = off,
        .size = sz > 0 ? sz : VK_WHOLE_SIZE
    };
    vkCmdPipelineBarrier(G.cmd_dev,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
        0, NULL, 1, &bm, 0, NULL);
    _g_barrier_cnt++;
}

// Scoped barrier: sync 2 buffers in a single vkCmdPipelineBarrier call.
static void _batch_barrier_buf2(const void *buf1, size_t sz1, const void *buf2, size_t sz2) {
    VkBufferMemoryBarrier bm[2];
    VkBuffer b1 = unwrap_buf_offset(buf1, &bm[0].offset);
    VkBuffer b2 = unwrap_buf_offset(buf2, &bm[1].offset);
    bm[0].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    /* See _batch_barrier_buf: also guard against a prior D2D transfer
     * write, not just a prior compute-shader write. */
    bm[0].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    bm[0].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bm[0].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bm[0].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bm[0].buffer = b1;
    bm[0].size = sz1 > 0 ? sz1 : VK_WHOLE_SIZE;
    bm[1].sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER;
    bm[1].srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT;
    bm[1].dstAccessMask = VK_ACCESS_SHADER_READ_BIT;
    bm[1].srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bm[1].dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED;
    bm[1].buffer = b2;
    bm[1].size = sz2 > 0 ? sz2 : VK_WHOLE_SIZE;
    vkCmdPipelineBarrier(G.cmd_dev,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
        VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
        0, NULL, 2, bm, 0, NULL);
    _g_barrier_cnt++;
}

// Timestamp write helper (no-op if timestamps not supported)
void picolm_gpu_ts_write(const char *label) {
    if (!G.ts_supported || !getenv("PICOLM_VK_TS") || G.ts_write_idx >= PICOLM_VK_TS_SLOTS - 1) return;
    vkCmdWriteTimestamp(G.cmd_dev, VK_PIPELINE_STAGE_ALL_COMMANDS_BIT, G.ts_query, G.ts_write_idx);
    fprintf(stderr, "[VK-TS] slot %d: %s\n", G.ts_write_idx, label);
    G.ts_write_idx++;
}

static struct timespec _batch_start_ts;

int picolm_gpu_batch_begin(int device) {
    if (!G.ready || device != 0) return 0;
    if (G.in_batch) return 0;  // already in a batch
    _g_dispatch_cnt = 0; _g_barrier_cnt = 0;
    G.ts_write_idx = 0;
    // Wait for any prior dev/xfer work to complete before starting
    vk_fence_wait_timeout(G.dev, G.fence_dev, 10ULL*1000*1000*1000);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkResetCommandBuffer(G.cmd_dev, 0);
    vkBeginCommandBuffer(G.cmd_dev, &begin);
    picolm_gpu_ts_write("BATCH_START");
    clock_gettime(CLOCK_MONOTONIC, &_batch_start_ts);
    G.in_batch = 1;
    return 1;
}

int picolm_gpu_batch_end(int device) {
    if (!G.ready || device != 0 || !G.in_batch) return 0;
    picolm_gpu_ts_write("BATCH_END");
    if (getenv("PICOLM_VK_STATS")) {
        fprintf(stderr, "[VK] batch stats: %d dispatches, %d barriers\n", _g_dispatch_cnt, _g_barrier_cnt);
    }
    VkResult r = vkEndCommandBuffer(G.cmd_dev);
    if (r != VK_SUCCESS) {
        fprintf(stderr, "[VK] batch_end: vkEndCommandBuffer failed: %d\n", (int)r);
        G.in_batch = 0;
        return 0;
    }
    /* Measure CPU-side command recording time vs submit+fence time */
    struct timespec ts_submit, ts_post;
    double record_ms = 0;
    { struct timespec ts_now; clock_gettime(CLOCK_MONOTONIC, &ts_now);
      record_ms = (ts_now.tv_sec - _batch_start_ts.tv_sec) * 1000.0 + (ts_now.tv_nsec - _batch_start_ts.tv_nsec) / 1e6; }

    clock_gettime(CLOCK_MONOTONIC, &ts_submit);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO,
        .commandBufferCount = 1, .pCommandBuffers = &G.cmd_dev};
    vkResetFences(G.dev, 1, &G.fence_dev);
    VKCHECK(vkQueueSubmit(G.queue, 1, &si, G.fence_dev), "queueSubmit batch_end");
    vk_fence_wait_timeout(G.dev, G.fence_dev, 10ULL*1000*1000*1000);
    // KAVERI/RADV: also wait fence_xfer to prevent stale H2D/D2H data
    // from prior staging transfers corrupting subsequent compute.
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    clock_gettime(CLOCK_MONOTONIC, &ts_post);
    double submit_fence_ms = (ts_post.tv_sec - ts_submit.tv_sec) * 1000.0 + (ts_post.tv_nsec - ts_submit.tv_nsec) / 1e6;
    double total_ms = record_ms + submit_fence_ms;

    if (getenv("PICOLM_VK_STATS") || getenv("PICOLM_VK_LATENCY")) {
        fprintf(stderr, "[VK] batch: %d dispatches, %d barriers, %.1f ms record + %.1f ms submit+fence = %.1f ms total\n",
                _g_dispatch_cnt, _g_barrier_cnt, record_ms, submit_fence_ms, total_ms);
    }

    // Read back timestamps (compute deltas between adjacent slots)
    if (G.ts_supported && getenv("PICOLM_VK_TS") && G.ts_write_idx > 0) {
        uint64_t timestamps[PICOLM_VK_TS_SLOTS];
        int n_ts = G.ts_write_idx; // number of written slots (0-based index of last write)
        if (n_ts >= PICOLM_VK_TS_SLOTS) n_ts = PICOLM_VK_TS_SLOTS - 1;
        if (vkGetQueryPoolResults(G.dev, G.ts_query, 0, n_ts,
                (size_t)n_ts * sizeof(uint64_t), timestamps, 8, VK_QUERY_RESULT_64_BIT) == VK_SUCCESS) {
            for (int i = 1; i < n_ts; i++) {
                double total_ms = (timestamps[i] - timestamps[0]) * G.ts_period / 1e9;
                double delta_ms = (timestamps[i] - timestamps[i-1]) * G.ts_period / 1e9;
                fprintf(stderr, "[VK-TS] slot %3d: total=%.2f ms, delta=%.3f ms\n", i, total_ms, delta_ms);
            }
        }
    }

    G.in_batch = 0;
    return 1;
}
// ---------------------------------------------------------------------------
// PIPELINE ALLOCATION
// ---------------------------------------------------------------------------

int picolm_gpu_pipeline_alloc(int dim, int q_dim, int kv_dim,
                               int ffn_hidden, int vocab_size, int device) {
    if (!G.ready || device != 0) return 0;
    if (G.pipe_ready) return 1;
    size_t db = (size_t)dim * sizeof(float);
    size_t qb = (size_t)q_dim * sizeof(float);
    size_t kvb = (size_t)kv_dim * sizeof(float);
    size_t fb = (size_t)ffn_hidden * sizeof(float);
    int ok = 1;
    size_t total = 2*db + 2*qb + 2*kvb + 2*fb;
    fprintf(stderr, "[VK] pipeline_alloc: dim=%d q=%d kv=%d ffn=%d total=%zu KB\n",
            dim, q_dim, kv_dim, ffn_hidden, total/1024);
    #define AP(name, sz) do { if (!alloc_device_local((sz), &G.pipe_##name, &G.pipe_##name##_m)) ok = 0; } while(0)
    AP(x, db); AP(xb, db); AP(q, qb); AP(k, kvb); AP(v, kvb);
    AP(attn_out, qb); AP(ffn_norm, db); AP(gate, fb); AP(up, fb);
    #undef AP
    if (!ok) { fprintf(stderr, "[VK] pipeline_alloc: FAILED\n"); picolm_gpu_pipeline_free(); return 0; }
    G.pipe_ready = 1;
    G.pipe_dim = dim; G.pipe_q_dim = q_dim;
    G.pipe_kv_dim = kv_dim; G.pipe_ffn_hidden = ffn_hidden;
    /* Create cached vk_dev_buf_t* wrappers for all pipe accessors */
    G.pipe_x_d = wrap_buf(G.pipe_x, G.pipe_x_m, 0, db);
    G.pipe_xb_d = wrap_buf(G.pipe_xb, G.pipe_xb_m, 0, db);
    G.pipe_q_d = wrap_buf(G.pipe_q, G.pipe_q_m, 0, qb);
    G.pipe_k_d = wrap_buf(G.pipe_k, G.pipe_k_m, 0, kvb);
    G.pipe_v_d = wrap_buf(G.pipe_v, G.pipe_v_m, 0, kvb);
    G.pipe_attn_out_d = wrap_buf(G.pipe_attn_out, G.pipe_attn_out_m, 0, qb);
    G.pipe_ffn_norm_d = wrap_buf(G.pipe_ffn_norm, G.pipe_ffn_norm_m, 0, db);
    G.pipe_gate_d = wrap_buf(G.pipe_gate, G.pipe_gate_m, 0, fb);
    G.pipe_up_d = wrap_buf(G.pipe_up, G.pipe_up_m, 0, fb);
    fprintf(stderr, "[VK] pipeline_alloc: OK\n");
    return 1;
}

int picolm_gpu_pipeline_batch_alloc(int dim, int q_dim, int kv_dim,
                                     int ffn_hidden, int xb_stride,
                                     int max_seq_len, int device) {
    if (!G.ready || device != 0) return 0;
    if (G.pipe_b_ready) return 1;
    size_t bsz = (size_t)max_seq_len;
    (void)dim;
    size_t qb = bsz * q_dim * sizeof(float);
    size_t xb = bsz * xb_stride * sizeof(float);
    size_t kvb = bsz * kv_dim * sizeof(float);
    size_t fb = bsz * ffn_hidden * sizeof(float);
    size_t total = 2*xb + 2*qb + 2*kvb + 2*fb;
    fprintf(stderr, "[VK] pipeline_batch_alloc: ubatch=%d stride=%d total=%zu MB\n",
            max_seq_len, xb_stride, total/(1024*1024));
    int ok = 1;
    #define APB(name, sz) do { if (!alloc_device_local((sz), &G.pipe_##name##_b, &G.pipe_##name##_b_m)) ok = 0; } while(0)
    APB(x, xb); APB(xb, xb); APB(q, qb); APB(k, kvb); APB(v, kvb);
    APB(attn_out, qb); APB(ffn_norm, xb); APB(gate, fb); APB(up, fb);
    /* Logits buffer: vocab_size floats, allocated per-model in pipeline_alloc */
    #undef APB
    if (!ok) { fprintf(stderr, "[VK] pipeline_batch_alloc: FAILED\n"); return 0; }
    G.pipe_b_ready = 1;
    G.pipe_b_max_seq_len = max_seq_len;
    G.pipe_b_xb_stride = xb_stride;
    /* Cached wrappers for batch pipes */
    G.pipe_x_b_d = wrap_buf(G.pipe_x_b, G.pipe_x_b_m, 0, xb);
    G.pipe_xb_b_d = wrap_buf(G.pipe_xb_b, G.pipe_xb_b_m, 0, xb);
    G.pipe_q_b_d = wrap_buf(G.pipe_q_b, G.pipe_q_b_m, 0, qb);
    G.pipe_k_b_d = wrap_buf(G.pipe_k_b, G.pipe_k_b_m, 0, kvb);
    G.pipe_v_b_d = wrap_buf(G.pipe_v_b, G.pipe_v_b_m, 0, kvb);
    // Map pipe buffers for direct CPU readback (works on llvmpipe/RADV where memtype is host-visible)
    G.pipe_k_b_mapped = NULL; G.pipe_v_b_mapped = NULL;
    VkResult mr;
    mr = vkMapMemory(G.dev, G.pipe_k_b_m, 0, kvb, 0, &G.pipe_k_b_mapped);
    if (mr != VK_SUCCESS) G.pipe_k_b_mapped = NULL;
    mr = vkMapMemory(G.dev, G.pipe_v_b_m, 0, kvb, 0, &G.pipe_v_b_mapped);
    if (mr != VK_SUCCESS) G.pipe_v_b_mapped = NULL;
    mr = vkMapMemory(G.dev, G.pipe_x_b_m, 0, xb, 0, &G.pipe_x_b_mapped);
    if (mr != VK_SUCCESS) { G.pipe_x_b_mapped = NULL; }
    G.pipe_attn_out_b_d = wrap_buf(G.pipe_attn_out_b, G.pipe_attn_out_b_m, 0, qb);
    G.pipe_ffn_norm_b_d = wrap_buf(G.pipe_ffn_norm_b, G.pipe_ffn_norm_b_m, 0, xb);
    G.pipe_gate_b_d = wrap_buf(G.pipe_gate_b, G.pipe_gate_b_m, 0, fb);
    G.pipe_up_b_d = wrap_buf(G.pipe_up_b, G.pipe_up_b_m, 0, fb);
    G.pipe_logits_d = NULL; /* allocated lazily */
    fprintf(stderr, "[VK] pipeline_batch_alloc: OK\n");
    return 1;
}

void picolm_gpu_pipeline_free(void) {
    if (!G.ready) return;
    /* Free cached wrappers (don't remove from list to keep offset lookup valid) */
    if (G.pipe_ready) {
        free_dev_buf(G.pipe_x_d); free_dev_buf(G.pipe_xb_d); free_dev_buf(G.pipe_q_d); free_dev_buf(G.pipe_k_d); free_dev_buf(G.pipe_v_d);
        free_dev_buf(G.pipe_attn_out_d); free_dev_buf(G.pipe_ffn_norm_d); free_dev_buf(G.pipe_gate_d); free_dev_buf(G.pipe_up_d);
        G.pipe_x_d = G.pipe_xb_d = G.pipe_q_d = G.pipe_k_d = G.pipe_v_d = NULL;
        G.pipe_attn_out_d = G.pipe_ffn_norm_d = G.pipe_gate_d = G.pipe_up_d = NULL;
    }
    if (G.pipe_b_ready) {
        free_dev_buf(G.pipe_x_b_d); free_dev_buf(G.pipe_xb_b_d); free_dev_buf(G.pipe_q_b_d); free_dev_buf(G.pipe_k_b_d); free_dev_buf(G.pipe_v_b_d);
        free_dev_buf(G.pipe_attn_out_b_d); free_dev_buf(G.pipe_ffn_norm_b_d); free_dev_buf(G.pipe_gate_b_d); free_dev_buf(G.pipe_up_b_d);
        G.pipe_x_b_d = G.pipe_xb_b_d = G.pipe_q_b_d = G.pipe_k_b_d = G.pipe_v_b_d = NULL;
        G.pipe_attn_out_b_d = G.pipe_ffn_norm_b_d = G.pipe_gate_b_d = G.pipe_up_b_d = NULL;
        if (G.pipe_logits_mapped) { vkUnmapMemory(G.dev, G.pipe_logits_m); G.pipe_logits_mapped = NULL; }
        if (G.pipe_logits_d) { free_dev_buf(G.pipe_logits_d); G.pipe_logits_d = NULL; }
        if (G.pipe_logits_buf) { vkDestroyBuffer(G.dev, G.pipe_logits_buf, NULL); vkFreeMemory(G.dev, G.pipe_logits_m, NULL); G.pipe_logits_buf = VK_NULL_HANDLE; }
    }
    #define FB(n) do { if (G.pipe_##n) { vkDestroyBuffer(G.dev, G.pipe_##n, NULL); G.pipe_##n = VK_NULL_HANDLE; } \
        if (G.pipe_##n##_m) { vkFreeMemory(G.dev, G.pipe_##n##_m, NULL); G.pipe_##n##_m = VK_NULL_HANDLE; } } while(0)
    #define FB2(n) do { if (G.pipe_##n##_b) { vkDestroyBuffer(G.dev, G.pipe_##n##_b, NULL); G.pipe_##n##_b = VK_NULL_HANDLE; } \
        if (G.pipe_##n##_b_m) { vkFreeMemory(G.dev, G.pipe_##n##_b_m, NULL); G.pipe_##n##_b_m = VK_NULL_HANDLE; } } while(0)
    if (G.pipe_ready) { FB(x); FB(xb); FB(q); FB(k); FB(v); FB(attn_out); FB(ffn_norm); FB(gate); FB(up); }
    if (G.pipe_b_ready) { FB2(x); FB2(xb); FB2(q); FB2(k); FB2(v); FB2(attn_out); FB2(ffn_norm); FB2(gate); FB2(up); }
    G.pipe_ready = 0; G.pipe_b_ready = 0;
    #undef FB
    #undef FB2
}

int picolm_gpu_ssm_pipeline_alloc(int cd, int ssi, int nv, int device) {
    (void)cd; (void)ssi; (void)nv; (void)device; return 0;
}

int picolm_gpu_pipeline_logits_alloc(size_t bytes, int device) {
    if (!G.ready || device != 0 || bytes < 1) return 0;
    if (G.pipe_logits_d) return 1; /* already allocated */
    VkBuffer buf; VkDeviceMemory mem;
    void *ptr = NULL;
    /* Must use HOST_VISIBLE memory for mapped readback */
    if (!alloc_hostvis(bytes, &buf, &mem, &ptr)) return 0;
    G.pipe_logits_buf = buf; G.pipe_logits_m = mem;
    G.pipe_logits_d = wrap_buf(buf, mem, 0, bytes);
    G.pipe_logits_mapped = ptr;
    return G.pipe_logits_d ? 1 : 0;
}

int picolm_gpu_prealloc_q8(size_t mxq, size_t mxd, int device) {
    if (!G.ready || device != 0) return 0;
    if (mxq > G.q8_xq_cap) {
        if (G.q8_xq_buf) { vkDestroyBuffer(G.dev, G.q8_xq_buf, NULL); G.q8_xq_buf = VK_NULL_HANDLE; }
        if (G.q8_xq_mem) { vkFreeMemory(G.dev, G.q8_xq_mem, NULL); G.q8_xq_mem = VK_NULL_HANDLE; }
        if (G.q8_xq_d) { free_dev_buf(G.q8_xq_d); G.q8_xq_d = NULL; }
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = mxq, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
        if (vkCreateBuffer(G.dev, &bi, NULL, &G.q8_xq_buf) != VK_SUCCESS) return 0;
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(G.dev, G.q8_xq_buf, &req);
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size, .memoryTypeIndex = G.memtype_local};
        if (vkAllocateMemory(G.dev, &ai, NULL, &G.q8_xq_mem) != VK_SUCCESS) return 0;
        vkBindBufferMemory(G.dev, G.q8_xq_buf, G.q8_xq_mem, 0);
        G.q8_xq_cap = mxq;
        G.q8_xq_d = wrap_buf(G.q8_xq_buf, G.q8_xq_mem, 0, mxq);
    }
    if (mxd > G.q8_xd_cap) {
        if (G.q8_xd_buf) { vkDestroyBuffer(G.dev, G.q8_xd_buf, NULL); G.q8_xd_buf = VK_NULL_HANDLE; }
        if (G.q8_xd_mem) { vkFreeMemory(G.dev, G.q8_xd_mem, NULL); G.q8_xd_mem = VK_NULL_HANDLE; }
        if (G.q8_xd_d) { free_dev_buf(G.q8_xd_d); G.q8_xd_d = NULL; }
        VkBufferCreateInfo bi = {.sType = VK_STRUCTURE_TYPE_BUFFER_CREATE_INFO,
            .size = mxd, .usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT,
            .sharingMode = VK_SHARING_MODE_EXCLUSIVE};
        if (vkCreateBuffer(G.dev, &bi, NULL, &G.q8_xd_buf) != VK_SUCCESS) return 0;
        VkMemoryRequirements req; vkGetBufferMemoryRequirements(G.dev, G.q8_xd_buf, &req);
        VkMemoryAllocateInfo ai = {.sType = VK_STRUCTURE_TYPE_MEMORY_ALLOCATE_INFO,
            .allocationSize = req.size, .memoryTypeIndex = G.memtype_local};
        if (vkAllocateMemory(G.dev, &ai, NULL, &G.q8_xd_mem) != VK_SUCCESS) return 0;
        vkBindBufferMemory(G.dev, G.q8_xd_buf, G.q8_xd_mem, 0);
        G.q8_xd_cap = mxd;
        G.q8_xd_d = wrap_buf(G.q8_xd_buf, G.q8_xd_mem, 0, mxd);
    }
    return 1;
}
// ---------------------------------------------------------------------------
// PIPELINE BUFFER ACCESSORS
// ---------------------------------------------------------------------------

float *picolm_gpu_pipe_x(int d) { return (d==0&&G.pipe_ready)?(float*)G.pipe_x_d:NULL; }
float *picolm_gpu_pipe_xb(int d) { return (d==0&&G.pipe_ready)?(float*)G.pipe_xb_d:NULL; }
float *picolm_gpu_pipe_q(int d) { return (d==0&&G.pipe_ready)?(float*)G.pipe_q_d:NULL; }
float *picolm_gpu_pipe_k(int d) { return (d==0&&G.pipe_ready)?(float*)G.pipe_k_d:NULL; }
float *picolm_gpu_pipe_v(int d) { return (d==0&&G.pipe_ready)?(float*)G.pipe_v_d:NULL; }
float *picolm_gpu_pipe_attn_out(int d) { return (d==0&&G.pipe_ready)?(float*)G.pipe_attn_out_d:NULL; }
float *picolm_gpu_pipe_ffn_norm(int d) { return (d==0&&G.pipe_ready)?(float*)G.pipe_ffn_norm_d:NULL; }
float *picolm_gpu_pipe_gate(int d) { return (d==0&&G.pipe_ready)?(float*)G.pipe_gate_d:NULL; }
float *picolm_gpu_pipe_up(int d) { return (d==0&&G.pipe_ready)?(float*)G.pipe_up_d:NULL; }
float *picolm_gpu_pipe_x_b(int d) { return (d==0&&G.pipe_b_ready)?(float*)G.pipe_x_b_d:NULL; }
float *picolm_gpu_pipe_xb_b(int d) { return (d==0&&G.pipe_b_ready)?(float*)G.pipe_xb_b_d:NULL; }
float *picolm_gpu_pipe_q_b(int d) { return (d==0&&G.pipe_b_ready)?(float*)G.pipe_q_b_d:NULL; }
float *picolm_gpu_pipe_k_b(int d) { return (d==0&&G.pipe_b_ready)?(float*)G.pipe_k_b_d:NULL; }
float *picolm_gpu_pipe_v_b(int d) { return (d==0&&G.pipe_b_ready)?(float*)G.pipe_v_b_d:NULL; }
float *picolm_gpu_pipe_attn_out_b(int d) { return (d==0&&G.pipe_b_ready)?(float*)G.pipe_attn_out_b_d:NULL; }
void *picolm_gpu_pipe_x_b_mapped(int d) { return (d==0&&G.pipe_b_ready)?G.pipe_x_b_mapped:NULL; }

int picolm_gpu_d2h_via_mapped(void *dst, const void *src, size_t bytes, int device) {
    /* D2H via mapped memory for pipe buffers that are host-visible */
    if (!G.ready || !dst || !src || device != 0) return 0;
    VkDeviceSize off;
    VkBuffer buf = unwrap_buf_offset(src, &off);
    if (!buf) return 0;
    /* Check if this buffer has a mapped pointer */
    void *mapped = NULL;
    VkDeviceMemory mem = VK_NULL_HANDLE;
    if (buf == G.pipe_x_b) { mapped = G.pipe_x_b_mapped; mem = G.pipe_x_b_m; }
    if (!mapped || !mem) return 0;
    /* Invalidate for CPU read */
    VkMappedMemoryRange inv = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = mem, .offset = 0, .size = VK_WHOLE_SIZE};
    vkInvalidateMappedMemoryRanges(G.dev, 1, &inv);
    memcpy(dst, (const char*)mapped + off, bytes);
    return 1;
}
float *picolm_gpu_pipe_ffn_norm_b(int d) { return (d==0&&G.pipe_b_ready)?(float*)G.pipe_ffn_norm_b_d:NULL; }
float *picolm_gpu_pipe_gate_b(int d) { return (d==0&&G.pipe_b_ready)?(float*)G.pipe_gate_b_d:NULL; }
float *picolm_gpu_pipe_up_b(int d) { return (d==0&&G.pipe_b_ready)?(float*)G.pipe_up_b_d:NULL; }
float *picolm_gpu_ssm_qkv_raw(int d) { (void)d; return NULL; }
float *picolm_gpu_ssm_conv_out(int d) { (void)d; return NULL; }
float *picolm_gpu_ssm_xb2(int d) { (void)d; return NULL; }
float *picolm_gpu_ssm_xb2_remap(int d) { (void)d; return NULL; }
float *picolm_gpu_ssm_v_remap(int d) { (void)d; return NULL; }
float *picolm_gpu_ssm_alpha_raw(int d) { (void)d; return NULL; }
float *picolm_gpu_ssm_beta_raw(int d) { (void)d; return NULL; }
float *picolm_gpu_ssm_gate_exp(int d) { (void)d; return NULL; }
float *picolm_gpu_ssm_beta(int d) { (void)d; return NULL; }
float *picolm_gpu_ssm_output(int d) { (void)d; return NULL; }
float *picolm_gpu_ssm_final_output(int d) { (void)d; return NULL; }
uint16_t *picolm_gpu_kv_k_dev(int d) { return (d==0&&G.kv_k_d)?(uint16_t*)G.kv_k_d:NULL; }
uint16_t *picolm_gpu_kv_v_dev(int d) { return (d==0&&G.kv_v_d)?(uint16_t*)G.kv_v_d:NULL; }

// ---------------------------------------------------------------------------
// MATMUL DEV - device-native
// ---------------------------------------------------------------------------

static int _matmul_dev_skip_cnt = 0;
/* Device-native quantize F32->Q8_0. Dispatches quantize kernel on cmd_dev. */
static int _quantize_dev(const float *x_dev, int I, int S, int x_stride) {
    if (!G.shader_quantize) return 0;
    int n_blocks = (I + 31) / 32;
    int S_padded = (S + 15) & ~15;
    size_t xq_bytes = (size_t)S_padded * I;     // int8 packed as uint32: S*I bytes
    size_t xd_bytes = (size_t)S_padded * n_blocks * sizeof(float);
    if (!picolm_gpu_prealloc_q8(xq_bytes, xd_bytes, 0)) return 0;

    VkDescriptorBufferInfo bi[3] = {
        desc_buf_info(x_dev),
        desc_buf_info(G.q8_xq_d),
        desc_buf_info(G.q8_xd_d)
    };
    typedef struct { int I, S, x_stride; } PC_Q;
    PC_Q pc = {I, S, x_stride};
    VK_BATCH_BIND(G.pipe_quantize);
    push_desc(G.cmd_dev, 3, bi);
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    vkCmdDispatch(G.cmd_dev, (uint32_t)n_blocks, (uint32_t)S, 1);
    _g_dispatch_cnt++;

    return 1;
}

/* Device-native Q8xQ8 matmul. Dispatches q8_q8 kernel on cmd_dev.
 * Caller MUST have already inserted a barrier making q8_xq/q8_xd visible. */
static int _q8q8_matmul_dev(picolm_gpu_tensor_t *t, float *y_dev, int S, int y_stride) {
    if (!G.shader_q8q8) return 0;
    int n_blocks = t->I / 32;
    if (n_blocks < 1 || t->I % 32 != 0) return 0;
    VkDescriptorBufferInfo bi[4] = {
        desc_buf_info(G.q8_xq_d),   // xq (uint32-packed int8)
        desc_buf_info(G.q8_xd_d),   // xd (float deltas)
        {t->wbuf, 0, VK_WHOLE_SIZE}, // weights
        desc_buf_info(y_dev)        // output
    };
    typedef struct { int I, S, O, rowWords, y_stride; } PC_Q8;
    PC_Q8 pc = {t->I, S, t->O, (int)t->row_words, y_stride};
    VK_BATCH_BIND(G.pipe_q8q8);
    push_desc(G.cmd_dev, 4, bi);
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    // Dispatch (O+63)/64 workgroups, each with 64 threads (local_size_x=64)
    // Each workgroup computes up to 64 output rows.
    vkCmdDispatch(G.cmd_dev, (uint32_t)((t->O + 63) / 64), (uint32_t)S, 1);
    _g_dispatch_cnt++;
    return 1;
}

int picolm_gpu_matmul_dev(picolm_gpu_tensor_t *t, float *y_dev, const float *x_dev,
                           int S, int device, int y_stride, int x_stride) {
    if (!G.ready || !t || device != 0 || S < 1) return 0;
    if (t->I < 64 || t->O < 32) {
        if (_matmul_dev_skip_cnt++ < 3) fprintf(stderr, "[VK] matmul_dev skip: I=%d O=%d (need >=64/32)\n", t->I, t->O);
        return 0;
    }
    /* STRIDE SAFETY CHECK: If S>1 and stride==0, default to I/O (contiguous).
     * This is CORRECT when xb_stride==I (e.g. SmolLM2: dim=288, xb_stride=288),
     * but WRONG when xb_stride>I (e.g. GPT-2: dim=1600, xb_stride=4800).
     * Only warn when the default would be incorrect. */
    if (S > 1 && x_stride == 0) {
        x_stride = t->I;
    }
    if (S > 1 && y_stride == 0) {
        y_stride = t->O;
    }
    VkDescriptorBufferInfo xbi = desc_buf_info(x_dev), ybi = desc_buf_info(y_dev);
    if (!xbi.buffer || !ybi.buffer) return 0;

    VK_BATCH_DISPATCH_PRE();
    // Scoped barrier: only sync input buffer (x_dev)
    _batch_barrier_buf(x_dev, (size_t)t->I * (size_t)S * sizeof(float));

    int ok = 0;
    // Q8_0 fast path (quantize + q8q8) requires push descriptors.
    // Falls back to scalar matmul on platforms without push descriptors.
    if (t->qtype == GGUF_TYPE_Q8_0 && G.shader_quantize && G.shader_q8q8 && G.push_desc_supported) {
        gpu_dispatch_print("matmul_q8_dev");
        if (_quantize_dev(x_dev, t->I, S, x_stride)) {
            VkMemoryBarrier mb = {.sType = VK_STRUCTURE_TYPE_MEMORY_BARRIER,
                .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
                .dstAccessMask = VK_ACCESS_SHADER_READ_BIT};
            vkCmdPipelineBarrier(G.cmd_dev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0, 1, &mb, 0, NULL, 0, NULL);
            ok = _q8q8_matmul_dev(t, y_dev, S, y_stride);
        }
    }
    if (!ok) {
        // Dedicated shaders (avoid KAVERI hang from monolithic shader)
        #define TRY_DED_SHADER(qtype_const, name) \
            if (!ok && t->qtype == qtype_const && G.shader_##name) { \
                VkDescriptorBufferInfo bi[3] = {xbi, {t->wbuf,0,VK_WHOLE_SIZE}, ybi}; \
                VK_BATCH_BIND(G.pipe_##name); \
                push_desc(G.cmd_dev, 3, bi); \
                int pc[4] = {S, t->I, t->O, (int)t->row_words}; \
                vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, \
                                   0, sizeof(pc), pc); \
                vkCmdDispatch(G.cmd_dev, (uint32_t)((t->O + 63) / 64), (uint32_t)S, 1); \
                _g_dispatch_cnt++; ok = 1; \
                gpu_dispatch_print("matmul_" #name "_dev"); \
            }
        TRY_DED_SHADER(GGUF_TYPE_Q2_K, q2k);
        TRY_DED_SHADER(GGUF_TYPE_IQ4_NL, iq4nl);
        TRY_DED_SHADER(GGUF_TYPE_Q3_K, q3k);
        TRY_DED_SHADER(GGUF_TYPE_Q6_K, q6k);
        TRY_DED_SHADER(GGUF_TYPE_Q4_K, q4k);
        if (!ok) {
            gpu_dispatch_print("matmul_scalar_dev");
            VkDescriptorBufferInfo bi[3] = {xbi, {t->wbuf,0,VK_WHOLE_SIZE}, ybi};
            VK_BATCH_BIND(G.pipe);
            push_desc(G.cmd_dev, 3, bi);
            int pc_raw[7] = {t->qtype, S, t->I, t->O, (int)t->row_words, x_stride, y_stride};
            vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc_raw), pc_raw);
            vkCmdDispatch(G.cmd_dev, (uint32_t)((t->O + 31) / 32), (uint32_t)S, 1);
            _g_dispatch_cnt++;
            ok = 1;
        }
    }

    VK_BATCH_DISPATCH_POST();

    // Debug: Q2_K dump (disabled)

    return ok;
}

int picolm_gpu_matmul_dev_strided(picolm_gpu_tensor_t *t, float *y_dev,
                                   const float *x_dev, int S, int device,
                                   int x_stride, int y_stride) {
    return picolm_gpu_matmul_dev(t, y_dev, x_dev, S, device, y_stride, x_stride);
}

int picolm_gpu_matmul_dev_qkv(picolm_gpu_tensor_t *tq, picolm_gpu_tensor_t *tk,
                               picolm_gpu_tensor_t *tv, float *bq, float *bk, float *bv,
                               const float *x_dev, int S, int device,
                               int ysq, int ysk, int xs) {
    /* STRIDE SAFETY: xs=x_stride, ysq=Q output stride, ysk=K/V output stride.
     * For S>1, these MUST reflect the actual buffer layout. See GPT-2 bug Sep 2025. */
    (void)device;
    if (!tq || !tk || !tv || device != 0) return 0;

    // Try true fused QKV shader: single dispatch for all 3 projections
    // Quantize once, then single fused matmul dispatch
    if (tq->qtype == GGUF_TYPE_Q8_0 && tk->qtype == GGUF_TYPE_Q8_0 &&
        tv->qtype == GGUF_TYPE_Q8_0 && tq->I == tk->I && tq->I == tv->I &&
        G.shader_quantize && G.shader_qkv) {
        // Scoped barrier: sync x_dev (input to quantize)
        _batch_barrier_buf(x_dev, (size_t)tq->I * (size_t)S * sizeof(float));
        _quantize_dev(x_dev, tq->I, S, xs);
        // Scoped barrier: sync q8_xq_d and q8_xd_d (quantize output -> fused qkv input)
        _batch_barrier_buf2(G.q8_xq_d, 0, G.q8_xd_d, 0);

        // 8 descriptors: XQ, XD, WQ, WK, WV, YQ, YK, YV
        VkDescriptorBufferInfo bi[8] = {
            desc_buf_info(G.q8_xq_d), desc_buf_info(G.q8_xd_d),
            desc_tensor_info(tq), desc_tensor_info(tk), desc_tensor_info(tv),
            desc_buf_info(bq), desc_buf_info(bk), desc_buf_info(bv)
        };
        typedef struct { int I, S, Oq, Ok, Ov, rwQ, rwK, rwV; } PC_QKV3;
        PC_QKV3 pc = { tq->I, S, tq->O, tk->O, tv->O,
                        (int)tq->row_words, (int)tk->row_words, (int)tv->row_words };
        uint32_t total = (uint32_t)S * (tq->O + tk->O + tv->O);
        VK_BATCH_BIND(G.pipe_qkv);
        push_desc_8(G.cmd_dev, 8, bi);
        vkCmdPushConstants(G.cmd_dev, G.plyt_qkv, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(G.cmd_dev, (total + 63u) / 64u, 1, 1);
        _g_dispatch_cnt++;

        gpu_dispatch_print("matmul_qkv_fused_dev");
        return 1;
    }

    // Try fused QKV path: quantize once, then 3 separate q8q8 matmuls
    // TODO: GCN1/KAVERI: 12% regression (3.40s -> 3.82s)
    // TODO: VEGA20/MI50: 17% improvement (0.18s -> 0.15s)
    // Controlled by PICOLM_VK_FUSE_QKV=1
    if (getenv("PICOLM_VK_FUSE_QKV") &&
        tq->qtype == GGUF_TYPE_Q8_0 && tk->qtype == GGUF_TYPE_Q8_0 &&
        tv->qtype == GGUF_TYPE_Q8_0 && tq->I == tk->I && tq->I == tv->I &&
        G.shader_quantize && G.shader_q8q8) {
        // Scoped barrier: sync x_dev (input to quantize)
        _batch_barrier_buf(x_dev, (size_t)tq->I * (size_t)S * sizeof(float));
        _quantize_dev(x_dev, tq->I, S, xs);
        // Scoped barrier: sync q8_xq_d and q8_xd_d (one vkCmd call)
        _batch_barrier_buf2(G.q8_xq_d, 0, G.q8_xd_d, 0);

        // Dispatch q8q8 for Q
        { uint32_t total = (uint32_t)tq->O * (uint32_t)S;
          VkDescriptorBufferInfo bi[4] = {
              desc_buf_info(G.q8_xq_d), desc_buf_info(G.q8_xd_d),
              desc_tensor_info(tq), desc_buf_info(bq) };
          typedef struct { int I, S, O, rowWords, y_stride; } PC_Q8;
          PC_Q8 pc = {tq->I, S, tq->O, (int)tq->row_words, ysq};
          VK_BATCH_BIND(G.pipe_q8q8);
          push_desc(G.cmd_dev, 4, bi);
          vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
          vkCmdDispatch(G.cmd_dev, (total + 255u) / 256u, 1, 1);
          _g_dispatch_cnt++; }

        // Dispatch q8q8 for K
        { uint32_t total = (uint32_t)tk->O * (uint32_t)S;
          VkDescriptorBufferInfo bi[4] = {
              desc_buf_info(G.q8_xq_d), desc_buf_info(G.q8_xd_d),
              desc_tensor_info(tk), desc_buf_info(bk) };
          typedef struct { int I, S, O, rowWords, y_stride; } PC_Q8;
          PC_Q8 pc = {tk->I, S, tk->O, (int)tk->row_words, ysk};
          VK_BATCH_BIND(G.pipe_q8q8);
          push_desc(G.cmd_dev, 4, bi);
          vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
          vkCmdDispatch(G.cmd_dev, (total + 255u) / 256u, 1, 1);
          _g_dispatch_cnt++; }

        // Dispatch q8q8 for V
        { uint32_t total = (uint32_t)tv->O * (uint32_t)S;
          VkDescriptorBufferInfo bi[4] = {
              desc_buf_info(G.q8_xq_d), desc_buf_info(G.q8_xd_d),
              desc_tensor_info(tv), desc_buf_info(bv) };
          typedef struct { int I, S, O, rowWords, y_stride; } PC_Q8;
          PC_Q8 pc = {tv->I, S, tv->O, (int)tv->row_words, ysk};
          VK_BATCH_BIND(G.pipe_q8q8);
          push_desc(G.cmd_dev, 4, bi);
          vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
          vkCmdDispatch(G.cmd_dev, (total + 255u) / 256u, 1, 1);
          _g_dispatch_cnt++; }

        gpu_dispatch_print("matmul_qkv_quant_dev");
        return 1;
    }

    // Fallback: 3 separate calls
    if (!picolm_gpu_matmul_dev(tq, bq, x_dev, S, device, 0, 0)) return 0;
    if (!picolm_gpu_matmul_dev(tk, bk, x_dev, S, device, 0, 0)) return 0;
    if (!picolm_gpu_matmul_dev(tv, bv, x_dev, S, device, 0, 0)) return 0;
    return 1;
}

int picolm_gpu_matmul_dev_gu(picolm_gpu_tensor_t *tg, picolm_gpu_tensor_t *tu,
                              float *bgate, float *bup,
                              const float *x_dev, int S, int device,
                              int ys, int xs) {
    
    if (!tg || !tu) return 0;
    // Try true fused GU shader: single dispatch for gate+up
    // Quantize once, then single fused matmul dispatch
    if (tg->qtype == GGUF_TYPE_Q8_0 && tu->qtype == GGUF_TYPE_Q8_0 &&
        tg->I == tu->I && G.shader_quantize && G.shader_gu) {
        // Scoped barrier: sync x_dev (input to quantize)
        _batch_barrier_buf(x_dev, (size_t)tg->I * (size_t)S * sizeof(float));
        _quantize_dev(x_dev, tg->I, S, xs);
        // Scoped barrier: sync q8_xq_d and q8_xd_d (quantize output -> fused gu input)
        _batch_barrier_buf2(G.q8_xq_d, 0, G.q8_xd_d, 0);

        // 6 descriptors: XQ, XD, WG, WU, YG, YU
        VkDescriptorBufferInfo bi[6] = {
            desc_buf_info(G.q8_xq_d), desc_buf_info(G.q8_xd_d),
            desc_tensor_info(tg), desc_tensor_info(tu),
            desc_buf_info(bgate), desc_buf_info(bup)
        };
        typedef struct { int I, S, Og, Ou, rwG, rwU; } PC_GU3;
        PC_GU3 pc = { tg->I, S, tg->O, tu->O,
                        (int)tg->row_words, (int)tu->row_words };
        uint32_t total = (uint32_t)S * (tg->O + tu->O);
        VK_BATCH_BIND(G.pipe_gu);
        push_desc_6(G.cmd_dev, 6, bi);
        vkCmdPushConstants(G.cmd_dev, G.plyt_gu, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(G.cmd_dev, (total + 63u) / 64u, 1, 1);
        _g_dispatch_cnt++;

        gpu_dispatch_print("matmul_gu_fused_dev");
        return 1;
    }

    // Try fused GU path: quantize once, then 2 separate q8q8 matmuls
    // TODO: GCN1/KAVERI: regresses. On VEGA20/MI50: neutral/slight regression (0.15s -> 0.16s)
    // Controlled by PICOLM_VK_FUSE_GU=1
    if (getenv("PICOLM_VK_FUSE_GU") &&
        tg->qtype == GGUF_TYPE_Q8_0 && tu->qtype == GGUF_TYPE_Q8_0 &&
        tg->I == tu->I && G.shader_quantize && G.shader_q8q8) {
        // Scoped barrier: sync x_dev (input to quantize)
        _batch_barrier_buf(x_dev, (size_t)tg->I * (size_t)S * sizeof(float));
        _quantize_dev(x_dev, tg->I, S, xs);
        // Scoped barrier: sync q8_xq_d and q8_xd_d (one vkCmd call)
        _batch_barrier_buf2(G.q8_xq_d, 0, G.q8_xd_d, 0);

        { uint32_t total = (uint32_t)tg->O * (uint32_t)S;
          VkDescriptorBufferInfo bi[4] = {
              desc_buf_info(G.q8_xq_d), desc_buf_info(G.q8_xd_d),
              desc_tensor_info(tg), desc_buf_info(bgate) };
          typedef struct { int I, S, O, rowWords, y_stride; } PC_Q8;
          PC_Q8 pc = {tg->I, S, tg->O, (int)tg->row_words, ys};
          VK_BATCH_BIND(G.pipe_q8q8);
          push_desc(G.cmd_dev, 4, bi);
          vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
          vkCmdDispatch(G.cmd_dev, (total + 255u) / 256u, 1, 1);
          _g_dispatch_cnt++; }

        { uint32_t total = (uint32_t)tu->O * (uint32_t)S;
          VkDescriptorBufferInfo bi[4] = {
              desc_buf_info(G.q8_xq_d), desc_buf_info(G.q8_xd_d),
              desc_tensor_info(tu), desc_buf_info(bup) };
          typedef struct { int I, S, O, rowWords, y_stride; } PC_Q8;
          PC_Q8 pc = {tu->I, S, tu->O, (int)tu->row_words, ys};
          VK_BATCH_BIND(G.pipe_q8q8);
          push_desc(G.cmd_dev, 4, bi);
          vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
          vkCmdDispatch(G.cmd_dev, (total + 255u) / 256u, 1, 1);
          _g_dispatch_cnt++; }

        gpu_dispatch_print("matmul_gu_quant_dev");
        return 1;
    }

    // Fallback: 2 separate calls
    if (!picolm_gpu_matmul_dev(tg, bgate, x_dev, S, device, 0, 0)) return 0;
    if (!picolm_gpu_matmul_dev(tu, bup, x_dev, S, device, 0, 0)) return 0;
    return 1;
}

// ---------------------------------------------------------------------------
// ELEMENTWISE (device-native)
// ---------------------------------------------------------------------------

/* Must match the push_constant block in shaders/elementwise_vk.comp:
 *   { int op; int n; float fp; int pad; int pad2; int pad3; int pad4; }
 * (32 bytes). pad carries start_pos for op==6, pad2 carries rope_type for both
 * RoPE ops -- the shader used to ignore rope_type entirely and always applied
 * the pairwise form.
 *
 * TODO(vulkan-push-constants): this struct is shared by every elementwise op
 * and the field meanings are per-op, so a mismatch between the C side and the
 * GLSL side fails *silently* -- the pipeline layout allows 48 bytes, the
 * shader reads whatever it expects, and nothing validates field names or
 * count at runtime. That is exactly how rope_type came to be pushed into a
 * slot the shader never read. Two concrete hazards while this stays a
 * nameless positional struct:
 *   1. Adding a field here without adding it to elementwise_vk.comp (or vice
 *      versa) shifts every subsequent field for every op at once.
 *   2. The compiler cannot check the GLSL side at all -- these shaders are
 *      compiled at runtime (or bundled), not by the C build, so a typo in one
 *      is invisible until a dispatch happens on a Vulkan machine.
 * If Vulkan gets more investment, prefer one push-constant struct per op (or a
 * single struct with explicitly named, op-prefixed fields) and add a
 * compile-time assert on sizeof against the layout's expected size. */
typedef struct { int op; int n; float fp; int pad; int pad2; int pad3; int pad4; } PC_Elem;

int picolm_gpu_rmsnorm_dev(float *out, const float *x, const float *weight,
                            int dim, float eps, int device) {
    return picolm_gpu_rmsnorm_batched_dev(out, x, weight, dim, eps, 1, dim, device);
}

int picolm_gpu_rmsnorm_batched_dev(float *out, const float *x, const float *weight,
                                    int dim, float eps, int S, int xs, int device) {
    if (!G.shader_nrm) { fprintf(stderr, "FATAL: [VK] rmsnorm dispatch with no shader\n"); abort(); }
    if (device != 0) return 0;
    VkDescriptorBufferInfo bi[3] = {desc_buf_info(x), desc_buf_info(weight), desc_buf_info(out)};
    if (!bi[0].buffer || !bi[1].buffer || !bi[2].buffer) {
        fprintf(stderr, "[RN_DESC] FAIL x_buf=%p w_buf=%p y_buf=%p weight=%p x=%p out=%p\n",
                (void*)bi[0].buffer, (void*)bi[1].buffer, (void*)bi[2].buffer, (void*)weight, (void*)x, (void*)out);
        return 0;
    }
    VK_BATCH_DISPATCH_PRE();
    // Scoped barrier: sync input buffer (x)
    _batch_barrier_buf(x, (size_t)dim * (size_t)S * sizeof(float));
    VK_BATCH_BIND(G.pipe_nrm);
    push_desc(G.cmd_dev, 3, bi);
    PC_Matmul pc_nrm = {0, S, dim, 0, xs};
    memcpy(&pc_nrm.O, &eps, sizeof(float));
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_nrm), &pc_nrm);
    vkCmdDispatch(G.cmd_dev, (uint32_t)S, 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();

    return 1;
}

// Batched LayerNorm (mean subtraction + bias): GPT-2/CodeGen path
int picolm_gpu_layernorm_batched_dev(float *out, const float *x, const float *weight,
                                      const float *bias, int dim, float eps,
                                      int S, int xs, int device) {
    if (!G.shader_ln) {
        fprintf(stderr, "[LN] no layernorm shader, falling back to CPU\n");
        return 0;
    }
    if (device != 0) return 0;
    VkDescriptorBufferInfo bi[4] = {desc_buf_info(x), desc_buf_info(weight),
                                     desc_buf_info(out), desc_buf_info(bias)};
    if (!bi[0].buffer || !bi[1].buffer || !bi[2].buffer || !bi[3].buffer) {
        return 0;
    }
    VK_BATCH_DISPATCH_PRE();
    _batch_barrier_buf(x, (size_t)dim * (size_t)S * sizeof(float));
    VK_BATCH_BIND(G.pipe_ln);
    push_desc(G.cmd_dev, 4, bi);
    if (getenv("PICOLM_DBG")) fprintf(stderr, "[LNDBG] dispatch: S=%d D=%d stride=%d buf_x=%p buf_w=%p buf_out=%p buf_b=%p\n",
            S, dim, xs, (void*)bi[0].buffer, (void*)bi[1].buffer, (void*)bi[2].buffer, (void*)bi[3].buffer);
    PC_Matmul pc_ln = {0, S, dim, 0, xs};
    memcpy(&pc_ln.O, &eps, sizeof(float));
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc_ln), &pc_ln);
    vkCmdDispatch(G.cmd_dev, (uint32_t)S, 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();
    return 1;
}

// Single-token LayerNorm (decode path, uses batched shader with S=1)
int picolm_gpu_layernorm_dev(float *out, const float *x, const float *weight,
                              const float *bias, int dim, float eps, int device) {
    return picolm_gpu_layernorm_batched_dev(out, x, weight, bias, dim, eps, 1, 0, device);
}

int picolm_gpu_residual_add(float *out, const float *a, const float *b,
                             int n, int dim, int stride, int device) {
    if (!G.ready || !G.shader_elem || device != 0 || n < 1) return 0;
    // Helper: offset an encoded device pointer by byte_offset
    // The encoded pointer has idx in upper bits, byte offset in lower 48 bits
    void *dev_ptr_add(const void *p, VkDeviceSize byte_off) {
        uintptr_t addr = (uintptr_t)p;
        if (!addr) return NULL;
        uintptr_t idx_bits = addr & ~DEV_PTR_MASK;  // upper bits (idx)
        VkDeviceSize cur_off;
        unwrap_buf_offset(p, &cur_off);              // current byte offset
        cur_off += byte_off;                          // add offset
        return (void*)(idx_bits | (cur_off & DEV_PTR_MASK));
    }
    // If stride == dim, use single dispatch (contiguous layout)
    if (stride == dim || stride == 0) {
        VkDescriptorBufferInfo bi[4] = {desc_buf_info(a), desc_buf_info(b), desc_buf_info(out), {VK_NULL_HANDLE,0,0}};
        if (!bi[0].buffer || !bi[1].buffer || !bi[2].buffer) { return 0; }
        VK_BATCH_DISPATCH_PRE();
        _batch_barrier_buf2(a, (size_t)n * (size_t)dim * sizeof(float),
                            b, (size_t)n * (size_t)dim * sizeof(float));
        VK_BATCH_BIND(G.pipe_elem);
        push_desc(G.cmd_dev, 4, bi);
        int total = n * dim;
        PC_Elem pc = {.op = 0, .n = total, .fp = 0.0f};
        vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(G.cmd_dev, (uint32_t)((total + 255) / 256), 1, 1);
        _g_dispatch_cnt++;
        VK_BATCH_DISPATCH_POST();
        return 1;
    }
    // Strided layout: dispatch per-token to handle non-contiguous rows
    int ok = 1;
    VkDeviceSize stride_bytes = (VkDeviceSize)stride * sizeof(float);
    for (int i = 0; i < n; i++) {
        void *a_i = dev_ptr_add(a, (VkDeviceSize)i * stride_bytes);
        void *b_i = dev_ptr_add(b, (VkDeviceSize)i * stride_bytes);
        void *out_i = dev_ptr_add(out, (VkDeviceSize)i * stride_bytes);
        VkDescriptorBufferInfo bi[4] = {desc_buf_info(a_i), desc_buf_info(b_i), desc_buf_info(out_i), {VK_NULL_HANDLE,0,0}};
        if (!bi[0].buffer || !bi[1].buffer || !bi[2].buffer) { ok = 0; break; }
        VK_BATCH_DISPATCH_PRE();
        _batch_barrier_buf2(a_i, (VkDeviceSize)dim * sizeof(float),
                            b_i, (VkDeviceSize)dim * sizeof(float));
        VK_BATCH_BIND(G.pipe_elem);
        push_desc(G.cmd_dev, 4, bi);
        PC_Elem pc = {.op = 0, .n = dim, .fp = 0.0f};
        vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
        vkCmdDispatch(G.cmd_dev, (uint32_t)((dim + 255) / 256), 1, 1);
        _g_dispatch_cnt++;
        VK_BATCH_DISPATCH_POST();
    }
    return ok;
}

int picolm_gpu_silu_mul_dev(float *g, const float *u, size_t n, int device) {
    if (!G.ready || !G.shader_elem || device != 0 || n < 1) return 0;
    VkDescriptorBufferInfo gbi = desc_buf_info(g), ubi = desc_buf_info(u);
    if (!gbi.buffer || !ubi.buffer) return 0;
    VkDescriptorBufferInfo bi[4] = {gbi, ubi, gbi, {VK_NULL_HANDLE,0,0}};
    VK_BATCH_DISPATCH_PRE();
    // Scoped barrier: sync g and u in one barrier call
    { VkBufferMemoryBarrier bm[2] = {
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED },
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED }
    };
      bm[0].buffer = unwrap_buf(g); bm[0].offset = 0; bm[0].size = n * sizeof(float);
      bm[1].buffer = unwrap_buf(u); bm[1].offset = 0; bm[1].size = n * sizeof(float);
      vkCmdPipelineBarrier(G.cmd_dev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
          VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
          0, NULL, 2, bm, 0, NULL);
      _g_barrier_cnt++; }
    VK_BATCH_BIND(G.pipe_elem);
    push_desc(G.cmd_dev, 4, bi);
    PC_Elem pc = {.op = 1, .n = (int)n, .fp = 0.0f};
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(G.cmd_dev, (uint32_t)((n + 255) / 256), 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();
    return 1;
}

// GELU multiply: gate = gelu(gate) * up
int picolm_gpu_gelu_mul_dev(float *g, const float *u, size_t n, int device) {
    if (!G.ready || !G.shader_elem || device != 0 || n < 1) return 0;
    VkDescriptorBufferInfo gbi = desc_buf_info(g), ubi = desc_buf_info(u);
    if (!gbi.buffer || !ubi.buffer) return 0;
    VkDescriptorBufferInfo bi[4] = {gbi, ubi, gbi, {VK_NULL_HANDLE,0,0}};
    VK_BATCH_DISPATCH_PRE();
    // Scoped barrier: sync g and u (one vkCmd call)
    _batch_barrier_buf2(g, n * sizeof(float), u, n * sizeof(float));
    VK_BATCH_BIND(G.pipe_elem);
    push_desc(G.cmd_dev, 4, bi);
    PC_Elem pc = {.op = 5, .n = (int)n, .fp = 0.0f};
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(G.cmd_dev, (uint32_t)((n + 255) / 256), 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();
    return 1;
}

// GELU in-place: x = gelu(x) -- for GPT-2 style FFN (no separate gate projection)
int picolm_gpu_gelu_dev(float *x, size_t n, int device) {
    if (!G.ready || !G.shader_elem || device != 0 || n < 1) return 0;
    VkDescriptorBufferInfo xbi = desc_buf_info(x);
    if (!xbi.buffer) return 0;
    VkDescriptorBufferInfo bi[4] = {xbi, {VK_NULL_HANDLE,0,0}, {VK_NULL_HANDLE,0,0}, {VK_NULL_HANDLE,0,0}};
    VK_BATCH_DISPATCH_PRE();
    _batch_barrier_buf(x, n * sizeof(float));
    VK_BATCH_BIND(G.pipe_elem);
    push_desc(G.cmd_dev, 4, bi);
    PC_Elem pc = {.op = 7, .n = (int)n, .fp = 0.0f};
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(G.cmd_dev, (uint32_t)((n + 255) / 256), 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();
    return 1;
}

// ---------------------------------------------------------------------------
// ROPE APPLY (device-native)
// ---------------------------------------------------------------------------

int picolm_gpu_rope_apply(float *x, int n_heads, int head_dim,
                           const float *cos_tbl, const float *sin_tbl,
                           int half_dim, int rope_type, int device) {
    if (rope_type < 0) return 1; /* no RoPE (GPT-2 learned pos embd) */
    if (!G.ready || !G.shader_elem || device != 0 || half_dim < 1) return 0;
    VkBuffer xb = unwrap_buf(x);
    VkDeviceSize cos_off = 0, sin_off = 0;
    VkBuffer cb = unwrap_buf_offset(cos_tbl, &cos_off), sb = unwrap_buf_offset(sin_tbl, &sin_off);
    if (!xb || !cb || !sb) return 0;
    VkDescriptorBufferInfo bi[4] = {{xb,0,VK_WHOLE_SIZE},{cb,cos_off,VK_WHOLE_SIZE},{sb,sin_off,VK_WHOLE_SIZE},{VK_NULL_HANDLE,0,0}};
    VK_BATCH_DISPATCH_PRE();
    VK_BATCH_BIND(G.pipe_elem);
    push_desc(G.cmd_dev, 4, bi);
    PC_Elem pc = {.op = 2, .n = half_dim, .fp = (float)n_heads, .pad = 0, .pad2 = rope_type};
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(G.cmd_dev, (uint32_t)((half_dim * n_heads + 255) / 256), 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();
    return 1;
}

int picolm_gpu_rope_apply_batched(float *x, int n_heads, int head_dim,
                                   const float *cos_tbl_base, const float *sin_tbl_base,
                                   int half_dim, int start_pos, int S,
                                   int rope_type, int device) {
    if (rope_type < 0) return 1; /* no RoPE (GPT-2 learned pos embd) */
    if (!G.ready || !G.shader_elem || device != 0 || half_dim < 1 || S < 1) return 0;

    // Batched RoPE: single dispatch, 2D grid [half_dim/256, S, 1]
    // Uses op=6 in elementwise_vk shader.
    VkDescriptorBufferInfo bi[3] = {
        desc_buf_info(x),
        desc_buf_info(cos_tbl_base),
        desc_buf_info(sin_tbl_base),
    };
    if (!bi[0].buffer || !bi[1].buffer || !bi[2].buffer) return 0;

    VK_BATCH_DISPATCH_PRE();
    // Scoped barrier: sync x (in-place read/write)
    _batch_barrier_buf(x, (size_t)S * (size_t)half_dim * sizeof(float));
    VK_BATCH_BIND(G.pipe_elem);
    push_desc(G.cmd_dev, 3, bi);
    PC_Elem pc = {.op = 6, .n = half_dim, .fp = (float)n_heads, .pad = start_pos, .pad2 = rope_type};
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    vkCmdDispatch(G.cmd_dev, (uint32_t)((half_dim * n_heads + 255u) / 256u), (uint32_t)S, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();

    return 1;
}

// ---------------------------------------------------------------------------
// KV CACHE
// ---------------------------------------------------------------------------

int picolm_gpu_kv_alloc(size_t kv_k_bytes, size_t kv_v_bytes, int device) {
    if (!G.ready || device != 0) return 0;
    picolm_gpu_kv_free();
    fprintf(stderr, "[VK] kv_alloc: k=%zu MB, v=%zu MB, total=%zu MB\n",
            kv_k_bytes/(1024*1024), kv_v_bytes/(1024*1024),
            (kv_k_bytes+kv_v_bytes)/(1024*1024));
    int ok = 1;
    // Use host-visible memory for KV cache (KAVERI shader reads from device-local 10MB buffers are broken)
    VkBufferUsageFlags kv_usage = VK_BUFFER_USAGE_STORAGE_BUFFER_BIT | VK_BUFFER_USAGE_TRANSFER_DST_BIT | VK_BUFFER_USAGE_TRANSFER_SRC_BIT;
    if (kv_k_bytes) ok &= alloc_hostvis_mt2(kv_k_bytes, &G.kv_k_buf, &G.kv_k_mem, NULL, G.memtype, kv_usage);
    if (kv_v_bytes) ok &= alloc_hostvis_mt2(kv_v_bytes, &G.kv_v_buf, &G.kv_v_mem, NULL, G.memtype, kv_usage);
    if (!ok) { picolm_gpu_kv_free(); return 0; }
    G.kv_k_bytes = kv_k_bytes;
    G.kv_v_bytes = kv_v_bytes;
    G.kv_k_d = kv_k_bytes ? wrap_buf(G.kv_k_buf, G.kv_k_mem, 0, kv_k_bytes) : NULL;
    G.kv_v_d = kv_v_bytes ? wrap_buf(G.kv_v_buf, G.kv_v_mem, 0, kv_v_bytes) : NULL;
    // Map KV cache for CPU readback (needed for CPU decode)
    G.kv_k_mapped = NULL; G.kv_v_mapped = NULL;
    if (kv_k_bytes) VKCHECK(vkMapMemory(G.dev, G.kv_k_mem, 0, kv_k_bytes, 0, &G.kv_k_mapped), "mapKvK");
    if (kv_v_bytes) VKCHECK(vkMapMemory(G.dev, G.kv_v_mem, 0, kv_v_bytes, 0, &G.kv_v_mapped), "mapKvV");
    fprintf(stderr, "[VK] kv_alloc: OK (mapped for CPU readback)\n");
    return 1;
}

static int _kv_store_native(int is_k, int lo, int sp, int np,
                             const float *sd, int nkh, int hd,
                             int msl, int device, int src_stride);

int picolm_gpu_kv_store_rows(int is_k, int lo, int sp, int np,
                              const void *hr, size_t rb,
                              int nkh, int hd, int msl, int device) {
    if (!G.ready || !hr || device != 0) return 0;
    VkBuffer dst_buf = is_k ? G.kv_k_buf : G.kv_v_buf;
    if (!dst_buf) return 0;
    /* Use the caller-provided row_bytes. For F16 this equals nkh*hd*sizeof(uint16_t),
     * for quantized KV it equals the quantized row size.
     * TODO(quant_kv): Vulkan attention shaders only support F16 KV cache reads.
     * Quantized KV cache on Vulkan will require new shaders with per-block dequant.
     * Until then, this store_rows accepts the bytes but attention will misread. */
    size_t row_bytes = rb;
    size_t off = (size_t)lo * msl * row_bytes + (size_t)sp * row_bytes;
    size_t bytes = (size_t)np * row_bytes;
    /* Ensure any prior xfer is done before reusing cmd_xfer/fence_xfer */
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    if (!staging_ensure(bytes)) return 0;
    memcpy(G.staging_ptr, hr, bytes);
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkResetCommandBuffer(G.cmd_xfer, 0);
    vkBeginCommandBuffer(G.cmd_xfer, &begin);
    VkBufferCopy bc = {(VkDeviceSize)0, (VkDeviceSize)off, bytes};
    vkCmdCopyBuffer(G.cmd_xfer, G.staging_buf, dst_buf, 1, &bc);
    vkEndCommandBuffer(G.cmd_xfer);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
    vkResetFences(G.dev, 1, &G.fence_xfer);
    vkQueueSubmit(G.queue, 1, &si, G.fence_xfer);
    return 1;
}

int picolm_gpu_kv_store_dev(int is_k, int lo, int pos,
                             const float *sd, int nkh, int hd,
                             int msl, int device) {
    /* Decode path: single F32 row -> F16 -> KV cache buffer */
    if (_kv_store_native(is_k, lo, pos, 1, sd, nkh, hd, msl, device, 0)) return 1;
    /* Fallback: D2H + CPU convert + H2D (only hit if kv_store_vk.spv failed to load) */
    if (!G.ready || !sd || device != 0) return 0;
    VkBuffer dst_buf = is_k ? G.kv_k_buf : G.kv_v_buf;
    if (!dst_buf) return 0;

    int kv_dim = nkh * hd;
    size_t row_bytes_f32 = (size_t)kv_dim * sizeof(float);
    size_t row_bytes_f16 = (size_t)kv_dim * sizeof(uint16_t);

    vk_fence_wait_timeout(G.dev, G.fence_dev, 5ULL*1000*1000*1000);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 5ULL*1000*1000*1000);

    VkDeviceSize src_off;
    VkBuffer src_buf = unwrap_buf_offset(sd, &src_off);
    if (!src_buf) return 0;

    if (!staging_ensure(row_bytes_f32)) return 0;

    /* D2H */
    VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkResetCommandBuffer(G.cmd_xfer, 0);
    vkBeginCommandBuffer(G.cmd_xfer, &begin);
    VkBufferCopy bc = {src_off, (VkDeviceSize)0, row_bytes_f32};
    vkCmdCopyBuffer(G.cmd_xfer, src_buf, G.staging_buf, 1, &bc);
    vkEndCommandBuffer(G.cmd_xfer);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
    vkResetFences(G.dev, 1, &G.fence_xfer);
    vkQueueSubmit(G.queue, 1, &si, G.fence_xfer);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);

    /* F32->F16 pack using tested fp32_to_fp16() from quant.c */
    uint16_t *h_pack = malloc(row_bytes_f16);
    if (!h_pack) return 0;
    const float *src = (const float *)G.staging_ptr;
    for (int j = 0; j < kv_dim; j++) {
        h_pack[j] = fp32_to_fp16(src[j]);
    }

    /* H2D to KV cache */
    size_t dst_off = (size_t)lo * msl * row_bytes_f16 + (size_t)pos * row_bytes_f16;
    memcpy(G.staging_ptr, h_pack, row_bytes_f16);
    free(h_pack);

    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    vkResetCommandBuffer(G.cmd_xfer, 0);
    vkBeginCommandBuffer(G.cmd_xfer, &begin);
    VkBufferCopy bc2 = {(VkDeviceSize)0, (VkDeviceSize)dst_off, row_bytes_f16};
    vkCmdCopyBuffer(G.cmd_xfer, G.staging_buf, dst_buf, 1, &bc2);
    vkEndCommandBuffer(G.cmd_xfer);
    VkSubmitInfo si2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
    vkResetFences(G.dev, 1, &G.fence_xfer);
    vkQueueSubmit(G.queue, 1, &si2, G.fence_xfer);
    /* Wait for H2D to complete before returning. */
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    return 1;
}

/* Helper: D2H copy via vkCmdCopyBuffer (fallback for mapped-read failure) */
static void _kv_d2h_copy(VkBuffer src_buf, VkDeviceSize src_off, size_t total_f32) {
    if (!staging_ensure(total_f32 * sizeof(float))) return;
    VkCommandBufferBeginInfo _bgi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkResetCommandBuffer(G.cmd_xfer, 0); vkBeginCommandBuffer(G.cmd_xfer, &_bgi);
    VkBufferCopy _bc = {src_off, 0, total_f32 * sizeof(float)};
    vkCmdCopyBuffer(G.cmd_xfer, src_buf, G.staging_buf, 1, &_bc);
    vkEndCommandBuffer(G.cmd_xfer);
    VkSubmitInfo _si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
    vkResetFences(G.dev, 1, &G.fence_xfer);
    vkQueueSubmit(G.queue, 1, &_si, G.fence_xfer);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
}

/* CPU-side F32->F16 conversion (same algorithm as kv_store_vk.comp) */
static uint16_t f32tof16_cpu(float v) {
    union { float f; uint32_t u; } u = {.f = v};
    uint32_t sign = (u.u >> 16) & 0x8000u;
    uint32_t exp = (u.u >> 23) & 0xffu;
    uint32_t frac = u.u & 0x7fffffu;
    if (exp == 0) return (uint16_t)sign;
    if (exp == 255) return (uint16_t)(sign | 0x7c00u);
    int e = (int)exp - 127 + 15;
    if (e <= 0) return (uint16_t)sign;
    if (e >= 31) return (uint16_t)(sign | 0x7c00u);
    return (uint16_t)(sign | (uint32_t)e << 10 | (frac >> 13));
}

int picolm_gpu_kv_store_dev_batched(int is_k, int lo, int sp, int np,
                                     const float *sd, int nkh, int hd,
                                     int msl, int device) {
    if (_kv_store_native(is_k, lo, sp, np, sd, nkh, hd, msl, device, 0)) return 1;
    if (NULL && _g_dispatch_logged++ < 100 + 100)
        fprintf(stderr, "DISPATCH kv_store: FALLBACK (D2H+CPU+H2D)\n");
    /* Fallback: D2H + CPU convert + H2D (only hit if kv_store_vk.spv failed to load) */
    if (!G.ready || !sd || device != 0) return 0;
    VkBuffer dst_buf = is_k ? G.kv_k_buf : G.kv_v_buf;
    if (!dst_buf) return 0;

    int kv_dim = nkh * hd;
    size_t total_f32 = (size_t)np * kv_dim;
    size_t total_f16 = total_f32 * sizeof(uint16_t);

    size_t f16_per_pos_bytes = (size_t)nkh * hd * sizeof(uint16_t);
    size_t dst_byte_off = (size_t)lo * msl * f16_per_pos_bytes + (size_t)sp * f16_per_pos_bytes;

    /* D2H + CPU F32->F16 + H2D path.
     * Must end compute batch first so the K/V matmul writes are visible. */
    int was_in_batch = G.in_batch;
    if (G.in_batch) picolm_gpu_batch_end(device);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);

    // D2H: direct mapped read (KAVERI WA: vkCmdCopyBuffer D2H hangs on RADV KAVERI)
    VkDescriptorBufferInfo src_info = desc_buf_info(sd);
    VkDeviceSize src_off = src_info.offset;
    VkBuffer src_buf = src_info.buffer;
    /* Ensure CPU-side staging area is available for F16 packing */
    if (!staging_ensure(total_f32 * sizeof(float))) return 0;
    /* Find the source buffer's device memory for direct mapping */
    VkDeviceMemory src_mem = unwrap_mem(src_buf);
    if (src_mem) {
        void *mapped = NULL;
        VkResult mr = vkMapMemory(G.dev, src_mem, src_off, total_f32 * sizeof(float), 0, &mapped);
        if (mr == VK_SUCCESS && mapped) {
            /* Direct memcpy from mapped device memory */
            memcpy(G.staging_ptr, mapped, total_f32 * sizeof(float));
            vkUnmapMemory(G.dev, src_mem);
        } else {
            /* Fallback: vkCmdCopyBuffer path */
            _kv_d2h_copy(src_buf, src_off, total_f32);
        }
    } else {
        _kv_d2h_copy(src_buf, src_off, total_f32);
    }

    // CPU F32->F16
    { float *sf = (float*)G.staging_ptr;
      uint16_t *pk = (uint16_t*)malloc(total_f16);
      for(size_t i=0;i<total_f32;i++) pk[i] = f32tof16_cpu(sf[i]);
      memcpy(G.staging_ptr, pk, total_f16); free(pk); }

    // H2D: direct mapped write (KAVERI WA: vkCmdCopyBuffer hangs on RADV KAVERI)
    { VkDeviceMemory dst_mem = unwrap_mem(dst_buf);
      if (dst_mem) {
          void *dst_mapped = NULL;
          if (vkMapMemory(G.dev, dst_mem, dst_byte_off, total_f16, 0, &dst_mapped) == VK_SUCCESS && dst_mapped) {
              memcpy(dst_mapped, G.staging_ptr, total_f16);
              vkUnmapMemory(G.dev, dst_mem);
          } else {
              /* Fallback: vkCmdCopyBuffer */
              VkCommandBufferBeginInfo _hbgi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
              vkResetCommandBuffer(G.cmd_xfer, 0); vkBeginCommandBuffer(G.cmd_xfer, &_hbgi);
              VkBufferCopy _bc_h2d = {0, dst_byte_off, total_f16};
              vkCmdCopyBuffer(G.cmd_xfer, G.staging_buf, dst_buf, 1, &_bc_h2d);
              vkEndCommandBuffer(G.cmd_xfer);
              VkSubmitInfo _hsi = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
              vkResetFences(G.dev, 1, &G.fence_xfer);
              vkQueueSubmit(G.queue, 1, &_hsi, G.fence_xfer);
              vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
          }
      } else {
          VkCommandBufferBeginInfo _hbgi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
          vkResetCommandBuffer(G.cmd_xfer, 0); vkBeginCommandBuffer(G.cmd_xfer, &_hbgi);
          VkBufferCopy _bc_h2d = {0, dst_byte_off, total_f16};
          vkCmdCopyBuffer(G.cmd_xfer, G.staging_buf, dst_buf, 1, &_bc_h2d);
          vkEndCommandBuffer(G.cmd_xfer);
          VkSubmitInfo _hsi = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
          vkResetFences(G.dev, 1, &G.fence_xfer);
          vkQueueSubmit(G.queue, 1, &_hsi, G.fence_xfer);
          vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
      } }

    // Restore batch state for subsequent dispatches
    if (was_in_batch && !G.in_batch) picolm_gpu_batch_begin(device);

    return 1;
}

int picolm_gpu_kv_store_dev_batched_strided(int is_k, int lo, int sp, int np,
                                             const float *sd, int nkh, int hd,
                                             int msl, int device, int src_stride) {
    if (_kv_store_native(is_k, lo, sp, np, sd, nkh, hd, msl, device, src_stride)) return 1;
    /* Fallback: D2H + CPU convert + H2D (only hit if kv_store_vk.spv failed to load) */
    if (!G.ready || !sd || device != 0) return 0;
    VkBuffer dst_buf = is_k ? G.kv_k_buf : G.kv_v_buf;
    if (!dst_buf) return 0;

    /* This function does synchronous D2H+CPU+H2D. Flush batch if active. */
    int was_in_batch = G.in_batch;
    if (G.in_batch) picolm_gpu_batch_end(device);
    picolm_gpu_sync(device);  // Same RADV/llvmpipe fence sync fix

    /* D2H copy from device, then F32->F16 + strided reorder, then H2D */
    int kv_dim = nkh * hd;
    size_t row_bytes_f32 = (size_t)kv_dim * sizeof(float);
    size_t row_bytes_f16 = (size_t)kv_dim * sizeof(uint16_t);
        /* Wait for both prior dev and xfer fences */
    vk_fence_wait_timeout(G.dev, G.fence_dev, 5ULL*1000*1000*1000);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 5ULL*1000*1000*1000);

    /* Unwrap the device pointer */
    VkDeviceSize src_off;
    VkBuffer src_buf = unwrap_buf_offset(sd, &src_off);
    if (!src_buf) return 0;

    /* Allocate temporary host buffer for packed F16 output */
    size_t total_f16 = (size_t)np * row_bytes_f16;
    uint16_t *h_pack = malloc(total_f16);
    if (!h_pack) return 0;

    /* D2H row-by-row: each row is src_stride floats apart in device memory,
     * but we read kv_dim floats and pack to F16. */
    /* Staging must hold the larger of: one F32 row (D2H read) or all np F16 rows (H2D write) */
    { size_t staging_needed = row_bytes_f32;
      size_t dst_bytes_all = (size_t)np * row_bytes_f16;
      if (dst_bytes_all > staging_needed) staging_needed = dst_bytes_all;
      if (!staging_ensure(staging_needed)) { free(h_pack); return 0; }
    }
    for (int p = 0; p < np; p++) {
        /* D2H: copy this row from device */
        VkDeviceSize src_row_off = src_off + (VkDeviceSize)p * src_stride * sizeof(float);
        VkCommandBufferBeginInfo begin = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
        vkResetCommandBuffer(G.cmd_xfer, 0);
        vkBeginCommandBuffer(G.cmd_xfer, &begin);
        VkBufferCopy bc = {src_row_off, (VkDeviceSize)0, row_bytes_f32};
        vkCmdCopyBuffer(G.cmd_xfer, src_buf, G.staging_buf, 1, &bc);
        vkEndCommandBuffer(G.cmd_xfer);
        VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
        vkResetFences(G.dev, 1, &G.fence_xfer);
        vkQueueSubmit(G.queue, 1, &si, G.fence_xfer);
        vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);

        /* F32->F16 pack for this row */
        const float *src = (const float *)G.staging_ptr;
        uint16_t *dst_row = h_pack + (size_t)p * kv_dim;
        for (int j = 0; j < kv_dim; j++) {
            float v = src[j];
            uint32_t sign_f; memcpy(&sign_f, &v, 4); uint32_t sign = (sign_f >> 16) & 0x8000;
            uint32_t exp_f; memcpy(&exp_f, &v, 4); uint32_t exp = (exp_f >> 23) & 0xFF;
            uint32_t frac_f; memcpy(&frac_f, &v, 4); uint32_t frac = frac_f & 0x7FFFFF;
            if (exp == 0) dst_row[j] = (uint16_t)sign;
            else if (exp == 0xFF) dst_row[j] = (uint16_t)(sign | 0x7C00);
            else {
                int e = (int)exp - 127 + 15;
                if (e <= 0) dst_row[j] = (uint16_t)sign;
                else if (e >= 31) dst_row[j] = (uint16_t)(sign | 0x7C00);
                else dst_row[j] = (uint16_t)(sign | (e << 10) | (frac >> 13));
            }
        }
    }

    /* H2D: copy packed F16 to KV cache buffer */
    size_t dst_off = (size_t)lo * msl * row_bytes_f16 + (size_t)sp * row_bytes_f16;
    size_t dst_bytes = (size_t)np * row_bytes_f16;
    memcpy(G.staging_ptr, h_pack, dst_bytes);

    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    VkCommandBufferBeginInfo begin2 = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkResetCommandBuffer(G.cmd_xfer, 0);
    vkBeginCommandBuffer(G.cmd_xfer, &begin2);
    VkBufferCopy bc2 = {(VkDeviceSize)0, (VkDeviceSize)dst_off, dst_bytes};
    vkCmdCopyBuffer(G.cmd_xfer, G.staging_buf, dst_buf, 1, &bc2);
    vkEndCommandBuffer(G.cmd_xfer);
    VkSubmitInfo si2 = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
    vkResetFences(G.dev, 1, &G.fence_xfer);
    vkQueueSubmit(G.queue, 1, &si2, G.fence_xfer);

    free(h_pack);

    /* If we were in a batch, restart it */
    if (was_in_batch) picolm_gpu_batch_begin(device);

    return 1;
}

/* Device-native KV store: F32->F16 pack + write, entirely on-GPU.
 * Src is [np][kv_dim] with rows src_stride floats apart (src_stride<=0
 * means tightly packed, i.e. src_stride == kv_dim). No D2H, no CPU
 * conversion, no H2D -- this stays inside the current batch when one
 * is active, so it costs one dispatch, not a full pipeline flush.
 *
 * Requires kv_store_vk.spv (G.shader_kv_store); falls back to the
 * D2H/CPU/H2D path (picolm_gpu_kv_store_dev_batched_strided) if the
 * shader failed to load, so a missing .spv degrades gracefully instead
 * of silently corrupting output. */
static int _kv_store_native(int is_k, int lo, int sp, int np,
                             const float *sd, int nkh, int hd,
                             int msl, int device, int src_stride) {
    if (!G.ready || !G.shader_kv_store || !sd || device != 0 || np < 1) return 0;
    VkBuffer dst_buf = is_k ? G.kv_k_buf : G.kv_v_buf;
    if (!dst_buf) return 0;

    int kv_dim = nkh * hd;
    if (kv_dim < 1) return 0;
    int stride = src_stride > 0 ? src_stride : kv_dim;

    VkDescriptorBufferInfo src_info = desc_buf_info(sd);
    if (!src_info.buffer) return 0;

    size_t row_bytes_f16 = (size_t)kv_dim * sizeof(uint16_t);
    size_t dst_byte_off = (size_t)lo * msl * row_bytes_f16 + (size_t)sp * row_bytes_f16;
    if (dst_byte_off % 4 != 0) return 0;
    int dst_word_off = (int)(dst_byte_off / 4);

    /* Strided source: pack row-by-row */
    if (stride != kv_dim) {
        for (int p = 0; p < np; p++) {
            VkDescriptorBufferInfo row_src = src_info;
            row_src.offset += (VkDeviceSize)p * stride * sizeof(float);
            row_src.range = (VkDeviceSize)kv_dim * sizeof(float);
            VkDescriptorBufferInfo bi[4] = { row_src, {VK_NULL_HANDLE,0,0}, {VK_NULL_HANDLE,0,0},
                                              {dst_buf, 0, VK_WHOLE_SIZE} };
            typedef struct { int n, dst_off, pad0, pad1; } PC_KV;
            PC_KV pc = { kv_dim, dst_word_off + (int)((size_t)p * kv_dim * sizeof(uint16_t) / 4), 0, 0 };
            int n_words = (kv_dim + 1) / 2;
            int n_groups = (n_words + 255) / 256;

            VK_BATCH_DISPATCH_PRE();
            // Scoped barrier: sync source buffer (strided KV store)
            _batch_barrier_buf(sd, (VkDeviceSize)np * (VkDeviceSize)stride * sizeof(float));
            VK_BATCH_BIND(G.pipe_kv_store);
            push_desc(G.cmd_dev, 4, bi);
            vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                               0, sizeof(pc), &pc);
            vkCmdDispatch(G.cmd_dev, (uint32_t)n_groups, 1, 1);
    _g_dispatch_cnt++;
            VK_BATCH_DISPATCH_POST();
        }
        return 1;
    }

    /* Common case: src is [np*kv_dim] tightly packed -- one dispatch total. */
    int n = np * kv_dim;
    VkDescriptorBufferInfo bi[4] = { src_info, {VK_NULL_HANDLE,0,0}, {VK_NULL_HANDLE,0,0},
                                      {dst_buf, 0, VK_WHOLE_SIZE} };
    typedef struct { int n, dst_off, pad0, pad1; } PC_KV;
    PC_KV pc = { n, dst_word_off, 0, 0 };
    int n_words = (n + 1) / 2;
    int n_groups = (n_words + 255) / 256;

    VK_BATCH_DISPATCH_PRE();
    // Scoped barrier: sync source buffer (rope/matmul output -> KV store input)
    _batch_barrier_buf(sd, (VkDeviceSize)np * (VkDeviceSize)kv_dim * sizeof(float));
    VK_BATCH_BIND(G.pipe_kv_store);
    push_desc(G.cmd_dev, 4, bi);
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    vkCmdDispatch(G.cmd_dev, (uint32_t)n_groups, 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();
    return 1;
}

int picolm_gpu_kv_upload_layer(int is_k, int lo, int np,
                                const void *hr, int nkh,
                                int hd, int msl, int device) {
    if (!hr || np == 0) return 0;
    return picolm_gpu_kv_store_rows(is_k, lo, 0, np, hr,
                                     (size_t)nkh * hd * sizeof(uint16_t),
                                     nkh, hd, msl, device);
}

int picolm_gpu_kv_debug_dump(int is_k, int lo, int pos,
                              uint16_t *dst, int ne, int nkh,
                              int hd, int msl, int device) {
    if (!G.ready || !dst || device != 0) return 0;
    VkBuffer src_buf = is_k ? G.kv_k_buf : G.kv_v_buf;
    if (!src_buf) return 0;
    size_t row_bytes = (size_t)nkh * hd * sizeof(uint16_t);
    size_t off = (size_t)lo * msl * row_bytes + (size_t)pos * row_bytes;
    size_t copy_bytes = (size_t)ne * sizeof(uint16_t);
    vk_fence_wait_timeout(G.dev, G.fence_dev, 10ULL*1000*1000*1000);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    if (!staging_ensure(copy_bytes)) return 0;
    VkCommandBufferBeginInfo bgi = {.sType = VK_STRUCTURE_TYPE_COMMAND_BUFFER_BEGIN_INFO};
    vkResetCommandBuffer(G.cmd_xfer, 0); vkBeginCommandBuffer(G.cmd_xfer, &bgi);
    VkBufferCopy bc = {off, 0, copy_bytes};
    vkCmdCopyBuffer(G.cmd_xfer, src_buf, G.staging_buf, 1, &bc);
    vkEndCommandBuffer(G.cmd_xfer);
    VkSubmitInfo si = {.sType = VK_STRUCTURE_TYPE_SUBMIT_INFO, .commandBufferCount = 1, .pCommandBuffers = &G.cmd_xfer};
    vkResetFences(G.dev, 1, &G.fence_xfer);
    vkQueueSubmit(G.queue, 1, &si, G.fence_xfer);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    memcpy(dst, G.staging_ptr, copy_bytes);
    return 1;
}

/* Release the device KV cache (buffers + memory). Counterpart of picolm_gpu_kv_alloc(). */
static void vk_kv_destroy(void) {
    if (G.ready) {
        if (G.kv_k_mapped) { vkUnmapMemory(G.dev, G.kv_k_mem); G.kv_k_mapped = NULL; }
        if (G.kv_v_mapped) { vkUnmapMemory(G.dev, G.kv_v_mem); G.kv_v_mapped = NULL; }
        if (G.pipe_k_b_mapped) { vkUnmapMemory(G.dev, G.pipe_k_b_m); G.pipe_k_b_mapped = NULL; }
        if (G.pipe_v_b_mapped) { vkUnmapMemory(G.dev, G.pipe_v_b_m); G.pipe_v_b_mapped = NULL; }
        if (G.kv_k_d) { free_dev_buf(G.kv_k_d); G.kv_k_d = NULL; }
        if (G.kv_v_d) { free_dev_buf(G.kv_v_d); G.kv_v_d = NULL; }
        if (G.kv_k_mem) { vkFreeMemory(G.dev, G.kv_k_mem, NULL); G.kv_k_mem = VK_NULL_HANDLE; }
        if (G.kv_k_buf) { vkDestroyBuffer(G.dev, G.kv_k_buf, NULL); G.kv_k_buf = VK_NULL_HANDLE; }
        if (G.kv_v_mem) { vkFreeMemory(G.dev, G.kv_v_mem, NULL); G.kv_v_mem = VK_NULL_HANDLE; }
        if (G.kv_v_buf) { vkDestroyBuffer(G.dev, G.kv_v_buf, NULL); G.kv_v_buf = VK_NULL_HANDLE; }
        G.kv_k_bytes = G.kv_v_bytes = 0;
    }
}

void picolm_gpu_kv_free(void) { vk_kv_destroy(); }

/* Zero the device KV cache but KEEP the buffers allocated -- the CUDA/HIP
 * semantics. The server calls this at the start of every request that has no
 * prefix hit. It used to destroy the buffers (and nothing ever re-created them),
 * so from the second request on every decode-attention dispatch found a NULL KV
 * buffer, declined, and the server silently dropped to CPU decode. */
void picolm_gpu_kv_cache_clear(int device) {
    if (!G.ready || device != 0) return;
    picolm_gpu_batch_end(0);   /* no-op unless a batch is open */
    picolm_gpu_sync(0);        /* nothing in flight may still be writing the cache */
    if (G.kv_k_mapped && G.kv_k_bytes) {
        memset(G.kv_k_mapped, 0, G.kv_k_bytes);
        VkMappedMemoryRange r = { .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                                  .memory = G.kv_k_mem, .offset = 0, .size = VK_WHOLE_SIZE };
        vkFlushMappedMemoryRanges(G.dev, 1, &r);
    }
    if (G.kv_v_mapped && G.kv_v_bytes) {
        memset(G.kv_v_mapped, 0, G.kv_v_bytes);
        VkMappedMemoryRange r = { .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
                                  .memory = G.kv_v_mem, .offset = 0, .size = VK_WHOLE_SIZE };
        vkFlushMappedMemoryRanges(G.dev, 1, &r);
    }
}

// ---------------------------------------------------------------------------
// KV CACHE FLUSH (GPU -> CPU)
// ---------------------------------------------------------------------------
int picolm_gpu_kv_sync_host(uint8_t *cpu_k, uint8_t *cpu_v,
                            int n_attn_ord, int max_seq, int pos_to,
                            size_t row_sz_k, size_t row_sz_v, int device) {
    /* Vulkan: no watermark yet, flush the whole prefix (the behaviour before the incremental sync) */
    if (pos_to > max_seq) pos_to = max_seq;
    return picolm_gpu_kv_flush_to_cpu(cpu_k, cpu_v, n_attn_ord, max_seq, pos_to, row_sz_k, row_sz_v, device);
}

int picolm_gpu_kv_flush_to_cpu(uint8_t *cpu_k, uint8_t *cpu_v,
                                int n_attn_ord, int max_seq,
                                int n_pos, size_t row_sz_k, size_t row_sz_v,
                                int device) {
    if (!G.ready || !cpu_k || !cpu_v || device != 0) return 0;
    if (!G.kv_k_mapped || !G.kv_v_mapped) return 0;
    // Wait for GPU writes to complete
    vk_fence_wait_timeout(G.dev, G.fence_dev, 10ULL*1000*1000*1000);
    vk_fence_wait_timeout(G.dev, G.fence_xfer, 10ULL*1000*1000*1000);
    // Invalidate mapped memory for CPU read
    VkMappedMemoryRange inv = { .sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE };
    inv.memory = G.kv_k_mem; inv.offset = 0; inv.size = G.kv_k_bytes;
    vkInvalidateMappedMemoryRanges(G.dev, 1, &inv);
    inv.memory = G.kv_v_mem; inv.size = G.kv_v_bytes;
    vkInvalidateMappedMemoryRanges(G.dev, 1, &inv);
    /* TODO: this path casts the mapped memory to uint16_t* and iterates by
     * element count, which is only correct for F16 KV cache.  Quantised KV
     * types (q4_0, tq4, ...) have different element sizes and layouts.
     * The CUDA/HIP backend uses raw byte-copy (gpuMemcpy2D) which is
     * format-agnostic; this Vulkan path should do the same.
     *
     * Until then, warn when the row size doesn't match the F16 assumption. */
    if (row_sz_k % sizeof(uint16_t) != 0 || row_sz_v % sizeof(uint16_t) != 0) {
        fprintf(stderr, "WARNING: Vulkan KV flush does not support non-F16 KV cache types; "
                "saved cache will be corrupt (row_sz_k=%zu row_sz_v=%zu)\n", row_sz_k, row_sz_v);
        return 0;
    }
    // Copy row-by-row
    size_t elems_per_row_k = row_sz_k / sizeof(uint16_t);
    size_t elems_per_row_v = row_sz_v / sizeof(uint16_t);
    for (int lo = 0; lo < n_attn_ord; lo++) {
        uint16_t *gk = (uint16_t*)G.kv_k_mapped + (size_t)lo * max_seq * elems_per_row_k;
        uint16_t *gv = (uint16_t*)G.kv_v_mapped + (size_t)lo * max_seq * elems_per_row_v;
        uint8_t *ck = cpu_k + (size_t)lo * max_seq * row_sz_k;
        uint8_t *cv = cpu_v + (size_t)lo * max_seq * row_sz_v;
        for (int p = 0; p < n_pos; p++) {
            memcpy(ck + (size_t)p * row_sz_k, gk + (size_t)p * elems_per_row_k, row_sz_k);
            memcpy(cv + (size_t)p * row_sz_v, gv + (size_t)p * elems_per_row_v, row_sz_v);
        }
    }
    // Debug: dump K cache layers 0-3 (check for non-zero entries)
    return 1;
}
// ---------------------------------------------------------------------------
// EXPERT MLP + W4A16 (stubs)
// ---------------------------------------------------------------------------

int picolm_gpu_expert_mlp(picolm_gpu_tensor_t *gate, picolm_gpu_tensor_t *up,
                           picolm_gpu_tensor_t *down, float *y, const float *x, int S) {
    (void)gate; (void)up; (void)down; (void)y; (void)x; (void)S; return 0;
}
int picolm_gpu_expert_mlp_dev(picolm_gpu_tensor_t *gate, picolm_gpu_tensor_t *up,
                               picolm_gpu_tensor_t *down, float *y_dev,
                               const float *x_dev, int S, int xs, int ys, int dev) {
    (void)gate; (void)up; (void)down; (void)y_dev; (void)x_dev;
    (void)S; (void)xs; (void)ys; (void)dev; return 0;
}
int picolm_gpu_w4a16_mlp(picolm_gpu_tensor_t *gate, picolm_gpu_tensor_t *up,
                          picolm_gpu_tensor_t *down, float *y, const float *x, int S) {
    (void)gate; (void)up; (void)down; (void)y; (void)x; (void)S; return 0;
}
int picolm_gpu_w4a16_matmul(picolm_gpu_tensor_t *t, float *y, const float *x,
                             int S, int device) {
    (void)t; (void)y; (void)x; (void)S; (void)device; return 0;
}
// ---------------------------------------------------------------------------
// ATTENTION
//
// Current state:
// - prefill (F16 KV): attn_prefill_f16vk.spv (active)
// - prefill (F32 pipe): attn_prefill_vk.spv (fallback, KAVERI)
// - decode: attn_decode_vk.spv (active; blocked online softmax, arbitrary
//   context length -- the old scores[512] version overflowed at pos >= 512
//   on global layers)
//
// TODO(quant_kv): Vulkan attention shaders only support F16 KV cache reads.
// All shaders (attn_prefill_f16vk, attn_prefill_vk, attn_decode_vk) treat
// the KV cache as raw uint16_t std430 buffers with one F16 value per element.
// Quantized KV cache (Q8_0, Q4_0, TQ3, TQ4) requires new shaders with
// per-block dequant in the K scoring and V accumulation phases.
// See /data4/work/notes/picolm/gpu_quantized_kv_plan.md
// ---------------------------------------------------------------------------

int picolm_gpu_attention_decode(float *xb_out, const float *q,
                                 int lo, int pos, int nh, int nkh,
                                 int hd, int msl, int device, int n_swa) {
    (void)xb_out; (void)q; (void)lo; (void)pos; (void)nh; (void)nkh;
    (void)hd; (void)msl; (void)device; (void)n_swa; return 0;
}
int picolm_gpu_attention_decode_dev(float *xb_out_dev, const float *q_dev,
                                     int lo, int pos, int nh, int nkh,
                                     int hd, int msl, int device, int n_swa) {
    if (device != 0 || !G.pipe_attn_dec) return 0;
    if (nh % nkh != 0) return 0;  // must be uniform GQA
    if (hd > 128) return 0;       // acc[128] array limit

    // Descriptor bindings: Q, KV_K(F16), KV_V(F16), OUT
    VkDescriptorBufferInfo qbi = desc_buf_info(q_dev);
    VkDescriptorBufferInfo obbi = desc_buf_info(xb_out_dev);
    VkDescriptorBufferInfo kbi = { G.kv_k_buf, 0, G.kv_k_bytes };
    VkDescriptorBufferInfo vbi = { G.kv_v_buf, 0, G.kv_v_bytes };
    if (!qbi.buffer || !obbi.buffer || !kbi.buffer || !vbi.buffer) return 0;

    VkDescriptorBufferInfo bi[4] = { qbi, kbi, vbi, obbi };

    VK_BATCH_DISPATCH_PRE();

    // Barrier: Q write -> shader read; KV cache K+V writes -> shader read
    VkBufferMemoryBarrier barriers[3] = {
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = qbi.buffer, .offset = qbi.offset,
          .size = (VkDeviceSize)nh * hd * sizeof(float) },
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = G.kv_k_buf, .offset = 0, .size = G.kv_k_bytes },
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = G.kv_v_buf, .offset = 0, .size = G.kv_v_bytes },
    };
    vkCmdPipelineBarrier(G.cmd_dev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         0, NULL, 3, barriers, 0, NULL);

    VK_BATCH_BIND(G.pipe_attn_dec);
    push_desc(G.cmd_dev, 4, bi);

    typedef struct {
        int lo, pos, nh, nkh, hd, msl;
        float inv_sqrt_hd;
        int n_swa; /* 0 = full causal attention; >0 = sliding-window size.
                    * See attn_decode_vk.comp for the mask logic; matches
                    * the CPU/CUDA n_swa convention exactly (model.h's
                    * n_swa_layer[]). Was an unused `pad` field. */
    } PC_AttnD;
    PC_AttnD pc = {lo, pos, nh, nkh, hd, msl, 1.0f / sqrtf((float)hd), n_swa};
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    uint32_t nwg = (nh + 255) / 256;
    vkCmdDispatch(G.cmd_dev, nwg, 1, 1);
    _g_dispatch_cnt++;
    gpu_dispatch_print("attn_decode_dev");
    VK_BATCH_DISPATCH_POST();
    return 1;
}
int picolm_gpu_attention_prefill(float *xb_out, const float *q,
                                  int lo, int sp, int nt,
                                  int nh, int nkh, int hd,
                                  int msl, int device, int n_swa) {
    (void)xb_out; (void)q; (void)lo; (void)sp; (void)nt;
    (void)nh; (void)nkh; (void)hd; (void)msl; (void)device; (void)n_swa; return 0;
}
int picolm_gpu_attention_prefill_dev(float *xb_out_dev, const float *q_dev,
                                      int lo, int sp, int nt,
                                      int nh, int nkh, int hd,
                                      int msl, int device, int n_swa) {
    if (device != 0 || nt < 1) return 0;
    if (hd > 128) return 0;       // acc[128] array limit in both prefill shaders

    // Try F16 KV-cache path first (reads from KV cache, not F32 pipe buffers)
    if (G.shader_attn_f16 && G.kv_k_buf && G.kv_v_buf) {
        VkDescriptorBufferInfo qbi = desc_buf_info(q_dev);
        VkDescriptorBufferInfo obbi = desc_buf_info(xb_out_dev);
        VkDescriptorBufferInfo kbi = { G.kv_k_buf, 0, G.kv_k_bytes };
        VkDescriptorBufferInfo vbi = { G.kv_v_buf, 0, G.kv_v_bytes };
        if (!qbi.buffer || !obbi.buffer) return 0;

        VkDescriptorBufferInfo bi[4] = { qbi, kbi, vbi, obbi };
        uint32_t total = (uint32_t)nh * (uint32_t)nt;
        VK_BATCH_DISPATCH_PRE();

        // Barrier: Q write -> shader read; KV cache write -> shader read
        VkBufferMemoryBarrier barriers[2] = {
            { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
              .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
              .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
              .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
              .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
              .buffer = qbi.buffer, .offset = qbi.offset,
              .size = (VkDeviceSize)nt * nh * hd * sizeof(float) },
            { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
              .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT | VK_ACCESS_TRANSFER_WRITE_BIT,
              .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
              .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
              .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
              .buffer = G.kv_k_buf, .offset = 0, .size = G.kv_k_bytes },
        };
        vkCmdPipelineBarrier(G.cmd_dev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT | VK_PIPELINE_STAGE_TRANSFER_BIT,
                             VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                             0, NULL, 2, barriers, 0, NULL);

        VK_BATCH_BIND(G.pipe_attn_f16);
        push_desc(G.cmd_dev, 4, bi);

        typedef struct {
            int lo, sp, nt, nh, nkh, hd, msl; float inv_sqrt_hd;
            int n_swa; /* see PC_AttnD in picolm_gpu_attention_decode_dev() */
        } PC_AttnF16;
        PC_AttnF16 pc = {lo, sp, nt, nh, nkh, hd, msl, 1.0f / sqrtf(hd), n_swa};
        vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
        gpu_dispatch_print("attn_prefill_f16_dev");
        vkCmdDispatch(G.cmd_dev, (uint32_t)((total + 63) / 64), 1, 1);
        _g_dispatch_cnt++;
        VK_BATCH_DISPATCH_POST();
        return 1;
    }

    // Fallback: F32 pipeline buffer path (KAVERI workaround)
    if (!G.shader_attn_prefill) { fprintf(stderr, "FATAL: [VK] attn_prefill dispatch with no shader\n"); abort(); }

    /* This variant (and attention_prefill_f32kv) attends over the CURRENT chunk's
     * F32 pipe buffers only; earlier chunks exist solely in the F16 KV cache. With
     * sp > 0 it would silently drop all earlier context, so say so loudly instead. */
    if (sp > 0) {
        static int warned = 0;
        if (!warned++)
            fprintf(stderr, "WARN: [VK] scalar prefill attention cannot attend over earlier "
                            "chunks (start_pos=%d); output will be wrong -- the F16 KV-cache "
                            "attention path is required for chunked prefill\n", sp);
    }
    const float *bk_dev = (float*)G.pipe_k_b_d;
    const float *bv_dev = (float*)G.pipe_v_b_d;

    VkDescriptorBufferInfo qbi = desc_buf_info(q_dev);
    VkDescriptorBufferInfo obbi = desc_buf_info(xb_out_dev);
    VkDescriptorBufferInfo kbi = desc_buf_info(bk_dev);
    VkDescriptorBufferInfo vbi = desc_buf_info(bv_dev);
    if (!qbi.buffer || !obbi.buffer || !kbi.buffer || !vbi.buffer) return 0;
    qbi.range = (VkDeviceSize)nt * nh * hd * sizeof(float);
    obbi.range = (VkDeviceSize)nt * nh * hd * sizeof(float);
    kbi.range = (VkDeviceSize)nt * nkh * hd * sizeof(float);
    vbi.range = (VkDeviceSize)nt * nkh * hd * sizeof(float);

    VkDescriptorBufferInfo bi[4] = {
        qbi, kbi, vbi, obbi
    };

    uint32_t total = (uint32_t)nh * (uint32_t)nt;
    VK_BATCH_DISPATCH_PRE();

    // Barrier: BK/BV/Q writes (SHADER_WRITE) -> shader reads
    VkBufferMemoryBarrier barriers[3] = {
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = qbi.buffer, .offset = qbi.offset, .size = qbi.range },
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = kbi.buffer, .offset = kbi.offset, .size = kbi.range },
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = vbi.buffer, .offset = vbi.offset, .size = vbi.range }
    };
    vkCmdPipelineBarrier(G.cmd_dev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         0, NULL, 3, barriers, 0, NULL);

    VK_BATCH_BIND(G.pipe_attn_prefill);
    push_desc(G.cmd_dev, 4, bi);

    typedef struct {
        int layer_ordinal, start_pos, n_tokens;
        int n_heads, n_kv_heads, head_dim;
        float inv_sqrt_hd;  // 1/sqrt(head_dim)
        int n_swa; // see PC_AttnD in picolm_gpu_attention_decode_dev()
    } PC_Attn;
    PC_Attn pc = {lo, sp, nt, nh, nkh, hd, 1.0f / sqrtf(hd), n_swa};
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    gpu_dispatch_print("attn_prefill_scalar_dev");
    vkCmdDispatch(G.cmd_dev, (uint32_t)((total + 63) / 64), 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();
    return 1;
}
int picolm_gpu_attention_prefill_f32kv(float *xb_out_dev, const float *q_dev,
                                        const float *k_dev, const float *v_dev,
                                        int sp, int nt, int nh, int nkh,
                                        int hd, int device, int n_swa) {
    if (!G.ready || !G.shader_attn_prefill || device != 0 || nt < 1) return 0;
    if (hd > 128) return 0;       // acc[128] array limit in attn_prefill_vk.comp

    VkDescriptorBufferInfo qbi = desc_buf_info(q_dev);
    VkDescriptorBufferInfo obbi = desc_buf_info(xb_out_dev);
    VkDescriptorBufferInfo kbi = desc_buf_info(k_dev);
    VkDescriptorBufferInfo vbi = desc_buf_info(v_dev);
    if (!qbi.buffer || !obbi.buffer || !kbi.buffer || !vbi.buffer) return 0;

    size_t kv_dim = (size_t)nkh * hd * sizeof(float);
    qbi.range = (VkDeviceSize)nt * nh * hd * sizeof(float);
    obbi.range = (VkDeviceSize)nt * nh * hd * sizeof(float);
    kbi.range = (VkDeviceSize)nt * kv_dim;
    vbi.range = (VkDeviceSize)nt * kv_dim;

    VkDescriptorBufferInfo bi[4] = { qbi, kbi, vbi, obbi };
    uint32_t total = (uint32_t)nh * (uint32_t)nt;

    VK_BATCH_DISPATCH_PRE();

    VkBufferMemoryBarrier barriers[3] = {
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = qbi.buffer, .offset = qbi.offset, .size = qbi.range },
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = kbi.buffer, .offset = kbi.offset, .size = kbi.range },
        { .sType = VK_STRUCTURE_TYPE_BUFFER_MEMORY_BARRIER,
          .srcAccessMask = VK_ACCESS_SHADER_WRITE_BIT,
          .dstAccessMask = VK_ACCESS_SHADER_READ_BIT,
          .srcQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .dstQueueFamilyIndex = VK_QUEUE_FAMILY_IGNORED,
          .buffer = vbi.buffer, .offset = vbi.offset, .size = vbi.range },
    };
    vkCmdPipelineBarrier(G.cmd_dev, VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT,
                         VK_PIPELINE_STAGE_COMPUTE_SHADER_BIT, 0,
                         0, NULL, 3, barriers, 0, NULL);

    VK_BATCH_BIND(G.pipe_attn_prefill);
    push_desc(G.cmd_dev, 4, bi);

    typedef struct {
        int layer_ordinal, start_pos, n_tokens;
        int n_heads, n_kv_heads, head_dim;
        float inv_sqrt_hd;
        int n_swa; /* see PC_AttnD in picolm_gpu_attention_decode_dev() */
    } PC_Attn;
    PC_Attn pc = {0, sp, nt, nh, nkh, hd, 1.0f / sqrtf((float)hd), n_swa};
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                       0, sizeof(pc), &pc);
    gpu_dispatch_print("attn_prefill_f32kv_dev");
    vkCmdDispatch(G.cmd_dev, (uint32_t)((total + 63) / 64), 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();
    return 1;
}

// ---------------------------------------------------------------------------
// SSM FUNCTIONS (all stubs - SSM models not yet supported on Vulkan)
// ---------------------------------------------------------------------------

int picolm_gpu_ssm_vecdot(float *o, const float *x, const void *w,
                           gguf_type_t q, int d, int nv, int rb,
                           const int *hm, int device) {
    (void)o;(void)x;(void)w;(void)q;(void)d;(void)nv;(void)rb;(void)hm;(void)device; return 0;
}
int picolm_gpu_ssm_vecdot_batch(float *o, const float *x, const void *w,
                                 gguf_type_t q, int d, int nv, int nt,
                                 int rb, const int *hm, int device) {
    (void)o;(void)x;(void)w;(void)q;(void)d;(void)nv;(void)nt;(void)rb;(void)hm;(void)device; return 0;
}
int picolm_gpu_ssm_vecdot_dev(float *o, const float *x, const void *w,
                               gguf_type_t q, int d, int nv, int rb,
                               const int *hm, int device) {
    (void)o;(void)x;(void)w;(void)q;(void)d;(void)nv;(void)rb;(void)hm;(void)device; return 0;
}
int picolm_gpu_ssm_vecdot_batch_dev(float *o, const float *x, const void *w,
                                     gguf_type_t q, int d, int nv, int nt,
                                     int rb, const int *hm, int device,
                                     int is, int os) {
    (void)o;(void)x;(void)w;(void)q;(void)d;(void)nv;(void)nt;(void)rb;(void)hm;(void)device;(void)is;(void)os; return 0;
}
int picolm_gpu_ssm_gate_beta_dev(float *ge, float *bo, const float *ai, const float *bi,
                                  const float *aw, const float *dw, int nv, int device) {
    (void)ge;(void)bo;(void)ai;(void)bi;(void)aw;(void)dw;(void)nv;(void)device; return 0;
}
int picolm_gpu_ssm_gate_beta_batch_dev(float *ge, float *bo, const float *ai, const float *bi,
                                        const float *dw, const float *aw, int nv, int nt,
                                        int device, int stride) {
    (void)ge;(void)bo;(void)ai;(void)bi;(void)dw;(void)aw;(void)nv;(void)nt;(void)device;(void)stride; return 0;
}
int picolm_gpu_ssm_l2norm_dev(float *x, int hd, int nh, float e, float es, int device) {
    (void)x;(void)hd;(void)nh;(void)e;(void)es;(void)device; return 0;
}
int picolm_gpu_ssm_l2norm_batch(float *x, int hd, int nh, int nt, int ts,
                                 float e, float es, int device) {
    (void)x;(void)hd;(void)nh;(void)nt;(void)ts;(void)e;(void)es;(void)device; return 0;
}
int picolm_gpu_ssm_l2norm_batch_dev(float *x, int hd, int nh, int nt, int ts,
                                     float e, float es, int device) {
    (void)x;(void)hd;(void)nh;(void)nt;(void)ts;(void)e;(void)es;(void)device; return 0;
}
int picolm_gpu_ssm_head_permute_dev(float *d, const float *s, const int *h,
                                     int hd, int nh, int device) {
    (void)d;(void)s;(void)h;(void)hd;(void)nh;(void)device; return 0;
}
int picolm_gpu_ssm_head_permute_batch_dev(float *d, const float *s, const int *h,
                                           int hd, int nh, int nt, int ss, int ds, int device) {
    (void)d;(void)s;(void)h;(void)hd;(void)nh;(void)nt;(void)ss;(void)ds;(void)device; return 0;
}
/* TODO(backend-ci): these SSM stubs exist only so the Vulkan build links; each
 * must be kept in sync with backend_gpu.h by hand. They went stale when the
 * CUDA versions gained head_v_dim, and nothing detected it -- no target
 * compiles more than one backend. See the longer note in backend_metal.mm at
 * picolm_gpu_ssm_recurrence(). */
int picolm_gpu_ssm_recurrence(float *st, const float *q, const float *k, const float *v,
                               const float *ge, const float *b, float *so,
                               int nv, int ds, int hvd, int rep, int device) {
    (void)st;(void)q;(void)k;(void)v;(void)ge;(void)b;(void)so;(void)nv;(void)ds;(void)hvd;(void)rep;(void)device; return 0;
}
int picolm_gpu_ssm_recurrence_dev(void *st, const float *q, const float *k, const float *v,
                                   const float *ge, const float *b, float *so,
                                   int nv, int ds, int hvd, int rep, int device) {
    (void)st;(void)q;(void)k;(void)v;(void)ge;(void)b;(void)so;(void)nv;(void)ds;(void)hvd;(void)rep;(void)device; return 0;
}
int picolm_gpu_ssm_recurrence_pipeline_dev(void *st, const float *q, const float *k,
                                            const float *v, const float *ge, const float *b,
                                            float *so, int nv, int ds, int hvd, int rep, int device) {
    (void)st;(void)q;(void)k;(void)v;(void)ge;(void)b;(void)so;(void)nv;(void)ds;(void)hvd;(void)rep;(void)device; return 0;
}
int picolm_gpu_ssm_chunked_recurrence_dev(const float *c, const float *a, const float *b,
                                           float *st, float *x, int nt, int vd, int xs,
                                           int ds, int nk, int nv, int hv, int rep,
                                           int cd, int cs, int device) {
    (void)c;(void)a;(void)b;(void)st;(void)x;(void)nt;(void)vd;(void)xs;(void)ds;
    (void)nk;(void)nv;(void)hv;(void)rep;(void)cd;(void)cs;(void)device; return 0;
}
int picolm_gpu_ssm_chunked_recurrence(const float *c, const float *a, const float *b,
                                       float *st, float *x, int nt, int vd, int ds,
                                       int nk, int nv, int hv, int rep, int cd,
                                       int cs, int device) {
    (void)c;(void)a;(void)b;(void)st;(void)x;(void)nt;(void)vd;(void)ds;(void)nk;
    (void)nv;(void)hv;(void)rep;(void)cd;(void)cs;(void)device; return 0;
}
int picolm_gpu_ssm_conv1d_dev(float *co, float *cs, const float *ni,
                               const float *w, int cd, int dc, int device) {
    (void)co;(void)cs;(void)ni;(void)w;(void)cd;(void)dc;(void)device; return 0;
}
int picolm_gpu_ssm_conv1d_batch(float *co, float *cs, const float *ni,
                                 const float *w, int cd, int dc, int nt, int device) {
    (void)co;(void)cs;(void)ni;(void)w;(void)cd;(void)dc;(void)nt;(void)device; return 0;
}
int picolm_gpu_ssm_conv1d_batch_dev(float *o, float *s, const float *i,
                                     const float *w, int cd, int dc, int nt,
                                     int device, int stride) {
    (void)o;(void)s;(void)i;(void)w;(void)cd;(void)dc;(void)nt;(void)device;(void)stride; return 0;
}
int picolm_gpu_ssm_gated_norm_dev(float *fo, const float *so, const float *xb,
                                   const float *nw, const int *hm, int hvd, int nv,
                                   float eps, int device) {
    (void)fo;(void)so;(void)xb;(void)nw;(void)hm;(void)hvd;(void)nv;(void)eps;(void)device; return 0;
}
int picolm_gpu_ssm_gated_norm(float *fo, const float *so, const float *xb,
                               const float *nw, const int *hm, int hvd, int nv,
                               float eps, int device) {
    (void)fo;(void)so;(void)xb;(void)nw;(void)hm;(void)hvd;(void)nv;(void)eps;(void)device; return 0;
}
int picolm_gpu_ssm_gated_norm_batch(float *fo, const float *so, const float *xb,
                                     const float *nw, const int *hm, int hvd, int nv,
                                     int nt, float eps, int device) {
    (void)fo;(void)so;(void)xb;(void)nw;(void)hm;(void)hvd;(void)nv;(void)nt;(void)eps;(void)device; return 0;
}
int picolm_gpu_ssm_prefill_gated_norm(float *o, const float *z, const float *nw,
                                       int hvd, int nv, int nt, float eps, int device) {
    (void)o;(void)z;(void)nw;(void)hvd;(void)nv;(void)nt;(void)eps;(void)device; return 0;
}
int picolm_gpu_ssm_prefill_gated_norm_dev(float *o, const float *z, const float *nw,
                                           int hvd, int nv, int nt, float eps,
                                           int device, int os, int zs) {
    (void)o;(void)z;(void)nw;(void)hvd;(void)nv;(void)nt;(void)eps;(void)device;(void)os;(void)zs; return 0;
}

// ---------------------------------------------------------------------------
// QG DEINTERLEAVE + SIGMOID MUL (stubs)
// ---------------------------------------------------------------------------

int picolm_gpu_qg_deinterleave_dev(const float *r, float *q, float *g,
                                    int nh, int hd, int device) {
    (void)r;(void)q;(void)g;(void)nh;(void)hd;(void)device; return 0;
}
/* sigmoid_mul: out[i] *= sigmoid(gate[i]) -- elementwise shader op=4
 * (shaders/elementwise_vk.comp). Was a stub returning 0, so the SSM
 * attention gate and Muse-Glimmer's attn gate silently did nothing on
 * Vulkan. Mirrors picolm_gpu_silu_mul_dev(). */
int picolm_gpu_sigmoid_mul_dev(float *o, const float *g, int n, int device) {
    if (!G.ready || !G.shader_elem || device != 0 || n < 1) return 0;
    VkDescriptorBufferInfo obi = desc_buf_info(o), gbi = desc_buf_info(g);
    if (!obi.buffer || !gbi.buffer) return 0;
    VkDescriptorBufferInfo bi[4] = {obi, gbi, {VK_NULL_HANDLE,0,0}, {VK_NULL_HANDLE,0,0}};
    VK_BATCH_DISPATCH_PRE();
    _batch_barrier_buf2(o, (size_t)n * sizeof(float), g, (size_t)n * sizeof(float));
    VK_BATCH_BIND(G.pipe_elem);
    push_desc(G.cmd_dev, 4, bi);
    PC_Elem pc = {.op = 4, .n = (int)n, .fp = 0.0f};
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(G.cmd_dev, (uint32_t)((n + 255) / 256), 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();
    return 1;
}
int picolm_gpu_qg_deinterleave_batched_dev(const float *r, float *q, float *g,
                                            int nh, int hd, int S, int device) {
    (void)r;(void)q;(void)g;(void)nh;(void)hd;(void)S;(void)device; return 0;
}
int picolm_gpu_sigmoid_mul_batched_dev(float *o, const float *g,
                                        int n, int S, int device) {
    if (!G.ready || !G.shader_elem || device != 0 || n < 1 || S < 1) return 0;
    size_t total = (size_t)n * (size_t)S;
    VkDescriptorBufferInfo obi = desc_buf_info(o), gbi = desc_buf_info(g);
    if (!obi.buffer || !gbi.buffer) return 0;
    VkDescriptorBufferInfo bi[4] = {obi, gbi, {VK_NULL_HANDLE,0,0}, {VK_NULL_HANDLE,0,0}};
    VK_BATCH_DISPATCH_PRE();
    _batch_barrier_buf2(o, total * sizeof(float), g, total * sizeof(float));
    VK_BATCH_BIND(G.pipe_elem);
    push_desc(G.cmd_dev, 4, bi);
    PC_Elem pc = {.op = 4, .n = (int)total, .fp = 0.0f};
    vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, 0, sizeof(pc), &pc);
    vkCmdDispatch(G.cmd_dev, (uint32_t)((total + 255) / 256), 1, 1);
    _g_dispatch_cnt++;
    VK_BATCH_DISPATCH_POST();
    return 1;
}

// ---------------------------------------------------------------------------
// EXTERNAL STUBS (declared in model_core.c / model_ssm.c)
// ---------------------------------------------------------------------------

int picolm_gpu_rmsnorm_matmul_dev_qkv(picolm_gpu_tensor_t *tq,
                                       picolm_gpu_tensor_t *tk,
                                       picolm_gpu_tensor_t *tv,
                                       float *bq, float *bk, float *bv,
                                       const float *bx, const float *rw,
                                       int dim, float eps, int S,
                                       int xs, int device,
                                       int ysq, int ysk) {
    (void)tq;(void)tk;(void)tv;(void)bq;(void)bk;(void)bv;
    (void)bx;(void)rw;(void)dim;(void)eps;(void)S;
    (void)xs;(void)device;(void)ysq;(void)ysk; return 0;
}
// ---------------------------------------------------------------------------

// ---------------------------------------------------------------------------
// MISSING STUBS (functions added in commits after 79c9912)
// ---------------------------------------------------------------------------

float *picolm_gpu_pipe_logits(int device) {
    if (device != 0 || !G.pipe_logits_d) return NULL;
    return (float*)G.pipe_logits_d;
}
void *picolm_gpu_pipe_logits_mapped(int device) {
    if (device != 0 || !G.pipe_logits_mapped) return NULL;
    return G.pipe_logits_mapped;
}
VkDeviceMemory picolm_gpu_pipe_logits_mem(void) {
    return G.pipe_logits_m;
}
VkDevice picolm_gpu_dev(void) {
    return G.dev;
}
int picolm_gpu_logits_d2h_mapped(float *dst, size_t bytes, int device) {
    if (!G.ready || !dst || !G.pipe_logits_mapped || device != 0) return 0;
    /* Invalidate mapped memory for CPU read (bypasses broken staging D2H on KAVERI) */
    VkMappedMemoryRange inv = {.sType = VK_STRUCTURE_TYPE_MAPPED_MEMORY_RANGE,
        .memory = G.pipe_logits_m, .offset = 0, .size = bytes};
    vkInvalidateMappedMemoryRanges(G.dev, 1, &inv);
    memcpy(dst, G.pipe_logits_mapped, bytes);
    return 1;
}

/* The logits matmul is S=1 but O=vocab_size -- 10-100x the O of any other
 * matmul in the network. Every other dispatch in the forward pass is already
 * flushed per-layer to avoid WDDM's ~2s TDR kill on platforms without push
 * descriptors, but this one dispatch runs once after the loop, outside that
 * protection. On slow GPUs without push descriptors, a single vocab-wide
 * scalar dispatch can exceed the TDR window -> driver resets queue -> stale/
 * zeroed logits -> <unk> token every time.
 *
 * Fix: when push descriptors unavailable, chunk output rows into bounded
 * slices with batch flush between chunks. On push-descriptor platforms
 * (RADV/CUDA) this path is never taken -- zero overhead. */
#define PICOLM_LOGITS_CHUNK_ROWS 4096

static int _matmul_logits_chunk(picolm_gpu_tensor_t *t, float *logits_dev,
                                 const float *x_dev, int o_start, int o_count,
                                 int device) {
    picolm_gpu_tensor_t tc = *t;
    tc.O = o_count;

    VkDescriptorBufferInfo xbi = desc_buf_info(x_dev);
    VkDescriptorBufferInfo ybi = desc_buf_info(logits_dev);
    if (!xbi.buffer || !ybi.buffer) return 0;
    ybi.offset += (VkDeviceSize)o_start * sizeof(float);

    VkDeviceSize w_off = (VkDeviceSize)o_start * (VkDeviceSize)t->row_bytes;

    VK_BATCH_DISPATCH_PRE();
    _batch_barrier_buf(x_dev, (size_t)t->I * sizeof(float));

    int ok = 0;
    #define TRY_DED_SHADER_CHUNK(qtype_const, name) \
        if (!ok && t->qtype == qtype_const && G.shader_##name) { \
            VkDescriptorBufferInfo bi[3] = {xbi, {t->wbuf, w_off, VK_WHOLE_SIZE}, ybi}; \
            VK_BATCH_BIND(G.pipe_##name); \
            push_desc(G.cmd_dev, 3, bi); \
            int pc[4] = {1, t->I, tc.O, (int)t->row_words}; \
            vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT, \
                               0, sizeof(pc), pc); \
            vkCmdDispatch(G.cmd_dev, (uint32_t)((tc.O + 63) / 64), 1, 1); \
            _g_dispatch_cnt++; ok = 1; \
        }
    TRY_DED_SHADER_CHUNK(GGUF_TYPE_Q2_K, q2k);
    TRY_DED_SHADER_CHUNK(GGUF_TYPE_IQ4_NL, iq4nl);
    TRY_DED_SHADER_CHUNK(GGUF_TYPE_Q3_K, q3k);
    TRY_DED_SHADER_CHUNK(GGUF_TYPE_Q6_K, q6k);
    TRY_DED_SHADER_CHUNK(GGUF_TYPE_Q4_K, q4k);
    #undef TRY_DED_SHADER_CHUNK
    if (!ok) {
        VkDescriptorBufferInfo bi[3] = {xbi, {t->wbuf, w_off, VK_WHOLE_SIZE}, ybi};
        VK_BATCH_BIND(G.pipe);
        push_desc(G.cmd_dev, 3, bi);
        PC_Matmul pc = {t->qtype, 1, t->I, tc.O, (int)t->row_words, 0, 0};
        vkCmdPushConstants(G.cmd_dev, G.plyt_unified, VK_SHADER_STAGE_COMPUTE_BIT,
                           0, sizeof(pc), &pc);
        vkCmdDispatch(G.cmd_dev, (uint32_t)((tc.O + 31) / 32), 1, 1);
        _g_dispatch_cnt++;
        ok = 1;
    }
    VK_BATCH_DISPATCH_POST();
    return ok;
}

int picolm_gpu_matmul_logits(picolm_gpu_tensor_t *t, float *logits_dev,
                              const float *x_dev, int device) {
    if (!G.ready || !t || !logits_dev || !x_dev || device != 0) return 0;
    if (!G.pipe_logits_d) return 0; /* should be pre-allocated */
    if (logits_dev != (float*)G.pipe_logits_d) return 0;

    if (G.push_desc_supported || t->O <= PICOLM_LOGITS_CHUNK_ROWS) {
        /* Push descriptors available (or small vocab): single dispatch,
         * unchanged behavior, zero overhead. */
        return picolm_gpu_matmul_dev(t, logits_dev, x_dev, 1, device, 0, 0);
    }

    /* No push descriptors and large vocab: chunk to avoid TDR.
     * Flush between chunks so no single submission exceeds TDR window. */
    int was_in_batch = G.in_batch;
    for (int o_start = 0; o_start < t->O; o_start += PICOLM_LOGITS_CHUNK_ROWS) {
        int o_count = t->O - o_start;
        if (o_count > PICOLM_LOGITS_CHUNK_ROWS) o_count = PICOLM_LOGITS_CHUNK_ROWS;
        if (!_matmul_logits_chunk(t, logits_dev, x_dev, o_start, o_count, device))
            return 0;
        if (was_in_batch && o_start + o_count < t->O) {
            picolm_gpu_batch_end(device);
            picolm_gpu_batch_begin(device);
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// API-conformance entry points (backend_gpu.h).
//
// These exist so the Vulkan backend LINKS against the current header; before
// this the symbols were simply missing and `make vulkan` failed at link time.
// Each one is either a real implementation or an explicit, honest refusal --
// never a silent no-op that lets a caller believe a feature is present.
// ---------------------------------------------------------------------------

// Device KV rows are F16 only on Vulkan (the attention shaders read F16).
// Refuse everything else (returns 0) so model_load() declines the GPU KV path
// instead of running shaders over bytes they cannot decode.
int picolm_gpu_kv_set_type(int kv_type_k, int kv_type_v,
                           size_t kv_head_stride_k, size_t kv_head_stride_v,
                           int device) {
    (void)kv_head_stride_k; (void)kv_head_stride_v; (void)device;
    return kv_type_k == 0 && kv_type_v == 0;   // KV_CACHE_F16 == 0
}

// The Vulkan attention shaders hard-code the default 1/sqrt(head_dim) scale.
// 0 means "default" and is the only supported value; anything else would give
// silently wrong attention, so say so once.
void picolm_gpu_set_attn_scale(float scale) {
    static int warned = 0;
    if (scale != 0.0f && !warned++)
        fprintf(stderr, "WARN: [VK] model-specified attention scale %g is not "
                        "supported by the Vulkan attention shaders; output will "
                        "be wrong (use the CPU path for this model)\n", scale);
}

// Hadamard rotation is only used with TQ3/TQ4 KV, which kv_set_type() refuses
// on this backend, so these are unreachable; fail loudly if that ever changes.
int picolm_gpu_hadamard(float *x, int n_heads, int head_dim, int nrot, int device) {
    (void)x; (void)n_heads; (void)head_dim; (void)nrot; (void)device;
    return 0;
}
int picolm_gpu_hadamard_batched(float *x, int S, int n_heads, int head_dim, int nrot,
                                int x_stride, int device) {
    (void)x; (void)S; (void)n_heads; (void)head_dim; (void)nrot; (void)x_stride; (void)device;
    return 0;
}

// Host->device whole-cache upload (GPT-2 CPU-prefill -> GPU-decode). Not
// implemented for Vulkan: report failure so the caller stays on the CPU.
int picolm_gpu_kv_upload_from_cpu(const uint8_t *cpu_k, const uint8_t *cpu_v,
                                  int n_attn_ord, int max_seq_len, int n_pos,
                                  size_t row_sz_k, size_t row_sz_v, int device) {
    (void)cpu_k; (void)cpu_v; (void)n_attn_ord; (void)max_seq_len; (void)n_pos;
    (void)row_sz_k; (void)row_sz_v; (void)device;
    return 0;
}

// Profiling / debug hooks: the Vulkan backend has no per-slot timers.
void picolm_gpu_set_dbg_layer(int l) { (void)l; }
int  picolm_gpu_prof_slot(const char *name) { (void)name; return -1; }
void picolm_gpu_prof_begin(int device) { (void)device; }
void picolm_gpu_prof_end(int slot) { (void)slot; }

// Called from model_load() under PICOLM_TQ_SELFTEST only (TQ KV is CUDA/HIP).
int picolm_gpu_tq_selftest(int device) { (void)device; return 0; }

/* Unfused forms of the CUDA decode fusions: same results, separate dispatches. */
int picolm_gpu_add_rmsnorm_dev(float *out, float *x, const float *r, const float *weight,
                               int dim, float eps, int device) {
    if (out == x) return 0;
    return picolm_gpu_residual_add(x, x, r, 1, dim, dim, device) &&
           picolm_gpu_rmsnorm_dev(out, x, weight, dim, eps, device);
}

int picolm_gpu_matmul_dev_swiglu(picolm_gpu_tensor_t *t, float *y_dev, float *gate_dev, const float *up_dev,
                                 int S, int device) {
    if (!t) return 0;
    return picolm_gpu_silu_mul_dev(gate_dev, up_dev, (size_t)S * t->I, device) &&
           picolm_gpu_matmul_dev(t, y_dev, gate_dev, S, device, 0, 0);
}
