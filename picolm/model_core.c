#include "model.h"
#include "model_internal.h"
#include "tools/q4probe/qprobe.h"
#include "tensor.h"
#include "quant.h"
#include "steer.h"

/* qprobe helpers (qprobe_picolm.c, always linked -- see MODEL_SRCS).
 *
 * These used to sit behind `#ifdef PICOLM_QPROBE`, but nothing ever defines
 * that symbol: the Makefile does not, and qprobe_picolm.c is compiled into
 * every build unconditionally, no-opping at runtime when PICOLM_QPROBE is
 * unset. So the #ifdef silently replaced every hook in this file with a no-op
 * macro and ONLY model_qwen4.c (which declares them without a guard) could
 * dump anything. That is why a qprobe run on a non-Qwen4 model produced a dump
 * with no arch/n_vocab/pos and failed the comparability gate. The declarations
 * live in tools/q4probe/qprobe.h (included above). */
static int qp_at(int pos) { return pos == qprobe_target_pos(); }

/* qprobe model/prompt helpers (used by both qprobe and non-qprobe builds) */
static const char *qprobe_model(model_t *m) { return "?"; }
static const char *qprobe_prompt(model_t *m) {
    (void)m;
    const char *p = getenv("PICOLM_QPROBE_PROMPT");
    return p ? p : "";
}

/* SSM verification debug: guarded by compile-time PICOLM_SSM_VERIFY define.
 * When undefined, the macro expands to 0, eliminating all debug code at compile time.
 * When defined, falls back to _SSM_DBG for runtime toggle. */
#ifdef PICOLM_SSM_VERIFY
#define _SSM_DBG 1
#else
#define _SSM_DBG (0)
#endif
/* Runtime debug toggle (also checked in model_core.c prefill path) */
#ifndef _PICOLM_DBG_RUNTIME
#define _PICOLM_DBG_RUNTIME (getenv("PICOLM_SSM_DBG")&&getenv("PICOLM_SSM_DBG")[0]!='0')
#endif
#include <inttypes.h>

#if defined(__APPLE__) && defined(__ppc__) && defined(__ALTIVEC__)
#include <altivec.h>
#undef bool
#undef pixel
#undef vec_add
#endif

/* Mac OS X uses MAP_ANON instead of MAP_ANONYMOUS */
#if defined(__APPLE__) && !defined(MAP_ANONYMOUS)
#define MAP_ANONYMOUS MAP_ANON
#endif

/* aligned_alloc is C11; provide fallback for C99 / old macOS */
#if !defined(__STDC_VERSION__) || __STDC_VERSION__ < 201112L
/* valloc returns page-aligned memory (4096), which satisfies any
 * alignment up to a page. All current callers ask for 64-byte alignment.
 * valloc'd memory is free()-able like any other malloc'd memory. */
#define aligned_alloc(a, s) valloc((s) + (a) - 1)
#endif

#include <stdio.h>
#include <assert.h>
#include <inttypes.h>
#include <stdlib.h>
/* DJGPP: no alloca.h needed, uses __builtin_alloca */
#include <string.h>
#include <math.h>
#include <sys/types.h>
#if !defined(_WIN32) && !defined(__DJGPP__) && !defined(__FreeBSD__)
/* Mac OS X Tiger: resource.h uses struct timeval but doesn't include time.h */
#if defined(__APPLE__)
#include <sys/time.h>
#endif
#include <sys/resource.h>
#include <alloca.h>
#elif defined(__FreeBSD__) && !defined(_WIN32) && !defined(__DJGPP__)
#include <sys/resource.h>
#include <stdlib.h>  /* alloca() in <stdlib.h> on FreeBSD */
#endif

#include "type_dispatch.h"   /* type_info_table: not GPU-specific, needed by model_load */
#ifdef PICOLM_GPU
#include "backend_gpu.h"
#ifdef PICOLM_CUDA
extern int cudaProfilerStart(void);
extern int cudaProfilerStop(void);
#endif
#endif
#ifdef PICOLM_VIZ
#include "viz.h"
#endif
#include <errno.h>
#include <time.h>
#ifdef _OPENMP
#include <omp.h>
#endif
#ifdef PICOLM_NEON
#include <arm_neon.h>
#endif
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <malloc.h>
#define SECURITY_WIN32
#include <security.h>
#include <accctrl.h>
#include <aclapi.h>
#elif !defined(PICOLM_DOS) && !defined(_WIN32)
#include <sys/mman.h>
/* Mac OS X Tiger: resource.h uses struct timeval but doesn't include time.h */
#if defined(__APPLE__)
#include <sys/time.h>
#endif
#include <sys/resource.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>
#elif defined(_WIN32)
#include <sys/stat.h>
#include <stdint.h>
#include <pthread.h>
#endif

/* ---- Prefill phase timer: PICOLM_PREFILL_PROF=1 prints wall time per phase of the batched
 * forward (summed over layers) after every batched call. Marks sit at the END of a phase and
 * attribute the time since the previous mark; everything is a no-op when the env var is unset. ---- */
#include <time.h>
static int pp_on = -1;
static double pp_acc[8], pp_t;
static const char *const pp_names[8] = {
    "rmsnorm (input)", "Q projection", "K+V projection", "RoPE + KV-cache store (+Q/KV prep)",
    "attention", "output proj + gate + residual", "FFN (norm, gate/up, silu, down, residual)", "other" };
#if !defined(PICOLM_DOS)
#if defined(_WIN32)
static double pp_now(void) { LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t); return (double)t.QuadPart / (double)f.QuadPart * 1000.0; }
#else
static double pp_now(void) {
#ifdef CLOCK_MONOTONIC
    struct timespec ts; clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1e3 + ts.tv_nsec * 1e-6;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC * 1e3;
#endif
}
#endif
#define PP_BEGIN() do { if (pp_on < 0) pp_on = getenv("PICOLM_PREFILL_PROF") != NULL; if (pp_on) pp_t = pp_now(); } while (0)
#define PP_MARK(i) do { if (pp_on) { double _t = pp_now(); pp_acc[i] += _t - pp_t; pp_t = _t; } } while (0)
#else
#define PP_BEGIN() do {} while (0)
#define PP_MARK(i) do {} while (0)
#endif
static void pp_report(int n_tokens, int n_layers) {
    if (pp_on != 1 || n_tokens < 2) return;
    double sum = 0; for (int i = 0; i < 7; i++) sum += pp_acc[i];
    fprintf(stderr, "[PREFILL-PROF] n_tokens=%d layers=%d  timed=%.0f ms (%.1f ms/token)\n", n_tokens, n_layers, sum, sum / n_tokens);
    for (int i = 0; i < 7; i++) fprintf(stderr, "  %-44s %9.1f ms  %5.1f%%\n", pp_names[i], pp_acc[i], sum > 0 ? 100.0 * pp_acc[i] / sum : 0.0);
    fprintf(stderr, "  [sub] %-42s %9.1f ms  (%.1f ms/layer)\n", "spark gate matmul", pp_acc[7], n_layers > 0 ? pp_acc[7] / n_layers : 0.0);
    memset(pp_acc, 0, sizeof pp_acc);
}

/* Tokens per batched-prefill compute chunk. See model.h for why this is
 * shared between the allocator and the forward pass. Cached because it is
 * read from an allocation path and from a per-prefill-call path. */
/* Model-chosen default for picolm_prefill_ubatch() when PICOLM_UBATCH is not
 * set; only effective before the first picolm_prefill_ubatch() call. */
static int g_ubatch_default = PICOLM_PREFILL_UBATCH_DEFAULT;
void picolm_prefill_ubatch_set_default(int n) { if (n > 0) g_ubatch_default = n; }

int glm5_prefill_max_tokens(void) {
    static int cached = 0;
    if (cached > 0) return cached;
    const char *ev = getenv("PICOLM_GLM5_UBATCH");
    int n = ev ? atoi(ev) : 0;
    if (n <= 0) n = 512;
    if (n < 16) n = 16;
    if (n > 8192) n = 8192;
    cached = n;
    return cached;
}

int picolm_prefill_ubatch(void) {
    static int cached = 0;
    if (cached > 0) return cached;
    const char *ev = getenv("PICOLM_UBATCH");
    int n = ev ? atoi(ev) : 0;
    if (n <= 0) n = g_ubatch_default;
    cached = n;
    return cached;
}

/* Forward declarations from backend_gpu.cu (avoids nvcc extern "C" overload
 * confusion when backend_gpu.h is included from the .cu compilation unit). */
extern int picolm_gpu_pipeline_batch_alloc(int dim, int q_dim, int kv_dim, int ffn_hidden,
                                            int xb_stride, int max_ubatch, int device);
extern int picolm_gpu_prealloc_q8(size_t max_xq_bytes, size_t max_xd_bytes, int device);
extern int picolm_gpu_ssm_head_permute_batch_dev(float *dst, const float *src,
                                                  const int *head_map,
                                                  int head_dim, int n_heads,
                                                  int n_tokens, int src_stride,
                                                  int dst_stride, int device);
#ifdef PICOLM_SSM_VERIFY
extern void picolm_gpu_debug_tensor(const char *name, void *tensor, int device, int layer, int dump_weights);
#endif

#if defined(__APPLE__) && defined(__ppc__) && defined(__ALTIVEC__)
/* Swap uint16 values in-place using Altivec vec_perm.
 * Uses static 64-byte aligned buffer to avoid alignment issues. */
static char _f16swap_buf[64] __attribute__((aligned(64)));
static unsigned char _f16swap_mask[16] __attribute__((aligned(64))) =
    {1,0,3,2,5,4,7,6,9,8,11,10,13,12,15,14};
static vector unsigned char _f16swap_vmask;

void swap_f16_block(uint16_t *dst, size_t n) {
    /* Lazily initialize the permute mask from the static array */
    static int initialized = 0;
    if (!initialized) {
        _f16swap_vmask = vec_ld(0, (const unsigned char *)_f16swap_mask);
        initialized = 1;
    }
    vector unsigned char vm = _f16swap_vmask;
    size_t i;
    for (i = 0; i + 8 <= n; i += 8) {
        memcpy(_f16swap_buf, dst + i, 16);
        vector unsigned char v = (vector unsigned char)vec_ld(0, (const unsigned char*)_f16swap_buf);
        vector unsigned char s = vec_perm(v, v, vm);
        vec_st(s, 0, (unsigned char*)_f16swap_buf);
        memcpy(dst + i, _f16swap_buf, 16);
    }
    for (; i < n; i++) dst[i] = GGUF_LE16(dst[i]);
}
#elif defined(__APPLE__) && defined(__ppc__)
/* Scalar fallback for PPC without Altivec (G3). */
void swap_f16_block(uint16_t *dst, size_t n) {
    for (size_t i = 0; i < n; i++) dst[i] = GGUF_LE16(dst[i]);
}
#else
/* swap_f16_block not needed on LE; parse_gguf swap loop is PPC-only */
#endif

/* Runtime prefault: when set, prepare_mmap() touches every 4KB page of the
 * mmap region to bring the model into the page cache before inference. */
static int g_do_prefault = 0;

/* Benchmark layer callback -- exported for use by model_ssm.c GPU prefill path */
bench_layer_cb_t g_bench_cb = NULL;
void *g_bench_user_data = NULL;
/* Prefill flag: set during prefill so gemma3n's per-token fallback knows to
 * report is_prefill=1 in bench_emit. */
int g_is_prefill = 0;

void model_set_bench_callback(bench_layer_cb_t cb, void *user_data) {
    g_bench_cb = cb;
    g_bench_user_data = user_data;
}

/* Get per-layer weight size in bytes for bandwidth calculation */
size_t layer_weight_size(model_t *m, int l) {
    model_weights_t *w = &m->weights;
    layer_weights_t *lw = &w->layers[l];
    size_t sz = 0;
    int dim = m->config.n_embd;
    int n_ffn = m->config.n_ffn;
    int head_dim = m->config.head_dim;
    int n_heads = m->config.n_heads;
    int n_kv_heads = m->config.n_kv_heads;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;

    /* Attention or SSM attention path */
    if (m->config.has_ssm && lw->attn_qkv) {
        /* SSM layer: attn_qkv [dim, conv_dim], attn_gate_ssm [dim, ssm_d_inner],
         * ssm_out [ssm_d_inner, dim], ssm_conv1d [d_conv, conv_dim],
         * ssm_alpha [dim, dt_rank], ssm_beta [dim, dt_rank],
         * ssm_a [dt_rank], ssm_dt [dt_rank], ssm_norm [head_v_dim] */
        int conv_dim = 2 * m->config.ssm_d_state * m->config.ssm_n_group + m->config.ssm_d_inner;
        int ssm_d_inner = m->config.ssm_d_inner;
        int dt_rank = m->config.ssm_dt_rank;
        int head_v_dim = ssm_d_inner / dt_rank;

        sz += gguf_type_row_size(lw->type_attn_qkv, conv_dim) * dim;
        sz += gguf_type_row_size(lw->type_attn_gate_ssm, ssm_d_inner) * dim;
        sz += gguf_type_row_size(lw->type_ssm_out, dim) * ssm_d_inner;
        sz += gguf_type_row_size(lw->type_ssm_conv1d, conv_dim) * m->config.ssm_d_conv;
        sz += gguf_type_row_size(lw->type_ssm_alpha, dt_rank) * dim;
        sz += gguf_type_row_size(lw->type_ssm_beta, dt_rank) * dim;
        sz += gguf_type_row_size(lw->type_ssm_a, 1) * dt_rank;
        sz += gguf_type_row_size(lw->type_ssm_dt, 1) * dt_rank;
        sz += gguf_type_row_size(GGUF_TYPE_F32, 1) * head_v_dim; /* ssm_norm is always F32 */
    } else if ((m->config.is_gpt2 || m->config.is_gptneox) && lw->attn_qkv) {
        /* GPT-2/GPTNeoX: fused QKV [dim, 3*dim], output [dim, dim] */
        sz += gguf_type_row_size(lw->type_attn_qkv, 3 * dim) * dim;
        sz += gguf_type_row_size(lw->type_attn_output, dim) * dim;
        /* Biases (F32) */
        sz += 3 * dim * sizeof(float); /* attn_qkv.bias */
        sz += dim * sizeof(float);      /* attn_output.bias */
    } else if (lw->attn_q) {
        /* Standard attention: attn_q [dim, q_full_dim], attn_k [dim, kv_dim],
         * attn_v [dim, kv_dim], attn_output [q_dim, dim] */
        int q_full_dim = (m->config.has_ssm && lw->is_attn_layer) ? (q_dim * 2) : q_dim;
        sz += gguf_type_row_size(lw->type_attn_q, q_full_dim) * dim;
        sz += gguf_type_row_size(lw->type_attn_k, kv_dim) * dim;
        sz += gguf_type_row_size(lw->type_attn_v, kv_dim) * dim;
        sz += gguf_type_row_size(lw->type_attn_output, dim) * q_dim;
    }

    /* FFN (shared by both SSM and attention layers) */
    if (lw->ffn_gate) {
        sz += gguf_type_row_size(lw->type_ffn_gate, n_ffn) * dim;
    }
    if (lw->ffn_up) {
        sz += gguf_type_row_size(lw->type_ffn_up, n_ffn) * dim;
    }
    if (lw->ffn_down) {
        sz += gguf_type_row_size(lw->type_ffn_down, dim) * n_ffn;
    }
    /* MoE tensors: 3D [dim0, dim1, n_expert], stored row-major (dim0 fastest) */
    if (lw->ffn_gate_exps) {
        int n_ff_exp = m->config.n_ff_exp;
        int n_expert = m->config.n_expert;
        /* [dim, n_ff_exp, n_expert]: n_expert * n_ff_exp rows of dim elements */
        sz += (size_t)n_expert * n_ff_exp * gguf_type_row_size(lw->type_ffn_gate_exps, dim);
    }
    if (lw->ffn_up_exps) {
        int n_ff_exp = m->config.n_ff_exp;
        int n_expert = m->config.n_expert;
        sz += (size_t)n_expert * n_ff_exp * gguf_type_row_size(lw->type_ffn_up_exps, dim);
    }
    if (lw->ffn_down_exps) {
        int n_ff_exp = m->config.n_ff_exp;
        int n_expert = m->config.n_expert;
        /* [n_ff_exp, dim, n_expert]: n_expert * dim rows of n_ff_exp elements */
        sz += (size_t)n_expert * dim * gguf_type_row_size(lw->type_ffn_down_exps, n_ff_exp);
    }
    if (lw->ffn_gate_inp) {
        int n_expert = m->config.n_expert;
        sz += gguf_type_row_size(lw->type_ffn_gate_inp, n_expert) * dim;
    }
    if (lw->ffn_gate_inp_shexp) {
        /* [dim] — quantization type varies (F32, Q4_K, etc.) */
        sz += gguf_type_row_size(lw->type_ffn_gate_inp_shexp, dim);
    }
    if (lw->ffn_gate_shexp) {
        int n_ff_shexp = m->config.n_ff_shexp;
        sz += gguf_type_row_size(lw->type_ffn_gate_shexp, n_ff_shexp) * dim;
    }
    if (lw->ffn_up_shexp) {
        int n_ff_shexp = m->config.n_ff_shexp;
        sz += gguf_type_row_size(lw->type_ffn_up_shexp, n_ff_shexp) * dim;
    }
    if (lw->ffn_down_shexp) {
        int n_ff_shexp = m->config.n_ff_shexp;
        sz += gguf_type_row_size(lw->type_ffn_down_shexp, dim) * n_ff_shexp;
    }
    return sz;
}

/* Invoke the benchmark callback for a completed layer */
void bench_emit(int l, int is_prefill, double elapsed_ms, long minflt, long majflt) {
    if (!g_bench_cb) return;
    g_bench_cb(l, is_prefill, elapsed_ms, minflt, majflt, g_bench_user_data);
}

/* Inline-like macro for benchmarking a layer: defined in model_internal.h */

void model_set_prefault(int v) {
    g_do_prefault = v;
}

/* Check if AVX2 is available at runtime (for repack decision) */
static int cpu_has_avx2(void) {
#ifdef PICOLM_AVX2
    return 1;
#else
    return 0;
#endif
}

/* AVX2/AVX horizontal sum: reduce 8 FP32 lanes to one float */
#if defined(PICOLM_AVX2) || defined(PICOLM_AVX)
#endif /* PICOLM_AVX2 || PICOLM_AVX */

static void repack_model_weights_q4_0x8(model_t *m);

#ifdef _WIN32
#define WIN32_LEAN_AND_MEAN
#ifndef HAVE_WINDOWS_H
#include <windows.h>

#endif
#endif
/* Prefault: touch one byte per 4KB page of the mmap region to bring the
 * entire model into the page cache before inference begins.
 *
 * On Linux this triggers synchronous readahead through the page cache,
 * eliminating page-fault latency during prefill. A 10 GB model (~2.5M
 * pages) typically faults in within 1-2 seconds on an SSD.
 *
 * Uses volatile reads to prevent the compiler from optimizing the loop
 * away. The accesses are spread across the entire mapping so the OS
 * issues readahead for all pages, not just the first few. */
void _do_prefault(const void *addr, size_t size) {
    size_t pages = (size + 4095) / 4096;
    const volatile char *p = (const volatile char *)addr;
    for (size_t off = 0; off < size; off += 4096)
        (void)p[off];
    fprintf(stderr, "Prefaulted %ld pages (%.1f MB)\n", (long)pages, (double)size / (1024.0 * 1024.0));
}

void prepare_mmap(const void *addr, size_t size) {
    if (!g_do_prefault) return;
    _do_prefault(addr, size);
}

void model_prefault(model_t *m) {
    int n = m->n_splits > 0 ? m->n_splits : 1;
    for (int i = 0; i < n; i++) {
        if (m->splits[i].mmap_addr) {
            _do_prefault(m->splits[i].mmap_addr, m->splits[i].mmap_size);
        }
    }
}


/* ---- RoPE scaling: CLI override plumbing ----
 * picolm.c (and any other frontend) calls model_set_rope_overrides() with
 * whatever the user gave on the command line before calling model_load().
 * model_load() applies these on top of the GGUF-derived config before the
 * RoPE tables are built. Kept as a small global (like g_do_prefault above)
 * rather than threading extra params through model_load()'s signature,
 * which every caller (server.c, benchmark harnesses, safetensors loader)
 * would otherwise need to be updated for. */
static rope_cli_overrides_t g_rope_overrides;
static int g_rope_overrides_set = 0;
static int g_cli_ngl = -9999; /* -9999 = not set; 0 = no GPU layers; >0 = n layers; other <0 = all */

void model_set_rope_overrides(const rope_cli_overrides_t *ov) {
    g_rope_overrides = *ov;
    g_rope_overrides_set = 1;
}

void model_set_ngl(int ngl) {
    g_cli_ngl = ngl;
}

/* -ngl as given on the CLI (-9999 = not set), for the GLM-5 GPU hybrid which
 * resolves its own layer residency: 0 = stream every layer's weights at
 * prefill, N = layers [0, N) resident, < 0 = all resident. */
int model_cli_ngl(void) {
    return g_cli_ngl;
}

/* Apply CLI overrides on top of whatever parse_gguf() (or the safetensors
 * config loader) already populated. Must run before init_rope_tables().
 * Not static: also called from safetensors.c's model_load_safetensors(). */
void apply_rope_cli_overrides(model_config_t *cfg) {
    if (!g_rope_overrides_set) return;
    const rope_cli_overrides_t *ov = &g_rope_overrides;

    if (ov->set_type) {
        cfg->rope_scaling_type = ov->type;
        /* --rope-type none: force pure vanilla RoPE regardless of what the
         * model's own metadata (or --rope-scale) says. */
        if (ov->type == 0) cfg->rope_freq_scale = 1.0f;
    }
    if (ov->set_base && ov->base != 0.0f)   cfg->rope_freq_base = ov->base;
    /* --rope-scale 0 means "auto from model" (i.e. leave GGUF value alone). */
    if (ov->set_scale && ov->scale != 0.0f) cfg->rope_freq_scale = ov->scale;
    if (ov->set_ext_factor)   cfg->rope_ext_factor = ov->ext_factor;
    if (ov->set_attn_factor)  cfg->rope_yarn_attn_factor = ov->attn_factor;
    if (ov->set_beta_fast)    cfg->rope_beta_fast = ov->beta_fast;
    if (ov->set_beta_slow)    cfg->rope_beta_slow = ov->beta_slow;
    if (ov->set_orig_ctx)     cfg->rope_ctx_orig = ov->orig_ctx;
}

/* ---- Pre-compute RoPE cos/sin lookup tables (linear / YaRN / LongRoPE) ----
 *
 * Reference: llama.cpp's rope_yarn() (ggml-cpu/ops.cpp) + the context-level
 * ext_factor/mscale resolution in llama-context.cpp. See rope_scaling_plan.md
 * sections 2 and 4 for the full derivation.
 *
 * scaling_type: 0=none (vanilla RoPE, freq_scale forced to 1.0 by the
 * resolve step below), 1=linear (freq_scale interpolation only, no ramp),
 * 2=yarn (interpolation/extrapolation ramp + magnitude scaling),
 * 3=longrope (same math as yarn, but with per-dimension freq_factors from
 * GGUF tensors dividing theta before the ramp is applied). */

/* YaRN interpolation ramp: ~1.0 for i0 < 2*low (interpolation zone),
 * ~0.0 for i0 > 2*high (extrapolation zone), linear in between. */
static float rope_yarn_ramp(float low, float high, float i0) {
    float y = (i0 / 2.0f - low) / fmaxf(0.001f, high - low);
    return 1.0f - fminf(1.0f, fmaxf(0.0f, y));
}

/* YaRN correction-dimension boundaries: which rotary dimensions are treated
 * as "low frequency" (interpolated) vs "high frequency" (extrapolated). */
static void rope_yarn_corr_dims(int n_dims, int n_ctx_orig, float freq_base,
                                 float beta_fast, float beta_slow, float dims[2]) {
    const float pi = 3.14159265358979f;
    float start = floorf((float)n_dims * logf((float)n_ctx_orig / (beta_fast * 2.0f * pi)) / (2.0f * logf(freq_base)));
    float end   = ceilf((float)n_dims * logf((float)n_ctx_orig / (beta_slow * 2.0f * pi)) / (2.0f * logf(freq_base)));
    dims[0] = fmaxf(0.0f, start);
    dims[1] = fminf((float)(n_dims - 1), end);
}

/* Resolve the effective YaRN ext_factor: user/model value if given (>= 0),
 * else 1.0 for YaRN, 0.0 for everything else. Type "none" always forces 0. */
static float resolve_rope_ext_factor(const model_config_t *c) {
    if (c->rope_scaling_type == 0) return 0.0f;
    float ext_factor = c->rope_ext_factor;
    if (ext_factor < 0.0f) ext_factor = (c->rope_scaling_type == 2 || c->rope_scaling_type == 3) ? 1.0f : 0.0f;
    return ext_factor;
}

/* Resolve the effective YaRN magnitude scale ("mscale"). This bakes in the
 * DeepSeek-V2-style yarn_log_multiplier special case and cancels the log
 * term that rope_yarn() would otherwise apply a second time per-dimension,
 * so the per-position loop below can just multiply by this single value. */
static float resolve_rope_mscale(const model_config_t *c, float ext_factor) {
    float mscale = 1.0f;
    if (ext_factor != 0.0f && c->rope_freq_scale > 0.0f) {
        float factor = 1.0f / c->rope_freq_scale;
        if (factor > 1.0f) {
            if (c->rope_yarn_log_mul != 0.0f) {
                /* DeepSeek V2 path: ratio of two get_mscale() evaluations */
                float m1 = 0.1f * 1.0f * logf(factor) + 1.0f;
                float m2 = 0.1f * c->rope_yarn_log_mul * logf(factor) + 1.0f;
                mscale = m1 / m2;
            } else {
                mscale = 0.1f * logf(factor) + 1.0f;
            }
            /* Cancel the "mscale *= 1 + 0.1*log(1/freq_scale)" that
             * rope_yarn() applies inline whenever ext_factor != 0. */
            mscale *= 1.0f / (1.0f + 0.1f * logf(factor));
        }
    }
    mscale *= (c->rope_yarn_attn_factor != 0.0f ? c->rope_yarn_attn_factor : 1.0f);
    mscale *= (c->rope_attn_factor != 0.0f ? c->rope_attn_factor : 1.0f);
    return mscale;
}


static void build_rope_table(float *cos_tbl, float *sin_tbl, const model_config_t *c,
                              float freq_base, const float *freq_factors,
                              float ext_factor, float mscale);

/* Build an arbitrary RoPE table with an explicit mscale and ext_factor.
 *
 * DeepSeek V3 needs this: llama.cpp's deepseek2 graph passes
 *   attn_factor_scaled = 1 / (1 + 0.1*log(1/freq_scale))
 * as the RoPE table's magnitude factor, while folding
 *   mscale = 1 + rope_yarn_log_mul * log(1/freq_scale)
 * into the attention score scale instead. PicoLM's resolve_rope_mscale()
 * implements a different (ratio-of-two-get_mscale) convention that assumes
 * the rope math applies the inline mscale itself, which build_rope_table()
 * does not -- so it cannot be reused here without altering other arches. */
void rope_build_table_ext(const model_config_t *c, float *cos_tbl, float *sin_tbl,
                          float mscale, float ext_factor) {
    build_rope_table(cos_tbl, sin_tbl, c, c->rope_freq_base, NULL, ext_factor, mscale);
}

/* Shared table builder for both the global and SWA tables. freq_base and
 * freq_factors are passed explicitly since SWA layers use a different base
 * (and, in principle, could have their own factors, though no known model
 * combines SWA with LongRoPE today). */
static void build_rope_table(float *cos_tbl, float *sin_tbl, const model_config_t *c,
                              float freq_base, const float *freq_factors,
                              float ext_factor, float mscale) {
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : c->head_dim;
    int half_dim = rope_dim / 2;
    float freq_scale = c->rope_freq_scale;

    float corr_dims[2] = { 0.0f, (float)(rope_dim - 1) };
    if (ext_factor != 0.0f) {
        uint32_t n_ctx_orig = c->rope_ctx_orig > 0 ? c->rope_ctx_orig : (uint32_t)c->max_seq_len;
        rope_yarn_corr_dims(rope_dim, (int)n_ctx_orig, freq_base, c->rope_beta_fast, c->rope_beta_slow, corr_dims);
    }

    for (int pos = 0; pos < c->max_seq_len; pos++) {
        float *cos_row = cos_tbl + (size_t)pos * half_dim;
        float *sin_row = sin_tbl + (size_t)pos * half_dim;

        for (int i = 0; i < half_dim; i++) {
            /* Computed directly per (pos, i) via powf(), NOT via repeated
             * multiplication by theta_scale. This is deliberate: with
             * freq_scale=1.0, ext_factor=0.0, freq_factors=NULL (the
             * defaults for every model that predates this feature), this
             * must produce output BIT-IDENTICAL to the original
             * init_rope_tables(), since existing users may depend on exact
             * reproducibility for already-deployed models. Incremental
             * theta accumulation (theta *= theta_scale across i) drifts by
             * up to ~1e-4 from the direct powf() value by the time i
             * reaches half_dim -- harmless for model quality, but an
             * unnecessary and easily avoidable regression since this is a
             * one-time load-time cost, not a hot loop. */
            float theta = (float)pos / powf(freq_base, (float)(2 * i) / (float)rope_dim);
            float ff = freq_factors ? freq_factors[i] : 1.0f;
            float theta_extrap = (ff != 0.0f) ? theta / ff : theta;
            float theta_interp = freq_scale * theta_extrap;
            float theta_final = theta_interp;

            if (ext_factor != 0.0f) {
                float ramp = rope_yarn_ramp(corr_dims[0], corr_dims[1], (float)(i * 2)) * ext_factor;
                theta_final = theta_interp * (1.0f - ramp) + theta_extrap * ramp;
            }

            cos_row[i] = cosf(theta_final) * mscale;
            sin_row[i] = sinf(theta_final) * mscale;
        }
    }
}

/* Select which per-dimension LongRoPE freq_factors tensor applies, if any.
 * llama.cpp's rule (llama-model.cpp): the explicit rope_freqs tensor always
 * wins if present; otherwise pick "long" or "short" factors depending on
 * whether we're running past the model's original training context.
 * Factors are duplicated identically across layers in GGUF, so layer 0's
 * copy is representative. Returns NULL (i.e. "use factor 1.0 everywhere",
 * a graceful no-op) if the model has no LongRoPE tensors at all. */
static const float *select_rope_freq_factors(const model_t *m) {
    const model_config_t *c = &m->config;
    if (c->rope_scaling_type != 3 /* LONGROPE */ || c->n_layers <= 0) return NULL;
    const layer_weights_t *lw0 = &m->weights.layers[0];
    if (lw0->rope_freqs) return (const float *)lw0->rope_freqs;
    uint32_t n_ctx_orig = c->rope_ctx_orig > 0 ? c->rope_ctx_orig : (uint32_t)c->max_seq_len;
    if ((uint32_t)c->max_seq_len > n_ctx_orig && lw0->rope_factors_long) {
        return (const float *)lw0->rope_factors_long;
    }
    if (lw0->rope_factors_short) return (const float *)lw0->rope_factors_short;
    if (lw0->rope_factors_long) return (const float *)lw0->rope_factors_long; /* only one provided */
    fprintf(stderr, "WARN: rope.scaling.type=longrope but model has no rope_freqs/"
                     "rope_factors_long/rope_factors_short tensors; falling back to plain YaRN\n");
    return NULL;
}

static void init_rope_tables(model_t *m, run_state_t *s, const model_config_t *c) {
    float ext_factor = resolve_rope_ext_factor(c);
    s->rope_mscale = resolve_rope_mscale(c, ext_factor);
    s->rope_freq_factors = select_rope_freq_factors(m);
    build_rope_table(s->rope_cos, s->rope_sin, c, c->rope_freq_base,
                      s->rope_freq_factors, ext_factor, s->rope_mscale);
}

/* Initialize SWA RoPE tables (Gemma-3n uses freq_base=10000 for SWA layers,
 * Spark-X2.5 uses both different freq_base AND different rope_dim).
 * Scaling parameters (freq_scale, ext_factor, mscale) are shared with the
 * global tables -- per rope_scaling_plan.md's "SWA layers" edge case note. */
static void init_swa_rope_tables(run_state_t *s, const model_config_t *c) {
    float ext_factor = resolve_rope_ext_factor(c);
    float freq_base_swa = (c->rope_freq_base_swa > 0.0f) ? c->rope_freq_base_swa : 10000.0f;
    /* For Spark-X2.5, SWA layers use a different rope_dim (rope_dim_swa).
     * We temporarily swap rope_dim in a local config copy. */
    if (c->is_spark25 && c->rope_dim_swa > 0) {
        model_config_t c_swa = *c;
        c_swa.rope_dim = c->rope_dim_swa;
        build_rope_table(s->rope_cos_swa, s->rope_sin_swa, &c_swa, freq_base_swa,
                          s->rope_freq_factors, ext_factor, s->rope_mscale);
    } else {
        build_rope_table(s->rope_cos_swa, s->rope_sin_swa, c, freq_base_swa,
                          s->rope_freq_factors, ext_factor, s->rope_mscale);
    }
}

/* ---- Buffer allocation ---- */

/* Compute row size in bytes for a given KV cache type and number of elements */
/* kv_row_size: bytes for a GQA row (n_kv_heads * head_dim elements)
 * For FP16: n * sizeof(uint16_t)
 * For quantized types: quantized block layout for the full GQA row */
static size_t kv_row_size_gqa(kv_cache_type_t kv_type, int n_elements) {
    switch (kv_type) {
        case KV_CACHE_F16:  return (size_t)n_elements * sizeof(uint16_t);
        case KV_CACHE_Q8_0: return ((size_t)(n_elements / 32)) * sizeof(block_q8_0);
        case KV_CACHE_Q4_0: return ((size_t)(n_elements / 32)) * sizeof(block_q4_0);
        case KV_CACHE_TQ3:  return ((size_t)(n_elements / TQ3_BLOCK_SIZE)) * sizeof(block_tq3);
        case KV_CACHE_TQ4:  return ((size_t)(n_elements / TQ4_BLOCK_SIZE)) * sizeof(block_tq4);
    }
    return 0;
}

/* True when a KV cache type has a device attention/dequant path. Mirrors
 * kv_block_bytes() in backend_gpu_dequant.cuh and picolm_gpu_kv_set_type().
 * TQ3/TQ4 have both a GPU reader (kv_row_dequant / kv_row_load_f16) and a
 * GPU writer (picolm_gpu_kv_quant_store_kernel). */
static int kv_type_gpu_capable(kv_cache_type_t t) {
    return t == KV_CACHE_F16 || t == KV_CACHE_Q8_0 || t == KV_CACHE_Q4_0 ||
           t == KV_CACHE_TQ3  || t == KV_CACHE_TQ4;
}

/* kv_head_stride: byte offset between consecutive heads within a GQA row
 * For FP16: head_dim * sizeof(uint16_t)
 * For quantized: the quantized size of head_dim elements
 * (for head_dim=64: Q8_0=68, Q4_0=44, TQ3=28, TQ4=36) */
static size_t kv_head_stride(kv_cache_type_t kv_type, int head_dim) {
    switch (kv_type) {
        case KV_CACHE_F16:  return (size_t)head_dim * sizeof(uint16_t);
        case KV_CACHE_Q8_0: return ((size_t)(head_dim / 32)) * sizeof(block_q8_0);
        case KV_CACHE_Q4_0: return ((size_t)(head_dim / 32)) * sizeof(block_q4_0);
        case KV_CACHE_TQ3:  return ((size_t)(head_dim / TQ3_BLOCK_SIZE)) * sizeof(block_tq3);
        case KV_CACHE_TQ4:  return ((size_t)(head_dim / TQ4_BLOCK_SIZE)) * sizeof(block_tq4);
    }
    return 0;
}

#ifdef PICOLM_CUDA
/* KV streaming wants the mirror page-locked from the start (cudaMallocHost) instead of registering a heap block:
 * set by the loader just before kv_mirror_ensure(); the pointer lets the teardown pick the matching free. */
static int   g_kv_stream_auto = 0;     /* the streaming budget came from PICOLM_KV_STREAM_MIB=auto */
static int   g_kv_mirror_pin_device = -1;
static void *g_kv_mirror_pinned = NULL;
#endif
int kv_mirror_ensure(model_t *m);

int allocate_run_state(model_t *m, kv_cache_type_t kv_type_k, kv_cache_type_t kv_type_v,
                       int k_cache_hadamard, int v_cache_hadamard, int n_threads) {
    model_config_t *c = &m->config;
    run_state_t *s = &m->state;

    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : c->head_dim;
    int half_dim = rope_dim / 2;
    int q_dim = c->n_heads * c->head_dim;
    /* Qwen3.5 full attention: Q+gate joint = 2x q_dim */
    int q_full_dim = c->has_ssm ? (q_dim * 2) : q_dim;
    /* GPT-2/GPTNeoX: fused QKV needs 3*dim */
    int gpt2_qkv_dim = (c->is_gpt2 || c->is_gptneox) ? (3 * c->n_embd) : 0;
    /* Spark-X2.5: fused QKV needs q_dim + 2*kv_dim */
    int spark_qkv_dim = c->is_spark25 ? (c->n_heads * c->head_dim + 2 * c->n_kv_heads * c->head_dim) : 0;
    int ergo_qkv_dim = c->is_ergo ? (c->n_heads * c->head_dim + 2 * c->n_kv_heads * c->head_dim) : 0;
    /* SSM conv_dim may be larger */
    int ssm_conv_dim = c->has_ssm ? (2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner) : 0;
    int max_proj_dim = q_full_dim;
    if (gpt2_qkv_dim > max_proj_dim) max_proj_dim = gpt2_qkv_dim;
    if (spark_qkv_dim > max_proj_dim) max_proj_dim = spark_qkv_dim;
    if (ergo_qkv_dim > max_proj_dim) max_proj_dim = ergo_qkv_dim;
    if (ssm_conv_dim > max_proj_dim) max_proj_dim = ssm_conv_dim;
    int max_dim = (max_proj_dim > c->n_embd) ? max_proj_dim : c->n_embd;

    /* Calculate sizes for float buffers */
    size_t sz_x      = (size_t)c->n_embd * sizeof(float);
    size_t sz_xb     = (size_t)max_dim * sizeof(float);
    size_t sz_xb2    = (size_t)max_dim * sizeof(float);
    size_t sz_q      = (size_t)max_proj_dim * sizeof(float);
    /* Spark-X2.5: head-wise gate buffer */
    size_t sz_spark_gate = c->is_spark25 ? (size_t)c->n_heads * sizeof(float) : 0;
    /* att buffer removed (flash attention) */
    size_t sz_hb     = (size_t)c->n_ffn * sizeof(float);
    size_t sz_hb2    = (size_t)c->n_ffn * sizeof(float);
    size_t sz_logits = (size_t)c->vocab_size * sizeof(float);

    int scratch_dim = max_dim;
    if (c->n_ffn > scratch_dim) scratch_dim = c->n_ffn;
    if (c->vocab_size > scratch_dim) scratch_dim = c->vocab_size;
    size_t sz_scratch = (size_t)scratch_dim * sizeof(float);

    /* RoPE tables: cos and sin for each (position, dim_pair) */
    size_t sz_rope = (size_t)c->max_seq_len * half_dim * sizeof(float) * 2;
    /* SWA RoPE tables (Gemma-3n, Spark-X2.5, Muse-Glimmer) */
    if (c->is_gemma3n || c->is_spark25 || c->is_muse_glimmer) {
        int swa_half_dim = half_dim;
        if (c->is_spark25 && c->rope_dim_swa > 0) {
            int swa_hd = c->rope_dim_swa / 2;
            if (swa_hd > swa_half_dim) swa_half_dim = swa_hd;
        }
        sz_rope += (size_t)c->max_seq_len * swa_half_dim * sizeof(float) * 2;
    }

    /* Norm weights: (n_layers * 2 + 1) * n_embd + n_layers * head_dim * 2 (QK-norm)
     * + n_embd for output_norm_w (the carve skips n_norm + n_embd)
     * + GPT-2: n_layers * 2 (attn_norm_b + post_attn_norm_b) + 1 (output_norm_b) */
    size_t n_norm = (size_t)(c->n_layers * 2 + 1) * c->n_embd
                  + (size_t)c->n_layers * c->head_dim * 2 + c->n_embd;
    if (c->is_gpt2 || c->is_gptneox) {
        n_norm += (size_t)(c->n_layers * 2 + 1) * c->n_embd; /* LayerNorm biases */
    }
    if (c->is_stablelm) {
        n_norm += (size_t)(c->n_layers * 1 + 1) * c->n_embd; /* LayerNorm (attn_norm + output) */
    }
    size_t sz_norm = n_norm * sizeof(float);

    /* SSM state buffers (Qwen3.5) */
    size_t sz_ssm_conv = 0, sz_ssm_state = 0, sz_ssm_small = 0;
    if (c->has_ssm) {
        int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
        int head_v_dim = c->ssm_d_inner / c->ssm_dt_rank;
        /* Allocate conservatively: all n_layers * (conv_state + small arrays + state)
         * Only SSM layers actually use the buffers, but this avoids under-allocation. */
        int ssm_per_layer = (c->ssm_d_conv - 1) * conv_dim  /* conv_state */
                          + c->ssm_dt_rank * 3              /* a + dt + d (Mamba2 D skip) */
                          + (c->is_falcon_h1 ? c->ssm_d_inner : head_v_dim) /* norm: falcon-h1 ssm_norm is d_inner-wide, Qwen's is head_v_dim-wide */
                          + c->ssm_d_conv * conv_dim        /* conv1d weights */
                          + c->ssm_d_state * c->ssm_d_inner /* recurrent state */;
        sz_ssm_conv = sz_ssm_state = sz_ssm_small = 0;
        sz_ssm_small = (size_t)c->n_layers * ssm_per_layer * sizeof(float);
    }
    /* SSM scratch buffer (shared across SSM layers).
     *
     * This MUST match the carve in model_init_state() exactly. The two used to
     * be computed by different formulas: this one reserved
     *     conv_dim*3 + d_state*n_group*2 + d_inner*3 + dt_rank*4
     * while the carve consumed
     *     conv_dim + d_state*n_group*2 + d_inner + dt_rank*4
     *     + d_state*dt_rank*2 + d_state*dt_rank*4
     * which for Qwen3.6-27B is 57536 vs 53440 floats -- the carve ran 4096
     * floats (16 KB) past the end of the region reserved for it. It happened
     * to land in unused padding for that model, but it is a genuine
     * under-allocation: any model whose following region is tighter would have
     * its SSM scratch scribbled over by MoE/Gemma-3n/GLM-5 buffers.
     *
     * Keep the incremental form (repeated `+=`) so the two stay visually
     * comparable to the carve. */
    size_t sz_ssm_tmp = 0;
    if (c->has_ssm) {
        int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
        size_t n = 0;
        n += (size_t)conv_dim;                          /* conv_output        */
        n += (size_t)c->ssm_d_state * c->ssm_n_group * 2; /* q_conv + k_conv  */
        n += (size_t)c->ssm_d_inner;                    /* v_conv             */
        n += (size_t)c->ssm_dt_rank * 4;                /* alpha/gate/beta/ge */
        n += (size_t)c->ssm_d_state * c->ssm_dt_rank * 2; /* q_rep + k_rep    */
        n += (size_t)c->ssm_d_state * c->ssm_dt_rank * 4; /* sk/d_vals/ssm_out/final_output */
        sz_ssm_tmp = n * sizeof(float);
    }
    /* Gemma-3n buffers */
    size_t sz_gemma3n = 0;
    if (c->is_gemma3n) {
        int n_altup = c->n_altup;
        int n_embd = c->n_embd;
        int n_embd_altup = c->n_embd_altup;
        int laurel_rank = c->laurel_rank;
        sz_gemma3n += (size_t)n_altup * n_embd * sizeof(float);         /* altup_state (single-token) */
        sz_gemma3n += (size_t)n_altup * n_embd * sizeof(float);         /* predictions buffer */
        sz_gemma3n += (size_t)n_embd_altup * c->n_layers * sizeof(float); /* per_layer_inp */
        sz_gemma3n += (size_t)n_embd_altup * sizeof(float);              /* inp_gate_out */
        sz_gemma3n += (size_t)n_embd * sizeof(float);                    /* first_pred */
        sz_gemma3n += (size_t)n_embd * sizeof(float);                    /* laurel_out */
        sz_gemma3n += (size_t)n_altup * sizeof(float);                  /* router_out */
        /* Extra norm weights per layer */
        sz_gemma3n += (size_t)c->n_layers * n_embd * 5 * sizeof(float); /* attn_post, post_ffw, per_layer_post, laurel_post, router_norm */
        sz_gemma3n += (size_t)c->n_layers * n_embd * sizeof(float);     /* altup_correct_scale */
        /* Pre-dequantized small arrays per layer */
        sz_gemma3n += (size_t)c->n_layers * n_altup * n_altup * sizeof(float);        /* correct_coef [n_altup x n_altup] */
        sz_gemma3n += (size_t)c->n_layers * n_altup * n_altup * n_altup * sizeof(float); /* predict_coef [n_altup x n_altup*n_altup] */
        sz_gemma3n += (size_t)c->n_layers * (n_embd * laurel_rank + laurel_rank * n_embd) * sizeof(float); /* laurel_l + laurel_r */
        sz_gemma3n += (size_t)c->n_layers * n_embd * n_altup * sizeof(float); /* altup_router dequantized */
    }

    /* Muse-Glimmer: two extra norm weights per layer (attn_post_norm,
     * post_ffw_norm), carved separately like Gemma-3n's extra norms. */
    size_t sz_muse_glimmer = 0;
    if (c->is_muse_glimmer) {
        sz_muse_glimmer += (size_t)c->n_layers * c->n_embd * 2 * sizeof(float);
    }

    /* GLM-5 state: KDA recurrent state, MLA latent cache, hc scratch */
    size_t sz_glm5 = 0;
    if (c->is_glm5) {
        int kda_dim = c->glm5_kda_dim;
        int d_inner = c->glm5_n_kda_heads * kda_dim;
        int conv_dim = 3 * d_inner;
        int n_kda = c->glm5_n_kda;
        int n_mla = c->glm5_n_mla;
        sz_glm5 += (size_t)n_kda * (c->ssm_d_conv - 1) * conv_dim * sizeof(float);
        /* KDA recurrent state: n_heads * kda_dim * kda_dim per KDA layer */
        sz_glm5 += (size_t)n_kda * c->glm5_n_kda_heads * kda_dim * kda_dim * sizeof(float);
        /* MLA latent cache: n_mla_layers * max_seq * kv_lora */
        sz_glm5 += (size_t)n_mla * c->max_seq_len * c->glm5_kv_lora * sizeof(float);
        /* DSA indexer key+gate cache: n_mla_layers * max_seq * 2*idx_dim.
         * Row holds the LayerNorm'd indexer key and the pool gate concatenated
         * (the gate depends on the hidden state so it cannot be recomputed). */
        if (c->glm5_use_dsa && c->glm5_idx_dim > 0)
            sz_glm5 += (size_t)n_mla * c->max_seq_len * 2 * c->glm5_idx_dim * sizeof(float);
        /* hc streams: hc_x + hc_res [S*D each] */
        sz_glm5 += (size_t)2 * c->glm5_hc * c->n_embd * sizeof(float);
        /* hc_pre scratch: flat normed [S*D] + m vector [M=(2+S)*S] */
        sz_glm5 += (size_t)(c->glm5_hc * c->n_embd
                  + (2*c->glm5_hc + c->glm5_hc*c->glm5_hc)) * sizeof(float);
        /* hc_m: m[M] + post[S] + comb[S*S] */
        sz_glm5 += (size_t)((2*c->glm5_hc + c->glm5_hc*c->glm5_hc)
                  + c->glm5_hc + c->glm5_hc*c->glm5_hc) * sizeof(float);
        /* KDA per-token scratch: q,k,v,z,raw,conv_out,g,head_out [10*DI total]
         * + beta[H] + fa_out[KD]. (Layout must match glm5_kda_forward().) */
        sz_glm5 += (size_t)(10*d_inner + c->glm5_n_kda_heads + 2*kda_dim) * sizeof(float);
        /* MLA scratch: qr[QL] + qabs[KVL*NH] + kv[KVL] + ctx[KVL*NH] + scores[max_seq] */
        sz_glm5 += (size_t)(2*c->glm5_kv_lora * c->n_heads + c->glm5_q_lora
                  + c->glm5_kv_lora + c->max_seq_len) * sizeof(float);
        /* MoE routed-expert down-projection staging [n_embd] */
        sz_glm5 += (size_t)c->n_embd * sizeof(float);

        /* Batched-prefill arena: sized for GLM5_PREFILL_MAX_TOKENS tokens,
         * NOT max_seq_len (which is 1M for this model -- see the workplan's
         * context-length trap). model_forward_prefill_glm5() chunks into
         * GLM5_PREFILL_MAX_TOKENS-token ubatches, so this is a hard upper
         * bound regardless of the prompt length. */
        {
            int D = c->n_embd, S = c->glm5_hc;
            int DI = c->glm5_n_kda_heads * c->glm5_kda_dim;
            int KD = c->glm5_kda_dim, H = c->glm5_n_kda_heads;
            int M = (2 + S) * S + S + S * S;   /* hc m + pre/post + comb */
            size_t per_tok = (size_t)S * D      /* pf_hc_x: residual streams */
                           + (size_t)S * D      /* pf_hc_res: saved for hc_post */
                           + (size_t)D          /* pf_cur */
                           + (size_t)D          /* pf_attn */
                           + (size_t)S          /* pf_post */
                           + (size_t)S * S      /* pf_comb */
                           + (size_t)S * D + M  /* pf_hc_m: flat + m scratch */
                           + (size_t)3 * DI     /* pf_qkv */
                           + (size_t)DI         /* pf_z */
                           + (size_t)DI         /* pf_raw */
                           + (size_t)3 * DI     /* pf_conv */
                           + (size_t)DI         /* pf_head */
                           + (size_t)H          /* pf_beta */
                           + (size_t)KD         /* pf_fa */
                           + (size_t)DI         /* pf_gb */
                           + (size_t)DI         /* pf_fb: raw output [DI] */
                           + (size_t)(c->glm5_q_lora + 2*c->n_heads*c->glm5_mla_head_dim
                                      + c->glm5_kv_lora)  /* pf_mla: qr, q/o_concat, kv (MLA layers) */
                           + (size_t)c->n_expert; /* pf_moe_router */
            sz_glm5 += (size_t)GLM5_PREFILL_MAX_TOKENS * per_tok * sizeof(float);
        }
    }

    /* DeepSeek V3 (MLA) state: one compressed latent cache per attention
     * layer, holding [k_rope ; kv_lora] floats per position, plus per-token
     * attention scratch. Folded into sz_glm5 (same arena, carved separately). */
    if (c->is_deepseek2) {
        const int NH   = c->n_heads;
        const int KVL  = c->glm5_kv_lora;
        const int ROPE = c->ds2_rope;
        const int NOPE = c->ds2_nope;
        const int HV   = c->ds2_head_v;
        const int LROW = KVL + ROPE;      /* cache row width */
        /* latent cache: n_layers * max_seq * (KVL+ROPE) */
        sz_glm5 += (size_t)c->n_layers * c->max_seq_len * LROW * sizeof(float);
        /* per-token scratch (see ds2_mla_forward):
         *   qr[QL] + q[NH*KHK] + qabs[NH*KVL] + kvr[LROW] + ctx[NH*KVL]
         *   + scores[max_seq] + o_concat[NH*HV] */
        sz_glm5 += (size_t)(c->glm5_q_lora + (size_t)NH * c->glm5_mla_head_dim
                  + 2 * (size_t)NH * KVL + LROW + c->max_seq_len
                  + (size_t)NH * HV) * sizeof(float);
        /* cur + attn_out + glm5.moe_down (shared-expert staging) */
        sz_glm5 += (size_t)3 * c->n_embd * sizeof(float);
        /* dedicated DeepSeek YaRN RoPE tables (cos + sin) */
        sz_glm5 += (size_t)2 * c->max_seq_len * (c->ds2_rope / 2) * sizeof(float);
        /* dense-FFN staging is s->hb/hb2 (n_ffn wide), no extra here. */
        (void)NOPE;
    }

    /* MoE buffers */
    size_t sz_moe = 0;
    if (c->has_moe) {
        sz_moe += (size_t)c->n_expert * c->max_seq_len * sizeof(float);       /* expert_logits (batched) */
        sz_moe += (size_t)c->n_expert_used * sizeof(int);    /* expert_ids */
        sz_moe += (size_t)c->n_expert_used * sizeof(float);  /* expert_weights */
        sz_moe += (size_t)c->n_embd * sizeof(float);         /* moe_out */
        sz_moe += (size_t)c->n_ff_exp * sizeof(float) * 2;   /* hb_exp, hb2_exp */
        /* Pre-allocated quantization buffers — avoid per-expert malloc */
        sz_moe += (size_t)c->n_ff_exp * (size_t)c->n_expert_used * sizeof(float); /* gate_batch */
        sz_moe += (size_t)c->n_ff_exp * (size_t)c->n_expert_used * sizeof(float); /* up_batch */
        sz_moe += (size_t)c->n_embd * (size_t)c->n_expert_used * sizeof(float);   /* down_batch */
        sz_moe += gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_exp); /* down_qx */
        sz_moe += (c->n_ff_exp / 32) * sizeof(float);         /* down_qx_d */
        sz_moe += gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_embd); /* shared_qx */
        sz_moe += (c->n_embd / 32) * sizeof(float);           /* shared_qx_d */
        sz_moe += gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_shexp); /* shared_down_qx */
        sz_moe += (c->n_ff_shexp / 32) * sizeof(float);       /* shared_down_qx_d */

        /* Per-thread scratch for parallel MoE dispatch.
         * Each thread needs: gate_buf[n_ff_exp] + up_buf[n_ff_exp] + xb2_buf[n_embd]
         * + down_qx (Q8_0 row of n_ff_exp) + down_qx_d (n_ff_exp/32) + acc_buf[n_embd] */
        {
            size_t per_thread = 0;
            per_thread += (size_t)c->n_ff_exp * sizeof(float) * 2;   /* gate + up */
            per_thread += (size_t)c->n_embd * sizeof(float) * 2;     /* xb2 + acc */
            per_thread += gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_exp); /* down_qx */
            per_thread += (c->n_ff_exp / 32) * sizeof(float);        /* down_qx_d */
            per_thread = (per_thread + 31) / 32 * 32;                /* align to 32 bytes */
            sz_moe += per_thread * (size_t)n_threads;
        }

        /* Per-expert scratch: gate_buf, up_buf, down_qx, down_qx_d.
         * gate_batch_exp and up_batch_exp are [n_ff_exp * n_ctx] where
         * n_ctx is the actual context size used for this batch.
         * We use a moderate size: n_ff_exp * 128 (covers typical batches). */
        {
            size_t batch_max = c->max_seq_len;
            if (batch_max > 256) batch_max = 256;
            sz_moe += (size_t)c->n_ff_exp * batch_max * sizeof(float) * 2; /* gate_batch_exp + up_batch_exp */
        }
        sz_moe += gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_exp);   /* down_qx_exp */
        sz_moe += (c->n_ff_exp / 32) * sizeof(float);                /* down_qx_d_exp */

        /* Pre-allocated qx_all buffer for batched MoE.
         * Size: max_seq_len * (q8_row_blocks + nb_deltas) floats. */
        {
            size_t q8_rb = c->n_embd / 32;
            size_t q8_data_off = (q8_rb * sizeof(block_q8_0) + sizeof(float) - 1) / sizeof(float);
            size_t q8_buf_per_token = q8_data_off + q8_rb;
            sz_moe += (size_t)c->max_seq_len * q8_buf_per_token;
        }

        /* Shared expert batch buffers (gate+up for all tokens) */
        {
            size_t batch_max = c->max_seq_len;
            if (batch_max > 256) batch_max = 256;
            sz_moe += (size_t)c->n_ff_shexp * batch_max * sizeof(float) * 2; /* sh_gate + sh_up */
        }

        /* Per-token accumulator for MoE: [n_embd × n_expert_used × batch_max] */
        {
            size_t batch_max = c->max_seq_len;
            if (batch_max > 256) batch_max = 256;
            sz_moe += (size_t)c->n_embd * c->n_expert_used * batch_max * sizeof(float); /* moe_acc_batch */
        }

        /* mm_id buffers: allocated on-demand in moe_forward_batch (not at load time).
         * Sizes: [n_tokens * n_used * n_ff] for gate+up, [n_tokens * n_used * n_embd] for down.
         * Only needed during prefill (multi-token path); generation uses single-token moe_forward. */
        /* Scratch Q8_0 for mm_id down: n_ff_exp / 32 blocks + deltas */
        {
            size_t dnb = c->n_ff_exp / 32;
            sz_moe += gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_exp) + dnb * sizeof(float);
        }

        /* Per-expert down quantization buffers for batched mm_id.
         * Size: n_expert_used tokens × q8_buf_per_token floats per entry */
        {
            size_t q8_per_token = gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_exp) / sizeof(float)
                                + c->n_ff_exp / 32; /* blocks + deltas */
            sz_moe += c->n_expert_used * q8_per_token * sizeof(float) * 2; /* qx + qx_d, 2 = aligned padding */
        }

        /* Precomputed routing map: expert_assignments + expert_counts.
         * p is a float*, so every term must be a FLOAT count. This used to add
         * sizeof(int) bytes on the sizing side while the carve below advanced
         * a float pointer by the same number, so the two disagreed by 4x and
         * the MoE block overran the arena (silent heap corruption: the write
         * landed in a mapped-but-unowned page about 1 run in 4). */
        sz_moe += ((size_t)c->n_expert * c->max_seq_len * sizeof(int) + sizeof(float) - 1) / sizeof(float);
        sz_moe += ((size_t)c->n_expert * sizeof(int) + sizeof(float) - 1) / sizeof(float);

        /* Per-thread mm_down_qx_all: n_threads × 256 × down_q8_per_token */
        {
            size_t down_q8_rb = c->n_ff_exp / 32;
            size_t down_q8_data_off = (down_q8_rb * sizeof(block_q8_0) + sizeof(float) - 1) / sizeof(float);
            size_t down_q8_per_token = down_q8_data_off + down_q8_rb;
            /* FLOATS, like the carve: p is a float* and advances by
             * n_threads*256*down_q8_per_token of them. */
            sz_moe += (size_t)n_threads * 256 * down_q8_per_token * sizeof(float);
        }
    }

    /* DeepSeek V4.1-Flash state: hc streams, attention scratch, compressor, indexer */
    size_t sz_dsv41 = 0;
    if (c->is_deepseek41) {
        int hc = c->dsv41_hc;
        int D = c->n_embd;
        int nh = c->n_heads;
        int hd = c->head_dim;
        int ql = c->dsv41_q_lora;
        int og = c->dsv41_o_groups;
        int ol = c->dsv41_o_lora;
        int n_swa = c->dsv41_n_swa;
        int S = hc;
        (void)nh; (void)hd; (void)ql; (void)og; (void)ol;
        /* Sizing must come from the SAME descriptor the forward pass uses.
         * This block used to carry its own copy of the scratch arithmetic and
         * was a third place to forget a region (it did: the qprobe buffer). */
        sz_dsv41 += (size_t)c->n_layers * n_swa * hd * sizeof(float);  /* KV cache */
        /* Batched-prefill arena. Sized for the configured batch, which is
         * independent of max_seq_len: a long prompt is processed in chunks and
         * the compressor state / KV ring carry across the boundary. */
        sz_dsv41 += dsv41_pf_floats(c, dsv41_pf_max_tokens()) * sizeof(float);
        sz_dsv41 += (size_t)2 * S * D * sizeof(float);                 /* x + residual */
        sz_dsv41 += (size_t)3 * D * sizeof(float);                     /* cur/ffn/attn */
        sz_dsv41 += dsv41_scratch_size(c) * sizeof(float);             /* scratch arena */
        sz_dsv41 += dsv41_comp_floats(c) * sizeof(float);              /* compressed KV */
        sz_dsv41 += dsv41_state_floats(c) * sizeof(float);             /* compressor rings */
    }

    size_t total = sz_x + sz_xb + sz_xb2 + sz_q + sz_spark_gate +
                   sz_hb + sz_hb2 + sz_logits +
                   sz_scratch + sz_rope + sz_norm +
                   sz_ssm_conv + sz_ssm_state + sz_ssm_small + sz_ssm_tmp +
                   sz_gemma3n + sz_moe + sz_glm5 + sz_dsv41 + sz_muse_glimmer;

    /* Quantized KV cache: separate allocation (only for attention layers)
     * Full-row GQA layout: [layer][pos] -> GQA row of n_kv_heads*head_dim */

    /* Quantized KV cache requires head_dim to be a multiple of the quantization
     * block size (32 for Q8_0/Q4_0). This is because:
     *
     * 1. The K/V cache stores quantized blocks per-GQA-row, but attention reads
     *    access individual heads at head-stride offsets within that row.
     * 2. Each quantization block (32 elements) carries its own scale factor.
     *    If head_dim is not a multiple of 32, block boundaries fall in the
     *    middle of a head, so a single block's scale covers elements from two
     *    different heads. The per-head read stride cannot split blocks, so it
     *    either truncates the head (reading fewer than head_dim elements) or
     *    reads into the next head's data.
     *
     * Example: head_dim=48, Q8_0. Block 0 covers elements 0-31, Block 1 covers
     * elements 32-63. Head 0 owns elements 0-47, but Block 0 only provides
     * elements 0-31 with one scale, and Block 1 mixes elements 32-47 (head 0)
     * with 48-63 (head 1) under a shared scale. Reading head 0 at stride=34
     * bytes (1 block) yields only 32 of the 48 elements.
     *
     * llama.cpp enforces the same constraint in its flash attention path:
     *   "K cache type q8_0 with block size 32 does not divide n_embd_head_k=48"
     *
     * We check here and fall back to FP16 for any incompatible cache type.
     * This affects head_dim values like 48, 80, 112, ... (anything % 32 != 0). */
    {
        int blck_size = 32; /* Q8_0 and Q4_0 block size */
        if (kv_type_k != KV_CACHE_F16 && c->head_dim % blck_size != 0) {
            fprintf(stderr, "KV cache: head_dim=%d is not divisible by Q8_0/Q4_0 block size %d; "
                    "falling back K cache to f16\n", c->head_dim, blck_size);
            kv_type_k = KV_CACHE_F16;
        }
        if (kv_type_v != KV_CACHE_F16 && c->head_dim % blck_size != 0) {
            fprintf(stderr, "KV cache: head_dim=%d is not divisible by Q8_0/Q4_0 block size %d; "
                    "falling back V cache to f16\n", c->head_dim, blck_size);
            kv_type_v = KV_CACHE_F16;
        }
    }

    size_t sz_k_row = kv_row_size_gqa(kv_type_k, c->n_kv_heads * c->head_dim);
    size_t sz_v_row = kv_row_size_gqa(kv_type_v, c->n_kv_heads * c->head_dim);
    size_t sz_k_head = kv_head_stride(kv_type_k, c->head_dim);
    size_t sz_v_head = kv_head_stride(kv_type_v, c->head_dim);
    int attn_layer_count = 0;
    if (c->has_ssm) {
        for (int i = 0; i < c->n_layers; i++) {
            if (m->weights.layers[i].is_attn_layer) attn_layer_count++;
        }
    }
    int kv_layers = attn_layer_count > 0 ? attn_layer_count : c->n_layers;
    /* Gemma-3n: only first n_layer_kv_from_start layers have KV cache */
    if (c->is_gemma3n && c->n_layer_kv_from_start > 0 && c->n_layer_kv_from_start < kv_layers) {
        kv_layers = c->n_layer_kv_from_start;
    }
    /* DeepSeek V3 (MLA): the K/V cache is a single compressed latent
     * (kv_lora + rope) per position, held in s->glm5.mla_kv. The standard
     * GQA cache is never touched, so do not pay for it. */
    if (c->is_deepseek2) {
        kv_layers = 0;
        sz_k_row = 0;
        sz_v_row = 0;
    }
    /* DeepSeek V4.1-Flash: custom KV scheme (raw 128-slot ring + CSA/HCA
     * compressed caches). Standard GQA cache is not used. */
    if (c->is_deepseek41) {
        kv_layers = 0;
        sz_k_row = 0;
        sz_v_row = 0;
    }
    /* GQA layout: each position stores one GQA row, not n_kv_heads rows */
    size_t sz_kv = (size_t)kv_layers * c->max_seq_len * (sz_k_row + sz_v_row);

    /* The host KV mirror (s->key_cache / s->val_cache) is LAZY: its storage is
     * NOT part of this allocation any more. Its only readers are the paths
     * where the CPU actually runs attention -- CPU prefill/decode, the GPU->CPU
     * handover flush, a slot save, and PICOLM_KV_COMPARE. In pure GPU mode
     * nothing reads it: the device cache is authoritative and, per the note
     * above the KV store in model_ssm.c, the mirrors are deliberately not
     * updated per token.
     *
     * It used to be allocated unconditionally at max_seq_len, which for
     * Qwen3.6-27B at -c 100000 tq4 was 1757.81 MB of system RAM held for the
     * whole process on top of the 1756 MB the GPU already had. Deferring costs
     * nothing: the first CPU-attention path calls kv_mirror_ensure(), which
     * allocates exactly the same buffer. Same pattern as the is_deepseek2 case
     * above, which zeroes kv_layers to avoid paying for a cache never touched. */
    s->kv_mirror_bytes = sz_kv;   /* what kv_mirror_ensure() must allocate */

    const char *kv_name_k = "f16";
    const char *kv_name_v = "f16";
    if (kv_type_k == KV_CACHE_Q8_0) kv_name_k = "q8_0";
    else if (kv_type_k == KV_CACHE_Q4_0) kv_name_k = "q4_0";
    else if (kv_type_k == KV_CACHE_TQ3) kv_name_k = "tq3";
    else if (kv_type_k == KV_CACHE_TQ4) kv_name_k = "tq4";
    if (kv_type_v == KV_CACHE_Q8_0) kv_name_v = "q8_0";
    else if (kv_type_v == KV_CACHE_Q4_0) kv_name_v = "q4_0";
    else if (kv_type_v == KV_CACHE_TQ3) kv_name_v = "tq3";
    else if (kv_type_v == KV_CACHE_TQ4) kv_name_v = "tq4";
    fprintf(stderr, "Allocating %.2f MB for runtime state (+ %.2f MB KV cache [%s/%s], lazy)\n",
            (double)total / (1024.0 * 1024.0),
            (double)sz_kv / (1024.0 * 1024.0), kv_name_k, kv_name_v);

    /* Use mmap on POSIX for large allocations to avoid address space
     * collisions with the GGUF file mmap. On Windows, use calloc. */
    {
        size_t total_alloc = total;   /* KV mirror is lazy: see kv_mirror_ensure() */
        void *base = NULL;
#ifdef _WIN32
        base = calloc(1, total_alloc);
        if (!base) {
            fprintf(stderr, "OOM: calloc failed for %zu bytes\n", total_alloc);
            return -1;
        }
#elif defined(PICOLM_DOS)
        base = malloc(total_alloc);
        if (!base) {
            fprintf(stderr, "OOM: malloc failed for %zu bytes\n", total_alloc);
            return -1;
        }
#else
        if (m->mmap_addr) {
            /* Try to allocate just below the GGUF mmap */
            uintptr_t hint = (uintptr_t)m->mmap_addr - (total_alloc + 4096);
            base = mmap((void *)hint, total_alloc, PROT_READ|PROT_WRITE,
                        MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
            if (base == MAP_FAILED || base != (void *)hint) {
                /* mmap at hint failed or moved us; try anywhere */
                base = mmap(NULL, total_alloc, PROT_READ|PROT_WRITE,
                            MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
            }
        } else {
            base = mmap(NULL, total_alloc, PROT_READ|PROT_WRITE,
                        MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
        }
        if (base == MAP_FAILED) {
            fprintf(stderr, "OOM: mmap failed for %zu bytes: %s\n", total_alloc, strerror(errno));
            return -1;
        }
#endif

        s->mem_block = base;
        s->mem_size = total;

        /* The KV mirror is a SEPARATE, lazily-created allocation (kv_mirror_ensure).
         * It is deliberately not contiguous with mem_block any more: in GPU mode
         * it is usually never created at all. Freeing is handled separately in
         * the teardown path, which checks kv_block != NULL. */
        s->kv_block = NULL;
        s->kv_size = 0;
    }

    /* PICOLM_DSV41_DUMP_MEM=1: report where the arena actually landed and how
     * much of it the DSV4.1 carve believes it used. A pointer that is
     * "inside" by arithmetic but outside the mapping (mmap returned a shorter
     * region than asked, or the carve overran) shows up here immediately. */
    if (c->is_deepseek41 && getenv("PICOLM_DSV41_DUMP_MEM")) {
        const size_t used = (size_t)(s->dsv41_scratch - (float *)s->mem_block)
                          + dsv41_scratch_size(c);
        fprintf(stderr, "[dsv41 mem] block=%p size=%zu floats=%zu  "
                        "kv_raw=%p x=%p cur=%p scratch=%p  last_used=%zu (%s)\n",
                (void *)s->mem_block, s->mem_size, s->mem_size,
                (void *)s->dsv41_kv_raw, (void *)s->dsv41_x, (void *)s->dsv41_cur,
                (void *)s->dsv41_scratch, used,
                used <= s->mem_size ? "in range" : "OVERRUN");
    }

    /* Populate KV layer mapping */
    {
        int kv_ord = 0;
        for (int l = 0; l < c->n_layers; l++) {
            if ((c->has_ssm && !m->weights.layers[l].is_attn_layer) || c->is_glm5 ||
                c->is_deepseek2 || c->is_deepseek41) {
                /* SSM-hybrid non-attention layers, GLM-5 (KDA/MLA), DeepSeek-V3
                 * (MLA latent) and DeepSeek-V4.1 (raw ring + CSA/HCA) keep
                 * their own state, not the standard GQA KV cache.
                 *
                 * the two DeepSeek arms matter for more than memory: the row
                 * sizes below are zeroed for them (kv_row_size_k/v = 0), so if
                 * the map still claimed these layers had a generic K/V the
                 * writer would emit 0 bytes per position while a reader that
                 * re-derives the stride from (n_kv_heads, head_dim, kv_type)
                 * would skip n_heads*head_dim*2 bytes -- and every offset after
                 * the KV section (checkpoints, slots) would be wrong. Keep the
                 * map and the row sizes consistent. */
                s->kv_layer_map[l] = 0;
                s->kv_layer_ordinal[l] = -1;
            } else {
                s->kv_layer_map[l] = 1;
                s->kv_layer_ordinal[l] = kv_ord++;
            }
        }
        s->kv_layer_count = kv_ord;
    }

    /* TQ3 is too lossy to mix with another V format: 3-bit error in the
     * attention SCORES is fine, but pairing it with an F16/8-bit V changes the
     * output distribution enough to corrupt results, so require TQ3 on both.
     *
     * Checked HERE rather than in picolm.c's argument handling, because that
     * code is CLI-only: picolm.c returns into server_main() before it, so
     * `--server -ctk tq3 -ctv q8_0` used to start up and produce garbage.
     * allocate_run_state() is the one place both loaders reach, so the rule
     * cannot diverge between the CLI and the server. */
    if ((kv_type_k == KV_CACHE_TQ3 && kv_type_v != KV_CACHE_TQ3) ||
        (kv_type_v == KV_CACHE_TQ3 && kv_type_k != KV_CACHE_TQ3)) {
        fprintf(stderr, "ERROR: TQ3 KV cache must be used for both K and V (-ctk tq3 -ctv tq3).\n");
        fprintf(stderr, "       Mixed-mode (TQ3 K + non-TQ3 V or vice versa) produces corrupted output\n");
        fprintf(stderr, "       because 3-bit quantization error in attention scores is too large.\n");
        return -1;
    }

    s->kv_type_k = kv_type_k;
    s->kv_type_v = kv_type_v;
    s->kv_row_size_k = sz_k_row;
    s->kv_row_size_v = sz_v_row;
    s->kv_head_stride_k = sz_k_head;
    s->kv_head_stride_v = sz_v_head;

    /* Hadamard rotation for KV cache (disabled by default) */
    s->kv_hadamard_k = 0;
    s->kv_hadamard_v = 0;
    s->kv_hadamard_size = 0;
    if (k_cache_hadamard && kv_type_k != KV_CACHE_F16) {
        s->kv_hadamard_k = 1;
    }
    if (v_cache_hadamard && kv_type_v != KV_CACHE_F16) {
        s->kv_hadamard_v = 1;
    }
    if (s->kv_hadamard_k || s->kv_hadamard_v) {
        /* Determine block size: largest power of 2 that divides head_dim */
        int nrot = c->head_dim & ~(c->head_dim - 1); /* largest power-of-2 factor */
        if (nrot < 2) {
            fprintf(stderr, "KV Hadamard: head_dim=%d has no power-of-2 divisor >= 2, "
                    "disabling Hadamard rotation\n", c->head_dim);
            s->kv_hadamard_k = 0;
            s->kv_hadamard_v = 0;
        } else {
            s->kv_hadamard_size = nrot;
            /* TQ3/TQ4 rotate every 32-value block internally (the WHT with the
             * golden-ratio signs, see quantize_row_tq3). At nrot == 32 the flag
             * applies the SAME transform, so it is not additive: applying it
             * twice is the identity and destroys the outlier-spreading that
             * makes TQ quantise well, while skipping it changes nothing. At
             * nrot > 32 it is a different (larger) block transform, and TQ then
             * rotates each 32-block on top of it: mathematically consistent
             * (both are undone on read) but pure extra work and extra error.
             * There is no case where the combination helps, so refuse it
             * instead of silently cancelling or double-rotating. */
            if (kv_type_k == KV_CACHE_TQ3 || kv_type_k == KV_CACHE_TQ4 ||
                kv_type_v == KV_CACHE_TQ3 || kv_type_v == KV_CACHE_TQ4) {
                fprintf(stderr, "INFO: -khad/-vhad ignored for a TQ3/TQ4 cache: "
                                "the TurboQuant quantiser already applies a 32-point "
                                "Hadamard rotation internally (nrot=%d would %s it)\n",
                        nrot, nrot == 32 ? "cancel" : "stack on top of");
                s->kv_hadamard_k = 0;
                s->kv_hadamard_v = 0;
                s->kv_hadamard_size = 0;
            } else {
                fprintf(stderr, "KV Hadamard rotation enabled: K=%d V=%d (nrot=%d)\n",
                        s->kv_hadamard_k, s->kv_hadamard_v, nrot);
            }
        }
    }

    /* Carve float pointers */
    float *p = (float *)s->mem_block;
    s->x      = p; p += c->n_embd;
    s->xb     = p; p += max_dim;
    s->xb2    = p; p += max_dim;
    s->q      = p; p += max_proj_dim;
    /* Spark-X2.5: head-wise gate buffer [n_heads] */
    if (c->is_spark25) {
        s->spark_gate = p; p += c->n_heads;
    }
    s->hb     = p; p += c->n_ffn;
    s->hb2    = p; p += c->n_ffn;
    s->logits = p; p += c->vocab_size;
    s->dequant_scratch = p; p += scratch_dim;

    /* RoPE tables */
    s->rope_cos = p; p += (size_t)c->max_seq_len * half_dim;
    s->rope_sin = p; p += (size_t)c->max_seq_len * half_dim;
    /* SWA RoPE tables (Gemma-3n: freq_base=10000, Spark-X2.5: different rope_dim_swa,
     * Muse-Glimmer: rope_freq_base_swa) */
    if (c->is_gemma3n || c->is_spark25 || c->is_muse_glimmer) {
        /* For Spark-X2.5, SWA table may need a wider half_dim (rope_dim_swa vs rope_dim).
         * Allocate at max(half_dim, half_dim_swa) width for simplicity. */
        int swa_half_dim = half_dim;
        if (c->is_spark25 && c->rope_dim_swa > 0) {
            int swa_hd = c->rope_dim_swa / 2;
            if (swa_hd > swa_half_dim) swa_half_dim = swa_hd;
        }
        s->rope_cos_swa = p; p += (size_t)c->max_seq_len * swa_half_dim;
        s->rope_sin_swa = p; p += (size_t)c->max_seq_len * swa_half_dim;
    }

    /* Norm weights */
    s->norm_weights = p;
    p += n_norm; /* skip norm weights area (includes output_norm in n_norm count) */

    /* KV cache pointers: K layers first, then V layers (all layers, SSM layers just don't use their slots)
     * GQA layout: [layer][pos] * kv_row_size, with head offset = h * kv_head_stride
     *
     * kv_block is NULL here: the mirror is created on demand by
     * kv_mirror_ensure(), which also fills these two pointers. They must stay
     * NULL until then so a stray read is a clean segfault in the one place
     * that forgot to call it, not a silent write into unrelated memory. */
    s->kv_layers_mirror = kv_layers;
    s->key_cache = NULL;
    s->val_cache = NULL;

    /* SSM state buffers (Qwen3.5) */
    if (c->has_ssm) {
        int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
        int head_v_dim = c->ssm_d_inner / c->ssm_dt_rank;
        float *ssm_p = p;
        for (int l = 0; l < c->n_layers; l++) {
            /* Falcon-H1: every layer is both attn+ssm, so allocate for all.
             * For Qwen3.5, only non-attn layers are SSM layers. */
            int is_ssm_layer = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
            if (!is_ssm_layer) {
                s->ssm_conv_state[l] = NULL;
                s->ssm_state[l] = NULL;
                s->ssm_a_w[l] = NULL;
                s->ssm_dt_w[l] = NULL;
                s->ssm_norm_w[l] = NULL;
                s->ssm_conv1d_w[l] = NULL;
                s->ssm_d_w[l] = NULL;
            } else {
                s->ssm_conv_state[l] = ssm_p; ssm_p += (c->ssm_d_conv - 1) * conv_dim;
                s->ssm_state[l] = NULL; /* allocated later */
                s->ssm_a_w[l] = ssm_p; ssm_p += c->ssm_dt_rank;
                s->ssm_dt_w[l] = ssm_p; ssm_p += c->ssm_dt_rank;
                s->ssm_d_w[l] = ssm_p; ssm_p += c->ssm_dt_rank;
                s->ssm_norm_w[l] = ssm_p; ssm_p += c->is_falcon_h1 ? c->ssm_d_inner : head_v_dim;
                s->ssm_conv1d_w[l] = ssm_p; ssm_p += c->ssm_d_conv * conv_dim;
            }
        }
        /* Note: allocation accounts for all layers conservatively.
         * Only SSM layers actually use the state buffers. */
        for (int l = 0; l < c->n_layers; l++) {
            int is_ssm_layer = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
            if (is_ssm_layer) {
                s->ssm_state[l] = ssm_p;
                memset(ssm_p, 0, c->ssm_d_state * c->ssm_d_inner * sizeof(float));
                ssm_p += c->ssm_d_state * c->ssm_d_inner;
            }
        }
        p = ssm_p;
    }
    /* SSM scratch buffer (shared across all SSM layers) */
    if (c->has_ssm) {
        int ssm_d_state = c->ssm_d_state;
        int ssm_n_group = c->ssm_n_group;
        int ssm_d_inner = c->ssm_d_inner;
        int ssm_dt_rank = c->ssm_dt_rank;
        int n_v_heads_ssm = c->ssm_dt_rank;
        /* ssm_tmp layout:
         * conv_output[conv_dim] + q_conv[qk] + k_conv[qk] + v_conv[d_inner]
         * + alpha[dt_rank] + gate[dt_rank] + beta[dt_rank] + gate_exp[dt_rank]
         * + q_rep[d_state*n_v] + k_rep[d_state*n_v]
         * + sk[d_state*n_v] + d_vals[d_state*n_v]
         * + ssm_output[d_state*n_v] + final_output[d_state*n_v (= d_inner)]
         */
        int ssm_tmp_size = ssm_conv_dim + ssm_d_state*ssm_n_group*2 + ssm_d_inner
            + ssm_dt_rank*4
            + ssm_d_state*n_v_heads_ssm*2  /* q_rep + k_rep */
            + ssm_d_state*n_v_heads_ssm*4  /* sk + d_vals + ssm_output + final_output */;
        s->ssm_tmp = p;
        p += ssm_tmp_size;

    }
    /* SenseNova-Loop mHC buffers: second residual stream + router scratch.
     * mhc_packed holds the router output: branch (2*n_embd packed as
     * n_embd, since str_a/str_b are kept separately) + 6 scalars
     * (post0, post1, m00, m01, m10, m11). We allocate 2*n_embd + 8 to
     * keep the reference packed layout in one buffer. */
    if (c->is_sensenova_loop) {
        s->mhc_str_b = p;
        p += (size_t)c->n_embd * sizeof(float);
        s->mhc_packed = p;
        p += ((size_t)c->n_embd + 8) * sizeof(float);
    }

    /* Gemma-3n buffer carving */
    if (c->is_gemma3n) {
        int n_altup = c->n_altup;
        int n_embd = c->n_embd;
        int n_embd_altup = c->n_embd_altup;
        int laurel_rank = c->laurel_rank;
        float *gp = p;

        s->gemma3n_altup_state = gp; gp += (size_t)n_altup * n_embd;
        s->gemma3n_predictions = gp; gp += (size_t)n_altup * n_embd;
        s->gemma3n_per_layer_inp = gp; gp += (size_t)n_embd_altup * c->n_layers;
        s->gemma3n_inp_gate_out = gp; gp += (size_t)n_embd_altup;
        s->gemma3n_first_pred = gp; gp += (size_t)n_embd;
        s->gemma3n_laurel_out = gp; gp += (size_t)n_embd;
        s->gemma3n_router_out = gp; gp += (size_t)n_altup;

        /* Extra norm weights per layer */
        for (int l = 0; l < c->n_layers; l++) {
            s->attn_post_norm_w[l] = gp; gp += n_embd;
            s->post_ffw_norm_w[l] = gp; gp += n_embd;
            s->per_layer_post_norm_w[l] = gp; gp += n_embd;
            s->laurel_post_norm_w[l] = gp; gp += n_embd;
            s->altup_router_norm_w[l] = gp; gp += n_embd;
        }
        /* altup_correct_scale per layer */
        for (int l = 0; l < c->n_layers; l++) {
            s->altup_correct_scale_w[l] = gp; gp += n_embd;
        }
        /* Pre-dequantized small arrays per layer */
        for (int l = 0; l < c->n_layers; l++) {
            s->altup_correct_coef_w[l] = gp; gp += (size_t)n_altup * n_altup;
            s->altup_predict_coef_w[l] = gp; gp += (size_t)n_altup * n_altup * n_altup;
        }
        for (int l = 0; l < c->n_layers; l++) {
            s->laurel_l_w[l] = gp; gp += (size_t)n_embd * laurel_rank;
            s->laurel_r_w[l] = gp; gp += (size_t)laurel_rank * n_embd;
            s->altup_router_w[l] = gp; gp += (size_t)n_embd * n_altup;
        }
        p = gp;
        /* Verify we didn't exceed the allocation */
        { size_t carved = (size_t)((char *)p - (char *)s->mem_block) / sizeof(float);
          (void)carved;
        }
    }

    /* Muse-Glimmer buffer carving: attn_post_norm_w / post_ffw_norm_w. */
    if (c->is_muse_glimmer) {
        float *gp = p;
        for (int l = 0; l < c->n_layers; l++) {
            s->attn_post_norm_w[l] = gp; gp += c->n_embd;
            s->post_ffw_norm_w[l] = gp; gp += c->n_embd;
        }
        p = gp;
    }

    /* GLM-5 state carving: KDA recurrent/conv state, MLA latent cache, hc scratch */
    if (c->is_glm5) {
        int kda_dim = c->glm5_kda_dim;
        int d_inner = c->glm5_n_kda_heads * kda_dim;
        int conv_dim = 3 * d_inner;
        int n_kda = c->glm5_n_kda;
        int n_mla = c->glm5_n_mla;
        float *gp5 = p;
        memset(s->glm5.kda_state, 0, sizeof(s->glm5.kda_state));
        memset(s->glm5.kda_conv_state, 0, sizeof(s->glm5.kda_conv_state));
        for (int l = 0; l < c->n_layers; l++) {
            if (l >= c->n_layer_kv_from_start || c->glm5_layer_is_mla[l]) {
                /* MLA trunk layer or the NextN block: no KDA state */
                s->glm5.kda_state[l] = NULL;
                s->glm5.kda_conv_state[l] = NULL;
                continue;
            }
            s->glm5.kda_conv_state[l] = gp5;
            gp5 += (size_t)(c->ssm_d_conv - 1) * conv_dim;
            s->glm5.kda_state[l] = gp5;
            gp5 += (size_t)c->glm5_n_kda_heads * kda_dim * kda_dim;
        }
        s->glm5.mla_kv = gp5;
        gp5 += (size_t)n_mla * c->max_seq_len * c->glm5_kv_lora;
        s->glm5.mla_kv_layer_stride = c->max_seq_len * c->glm5_kv_lora;
        /* F16 shadow of the latent cache. Separate allocation rather than more
         * arena: the arena is carved in `float` units and this is uint16_t.
         * Halves the bytes the decode attention pass streams. */
        s->glm5.mla_kv16 = NULL;
        {
#ifdef GLM5_FAST_F16
            const char *e = getenv("PICOLM_GLM5_MLA_F16");
#else
            const char *e = "0";   /* no fast F16 conversion on this build: keep the F32 path */
#endif
            if (!(e && atoi(e) == 0)) {
                size_t n16 = (size_t)n_mla * c->max_seq_len * c->glm5_kv_lora;
                s->glm5.mla_kv16 = (uint16_t *)malloc(n16 * sizeof(uint16_t));
                if (s->glm5.mla_kv16) memset(s->glm5.mla_kv16, 0, n16 * sizeof(uint16_t));
                else fprintf(stderr, "WARN: glm5 F16 MLA cache alloc failed; using F32 only\n");
            }
        }
        /* DSA indexer key+gate cache (one row of 2*idx_dim per position) */
        if (c->glm5_use_dsa && c->glm5_idx_dim > 0) {
            s->glm5.idx_kg = gp5;
            gp5 += (size_t)n_mla * c->max_seq_len * 2 * c->glm5_idx_dim;
        } else {
            s->glm5.idx_kg = NULL;
        }
        /* hc scratch (shared across layers) */
        s->glm5.hc_x = gp5;        gp5 += (size_t)c->glm5_hc * c->n_embd;   /* S streams */
        s->glm5.hc_res = gp5;      gp5 += (size_t)c->glm5_hc * c->n_embd;   /* S residual streams */
        /* hc_pre scratch: flat normed [S*D] + m vector [M] */
        s->glm5.hc_scratch = gp5;
        gp5 += (size_t)c->glm5_hc * c->n_embd + (size_t)(2*c->glm5_hc + c->glm5_hc*c->glm5_hc);
        /* hc_pre outputs: m[M], post[S], comb[S*S] (laid out contiguously) */
        s->glm5.hc_m = gp5;
        gp5 += (size_t)(2*c->glm5_hc + c->glm5_hc*c->glm5_hc)
             + (size_t)c->glm5_hc + (size_t)c->glm5_hc*c->glm5_hc;
        /* KDA per-token scratch (layout must match glm5_kda_forward):
         * q,k,v,z,raw,conv_out,g,head_out [7*DI + 3*DI = 10*DI] + beta[H] + fa_out[KD] */
        s->glm5.kda_scratch = gp5;
        gp5 += (size_t)(10*d_inner + c->glm5_n_kda_heads + 2*kda_dim);
        /* MLA per-token scratch */
        s->glm5.mla_q = gp5;       gp5 += (size_t)c->glm5_mla_head_dim * c->n_heads;
        s->glm5.mla_q_abs = gp5;   gp5 += (size_t)c->glm5_kv_lora * c->n_heads;
        s->glm5.mla_scratch = gp5; gp5 += (size_t)(2*c->glm5_kv_lora * c->n_heads + c->glm5_q_lora
                                            + c->glm5_kv_lora + c->max_seq_len);
        s->glm5.cur = gp5;      gp5 += (size_t)c->n_embd;
        s->glm5.attn_out = gp5; gp5 += (size_t)c->n_embd;
        s->glm5.moe_down = gp5; gp5 += (size_t)c->n_embd;

        /* Batched-prefill arena (see the sizing block above for the layout).
         * All offsets are in floats from s->glm5.prefill_buf. */
        {
            int D = c->n_embd, S = c->glm5_hc;
            int DI = c->glm5_n_kda_heads * c->glm5_kda_dim;
            int KD = c->glm5_kda_dim, H = c->glm5_n_kda_heads;
            int M = (2 + S) * S + S + S * S;
            float *pf = gp5;
            s->glm5.prefill_buf = pf;
            s->glm5.prefill_n_tokens = GLM5_PREFILL_MAX_TOKENS;
            s->glm5.pf_hc_x_off = 0;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * S * D;
            s->glm5.pf_cur_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * D;
            s->glm5.pf_attn_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * D;
            s->glm5.pf_qkv_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * 3 * DI;
            s->glm5.pf_z_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * DI;
            s->glm5.pf_raw_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * DI;
            s->glm5.pf_conv_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * 3 * DI;
            s->glm5.pf_head_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * DI;
            s->glm5.pf_beta_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * H;
            s->glm5.pf_fa_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * KD;
            s->glm5.pf_gb_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * DI;
            s->glm5.pf_fb_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * DI;   /* raw output is [DI] not [KD] */
            s->glm5.pf_hc_res_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * S * D;
            s->glm5.pf_post_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * S;
            s->glm5.pf_comb_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * S * S;
            s->glm5.pf_hc_m_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * (S * D + M);
            s->glm5.pf_mla_qr_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * c->glm5_q_lora;
            s->glm5.pf_mla_q_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * c->n_heads * c->glm5_mla_head_dim;
            s->glm5.pf_mla_o_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * c->n_heads * c->glm5_mla_head_dim;
            s->glm5.pf_mla_kv_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * c->glm5_kv_lora;
            s->glm5.pf_moe_router_off = pf - gp5;
            pf += (size_t)GLM5_PREFILL_MAX_TOKENS * c->n_expert;
            gp5 = pf;
        }
        p = gp5;
    }

    /* DeepSeek V3 (MLA) state carving. Layout must match the sizing block
     * above and ds2_mla_forward()'s scratch partitioning. */
    if (c->is_deepseek2) {
        const int NH   = c->n_heads;
        const int KVL  = c->glm5_kv_lora;
        const int ROPE = c->ds2_rope;
        const int HV   = c->ds2_head_v;
        const int LROW = KVL + ROPE;
        float *dp = p;
        s->ds2.mla_kv = dp;
        dp += (size_t)c->n_layers * c->max_seq_len * LROW;
        s->ds2.mla_kv_layer_stride = (size_t)c->max_seq_len * LROW;
        s->ds2.cur = dp;      dp += (size_t)c->n_embd;
        s->ds2.attn_out = dp; dp += (size_t)c->n_embd;
        /* Shared-expert down-projection staging, reused by glm5_moe_shared_expert(). */
        s->glm5.moe_down = dp; dp += (size_t)c->n_embd;
        s->ds2.rope_cos = dp; dp += (size_t)c->max_seq_len * (ROPE / 2);
        s->ds2.rope_sin = dp; dp += (size_t)c->max_seq_len * (ROPE / 2);
        s->ds2.kq_scale = 0.0f;
        /* ds2_mla_forward scratch: qr(QL) + q(NH*KHK) + qabs(NH*KVL)
         * + q_comb(NH*LROW) + ctx(NH*KVL) + scores(NH*DS2_PFA_BK)
         * + kvr(LROW) + o_concat(NH*HV) */
        s->ds2.scratch = dp;  dp += (size_t)(c->glm5_q_lora
                                   + (size_t)NH * c->glm5_mla_head_dim
                                   + 2 * (size_t)NH * KVL
                                   + (size_t)NH * LROW
                                   + (size_t)NH * 64
                                   + LROW
                                   + (size_t)NH * HV);
        p = dp;
        fprintf(stderr, "[carve ds2] mla_kv=%p cur=%p attn_out=%p moe_down=%p rope_cos=%p rope_sin=%p scratch=%p end=%p\n",
                (void*)s->ds2.mla_kv, (void*)s->ds2.cur, (void*)s->ds2.attn_out,
                (void*)s->glm5.moe_down, (void*)s->ds2.rope_cos, (void*)s->ds2.rope_sin,
                (void*)s->ds2.scratch, (void*)p);
    }

    /* MoE buffer carving */
    const float *p_moe_start = p;   /* for the sz_moe cross-check below */
    if (c->has_moe) {
        s->expert_logits = p; p += (size_t)c->n_expert * c->max_seq_len;
        /* Align int pointer to float boundary */
        s->expert_ids = (int *)((uint8_t *)p);
        p += (c->n_expert_used * sizeof(int) + sizeof(float) - 1) / sizeof(float);
        s->expert_weights = p; p += c->n_expert_used;
        s->moe_out = p; p += c->n_embd;
        s->hb_exp = p; p += c->n_ff_exp;
        s->hb2_exp = p; p += c->n_ff_exp;
        s->gate_batch = p; p += (size_t)c->n_ff_exp * c->n_expert_used;
        s->up_batch = p; p += (size_t)c->n_ff_exp * c->n_expert_used;
        s->down_batch = p; p += (size_t)c->n_embd * c->n_expert_used;
        {
            size_t q8_rb, q8_nb;
            q8_rb = gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_exp);
            q8_nb = c->n_ff_exp / 32;
            s->down_qx = (block_q8_0 *)p; p += (q8_rb + sizeof(float) - 1) / sizeof(float);
            s->down_qx_d = p; p += q8_nb;
            q8_rb = gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_embd);
            q8_nb = c->n_embd / 32;
            s->shared_qx = (block_q8_0 *)p; p += (q8_rb + sizeof(float) - 1) / sizeof(float);
            s->shared_qx_d = p; p += q8_nb;
            q8_rb = gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_shexp);
            q8_nb = c->n_ff_shexp / 32;
            s->shared_down_qx = (block_q8_0 *)p; p += (q8_rb + sizeof(float) - 1) / sizeof(float);
            s->shared_down_qx_d = p; p += q8_nb;

            /* Per-thread MoE scratch buffers */
            {
                size_t per_thread = 0;
                per_thread += (size_t)c->n_ff_exp * sizeof(float) * 2;   /* gate + up */
                per_thread += (size_t)c->n_embd * sizeof(float) * 2;     /* xb2 + acc */
                per_thread += gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_exp); /* down_qx */
                per_thread += (c->n_ff_exp / 32) * sizeof(float);        /* down_qx_d */
                per_thread = (per_thread + 31) / 32 * 32;                /* align to 32 bytes */
                s->moe_thread_scratch = (void *)p;
                s->moe_thread_stride = per_thread;
                p += (per_thread / sizeof(float) + 1) * (size_t)n_threads;
            }

            /* Per-expert scratch: gate_buf, up_buf, down_qx, down_qx_d */
            {
                size_t batch_max = c->max_seq_len;
                if (batch_max > 256) batch_max = 256;
                s->gate_batch_exp = p; p += (size_t)c->n_ff_exp * batch_max;
                s->up_batch_exp = p; p += (size_t)c->n_ff_exp * batch_max;
            }
            {
                size_t q8_rb = gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_exp);
                s->down_qx_exp = (block_q8_0 *)p; p += (q8_rb + sizeof(float) - 1) / sizeof(float);
                s->down_qx_d_exp = p; p += c->n_ff_exp / 32;
            }

            /* Pre-allocated qx_all buffer for batched MoE */
            {
                size_t q8_rb = c->n_embd / 32;
                size_t q8_data_off = (q8_rb * sizeof(block_q8_0) + sizeof(float) - 1) / sizeof(float);
                size_t q8_buf_per_token = q8_data_off + q8_rb;
                s->moe_qx_d_off = (int)q8_data_off;
                s->moe_q8_buf_per_token = (int)q8_buf_per_token;
                s->moe_qx_all = p;
                p += (size_t)c->max_seq_len * q8_buf_per_token;
            }

            /* Shared expert batch buffers (gate+up for all tokens) */
            {
                size_t batch_max = c->max_seq_len;
                if (batch_max > 256) batch_max = 256;
                s->sh_gate = p; p += (size_t)c->n_ff_shexp * batch_max;
                s->sh_up = p; p += (size_t)c->n_ff_shexp * batch_max;
            }

            /* mm_id scratch Q8_0 buffer (allocated at load time; gate/up/down buffers allocated on-demand) */
            {
                size_t dnb = c->n_ff_exp / 32;
                s->mm_scratch_qx = (block_q8_0 *)p;
                p = (float *)((char *)p + gguf_type_row_size(GGUF_TYPE_Q8_0, c->n_ff_exp));
                s->mm_scratch_qx_d = p; p += dnb;
            }

            /* Per-expert down quantization buffers for batched mm_id.
             * Layout: per-thread × per-token Q8_0 buffer with embedded deltas.
             * Each entry is for n_ff_exp (not n_embd) since we quantize SwiGLU output.
             * Total: n_threads × 256 (max tokens per expert) × down_q8_per_token floats. */
            {
                int n_threads_max = n_threads;
                size_t down_q8_rb = c->n_ff_exp / 32;
                size_t down_q8_data_off = (down_q8_rb * sizeof(block_q8_0) + sizeof(float) - 1) / sizeof(float);
                size_t down_q8_per_token = down_q8_data_off + down_q8_rb;
                size_t per_thread_buf = (size_t)n_threads_max * 256 * down_q8_per_token;
                s->mm_down_qx_all = (block_q8_0 *)p;
                p += per_thread_buf;
                s->mm_down_qx_d_all = NULL; /* not needed, deltas are embedded */
            }

            /* Precomputed routing map: expert_assignments[eid * n_tokens + a] = packed (t << 8 | slot)
             * expert_counts[eid] = number of assigned tokens. */
            {
                s->expert_assignments = (int *)p;
                p += ((size_t)c->n_expert * c->max_seq_len * sizeof(int) + sizeof(float) - 1) / sizeof(float);
                s->expert_counts = (int *)p;
                p += ((size_t)c->n_expert * sizeof(int) + sizeof(float) - 1) / sizeof(float);
            }
        }
    }

    /* Pre-dequantize norm weights */
    float *nw = s->norm_weights;
    for (int l = 0; l < c->n_layers; l++) {
        layer_weights_t *lw = &m->weights.layers[l];
        s->attn_norm_w[l] = nw;
        if (lw->attn_norm) {
            dequantize_row(lw->attn_norm, nw, c->n_embd, lw->type_attn_norm);
            if (m->from_safetensors) for (int _ni = 0; _ni < c->n_embd; _ni++) nw[_ni] += 1.0f;
        } else {
            for (int _ni = 0; _ni < c->n_embd; _ni++) nw[_ni] = 1.0f;
        }
        nw += c->n_embd;

        /* GPT-2/GPTNeoX/StableLM LayerNorm bias for attn_norm */
        if (c->is_gpt2 || c->is_gptneox || c->is_stablelm) {
            s->attn_norm_b[l] = nw;
            if (lw->attn_norm_bias) {
                memcpy(nw, lw->attn_norm_bias, c->n_embd * sizeof(float));
            } else {
                memset(nw, 0, c->n_embd * sizeof(float));
            }
            nw += c->n_embd;
        }

        s->post_attn_norm_w[l] = nw;
        if (lw->post_attn_norm) {
            dequantize_row(lw->post_attn_norm, nw, c->n_embd, lw->type_post_attn_norm);
            if (m->from_safetensors) for (int _ni = 0; _ni < c->n_embd; _ni++) nw[_ni] += 1.0f;
        } else {
            for (int _ni = 0; _ni < c->n_embd; _ni++) nw[_ni] = 1.0f;
        }
        nw += c->n_embd;

        /* GPT-2/GPTNeoX LayerNorm bias for post_attn_norm (ffn_norm) */
        if (c->is_gpt2 || c->is_gptneox) {
            s->post_attn_norm_b[l] = nw;
            if (lw->post_attn_norm_bias) {
                memcpy(nw, lw->post_attn_norm_bias, c->n_embd * sizeof(float));
            } else {
                memset(nw, 0, c->n_embd * sizeof(float));
            }
            nw += c->n_embd;
        }

        /* Qwen3 QK-norm weights (per-head, if present) */
        s->attn_q_norm_w[l] = nw;
        if (lw->attn_q_norm) {
            dequantize_row(lw->attn_q_norm, nw, c->head_dim,
                           lw->type_attn_q_norm);
            if (m->from_safetensors) for (int _ni = 0; _ni < c->head_dim; _ni++) nw[_ni] += 1.0f;
        } else {
            for (int _ni = 0; _ni < c->head_dim; _ni++) nw[_ni] = 1.0f;
        }
        nw += c->head_dim;

        s->attn_k_norm_w[l] = nw;
        if (lw->attn_k_norm) {
            dequantize_row(lw->attn_k_norm, nw, c->head_dim,
                           lw->type_attn_k_norm);
            if (m->from_safetensors) for (int _ni = 0; _ni < c->head_dim; _ni++) nw[_ni] += 1.0f;
        } else {
            for (int _ni = 0; _ni < c->head_dim; _ni++) nw[_ni] = 1.0f;
        }
        nw += c->head_dim;
    }
    s->output_norm_w = nw;
    dequantize_row(m->weights.output_norm, nw, c->n_embd,
                   m->weights.type_output_norm);
    if (m->from_safetensors) {
        for (int _ni = 0; _ni < c->n_embd; _ni++) nw[_ni] += 1.0f;
    }
    nw += c->n_embd;

    /* GPT-2/GPTNeoX/StableLM output norm bias */
    if (c->is_gpt2 || c->is_gptneox || c->is_stablelm) {
        s->output_norm_b = nw;
        if (m->weights.output_norm_bias) {
            memcpy(nw, m->weights.output_norm_bias, c->n_embd * sizeof(float));
        } else {
            memset(nw, 0, c->n_embd * sizeof(float));
        }
        nw += c->n_embd;
    } else {
        s->output_norm_b = NULL;
    }

    /* Dequantize SSM F32 weights (Qwen3.5 / Falcon-H1) */
    if (c->has_ssm) {
        for (int l = 0; l < c->n_layers; l++) {
            layer_weights_t *lw = &m->weights.layers[l];
            /* Falcon-H1: every layer is both attn+ssm. Qwen: only non-attn. */
            int is_ssm_layer = c->is_falcon_h1 || !lw->is_attn_layer;
            if (!is_ssm_layer) continue;
            /* ssm_a: [dt_rank]
             * GGUF: F32, already converted to A (not A_log)
             * safetensors: F32, stores A_log, need A = -exp(A_log)
             */
            if (lw->ssm_a && s->ssm_a_w[l]) {
                if (m->from_safetensors) {
                    /* safetensors: A_log is F32, convert to A = -exp(A_log) */
                    for (int i = 0; i < c->ssm_dt_rank; i++) {
                        s->ssm_a_w[l][i] = -expf(((const float *)lw->ssm_a)[i]);
                    }
                } else {
                    /* GGUF: already A. Inverse _reorder_v_heads: simple transpose */
                    const float *src = (const float *)lw->ssm_a;
                    if (c->ssm_n_group > 0 && c->ssm_n_group < c->ssm_dt_rank) {
                        int n_k = c->ssm_n_group;
                        int n_vpk = c->ssm_dt_rank / n_k;
                        for (int g = 0; g < c->ssm_dt_rank; g++) {
                            int v = g / n_k;
                            int k = g % n_k;
                            s->ssm_a_w[l][k * n_vpk + v] = src[g];
                        }
                    } else {
                        memcpy(s->ssm_a_w[l], src, c->ssm_dt_rank * sizeof(float));
                    }
                }
            }
            /* ssm_dt.bias: [dt_rank]
             * GGUF: F32, safetensors: BF16
             */
            if (lw->ssm_dt && s->ssm_dt_w[l]) {
                if (lw->type_ssm_dt == GGUF_TYPE_BF16 || lw->type_ssm_dt == GGUF_TYPE_F16) {
                    dequantize_row(lw->ssm_dt, s->ssm_dt_w[l], c->ssm_dt_rank, lw->type_ssm_dt);
                } else {
                    memcpy(s->ssm_dt_w[l], (const float *)lw->ssm_dt, c->ssm_dt_rank * sizeof(float));
                }
                /* Inverse reorder dt_bias: GGUF tiled -> grouped (simple transpose) */
                if (!m->from_safetensors && c->ssm_n_group > 0 && c->ssm_n_group < c->ssm_dt_rank) {
                    int n_k = c->ssm_n_group;
                    int n_vpk = c->ssm_dt_rank / n_k;
                    float *tmp = alloca(c->ssm_dt_rank * sizeof(float));
                    memcpy(tmp, s->ssm_dt_w[l], c->ssm_dt_rank * sizeof(float));
                    for (int g = 0; g < c->ssm_dt_rank; g++) {
                        int v = g / n_k;
                        int k = g % n_k;
                        s->ssm_dt_w[l][k * n_vpk + v] = tmp[g];
                    }
                                    }
            }
            /* ssm_norm.weight: [head_v_dim] F32 for Qwen, [d_inner] for Falcon-H1 */
            if (lw->ssm_norm && s->ssm_norm_w[l]) {
                memcpy(s->ssm_norm_w[l], (const float *)lw->ssm_norm,
                       (c->is_falcon_h1 ? c->ssm_d_inner : c->ssm_d_inner / c->ssm_dt_rank) * sizeof(float));
            } else {
                /* ssm_norm absent (e.g. Falcon-H1 90M): mark NULL so the
                 * gated-norm is skipped, matching the reference which guards
                 * the whole RMS norm on layers[il].ssm_norm. */
                s->ssm_norm_w[l] = NULL;
            }
            /* ssm_conv1d.weight: [d_conv, conv_dim]
             * GGUF: F32, safetensors: BF16
             */
            if (lw->ssm_conv1d && s->ssm_conv1d_w[l]) {
                int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
                if (lw->type_ssm_conv1d == GGUF_TYPE_BF16 || lw->type_ssm_conv1d == GGUF_TYPE_F16) {
                    dequantize_row(lw->ssm_conv1d, s->ssm_conv1d_w[l],
                                   c->ssm_d_conv * conv_dim, lw->type_ssm_conv1d);
                } else {
                    memcpy(s->ssm_conv1d_w[l], (const float *)lw->ssm_conv1d,
                           c->ssm_d_conv * conv_dim * sizeof(float));
                }
            }
            /* ssm_d: [dt_rank] F32 (Mamba2 D skip term, Falcon-H1) */
            if (lw->ssm_d && s->ssm_d_w[l]) {
                memcpy(s->ssm_d_w[l], (const float *)lw->ssm_d,
                       c->ssm_dt_rank * sizeof(float));
            }
        }
    }

    /* Gemma-3n: dequantize extra norm weights and small arrays */
    if (c->is_gemma3n) {
        (void)c->laurel_rank; /* used in dequantization loop below */
        int n_altup = c->n_altup;
        int n_embd = c->n_embd;
        int laurel_rank = c->laurel_rank;
        for (int l = 0; l < c->n_layers; l++) {
            layer_weights_t *lw = &m->weights.layers[l];
            /* attn_post_norm */
            if (lw->attn_post_norm) {
                dequantize_row(lw->attn_post_norm, s->attn_post_norm_w[l], n_embd, lw->type_attn_post_norm);
                if (m->from_safetensors) { float *w = s->attn_post_norm_w[l]; for (int i = 0; i < n_embd; i++) w[i] += 1.0f; }
            } else { float *w = s->attn_post_norm_w[l]; for (int i = 0; i < n_embd; i++) w[i] = 1.0f; }
            /* post_ffw_norm */
            if (lw->post_ffw_norm) {
                dequantize_row(lw->post_ffw_norm, s->post_ffw_norm_w[l], n_embd, lw->type_post_ffw_norm);
                if (m->from_safetensors) { float *w = s->post_ffw_norm_w[l]; for (int i = 0; i < n_embd; i++) w[i] += 1.0f; }
            } else { float *w = s->post_ffw_norm_w[l]; for (int i = 0; i < n_embd; i++) w[i] = 1.0f; }
            /* per_layer_post_norm */
            if (lw->per_layer_post_norm) {
                dequantize_row(lw->per_layer_post_norm, s->per_layer_post_norm_w[l], n_embd, lw->type_per_layer_post_norm);
                if (m->from_safetensors) { float *w = s->per_layer_post_norm_w[l]; for (int i = 0; i < n_embd; i++) w[i] += 1.0f; }
            } else { float *w = s->per_layer_post_norm_w[l]; for (int i = 0; i < n_embd; i++) w[i] = 1.0f; }
            /* laurel_post_norm */
            if (lw->laurel_post_norm) {
                memcpy(s->laurel_post_norm_w[l], (const float *)lw->laurel_post_norm, n_embd * sizeof(float));
                if (m->from_safetensors) { float *w = s->laurel_post_norm_w[l]; for (int i = 0; i < n_embd; i++) w[i] += 1.0f; }
            } else { float *w = s->laurel_post_norm_w[l]; for (int i = 0; i < n_embd; i++) w[i] = 1.0f; }
            /* altup_router_norm */
            if (lw->altup_router_norm) {
                memcpy(s->altup_router_norm_w[l], (const float *)lw->altup_router_norm, n_embd * sizeof(float));
                if (m->from_safetensors) { float *w = s->altup_router_norm_w[l]; for (int i = 0; i < n_embd; i++) w[i] += 1.0f; }
            } else { float *w = s->altup_router_norm_w[l]; for (int i = 0; i < n_embd; i++) w[i] = 1.0f; }
            /* altup_correct_scale */
            if (lw->altup_correct_scale) {
                memcpy(s->altup_correct_scale_w[l], (const float *)lw->altup_correct_scale, n_embd * sizeof(float));
            } else { float *w = s->altup_correct_scale_w[l]; for (int i = 0; i < n_embd; i++) w[i] = 1.0f; }
            /* altup_correct_coef: [n_altup, n_altup] F32 */
            if (lw->altup_correct_coef) {
                memcpy(s->altup_correct_coef_w[l], (const float *)lw->altup_correct_coef,
                       (size_t)n_altup * n_altup * sizeof(float));
            }
            /* altup_predict_coef: [n_altup, n_altup*n_altup] F32 */
            if (lw->altup_predict_coef) {
                memcpy(s->altup_predict_coef_w[l], (const float *)lw->altup_predict_coef,
                       (size_t)n_altup * n_altup * n_altup * sizeof(float));
            }
            /* laurel_l: [n_embd, laurel_rank] */
            if (lw->laurel_l) {
                dequantize_row(lw->laurel_l, s->laurel_l_w[l], (int)((size_t)n_embd * laurel_rank), lw->type_laurel_l);
            }
            /* laurel_r: [laurel_rank, n_embd] */
            if (lw->laurel_r) {
                dequantize_row(lw->laurel_r, s->laurel_r_w[l], (int)((size_t)laurel_rank * n_embd), lw->type_laurel_r);
            }
            /* altup_router: [n_embd, n_altup] F16 -> F32 */
            if (lw->altup_router) {
                dequantize_row(lw->altup_router, s->altup_router_w[l],
                               (int)((size_t)n_embd * n_altup), lw->type_altup_router);
            }
        }
    }

    /* Muse-Glimmer: dequantize attn_post_norm / post_ffw_norm. No +1
     * shift: the GGUF conversion already folded weight+1 into the norms
     * (the safetensors-only +1 in the Gemma-3n block does not apply). */
    if (c->is_muse_glimmer) {
        for (int l = 0; l < c->n_layers; l++) {
            layer_weights_t *lw = &m->weights.layers[l];
            if (lw->attn_post_norm) {
                dequantize_row(lw->attn_post_norm, s->attn_post_norm_w[l], c->n_embd, lw->type_attn_post_norm);
            } else { float *w = s->attn_post_norm_w[l]; for (int i = 0; i < c->n_embd; i++) w[i] = 1.0f; }
            if (lw->post_ffw_norm) {
                dequantize_row(lw->post_ffw_norm, s->post_ffw_norm_w[l], c->n_embd, lw->type_post_ffw_norm);
            } else { float *w = s->post_ffw_norm_w[l]; for (int i = 0; i < c->n_embd; i++) w[i] = 1.0f; }
        }
    }

    /* Gemma-3n dequantization complete */

    if (getenv("PICOLM_DSV41_DUMP_MEM")) {
        size_t off = (size_t)(p - (float *)s->mem_block);
        fprintf(stderr, "[mem] before dsv41 carve: p=%zu floats, total=%zu bytes=%zu floats, "
                        "diff=%+zd floats\n", off, total, total/sizeof(float),
                        (ssize_t)off - (ssize_t)(total/sizeof(float)));
        fprintf(stderr, "[mem] sizes(bytes): x=%zu xb=%zu xb2=%zu q=%zu spark=%zu hb=%zu "
                        "logits=%zu scratch=%zu rope=%zu norm=%zu ssm=%zu glm5=%zu moe=%zu "
                        "gemma=%zu dsv41=%zu SUM=%zu\n",
                sz_x, sz_xb, sz_xb2, sz_q, sz_spark_gate, sz_hb, sz_logits,
                sz_scratch, sz_rope, sz_norm,
                sz_ssm_conv+sz_ssm_state+sz_ssm_small+sz_ssm_tmp,
                sz_glm5, sz_moe, sz_gemma3n, sz_dsv41,
                sz_x+sz_xb+sz_xb2+sz_q+sz_spark_gate+sz_hb+sz_hb2+sz_logits+
                sz_scratch+sz_rope+sz_norm+sz_ssm_conv+sz_ssm_state+sz_ssm_small+sz_ssm_tmp+
                sz_gemma3n+sz_moe+sz_glm5+sz_dsv41);
    }
    /* DeepSeek V4.1-Flash state carving */
    if (c->is_deepseek41) {
        int hc = c->dsv41_hc;
        int D = c->n_embd;
        int nh = c->n_heads;
        int hd = c->head_dim;
        int ql = c->dsv41_q_lora;
        int og = c->dsv41_o_groups;
        int ol = c->dsv41_o_lora;
        int n_swa = c->dsv41_n_swa;
        int S = hc;

        /* KV cache: [nlayers][n_swa][head_dim] */
        s->dsv41_kv_raw = p;
        p += (size_t)c->n_layers * n_swa * hd;

        /* x[S][D] + residual[S][D] */
        s->dsv41_x = p;
        p += (size_t)2 * S * D;

        /* cur, ffn_out, attn_out */
        s->dsv41_cur = p;      p += D;
        s->dsv41_ffn_out = p;  p += D;
        s->dsv41_attn_out = p; p += D;

        /* The forward pass's scratch arena is sized by that file's own layout
         * descriptor, never by a second hand-written formula here: the two
         * copies of this arithmetic already drifted apart once (by one word)
         * and put `x` just past the end of the arena -> SIGSEGV on the first
         * embedding memcpy. dsv41_scratch_size() is the single source of
         * truth and dsv41_scratch_selftest() re-checks it at first forward. */
        (void)nh; (void)hd; (void)ql; (void)og; (void)ol; (void)S;
        s->dsv41_scratch = p;
        p += dsv41_scratch_size(c);

        /* Compressed-KV stores and compressor rings (persist across tokens).
         * Bound by model_deepseek41.c so there is exactly one place that knows
         * their layout -- the same rule as the scratch arena. */
        p += dsv41_cache_bind(c, s, p);

        /* Batched-prefill arena. Its own single-source-of-truth descriptor (see
         * dsv41_pf_arena_t); the carve only reserves the floats. */
        s->dsv41_pf_nt = dsv41_pf_max_tokens();
        s->dsv41_pf = p;
        p += dsv41_pf_floats(c, s->dsv41_pf_nt);

        /* Engram history ring (heap: small, and keyed by position%LEN). */
        s->dsv41_hist = (int *)calloc(DSV41_HIST_LEN, sizeof(int));
        s->dsv41_eng_scratch = NULL;   /* carved from the forward arena */
    }

    /* Init tensor scratch */
    tensor_init_scratch(s->dequant_scratch, scratch_dim);

    /* Pre-compute RoPE tables (eliminates powf/cosf/sinf from hot path).
     * init_rope_tables() also resolves YaRN ext_factor/mscale and selects
     * LongRoPE freq_factors (s->rope_freq_factors), so it must run before
     * init_swa_rope_tables(), which reuses those resolved values. */
    init_rope_tables(m, s, c);
    if (c->is_gemma3n || c->is_spark25 || c->is_muse_glimmer) {
        init_swa_rope_tables(s, c);
    }

#ifdef PICOLM_GPU
    /* Initialize GPU backend if requested via environment variable */
    {
        const char *gpu_env = getenv("PICOLM_GPU");
        if (gpu_env && atoi(gpu_env)) {
            const char *dev_env = getenv("PICOLM_GPU_DEVICE");
            int device = dev_env ? atoi(dev_env) : 0;
            fprintf(stderr, "INFO: initializing GPU device %d\n", device);
            if (!picolm_gpu_init(&device, 1)) {
                fprintf(stderr, "WARN: GPU init failed, falling back to CPU\n");
            } else {
                fprintf(stderr, "INFO: GPU initialized\n");
#ifdef PICOLM_CUDA
                /* KV streaming: page-lock the host KV mirror NOW, before the weights are uploaded and the
                 * model file's pages fill RAM/VRAM; later the driver may refuse (see [KVS diag]). */
                {
                    const char *ks = getenv("PICOLM_KV_STREAM_MIB");
                    if (ks && *ks && strcmp(ks, "0") != 0 && m->state.kv_mirror_bytes > 0) {
                        g_kv_mirror_pin_device = device;
                        kv_mirror_ensure(m);
                        g_kv_mirror_pin_device = -1;
                    }
                }
#endif
            }
        }
    }
#endif

    return 0;
}

/* Create the host KV mirror on first use.
 *
 * s->key_cache / s->val_cache are the CPU-side copy of the KV cache. Only the
 * paths where the CPU itself runs attention need them: CPU prefill/decode, the
 * GPU->CPU handover flush (model_ssm.c), a slot save/restore, and
 * PICOLM_KV_COMPARE. In pure GPU mode the device cache is authoritative and the
 * mirrors are deliberately not updated per token, so allocating them at load
 * time burned max_seq_len-of-KV worth of system RAM (1757.81 MB for
 * Qwen3.6-27B at -c 100000 tq4) for nothing.
 *
 * Idempotent. Returns 1 if the mirror is usable afterwards, 0 on OOM. */
int kv_mirror_ensure(model_t *m) {
    if (!m) return 0;
    run_state_t *s = &m->state;
    model_config_t *c = &m->config;
    if (s->key_cache) return 1;                       /* already created */
    if (s->kv_mirror_bytes == 0) return 1;            /* nothing to hold (MLA / 0 KV layers) */

    void *base = NULL;
#ifdef PICOLM_CUDA
    if (g_kv_mirror_pin_device >= 0) {
        base = picolm_gpu_host_alloc(s->kv_mirror_bytes, g_kv_mirror_pin_device);   /* NULL: fall back below */
        if (base) g_kv_mirror_pinned = base;
    }
    if (!base) {
#endif
#ifdef _WIN32
    base = calloc(1, s->kv_mirror_bytes);
    if (!base) {
        fprintf(stderr, "OOM: KV mirror calloc failed for %zu bytes\n", s->kv_mirror_bytes);
        return 0;
    }
#elif defined(PICOLM_DOS)
    base = calloc(1, s->kv_mirror_bytes);
    if (!base) {
        fprintf(stderr, "OOM: KV mirror malloc failed for %zu bytes\n", s->kv_mirror_bytes);
        return 0;
    }
#else
    /* mmap for the same reason the main arena uses it: a large anonymous mapping
     * is cheap to reserve and only faults in the pages actually touched, so a
     * CPU fallback at position 500 does not pay for max_seq_len. */
    base = mmap(NULL, s->kv_mirror_bytes, PROT_READ|PROT_WRITE,
                MAP_PRIVATE|MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED) {
        fprintf(stderr, "OOM: KV mirror mmap failed for %zu bytes: %s\n",
                s->kv_mirror_bytes, strerror(errno));
        return 0;
    }
#endif
#ifdef PICOLM_CUDA
    }
#endif

    s->kv_block = base;
    s->kv_size = s->kv_mirror_bytes;
    /* Same layout the eager path used: K layers first, then V layers. */
    const size_t layer_stride_k = (size_t)c->max_seq_len * s->kv_row_size_k;
    s->key_cache = (uint8_t *)base;
    s->val_cache = (uint8_t *)base + (size_t)s->kv_layers_mirror * layer_stride_k;
    return 1;
}


/* ---- Public API ---- */

#ifdef PICOLM_GPU
/* Measuring mode for model_gpu_upload_layer(): instead of uploading, sum the
 * device bytes each tensor WOULD need. This is how stream slots are sized from
 * the very same tensor selection the real upload uses -- no second list of
 * "which tensors does a layer have" to keep in sync. */
static int    g_upload_measure = 0;
static size_t g_measure_bytes  = 0;
static int gpu_up_or_measure(void **t, const void *w, gguf_type_t qt, int I, int O, int dev) {
    if (g_upload_measure) {
        if (!w) return 0;
        size_t b = picolm_gpu_tensor_device_bytes(qt, I, O);
        if (!b) return 0;
        g_measure_bytes += b;
        return 1;
    }
    return picolm_gpu_tensor_upload(t, w, qt, I, O, dev);
}
static size_t gpu_layer_stream_bytes(model_t *m, int l, int device) {
    gpu_layer_weights_t scratch;
    memset(&scratch, 0, sizeof(scratch));
    g_upload_measure = 1; g_measure_bytes = 0;
    model_gpu_upload_layer(m, l, &scratch, device, NULL, NULL);
    g_upload_measure = 0;
    return g_measure_bytes;
}
#endif /* PICOLM_GPU */

#ifdef PICOLM_GPU
/* Upload ONE layer's quantized matmul tensors into *gl via
 * picolm_gpu_tensor_upload().
 *
 * Used twice: at load time for every resident layer (persistent VRAM), and --
 * with a stream slot bound (picolm_gpu_stream_begin) -- per ubatch for layers
 * that are not resident, where the same call yields non-owning slot views. One
 * implementation means the per-type/per-architecture tensor selection can never
 * diverge between the two. *attempted/*uploaded are accumulated. */
void model_gpu_upload_layer(model_t *m, int l, gpu_layer_weights_t *gl, int device,
                            int *p_attempted, int *p_uploaded) {
    model_config_t *c = &m->config;
    layer_weights_t *lw = &m->weights.layers[l];
    int q_dim = c->n_heads * c->head_dim;
    int kv_dim = c->n_kv_heads * c->head_dim;
    int attempted = 0, uploaded = 0;

#define GPU_UPLOAD(name, I, O, type) do { attempted++; \
    if (gpu_up_or_measure(&gl->name, lw->name, lw->type ## _ ## name, (I), (O), device)) uploaded++; \
} while(0)

    /* Attention Q/K/V: only exist for attention layers, and only
     * when the model keeps them SEPARATE. SSM layers and GPT-2 /
     * Spark-X2.5 use a fused attn_qkv instead, so attempting q/k/v
     * there just adds guaranteed-failed uploads which inflate
     * `attempted` and make the completeness check fire on tensors
     * the model never had.
     *
     * attn_output is NOT part of that group: every attention model
     * has it, including the fused-QKV ones. It must stay outside
     * this guard -- tying it to lw->attn_q (which GPT-2 does not
     * have) left gl->attn_output NULL, so picolm_gpu_matmul_dev()
     * returned 0 at its `!t` check, the caller ignored the failure,
     * and the layer silently reused the previous buffer contents.
     * That is the GPT-2-on-CUDA garbage-output bug. */
    if (lw->attn_q && (lw->is_attn_layer || !c->has_ssm)) {
        /* Attention Q: [q_dim, n_embd] for dense, [q_full_dim, n_embd] for SSM attn */
        attempted++;
        { int qo = (c->has_ssm && lw->is_attn_layer) ? q_dim * 2 : q_dim;
          if (gpu_up_or_measure(&gl->attn_q,
                  lw->attn_q, lw->type_attn_q, c->n_embd, qo, device)) uploaded++; }
        /* Attention K: [kv_dim, n_embd] */
        attempted++;
        if (gpu_up_or_measure(&gl->attn_k,
                lw->attn_k, lw->type_attn_k, c->n_embd, kv_dim, device)) uploaded++;
        /* Attention V: [kv_dim, n_embd] */
        attempted++;
        if (gpu_up_or_measure(&gl->attn_v,
                lw->attn_v, lw->type_attn_v, c->n_embd, kv_dim, device)) uploaded++;
    }
    /* Attention O: [n_embd, q_dim] -- present on every attention
     * model, fused-QKV or not. */
    if (lw->attn_output && (lw->is_attn_layer || !c->has_ssm)) {
        attempted++;
        if (gpu_up_or_measure(&gl->attn_output,
                lw->attn_output, lw->type_attn_output, q_dim, c->n_embd, device)) uploaded++;
    }
    /* Muse-Glimmer attention gate: [n_embd, q_dim], applied to the
     * attn-normed input before attn_output. Counted so a missing
     * upload trips the partial-upload guard instead of running ungated. */
    if (c->is_muse_glimmer && lw->attn_gate_w) {
        attempted++;
        if (gpu_up_or_measure(&gl->attn_gate_w,
                lw->attn_gate_w, lw->type_attn_gate_w, c->n_embd, q_dim, device)) uploaded++;
    }
    /* Fused QKV: GPT-2/GPTNeoX ([3*dim, dim]) and Spark-X2.5
     * ([qkv_out, dim], qkv_out = q_dim + 2*kv_dim, which is 6144 for
     * the 4B and not 3*dim, so it cannot use the GPT-2 shape).
     * Spark was previously excluded from this branch entirely and
     * has no attn_q/attn_k/attn_v either, so NONE of its attention
     * projections were uploaded -- the GPU decode then multiplied by
     * NULL weights. */
    if ((c->is_gpt2 || c->is_gptneox) && lw->attn_qkv) {
        attempted++;
        if (gpu_up_or_measure(&gl->attn_qkv,
                lw->attn_qkv, lw->type_attn_qkv, c->n_embd, 3*c->n_embd, device)) uploaded++;
    } else if (c->is_spark25 && lw->attn_qkv) {
        int qkv_out = c->n_heads * c->head_dim + 2 * c->n_kv_heads * c->head_dim;
        attempted++;
        if (gpu_up_or_measure(&gl->attn_qkv,
                lw->attn_qkv, lw->type_attn_qkv, c->n_embd, qkv_out, device)) uploaded++;
        /* Spark's head-wise attention gate [dim, n_heads]. The CPU
         * path treats it as required (model_core.c rejects the model
         * without it), so a GPU run that ignores it is running a
         * different network. */
        if (lw->attn_gate) {
            attempted++;
            if (gpu_up_or_measure(&gl->attn_gate,
                    lw->attn_gate, lw->type_attn_gate, c->n_embd, c->n_heads, device)) uploaded++;
        }
    }
    /* FFN gate/up/down: only upload if weight pointer exists.
     * SSM layers may or may not have FFN. */
    if (lw->ffn_gate) {
        attempted++;
        if (gpu_up_or_measure(&gl->ffn_gate,
                lw->ffn_gate, lw->type_ffn_gate, c->n_embd, c->n_ffn, device)) uploaded++; }
    if (lw->ffn_up) {
        attempted++;
        if (gpu_up_or_measure(&gl->ffn_up,
                lw->ffn_up, lw->type_ffn_up, c->n_embd, c->n_ffn, device)) uploaded++; }
    if (lw->ffn_down) {
        attempted++;
        if (gpu_up_or_measure(&gl->ffn_down,
                lw->ffn_down, lw->type_ffn_down, c->n_ffn, c->n_embd, device)) uploaded++; }
    /* MoE: router and shared expert for the decode step (the routed
     * experts stay in host RAM). Not counted: a failed upload only
     * means decode keeps the host MoE path. */
    if (c->has_moe && lw->ffn_gate_inp && lw->ffn_gate_shexp && lw->ffn_up_shexp && lw->ffn_down_shexp) {
        int ok_ = picolm_gpu_tensor_upload(&gl->moe_router, lw->ffn_gate_inp, lw->type_ffn_gate_inp,
                                           c->n_embd, c->n_expert, device);
        ok_ = ok_ && picolm_gpu_tensor_upload(&gl->shexp_gate, lw->ffn_gate_shexp, lw->type_ffn_gate_shexp,
                                              c->n_embd, c->n_ff_shexp, device);
        ok_ = ok_ && picolm_gpu_tensor_upload(&gl->shexp_up, lw->ffn_up_shexp, lw->type_ffn_up_shexp,
                                              c->n_embd, c->n_ff_shexp, device);
        ok_ = ok_ && picolm_gpu_tensor_upload(&gl->shexp_down, lw->ffn_down_shexp, lw->type_ffn_down_shexp,
                                              c->n_ff_shexp, c->n_embd, device);
        if (ok_ && lw->exp_probs_b)
            gl->moe_bias = picolm_gpu_upload_f32((float *)lw->exp_probs_b, c->n_expert, device);
        if (ok_ && lw->ffn_gate_inp_shexp)   /* optional: decode computes the gate on the host */
            picolm_gpu_tensor_upload(&gl->shexp_gate_inp, lw->ffn_gate_inp_shexp, lw->type_ffn_gate_inp_shexp,
                                     c->n_embd, 1, device);
        if (!ok_) {
            if (gl->moe_router) { picolm_gpu_tensor_free(gl->moe_router); gl->moe_router = NULL; }
            if (gl->shexp_gate) { picolm_gpu_tensor_free(gl->shexp_gate); gl->shexp_gate = NULL; }
            if (gl->shexp_up) { picolm_gpu_tensor_free(gl->shexp_up); gl->shexp_up = NULL; }
            if (gl->shexp_down) { picolm_gpu_tensor_free(gl->shexp_down); gl->shexp_down = NULL; }
            if (gl->shexp_gate_inp) { picolm_gpu_tensor_free(gl->shexp_gate_inp); gl->shexp_gate_inp = NULL; }
        }
    }
    /* SSM layer tensors (Qwen3.5) */
    if (!lw->is_attn_layer && c->has_ssm) {
        int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
        attempted++;
        if (gpu_up_or_measure(&gl->attn_qkv,
                lw->attn_qkv, lw->type_attn_qkv, c->n_embd, conv_dim, device)) uploaded++;
        attempted++;
        if (gpu_up_or_measure(&gl->attn_gate_ssm,
                lw->attn_gate_ssm, lw->type_attn_gate_ssm, c->n_embd, c->ssm_d_inner, device)) uploaded++;
        /* SSM F32 weights: conv1d [d_conv x conv_dim], ssm_a [dt_rank], ssm_dt [dt_rank],
         * ssm_norm [head_v_dim], ssm_alpha [dim x dt_rank], ssm_beta [dim x dt_rank] */
        {
            attempted++;
            if (gpu_up_or_measure(&gl->ssm_conv1d,
                    lw->ssm_conv1d, lw->type_ssm_conv1d, c->ssm_d_conv, conv_dim, device)) uploaded++;
            attempted++;
            if (gpu_up_or_measure(&gl->ssm_alpha,
                    lw->ssm_alpha, lw->type_ssm_alpha, c->n_embd, c->ssm_dt_rank, device)) uploaded++;
            attempted++;
            if (gpu_up_or_measure(&gl->ssm_beta,
                    lw->ssm_beta, lw->type_ssm_beta, c->n_embd, c->ssm_dt_rank, device)) uploaded++;
            /* ssm_out: [value_dim, n_embd] projects FROM ssm_d_inner (value_dim)
             * TO dim (n_embd), matching matmul()'s (I, O) convention.
             * Without this upload gl->ssm_out stays NULL and
             * tensor_set_gpu_tensor(gl->ssm_out, ...) is a silent no-op. */
            attempted++;
            if (gpu_up_or_measure(&gl->ssm_out,
                    lw->ssm_out, lw->type_ssm_out, c->ssm_d_inner, c->n_embd, device)) uploaded++;
        }
    }
    if (p_attempted) *p_attempted += attempted;
    if (p_uploaded) *p_uploaded += uploaded;
}
#endif /* PICOLM_GPU */

int model_load(model_t *m, const char *path, int max_seq_len, kv_cache_type_t kv_type_k, kv_cache_type_t kv_type_v,
               int k_cache_hadamard, int v_cache_hadamard, int n_threads) {
    memset(m, 0, sizeof(*m));

    if (mmap_file(m, path) != 0) return -1;
    if (parse_gguf(m, max_seq_len) != 0) return -1;

    /* Apply any --rope-scale/--rope-type/--rope-base/--yarn-* CLI overrides
     * on top of whatever parse_gguf() read from the model's own metadata,
     * before anything (allocate_run_state -> init_rope_tables) consumes
     * these fields. */
    apply_rope_cli_overrides(&m->config);

    if (m->config.n_layers > MAX_LAYERS) {
        fprintf(stderr, "ERROR: model has %d layers, exceeds limit %d\n", m->config.n_layers, MAX_LAYERS);
        return -1;
    }

    /* Gemma 4 has its own tensors, state and KV cache (model_gemma4.c). */
    if (m->config.is_gemma4) return gemma4_load(m);

    /* Validate that all required tensors are present */
    {
        layer_weights_t *lw = &m->weights.layers[0];
        if (m->config.is_glm5 || m->config.is_deepseek2 || m->config.is_deepseek41) {
            /* GLM-5 / DeepSeek V3 / DeepSeek V4.1: validated in the arch-specific block
             * below (dense lead layers have no MoE tensors; the DeepSeek
             * shared expert has no gate input tensor). */
        } else if (m->config.is_glm4moe) {
            /* GLM-4.5: dense lead layers, then MoE with an ungated shared expert */
            const model_config_t *gc = &m->config;
            for (int l = 0; l < gc->n_layers - gc->n_mtp_layers; l++) {
                const layer_weights_t *gw = &m->weights.layers[l];
                const int moe = l >= gc->n_layer_dense_lead;
                if (!gw->attn_q || !gw->attn_k || !gw->attn_v || !gw->attn_output || !gw->post_attn_norm ||
                    (moe ? (!gw->ffn_gate_exps || !gw->ffn_up_exps || !gw->ffn_down_exps || !gw->ffn_gate_inp ||
                            !gw->ffn_gate_shexp || !gw->ffn_up_shexp || !gw->ffn_down_shexp)
                         : (!gw->ffn_gate || !gw->ffn_up || !gw->ffn_down))) {
                    fprintf(stderr, "ERROR: glm4moe: layer %d is missing tensors\n", l);
                    return -1;
                }
            }
        } else if (m->config.has_moe) {
            /* MoE model: check MoE tensors */
            if (m->config.is_ergo) {
                /* Ergo: layer 0 is dense (no MoE tensors), check layer 1.
                 * No gate_exps, no gate_inp_shexp, no gate_shexp.
                 * Uses ffn_gate_inp (router), ffn_up_exps, ffn_down_exps,
                 * ffn_up_shexp, ffn_down_shexp, plus Ergo-specific tensors. */
                layer_weights_t *lw1 = &m->weights.layers[1];
                if (!lw1->ffn_gate_inp || !lw1->ffn_up_exps || !lw1->ffn_down_exps ||
                    !lw1->ffn_up_shexp || !lw1->ffn_down_shexp ||
                    !lw1->exp_probs_b || !lw1->ffn_exp_norm || !lw1->ffn_shexp_norm ||
                    !lw1->attn_residual || !lw1->post_ffn_norm || !lw1->ffn_residual) {
                    fprintf(stderr, "ERROR: Ergo model is missing required tensors\n");
                    return -1;
                }
            } else {
                if (!lw->ffn_gate_exps || !lw->ffn_up_exps || !lw->ffn_down_exps ||
                    !lw->ffn_gate_inp || !lw->ffn_gate_inp_shexp ||
                    !lw->ffn_gate_shexp || !lw->ffn_up_shexp || !lw->ffn_down_shexp) {
                    fprintf(stderr, "ERROR: model is missing required MoE tensors\n");
                    return -1;
                }
            }
            /* Falcon-H1: every layer is attn + Mamba2 */
            if (m->config.is_falcon_h1) {
                if (!lw->attn_q || !lw->attn_k || !lw->attn_v ||
                    !lw->attn_output || !lw->ssm_a || !lw->ssm_conv1d ||
                    !lw->ssm_dt || !lw->ssm_out || !lw->ssm_in) {
                    fprintf(stderr, "ERROR: Falcon-H1 model is missing required tensors\n");
                    return -1;
                }
            /* MoE models also have SSM tensors (like qwen35) */
            } else if (m->config.has_ssm) {
                if (!lw->attn_qkv || !lw->attn_gate_ssm || !lw->ssm_a ||
                    !lw->ssm_alpha || !lw->ssm_beta || !lw->ssm_conv1d ||
                    !lw->ssm_dt || !lw->ssm_norm || !lw->ssm_out) {
                    fprintf(stderr, "ERROR: MoE model is missing required SSM tensors\n");
                    return -1;
                }
            }
        } else if (m->config.has_ssm && !m->config.is_falcon_h1) {
            /* SSM model (Qwen3.5): check SSM tensors (MLP weights optional) */
            if (!lw->attn_qkv || !lw->attn_gate_ssm || !lw->ssm_a ||
                !lw->ssm_alpha || !lw->ssm_beta || !lw->ssm_conv1d ||
                !lw->ssm_dt || !lw->ssm_norm || !lw->ssm_out) {
                fprintf(stderr, "ERROR: SSM model is missing required SSM tensors\n");
                return -1;
            }
        } else if (m->config.is_gpt2) {
            /* GPT-2: fused QKV, no gate, has biases */
            if (!lw->attn_qkv || !lw->attn_output ||
                !lw->ffn_up || !lw->ffn_down) {
                fprintf(stderr, "ERROR: GPT-2 model is missing required tensors\n");
                return -1;
            }
        } else if (m->config.is_gptneox) {
            /* GPTNeoX: fused QKV, no gate, parallel residual, RoPE, has biases */
            if (!lw->attn_qkv || !lw->attn_output ||
                !lw->ffn_up || !lw->ffn_down) {
                fprintf(stderr, "ERROR: GPTNeoX model is missing required tensors\n");
                return -1;
            }
        } else if (m->config.is_spark25) {
            /* Spark-X2.5: fused QKV, head-wise gate, GeGLU FFN */
            if (!lw->attn_qkv || !lw->attn_gate || !lw->attn_output ||
                !lw->ffn_gate || !lw->ffn_up || !lw->ffn_down) {
                fprintf(stderr, "ERROR: Spark-X2.5 model is missing required tensors\n");
                return -1;
            }
        } else if (m->config.is_hieronymus) {
            /* Hieronymus: split QKV, ReLU^2 FFN (gate + down, no up/gate2).
             * n_layers here is the pass count; every pass has its own KV.
             * The 9.9M (v3, peri-LN) variant has no per-block n1/n2 gains
             * (per-pass g1/g2 globals instead) and needs QK-norm gains. */
            if (!lw->attn_q || !lw->attn_k || !lw->attn_v || !lw->attn_output ||
                !lw->ffn_gate || !lw->ffn_down ||
                (!m->config.hiero_peri_ln && (!lw->attn_norm || !lw->post_attn_norm)) ||
                (m->config.hiero_qk_norm && (!lw->attn_q_norm || !lw->attn_k_norm))) {
                fprintf(stderr, "ERROR: hieronymus: a pass is missing tensors\n");
                return -1;
            }
        } else if (m->config.is_daughter) {
            /* Daughter (EIM1): per-head q/k/v/o in weights.daughter, validated
             * in map_tensors_daughter() (the generic layer_weights_t is unused). */
        } else {
            /* Standard transformer: check attention tensors */
            if (!lw->attn_q || !lw->attn_k || !lw->attn_v || !lw->attn_output ||
                !lw->ffn_gate || !lw->ffn_up || !lw->ffn_down) {
                fprintf(stderr, "ERROR: unsupported model architecture (missing required transformer tensors)\n");
                return -1;
            }
        }
    }

    if (allocate_run_state(m, kv_type_k, kv_type_v, k_cache_hadamard, v_cache_hadamard, n_threads) != 0) return -1;

    /* DeepSeek V3: derive wk_b/wv_b from the combined attn_kv_b when the
     * GGUF does not ship them split. Runs once; the result is Q8_0 and lives
     * on the heap for the model's lifetime. */
    if (m->config.is_deepseek2) {
        if (ds2_prepare_mla(m) != 0) return -1;
        if (ds2_init_rope(m) != 0) return -1;
    }

    /* ---- SSM alpha/beta must be a type matmul_batch can actually run ----
     * ssm_alpha / ssm_beta feed a recurrence whose error compounds over every
     * later token, so they are the wrong tensors to quantise aggressively; and
     * when matmul_batch has no kernel for their type, ssm_alphabeta_gemm()
     * declines and the fallback is one scalar dot per (token, head) -- on a 27B
     * that measured 11879 ms of a 19.9 s prefill -- before the run usually
     * dies further down with an unrelated "GPU SSM recurrence failed".
     *
     * The accepted set is "does type_info_table have an entry for this type",
     * i.e. exactly the predicate matmul_batch itself uses, rather than a
     * hardcoded list. That matters: F32, BF16 AND Q8_0 are all legitimate here
     * (Qwen3.6-27B ships bf16 ssm_alpha/beta, Qwen3.5-9B ships Q8_0, both
     * work), and each hand-written list I tried wrongly rejected one. */
    {
    model_config_t *cfg = &m->config;
    if (cfg->has_ssm) {
        int bad_layer = -1;
        gguf_type_t bad_type = GGUF_TYPE_F32;
        const char *bad_name = NULL;
        for (int l = 0; l < cfg->n_layers; l++) {
            layer_weights_t *lw = &m->weights.layers[l];
            if (lw->ssm_alpha && !typeinfo(lw->type_ssm_alpha)) {
                bad_layer = l; bad_type = lw->type_ssm_alpha; bad_name = "ssm_alpha"; break;
            }
            if (lw->ssm_beta && !typeinfo(lw->type_ssm_beta)) {
                bad_layer = l; bad_type = lw->type_ssm_beta; bad_name = "ssm_beta"; break;
            }
        }
        if (bad_layer >= 0) {
            fprintf(stderr,
                "ERROR: blk.%d.%s has type %d (%s), which PicoLM has no matmul kernel\n"
                "  for at all. ssm_alpha / ssm_beta drive a recurrence whose error compounds\n"
                "  across every later token, so they must stay high precision: F32, BF16 and\n"
                "  Q8_0 are all supported. Re-create the GGUF with, e.g.\n"
                "    llama-quantize --custom-q '.*ssm_(alpha|beta).*=f32' ...\n",
                bad_layer, bad_name, (int)bad_type, gguf_type_name(bad_type));
            return -1;
        }
    }
    }

    /* Repack Q4_0 tensors to Q4_0x8 for AVX2 SIMD optimization.
     * Only repack tensors where nrows % 8 == 0 and ncols % 32 == 0. */
    if (0 && cpu_has_avx2()) {
        repack_model_weights_q4_0x8(m);
    }

    /* Upload weight tensors to GPU */
#ifdef PICOLM_GPU
    {
        const char *gpu_env = getenv("PICOLM_GPU");
        if (gpu_env && atoi(gpu_env) && picolm_gpu_device_count() > 0) {
            int device = picolm_gpu_device_at(0);
            fprintf(stderr, "INFO: uploading model weights to GPU device %d\n", device);

            model_config_t *c = &m->config;

            /* Capability check: GPU backend requires RMSNorm (no bias).
             * GPT-2/GPTNeoX use LayerNorm (weight + bias). Detect by checking
             * if the first layer has a norm bias tensor. */
            if ((c->is_gpt2 || c->is_gptneox) && !picolm_gpu_has_layernorm(device)) {
                fprintf(stderr, "WARN: %s model uses LayerNorm (bias), GPU backend lacks LayerNorm shader\n",
                        c->is_gpt2 ? "GPT-2" : "GPTNeoX");
                fprintf(stderr, "WARN: Falling back to CPU inference\n");
                goto gpu_skip;
            }
            /* Gemma-3n: GPU path does NOT implement alt-up routing, laurel,
             * per-layer embeddings, or Gemma-3n-specific norms/FFN structure.
             * Only the shared MHA+FFN path exists, which would produce garbage.
             * Block GPU usage entirely for Gemma-3n models. */
            if (c->is_gemma3n) {
                fprintf(stderr, "WARN: Gemma-3n architecture not supported on GPU (alt-up/laurel/per-layer-embd missing)\n");
                fprintf(stderr, "WARN: Falling back to CPU inference\n");
                goto gpu_skip;
            }
            /* Muse-Glimmer: supported by the generic GPU path in
             * model_ssm.c (attention gate + post-norms, see
             * model_gpu_upload_layer / model_forward_gpu), full offload
             * only -- the -ngl hybrid tail is generic and has neither,
             * so partial offload is vetoed at el_reason 18 below. */
            /* GLM-5 has no GPU pipeline (el_reason 12 below). Its batched
             * projections go to the GPU through the matmul_batch weight
             * registry instead: allow every non-expert weight (uploaded on
             * first use; routed experts stay in host RAM) and skip the generic
             * upload, whose llama-shaped handles glm5 never uses. */
            if (c->is_glm5) {
                extern int glm5_gpu_allow_weights(model_t *m, int device);
                fprintf(stderr, "INFO: GLM-5: %d weights eligible for GPU batched matmul (experts stay on CPU)\n",
                        glm5_gpu_allow_weights(m, device));
                goto gpu_skip;
            }
            int uploaded = 0, attempted = 0;
            /* NGL: number of GPU layers. Precedence: -ngl CLI > PICOLM_NGL env > default (all).
             * Semantics: 0 = no GPU layers (weights on CPU, GPU available for dispatch),
             *             N>0 = first N layers on GPU, N<0 = all layers on GPU. */
            int ngl = c->n_layers;
            const char *ngl_source = NULL;
            {
                if (g_cli_ngl != -9999) {
                    int v = g_cli_ngl;
                    if (v < 0) { ngl = c->n_layers; ngl_source = "CLI"; }
                    else if (v == 0) { ngl = 0; ngl_source = "CLI"; }
                    else if (v < c->n_layers) { ngl = v; ngl_source = "CLI"; }
                    else { ngl = c->n_layers; ngl_source = "CLI"; }
                } else {
                    const char *ngl_env = getenv("PICOLM_NGL");
                    if (ngl_env) {
                        int v = atoi(ngl_env);
                        if (v < 0) { ngl = c->n_layers; ngl_source = "PICOLM_NGL"; }
                        else if (v == 0) { ngl = 0; ngl_source = "PICOLM_NGL"; }
                        else if (v < c->n_layers) { ngl = v; ngl_source = "PICOLM_NGL"; }
                        else { ngl = c->n_layers; ngl_source = "PICOLM_NGL"; }
                    }
                }
            }
            m->gpu.n_gpu_layers = ngl;
            if (ngl_source) {
                if (ngl == 0)
                    fprintf(stderr, "INFO: GPU layers = 0/%d (%s, no offload)\n", c->n_layers, ngl_source);
                else if (ngl < c->n_layers)
                    fprintf(stderr, "INFO: GPU layers = %d/%d (%s)\n", ngl, c->n_layers, ngl_source);
                else
                    fprintf(stderr, "INFO: GPU layers = %d/%d (all, %s)\n", ngl, c->n_layers, ngl_source);
            }

            /* Output projection: [vocab_size, n_embd] */
            attempted++;
            if (picolm_gpu_tensor_upload(&m->gpu.output,
                    m->weights.output, m->weights.type_output,
                    c->n_embd, c->vocab_size, device)) uploaded++;

            for (int l = 0; l < ngl; l++) {
                model_gpu_upload_layer(m, l, &m->gpu.layers[l], device, &attempted, &uploaded);
            }

            /* Bridge per-layer GPU tensor pointers to the global SSM arrays.
             * The SSM branch in model_forward_gpu uses gw->ssm_alpha_dev[l] etc.,
             * but the per-layer tensor upload stores them in gl->ssm_alpha (a
             * picolm_gpu_tensor_t*). Extract the .weights device pointer. */
            {
                gpu_weights_t *gw = &m->gpu;
                int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
                for (int l = 0; l < c->n_layers; l++) {
                    gpu_layer_weights_t *gl = &m->gpu.layers[l];
                    if (gl->ssm_conv1d || (m->gpu.stream_active && c->has_ssm &&
                                           !m->weights.layers[l].is_attn_layer &&
                                           m->state.ssm_conv1d_w[l])) {
                        /* Upload dequantized F32 conv1d weight for GPU.
                         * The raw tensor is Q8_0, but the conv1d kernel
                         * expects F32 weights (like the CPU path). */
                        void *f32_w = picolm_gpu_upload_f32(
                            m->state.ssm_conv1d_w[l],
                            (size_t)c->ssm_d_conv * conv_dim, device);
                        gw->ssm_conv1d_dev[l] = f32_w;
                    }
                    if (gl->ssm_alpha)
                        gw->ssm_alpha_dev[l] = (void *)picolm_gpu_tensor_weights((picolm_gpu_tensor_t *)gl->ssm_alpha);
                    if (gl->ssm_beta)
                        gw->ssm_beta_dev[l] = (void *)picolm_gpu_tensor_weights((picolm_gpu_tensor_t *)gl->ssm_beta);
                }
            }

            m->gpu.device = device;
            if (uploaded > 0) {
                m->gpu.active = 1;

                /* Phase 1+2: Allocate GPU KV cache and pipeline buffers for eligible models.
                 * Eligibility (non-SSM): standard MHA (no SSM), rope_type==0, no QK-norm, F16 KV.
                 * Eligibility (SSM models): Qwen3.6 DeltaNet shape accepted.
                 *   - attention-only layers: standard MHA/GQA
                 *   - hybrid layers: must have ssm_d_state > 0, ssm_dt_rank > 0, etc.
                 *   - rope_type==0 required
                 *   - F16 KV cache required
                 * QK-norm layers in attention-only layers are handled by GPU RMSNorm (no veto). */
                {
                    int eligible = 1;
                    int el_reason = 0;
                    /* rope_type 0 (Llama pairwise) and 1 (Qwen2 interleaved)
                     * are both supported now (b67b1df) -- this used to be
                     * a hard veto on anything but 0, stale since that fix. */
                    if (c->rope_type != 0 && c->rope_type != 1 && c->rope_type != -1) { eligible = 0; el_reason = 1; }
                    /* Spark-X2.5 is NOT supported by the GPU decode pipeline yet.
                     * model_forward_gpu() (model_ssm.c) implements Qwen-SSM and
                     * GPT-2/GPTNeoX-style attention; it has no head-wise attention
                     * gate (lw->attn_gate, which model_core's own load-time check
                     * treats as mandatory for Spark) and no per-layer SWA RoPE
                     * dimension. Running it over a Spark model therefore computes
                     * a different network and emits fluent-looking garbage rather
                     * than failing. Veto it here until the decode pipeline grows
                     * Spark support; the weights are still uploaded so that work
                     * can start from a warm cache. */
                    if (c->is_spark25) { eligible = 0; el_reason = 9; }
                    /* DeepSeek V3 (deepseek2): the MLA attention (partial
                     * RoPE on compressed KV, q-projection via LORA-style
                     * q_k_up/q_k_down, wkv_b combined bias) and MoE FFN with
                     * shared+noupx experts have no GPU forward kernels.
                     * Running model_forward_gpu would compute a plain
                     * attention network and emit fluent-looking garbage.
                     * Veto; weights stay uploaded for future kernel work. */
                    if (c->is_deepseek2) { eligible = 0; el_reason = 12; }
                    /* GLM-5 (glm5next): MLA attention with q/kv LORA projection,
                     * KDA (knowledge distillation attention) layers mixed with MLA,
                     * DSA indexer (top-k pool attention), hyper-connections with
                     * Sinkhorn-normalized 2-stream routing, MoE FFN with clamped
                     * SiGLU and per-expert scaling/renorm, plus nextn prediction.
                     * None of this has GPU kernels. Running model_forward_gpu would
                     * skip all the special machinery and emit fluent-looking garbage.
                     * Veto; weights stay uploaded for future kernel work. */
                    if (c->is_glm5) { eligible = 0; el_reason = 13; }
                    /* SenseNova-Loop: mHC 2-stream routing with looped
                     * weight-reuse blocks (sensenova_layer / mhc_route_finish).
                     * No GPU kernels exist for the hyper-connection routing,
                     * the looped residual, or the kind-dependent layer dispatch.
                     * Running model_forward_gpu would compute a plain transformer
                     * and emit garbage. Veto; weights stay uploaded for future
                     * kernel work. */
                    if (c->is_sensenova_loop) { eligible = 0; el_reason = 14; }
                    /* Qwen4: HC mixers, QSA indexer and PLE have no GPU kernels, and the
                     * GDN gated-norm kernel hard-codes silu (Qwen4 uses sigmoid). */
                    if (c->is_qwen4) { eligible = 0; el_reason = 15; }
                    /* DeepSeek V4.1-Flash: plain MQA KV with compression, indexer,
                     * engram/PLE, mHC 4-stream with single-pass lag. No GPU kernels. */
                    if (c->is_deepseek41) { eligible = 0; el_reason = 16; }
                    /* Muse-Glimmer: full offload only. The -ngl hybrid
                     * tail (model_forward_range / model_forward_prefill_range)
                     * is the generic Llama layer body -- no attention gate,
                     * no post-norms -- so a partial offload would compute a
                     * different network on the CPU half. */
                    if (c->is_muse_glimmer && ngl < c->n_layers) { eligible = 0; el_reason = 18; }
                    /* -ngl N < n_layers: GPU runs layers [0, N) resident for both prefill
                     * and decode; layers [N, n_layers) run on the CPU for decode. Their
                     * PREFILL is either streamed through the GPU (stream_active, decided
                     * just below) or, if the backend/model cannot stream, run on the CPU
                     * tail one ubatch at a time (model_forward_prefill_range).
                     *
                     * Only announce the split for models that can actually run a GPU
                     * layer: for a vetoed architecture nothing goes to the GPU, so the
                     * message would claim a split that does not exist. */
                    if (eligible && m->gpu.n_gpu_layers < c->n_layers) {
                        fprintf(stderr, "INFO: -ngl split: layers 0-%d GPU, %d-%d CPU\n",
                                m->gpu.n_gpu_layers - 1, m->gpu.n_gpu_layers, c->n_layers - 1);
                    }
                    /* KV cache types the device attention kernels can read.
                     * F16, Q8_0, Q4_0, TQ3 and TQ4 have device read and write paths
                     * (backend_gpu_dequant.cuh / picolm_gpu_kv_quant_store_kernel).
                     * Quantized KV additionally requires head_dim to be a multiple of
                     * 32 because a block must not straddle a KV head. */
                    if (kv_type_k != KV_CACHE_F16 || kv_type_v != KV_CACHE_F16) {
                        int kk = (kv_type_k == KV_CACHE_Q8_0 || kv_type_k == KV_CACHE_Q4_0 ||
                                  kv_type_k == KV_CACHE_TQ3 || kv_type_k == KV_CACHE_TQ4);
                        int vv = (kv_type_v == KV_CACHE_Q8_0 || kv_type_v == KV_CACHE_Q4_0 ||
                                  kv_type_v == KV_CACHE_TQ3 || kv_type_v == KV_CACHE_TQ4);
                        int quant_ok = 1;
                        if (kv_type_k != KV_CACHE_F16 && !kk) quant_ok = 0;
                        if (kv_type_v != KV_CACHE_F16 && !vv) quant_ok = 0;
                        if (quant_ok && c->head_dim % 32 != 0) quant_ok = 0;
                        if (!quant_ok) { eligible = 0; el_reason = 2; }
                    }
                    /* SSM models: enable GPU pipeline.
                     * Q+gate de-interleave race condition is fixed.
                     * Recurrence kernel matches NEON order. */
                    if (c->has_ssm) {
                        if (c->ssm_d_state <= 0 || c->ssm_d_state > 256) { eligible = 0; el_reason = 3; }
                        if (c->ssm_dt_rank <= 0) { eligible = 0; el_reason = 4; }
                        if (c->ssm_n_group <= 0) { eligible = 0; el_reason = 5; }
                        if (c->ssm_d_inner <= 0) { eligible = 0; el_reason = 6; }
                        if (c->ssm_d_conv <= 1) { eligible = 0; el_reason = 7; }
                        if (eligible && c->ssm_d_inner % c->ssm_dt_rank != 0) { eligible = 0; el_reason = 8; }
                    }

                    /* ---- weight streaming decision ----
                     * PICOLM_STREAM: unset = auto, 0 = off, 1 = force (also SSM models). */
                    m->gpu.stream_active = 0; m->gpu.stream_slots = 0;
                    if (eligible && ngl < c->n_layers) {
                        const char *se = getenv("PICOLM_STREAM");
                        int smode = se ? atoi(se) : -1;
                        int n_trunk = c->n_layers - c->n_mtp_layers;
                        const char *why = NULL;
                        if (smode == 0) why = "PICOLM_STREAM=0";
                        else if (c->n_mtp_layers > 0) why = "MTP layers present";
                        if (!why) {
                            size_t need = 0;
                            for (int l = ngl; l < n_trunk; l++) {
                                size_t b = gpu_layer_stream_bytes(m, l, device);
                                if (b > need) need = b;
                            }
                            if (need == 0) why = "no streamable tensors";
                            else if (!picolm_gpu_stream_init(2, need, device))
                                why = "backend has no weight streaming, or slot allocation failed";
                            else {
                                m->gpu.stream_active = 1; m->gpu.stream_slots = 2;
                                fprintf(stderr, "INFO: weight streaming: layers %d-%d prefill on GPU via 2 x %.1f MB slots\n",
                                        ngl, n_trunk - 1, need / 1048576.0);
                            }
                        }
                        if (why) fprintf(stderr, "INFO: weight streaming off (%s): layers %d-%d prefill on CPU\n",
                                         why, ngl, c->n_layers - 1);
                    }
                    /* -ngl 0 with nothing to stream leaves the GPU with no layers to run. */
                    if (eligible && ngl == 0 && !m->gpu.stream_active) { eligible = 0; el_reason = 11; }

                    if (eligible) {
                        /* MoE on the GPU pipelines: the prefill streams every
                         * layer's routed experts from host RAM once per ubatch,
                         * so 2048-token ubatches move a quarter of the bytes per
                         * token (Qwen3.6-35B-A3B on a V100: 230 -> 442 tok/s).
                         * PICOLM_UBATCH still overrides. Set before anything
                         * below (KV streaming included) calls
                         * picolm_prefill_ubatch(), which caches on first call. */
                        /* MoE: the experts are streamed once per ubatch. Volta: the
                         * prefill GEMMs dequantise each weight to fp16 once per
                         * ubatch (picolm_h16_gemm_volta_t), so dense models gain too
                         * (Qwen3.6-27B 1585 tokens: 473 -> 527 tok/s). */
                        if (c->has_moe || picolm_gpu_device_has_hmma(device)) picolm_prefill_ubatch_set_default(2048);
                        /* Compute KV cache sizes matching CPU allocation */
                        int kv_layers = 0;
                        /* Only attention layers in the GPU range get a device KV
                         * entry (PICOLM_NGL hybrid). n_gpu_layers was resolved
                         * above; when it covers the whole model this counts every
                         * attention layer, i.e. exactly the old behaviour. */
                        int gpu_kv_layers = 0;
                        for (int l = 0; l < c->n_layers; l++) {
                            if (!m->weights.layers[l].is_attn_layer) continue;
                            if (l < m->gpu.n_gpu_layers || m->gpu.stream_active) gpu_kv_layers++;
                            kv_layers++;
                        }
                        if (kv_layers == 0) { kv_layers = c->n_layers; gpu_kv_layers = c->n_layers; }
                        /* The device cache is indexed by an ordinal that counts
                         * attention layers WITHIN the GPU range, so it starts at
                         * 0 rather than at the model-wide count. */
                        m->gpu.gpu_kv_layers = gpu_kv_layers;

                        /* Per-layer: max_seq_len * kv_row_size_*, where kv_row_size
                         * already encodes the storage type (F16 = 2 bytes/element,
                         * Q8_0 = 34/32, Q4_0 = 18/32). Using the run state's row
                         * sizes keeps the device cache exactly the same size as the
                         * CPU cache of the same type, which is what makes it
                         * byte-interchangeable for picolm_gpu_kv_flush_to_cpu. */
                        run_state_t *rs = &m->state;
                        size_t layer_bytes_k = (size_t)c->max_seq_len * rs->kv_row_size_k;
                        size_t layer_bytes_v = (size_t)c->max_seq_len * rs->kv_row_size_v;
                        size_t total_k = (size_t)gpu_kv_layers * layer_bytes_k;
                        size_t total_v = (size_t)gpu_kv_layers * layer_bytes_v;

                        if (getenv("PICOLM_TQ_SELFTEST")) {
                            extern int picolm_gpu_tq_selftest(int device);
                            picolm_gpu_tq_selftest(device);
                        }
                        /* KV streaming (opt-in, CUDA): keep only a resident prefix + a recent-token tail of the KV
                         * cache in VRAM and stream the middle from a page-locked host mirror. See
                         * backend_kv_stream.h. PICOLM_KV_STREAM_MIB=<MiB of VRAM for KV> | auto
                         * (auto = free VRAM minus PICOLM_KV_STREAM_RESERVE_MIB, default 1536). */
                        int kvs_mode = 0;
#ifdef PICOLM_CUDA
                        {
                            const char *kvs_env = getenv("PICOLM_KV_STREAM_MIB");
                            if (kvs_env && *kvs_env && strcmp(kvs_env, "0") != 0) {
                                int swa_layer = 0;
                                for (int l = 0; l < c->n_layers; l++)
                                    if (m->weights.layers[l].is_attn_layer && c->n_swa_layer[l] > 0) swa_layer = 1;
                                size_t budget = 0;
                                size_t fb = 0, tb = 0;
                                const int have_mem = picolm_gpu_mem_info(device, &fb, &tb);
                                int auto_fits = 0;
                                if (!strcmp(kvs_env, "auto")) {
                                    /* auto: stream only if the whole cache would not fit next to the buffers that are still to be
                                     * allocated (PICOLM_KV_STREAM_RESERVE_MIB, default 1536). Then start from the MINIMAL arena;
                                     * the resident prefix is grown into the VRAM that is really left after everything is allocated. */
                                    const char *re = getenv("PICOLM_KV_STREAM_RESERVE_MIB");
                                    size_t rsv = (size_t)(re ? atoll(re) : 1536) << 20;
                                    auto_fits = have_mem && fb > rsv && fb - rsv >= total_k + total_v;
                                    budget = 1;      /* KVS_BUDGET_MIN */
                                } else {
                                    budget = (size_t)atoll(kvs_env) << 20;
                                    if (have_mem && budget > fb)
                                        fprintf(stderr, "WARN: PICOLM_KV_STREAM_MIB=%s asks for more than the %.0f MiB of VRAM that is free now; "
                                                        "Windows may silently spill buffers into system memory (slow). Use =auto, or less.\n",
                                                kvs_env, fb / 1048576.0);
                                }
                                if (swa_layer)
                                    fprintf(stderr, "INFO: KV streaming: SWA layers stream only their window (see backend_kv_stream.h)\n");
                                if (auto_fits) {
                                    fprintf(stderr, "INFO: KV streaming not needed: the whole KV cache (%zu MB) fits in free VRAM (%.0f MiB)\n",
                                            (total_k + total_v) >> 20, fb / 1048576.0);
                                } else if (budget == 0) {
                                    fprintf(stderr, "INFO: KV streaming off: no VRAM budget (PICOLM_KV_STREAM_MIB=%s)\n", kvs_env);
                                } else {
                                    g_kv_mirror_pin_device = device;          /* mirror is allocated page-locked */
                                    int mirror_ok = kv_mirror_ensure(m);
                                    g_kv_mirror_pin_device = -1;
                                    if (!mirror_ok || !rs->key_cache || !rs->kv_block) {
                                        fprintf(stderr, "INFO: KV streaming off: host KV mirror unavailable\n");
                                    } else {
                                        int ub = picolm_prefill_ubatch();
                                        if (ub > c->max_seq_len) ub = c->max_seq_len;
                                        int rc = picolm_gpu_kv_stream_alloc(budget, gpu_kv_layers, rs->kv_row_size_k, rs->kv_row_size_v,
                                                                            c->max_seq_len, ub, rs->key_cache, rs->val_cache,
                                                                            rs->kv_block,
                                                                            rs->kv_block == g_kv_mirror_pinned ? 0 : rs->kv_size,
                                                                            device);
                                        if (rc == 1) { kvs_mode = 1; g_kv_stream_auto = !strcmp(kvs_env, "auto"); }
                                        else if (rc == 2) fprintf(stderr, "INFO: KV streaming not needed: the whole KV cache fits in %.0f MiB\n", budget / 1048576.0);
                                        else fprintf(stderr, "INFO: KV streaming unavailable; using the normal KV cache\n");
                                    }
                                }
                            }
                        }
#endif
                        int kv_dev_ok = kvs_mode || picolm_gpu_kv_alloc(total_k, total_v, device);
                        if (!kv_dev_ok) {
                            fprintf(stderr, "INFO: device KV cache allocation failed (%zu MB K + %zu MB V did not fit in free VRAM)\n",
                                    total_k / (1024*1024), total_v / (1024*1024));
                            eligible = 0; el_reason = 17;
                        }
                        if (kv_dev_ok) {
                            /* Tell the cache how its rows are laid out. If the
                             * backend has no dequant path for these types it
                             * refuses, and we decline the GPU KV path below
                             * rather than run kernels over bytes they cannot
                             * decode. */
                            if (!picolm_gpu_kv_set_type((int)rs->kv_type_k, (int)rs->kv_type_v,
                                                        rs->kv_head_stride_k, rs->kv_head_stride_v,
                                                        device)) {
                                fprintf(stderr, "INFO: GPU KV cache type not supported on this backend "
                                                "(kv_k=%d kv_v=%d); staying on the CPU KV cache\n",
                                        (int)rs->kv_type_k, (int)rs->kv_type_v);
                                eligible = 0; el_reason = 2;
                            }
                        }
                        if (eligible) {
                            m->gpu.kv_k_dev = picolm_gpu_kv_k_dev(device);
                            m->gpu.kv_v_dev = picolm_gpu_kv_v_dev(device);
                            m->gpu.kv_k_cap = total_k;
                            m->gpu.kv_v_cap = total_v;
                            m->gpu.kv_active = 1;
                            if (!kvs_mode)
                            fprintf(stderr, "INFO: GPU KV cache allocated (%zu MB K + %zu MB V)\n",
                                    total_k / (1024*1024), total_v / (1024*1024));

                            /* Phase 2: allocate pipeline buffers and upload norm/RoPE weights */
                            int q_dim = c->n_heads * c->head_dim;
                            int kv_dim = c->n_kv_heads * c->head_dim;
                            /* PIPELINE BUFFER SIZING RULE:
                             * pipe_q and pipe_attn_out must be sized for the LARGEST single
                             * matmul output per token. Under-allocation causes buffer overflow
                             * where fused QKV output overwrites adjacent buffers (bk, bv, etc.),
                             * producing garbage attention output.
                             *
                             * SSM: q_dim*2 (interleaved Q+gate)
                             * GPT-2: q_dim*3 (fused QKV: [Q0,K0,V0, ...])
                             * Default: q_dim (separate QKV tensors) */
                            int q_pipeline_dim;
                            if (c->has_ssm) q_pipeline_dim = q_dim * 2;
                            else if (c->is_gpt2) q_pipeline_dim = q_dim * 3;
                            else q_pipeline_dim = q_dim;
                            /* Decode on SSM models also puts the attention output gate
                             * (n_heads * head_dim) into pipe_gate; a MoE n_ffn (the
                             * expert width) is smaller than that. */
                            int dec_gu = c->n_ffn;
                            if (c->has_ssm && dec_gu < q_pipeline_dim) dec_gu = q_pipeline_dim;
                            if (!picolm_gpu_pipeline_alloc(c->n_embd, q_pipeline_dim, kv_dim, dec_gu, c->vocab_size, device)) {
                                fprintf(stderr, "WARN: GPU pipeline buffer alloc failed\n");
                            }
                            /* Prefill batch buffers - xb_stride must accommodate both
                             * q_pipeline_dim (attention QKV) and ssm_conv_dim (SSM QKV).
                             *
                             * Sized by the UBATCH size, NOT max_seq_len: the GPU prefill
                             * loop chunks every prompt into picolm_prefill_ubatch() tokens
                             * and never touches more than that per launch. Allocating for
                             * max_seq_len over-reserved ~221 KB of VRAM per context token
                             * on a 27B (n_ffn=17408) -- 5.4 GB at 24k ctx -- which
                             * exhausted a 24 GB card long before the KV cache did. This
                             * is a pure allocation fix; no kernel or indexing changes. */
                            int ssm_conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
                            int xb_stride = q_pipeline_dim;
                            if (ssm_conv_dim > xb_stride) xb_stride = ssm_conv_dim;
                            if (c->n_embd > xb_stride) xb_stride = c->n_embd;
                            int gpu_max_ubatch = picolm_prefill_ubatch();
                            if (gpu_max_ubatch > c->max_seq_len) gpu_max_ubatch = c->max_seq_len;
                            /* The SSM prefill also writes alpha/beta into the gate/up
                             * buffers at xb_stride per token. For a MoE, n_ffn is the
                             * small expert width (512 on Qwen3.6-35B-A3B) and those
                             * writes ran past the end of the buffers. */
                            int gu_dim = c->n_ffn;
                            if (c->has_ssm && gu_dim < xb_stride) gu_dim = xb_stride;
                            if (!picolm_gpu_pipeline_batch_alloc(c->n_embd, q_pipeline_dim, kv_dim,
                                                                 gu_dim, xb_stride, gpu_max_ubatch, device)) {
                                fprintf(stderr, "WARN: GPU prefill batch buffer alloc failed\n");
                            }

                            /* MoE: the routed experts of as many layers as fit go to VRAM
                             * (after the KV cache and the pipeline buffers, leaving
                             * PICOLM_MOE_VRAM_RESERVE_MB, default 1024, for the
                             * prefill scratch); decode and prefill then run those
                             * layers' experts on the GPU from VRAM. A 35B-A3B Q4_K_M
                             * fits a 32 GB card whole. PICOLM_MOE_VRAM=0 keeps them
                             * all in host RAM. */
                            if (c->has_moe && c->n_expert > 0 && (c->n_ff_exp % 256 == 0 || c->is_glm4moe) && c->n_embd % 256 == 0 &&
                                !c->is_glm5 && !c->is_deepseek2) {
                                const char *e = getenv("PICOLM_MOE_VRAM");
                                const char *r = getenv("PICOLM_MOE_VRAM_RESERVE_MB");
                                size_t reserve = (size_t)(r ? atol(r) : 1024) << 20;
                                /* glm4moe: the layers left in RAM are streamed in prefill through
                                 * two staging slots (current + prefetched layer) plus the routed
                                 * rows (gate/up/down activations, fp16 copies); size the default
                                 * reserve for that so the streaming never runs out of VRAM
                                 * (~3 GB at ubatch 2048 for GLM-4.5-Air). */
                                if (!r && c->is_glm4moe) {
                                    size_t lmax = 0;
                                    for (int l = 0; l < c->n_layers - c->n_mtp_layers; l++) {
                                        const layer_weights_t *lw = &m->weights.layers[l];
                                        if (!lw->ffn_gate_exps) continue;
                                        const size_t b = (size_t)c->n_expert * c->n_ff_exp *
                                                         (gguf_type_row_size(lw->type_ffn_gate_exps, c->n_embd) +
                                                          gguf_type_row_size(lw->type_ffn_up_exps, c->n_embd)) +
                                                         (size_t)c->n_expert * c->n_embd * gguf_type_row_size(lw->type_ffn_down_exps, c->n_ff_exp);
                                        if (b > lmax) lmax = b;
                                    }
                                    const size_t pairs = (size_t)picolm_prefill_ubatch() * c->n_expert_used;
                                    const size_t mx = (size_t)(c->n_embd > c->n_ff_exp ? c->n_embd : c->n_ff_exp);
                                    const size_t est = 2 * lmax + pairs * (2 * (size_t)c->n_embd + 2 * (size_t)c->n_ff_exp) * 4 +
                                                       pairs * mx * 2 + (size_t)4 * c->n_embd * c->n_ff_exp + ((size_t)384 << 20);
                                    if (est > reserve) reserve = est;
                                }
                                if (!(e && atoi(e) == 0)) {
#if defined(_WIN32) || defined(CLOCK_MONOTONIC)
                                    double t0 = pp_now();
#endif
                                    size_t up = 0; int nl = 0, all = 0, full = 0;
                                    for (int l = 0; l < c->n_layers - c->n_mtp_layers; l++) {
                                        const layer_weights_t *lw = &m->weights.layers[l];
                                        gpu_layer_weights_t *gl = &m->gpu.layers[l];
                                        if (!lw->ffn_gate_exps || !lw->ffn_up_exps || !lw->ffn_down_exps) continue;
                                        /* only the layers whose MoE runs on the GPU (gpu_moe_decode,
                                         * moe_batch_gpu: router and shared expert uploaded above) */
                                        if (!gl->moe_router || !gl->shexp_gate) continue;
                                        /* and only if the fused decode can actually consume these
                                         * expert tensors. A resident-but-unused expert tensor is a
                                         * severe slowdown (the upload evicts the model's page cache and
                                         * decode then streams the experts back off disk), so the
                                         * question is asked of the backend, which is the only place
                                         * that knows what its decode supports -- never a type list
                                         * duplicated here. */
                                        if (!picolm_gpu_moe_decode_supported((int)lw->type_ffn_gate_exps,
                                                                             (int)lw->type_ffn_up_exps,
                                                                             (int)lw->type_ffn_down_exps,
                                                                             c->n_expert, c->n_expert_used,
                                                                             c->n_embd, c->n_ff_exp)) continue;
                                        /* the shared gate is read as F32 by the top-K kernel */
                                        if (lw->ffn_gate_inp_shexp && lw->type_ffn_gate_inp_shexp != GGUF_TYPE_F32) continue;
                                        all++;
                                        if (full) continue;
                                        size_t gs = (size_t)c->n_expert * c->n_ff_exp * gguf_type_row_size(lw->type_ffn_gate_exps, c->n_embd);
                                        size_t us = (size_t)c->n_expert * c->n_ff_exp * gguf_type_row_size(lw->type_ffn_up_exps, c->n_embd);
                                        size_t ds = (size_t)c->n_expert * c->n_embd * gguf_type_row_size(lw->type_ffn_down_exps, c->n_ff_exp);
                                        size_t fb = 0, tb = 0;
                                        if (!picolm_gpu_mem_info(device, &fb, &tb) || fb < gs + us + ds + reserve) {
                                            if (getenv("PICOLM_MOE_VRAM_DBG"))
                                                fprintf(stderr, "INFO: MoE: VRAM full at layer %d (free %.2f GB, layer %.2f GB + reserve %.2f GB)\n",
                                                        l, fb / 1e9, (gs + us + ds) / 1e9, reserve / 1e9);
                                            full = 1; continue;
                                        }
                                        picolm_gpu_upload_native(1);
                                        int ok_ = picolm_gpu_tensor_upload(&gl->exp_gate, lw->ffn_gate_exps, lw->type_ffn_gate_exps,
                                                                           c->n_embd, c->n_expert * c->n_ff_exp, device) &&
                                                  picolm_gpu_tensor_upload(&gl->exp_up, lw->ffn_up_exps, lw->type_ffn_up_exps,
                                                                           c->n_embd, c->n_expert * c->n_ff_exp, device) &&
                                                  picolm_gpu_tensor_upload(&gl->exp_down, lw->ffn_down_exps, lw->type_ffn_down_exps,
                                                                           c->n_ff_exp, c->n_expert * c->n_embd, device);
                                        picolm_gpu_upload_native(0);
                                        if (!ok_) {
                                            if (getenv("PICOLM_MOE_VRAM_DBG")) fprintf(stderr, "INFO: MoE: expert upload failed at layer %d\n", l);
                                            if (gl->exp_gate) { picolm_gpu_tensor_free(gl->exp_gate); gl->exp_gate = NULL; }
                                            if (gl->exp_up) { picolm_gpu_tensor_free(gl->exp_up); gl->exp_up = NULL; }
                                            if (gl->exp_down) { picolm_gpu_tensor_free(gl->exp_down); gl->exp_down = NULL; }
                                            full = 1; continue;
                                        }
                                        up += gs + us + ds; nl++;
                                    }
#if defined(_WIN32) || defined(CLOCK_MONOTONIC)
                                    double t1 = pp_now();
                                    if (nl)
                                        fprintf(stderr, "INFO: MoE: routed experts of %d/%d layers in VRAM (%.1f GB, %.1f s)\n",
                                                nl, all, up / 1e9, (t1 - t0) / 1e3);
#else
                                    if (nl)
                                        fprintf(stderr, "INFO: MoE: routed experts of %d/%d layers in VRAM (%.1f GB)\n",
                                                nl, all, up / 1e9);
#endif
                                    /* Invariant audit: every VRAM-resident expert tensor must be one
                                     * the fused decode can consume. If it is not, the layer would
                                     * hold VRAM while decode still reads it from host RAM, which is
                                     * a large slowdown for the whole run -- so drop such a tensor
                                     * back to host RAM rather than leave the trap in place. Should
                                     * be unreachable: the upload above asks the very same predicate. */
                                    for (int l = 0; l < c->n_layers - c->n_mtp_layers; l++) {
                                        gpu_layer_weights_t *gl = &m->gpu.layers[l];
                                        const layer_weights_t *lw = &m->weights.layers[l];
                                        if (!gl->exp_gate) continue;
                                        if (picolm_gpu_moe_decode_supported((int)lw->type_ffn_gate_exps,
                                                                            (int)lw->type_ffn_up_exps,
                                                                            (int)lw->type_ffn_down_exps,
                                                                            c->n_expert, c->n_expert_used,
                                                                            c->n_embd, c->n_ff_exp)) continue;
                                        fprintf(stderr, "WARN: MoE: layer %d expert tensors are in VRAM but the \n"
                                                        "      fused decode cannot consume them (gate type %d, up type %d,\n"
                                                        "      down type %d); releasing them back to host RAM.\n",
                                                l, (int)lw->type_ffn_gate_exps, (int)lw->type_ffn_up_exps,
                                                (int)lw->type_ffn_down_exps);
                                        picolm_gpu_tensor_free(gl->exp_gate); gl->exp_gate = NULL;
                                        picolm_gpu_tensor_free(gl->exp_up); gl->exp_up = NULL;
                                        picolm_gpu_tensor_free(gl->exp_down); gl->exp_down = NULL;
                                    }
                                }
                            }

                            /* MoE: page-lock the routed experts left in host RAM now, so the
                             * prefill's expert streaming (moe_batch_gpu) DMAs at full PCIe
                             * speed from the first prompt on; this also reads them in once.
                             * PICOLM_GPU_MOE_PIN=0 leaves them pageable. Pinning is a
                             * best-effort optimisation (cudaHostRegisterReadOnly is not
                             * supported on Windows): the first failure stops the attempt,
                             * the tensors stay pageable and the DMA still works. */
                            if (c->has_moe && c->n_expert > 0) {
                                const char *e = getenv("PICOLM_GPU_MOE_PIN");
                                if (!(e && atoi(e) == 0)) {
#if defined(_WIN32) || defined(CLOCK_MONOTONIC)
                                    double t0 = pp_now();
#endif
                                    size_t pinned = 0, pin_cap = (size_t)-1;
#ifdef __linux__
                                    {
                                        /* Page-locked memory cannot be reclaimed: never pin
                                         * past MemAvailable minus PICOLM_GPU_MOE_PIN_RESERVE_MB
                                         * (default 6144), so a model larger than RAM + VRAM
                                         * leaves the rest pageable instead of starving the
                                         * system. */
                                        const char *rs = getenv("PICOLM_GPU_MOE_PIN_RESERVE_MB");
                                        const size_t res = (size_t)(rs ? atol(rs) : 6144) << 20;
                                        FILE *mi = fopen("/proc/meminfo", "r");
                                        if (mi) {
                                            char ln[256]; unsigned long long kb = 0;
                                            while (fgets(ln, sizeof ln, mi))
                                                if (sscanf(ln, "MemAvailable: %llu kB", &kb) == 1) break;
                                            fclose(mi);
                                            if (kb) pin_cap = (size_t)kb * 1024 > res ? (size_t)kb * 1024 - res : 0;
                                        }
                                    }
#endif
                                    for (int l = 0; l < c->n_layers - c->n_mtp_layers; l++) {
                                        const layer_weights_t *lw = &m->weights.layers[l];
                                        if (!lw->ffn_gate_exps || !lw->ffn_up_exps || !lw->ffn_down_exps) continue;
                                        if (m->gpu.layers[l].exp_gate) continue;   /* in VRAM */
                                        size_t gs = (size_t)c->n_expert * c->n_ff_exp * gguf_type_row_size(lw->type_ffn_gate_exps, c->n_embd);
                                        size_t us = (size_t)c->n_expert * c->n_ff_exp * gguf_type_row_size(lw->type_ffn_up_exps, c->n_embd);
                                        size_t ds = (size_t)c->n_expert * c->n_embd * gguf_type_row_size(lw->type_ffn_down_exps, c->n_ff_exp);
                                        if (pinned + gs + us + ds > pin_cap) break;
                                        int np_ = 0;
                                        if (picolm_gpu_pin_host(lw->ffn_gate_exps, gs)) { pinned += gs; np_++; }
                                        if (picolm_gpu_pin_host(lw->ffn_up_exps, us)) { pinned += us; np_++; }
                                        if (picolm_gpu_pin_host(lw->ffn_down_exps, ds)) { pinned += ds; np_++; }
                                        m->gpu.moe_pinned[l] = np_ == 3;
                                    }
#if defined(_WIN32) || defined(CLOCK_MONOTONIC)
                                    double t1 = pp_now();
                                    if (pinned)
                                        fprintf(stderr, "INFO: MoE: pinned %.1f GB of routed experts for GPU expert streaming (%.1f s)\n",
                                                pinned / 1e9, (t1 - t0) / 1e3);
#else
                                    if (pinned)
                                        fprintf(stderr, "INFO: MoE: pinned %.1f GB of routed experts for GPU expert streaming\n",
                                                pinned / 1e9);
#endif
                                }
                            }

                            /* Pre-allocate logits buffer for GPU decode output projection */
                            {
                                size_t logits_bytes = (size_t)c->vocab_size * sizeof(float);
                                extern int picolm_gpu_pipeline_logits_alloc(size_t bytes, int device);
                                if (!picolm_gpu_pipeline_logits_alloc(logits_bytes, device)) {
                                    fprintf(stderr, "WARN: GPU logits buffer alloc failed\n");
                                }
                            }

                            /* Pre-allocate Q8_0 scratch buffers to max size needed
                             * to avoid runtime reallocation races between GPU work
                             * and host-side cudaFree/cudaMalloc in reserve/reserve_i8.
                             * Max input dim = max(q_pipeline_dim, ssm_conv_dim, n_ffn).
                             * Max batch = the UBATCH size, not max_seq_len -- these are
                             * activation panels for one prefill launch, and they were
                             * costing ~480 MB at 24k ctx on a 27B (17408-wide rows) for
                             * no reason. Same argument as the pipe_*_b buffers above. */
                            int max_q8_dim = q_pipeline_dim;
                            if (ssm_conv_dim > max_q8_dim) max_q8_dim = ssm_conv_dim;
                            if (c->n_ffn > max_q8_dim) max_q8_dim = c->n_ffn;
                            /* The batched Q8 kernels work in 16-row tiles, so a chunk of nt
                             * rows touches ceil16(nt) rows: pad the panel the same way. */
                            size_t q8_rows = ((size_t)gpu_max_ubatch + 15) & ~(size_t)15;
                            size_t max_xq = q8_rows * max_q8_dim;
                            size_t max_xd = q8_rows * (max_q8_dim + 31) / 32 * sizeof(float);
                            picolm_gpu_prealloc_q8(max_xq, max_xd, device);

                            /* Upload norm weights and RoPE tables to device.
                             *
                             * The SWA table is NOT the same width as the global
                             * one: a model can give SWA layers their own RoPE
                             * dimension (Spark-X2.5: rope.dimension_count=64 but
                             * rope.dimension_count_swa=256), so a position's
                             * cos/sin run has swa_half = rope_dim_swa/2 entries
                             * against rope_half for everything else. Uploading the
                             * SWA table with rope_n (the global size) truncates it
                             * to a quarter and the per-position stride in the
                             * consumers then walks off the end of the buffer.
                             *
                             * The old gate uploaded this only for Gemma-3n, so on
                             * Spark both pointers stayed NULL while model_ssm.c
                             * still indexed them as `NULL + pos*rope_half` -- the
                             * decode path read whatever lives below address zero.
                             * Gate on "does this model have SWA tables at all"
                             * instead, and size each table from its own half. */
                            run_state_t *s = &m->state;
                            {
                                int rope_dim = (c->rope_dim > 0) ? c->rope_dim : c->head_dim;
                                int rope_half = rope_dim / 2;
                                size_t rope_n = (size_t)c->max_seq_len * rope_half;
                                m->gpu.rope_cos_dev = picolm_gpu_upload_f32(s->rope_cos, rope_n, device);
                                m->gpu.rope_sin_dev = picolm_gpu_upload_f32(s->rope_sin, rope_n, device);
                                /* SWA RoPE tables: present whenever the model has
                                 * a per-layer SWA RoPE (own rope_dim and/or its own
                                 * freq_base), i.e. whenever init_swa_rope_tables()
                                 * actually built them. */
                                int swa_rope_wide = (c->rope_dim_swa > 0) ? c->rope_dim_swa : rope_dim;
                                int swa_half_len = swa_rope_wide / 2;
                                if (s->rope_cos_swa && s->rope_sin_swa &&
                                    (c->is_gemma3n || c->is_spark25 || c->n_swa > 0)) {
                                    size_t rope_n_swa = (size_t)c->max_seq_len * swa_half_len;
                                    m->gpu.rope_cos_swa_dev = picolm_gpu_upload_f32(s->rope_cos_swa, rope_n_swa, device);
                                    m->gpu.rope_sin_swa_dev = picolm_gpu_upload_f32(s->rope_sin_swa, rope_n_swa, device);
                                } else {
                                    m->gpu.rope_cos_swa_dev = NULL;
                                    m->gpu.rope_sin_swa_dev = NULL;
                                }
                            }
                            /* Output norm */
                            m->gpu.output_norm_dev = picolm_gpu_upload_f32(s->output_norm_w, c->n_embd, device);
                            /* GPT-2: output norm bias */
                            if (s->output_norm_b) {
                                m->gpu.output_norm_bias_dev =
                                    picolm_gpu_upload_f32(s->output_norm_b, c->n_embd, device);
                            }
                            /* Model-specified attention-logit scale
                             * (granite.attention.scale = 1/128 etc.).
                             * 0 = default 1/sqrt(head_dim). */
                            picolm_gpu_set_attn_scale(c->attn_score_scale);
                            /* Per-layer norm weights (resident layers, plus every streamed layer: they are tiny) */
                            for (int l = 0; l < (m->gpu.stream_active ? c->n_layers - c->n_mtp_layers : ngl); l++) {
                                m->gpu.attn_norm_dev[l] =
                                    picolm_gpu_upload_f32(s->attn_norm_w[l], c->n_embd, device);
                                /* GPT-2 LayerNorm bias */
                                if (s->attn_norm_b[l]) {
                                    if (getenv("PICOLM_DBG") && l == 0) {
                                        fprintf(stderr, "[CPUDBG LN weight][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                                                s->attn_norm_w[l][0], s->attn_norm_w[l][1],
                                                s->attn_norm_w[l][2], s->attn_norm_w[l][3]);
                                        fprintf(stderr, "[CPUDBG LN bias][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                                                s->attn_norm_b[l][0], s->attn_norm_b[l][1],
                                                s->attn_norm_b[l][2], s->attn_norm_b[l][3]);
                                    }
                                    m->gpu.attn_norm_bias_dev[l] =
                                        picolm_gpu_upload_f32(s->attn_norm_b[l], c->n_embd, device);
                                }
                                m->gpu.post_attn_norm_dev[l] =
                                    picolm_gpu_upload_f32(s->post_attn_norm_w[l], c->n_embd, device);
                                /* Muse-Glimmer post-norms (eps 1e-8, applied after
                                 * attn_output / ffn_down). The host buffers are
                                 * dequantized (or 1.0 fallback) by allocate_run_state. */
                                if (c->is_muse_glimmer) {
                                    m->gpu.attn_post_norm_dev[l] =
                                        picolm_gpu_upload_f32(s->attn_post_norm_w[l], c->n_embd, device);
                                    m->gpu.post_ffw_norm_dev[l] =
                                        picolm_gpu_upload_f32(s->post_ffw_norm_w[l], c->n_embd, device);
                                }
                                if (s->post_attn_norm_b[l]) {
                                    m->gpu.post_attn_norm_bias_dev[l] =
                                        picolm_gpu_upload_f32(s->post_attn_norm_b[l], c->n_embd, device);
                                }
                                /* QK-norm weights (Qwen3): per-head RMSNorm [head_dim]
                                 * Only upload if the model actually has QK-norm tensors
                                 * (w->layers[l].attn_q_norm non-NULL). The host buffer
                                 * is always allocated but initialized to 1.0 when absent.
                                 * Must match the CPU path which checks lw->attn_q_norm. */
                                if (m->weights.layers[l].attn_q_norm) {
                                    m->gpu.attn_qk_norm_q_dev[l] =
                                        picolm_gpu_upload_f32(s->attn_q_norm_w[l], c->head_dim, device);
                                    m->gpu.attn_qk_norm_k_dev[l] =
                                        picolm_gpu_upload_f32(s->attn_k_norm_w[l], c->head_dim, device);
                                }
                                /* GPT-2 QKV bias: [3*dim] F32 */
                                if (m->weights.layers[l].attn_qkv_bias) {
                                    m->gpu.attn_qkv_bias_dev[l] =
                                        picolm_gpu_upload_f32((float *)m->weights.layers[l].attn_qkv_bias, 3*c->n_embd, device);
                                }
                                /* glm4moe separate Q/K/V biases */
                                if (m->weights.layers[l].attn_q_bias) {
                                    const int qd = c->n_heads * c->head_dim, kvd = c->n_kv_heads * c->head_dim;
                                    m->gpu.attn_q_bias_dev[l] = picolm_gpu_upload_f32((float *)m->weights.layers[l].attn_q_bias, qd, device);
                                    if (m->weights.layers[l].attn_k_bias)
                                        m->gpu.attn_k_bias_dev[l] = picolm_gpu_upload_f32((float *)m->weights.layers[l].attn_k_bias, kvd, device);
                                    if (m->weights.layers[l].attn_v_bias)
                                        m->gpu.attn_v_bias_dev[l] = picolm_gpu_upload_f32((float *)m->weights.layers[l].attn_v_bias, kvd, device);
                                }
                                /* GPT-2 output bias: [dim] F32 */
                                if (m->weights.layers[l].attn_output_bias) {
                                    m->gpu.attn_output_bias_dev[l] =
                                        picolm_gpu_upload_f32((float *)m->weights.layers[l].attn_output_bias, c->n_embd, device);
                                }
                                /* GPT-2 FFN biases */
                                if (m->weights.layers[l].ffn_up_bias) {
                                    m->gpu.ffn_up_bias_dev[l] =
                                        picolm_gpu_upload_f32((float *)m->weights.layers[l].ffn_up_bias, c->n_ffn, device);
                                }
                                if (m->weights.layers[l].ffn_down_bias) {
                                    m->gpu.ffn_down_bias_dev[l] =
                                        picolm_gpu_upload_f32((float *)m->weights.layers[l].ffn_down_bias, c->n_embd, device);
                                }
                            }

                            /* SSM pipeline buffers and weight uploads (for hybrid layers) */
                            if (c->has_ssm) {
                                int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
                                if (!picolm_gpu_ssm_pipeline_alloc(conv_dim, c->ssm_d_inner,
                                                                    c->ssm_dt_rank, device)) {
                                    fprintf(stderr, "WARN: GPU SSM pipeline buffer alloc failed\n");
                                }
                                run_state_t *ss = &m->state;
                                int head_v_dim = c->ssm_d_inner / c->ssm_dt_rank;
                                for (int l = 0; l < c->n_layers; l++) {
                                    layer_weights_t *lw = &m->weights.layers[l];
                                    if (lw->is_attn_layer) continue;
                                    m->gpu.ssm_a_dev[l] = picolm_gpu_upload_f32(ss->ssm_a_w[l], c->ssm_dt_rank, device);
                                    m->gpu.ssm_dt_dev[l] = picolm_gpu_upload_f32(ss->ssm_dt_w[l], c->ssm_dt_rank, device);
                                    m->gpu.ssm_norm_dev[l] = picolm_gpu_upload_f32(ss->ssm_norm_w[l], head_v_dim, device);
                                    /* Allocate device-resident SSM state */
                                    if (ss->ssm_state[l]) {
                                        size_t ssm_st_bytes = (size_t)c->ssm_d_state *
                                             (size_t)c->ssm_d_state *
                                             (size_t)c->ssm_dt_rank * sizeof(float);
                                        m->gpu.ssm_state_dev[l] = picolm_gpu_alloc_device(ssm_st_bytes, device);
                                        if (m->gpu.ssm_state_dev[l]) {
                                            picolm_gpu_device_memset(m->gpu.ssm_state_dev[l], 0,
                                                ssm_st_bytes, device);
                                        }
                                    }
                                    /* Conv state: (d_conv-1) * conv_dim floats */
                                    size_t conv_st_bytes = (size_t)(c->ssm_d_conv - 1) *
                                        (size_t)conv_dim * sizeof(float);
                                    m->gpu.ssm_conv_state_dev[l] = picolm_gpu_alloc_device(conv_st_bytes, device);
                                    if (m->gpu.ssm_conv_state_dev[l]) {
                                        picolm_gpu_device_memset(m->gpu.ssm_conv_state_dev[l], 0,
                                            conv_st_bytes, device);
                                    }
                                }
                                /* Upload head_map for v-head remapping (if GGUF reorders v-heads) */
                                {
                                    int n_vh = c->ssm_dt_rank;
                                    int n_kh = c->ssm_n_group;
                                    int n_vpk = c->ssm_dt_rank / n_kh;
                                    int half_vpk = n_vpk / 2;
                                    int do_rm = !m->from_safetensors && n_kh > 0 &&
                                                n_kh < n_vh && half_vpk > 0;
                                    if (do_rm) {
                                        int *hmap = alloca(n_vh * sizeof(int));
                                        int *himap = alloca(n_vh * sizeof(int));
                                        for (int h = 0; h < n_vh; h++) {
                                            hmap[h] = qwen35_vhead_gguf(h, n_vpk, n_kh);
                                            himap[h] = qwen35_vhead_natural(h, n_vpk, n_kh);
                                        }
                                        m->gpu.ssm_head_map_dev = picolm_gpu_upload_int(hmap, n_vh, device);
                                        m->gpu.ssm_head_invmap_dev = picolm_gpu_upload_int(himap, n_vh, device);
                                    }
                                }
                            }
                        } else {
                            fprintf(stderr, "WARN: GPU KV cache allocation failed, falling back to CPU\n");
                        }
                    } else {
                        const char *reason = "unknown";
                        if (el_reason == 1) reason = "unsupported rope_type";
                        else if (el_reason == 2) reason = "KV cache not F16 (GPU attention requires F16 std430)";
                        else if (el_reason == 9) reason = "Spark-X2.5 not implemented by the GPU decode pipeline "
                                                        "(no head-wise attn gate / per-layer SWA rope dim)";
                        else if (el_reason == 12) reason = "DeepSeek V3 not implemented by the GPU decode pipeline "
                                                           "(no MLA attention / MoE FFN kernels)";
                        else if (el_reason == 13) reason = "GLM-5 not implemented by the GPU decode pipeline "
                                                           "(no MLA/KDA/DSA/hyper-connection/nextn kernels)";
                        else if (el_reason == 14) reason = "SenseNova-Loop not implemented by the GPU decode pipeline "
                                                           "(no mHC routing / looped weight-reuse / sensenova_layer kernels)";
                        else if (el_reason == 15) reason = "Qwen4 not implemented by the GPU decode pipeline "
                                                           "(no hyper-connection / QSA indexer / PLE kernels, sigmoid GDN gate)";
                        else if (el_reason == 18) reason = "Muse-Glimmer requires full GPU offload (-ngl < n_layers) "
                                                           "-- the hybrid CPU tail has no attention gate / post-norms";
                        else if (el_reason == 16) reason = "DeepSeek V4.1 not implemented by the GPU decode pipeline "
                                                           "(no MQA+compressed-KV / lightning-indexer / engram / "
                                                           "mHC 4-stream-with-lag kernels)";
                        else if (el_reason == 17) reason = "the device KV cache did not fit in free VRAM: use PICOLM_KV_STREAM_MIB=auto "
                                                           "(stream the cold part from host RAM), a smaller -c, or a smaller -ctk/-ctv";
                        else if (el_reason == 11) reason = "-ngl 0 needs weight streaming, which this backend/model does not provide "
                                                         "(use -ngl N>0, or leave -ngl unset)";
                        else if (el_reason >= 3) reason = "SSM config incompatible with GPU pipeline";
                        else if (!c->has_ssm) reason = "non-SSM model ineligible";
                        fprintf(stderr, "INFO: GPU KV cache disabled (%s; SSM=%d rope=%d kv_k=%d kv_v=%d)\n",
                                reason, c->has_ssm, c->rope_type, kv_type_k, kv_type_v);
                        /* SOFT FALLBACK: run this model purely on the CPU.
                         *
                         * Without this, m->gpu.active stays 1 while kv_active is
                         * 0, and the CPU forward path still installs the uploaded
                         * GPU weight handles (tensor_set_gpu_tensor) and calls
                         * model_forward_gpu()/ssm_forward() with gpu_lw set. Those
                         * dispatch GPU kernels against state that was only
                         * partially staged, which raised cudaErrorIllegalAddress
                         * (700). That error is sticky: every later CUDA call --
                         * including wipes and allocations -- also fails, so the
                         * user sees a cascade of bogus "reserve OOM" messages and
                         * eventually either garbage output or the FATAL abort in
                         * ssm_forward(). Reproduced with a hybrid Qwen3.6 and
                         * -ctk/-ctv q8_0.
                         *
                         * Same treatment the incomplete-upload path already
                         * applies: clear both flags so every GPU dispatch site
                         * sees a consistent "not using the GPU" state. The
                         * weight upload itself is left in place, so a future
                         * non-F16 GPU attention can build on it without a reload. */
                        m->gpu.active = 0;
                        m->gpu.kv_active = 0;
                        /* SSM model: upload small SSM F32 weights to device for the GPU kernels
                         * that are already called from ssm_forward().
                         * These are: ssm_a [dt_rank], ssm_dt [dt_rank], ssm_norm [head_v_dim] per layer.
                         * The larger SSM weights (conv1d, alpha, beta) were already uploaded above
                         * as GPU tensor handles during the per-layer upload loop. */
                        if (c->has_ssm) {
                            /* SSM pipeline buffers (needed for the future hybrid layer branch) */
                            {
                                int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
                                if (!picolm_gpu_ssm_pipeline_alloc(conv_dim, c->ssm_d_inner,
                                                                    c->ssm_dt_rank, device)) {
                                    fprintf(stderr, "WARN: GPU SSM pipeline buffer alloc failed\n");
                                }
                            }
                            run_state_t *s = &m->state;
                            int head_v_dim = c->ssm_d_inner / c->ssm_dt_rank;
                            for (int l = 0; l < c->n_layers; l++) {
                                layer_weights_t *lw = &m->weights.layers[l];
                                if (lw->is_attn_layer) continue;
                                m->gpu.ssm_a_dev[l] = picolm_gpu_upload_f32(s->ssm_a_w[l], c->ssm_dt_rank, device);
                                m->gpu.ssm_dt_dev[l] = picolm_gpu_upload_f32(s->ssm_dt_w[l], c->ssm_dt_rank, device);
                                m->gpu.ssm_norm_dev[l] = picolm_gpu_upload_f32(s->ssm_norm_w[l], head_v_dim, device);
                                /* Allocate device-resident SSM state */
                                if (s->ssm_state[l]) {
                                    size_t st_bytes = (size_t)c->ssm_dt_rank * c->ssm_d_state * c->ssm_d_state * sizeof(float);
                                    m->gpu.ssm_state_dev[l] = picolm_gpu_alloc_device(st_bytes, device);
                                    /* Initialize to zero (fresh start) */
                                    if (m->gpu.ssm_state_dev[l])
                                        picolm_gpu_device_memset(m->gpu.ssm_state_dev[l], 0, st_bytes, device);
                                }
                                /* Allocate device-resident conv state: [(d_conv-1) x conv_dim] */
                                if (s->ssm_conv_state[l]) {
                                    int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
                                    size_t cs_bytes = (size_t)(c->ssm_d_conv - 1) * conv_dim * sizeof(float);
                                    m->gpu.ssm_conv_state_dev[l] = picolm_gpu_alloc_device(cs_bytes, device);
                                    if (m->gpu.ssm_conv_state_dev[l])
                                        picolm_gpu_device_memset(m->gpu.ssm_conv_state_dev[l], 0, cs_bytes, device);
                                }
                            }
                            /* Upload head_map for v-head remapping (if needed) */
                            {
                                int do_remap = (c->ssm_n_group > 0 && c->ssm_n_group < c->ssm_dt_rank);
                                if (do_remap) {
                                    int n_v_heads = c->ssm_dt_rank;
                                    int n_k_heads = c->ssm_n_group;
                                    int n_vpk = c->ssm_dt_rank / n_k_heads;
                                    int *hmap = alloca(n_v_heads * sizeof(int));
                                    int *himap = alloca(n_v_heads * sizeof(int));
                                    for (int h = 0; h < n_v_heads; h++) {
                                        hmap[h] = qwen35_vhead_gguf(h, n_vpk, n_k_heads);
                                        himap[h] = qwen35_vhead_natural(h, n_vpk, n_k_heads);
                                    }
                                    m->gpu.ssm_head_map_dev = picolm_gpu_upload_int(hmap, n_v_heads, device);
                                    m->gpu.ssm_head_invmap_dev = picolm_gpu_upload_int(himap, n_v_heads, device);
                                }
                            }
                        }
                    }
                }
                /* Log per-type upload stats */
                int tcounts[512] = {0};
                for (int l = 0; l < c->n_layers; l++) {
                    layer_weights_t *lw = &m->weights.layers[l];
                    int types[] = {lw->type_attn_q, lw->type_attn_k, lw->type_attn_v,
                                   lw->type_attn_output, lw->type_ffn_gate, lw->type_ffn_up, lw->type_ffn_down};
                    for (int j = 0; j < 7; j++) {
                        int t = types[j];
                        if (t >= 0 && t < 512) tcounts[t]++;
                    }
                }
                /* Count output tensor */
                int ot = m->weights.type_output;
                if (ot >= 0 && ot < 512) tcounts[ot]++;
                if (uploaded < attempted) {
                    /* Partial upload: some tensor is unsupported on GPU, or an
                     * architecture branch above does not cover it. Running with
                     * NULL weight pointers produces fluent-looking garbage, not a
                     * crash, so this MUST stop the GPU path -- and it has to
                     * clear kv_active too. Only clearing `active` was not enough:
                     * the CLI gates on model.gpu.kv_active (picolm.c), so it went
                     * on calling model_forward_gpu() over a third of a model's
                     * weights and produced gibberish. */
                    m->gpu.active = 0;
                    m->gpu.kv_active = 0;
                    fprintf(stderr, "WARN: GPU upload incomplete (%d/%d tensors) -- "
                            "falling back to CPU (GPU would run with NULL weights)\n",
                            uploaded, attempted);
                } else {
                    fprintf(stderr, "INFO: GPU weights uploaded (%d/%d tensors)\n", uploaded, attempted);
#ifdef PICOLM_CUDA
                    /* KV streaming with an `auto` budget was sized before the pipeline/batch/scratch buffers
                     * existed (it had to reserve blind); everything is allocated now, so hand the leftover VRAM
                     * to the resident prefix. PICOLM_KV_STREAM_MARGIN_MIB (default 512) is kept free for
                     * buffers that are allocated lazily at run time. */
                    if (g_kv_stream_auto && m->gpu.kv_active) {
                        const char *mg = getenv("PICOLM_KV_STREAM_MARGIN_MIB");
                        picolm_gpu_kv_stream_grow(device, (size_t)(mg ? atoll(mg) : 512) << 20);
                    }
#endif
                }
                int tgpu = 0;
                for (int t = 0; t < 512; t++) {
                    if (tcounts[t]) {
                        fprintf(stderr, "  type %d (%s): %d tensors\n", t, gguf_type_name(t), tcounts[t]);
                        tgpu += tcounts[t];
                    }
                }
                if (tgpu != uploaded) {
                    fprintf(stderr, "  [NOTE: tgpu=%d vs uploaded=%d, possible double-count or display mismatch]\n", tgpu, uploaded);
                }
            } else {
                fprintf(stderr, "WARN: GPU upload failed for all tensors, using CPU\n");
            }
        }
    }
gpu_skip:;
#endif

    /* Log tensor type distribution */
    {
        int tcounts[512] = {0};
        for (int l = 0; l < m->config.n_layers; l++) {
            layer_weights_t *lw = &m->weights.layers[l];
            int types[] = {lw->type_attn_q, lw->type_attn_k, lw->type_attn_v,
                           lw->type_attn_output, lw->type_ffn_gate, lw->type_ffn_up, lw->type_ffn_down,
                           lw->type_ssm_out, lw->type_ssm_conv1d, lw->type_ssm_alpha, lw->type_ssm_beta,
                           lw->type_ssm_a, lw->type_ssm_dt, lw->type_attn_norm, lw->type_post_attn_norm};
            for (int j = 0; j < 15; j++) {
                if (types[j] >= 0 && types[j] < 512) tcounts[types[j]]++;
            }
        }
        if (m->weights.type_token_embd >= 0 && m->weights.type_token_embd < 512) tcounts[m->weights.type_token_embd]++;
        if (m->weights.type_output >= 0 && m->weights.type_output < 512) tcounts[m->weights.type_output]++;
        fprintf(stderr, "Tensor types:");
        for (int t = 0; t < 512; t++) {
            if (tcounts[t]) fprintf(stderr, " %s(%d)", gguf_type_name(t), tcounts[t]);
        }
        fprintf(stderr, "\n");
    }

    return 0;
}

/* Helper: repack a single Q4_0 tensor to Q4_0x8 if eligible.
 * Returns the allocated buffer or NULL. */
static void *try_repack_q4_0(model_t *m, const void *data, int nrows, int ncols, int buf_idx) {
    if (nrows % 8 != 0 || ncols % 32 != 0 || !data) return NULL;
    size_t size = gguf_type_row_size(GGUF_TYPE_Q4_0, ncols) * nrows;
    void *buf = malloc(size);
    if (!buf) return NULL;
    repack_q4_0_to_q4_0x8(data, buf, nrows, ncols);
    m->repack_buffers[buf_idx] = buf;
    m->repack_used[buf_idx] = 1;
    fprintf(stderr, "Repacked Q4_0 tensor (%dx%d) to Q4_0x8 for AVX2 [%zu bytes]\n",
            nrows, ncols, size);
    return buf;
}

/* Repack Q4_0 weight tensors to Q4_0x8 interleaved format for AVX2.
 * Allocates buffers only for eligible tensors (nrows%8==0, ncols%32==0). */
static void repack_model_weights_q4_0x8(model_t *m) {
    model_weights_t *w = &m->weights;
    model_config_t *c = &m->config;

    /* Token embedding: vocab_size x n_embd */
    try_repack_q4_0(m, w->token_embd, c->vocab_size, c->n_embd, 0);

    /* Output projection: n_embd x vocab_size (transpose: vocab_size x n_embd) */
    if (w->output && w->type_output == GGUF_TYPE_Q4_0) {
        try_repack_q4_0(m, w->output, c->vocab_size, c->n_embd, 1);
    }

    /* Per-layer weights */
    for (int l = 0; l < c->n_layers; l++) {
        layer_weights_t *lw = &w->layers[l];
        int idx = 2 + l * 9; /* base index for this layer */
        int kv_dim = c->n_kv_heads * c->head_dim;

        if (lw->type_attn_q == GGUF_TYPE_Q4_0)
            try_repack_q4_0(m, lw->attn_q, c->n_embd, c->n_embd, idx);
        if (lw->type_attn_k == GGUF_TYPE_Q4_0)
            try_repack_q4_0(m, lw->attn_k, kv_dim, c->n_embd, idx + 1);
        if (lw->type_attn_v == GGUF_TYPE_Q4_0)
            try_repack_q4_0(m, lw->attn_v, kv_dim, c->n_embd, idx + 2);
        if (lw->type_attn_output == GGUF_TYPE_Q4_0)
            try_repack_q4_0(m, lw->attn_output, c->n_embd, c->n_embd, idx + 3);
        if (lw->type_ffn_gate == GGUF_TYPE_Q4_0)
            try_repack_q4_0(m, lw->ffn_gate, c->n_ffn, c->n_embd, idx + 4);
        if (lw->type_ffn_down == GGUF_TYPE_Q4_0)
            try_repack_q4_0(m, lw->ffn_down, c->n_embd, c->n_ffn, idx + 5);
        if (lw->type_ffn_up == GGUF_TYPE_Q4_0)
            try_repack_q4_0(m, lw->ffn_up, c->n_ffn, c->n_embd, idx + 6);
    }
}


/* ---- Gemma-3n forward pass (specialized) ---- */
float *model_forward_gemma3n(model_t *m, int token, int pos);
float *model_forward_glm5(model_t *m, int token, int pos);
float *model_forward_deepseek2(model_t *m, int token, int pos);
float *model_forward_prefill_deepseek2(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt);
float *model_forward_prefill_glm5(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt);
float *model_forward_prefill_qwen4(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt);
/* ---- SenseNova-Loop forward pass (mHC 2-stream routing + looped blocks) ----
 * model_forward_sensenova is declared in model_internal.h along with the
 * shared mHC router-finish / merge primitives. */

/* ---- GPT-2 forward pass (specialized) ---- */
/* PICOLM_DBG_LAYER=<pos> / PICOLM_DBG_LAYER_N=<n>: dump the per-layer residual
 * stream for CPU and GPU in the SAME format, so the first layer where the two
 * diverge can be found by diffing the two logs. A bare "1" keeps the old
 * behaviour (pos<=4, first 3 layers). */
static int cpu_layer_dbg_pos = -2, cpu_layer_dbg_n = -2;
static void cpu_layer_dbg_init(void) {
    if (cpu_layer_dbg_pos != -2) return;
    const char *e = getenv("PICOLM_DBG_LAYER");
    cpu_layer_dbg_pos = e ? (e[0] == '1' && e[1] == 0 ? -1 : atoi(e)) : -1;
    const char *en = getenv("PICOLM_DBG_LAYER_N");
    cpu_layer_dbg_n = en ? atoi(en) : 3;
}

static float *model_forward_gpt2(model_t *m, int token, int pos) {
    /* model_forward_prefill() can call this directly (n_tokens == 1), so the
     * PICOLM_DBG_LAYER state set up in model_forward() may not have run. */
    cpu_layer_dbg_init();
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    /* Bounds check: pos must be within KV cache allocation */
    if (pos >= c->max_seq_len) {
        fprintf(stderr, "WARN: model_forward_gpt2 pos=%d >= max_seq_len=%d, returning last logits\n",
                pos, c->max_seq_len);
        return s->logits;
    }

    int dim = c->n_embd;
    int n_ffn = c->n_ffn;
    int n_heads = c->n_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = dim; /* GPT-2: no GQA, kv_dim = dim */
    int seq_len = c->max_seq_len;

    /* 1. Embedding lookup + positional embedding */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        const void *embd_row = (const uint8_t *)w->token_embd + (size_t)token * row_bytes;
        dequantize_row(embd_row, s->x, dim, w->type_token_embd);

        /* Add learned positional embedding */
        if (w->position_embd) {
            size_t pos_row_bytes = gguf_type_row_size(w->type_position_embd, dim);
            const void *pos_row = (const uint8_t *)w->position_embd + (size_t)pos * pos_row_bytes;
            float *pos_embd = s->xb; /* reuse xb as temp */
            dequantize_row(pos_row, pos_embd, dim, w->type_position_embd);
            vec_add(s->x, pos_embd, dim);
        }
    }

    /* DEBUG: dump input embedding for first decode token */
    if (getenv("PICOLM_DBG_LAYER")) {
        fprintf(stderr, "[LNDBG] CPU decode EMB pos=%d s->x[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                pos, s->x[0],s->x[1],s->x[2],s->x[3],s->x[4],s->x[5],s->x[6],s->x[7]);
    }

    /* 2. Transformer layers */
    int n_active_layers = c->n_layers;
    for (int slot = 0; slot < n_active_layers; slot++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            viz_push_row(l, pos, s->x, dim);
            BENCH_LAYER_END(l, 0);
            continue;
        }
#endif

        int ri = 2 + l * 9;

        /* ---- LayerNorm + Attention ---- */
        layernorm(s->xb, s->x, s->attn_norm_w[l], s->attn_norm_b[l], dim, c->rms_norm_eps);

        /* DEBUG: dump LayerNorm output for layer 0 */
        if (getenv("PICOLM_DBG_LAYER") && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU decode l=%d LN_out[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, s->xb[0],s->xb[1],s->xb[2],s->xb[3],s->xb[4],s->xb[5],s->xb[6],s->xb[7]);
        }

        /* Fused QKV projection: [dim, 3*dim] -> s->q [3*dim] */
        tensor_set_repacked(m->repack_used[ri] ? m->repack_buffers[ri] : NULL);
        matmul(s->q, s->xb, lw->attn_qkv, dim, 3 * dim, lw->type_attn_qkv);
        tensor_set_repacked(NULL);
        /* Add bias */
        if (lw->attn_qkv_bias) {
            const float *bias = (const float *)lw->attn_qkv_bias;
            for (int i = 0; i < 3 * dim; i++) s->q[i] += bias[i];
        }

        /* DEBUG: dump Q projection for layer 0 */
        if (getenv("PICOLM_DBG_LAYER") && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU decode l=%d Q[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, s->q[0],s->q[1],s->q[2],s->q[3],s->q[4],s->q[5],s->q[6],s->q[7]);
        }

        /* Split Q, K, V from fused output */
        float *q_ptr = s->q;           /* [dim] */
        float *k_ptr = s->q + dim;     /* [dim] */
        float *v_ptr = s->q + 2 * dim; /* [dim] */

        /* GPT-2 uses no RoPE (learned positional embeddings instead) */

        /* Store K in KV cache */
        {
            uint8_t *kcache_layer = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
            uint8_t *key_pos = kcache_layer + (size_t)pos * s->kv_row_size_k;
            if (s->kv_type_k == KV_CACHE_Q8_0) {
                quantize_row_q8_0(k_ptr, key_pos, kv_dim);
            } else if (s->kv_type_k == KV_CACHE_Q4_0) {
                quantize_row_q4_0(k_ptr, key_pos, kv_dim);
            } else if (s->kv_type_k == KV_CACHE_TQ3) {
                for (int h = 0; h < n_heads; h++) {
                    quantize_row_tq3(k_ptr + h * head_dim,
                        key_pos + h * s->kv_head_stride_k, head_dim);
                }
            } else if (s->kv_type_k == KV_CACHE_TQ4) {
                for (int h = 0; h < n_heads; h++) {
                    quantize_row_tq4(k_ptr + h * head_dim,
                        key_pos + h * s->kv_head_stride_k, head_dim);
                }
            } else {
                /* FP16 */
                uint16_t *kf = (uint16_t *)key_pos;
#ifdef PICOLM_FP16_HW
                { int d = 0;
                  for (; d + 3 < kv_dim; d += 4)
                      f32x4_to_fp16_hw(kf + d, vld1q_f32(k_ptr + d));
                  for (; d < kv_dim; d++) kf[d] = fp32_to_fp16(k_ptr[d]);
                }
#else
                for (int d = 0; d < kv_dim; d++) kf[d] = fp32_to_fp16(k_ptr[d]);
#endif
            }
        }

        /* Store V in KV cache */
        {
            uint8_t *vcache_layer = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;
            uint8_t *val_pos = vcache_layer + (size_t)pos * s->kv_row_size_v;
            if (s->kv_type_v == KV_CACHE_Q8_0) {
                quantize_row_q8_0(v_ptr, val_pos, kv_dim);
            } else if (s->kv_type_v == KV_CACHE_Q4_0) {
                quantize_row_q4_0(v_ptr, val_pos, kv_dim);
            } else if (s->kv_type_v == KV_CACHE_TQ3) {
                for (int h = 0; h < n_heads; h++) {
                    quantize_row_tq3(v_ptr + h * head_dim,
                        val_pos + h * s->kv_head_stride_v, head_dim);
                }
            } else if (s->kv_type_v == KV_CACHE_TQ4) {
                for (int h = 0; h < n_heads; h++) {
                    quantize_row_tq4(v_ptr + h * head_dim,
                        val_pos + h * s->kv_head_stride_v, head_dim);
                }
            } else {
                uint16_t *vf = (uint16_t *)val_pos;
#ifdef PICOLM_FP16_HW
                { int d = 0;
                  for (; d + 3 < kv_dim; d += 4)
                      f32x4_to_fp16_hw(vf + d, vld1q_f32(v_ptr + d));
                  for (; d < kv_dim; d++) vf[d] = fp32_to_fp16(v_ptr[d]);
                }
#else
                for (int d = 0; d < kv_dim; d++) vf[d] = fp32_to_fp16(v_ptr[d]);
#endif
            }
        }

        /* Rotate Q for TQ4 KV cache (WHT forward, block=32) */
        if (s->kv_type_k == KV_CACHE_TQ4) {
            for (int h = 0; h < n_heads; h++) {
                picolm_hadamard_transform(q_ptr + h * head_dim, head_dim, TQ4_BLOCK_SIZE);
            }
        }

        /* Attention */
        attn_group_ctx_t gctx;
        gctx.kv_mul = 1; gctx.head_dim = head_dim; gctx.pos = pos;
        gctx.kv_type_k = s->kv_type_k; gctx.kv_type_v = s->kv_type_v;
        gctx.kv_row_size_k = s->kv_row_size_k; gctx.kv_row_size_v = s->kv_row_size_v;
        gctx.kv_head_stride_k = s->kv_head_stride_k; gctx.kv_head_stride_v = s->kv_head_stride_v;
        gctx.kcache = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
        gctx.vcache = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;
        gctx.q = q_ptr; gctx.xb = s->xb;
        gctx.n_kv_heads = n_heads;
        gctx.kv_hadamard_k = 0; gctx.kv_hadamard_v = 0; gctx.kv_hadamard_size = 0;
        gctx.attn_scale = 1.0f / sqrtf((float)head_dim);
        gctx.n_swa = 0; /* GPT-2 has no SWA layers */
        tensor_parallel_for(n_heads, attention_group, &gctx);

        /* DEBUG: dump attention output for layer 0 */
        if (getenv("PICOLM_DBG_LAYER") && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU decode l=%d ATTN_out[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, s->xb[0],s->xb[1],s->xb[2],s->xb[3],s->xb[4],s->xb[5],s->xb[6],s->xb[7]);
        }

        /* Output projection */
        tensor_set_repacked(m->repack_used[ri+3] ? m->repack_buffers[ri+3] : NULL);
        matmul(s->xb2, s->xb, lw->attn_output, q_dim, dim, lw->type_attn_output);
        tensor_set_repacked(NULL);
        /* Add bias */
        if (lw->attn_output_bias) {
            const float *bias = (const float *)lw->attn_output_bias;
            for (int i = 0; i < dim; i++) s->xb2[i] += bias[i];
        }

        /* DEBUG: dump output projection for layer 0 */
        if (getenv("PICOLM_DBG_LAYER") && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU decode l=%d OUTPROJ[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, s->xb2[0],s->xb2[1],s->xb2[2],s->xb2[3],s->xb2[4],s->xb2[5],s->xb2[6],s->xb2[7]);
        }
        vec_add(s->x, s->xb2, dim);

        /* ---- FFN (standard GELU, no gate) ---- */
        layernorm(s->xb, s->x, s->post_attn_norm_w[l], s->post_attn_norm_b[l], dim, c->rms_norm_eps);

        /* DEBUG: dump FFN LayerNorm output for layer 0 */
        if (getenv("PICOLM_DBG_LAYER") && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU decode l=%d FFN_LN[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, s->xb[0],s->xb[1],s->xb[2],s->xb[3],s->xb[4],s->xb[5],s->xb[6],s->xb[7]);
        }

        /* FFN up: [dim, n_ffn] */
        tensor_set_repacked(m->repack_used[ri+6] ? m->repack_buffers[ri+6] : NULL);
        matmul(s->hb, s->xb, lw->ffn_up, dim, n_ffn, lw->type_ffn_up);
        tensor_set_repacked(NULL);
        /* Add bias */
        if (lw->ffn_up_bias) {
            const float *bias = (const float *)lw->ffn_up_bias;
            for (int i = 0; i < n_ffn; i++) s->hb[i] += bias[i];
        }

        /* DEBUG: dump FFN up output (pre-GELU) for layer 0 */
        if (getenv("PICOLM_DBG_LAYER") && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU decode l=%d FFN_up_pre_gelu[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, s->hb[0],s->hb[1],s->hb[2],s->hb[3],s->hb[4],s->hb[5],s->hb[6],s->hb[7]);
        }

        /* GELU activation -- use F32 formula for numerical accuracy (PICOLM_GELU_F32=1) */
        gelu(s->hb, n_ffn);

        /* FFN down: [n_ffn, dim] */
        tensor_set_repacked(m->repack_used[ri+5] ? m->repack_buffers[ri+5] : NULL);
        matmul(s->xb, s->hb, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
        tensor_set_repacked(NULL);
        if (getenv("PICOLM_DBG_LAYER") && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU decode l=%d FFN_down[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, s->xb[0],s->xb[1],s->xb[2],s->xb[3],s->xb[4],s->xb[5],s->xb[6],s->xb[7]);
        }
        /* Add bias */
        if (lw->ffn_down_bias) {
            const float *bias = (const float *)lw->ffn_down_bias;
            for (int i = 0; i < dim; i++) s->xb[i] += bias[i];
        }

        /* DEBUG: dump FFN output for layer 0 */
        if (getenv("PICOLM_DBG_LAYER") && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU decode l=%d FFN_out[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, s->xb[0],s->xb[1],s->xb[2],s->xb[3],s->xb[4],s->xb[5],s->xb[6],s->xb[7]);
        }
        vec_add(s->x, s->xb, dim);

        /* Per-layer residual dump in the same [LNDBG] CPU l=N pos=P x={...}
         * format as the generic path and the GPU, so GPT-2 prefill can be
         * diffed layer by layer against its GPU counterpart. */
        if (cpu_layer_dbg_pos >= 0 && pos == cpu_layer_dbg_pos && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU l=%d pos=%d x={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, pos, s->x[0],s->x[1],s->x[2],s->x[3],s->x[4],s->x[5],s->x[6],s->x[7]);
        }

#ifdef PICOLM_VIZ
        viz_push_row(l, pos, s->x, dim);
#endif
        BENCH_LAYER_END(l, 0);

        /* DEBUG: dump first 8 values after each layer for first decode token */
        if (getenv("PICOLM_DBG_LAYER") && pos == 3 && l < 3) {
            fprintf(stderr, "[LNDBG] CPU decode l=%d pos=%d s->x[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, pos, s->x[0],s->x[1],s->x[2],s->x[3],s->x[4],s->x[5],s->x[6],s->x[7]);
        }
    }

    /* 3. Final LayerNorm */
    layernorm(s->x, s->x, s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);

    /* 4. Output projection -> logits (tied embeddings) */
    tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
    matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    tensor_set_repacked(NULL);

    if (getenv("PICOLM_DBG_LOGITS")) {
        int top_idx[20] = {0};
        float top_val[20] = {0};
        for (int j = 0; j < 20; j++) top_val[j] = -1e30f;
        for (int i = 0; i < c->vocab_size; i++) {
            for (int j = 0; j < 20; j++) {
                if (s->logits[i] > top_val[j]) {
                    for (int k = 19; k > j; k--) {
                        top_val[k] = top_val[k-1];
                        top_idx[k] = top_idx[k-1];
                    }
                    top_val[j] = s->logits[i];
                    top_idx[j] = i;
                    break;
                }
            }
        }
        if (pos <= 20) {
            fprintf(stderr, "[CPU DECODE LOGITS token=%d pos=%d] top10: ", token, pos);
            for (int j = 0; j < 10; j++) fprintf(stderr, "%d(%f) ", top_idx[j], top_val[j]);
            fprintf(stderr, "\n");
        }
    }

    return s->logits;
}

/* ---- GPTNeoX (Krake v2) forward pass ----
 * Similar to GPT-2 but:
 * - Has RoPE (partial rotary, rope_dim < head_dim) instead of learned pos embd
 * - Uses parallel residual (both attn and FFN from same input)
 * - No positional embedding tensor
 * - Same: LayerNorm+bias, fused QKV, GELU, no gate, biases everywhere
 */
static float *model_forward_gptneox(model_t *m, int token, int pos) {
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    /* Bounds check */
    if (pos >= c->max_seq_len) {
        fprintf(stderr, "WARN: model_forward_gptneox pos=%d >= max_seq_len=%d, returning last logits\n",
                pos, c->max_seq_len);
        return s->logits;
    }

    int dim = c->n_embd;
    int n_ffn = c->n_ffn;
    int n_heads = c->n_heads;
    int n_kv_heads = c->n_kv_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int kv_mul = n_heads / n_kv_heads;
    int seq_len = c->max_seq_len;
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : head_dim;
    int half_dim = rope_dim / 2;

    const float *cos_pos = s->rope_cos + (size_t)pos * half_dim;
    const float *sin_pos = s->rope_sin + (size_t)pos * half_dim;

    /* 1. Embedding lookup (NO positional embedding) */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        const void *embd_row = (const uint8_t *)w->token_embd + (size_t)token * row_bytes;
        dequantize_row(embd_row, s->x, dim, w->type_token_embd);
    }

    /* 2. Transformer layers */
    int n_active_layers = c->n_layers;
    for (int slot = 0; slot < n_active_layers; slot++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            BENCH_LAYER_END(l, 0);
            continue;
        }
#endif

        int ri = 2 + l * 9;

        /* ---- Parallel residual: both branches from same LayerNorm'd input ---- */

        /* Attention branch: LayerNorm */
        layernorm(s->xb, s->x, s->attn_norm_w[l], s->attn_norm_b[l], dim, c->rms_norm_eps);

        /* Fused QKV projection: [dim, 3*dim] -> s->q [3*dim] */
        tensor_set_repacked(m->repack_used[ri] ? m->repack_buffers[ri] : NULL);
        matmul(s->q, s->xb, lw->attn_qkv, dim, 3 * dim, lw->type_attn_qkv);
        tensor_set_repacked(NULL);
        /* Add bias */
        if (lw->attn_qkv_bias) {
            const float *bias = (const float *)lw->attn_qkv_bias;
            for (int i = 0; i < 3 * dim; i++) s->q[i] += bias[i];
        }

        /* Split Q, K, V from fused output */
        float *q_ptr = s->q;           /* [dim] */
        float *k_ptr = s->q + dim;     /* [dim] */
        float *v_ptr = s->q + 2 * dim; /* [dim] */

        /* Apply RoPE (partial rotary: only first rope_dim of each head) */
        rope(q_ptr, k_ptr, head_dim, n_heads, n_kv_heads, cos_pos, sin_pos, c->rope_type, half_dim);

        /* Store K in KV cache */
        {
            uint8_t *kcache_layer = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
            uint8_t *key_pos = kcache_layer + (size_t)pos * s->kv_row_size_k;
            if (s->kv_type_k == KV_CACHE_Q8_0) {
                quantize_row_q8_0(k_ptr, key_pos, kv_dim);
            } else if (s->kv_type_k == KV_CACHE_Q4_0) {
                quantize_row_q4_0(k_ptr, key_pos, kv_dim);
            } else if (s->kv_type_k == KV_CACHE_TQ3) {
                for (int h = 0; h < n_kv_heads; h++) {
                    quantize_row_tq3(k_ptr + h * head_dim,
                        key_pos + h * s->kv_head_stride_k, head_dim);
                }
            } else if (s->kv_type_k == KV_CACHE_TQ4) {
                for (int h = 0; h < n_kv_heads; h++) {
                    quantize_row_tq4(k_ptr + h * head_dim,
                        key_pos + h * s->kv_head_stride_k, head_dim);
                }
            } else {
                uint16_t *kf = (uint16_t *)key_pos;
#ifdef PICOLM_FP16_HW
                { int d = 0;
                  for (; d + 3 < kv_dim; d += 4)
                      f32x4_to_fp16_hw(kf + d, vld1q_f32(k_ptr + d));
                  for (; d < kv_dim; d++) kf[d] = fp32_to_fp16(k_ptr[d]);
                }
#else
                for (int d = 0; d < kv_dim; d++) kf[d] = fp32_to_fp16(k_ptr[d]);
#endif
            }
        }

        /* Store V in KV cache */
        {
            uint8_t *vcache_layer = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;
            uint8_t *val_pos = vcache_layer + (size_t)pos * s->kv_row_size_v;
            if (s->kv_type_v == KV_CACHE_Q8_0) {
                quantize_row_q8_0(v_ptr, val_pos, kv_dim);
            } else if (s->kv_type_v == KV_CACHE_Q4_0) {
                quantize_row_q4_0(v_ptr, val_pos, kv_dim);
            } else if (s->kv_type_v == KV_CACHE_TQ3) {
                for (int h = 0; h < n_kv_heads; h++) {
                    quantize_row_tq3(v_ptr + h * head_dim,
                        val_pos + h * s->kv_head_stride_v, head_dim);
                }
            } else if (s->kv_type_v == KV_CACHE_TQ4) {
                for (int h = 0; h < n_kv_heads; h++) {
                    quantize_row_tq4(v_ptr + h * head_dim,
                        val_pos + h * s->kv_head_stride_v, head_dim);
                }
            } else {
                uint16_t *vf = (uint16_t *)val_pos;
#ifdef PICOLM_FP16_HW
                { int d = 0;
                  for (; d + 3 < kv_dim; d += 4)
                      f32x4_to_fp16_hw(vf + d, vld1q_f32(v_ptr + d));
                  for (; d < kv_dim; d++) vf[d] = fp32_to_fp16(v_ptr[d]);
                }
#else
                for (int d = 0; d < kv_dim; d++) vf[d] = fp32_to_fp16(v_ptr[d]);
#endif
            }
        }

        /* Rotate Q for TQ4 KV cache */
        if (s->kv_type_k == KV_CACHE_TQ4) {
            for (int h = 0; h < n_heads; h++) {
                picolm_hadamard_transform(q_ptr + h * head_dim, head_dim, TQ4_BLOCK_SIZE);
            }
        }

        /* Attention */
        attn_group_ctx_t gctx;
        gctx.kv_mul = kv_mul; gctx.head_dim = head_dim; gctx.pos = pos;
        gctx.kv_type_k = s->kv_type_k; gctx.kv_type_v = s->kv_type_v;
        gctx.kv_row_size_k = s->kv_row_size_k; gctx.kv_row_size_v = s->kv_row_size_v;
        gctx.kv_head_stride_k = s->kv_head_stride_k; gctx.kv_head_stride_v = s->kv_head_stride_v;
        gctx.kcache = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
        gctx.vcache = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;
        gctx.q = q_ptr; gctx.xb = s->xb;
        gctx.n_kv_heads = n_kv_heads;
        gctx.kv_hadamard_k = 0; gctx.kv_hadamard_v = 0; gctx.kv_hadamard_size = 0;
        gctx.attn_scale = 1.0f / sqrtf((float)head_dim);
        gctx.n_swa = 0;
        tensor_parallel_for(n_heads, attention_group, &gctx);

        /* Output projection */
        tensor_set_repacked(m->repack_used[ri+3] ? m->repack_buffers[ri+3] : NULL);
        matmul(s->xb2, s->xb, lw->attn_output, q_dim, dim, lw->type_attn_output);
        tensor_set_repacked(NULL);
        if (lw->attn_output_bias) {
            const float *bias = (const float *)lw->attn_output_bias;
            for (int i = 0; i < dim; i++) s->xb2[i] += bias[i];
        }

        /* FFN branch (in parallel): LayerNorm on original x */
        layernorm(s->xb, s->x, s->post_attn_norm_w[l], s->post_attn_norm_b[l], dim, c->rms_norm_eps);

        /* FFN up: [dim, n_ffn] */
        tensor_set_repacked(m->repack_used[ri+6] ? m->repack_buffers[ri+6] : NULL);
        matmul(s->hb, s->xb, lw->ffn_up, dim, n_ffn, lw->type_ffn_up);
        tensor_set_repacked(NULL);
        if (lw->ffn_up_bias) {
            const float *bias = (const float *)lw->ffn_up_bias;
            for (int i = 0; i < n_ffn; i++) s->hb[i] += bias[i];
        }

        /* GELU activation */
        gelu(s->hb, n_ffn);

        /* FFN down: [n_ffn, dim] */
        tensor_set_repacked(m->repack_used[ri+5] ? m->repack_buffers[ri+5] : NULL);
        matmul(s->xb, s->hb, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
        tensor_set_repacked(NULL);
        if (lw->ffn_down_bias) {
            const float *bias = (const float *)lw->ffn_down_bias;
            for (int i = 0; i < dim; i++) s->xb[i] += bias[i];
        }

        /* Parallel residual: x += attn_out + ffn_out */
        for (int i = 0; i < dim; i++) {
            s->x[i] = s->x[i] + s->xb2[i] + s->xb[i];
        }

        /* Same per-layer residual dump the generic path emits, so the GPT-2
         * (and Spark) forward can be diffed layer by layer against the GPU. */
        if (cpu_layer_dbg_pos >= 0 && pos == cpu_layer_dbg_pos && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU l=%d pos=%d x={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, pos, s->x[0],s->x[1],s->x[2],s->x[3],s->x[4],s->x[5],s->x[6],s->x[7]);
        }

#ifdef PICOLM_VIZ
        viz_push_row(l, pos, s->x, dim);
#endif
        BENCH_LAYER_END(l, 0);
    }

    /* 3. Final LayerNorm */
    layernorm(s->x, s->x, s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);

    /* 4. Output projection -> logits */
    tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
    matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    tensor_set_repacked(NULL);

    return s->logits;
}

/* ---- Spark-X2.5 forward pass (specialized) ----
 * Architecture: fused QKV, head-wise sigmoid attention gate, GeGLU FFN,
 * SWA with per-layer RoPE dimension (rope_dim vs rope_dim_swa).
 * Reference: llama.cpp spark2-5.cpp.
 *
 * Forward per layer:
 *   cur = RMSNorm(cur, attn_norm)
 *   qkv = W_qkv * cur  (fused Q+K+V)
 *   split qkv -> Q, K, V
 *   Q = RoPE(Q, pos, n_rot_i)
 *   K = RoPE(K, pos, n_rot_i)
 *   store K, V in KV cache
 *   attn_out = attention(Q, K_cache, V_cache, scale, n_swa)
 *   gate_raw = W_gate * cur  (cur = post-RMSNorm input, [n_embd] -> [n_head])
 *   gate = sigmoid(gate_raw)
 *   attn_out = attn_out * gate  (broadcast: [head_dim, n_heads] * [1, n_heads])
 *   cur = W_o * attn_out + cur_in  (residual)
 *   ffn_in = cur
 *   cur = RMSNorm(cur, ffn_norm)
 *   gate_out = W_gate_ffn * cur
 *   up_out = W_up * cur
 *   cur = W_down * (GELU(gate_out) * up_out)
 *   cur = cur + ffn_in  (residual) */
static float *model_forward_spark25(model_t *m, int token, int pos) {
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    /* Bounds check */
    if (pos >= c->max_seq_len) {
        fprintf(stderr, "WARN: model_forward_spark25 pos=%d >= max_seq_len=%d, returning last logits\n",
                pos, c->max_seq_len);
        return s->logits;
    }

    int dim = c->n_embd;
    int n_ffn = c->n_ffn;
    int n_heads = c->n_heads;
    int n_kv_heads = c->n_kv_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int kv_mul = n_heads / n_kv_heads;
    int seq_len = c->max_seq_len;

    /* 1. Embedding lookup */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        const void *embd_row = (const uint8_t *)w->token_embd + (size_t)token * row_bytes;
        dequantize_row(embd_row, s->x, dim, w->type_token_embd);
    }

    /* 2. Transformer layers */
    int n_active_layers = c->n_layers;
    for (int slot = 0; slot < n_active_layers; slot++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            BENCH_LAYER_END(l, 0);
            continue;
        }
#endif

        int ri = 2 + l * 9;

        /* ---- Attention block ---- */

        /* RMSNorm */
        rmsnorm(s->xb, s->x, s->attn_norm_w[l], dim, c->rms_norm_eps);

        /* Save RMSNorm output for head-wise gate (attn_inp = post-RMSNorm per llama.cpp spark2-5.cpp:81) */
        if (getenv("PICOLM_DBG_SPARK") && l == 0 && pos == 0) {
            fprintf(stderr, "[SPARK_DBG] after rmsnorm: xb[0:4]=[%.4f %.4f %.4f %.4f], x[0:4]=[%.4f %.4f %.4f %.4f]\n",
                    s->xb[0], s->xb[1], s->xb[2], s->xb[3],
                    s->x[0], s->x[1], s->x[2], s->x[3]);
        }
        memcpy(s->xb2, s->xb, dim * sizeof(float));
        if (getenv("PICOLM_DBG_SPARK") && l == 0 && pos == 0) {
            fprintf(stderr, "[SPARK_DBG] after memcpy: xb2[0:4]=[%.4f %.4f %.4f %.4f]\n",
                    s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3]);
        }

        /* Fused QKV projection: [dim, q_dim + kv_dim + kv_dim] */
        int qkv_dim = q_dim + kv_dim + kv_dim;
        if (getenv("PICOLM_DBG_SPARK") && l == 0 && pos == 0) {
            fprintf(stderr, "[SPARK_DBG] before qkv matmul: xb2[0:4]=[%.4f %.4f %.4f %.4f] xb=%p xb2=%p q=%p\n",
                    s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3], (void*)s->xb, (void*)s->xb2, (void*)s->q);
        }
        tensor_set_repacked(m->repack_used[ri] ? m->repack_buffers[ri] : NULL);
        matmul(s->q, s->xb, lw->attn_qkv, dim, qkv_dim, lw->type_attn_qkv);
        tensor_set_repacked(NULL);
        if (getenv("PICOLM_DBG_SPARK") && l == 0 && pos == 0) {
            fprintf(stderr, "[SPARK_DBG] after qkv matmul: xb2[0:4]=[%.4f %.4f %.4f %.4f]\n",
                    s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3]);
        }

        /* Split Q, K, V from fused output */
        float *q_ptr = s->q;            /* [q_dim] */
        float *k_ptr = s->q + q_dim;    /* [kv_dim] */
        float *v_ptr = s->q + q_dim + kv_dim; /* [kv_dim] */

        /* Per-layer RoPE: SWA layers use rope_dim_swa, full layers use rope_dim */
        int is_swa = c->n_swa_layer[l] > 0;
        int rope_half_i = is_swa ? (c->rope_dim_swa > 0 ? c->rope_dim_swa : c->rope_dim) / 2
                                 : ((c->rope_dim > 0) ? c->rope_dim : head_dim) / 2;
        const float *cos_pos_i = is_swa ? s->rope_cos_swa : s->rope_cos;
        const float *sin_pos_i = is_swa ? s->rope_sin_swa : s->rope_sin;
        cos_pos_i += (size_t)pos * rope_half_i;
        sin_pos_i += (size_t)pos * rope_half_i;

        /* Apply RoPE */
        rope(q_ptr, k_ptr, head_dim, n_heads, n_kv_heads, cos_pos_i, sin_pos_i, c->rope_type, rope_half_i);

        /* Store K in KV cache */
        {
            uint8_t *kcache_layer = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
            uint8_t *key_pos = kcache_layer + (size_t)pos * s->kv_row_size_k;
            if (s->kv_type_k == KV_CACHE_Q8_0) {
                quantize_row_q8_0(k_ptr, key_pos, kv_dim);
            } else if (s->kv_type_k == KV_CACHE_Q4_0) {
                quantize_row_q4_0(k_ptr, key_pos, kv_dim);
            } else {
                uint16_t *kf = (uint16_t *)key_pos;
                for (int d = 0; d < kv_dim; d++) kf[d] = fp32_to_fp16(k_ptr[d]);
            }
        }

        /* Store V in KV cache */
        {
            uint8_t *vcache_layer = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;
            uint8_t *val_pos = vcache_layer + (size_t)pos * s->kv_row_size_v;
            if (s->kv_type_v == KV_CACHE_Q8_0) {
                quantize_row_q8_0(v_ptr, val_pos, kv_dim);
            } else if (s->kv_type_v == KV_CACHE_Q4_0) {
                quantize_row_q4_0(v_ptr, val_pos, kv_dim);
            } else {
                uint16_t *vf = (uint16_t *)val_pos;
                for (int d = 0; d < kv_dim; d++) vf[d] = fp32_to_fp16(v_ptr[d]);
            }
        }

        /* Attention */
        attn_group_ctx_t gctx;
        gctx.kv_mul = kv_mul; gctx.head_dim = head_dim; gctx.pos = pos;
        gctx.kv_type_k = s->kv_type_k; gctx.kv_type_v = s->kv_type_v;
        gctx.kv_row_size_k = s->kv_row_size_k; gctx.kv_row_size_v = s->kv_row_size_v;
        gctx.kv_head_stride_k = s->kv_head_stride_k; gctx.kv_head_stride_v = s->kv_head_stride_v;
        gctx.kcache = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
        gctx.vcache = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;
        gctx.q = q_ptr; gctx.xb = s->xb;
        gctx.n_kv_heads = n_kv_heads;
        gctx.kv_hadamard_k = 0; gctx.kv_hadamard_v = 0; gctx.kv_hadamard_size = 0;
        gctx.attn_scale = 1.0f / sqrtf((float)head_dim);
        gctx.n_swa = c->n_swa_layer[l];
        tensor_parallel_for(n_kv_heads, attention_group, &gctx);
        if (getenv("PICOLM_DBG_SPARK") && l == 0 && pos == 0) {
            fprintf(stderr, "[SPARK_DBG] after attention: xb[0:4]=[%.4f %.4f %.4f %.4f] xb2[0:4]=[%.4f %.4f %.4f %.4f]\n",
                    s->xb[0], s->xb[1], s->xb[2], s->xb[3],
                    s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3]);
        }

        /* ---- Head-wise sigmoid gate ----
         * gate_raw = W_gate * attn_inp, where attn_inp = post-RMSNorm (saved in s->xb2).
         * Per llama.cpp spark2-5.cpp line 81: attn_inp = cur (the RMSNorm output). */
        if (getenv("PICOLM_DBG_SPARK") && l == 0 && pos == 0) {
            fprintf(stderr, "[SPARK_DBG] l=%d attn_gate=%p type_attn_gate=%d dim=%d n_heads=%d xb2[0:4]=[%.4f %.4f %.4f %.4f]\n",
                    l, (const void*)lw->attn_gate, lw->type_attn_gate, dim, n_heads,
                    s->xb2[0], s->xb2[1], s->xb2[2], s->xb2[3]);
        }
        matmul(s->spark_gate, s->xb2, lw->attn_gate, dim, n_heads, lw->type_attn_gate);
        /* Sigmoid */
        for (int h = 0; h < n_heads; h++) {
            s->spark_gate[h] = 1.0f / (1.0f + expf(-s->spark_gate[h]));
        }

        /* Debug: dump gate values at first layer, first pos */
        if (getenv("PICOLM_DBG_SPARK") && l == 0 && pos <= 2) {
            fprintf(stderr, "[SPARK_DBG] l=%d pos=%d gate_raw=[", l, pos);
            for (int h = 0; h < n_heads; h++) fprintf(stderr, "%.4f ", s->spark_gate[h]);
            fprintf(stderr, "] attn_out[0:4]=[%.4f %.4f %.4f %.4f] x[0:4]=[%.4f %.4f %.4f %.4f]\n",
                    s->xb[0], s->xb[1], s->xb[2], s->xb[3],
                    s->x[0], s->x[1], s->x[2], s->x[3]);
        }

        /* Broadcast multiply: attn_output [head_dim, n_heads] *= gate [1, n_heads] */
        for (int h = 0; h < n_heads; h++) {
            float g = s->spark_gate[h];
            float *attn_h = s->xb + h * head_dim;
            for (int d = 0; d < head_dim; d++) {
                attn_h[d] *= g;
            }
        }

        /* Output projection */
        tensor_set_repacked(m->repack_used[ri+3] ? m->repack_buffers[ri+3] : NULL);
        matmul(s->xb2, s->xb, lw->attn_output, q_dim, dim, lw->type_attn_output);
        tensor_set_repacked(NULL);

        /* Residual: x += attn_out */
        vec_add(s->x, s->xb2, dim);

        /* ---- FFN block (GeGLU) ---- */
        /* ffn_in = cur (post-attention residual) */
        /* RMSNorm */
        rmsnorm(s->xb, s->x, s->post_attn_norm_w[l], dim, c->rms_norm_eps);

        /* Gate and Up projections */
        tensor_set_repacked(m->repack_used[ri+4] ? m->repack_buffers[ri+4] : NULL);
        matmul(s->hb, s->xb, lw->ffn_gate, dim, n_ffn, lw->type_ffn_gate);
        tensor_set_repacked(NULL);

        tensor_set_repacked(m->repack_used[ri+6] ? m->repack_buffers[ri+6] : NULL);
        matmul(s->hb2, s->xb, lw->ffn_up, dim, n_ffn, lw->type_ffn_up);
        tensor_set_repacked(NULL);

        /* GELU(gate) * up */
        gelu(s->hb, n_ffn);
        elemwise_mul(s->hb, s->hb, s->hb2, n_ffn);

        /* Down projection */
        tensor_set_repacked(m->repack_used[ri+5] ? m->repack_buffers[ri+5] : NULL);
        matmul(s->xb, s->hb, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
        tensor_set_repacked(NULL);

        /* Residual: x += ffn_out */
        vec_add(s->x, s->xb, dim);

#ifdef PICOLM_VIZ
        viz_push_row(l, pos, s->x, dim);
#endif
        BENCH_LAYER_END(l, 0);
    }

    /* 3. Final RMSNorm */
    rmsnorm(s->x, s->x, s->output_norm_w, dim, c->rms_norm_eps);

    /* 4. Output projection -> logits */
    tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
    matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    tensor_set_repacked(NULL);

    return s->logits;
}

/* ---- GPT-2 forward pass (specialized) ---- */
static float *model_forward_gpt2(model_t *m, int token, int pos);
static float *model_forward_prefill_gpt2(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt);
static float *model_forward_gptneox(model_t *m, int token, int pos);
static float *model_forward_prefill_gptneox(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt);
static float *model_forward_spark25(model_t *m, int token, int pos);
static float *model_forward_prefill_spark25(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt);

/* Run layers [l_lo, l_hi) only, optionally skipping the embedding lookup and
 * the final norm+projection. This is the entry point the GPU hybrid path uses
 * to hand the tail of the model to the CPU with the residual already in s->x.
 * model_forward() is the full-model wrapper around it. */
float *model_forward_range(model_t *m, int token, int pos, int l_lo, int l_hi,
                           int do_embed, int do_output) {
    cpu_layer_dbg_init();
    /* Bounds check: pos must be within KV cache allocation */
    if (pos >= m->config.max_seq_len) {
        fprintf(stderr, "WARN: model_forward pos=%d >= max_seq_len=%d, returning last logits\n",
                pos, m->config.max_seq_len);
        return m->state.logits;
    }
    /* The host KV mirror is lazy: this is the CPU attention path, so make sure
     * it exists before any layer writes s->key_cache / s->val_cache. */
    if (!kv_mirror_ensure(m)) return NULL;
    /* Hieronymus-2.4M: looped Windows-3.1 transformer (safetensors) */
    if (m->config.is_hieronymus) {
        return model_forward_hieronymus(m, token, pos);
    }
    /* Daughter (EIM1): char-level poetry transformer, full-window recompute
     * (no KV cache; the sliding window lives in the daughter state). */
    if (m->config.is_daughter) {
        return model_forward_daughter(m, token, pos);
    }
    /* Gemma-3n has a fundamentally different architecture */
    if (m->config.is_gemma3n) {
        return model_forward_gemma3n(m, token, pos);
    }
    if (m->config.is_gemma4) return gemma4_forward(m, token, pos);
    /* Falcon-H1: hybrid attn + Mamba2 (every layer) */
    if (m->config.is_falcon_h1) {
        return model_forward_falconh1(m, token, pos);
    }
    /* Muse Glimmer 1.5: dense SwiGLU + SWA/GQA + QK-norm + attention gate */
    if (m->config.is_muse_glimmer) {
        return model_forward_muse_glimmer(m, token, pos);
    }
    /* GLM-5.3-Flash: mHC + KDA/MLA hybrid */
    if (m->config.is_glm5) {
        return model_forward_glm5(m, token, pos);
    }
    /* DeepSeek V3: MLA (absorbed, partial RoPE) + MoE */
    if (m->config.is_deepseek2) {
        return model_forward_deepseek2(m, token, pos);
    }
    /* SenseNova-Loop: mHC 2-stream routing + looped weight-reuse blocks */
    if (m->config.is_sensenova_loop) {
        return model_forward_sensenova(m, token, pos);
    }
    /* Qwen4: hyper-connections + QSA sparse attention + PLE (CPU only) */
    if (m->config.is_qwen4) {
        return model_forward_qwen4(m, token, pos);
    }
    /* Amazon Ergo: 64-layer MoE, fused QKV, Q/K RMSNorm, ReLU^2, ERGO_MIX */
    if (m->config.is_ergo) {
        extern float *model_forward_ergo(model_t *, int, int);
        return model_forward_ergo(m, token, pos);
    }
    /* DeepSeek V4.1-Flash: plain MQA KV, low-rank Q, mHC 4-stream, MoE */
    if (m->config.is_deepseek41) {
        return model_forward_dsv41(m, token, pos, &m->state, m->state.logits);
    }
    /* Spark-X2.5: fused QKV, head-wise sigmoid gate, GeGLU FFN, SWA */
    if (m->config.is_spark25) {
        return model_forward_spark25(m, token, pos);
    }
    /* GPT-2 has a fundamentally different architecture (LayerNorm, fused QKV, learned pos embd) */
    if (m->config.is_gpt2) {
        return model_forward_gpt2(m, token, pos);
    }
    /* GPTNeoX (Krake v2): LayerNorm+bias, fused QKV, partial RoPE, parallel residual, GELU, no gate */
    if (m->config.is_gptneox) {
        return model_forward_gptneox(m, token, pos);
    }
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    int dim    = c->n_embd;
    int n_ffn  = c->n_ffn;
    int n_heads = c->n_heads;
    int n_kv_heads = c->n_kv_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    /* Qwen3.5 full attention uses Q+gate joint projection: 2x q_dim */
#ifdef PICOLM_GPU
    int gpu_ok = m->gpu.active;
    int gpu_dev = m->gpu.device;
    /* A PARTIAL layer range is the CPU half of the PICOLM_NGL hybrid split.
     * The GPU owns the KV cache of layers [0, n_gpu_layers) only: the device
     * cache is sized gpu_kv_layers and indexed from 0, and the weight handles
     * of every later layer are NULL. With gpu_ok left at 1 this tail would
     * (a) store K/V into the DEVICE cache at its model-wide ordinal, i.e. past
     * the end of that allocation (heap/VRAM corruption), and (b) run GPU
     * attention over those out-of-range rows -- harmless-looking on the first
     * token, garbage from the second one on. The batched
     * model_forward_prefill_range() already clears the flag for the same
     * reason; the single-token path must too. */
    if (l_lo > 0 || l_hi < m->config.n_layers - m->config.n_mtp_layers ||
        m->gpu.stream_active)
        gpu_ok = 0;
#endif
    int q_full_dim = c->has_ssm ? (n_heads * head_dim * 2) : q_dim;
    int kv_dim = n_kv_heads * head_dim;
    int kv_mul = n_heads / n_kv_heads;
    int seq_len = c->max_seq_len;
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : head_dim;
    int half_dim = rope_dim / 2;

    /* RoPE table pointers for this position */
    const float *cos_pos = s->rope_cos + (size_t)pos * half_dim;
    const float *sin_pos = s->rope_sin + (size_t)pos * half_dim;

    /* 1. Embedding lookup. Skipped when the caller already has a residual in
     * s->x (the GPU hybrid path hands it over that way). */
    if (do_embed) {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        if (w->type_token_embd == GGUF_TYPE_Q4_0_8_8) {
            int nb = dim / 32;
            size_t group_bytes = (size_t)nb * sizeof(block_q4_0x8);
            int group = token / 8;
            int r = token % 8;
            const block_q4_0x8 *blocks = (const block_q4_0x8 *)((const uint8_t *)w->token_embd + (size_t)group * group_bytes);

            for (int i = 0; i < nb; i++) {
                float d = fp16_to_fp32(blocks[i].d[r]);
                for (int j = 0; j < 8; j++) {
                    uint8_t byte = blocks[i].qs[r * 8 + j];
                    int v0 = (int8_t)(byte << 4);
                    int v1 = (int8_t)(byte & 0xF0);
                    s->x[i * 32 + j * 2]     = d * (float)(v0 >> 4);
                    s->x[i * 32 + j * 2 + 1] = d * (float)(v1 >> 4);
                }
                for (int j = 0; j < 8; j++) {
                    uint8_t byte = blocks[i].qs[64 + r * 8 + j];
                    int v0 = (int8_t)(byte << 4);
                    int v1 = (int8_t)(byte & 0xF0);
                    s->x[i * 32 + 16 + j * 2]     = d * (float)(v0 >> 4);
                    s->x[i * 32 + 16 + j * 2 + 1] = d * (float)(v1 >> 4);
                }
            }
        } else if (w->type_token_embd == GGUF_TYPE_Q4_0_4_4) {
            /* Q4_0_4_4: 4 rows interleaved in block_q4_0x4 structs.
             * qs[k*16 + r*4 + j] = row_r.qs[k*4 + j] ^ 0x88
             * Each block_q4_0x4 covers 4 rows x 32 columns. */
            int nb = dim / 32;
            size_t group_bytes = (size_t)nb * sizeof(block_q4_0x4);
            int group = token / 4;
            int r = token % 4;
            const block_q4_0x4 *blocks = (const block_q4_0x4 *)((const uint8_t *)w->token_embd + (size_t)group * group_bytes);

            for (int i = 0; i < nb; i++) {
                float d = fp16_to_fp32_lookup(blocks[i].d[r]);
                for (int k = 0; k < 4; k++) {
                    for (int j = 0; j < 4; j++) {
                        uint8_t byte = blocks[i].qs[k * 16 + r * 4 + j];
                        int v0 = (int8_t)(byte << 4) >> 4;
                        int v1 = (int8_t)(byte & 0xF0) >> 4;
                        s->x[i * 32 + k * 8 + j * 2]     = d * (float)v0;
                        s->x[i * 32 + k * 8 + j * 2 + 1] = d * (float)v1;
                    }
                }
            }
        } else if (w->type_token_embd == GGUF_TYPE_Q4_0_4_8) {
            /* Q4_0_4_8: 4 rows interleaved in block_q4_0x4, blocklen=8.
             * qs[k*32 + r*8 + j] = row_r.qs[k*8 + j] ^ 0x88
             * Each block_q4_0x4 covers 4 rows x 32 columns, 2 groups of 8 bytes per row. */
            int nb = dim / 32;
            size_t group_bytes = (size_t)nb * sizeof(block_q4_0x4);
            int group = token / 4;
            int r = token % 4;
            const block_q4_0x4 *blocks = (const block_q4_0x4 *)((const uint8_t *)w->token_embd + (size_t)group * group_bytes);

            for (int i = 0; i < nb; i++) {
                float d = fp16_to_fp32_lookup(blocks[i].d[r]);
                for (int k = 0; k < 2; k++) {
                    for (int j = 0; j < 8; j++) {
                        uint8_t byte = blocks[i].qs[k * 32 + r * 8 + j];
                        int v0 = (int8_t)(byte << 4) >> 4;
                        int v1 = (int8_t)(byte & 0xF0) >> 4;
                        s->x[i * 32 + k * 16 + j * 2]     = d * (float)v0;
                        s->x[i * 32 + k * 16 + j * 2 + 1] = d * (float)v1;
                    }
                }
            }
        } else {
            const void *embd_row = (const uint8_t *)w->token_embd + (size_t)token * row_bytes;
            dequantize_row(embd_row, s->x, dim, w->type_token_embd);
        }
    }
    /* Granite 4.x: scale the embedding output (default 1.0 = no-op) */
    if (do_embed && c->embd_scale != 1.0f) {
        for (int i = 0; i < dim; i++) s->x[i] *= c->embd_scale;
    }

    /* DEBUG: dump input embedding */
    if (getenv("PICOLM_DBG_LAYER")) {
        fprintf(stderr, "[LNDBG] LLM decode EMB pos=%d s->x[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                pos, s->x[0],s->x[1],s->x[2],s->x[3],s->x[4],s->x[5],s->x[6],s->x[7]);
    }

    /* qprobe: emit metadata once per forward pass */
    if (qp_at(pos)) {
        const char *arch = c->arch_name[0] ? c->arch_name : "qwen35";
        if (!c->arch_name[0]) {
            if (c->is_gpt2) arch = "gpt2";
            else if (c->is_gptneox) arch = "gptneox";
            else if (c->is_deepseek2) arch = "deepseek2";
            else if (c->is_spark25) arch = "spark2_5";
        }
        qprobe_begin(arch, qprobe_model(m), qprobe_prompt(m), c->vocab_size, pos);
    }

    /* 2. Transformer layers
     * Skip MTP (Multi-Token Prediction) layers at the end.
     * MTP layers have "nextn." tensors and are used for speculative
     * decoding. Full MTP support is planned: during generation, after
     * the main forward pass, run MTP layers on the output embedding
     * to produce N candidate tokens, then verify with a fast forward
     * pass. For now, skip them entirely. */
    int n_active_layers = c->n_layers - c->n_mtp_layers;
    /* Ordinal base: the host KV cache is indexed by an ordinal that counts
     * attention layers from the START OF THE MODEL, not from l_lo. When the GPU
     * hybrid path runs only the tail, the CPU must resume at the ordinal the
     * GPU range ended on, or the two would write over each other's rows. */
    int attn_ordinal = 0;
    if (l_lo > 0) {
        for (int _l = 0; _l < l_lo && _l < c->n_layers; _l++) {
            if (w->layers[_l].is_attn_layer) attn_ordinal++;
        }
    }
    /* Bounds delivered by the caller (see model_forward_range). Clamped here
     * so the full-model wrapper and the hybrid path cannot disagree. */
    if (l_lo < 0) l_lo = 0;
    if (l_hi < l_lo) l_hi = l_lo;
    if (l_hi > n_active_layers) l_hi = n_active_layers;
    for (int slot = l_lo; slot < l_hi; slot++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();
#ifdef PICOLM_GPU
        gpu_layer_weights_t *gl = &m->gpu.layers[l];
#endif
        int ri = 2 + l * 9;

        /* qprobe: emit l%d_res_in (residual entering this layer) */
        if (qp_at(pos)) {
            qprobe_layer(l, "in", s->x, dim, pos);
        }

#ifdef PICOLM_VIZ
        /* Layer skip: toggled by VNC mouse click, zero overhead when unused */
        if (viz_layer_skip(l)) {
            /* Pass through: residual stays unchanged, no computation */
#ifdef PICOLM_VIZ
            viz_push_row(l, pos, s->x, dim);
#endif
            BENCH_LAYER_END(l, 0);
            continue;
        }
#endif

        if (c->has_ssm && !lw->is_attn_layer) {
            /* SSM layer (Qwen3.5) */
#ifdef PICOLM_GPU
            tensor_set_gpu_tensor(NULL, 0); /* clear stale handle from previous layer */
            float *ssm_residual = s->xb2;
            /* gpu_ok is cleared for a partial layer range (the CPU half of the
             * hybrid split). Passing &m->gpu.layers[l] unconditionally then
             * hands ssm_forward() a gpu_layer_weights_t whose weight handles
             * are NULL -- layers outside the GPU range are never uploaded --
             * and the per-layer SSM matmuls dispatch against NULL weights,
             * producing cudaErrorIllegalAddress. The batched prefill path
             * below already gates on gpu_ok; this one did not. */
            ssm_forward(m, s, s->x, ssm_residual, lw, l, pos,
                        gpu_ok ? &m->gpu.layers[l] : NULL);
#else
            float *ssm_residual = s->xb2;
            ssm_forward(m, s, s->x, ssm_residual, lw, l, pos, NULL);
#endif
            steer_hook(l, s->x, 1, dim, pos);
#ifdef PICOLM_VIZ
            viz_push_row(l, pos, s->x, dim);
#endif
            BENCH_LAYER_END(l, 0);
            continue;
        }
        /* ---- Attention ---- */
        if (c->is_gpt2 || c->is_stablelm) {
            layernorm(s->xb, s->x, s->attn_norm_w[l], s->attn_norm_b[l], dim, c->rms_norm_eps);
        } else {
            rmsnorm(s->xb, s->x, s->attn_norm_w[l], dim, c->rms_norm_eps);
            /* Mirror of the GPU's "[GPUT L0 bx_pre_ln]/[bxb_post_ln]" dump under
             * the same PICOLM_DBG switch, so the first divergent stage inside a
             * layer can be identified (embedding vs norm vs qkv vs ...). */
            if (getenv("PICOLM_DBG") && l == 0) {
                fprintf(stderr, "[CPUT L0 bx_pre_ln][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                        s->x[0],s->x[1],s->x[2],s->x[3]);
                fprintf(stderr, "[CPUT L0 bxb_post_ln][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                        s->xb[0],s->xb[1],s->xb[2],s->xb[3]);
            }
        }
        /* Save normalized input for parallel residual FFN */
        if (c->use_parallel_residual) {
            memcpy(s->hb2, s->xb, dim * sizeof(float));
        }

        /* Q projection (Q+gate joint for Qwen3.5 full attention) */
        tensor_set_repacked(m->repack_used[ri] ? m->repack_buffers[ri] : NULL);
#ifdef PICOLM_GPU
        if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->attn_q, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
        int this_q_dim = (c->has_ssm && lw->is_attn_layer) ? q_full_dim : q_dim;
        matmul(s->q, s->xb, lw->attn_q, dim, this_q_dim, lw->type_attn_q);
        if (lw->attn_q_bias) vec_add(s->q, (const float *)lw->attn_q_bias, q_dim);
        if (getenv("PICOLM_DBG") && l == 0)
            fprintf(stderr, "[CPUT L0 Q_t3_h0][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    s->q[0],s->q[1],s->q[2],s->q[3]);
        tensor_set_repacked(NULL);
        /* DEBUG: dump Q projection for layer 0 */
        if (getenv("PICOLM_DBG_LAYER") && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] LLM decode l=%d Q[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, s->q[0],s->q[1],s->q[2],s->q[3],s->q[4],s->q[5],s->q[6],s->q[7]);
        }

        /* For Qwen3.5: de-interleave per-head Q+gate into block layout
         * GGUF stores [Q_0, Gate_0, Q_1, Gate_1, ...] (per-head interleaved)
         * We need [Q_0, Q_1, ..., Q_15] in s->q, gate stored separately.
         * Gate stored in s->hb (FFN buffer) to survive K/V projection writes.
         */
        float *qwen35_attn_gate = NULL;
        if (c->has_ssm && lw->is_attn_layer) {
            /* INVARIANT: the gate is parked in s->hb across the K/V projection
             * below, so s->hb must not be used as the K scratch buffer. That is
             * exactly what k_tmp (= c->use_parallel_residual ? s->hb : s->xb2)
             * does when use_parallel_residual is set -- i.e. enabling
             * parallel residual on an SSM+attention hybrid would silently
             * destroy the attention gate for every SSM model layer.
             * Only GPTNeoX forces use_parallel_residual today and it has no
             * SSM layers, so this is currently unreachable; assert it stays so. */
            if (c->use_parallel_residual) {
                fprintf(stderr, "FATAL: use_parallel_residual with SSM attention gate "
                        "would alias the gate buffer (s->hb). Model unsupported.\n");
                exit(1);
            }
            float *qg_raw = s->q; /* [q_full_dim] = interleaved Q+gate */
            float *q_block = s->q; /* compact Q heads here (in-place) */
            float *gate_block = s->hb; /* gate survives K/V projection */
            for (int h = 0; h < n_heads; h++) {
                memmove(q_block + h * head_dim, qg_raw + h * 2 * head_dim,
                        head_dim * sizeof(float));
                memmove(gate_block + h * head_dim, qg_raw + h * 2 * head_dim + head_dim,
                        head_dim * sizeof(float));
            }
            qwen35_attn_gate = gate_block;
        }

        /* K projection */
        tensor_set_repacked(m->repack_used[ri+1] ? m->repack_buffers[ri+1] : NULL);
#ifdef PICOLM_GPU
        if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->attn_k, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
        float *k_tmp = c->use_parallel_residual ? s->hb : s->xb2;
        matmul(k_tmp, s->xb, lw->attn_k, dim, kv_dim, lw->type_attn_k);
        tensor_set_repacked(NULL);
        if (lw->attn_k_bias) vec_add(k_tmp, (const float *)lw->attn_k_bias, kv_dim);

        int this_attn_ordinal = attn_ordinal++;
        /* GQA layout: kcache_layer points to this layer's K cache [seq_len][kv_row_size_gqa] */
        uint8_t *kcache_layer = s->key_cache + (size_t)this_attn_ordinal * seq_len * s->kv_row_size_k;
        uint8_t *vcache_layer = s->val_cache + (size_t)this_attn_ordinal * seq_len * s->kv_row_size_v;

        /* QK-norm (Qwen3): per-head RMSNorm applied before RoPE */
        if (lw->attn_q_norm) {
            float *qnw = s->attn_q_norm_w[l];
            float *knw = s->attn_k_norm_w[l];
            int qk_done = 0;
#ifdef PICOLM_GPU
            if (gpu_ok && m->gpu.active) {
                if (picolm_gpu_rmsnorm_batched(s->q, s->q, qnw, head_dim, c->rms_norm_eps, n_heads, 0, m->gpu.device) &&
                    picolm_gpu_rmsnorm_batched(k_tmp, k_tmp, knw, head_dim, c->rms_norm_eps, n_kv_heads, 0, m->gpu.device)) {
                    qk_done = 1;
                }
            }
#endif
            if (!qk_done) {
                for (int h = 0; h < n_heads; h++)
                    rmsnorm(s->q + h * head_dim, s->q + h * head_dim, qnw, head_dim, c->rms_norm_eps);
                for (int h = 0; h < n_kv_heads; h++)
                    rmsnorm(k_tmp + h * head_dim, k_tmp + h * head_dim, knw, head_dim, c->rms_norm_eps);
            }
        }

        /* Debug: dump K from KV cache during decode at pos=3 (first decode step) */

        /* Apply RoPE to Q and K */
        int rope_half = rope_dim / 2;
        rope(s->q, k_tmp, head_dim, n_heads, n_kv_heads, cos_pos, sin_pos, c->rope_type, rope_half);

        /* Store K: GQA row quantization
         * For quantized types, quantize the full GQA row (n_kv_heads*head_dim) at once.
         * For FP16, store each head's FP16 data at its offset within the row. */
        {
            uint8_t *key_pos = kcache_layer + (size_t)pos * s->kv_row_size_k;
            /* Hadamard rotation of K before quantization */
            if (s->kv_hadamard_k && s->kv_type_k != KV_CACHE_F16) {
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    picolm_hadamard_transform(k_tmp + hkv * head_dim, head_dim, s->kv_hadamard_size);
                }
            }
            if (s->kv_type_k == KV_CACHE_Q8_0) {
                /* Quantize full GQA row at once */
                quantize_row_q8_0(k_tmp, key_pos, kv_dim);
            } else if (s->kv_type_k == KV_CACHE_Q4_0) {
                /* Quantize full GQA row at once */
                quantize_row_q4_0(k_tmp, key_pos, kv_dim);
            } else if (s->kv_type_k == KV_CACHE_TQ3) {
                /* TQ3: quantize per head (not full GQA row) since
                 * quantize_row_tq3 operates on contiguous float32.
                 * TQ3 handles WHT internally so skip Hadamard rotation. */
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    quantize_row_tq3(k_tmp + hkv * head_dim,
                        key_pos + hkv * s->kv_head_stride_k, head_dim);
                }
            } else if (s->kv_type_k == KV_CACHE_TQ4) {
                /* TQ4: same per-head quantization as TQ3, 16-entry codebook */
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    quantize_row_tq4(k_tmp + hkv * head_dim,
                        key_pos + hkv * s->kv_head_stride_k, head_dim);
                }
            } else {
                /* FP16: store each head at its offset within the GQA row */
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    float *k_head = k_tmp + hkv * head_dim;
                    uint16_t *kf = (uint16_t *)(key_pos + hkv * s->kv_head_stride_k);
#ifdef PICOLM_FP16_HW
                    { int d = 0;
                      for (; d + 3 < head_dim; d += 4)
                          f32x4_to_fp16_hw(kf + d, vld1q_f32(k_head + d));
                      for (; d < head_dim; d++) kf[d] = fp32_to_fp16(k_head[d]);
                    }
#else
                    for (int d = 0; d < head_dim; d++) kf[d] = fp32_to_fp16(k_head[d]);
#endif
                }
                /* Phase 1.5: key_pos now holds the full contiguous GQA row
                 * (all kv_heads) -- one bulk async copy instead of one
                 * kernel launch per head. */
#ifdef PICOLM_GPU
                if (gpu_ok && m->gpu.kv_active) {
                    picolm_gpu_kv_store_rows(1, this_attn_ordinal, pos, 1,
                                             key_pos, s->kv_row_size_k,
                                             n_kv_heads, head_dim, seq_len, gpu_dev);
                }
#endif
            }
        }

        /* V projection -> store */
        tensor_set_repacked(m->repack_used[ri+2] ? m->repack_buffers[ri+2] : NULL);
#ifdef PICOLM_GPU
        if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->attn_v, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
        float *v_tmp = s->xb2;
        matmul(v_tmp, s->xb, lw->attn_v, dim, kv_dim, lw->type_attn_v);
        tensor_set_repacked(NULL);
        if (lw->attn_v_bias) vec_add(v_tmp, (const float *)lw->attn_v_bias, kv_dim);
        /* Store V: GQA row quantization */
        {
            uint8_t *val_pos = vcache_layer + (size_t)pos * s->kv_row_size_v;
            /* Hadamard rotation of V before quantization */
            if (s->kv_hadamard_v && s->kv_type_v != KV_CACHE_F16) {
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    picolm_hadamard_transform(v_tmp + hkv * head_dim, head_dim, s->kv_hadamard_size);
                }
            }
            if (s->kv_type_v == KV_CACHE_Q8_0) {
                quantize_row_q8_0(v_tmp, val_pos, kv_dim);
            } else if (s->kv_type_v == KV_CACHE_Q4_0) {
                quantize_row_q4_0(v_tmp, val_pos, kv_dim);
            } else if (s->kv_type_v == KV_CACHE_TQ3) {
                /* TQ3: quantize per head */
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    quantize_row_tq3(v_tmp + hkv * head_dim,
                        val_pos + hkv * s->kv_head_stride_v, head_dim);
                }
            } else if (s->kv_type_v == KV_CACHE_TQ4) {
                /* TQ4: quantize per head */
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    quantize_row_tq4(v_tmp + hkv * head_dim,
                        val_pos + hkv * s->kv_head_stride_v, head_dim);
                }
            } else {
                for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                    float *v_head = v_tmp + hkv * head_dim;
                    uint16_t *vf = (uint16_t *)(val_pos + hkv * s->kv_head_stride_v);
#ifdef PICOLM_FP16_HW
                    { int d = 0;
                      for (; d + 3 < head_dim; d += 4)
                          f32x4_to_fp16_hw(vf + d, vld1q_f32(v_head + d));
                      for (; d < head_dim; d++) vf[d] = fp32_to_fp16(v_head[d]);
                    }
#else
                    for (int d = 0; d < head_dim; d++) vf[d] = fp32_to_fp16(v_head[d]);
#endif
                }
                #ifdef PICOLM_GPU
                if (gpu_ok && m->gpu.kv_active) {
                    picolm_gpu_kv_store_rows(0, this_attn_ordinal, pos, 1,
                                             val_pos, s->kv_row_size_v,
                                             n_kv_heads, head_dim, seq_len, gpu_dev);
                }
#endif
            }
        }

/* ---- Flash Attention (online softmax) ----
         *
         * Instead of materializing the full [n_heads * seq_len] score array,
         * compute attention in a single pass using the online softmax trick:
         *
         *   max_s = -inf, sum_exp = 0, acc[d] = 0
         *   for each cached position t:
         *     s = dot(Q_h, K_t) / sqrt(d)
         *     if s > max_s:
         *       correction = exp(max_s - s)
         *       acc *= correction, sum_exp *= correction
         *       sum_exp += 1, acc += V_t
         *       max_s = s
         *     else:
         *       w = exp(s - max_s)
         *       sum_exp += w, acc += w * V_t
         *   result = acc / sum_exp
         *
         * This saves memory (no att[] buffer) and is more cache-friendly.
         */
        /* Hadamard rotation of Q before attention (Point B) */
        /* For TQ3: Q must be WHT-forward rotated (block=32) to match K encoding.
         * This is done via the standard Hadamard path with nrot=32, which
         * uses the same sign pattern as TQ3's internal WHT. */
        if (s->kv_hadamard_k) {
            for (int h = 0; h < n_heads; h++) {
                picolm_hadamard_transform(s->q + h * head_dim, head_dim, s->kv_hadamard_size);
            }
        } else if (s->kv_type_k == KV_CACHE_TQ3) {
            /* TQ3 K: Q is NOT rotated. We dequant TQ3 to F32 in the
             * attention path, so Q stays in the original domain. */
        } else if (s->kv_type_k == KV_CACHE_TQ4) {
            /* TQ4 K: rotate Q with WHT forward (block=32) to match
             * the codebook-lookup dot product in vec_dot_tq4_f32.
             * Uses the same sign pattern as TQ3. */
            for (int h = 0; h < n_heads; h++) {
                picolm_hadamard_transform(s->q + h * head_dim, head_dim, TQ4_BLOCK_SIZE);
            }
        }

        attn_group_ctx_t gctx;
        gctx.kv_mul = kv_mul; gctx.head_dim = head_dim; gctx.pos = pos;
        gctx.kv_type_k = s->kv_type_k; gctx.kv_type_v = s->kv_type_v;
        gctx.kv_row_size_k = s->kv_row_size_k; gctx.kv_row_size_v = s->kv_row_size_v;
        gctx.kv_head_stride_k = s->kv_head_stride_k; gctx.kv_head_stride_v = s->kv_head_stride_v;
        gctx.kcache = kcache_layer; gctx.vcache = vcache_layer;
        gctx.q = s->q; gctx.xb = s->xb;
        gctx.n_kv_heads = c->n_kv_heads;
        gctx.kv_hadamard_k = s->kv_hadamard_k;
        gctx.kv_hadamard_v = s->kv_hadamard_v;
        gctx.kv_hadamard_size = s->kv_hadamard_size;
        /* Model-specified attention-logit scale (granite.attention.scale /
         * mistral3.attention.temperature_scale); 0 = default 1/sqrt(head_dim) */
        gctx.attn_scale = (c->attn_score_scale > 0.0f)
            ? c->attn_score_scale : 1.0f / sqrtf((float)head_dim);
        gctx.n_swa = c->n_swa_layer[l];

#ifdef PICOLM_GPU
        /* Phase 1: GPU attention decode path */
        if (gpu_ok && m->gpu.kv_active && kv_type_gpu_capable(s->kv_type_k) && kv_type_gpu_capable(s->kv_type_v)) {
            /* Clear GPU tensor before calling attention (no weight tensors involved) */
            tensor_set_gpu_tensor(NULL, 0);
            if (picolm_gpu_attention_decode(s->xb, s->q,
                                             this_attn_ordinal, pos,
                                             n_heads, n_kv_heads, head_dim,
                                             seq_len, gpu_dev, c->n_swa_layer[l])) {
                /* GPU attention succeeded */
            } else {
                attention_decode(&gctx);
            }
        } else
#endif
        {
            attention_decode(&gctx);
        }
        /* Debug: dump CPU decode attention output at pos=1, layer 0 */

#ifdef PICOLM_GPU
        /* PICOLM_DBG_ATTN: compare GPU vs CPU attention output */
        {
            const char *dbg_attn = getenv("PICOLM_DBG_ATTN");
            if (dbg_attn && atoi(dbg_attn) && gpu_ok && m->gpu.kv_active && kv_type_gpu_capable(s->kv_type_k)) {
                size_t xb_cpu_sz = (size_t)n_heads * 256 * sizeof(float);
                float *xb_cpu = (float *)malloc(xb_cpu_sz);
                memcpy(xb_cpu, s->xb, n_heads * head_dim * sizeof(float));
                attention_decode(&gctx);
                float max_diff = 0.0f;
                for (int i = 0; i < n_heads * head_dim; i++) {
                    float d = xb_cpu[i] - s->xb[i];
                    if (d < 0) d = -d;
                    if (d > max_diff) max_diff = d;
                }
                if (max_diff > 1e-3f || (pos < 5 && l == 0)) {
                    fprintf(stderr, "[ATTN_DBG decode] layer=%d pos=%d max_diff=%.6f\n", l, pos, max_diff);
                }
                memcpy(s->xb, xb_cpu, n_heads * head_dim * sizeof(float));
                free(xb_cpu);
            }
        }
#endif


        /* Hadamard rotation of attention output back to original space (Point D) */
        if (s->kv_hadamard_v) {
            for (int h = 0; h < n_heads; h++) {
                picolm_hadamard_transform(s->xb + h * head_dim, head_dim, s->kv_hadamard_size);
            }
        } else if (s->kv_type_v == KV_CACHE_TQ3) {
            /* TQ3 V-path: the scale_add_tq3_f32 already applies inverse WHT
             * internally, so no post-rotation needed. */
        } else if (s->kv_type_v == KV_CACHE_TQ4) {
            /* TQ4 V-path: scale_add_tq4_f32 already applies inverse WHT
             * internally, so no post-rotation needed. */
        }

        /* Qwen3.5 full attention: apply gate sigmoid to attention output */
        if (qwen35_attn_gate) {
            for (int i = 0; i < q_dim; i++) {
                float g = 1.0f / (1.0f + expf(-qwen35_attn_gate[i]));
                s->xb[i] *= g;
            }
        }

        /* Output projection */
        tensor_set_repacked(m->repack_used[ri+3] ? m->repack_buffers[ri+3] : NULL);
#ifdef PICOLM_GPU
        if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->attn_output, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
        matmul(s->xb2, s->xb, lw->attn_output, q_dim, dim, lw->type_attn_output);
        tensor_set_repacked(NULL);
        if (qp_at(pos)) qprobe_layer(l, "attn", s->xb2, dim, pos);
        if (!c->use_parallel_residual) {
            vec_add(s->x, s->xb2, dim);
        }

        /* ---- FFN (SwiGLU or MoE) - only if MLP weights exist for this layer ---- */
        if (c->has_moe && lw->ffn_gate_exps) {
            /* MoE forward pass */
            rmsnorm(s->xb, s->x, s->post_attn_norm_w[l], dim, c->rms_norm_eps);
#ifdef PICOLM_GPU
            tensor_set_gpu_tensor(NULL, 0);   /* else the router matmul runs on attn_output's GPU copy */
#endif
            moe_forward(m, s, s->xb, s->xb, lw);
            vec_add(s->x, s->xb, dim);
        } else if (lw->ffn_gate && lw->ffn_up && lw->ffn_down) {
            if (!c->use_parallel_residual) {
                rmsnorm(s->xb, s->x, s->post_attn_norm_w[l], dim, c->rms_norm_eps);
            }

#ifdef PICOLM_GPU
            /* Fused FFN on GPU: y = down(silu(gate(x)) * up(x)) in ONE command
             * buffer -> 3 dispatches collapse to 1 (each layer saves ~2x the
             * per-dispatch sync floor) and silu*mul runs on the GPU. x and y
             * alias s->xb safely: expert_mlp memcpy()s x into device scratch
             * first. On miss (GPU off / a tensor not uploaded / OOM) fall
             * through to the per-matmul path below. */
            if (gpu_ok && gl->ffn_gate && gl->ffn_up && gl->ffn_down &&
                picolm_gpu_expert_mlp((picolm_gpu_tensor_t *)gl->ffn_gate,
                                      (picolm_gpu_tensor_t *)gl->ffn_up,
                                      (picolm_gpu_tensor_t *)gl->ffn_down,
                                      s->xb, s->xb, 1)) {
                tensor_set_gpu_tensor(NULL, 0);
                goto ffn_done;
            }
#endif
            tensor_set_repacked(m->repack_used[ri+4] ? m->repack_buffers[ri+4] : NULL);
#ifdef PICOLM_GPU
            if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->ffn_gate, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
            if (c->use_parallel_residual) {
                /* FFN input is the saved attn_norm output in s->hb2.
                 * Copy it to s->xb (dim-sized, fits) so s->hb2 can be
                 * reused as the up-projection output buffer (n_ffn-sized).
                 * s->xb is free here: the attention output it held was
                 * consumed by the o_proj matmul into s->xb2. */
                memcpy(s->xb, s->hb2, dim * sizeof(float));
                matmul(s->hb,  s->xb, lw->ffn_gate, dim, n_ffn, lw->type_ffn_gate);
            } else {
                matmul(s->hb,  s->xb, lw->ffn_gate, dim, n_ffn, lw->type_ffn_gate);
            }
            tensor_set_repacked(NULL);

            tensor_set_repacked(m->repack_used[ri+6] ? m->repack_buffers[ri+6] : NULL);
#ifdef PICOLM_GPU
            if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->ffn_up, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
            if (c->use_parallel_residual) {
                /* Up output to s->hb2 (n_ffn-sized, saved input already copied to s->xb) */
                matmul(s->hb2, s->xb, lw->ffn_up, dim, n_ffn, lw->type_ffn_up);
            } else {
                matmul(s->hb2, s->xb, lw->ffn_up, dim, n_ffn, lw->type_ffn_up);
            }
            tensor_set_repacked(NULL);

            silu(s->hb, n_ffn);
            if (c->use_parallel_residual) {
                elemwise_mul(s->hb, s->hb, s->hb2, n_ffn);
            } else {
                elemwise_mul(s->hb, s->hb, s->hb2, n_ffn);
            }

            tensor_set_repacked(m->repack_used[ri+5] ? m->repack_buffers[ri+5] : NULL);
#ifdef PICOLM_GPU
            if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)gl->ffn_down, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
            if (c->use_parallel_residual) {
                /* FFN down writes to s->xb, then add both attn and ffn to residual */
                matmul(s->xb, s->hb, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
                tensor_set_repacked(NULL);
                vec_add(s->x, s->xb2, dim); /* attn output */
                vec_add(s->x, s->xb, dim);  /* ffn output */
            } else {
                matmul(s->xb, s->hb, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
                tensor_set_repacked(NULL);
                if (qp_at(pos)) qprobe_layer(l, "ffn", s->xb, dim, pos);
                if (getenv("PICOLM_DBG_LAYER") && l < cpu_layer_dbg_n) {
                    fprintf(stderr, "[LNDBG] CPU decode l=%d FFN_down_SwiGLU[0:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                            l, s->xb[0],s->xb[1],s->xb[2],s->xb[3],s->xb[4],s->xb[5],s->xb[6],s->xb[7]);
                }
                vec_add(s->x, s->xb, dim);
            }
        }
ffn_done:
        steer_hook(l, s->x, 1, dim, pos);
        /* DEBUG: dump post-layer residual for first few layers */
        if (cpu_layer_dbg_pos >= 0 && pos == cpu_layer_dbg_pos && l < cpu_layer_dbg_n) {
            fprintf(stderr, "[LNDBG] CPU l=%d pos=%d x={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                    l, pos, s->x[0],s->x[1],s->x[2],s->x[3],s->x[4],s->x[5],s->x[6],s->x[7]);
        }
#ifdef PICOLM_VIZ
        viz_push_row(l, pos, s->x, dim);
#endif
        BENCH_LAYER_END(l, 0);
    }

    /* 3+4. Final RMSNorm then output projection. Both skipped when running a
     * partial layer range: the residual goes back to the caller unnormalised
     * and unprojected. */
    if (do_output) {
    if (s->output_norm_b) {
        layernorm(s->x, s->x, s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);
    } else {
        rmsnorm(s->x, s->x, s->output_norm_w, dim, c->rms_norm_eps);
    }

    /* 4. Output projection -> logits */
    tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
#ifdef PICOLM_GPU
    if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)m->gpu.output, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
    matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    tensor_set_repacked(NULL);
    /* Granite 4.x: scale the final logits (default 1.0 = no-op) */
    if (c->logit_scale != 1.0f) {
        for (int i = 0; i < c->vocab_size; i++) s->logits[i] *= c->logit_scale;
    }

    /* Debug: dump top-10 logits at first decode steps */
    if (getenv("PICOLM_DBG_LOGITS") && pos <= 6) {
        int top_idx[20] = {0};
        float top_val[20] = {0};
        for (int j = 0; j < 20; j++) top_val[j] = -1e30f;
        for (int i = 0; i < c->vocab_size; i++) {
            for (int j = 0; j < 20; j++) {
                if (s->logits[i] > top_val[j]) {
                    for (int k = 19; k > j; k--) {
                        top_val[k] = top_val[k-1]; top_idx[k] = top_idx[k-1];
                    }
                    top_val[j] = s->logits[i]; top_idx[j] = i;
                    break;
                }
            }
        }
        fprintf(stderr, "[CPU DECODE LOGITS token=%d pos=%d] top10: ", token, pos);
        for (int j = 0; j < 10; j++) fprintf(stderr, "%d(%f) ", top_idx[j], top_val[j]);
        fprintf(stderr, "\n");
    }
    }   /* end if (do_output) */

    /* qprobe: emit logits and close */
    if (qp_at(pos)) {
        qprobe_logits(s->logits, c->vocab_size, pos);
        qprobe_end();
    }

    return s->logits;
}

/* Full-model forward: every layer, embedding in, logits out. */
float *model_forward(model_t *m, int token, int pos) {
    return model_forward_range(m, token, pos, 0,
                               m->config.n_layers - m->config.n_mtp_layers, 1, 1);
}

void model_free(model_t *m) {
    if (m->gemma4) gemma4_free(m);
    ds2_free_mla();
    qwen4_state_free(m);
    hieronymus_state_free(m);
    daughter_state_free(m);
#ifdef PICOLM_GPU
    /* Free GPU weight tensors */
    if (m->gpu.output) { picolm_gpu_tensor_free(m->gpu.output); m->gpu.output = NULL; }
    for (int l = 0; l < m->config.n_layers; l++) {
        gpu_layer_weights_t *gl = &m->gpu.layers[l];
        if (gl->attn_q) { picolm_gpu_tensor_free(gl->attn_q); gl->attn_q = NULL; }
        if (gl->attn_k) { picolm_gpu_tensor_free(gl->attn_k); gl->attn_k = NULL; }
        if (gl->attn_v) { picolm_gpu_tensor_free(gl->attn_v); gl->attn_v = NULL; }
        if (gl->attn_output) { picolm_gpu_tensor_free(gl->attn_output); gl->attn_output = NULL; }
        if (gl->ffn_gate) { picolm_gpu_tensor_free(gl->ffn_gate); gl->ffn_gate = NULL; }
        if (gl->moe_router) { picolm_gpu_tensor_free(gl->moe_router); gl->moe_router = NULL; }
        if (gl->shexp_gate) { picolm_gpu_tensor_free(gl->shexp_gate); gl->shexp_gate = NULL; }
        if (gl->shexp_up) { picolm_gpu_tensor_free(gl->shexp_up); gl->shexp_up = NULL; }
        if (gl->shexp_down) { picolm_gpu_tensor_free(gl->shexp_down); gl->shexp_down = NULL; }
        if (gl->shexp_gate_inp) { picolm_gpu_tensor_free(gl->shexp_gate_inp); gl->shexp_gate_inp = NULL; }
        if (gl->exp_gate) { picolm_gpu_tensor_free(gl->exp_gate); gl->exp_gate = NULL; }
        if (gl->exp_up) { picolm_gpu_tensor_free(gl->exp_up); gl->exp_up = NULL; }
        if (gl->exp_down) { picolm_gpu_tensor_free(gl->exp_down); gl->exp_down = NULL; }
        if (gl->ffn_up) { picolm_gpu_tensor_free(gl->ffn_up); gl->ffn_up = NULL; }
        if (gl->ffn_down) { picolm_gpu_tensor_free(gl->ffn_down); gl->ffn_down = NULL; }
    }
    picolm_gpu_shutdown();
#endif
    /* Free repacked weight buffers */
    for (int i = 0; i < MAX_LAYERS + 4; i++) {
        if (m->repack_buffers[i]) {
            free(m->repack_buffers[i]);
            m->repack_buffers[i] = NULL;
            m->repack_used[i] = 0;
        }
    }

    /* Free on-demand mm_id buffers */
#ifdef _WIN32
    if (m->state.mm_gate_out) { _aligned_free(m->state.mm_gate_out); m->state.mm_gate_out = NULL; }
    if (m->state.mm_up_out)   { _aligned_free(m->state.mm_up_out);   m->state.mm_up_out = NULL; }
    if (m->state.mm_down_out) { _aligned_free(m->state.mm_down_out); m->state.mm_down_out = NULL; }
#else
    if (m->state.mm_gate_out) { free(m->state.mm_gate_out); m->state.mm_gate_out = NULL; }
    if (m->state.mm_up_out)   { free(m->state.mm_up_out);   m->state.mm_up_out = NULL; }
    if (m->state.mm_down_out) { free(m->state.mm_down_out); m->state.mm_down_out = NULL; }
#endif
    m->state.mm_gateup_alloc = 0;
    m->state.mm_down_alloc = 0;

    if (m->state.mem_block) {
        /* mem_block is its own allocation. kv_block (the lazy KV mirror) is a
         * SEPARATE allocation made by kv_mirror_ensure(), so it is released
         * separately -- in GPU mode it usually does not exist at all. */
#ifdef _WIN32
        free(m->state.mem_block);
#elif defined(PICOLM_DOS)
        free(m->state.mem_block);
#else
        munmap(m->state.mem_block, m->state.mem_size);
#endif
        m->state.mem_block = NULL;
    }
    if (m->state.kv_block) {
#ifdef PICOLM_CUDA
        if (m->state.kv_block == g_kv_mirror_pinned) {
            picolm_gpu_host_free(m->state.kv_block);
            g_kv_mirror_pinned = NULL;
        } else
#endif
#ifdef _WIN32
        free(m->state.kv_block);
#elif defined(PICOLM_DOS)
        free(m->state.kv_block);
#else
        munmap(m->state.kv_block, m->state.kv_size);
#endif
        m->state.kv_block = NULL;
    }
    m->state.key_cache = NULL;
    m->state.val_cache = NULL;
    m->state.kv_size = 0;
    /* Unmap all split files */
    for (int i = 0; i < m->n_splits; i++) {
        munmap_one_file(&m->splits[i]);
    }
    m->mmap_addr = NULL;
}

/* ================================================================
 * Weight pinning: mlock() a budget of layers so they stay in RAM.
 * On multi-turn conversations, locked layers are never re-streamed
 * from disk.
 * ================================================================ */

/* Compute the byte size of a weight tensor given nrows, ncols, type. */
static size_t weight_tensor_bytes(int nrows, int ncols, gguf_type_t type) {
    size_t row_bytes = gguf_type_row_size(type, ncols);
    return row_bytes * (size_t)nrows;
}

/* ---- GLM-5 per-layer weight list (for --mem: the byte count and the pinning
 * ranges) ----
 *
 * GLM-5's KDA / MLA / hyper-connection / indexer tensors live in
 * w->glm5[layer], not in the llama-shaped layer_weights_t fields, so the
 * generic accounting either misses them or uses the wrong shapes (attn_q is
 * [n_embd, kda_d_inner], not [n_embd, n_heads*head_dim]).  Each entry is a
 * tensor pointer and its size in bytes, in GGUF layout; shapes as the loader
 * records them (and as g5d_layer_stream_bytes() in model_glm5.c sizes the GPU
 * uploads).  Returns the number of entries written (<= max). */
typedef struct { const void *ptr; size_t bytes; } pin_range_t;
static int glm5_layer_ranges(const model_t *m, int layer, pin_range_t *out, int max) {
    const model_config_t *c = &m->config;
    if (!c->is_glm5 || !m->weights.glm5 || layer < 0 || layer >= c->n_layers) return 0;
    const layer_weights_t *lw = &m->weights.layers[layer];
    const glm5_layer_weights_t *g = &m->weights.glm5[layer];
    const int D = c->n_embd, NH = c->n_heads, S = c->glm5_hc, M = (2 + S) * S;
    const int H = c->glm5_n_kda_heads, KD = c->glm5_kda_dim;
    const int DI = c->glm5_kda_d_inner > 0 ? c->glm5_kda_d_inner : H * KD;
    const int QL = c->glm5_q_lora, KVL = c->glm5_kv_lora, MHD = c->glm5_mla_head_dim;
    const int CK = c->ssm_d_conv, NE = c->n_expert, SFF = c->n_ff_shexp;
    int n = 0;
#define RANGE2(p, nrows, ncols, qt) do { if ((p) && n < max) { \
        out[n].ptr = (p); out[n].bytes = weight_tensor_bytes((nrows), (ncols), (qt)); n++; } } while (0)
#define RANGEV(p, nfloats) do { if ((p) && n < max) { \
        out[n].ptr = (p); out[n].bytes = (size_t)(nfloats) * sizeof(float); n++; } } while (0)
    /* norms */
    RANGEV(lw->attn_norm, D);
    RANGEV(lw->post_attn_norm, D);
    RANGE2(g->hc_attn_fn, M, S * D, g->type_hc_attn_fn);
    RANGE2(g->hc_ffn_fn, M, S * D, g->type_hc_ffn_fn);
    RANGEV(g->hc_attn_base, M);
    RANGEV(g->hc_ffn_base, M);
    RANGEV(g->hc_attn_scale, 3);
    RANGEV(g->hc_ffn_scale, 3);
    if (c->glm5_layer_mla_ord[layer] >= 0) {
        /* MLA: q_a, q_b, kv_a, k_b/v_b (3-D per-head), attn_output, the norms */
        RANGE2(g->mla_q_a, QL, D, g->type_mla_q_a);
        RANGE2(g->mla_q_b, NH * MHD, QL, g->type_mla_q_b);
        RANGE2(g->mla_kv_a_mqa, KVL, D, g->type_mla_kv_a_mqa);
        RANGE2(g->mla_k_b, NH * KVL, MHD, g->type_mla_k_b);
        RANGE2(g->mla_v_b, NH * MHD, KVL, g->type_mla_v_b);
        RANGE2(lw->attn_output, D, NH * MHD, lw->type_attn_output);
        RANGEV(g->mla_q_a_norm, QL);
        RANGEV(g->mla_kv_a_norm, KVL);
        /* DSA indexer (optional) */
        RANGE2(g->idx_proj, c->glm5_idx_nh, D, g->type_idx_proj);
        RANGE2(g->idx_attn_k, c->glm5_idx_dim, D, g->type_idx_attn_k);
        RANGE2(g->idx_q_b, D, c->glm5_idx_dim, g->type_idx_q_b);
        RANGE2(g->idx_gate, c->glm5_idx_dim, D, g->type_idx_gate);
        RANGE2(g->idx_ape, c->glm5_idx_kpool, c->glm5_idx_dim, g->type_idx_ape);
        RANGEV(g->idx_k_norm_w, c->glm5_idx_dim);
        RANGEV(g->idx_k_norm_b, c->glm5_idx_dim);
    } else {
        /* KDA: q/k/v, f_a/f_b, g_a/g_b, beta, attn_output, conv, bias, a, norm */
        RANGE2(lw->attn_q, DI, D, lw->type_attn_q);
        RANGE2(lw->attn_k, DI, D, lw->type_attn_k);
        RANGE2(lw->attn_v, DI, D, lw->type_attn_v);
        RANGE2(g->kda_f_a, KD, D, g->type_kda_f_a);
        RANGE2(g->kda_f_b, DI, KD, g->type_kda_f_b);
        RANGE2(g->kda_g_a, KD, D, g->type_kda_g_a);
        RANGE2(g->kda_g_b, DI, KD, g->type_kda_g_b);
        RANGE2(g->kda_beta, H, D, g->type_kda_beta);
        RANGE2(lw->attn_output, D, DI, lw->type_attn_output);
        RANGEV(g->kda_conv_q, CK * DI);
        RANGEV(g->kda_conv_k, CK * DI);
        RANGEV(g->kda_conv_v, CK * DI);
        RANGEV(g->kda_dt_bias, DI);
        RANGEV(g->kda_a, H);
        RANGEV(g->kda_norm, KD);
    }
    if (layer < c->n_layer_dense_lead) {
        RANGE2(lw->ffn_gate, c->n_ffn, D, lw->type_ffn_gate);
        RANGE2(lw->ffn_up, c->n_ffn, D, lw->type_ffn_up);
        RANGE2(lw->ffn_down, D, c->n_ffn, lw->type_ffn_down);
    } else {
        RANGE2(lw->ffn_gate_inp, NE, D, lw->type_ffn_gate_inp);
        RANGEV(g->exp_probs_b, NE);
        if (lw->ffn_gate_exps)
            RANGE2(lw->ffn_gate_exps, (size_t)c->n_ff_exp * NE, D, lw->type_ffn_gate_exps);
        if (lw->ffn_up_exps)
            RANGE2(lw->ffn_up_exps, (size_t)c->n_ff_exp * NE, D, lw->type_ffn_up_exps);
        if (lw->ffn_down_exps)
            RANGE2(lw->ffn_down_exps, (size_t)D * NE, c->n_ff_exp, lw->type_ffn_down_exps);
        if (lw->ffn_gate_shexp) RANGE2(lw->ffn_gate_shexp, SFF, D, lw->type_ffn_gate_shexp);
        if (lw->ffn_up_shexp)   RANGE2(lw->ffn_up_shexp, SFF, D, lw->type_ffn_up_shexp);
        if (lw->ffn_down_shexp) RANGE2(lw->ffn_down_shexp, D, SFF, lw->type_ffn_down_shexp);
    }
#undef RANGE2
#undef RANGEV
    return n;
}

/* Compute the total byte size for one layer's weight tensors. */
static size_t layer_weight_bytes(const model_t *m, int layer) {
    if (m->config.is_glm5) {
        pin_range_t pr[48];
        const int n = glm5_layer_ranges(m, layer, pr, (int)(sizeof pr / sizeof pr[0]));
        size_t t = 0;
        for (int i = 0; i < n; i++) t += pr[i].bytes;
        return t;
    }
    const model_config_t *c = &m->config;
    const layer_weights_t *lw = &m->weights.layers[layer];
    int q_dim = c->n_heads * c->head_dim;
    int kv_dim = c->n_kv_heads * c->head_dim;
    size_t total = 0;

    /* Norm tensors are 1D vectors of length n_embd (or head_dim for q/k norms).
     * weight_tensor_bytes(1, n, type) = gguf_type_row_size(type, n). */
    if (lw->attn_norm) total += weight_tensor_bytes(1, c->n_embd, lw->type_attn_norm);
    if (lw->attn_q)    total += weight_tensor_bytes(q_dim, c->n_embd, lw->type_attn_q);
    if (lw->attn_k)    total += weight_tensor_bytes(kv_dim, c->n_embd, lw->type_attn_k);
    if (lw->attn_v)    total += weight_tensor_bytes(kv_dim, c->n_embd, lw->type_attn_v);
    if (lw->attn_output) total += weight_tensor_bytes(c->n_embd, q_dim, lw->type_attn_output);
    if (lw->attn_q_norm) total += weight_tensor_bytes(1, c->head_dim, lw->type_attn_q_norm);
    if (lw->attn_k_norm) total += weight_tensor_bytes(1, c->head_dim, lw->type_attn_k_norm);
    if (lw->post_attn_norm) total += weight_tensor_bytes(1, c->n_embd, lw->type_post_attn_norm);
    if (lw->ffn_gate)  total += weight_tensor_bytes(c->n_ffn, c->n_embd, lw->type_ffn_gate);
    if (lw->ffn_up)    total += weight_tensor_bytes(c->n_ffn, c->n_embd, lw->type_ffn_up);
    if (lw->ffn_down)  total += weight_tensor_bytes(c->n_embd, c->n_ffn, lw->type_ffn_down);
    /* SSM weights */
    if (lw->attn_qkv)      total += weight_tensor_bytes(c->ssm_d_inner + 2*c->ssm_d_state*c->ssm_n_group, c->n_embd, lw->type_attn_qkv);
    if (lw->attn_gate_ssm) total += weight_tensor_bytes(c->ssm_d_inner, c->n_embd, lw->type_attn_gate_ssm);
    if (lw->ssm_out)       total += weight_tensor_bytes(c->n_embd, c->ssm_d_inner, lw->type_ssm_out);
    /* MoE expert tensors (3D: [D, FF, N_expert]) */
    if (lw->ffn_gate_exps) total += weight_tensor_bytes(c->n_embd, c->n_ff_exp * c->n_expert, lw->type_ffn_gate_exps);
    if (lw->ffn_up_exps)   total += weight_tensor_bytes(c->n_embd, c->n_ff_exp * c->n_expert, lw->type_ffn_up_exps);
    if (lw->ffn_down_exps) total += weight_tensor_bytes(c->n_ff_exp, c->n_embd * c->n_expert, lw->type_ffn_down_exps);
    /* Shared expert */
    if (lw->ffn_gate_shexp) total += weight_tensor_bytes(c->n_ff_shexp, c->n_embd, lw->type_ffn_gate_shexp);
    if (lw->ffn_up_shexp)   total += weight_tensor_bytes(c->n_ff_shexp, c->n_embd, lw->type_ffn_up_shexp);
    if (lw->ffn_down_shexp) total += weight_tensor_bytes(c->n_embd, c->n_ff_shexp, lw->type_ffn_down_shexp);

    /* ---- DeepSeek V4.1-Flash ----
     * Nearly every per-layer tensor lives in dsv41_layer_weights_t rather than
     * layer_weights_t, so without this block --mem sees only the norms and the
     * MoE and undercounts the layer by the whole attention stack, the mHC
     * functions, the compressor and the indexer. That is the same class of
     * undercount as the MoE one this function already had to be fixed for
     * (a "26x undercount" per notes/picolm/moe-streaming-feasibility.txt), and
     * an --mem budget that is too small silently mlock()s the wrong set. */
    if (c->is_deepseek41 && m->weights.dsv41) {
        const dsv41_layer_weights_t *d = &m->weights.dsv41[layer];
        const int D  = c->n_embd, hd = c->head_dim;
        const int ql = c->dsv41_q_lora, og = c->dsv41_o_groups, ol = c->dsv41_o_lora;
        const int hc = c->dsv41_hc, hcm = (2 + hc) * hc;
        const int nh = c->n_heads;
        /* Low-rank Q: D -> q_lora (WITHOUT gamma) -> nh*head_dim */
        if (d->attn_q_a)  total += weight_tensor_bytes(ql, D, d->type_attn_q_a);
        if (d->attn_q_b)  total += weight_tensor_bytes(nh * hd, ql, d->type_attn_q_b);
        /* Plain MQA KV: D -> head_dim */
        if (d->attn_kv)   total += weight_tensor_bytes(hd, D, d->type_attn_kv);
        /* Grouped output: attn_output_a is [ogd, og*ol] with ogd = (nh/og)*hd */
        if (d->attn_output_a)
            total += weight_tensor_bytes(og * ol, (nh / (og > 0 ? og : 1)) * hd, d->type_attn_output_a);
        if (d->attn_output_b)
            total += weight_tensor_bytes(D, og * ol, d->type_attn_output_b);
        /* mHC mixing functions (F32 in practice) */
        if (d->hc_attn_fn) total += weight_tensor_bytes(hcm, hc * D, d->type_hc_attn_fn);
        if (d->hc_ffn_fn)  total += weight_tensor_bytes(hcm, hc * D, d->type_hc_ffn_fn);
        /* Compressor + indexer exist only on the kv/index SOURCE layers, and the
         * engram tables only on the ple layers, so each is NULL elsewhere. */
        if (d->attn_compressor_kv)
            total += weight_tensor_bytes(hd, D, d->type_attn_compressor_kv);
        if (d->attn_compressor_gate)
            total += weight_tensor_bytes(hd, D, d->type_attn_compressor_gate);
        if (d->idx_attn_k)
            total += weight_tensor_bytes(c->dsv41_idx_dim, hd, d->type_idx_attn_k);
        if (d->idx_attn_q_b)
            total += weight_tensor_bytes(c->dsv41_idx_nh * c->dsv41_idx_dim, ql, d->type_idx_attn_q_b);
        if (d->idx_proj)
            total += weight_tensor_bytes(c->dsv41_idx_nh, D, d->type_idx_proj);
        if (d->engram_kv) {
            const int ncol = (c->dsv41_ple_ngram - 1) * c->dsv41_ple_heads;
            total += weight_tensor_bytes((hc + 1) * D, ncol * c->dsv41_ple_hdim, d->type_engram_kv);
        }
        /* The 1-D F32 vectors (attn_q_a_norm, attn_kv_a_norm, attn_sinks,
         * attn_compressor_norm, idx_k_norm, engram_gate, hc_*_base/scale,
         * exp_probs_b) are all under a few KB per layer and are deliberately not
         * counted: --mem is a coarse residency budget, and listing them would
         * add seven lines of noise. Note it in the comment rather than in code. */
    }
    return total;
}

/* Compute the total byte size for global weight tensors. */
static size_t global_weight_bytes(const model_t *m) {
    const model_weights_t *w = &m->weights;
    size_t total = 0;
    if (w->token_embd)
        total += weight_tensor_bytes(m->config.vocab_size, m->config.n_embd, w->type_token_embd);
    if (w->output_norm)
        total += weight_tensor_bytes(1, m->config.n_embd, w->type_output_norm);
    if (w->output && w->output != w->token_embd)
        total += weight_tensor_bytes(m->config.n_embd, m->config.vocab_size, w->type_output);
    return total;
}

/* Round a pointer up to the next page boundary. */
static const uint8_t *page_align_up(const uint8_t *p) {
    uintptr_t addr = (uintptr_t)p;
    return (const uint8_t *)((addr + 4095) & ~(uintptr_t)4095);
}

/* Round a pointer down to the previous page boundary. */
static const uint8_t *page_align_down(const uint8_t *p) {
    uintptr_t addr = (uintptr_t)p;
    return (const uint8_t *)(addr & ~(uintptr_t)4095);
}

/* Lock layer weights in RAM using mlock().
 *
 * Given a budget in bytes, determines how many consecutive layers (starting
 * from layer 0) fit, plus the global tensors, then calls mlock() on the
 * page-aligned range covering all those tensors.
 *
 * Returns the number of layers locked, or 0 on failure. */
int model_lock_layers(model_t *m, size_t mem_bytes) {
#ifdef PICOLM_DOS
    (void)m; (void)mem_bytes;
    return 0;
}
#else
    const model_config_t *c = &m->config;

    /* Cap budget to RLIMIT_MEMLOCK minus page alignment overhead.
     * On Windows, VirtualLock has no such limit, so skip this check.
     * On systems without RLIMIT_MEMLOCK (OSF/1, etc.), skip too. */
    size_t effective_budget = mem_bytes;
#if !defined(_WIN32) && !defined(PICOLM_DOS)
#ifdef RLIMIT_MEMLOCK
    {
        struct rlimit rl;
        if (getrlimit(RLIMIT_MEMLOCK, &rl) == 0 && rl.rlim_cur != RLIM_INFINITY) {
            size_t page_overhead = (size_t)(c->n_layers + 1) * 4 * 4096;
            size_t rlimit_budget = rl.rlim_cur - page_overhead;
            if (rlimit_budget < effective_budget)
                effective_budget = rlimit_budget;
        }
    }
#endif
#endif

    size_t gbytes = global_weight_bytes(m);
    if (gbytes > effective_budget) {
        fprintf(stderr, "Lock: budget too small for global tensors (%.1f MB)\n",
                (double)gbytes / (1024.0 * 1024.0));
        return 0;
    }

    /* Compute per-layer sizes and find how many fit */
    size_t locked_bytes = gbytes;
    int layers_locked = 0;

    for (int l = 0; l < c->n_layers; l++) {
        size_t lbytes = layer_weight_bytes(m, l);
        if (locked_bytes + lbytes > effective_budget) break;
        locked_bytes += lbytes;
        layers_locked++;
    }

    if (layers_locked == 0) {
        fprintf(stderr, "Lock: budget too small for any layer (%.1f MB needed, %.1f MB available)\n",
                (double)layer_weight_bytes(m, 0) / (1024.0 * 1024.0) + (double)gbytes / (1024.0 * 1024.0),
                (double)mem_bytes / (1024.0 * 1024.0));
        return 0;
    }

    /* Collect all tensor pointers from global + locked layers, find min/max.
     * The GGUF may not store tensors contiguously, so we lock per-tensor
     * ranges individually to avoid locking gaps. */
    int n_ranges = 0;
    const uint8_t *ranges_start[1024];
    const uint8_t *ranges_end[1024];
    size_t ranges_size[1024];
    #define NR_MAX 1024

    /* Helper: add a tensor range */
    #define ADD_RANGE(ptr, sz) do { \
        size_t _sz = (sz); \
        if (ptr && _sz > 0 && n_ranges < NR_MAX) { \
            ranges_start[n_ranges] = page_align_down(ptr); \
            ranges_end[n_ranges] = page_align_up((const uint8_t *)ptr + _sz); \
            ranges_size[n_ranges] = (size_t)((const uint8_t *)ranges_end[n_ranges] - (const uint8_t *)ranges_start[n_ranges]); \
            n_ranges++; \
        } \
    } while(0)

    /* Global tensors */
    ADD_RANGE(m->weights.token_embd, weight_tensor_bytes(c->vocab_size, c->n_embd, m->weights.type_token_embd));
    ADD_RANGE(m->weights.output_norm, weight_tensor_bytes(1, c->n_embd, m->weights.type_output_norm));
    if (m->weights.output && m->weights.output != m->weights.token_embd)
        ADD_RANGE(m->weights.output, weight_tensor_bytes(c->n_embd, c->vocab_size, m->weights.type_output));

    /* Locked layers */
    int q_dim = c->n_heads * c->head_dim;
    int kv_dim = c->n_kv_heads * c->head_dim;
    for (int l = 0; l < layers_locked; l++) {
        if (c->is_glm5) {
            pin_range_t pr[48];
            const int np = glm5_layer_ranges(m, l, pr, (int)(sizeof pr / sizeof pr[0]));
            for (int i = 0; i < np; i++) ADD_RANGE(pr[i].ptr, pr[i].bytes);
            continue;
        }
        const layer_weights_t *lw = &m->weights.layers[l];
        ADD_RANGE(lw->attn_norm, lw->attn_norm ? weight_tensor_bytes(1, c->n_embd, lw->type_attn_norm) : 0);
        ADD_RANGE(lw->attn_q, lw->attn_q ? weight_tensor_bytes(q_dim, c->n_embd, lw->type_attn_q) : 0);
        ADD_RANGE(lw->attn_k, lw->attn_k ? weight_tensor_bytes(kv_dim, c->n_embd, lw->type_attn_k) : 0);
        ADD_RANGE(lw->attn_v, lw->attn_v ? weight_tensor_bytes(kv_dim, c->n_embd, lw->type_attn_v) : 0);
        ADD_RANGE(lw->attn_output, lw->attn_output ? weight_tensor_bytes(c->n_embd, q_dim, lw->type_attn_output) : 0);
        ADD_RANGE(lw->attn_q_norm, lw->attn_q_norm ? weight_tensor_bytes(1, c->head_dim, lw->type_attn_q_norm) : 0);
        ADD_RANGE(lw->attn_k_norm, lw->attn_k_norm ? weight_tensor_bytes(1, c->head_dim, lw->type_attn_k_norm) : 0);
        ADD_RANGE(lw->post_attn_norm, lw->post_attn_norm ? weight_tensor_bytes(1, c->n_embd, lw->type_post_attn_norm) : 0);
        ADD_RANGE(lw->ffn_gate, lw->ffn_gate ? weight_tensor_bytes(c->n_ffn, c->n_embd, lw->type_ffn_gate) : 0);
        ADD_RANGE(lw->ffn_up, lw->ffn_up ? weight_tensor_bytes(c->n_ffn, c->n_embd, lw->type_ffn_up) : 0);
        ADD_RANGE(lw->ffn_down, lw->ffn_down ? weight_tensor_bytes(c->n_embd, c->n_ffn, lw->type_ffn_down) : 0);
    }

    /* Sort ranges by start address (simple insertion sort, N is small) */
    for (int i = 1; i < n_ranges; i++) {
        const uint8_t *s = ranges_start[i];
        const uint8_t *e = ranges_end[i];
        size_t sz = ranges_size[i];
        int j = i - 1;
        while (j >= 0 && ranges_start[j] > s) {
            ranges_start[j+1] = ranges_start[j];
            ranges_end[j+1] = ranges_end[j];
            ranges_size[j+1] = ranges_size[j];
            j--;
        }
        ranges_start[j+1] = s;
        ranges_end[j+1] = e;
        ranges_size[j+1] = sz;
    }

    /* Merge overlapping/adjacent ranges */
    int merged = 1;
    for (int i = 1; i < n_ranges; i++) {
        if ((const uint8_t *)ranges_start[i] <= (const uint8_t *)ranges_end[merged-1]) {
            /* Overlapping or adjacent - extend */
            if ((const uint8_t *)ranges_end[i] > (const uint8_t *)ranges_end[merged-1])
                ranges_end[merged-1] = ranges_end[i];
        } else {
            /* Gap - start new range */
            ranges_start[merged] = ranges_start[i];
            ranges_end[merged] = ranges_end[i];
            merged++;
        }
    }

    /* Clamp range ends to the mmap boundary of the corresponding split.
     * page_align_up can push the end past the file size when the last
     * tensor in a split is near EOF. */
    for (int i = 0; i < merged; i++) {
        /* Find which split this range belongs to */
        for (int si = 0; si < m->n_splits; si++) {
            const uint8_t *s_start = (const uint8_t *)m->splits[si].mmap_addr;
            const uint8_t *s_end = s_start + m->splits[si].mmap_size;
            const uint8_t *s_end_aligned = (const uint8_t *)(((uintptr_t)s_end + 4095) & ~(uintptr_t)4095);
            if (ranges_start[i] >= s_start && ranges_start[i] < s_end) {
                if ((const uint8_t *)ranges_end[i] > s_end_aligned)
                    ranges_end[i] = s_end_aligned;
                break;
            }
        }
    }

    /* On Windows, try to acquire SE_LOCK_MEMORY_NAME privilege.
     * Without it, VirtualLock fails with ERROR_WORKING_SET_QUOTA (1453)
     * because the default working set quota is far too small. */
#ifdef _WIN32
    {
        BOOL got_lock_priv = FALSE;
        HANDLE hToken;
        if (OpenProcessToken(GetCurrentProcess(), TOKEN_ADJUST_PRIVILEGES | TOKEN_QUERY, &hToken)) {
            TOKEN_PRIVILEGES tp;
            tp.PrivilegeCount = 1;
            if (LookupPrivilegeValueA(NULL, SE_LOCK_MEMORY_NAME, &tp.Privileges[0].Luid)) {
                tp.Privileges[0].Attributes = SE_PRIVILEGE_ENABLED;
                AdjustTokenPrivileges(hToken, FALSE, &tp, sizeof(tp), NULL, NULL);
                if (GetLastError() == ERROR_SUCCESS)
                    got_lock_priv = TRUE;
            }
            CloseHandle(hToken);
        }
        /* If we got the privilege, VirtualLock will work. Otherwise, increase
         * the working set quota as a fallback so VirtualLock doesn't fail with
         * ERROR_WORKING_SET_QUOTA. SetProcessWorkingSetSize with 0x7FFFFFFF
         * means "no limit from Windows" - the OS still respects physical memory. */
        if (!got_lock_priv) {
            /* Without SE_LOCK_MEMORY_NAME VirtualLock is capped by the process's
             * working set: the 0x7FFFFFFF "no limit" sentinel only lets ~1-2 GB
             * be locked (measured: 1 GB ok, 2 GB ERROR_WORKING_SET_QUOTA 1453).
             * SetProcessWorkingSetSize(min, max) with explicit sizes raises the
             * cap without any privilege (measured: 20 GB locked with a 24 GB
             * working set on the 86 GB box).  max must be >= the total locked,
             * min large enough for the OS to keep the pages in the working set:
             * size both to the --mem budget plus slack. */
            SIZE_T ws = (SIZE_T)mem_bytes + ((SIZE_T)512 << 20);
            if (!SetProcessWorkingSetSize(GetCurrentProcess(), ws, ws)) {
                SIZE_T cur = ws;
                (void)cur;
                fprintf(stderr, "Lock: SetProcessWorkingSetSize(%.1f GB) failed (error %lu)\n",
                        (double)ws / (1024.0 * 1024.0 * 1024.0), (unsigned long)GetLastError());
            }
        }
    }
#endif

    /* Call mlock on each merged range */
    size_t total_locked = 0;
    for (int i = 0; i < merged; i++) {
        size_t sz = (size_t)((const uint8_t *)ranges_end[i] - (const uint8_t *)ranges_start[i]);
#ifdef _WIN32
        if (VirtualLock((void *)(const void *)ranges_start[i], sz) == 0) {
            fprintf(stderr, "Lock: VirtualLock failed (error %lu)\n", (unsigned long)GetLastError());
            return 0;
        }
#else
        if (mlock(ranges_start[i], sz) != 0) {
            int err = errno;
            if (err == EACCES)
                fprintf(stderr, "Lock: mlock failed - check RLIMIT_MEMLOCK (ulimit -l)\n");
            else
                fprintf(stderr, "Lock: mlock failed: %s\n", strerror(err));
            return 0;
        }
#endif
        total_locked += sz;
    }

    m->locked_layers = layers_locked;
    fprintf(stderr, "Lock: pinned %.1f MB (layers 0..%d of %d)\n",
            (double)total_locked / (1024.0 * 1024.0),
            layers_locked - 1, c->n_layers - 1);
    return layers_locked;
}
#undef ADD_RANGE
#undef NR_MAX
#endif /* !_WIN32 && !PICOLM_DOS */

/* Unlock previously pinned weight layers. */
int model_unlock_layers(model_t *m) {
#ifdef PICOLM_DOS
    (void)m;
    return 0;
}
#else
    if (m->locked_layers == 0) return 0;

    const model_config_t *c = &m->config;

    /* Re-compute the ranges (same logic as lock, then munmap) */
    int n_ranges = 0;
    const uint8_t *ranges_start[1024];
    const uint8_t *ranges_end[1024];
    #define NR_MAX 1024
    #define ADD_RANGE(ptr, sz) do { \
        size_t _sz = (sz); \
        if (ptr && _sz > 0 && n_ranges < NR_MAX) { \
            ranges_start[n_ranges] = page_align_down(ptr); \
            ranges_end[n_ranges] = page_align_up((const uint8_t *)ptr + _sz); \
            n_ranges++; \
        } \
    } while(0)

    ADD_RANGE(m->weights.token_embd, weight_tensor_bytes(c->vocab_size, c->n_embd, m->weights.type_token_embd));
    ADD_RANGE(m->weights.output_norm, weight_tensor_bytes(1, c->n_embd, m->weights.type_output_norm));
    if (m->weights.output && m->weights.output != m->weights.token_embd)
        ADD_RANGE(m->weights.output, weight_tensor_bytes(c->n_embd, c->vocab_size, m->weights.type_output));

    int q_dim = c->n_heads * c->head_dim;
    int kv_dim = c->n_kv_heads * c->head_dim;
    for (int l = 0; l < m->locked_layers; l++) {
        if (c->is_glm5) {
            pin_range_t pr[48];
            const int np = glm5_layer_ranges(m, l, pr, (int)(sizeof pr / sizeof pr[0]));
            for (int i = 0; i < np; i++) ADD_RANGE(pr[i].ptr, pr[i].bytes);
            continue;
        }
        const layer_weights_t *lw = &m->weights.layers[l];
        ADD_RANGE(lw->attn_norm, lw->attn_norm ? weight_tensor_bytes(1, c->n_embd, lw->type_attn_norm) : 0);
        ADD_RANGE(lw->attn_q, lw->attn_q ? weight_tensor_bytes(q_dim, c->n_embd, lw->type_attn_q) : 0);
        ADD_RANGE(lw->attn_k, lw->attn_k ? weight_tensor_bytes(kv_dim, c->n_embd, lw->type_attn_k) : 0);
        ADD_RANGE(lw->attn_v, lw->attn_v ? weight_tensor_bytes(kv_dim, c->n_embd, lw->type_attn_v) : 0);
        ADD_RANGE(lw->attn_output, lw->attn_output ? weight_tensor_bytes(c->n_embd, q_dim, lw->type_attn_output) : 0);
        ADD_RANGE(lw->attn_q_norm, lw->attn_q_norm ? weight_tensor_bytes(1, c->head_dim, lw->type_attn_q_norm) : 0);
        ADD_RANGE(lw->attn_k_norm, lw->attn_k_norm ? weight_tensor_bytes(1, c->head_dim, lw->type_attn_k_norm) : 0);
        ADD_RANGE(lw->post_attn_norm, lw->post_attn_norm ? weight_tensor_bytes(1, c->n_embd, lw->type_post_attn_norm) : 0);
        ADD_RANGE(lw->ffn_gate, lw->ffn_gate ? weight_tensor_bytes(c->n_ffn, c->n_embd, lw->type_ffn_gate) : 0);
        ADD_RANGE(lw->ffn_up, lw->ffn_up ? weight_tensor_bytes(c->n_ffn, c->n_embd, lw->type_ffn_up) : 0);
        ADD_RANGE(lw->ffn_down, lw->ffn_down ? weight_tensor_bytes(c->n_embd, c->n_ffn, lw->type_ffn_down) : 0);
    }

    /* Merge */
    for (int i = 1; i < n_ranges; i++) {
        const uint8_t *s = ranges_start[i], *e = ranges_end[i];
        int j = i - 1;
        while (j >= 0 && ranges_start[j] > s) {
            ranges_start[j+1] = ranges_start[j];
            ranges_end[j+1] = ranges_end[j];
            j--;
        }
        ranges_start[j+1] = s; ranges_end[j+1] = e;
    }
    int merged = 1;
    for (int i = 1; i < n_ranges; i++) {
        if ((const uint8_t *)ranges_start[i] <= (const uint8_t *)ranges_end[merged-1]) {
            if ((const uint8_t *)ranges_end[i] > (const uint8_t *)ranges_end[merged-1])
                ranges_end[merged-1] = ranges_end[i];
        } else {
            ranges_start[merged] = ranges_start[i];
            ranges_end[merged] = ranges_end[i];
            merged++;
        }
    }

    /* Clamp to mmap boundary (same as lock path) */
    const uint8_t *munlock_mmap_end = (const uint8_t *)m->mmap_addr + m->mmap_size;
    munlock_mmap_end = (const uint8_t *)(((uintptr_t)munlock_mmap_end + 4095) & ~(uintptr_t)4095);
    for (int i = 0; i < merged; i++) {
        if ((const uint8_t *)ranges_end[i] > munlock_mmap_end)
            ranges_end[i] = munlock_mmap_end;
    }

    size_t total_unlocked = 0;
    for (int i = 0; i < merged; i++) {
        size_t sz = (size_t)((const uint8_t *)ranges_end[i] - (const uint8_t *)ranges_start[i]);
#ifdef _WIN32
        VirtualUnlock((void *)(const void *)ranges_start[i], sz);
#else
        munlock(ranges_start[i], sz);
#endif
        total_unlocked += sz;
    }

    m->locked_layers = 0;
    fprintf(stderr, "Unlock: released %.1f MB\n", (double)total_unlocked / (1024.0 * 1024.0));
    return 0;
}
#endif

/* ================================================================
 * Batched GPT-2 prefill
 * ================================================================ */
static float *model_forward_prefill_gpt2(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt) {
    (void)interrupt;
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    /* Bounds check: truncate n_tokens if start_pos + n_tokens exceeds max_seq_len */
    if (start_pos + n_tokens > c->max_seq_len) {
        int orig = n_tokens;
        n_tokens = c->max_seq_len - start_pos;
        if (n_tokens <= 0) {
            fprintf(stderr, "WARN: prefill_gpt2 start_pos=%d >= max_seq_len=%d, skipping\n",
                    start_pos, c->max_seq_len);
            return s->logits;
        }
        fprintf(stderr, "WARN: prefill_gpt2 truncating %d->%d tokens (start_pos=%d, max_seq_len=%d)\n",
                orig, n_tokens, start_pos, c->max_seq_len);
    }

    int dim = c->n_embd;
    int n_ffn = c->n_ffn;
    int n_heads = c->n_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = dim; /* GPT-2: no GQA */
    int seq_len = c->max_seq_len;
    int max_dim = (q_dim > dim) ? q_dim : dim;

    /* Allocate batch buffers: x, xb, xb2, q(3*dim), k, v, hb */
    size_t bs = (size_t)n_tokens;
    size_t sz = bs * (dim + max_dim + dim + 3 * dim + 2 * kv_dim + n_ffn);
    float *buf = (float *)malloc(sz * sizeof(float));
    if (!buf) { fprintf(stderr, "OOM: GPT-2 prefill batch\n"); exit(1); }
    float *p = buf;
    float *x_batch = p;    p += bs * dim;
    float *xb_batch = p;   p += bs * max_dim;
    float *xb2_batch = p;  p += bs * dim;
    float *q_batch = p;    p += bs * 3 * dim;
    float *k_batch = p;    p += bs * kv_dim;
    float *v_batch = p;    p += bs * kv_dim;
    float *hb_batch = p;   p += bs * n_ffn;

    /* Embedding lookup + positional embeddings */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        size_t pos_row_bytes = w->position_embd ? gguf_type_row_size(w->type_position_embd, dim) : 0;
        for (int bi = 0; bi < n_tokens; bi++) {
            int pos = start_pos + bi;
            const void *embd_row = (const uint8_t *)w->token_embd + (size_t)tokens[bi] * row_bytes;
            dequantize_row(embd_row, x_batch + bi * dim, dim, w->type_token_embd);
            /* Add learned positional embedding */
            if (pos_row_bytes > 0) {
                const void *pos_row = (const uint8_t *)w->position_embd + (size_t)pos * pos_row_bytes;
                float *pos_embd = xb_batch + bi * dim; /* reuse xb_batch as temp */
                dequantize_row(pos_row, pos_embd, dim, w->type_position_embd);
                vec_add(x_batch + bi * dim, pos_embd, dim);
            }
        }
    }

    int n_active_layers = c->n_layers;
    for (int slot = 0; slot < n_active_layers; slot++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            BENCH_LAYER_END(l, 1);
            continue;
        }
#endif

        if (NULL && l == 0) {
            fprintf(stderr, "[CPUL0DBG x_raw][:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                x_batch[0],x_batch[1],x_batch[2],x_batch[3],x_batch[4],x_batch[5],x_batch[6],x_batch[7]);
        }
        /* LayerNorm */
        for (int bi = 0; bi < n_tokens; bi++)
            layernorm(xb_batch + bi * dim, x_batch + bi * dim,
                      s->attn_norm_w[l], s->attn_norm_b[l], dim, c->rms_norm_eps);
        if (l == 0 && getenv("PICOLM_DBG")) {
            fprintf(stderr, "[CPUL0 xb_post_ln][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    xb_batch[(n_tokens-1)*dim], xb_batch[(n_tokens-1)*dim+1],
                    xb_batch[(n_tokens-1)*dim+2], xb_batch[(n_tokens-1)*dim+3]);
        }

        if (NULL && l == 0) {
            fprintf(stderr, "[CPUL0DBG xb_in8][:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                xb_batch[0],xb_batch[1],xb_batch[2],xb_batch[3],xb_batch[4],xb_batch[5],xb_batch[6],xb_batch[7]);
        }
        /* Fused QKV projection (batched): [dim, 3*dim] */
        tensor_set_repacked(m->repack_used[2 + l * 9] ? m->repack_buffers[2 + l * 9] : NULL);
        matmul_batch(q_batch, xb_batch, n_tokens, lw->attn_qkv, dim, 3 * dim, lw->type_attn_qkv);
        tensor_set_repacked(NULL);
        if (NULL && l == 0) {
            fprintf(stderr, "[CPUL0DBG bq8][:8]={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                q_batch[0],q_batch[1],q_batch[2],q_batch[3],q_batch[4],q_batch[5],q_batch[6],q_batch[7]);
        }
        /* Add bias */
        if (lw->attn_qkv_bias) {
            const float *bias = (const float *)lw->attn_qkv_bias;
            for (int bi = 0; bi < n_tokens; bi++) {
                float *q = q_batch + bi * 3 * dim;
                for (int i = 0; i < 3 * dim; i++) q[i] += bias[i];
            }
        }

        /* Split K, V from fused output into compact per-token buffers.
         * Q stays in-place at q_batch[bi*3*dim], but attention will be
         * called with per-token Q pointers (no stride issue for batch_attention).
         * For batch_attention_layer we need stride = dim, so compact Q. */
        {
            /* Copy Q to xb_batch (reuse as compact Q buffer), copy K and V */
            for (int bi = 0; bi < n_tokens; bi++) {
                float *qf = q_batch + bi * 3 * dim;
                memcpy(xb2_batch + bi * dim, qf, dim * sizeof(float));      /* Q */
                memcpy(k_batch + bi * kv_dim, qf + dim, dim * sizeof(float));  /* K */
                memcpy(v_batch + bi * kv_dim, qf + 2 * dim, dim * sizeof(float)); /* V */
            }
        }

        if (NULL && l == 0) {
            fprintf(stderr, "[CPUL0DBG bq][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                xb2_batch[0],xb2_batch[1],xb2_batch[2],xb2_batch[3]);
            fprintf(stderr, "[CPUL0DBG bk][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                k_batch[0],k_batch[1],k_batch[2],k_batch[3]);
            fprintf(stderr, "[CPUL0DBG bv][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                v_batch[0],v_batch[1],v_batch[2],v_batch[3]);
        }

        /* Store K and V in KV cache */
        {
            uint8_t *kcl = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
            uint8_t *vcl = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;
            for (int bi = 0; bi < n_tokens; bi++) {
                int pos = start_pos + bi;
                uint8_t *kp = kcl + (size_t)pos * s->kv_row_size_k;
                uint8_t *vp = vcl + (size_t)pos * s->kv_row_size_v;
                if (s->kv_type_k == KV_CACHE_Q8_0) {
                    quantize_row_q8_0(k_batch + bi * kv_dim, kp, kv_dim);
                } else if (s->kv_type_k == KV_CACHE_Q4_0) {
                    quantize_row_q4_0(k_batch + bi * kv_dim, kp, kv_dim);
                } else if (s->kv_type_k == KV_CACHE_TQ3) {
                    for (int hkv = 0; hkv < n_heads; hkv++) {
                        quantize_row_tq3(k_batch + bi * kv_dim + hkv * head_dim,
                            kp + hkv * s->kv_head_stride_k, head_dim);
                    }
                } else if (s->kv_type_k == KV_CACHE_TQ4) {
                    for (int hkv = 0; hkv < n_heads; hkv++) {
                        quantize_row_tq4(k_batch + bi * kv_dim + hkv * head_dim,
                            kp + hkv * s->kv_head_stride_k, head_dim);
                    }
                } else {
                    uint16_t *kf = (uint16_t *)kp;
                    for (int d2 = 0; d2 < kv_dim; d2++) kf[d2] = fp32_to_fp16(k_batch[bi * kv_dim + d2]);
                }
                if (s->kv_type_v == KV_CACHE_Q8_0) {
                    quantize_row_q8_0(v_batch + bi * kv_dim, vp, kv_dim);
                } else if (s->kv_type_v == KV_CACHE_Q4_0) {
                    quantize_row_q4_0(v_batch + bi * kv_dim, vp, kv_dim);
                } else if (s->kv_type_v == KV_CACHE_TQ3) {
                    for (int hkv = 0; hkv < n_heads; hkv++) {
                        quantize_row_tq3(v_batch + bi * kv_dim + hkv * head_dim,
                            vp + hkv * s->kv_head_stride_v, head_dim);
                    }
                } else if (s->kv_type_v == KV_CACHE_TQ4) {
                    for (int hkv = 0; hkv < n_heads; hkv++) {
                        quantize_row_tq4(v_batch + bi * kv_dim + hkv * head_dim,
                            vp + hkv * s->kv_head_stride_v, head_dim);
                    }
                } else {
                    uint16_t *vf = (uint16_t *)vp;
                    for (int d2 = 0; d2 < kv_dim; d2++) vf[d2] = fp32_to_fp16(v_batch[bi * kv_dim + d2]);
                }
            }
        }

        /* Rotate Q for TQ4 KV cache (WHT forward, block=32) */
        if (s->kv_type_k == KV_CACHE_TQ4) {
            for (int bi = 0; bi < n_tokens; bi++) {
                float *q_pos = xb2_batch + bi * dim;
                for (int h = 0; h < n_heads; h++) {
                    picolm_hadamard_transform(q_pos + h * head_dim, head_dim, TQ4_BLOCK_SIZE);
                }
            }
        }

        /* Attention (batched) - Q is in xb2_batch (compact), output goes to xb_batch */
        memset(xb_batch, 0, (size_t)n_tokens * max_dim * sizeof(float));
        if (NULL && l == 0) {
            fprintf(stderr, "[CPUL0DBG bq][:4]={%.6f,%.6f,%.6f,%.6f}\n", xb2_batch[0],xb2_batch[1],xb2_batch[2],xb2_batch[3]);
        }
        {
            batch_attention_layer(xb_batch, xb2_batch,
                                  s->key_cache + (size_t)l * seq_len * s->kv_row_size_k,
                                  s->val_cache + (size_t)l * seq_len * s->kv_row_size_v,
                                  n_tokens, start_pos,
                                  n_heads, n_heads, head_dim,
                                  dim, s->kv_type_k, s->kv_type_v,
                                  s->kv_row_size_k, s->kv_row_size_v,
                                  s->kv_head_stride_k, s->kv_head_stride_v,
                                  1.0f / sqrtf((float)head_dim),
                                  0 /* GPT-2 has no SWA layers */);
        }
        /* Debug: dump Q for last token, head 0, layer 0 */
        if (l == 0 && getenv("PICOLM_DBG")) {
            int lt = n_tokens - 1;
            int q_off = lt * dim + 0 * head_dim;  /* head 0 */
            fprintf(stderr, "[CPUL0 Q_t3_h0][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    xb2_batch[q_off], xb2_batch[q_off+1], xb2_batch[q_off+2], xb2_batch[q_off+3]);
            fprintf(stderr, "[CPUL0 attn_out][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    xb_batch[lt*dim], xb_batch[lt*dim+1], xb_batch[lt*dim+2], xb_batch[lt*dim+3]);
        }

        /* Output projection (batched) */
        /* Debug: dump attention output for layer 0, last token */
        if (NULL && l == 0) {
            int lt = n_tokens - 1;
            fprintf(stderr, "[CPUDBG attn_out L0][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    xb_batch[lt*dim], xb_batch[lt*dim+1], xb_batch[lt*dim+2], xb_batch[lt*dim+3]);
            /* After output projection + bias + residual */
            fprintf(stderr, "[CPUDBG post_outproj L0][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    xb_batch[(lt)*dim] /* will be overwritten by output proj */,
                    xb_batch[(lt)*dim+1], xb_batch[(lt)*dim+2], xb_batch[(lt)*dim+3]);
        }
        tensor_set_repacked(m->repack_used[5 + l * 9] ? m->repack_buffers[5 + l * 9] : NULL);
        matmul_batch(xb2_batch, xb_batch, n_tokens, lw->attn_output, q_dim, dim, lw->type_attn_output);
        tensor_set_repacked(NULL);
        /* Add bias */
        if (lw->attn_output_bias) {
            const float *bias = (const float *)lw->attn_output_bias;
            for (int bi = 0; bi < n_tokens; bi++) {
                float *xb = xb2_batch + bi * dim;
                for (int i = 0; i < dim; i++) xb[i] += bias[i];
            }
        }
        /* Residual: x += attn_out */
        for (int bi = 0; bi < n_tokens; bi++) {
            float *a = x_batch + bi * dim, *b = xb2_batch + bi * dim;
            for (int d2 = 0; d2 < dim; d2++) a[d2] += b[d2];
        }
        if (l == 0 && getenv("PICOLM_DBG")) {
            fprintf(stderr, "[CPUL0 bx_post_attn][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    x_batch[(n_tokens-1)*dim], x_batch[(n_tokens-1)*dim+1],
                    x_batch[(n_tokens-1)*dim+2], x_batch[(n_tokens-1)*dim+3]);
        }

        /* FFN LayerNorm */
        for (int bi = 0; bi < n_tokens; bi++)
            layernorm(xb_batch + bi * dim, x_batch + bi * dim,
                      s->post_attn_norm_w[l], s->post_attn_norm_b[l], dim, c->rms_norm_eps);

        /* FFN up (batched): [dim, n_ffn] */
        tensor_set_repacked(m->repack_used[8 + l * 9] ? m->repack_buffers[8 + l * 9] : NULL);
        matmul_batch(hb_batch, xb_batch, n_tokens, lw->ffn_up, dim, n_ffn, lw->type_ffn_up);
        tensor_set_repacked(NULL);
        /* Add bias */
        if (lw->ffn_up_bias) {
            const float *bias = (const float *)lw->ffn_up_bias;
            for (int bi = 0; bi < n_tokens; bi++) {
                float *hb = hb_batch + bi * n_ffn;
                for (int i = 0; i < n_ffn; i++) hb[i] += bias[i];
            }
        }

        /* GELU activation (batched) -- use F32 formula for accuracy (PICOLM_GELU_F32=1) */
        for (int bi = 0; bi < n_tokens; bi++)
            gelu(hb_batch + bi * n_ffn, n_ffn);

        /* FFN down (batched): [n_ffn, dim] */
        tensor_set_repacked(m->repack_used[7 + l * 9] ? m->repack_buffers[7 + l * 9] : NULL);
        matmul_batch(xb_batch, hb_batch, n_tokens, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
        tensor_set_repacked(NULL);
        /* Debug: dump CPU FFN down output for layer 0 */
        /* Add bias */
        if (lw->ffn_down_bias) {
            const float *bias = (const float *)lw->ffn_down_bias;
            for (int bi = 0; bi < n_tokens; bi++) {
                float *xb = xb_batch + bi * dim;
                for (int i = 0; i < dim; i++) xb[i] += bias[i];
            }
        }
        /* Residual: x += ffn_out */
        for (int bi = 0; bi < n_tokens; bi++) {
            float *a = x_batch + bi * dim, *b = xb_batch + bi * dim;
            for (int d2 = 0; d2 < dim; d2++) a[d2] += b[d2];
        }
        if (l == 0 && getenv("PICOLM_DBG")) {
            fprintf(stderr, "[CPUL0 x_post_ffn][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    x_batch[(n_tokens-1)*dim], x_batch[(n_tokens-1)*dim+1],
                    x_batch[(n_tokens-1)*dim+2], x_batch[(n_tokens-1)*dim+3]);
        }
#ifdef PICOLM_VIZ
        viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
#endif
        if (_PICOLM_DBG_RUNTIME && (l < 3 || l == c->n_layers - 1)) {
            fprintf(stderr, "[CPU PFX l=%d] bx_last[:4]={%.6f,%.6f,%.6f,%.6f}\n",
                    l, x_batch[(n_tokens-1)*dim], x_batch[(n_tokens-1)*dim+1],
                    x_batch[(n_tokens-1)*dim+2], x_batch[(n_tokens-1)*dim+3]);
        }
        BENCH_LAYER_END(l, 1);
    }

    /* Final LayerNorm */
    layernorm(s->x, x_batch + (n_tokens - 1) * dim,
              s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);

    /* Debug: dump GPT-2 CPU final hidden state */
    if (getenv("PICOLM_DBG")) {
        double cr=0; for(int _i=0;_i<dim;_i++){float a=s->x[_i];cr+=a*a;}
        fprintf(stderr,"[CPU GPT2 s->x][:4]={%.6f,%.6f,%.6f,%.6f} rms=%.6f\n",
                s->x[0],s->x[1],s->x[2],s->x[3],sqrtf(cr/dim));
    }
    if (getenv("PICOLM_DBG_KV")) {
        /* Dump CPU KV cache layer 0, position 0, first 8 F16 values */
        uint16_t *k0 = (uint16_t *)(s->key_cache);
        uint16_t *v0 = (uint16_t *)(s->val_cache);
        fprintf(stderr, "[CPU KV l=0 p=0] K[0:8]={0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x}\n",
                k0[0],k0[1],k0[2],k0[3],k0[4],k0[5],k0[6],k0[7]);
        fprintf(stderr, "[CPU KV l=0 p=0] V[0:8]={0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x,0x%04x}\n",
                v0[0],v0[1],v0[2],v0[3],v0[4],v0[5],v0[6],v0[7]);
    }
    /* Output projection -> logits */
    tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
    matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    tensor_set_repacked(NULL);

    if (getenv("PICOLM_DBG_LOGITS")) {
        int top_idx[5] = {0,0,0,0,0};
        float top_val[5] = {-1e30f,-1e30f,-1e30f,-1e30f,-1e30f};
        for (int i = 0; i < c->vocab_size; i++) {
            for (int j = 0; j < 5; j++) {
                if (s->logits[i] > top_val[j]) {
                    for (int k = 4; k > j; k--) {
                        top_val[k] = top_val[k-1];
                        top_idx[k] = top_idx[k-1];
                    }
                    top_val[j] = s->logits[i];
                    top_idx[j] = i;
                    break;
                }
            }
        }
        fprintf(stderr, "[CPU PREFILL LOGITS] top5: %d(%f) %d(%f) %d(%f) %d(%f) %d(%f)\n",
                top_idx[0], top_val[0], top_idx[1], top_val[1],
                top_idx[2], top_val[2], top_idx[3], top_val[3],
                top_idx[4], top_val[4]);
    }

    free(buf);
    return s->logits;
}

/* ---- Parallel element-wise helpers for batched prefill ---- */

typedef struct {
    float *hb, *hb2;
    int n_ffn;
} silu_mul_ctx_t;

static void silu_mul_task(int idx, void *ctxp) {
    silu_mul_ctx_t *ctx = (silu_mul_ctx_t *)ctxp;
    /* Fused: out = silu(gate) * up, one pass instead of silu + mul. */
    silu_mul(ctx->hb + (size_t)idx * ctx->n_ffn,
             ctx->hb + (size_t)idx * ctx->n_ffn,
             ctx->hb2 + (size_t)idx * ctx->n_ffn, ctx->n_ffn);
}

typedef struct {
    float *hb, *hb2;
    int n_ffn;
} gelu_mul_ctx_t;

static void gelu_mul_task(int idx, void *ctxp) {
    gelu_mul_ctx_t *ctx = (gelu_mul_ctx_t *)ctxp;
    float *hb = ctx->hb + (size_t)idx * ctx->n_ffn;
    gelu(hb, ctx->n_ffn);
    elemwise_mul(hb, hb, ctx->hb2 + (size_t)idx * ctx->n_ffn, ctx->n_ffn);
}

typedef struct {
    float *out, *x;
    const float *w;
    int dim;
    float eps;
} batch_rmsnorm_ctx_t;

static void batch_rmsnorm_task(int idx, void *ctxp) {
    batch_rmsnorm_ctx_t *ctx = (batch_rmsnorm_ctx_t *)ctxp;
    rmsnorm(ctx->out + (size_t)idx * ctx->dim, ctx->x + (size_t)idx * ctx->dim,
            ctx->w, ctx->dim, ctx->eps);
}

typedef struct {
    float *a, *b;
    int dim;
} batch_add_ctx_t;

static void batch_add_task(int idx, void *ctxp) {
    batch_add_ctx_t *ctx = (batch_add_ctx_t *)ctxp;
    float *a = ctx->a + (size_t)idx * ctx->dim;
    float *b = ctx->b + (size_t)idx * ctx->dim;
    for (int d2 = 0; d2 < ctx->dim; d2++) a[d2] += b[d2];
}

/* ---- SenseNova mHC batched-prefill tasks ----
 * Router finish: raw8[t][8] (GEMM output, no rms/bias) -> gates[t][8]
 * (in place, 6 used) + branch[t] = pre0*a[t] + pre1*b[t]. One token per
 * task; the sinkhorn/sigmoid math is shared with the decode path via
 * mhc_route_finish() (model_sensenova.c) so the two paths cannot drift. */
typedef struct {
    float *branch, *gates;
    const float *a, *b, *raw8, *bias;
    int dim;
} mhc_route_ctx_t;

static void mhc_route_task(int idx, void *ctxp) {
    mhc_route_ctx_t *ctx = (mhc_route_ctx_t *)ctxp;
    mhc_route_finish(ctx->branch + (size_t)idx * ctx->dim,
                     ctx->gates + (size_t)idx * 8,
                     ctx->a + (size_t)idx * ctx->dim,
                     ctx->b + (size_t)idx * ctx->dim,
                     ctx->raw8 + (size_t)idx * 8,
                     ctx->bias, ctx->dim);
}

/* Merge: a' = m00*a + m01*b + post0*y; b' = m10*a + m11*b + post1*y.
 * a == x_batch row, b == strb row (both updated in place), y == sublayer
 * output row (xb2_batch). When avg_exit is set (kind-2 exit block) the
 * streams are additionally averaged into a, matching the decode path. */
typedef struct {
    float *a, *b;
    const float *y, *gates;
    int dim, avg_exit;
} mhc_merge_ctx_t;

static void mhc_merge_task(int idx, void *ctxp) {
    mhc_merge_ctx_t *ctx = (mhc_merge_ctx_t *)ctxp;
    float *a = ctx->a + (size_t)idx * ctx->dim;
    float *b = ctx->b + (size_t)idx * ctx->dim;
    mhc_merge_rows(a, b, a, b, ctx->y + (size_t)idx * ctx->dim,
                   ctx->gates + (size_t)idx * 8, ctx->dim);
    if (ctx->avg_exit)
        for (int d2 = 0; d2 < ctx->dim; d2++) a[d2] = 0.5f * (a[d2] + b[d2]);
}

/* Per-token RoPE + KV-cache store for batched prefill (CPU path). Mirrors the serial loop in
 * model_forward_prefill token for token: tokens are independent here (each writes its own Q/K/V
 * rows and its own KV cache row), so the loop runs on the thread pool instead of the main thread.
 * rope(), the Hadamard transform and the row quantizers keep no shared state. */
typedef struct {
    run_state_t *s;
    const model_config_t *c;
    const float *qnw, *knw;           /* Qwen3 Q/K norm weights or NULL */
    float *q_batch, *k_batch, *v_batch;
    uint8_t *kcl, *vcl;
    int start_pos, q_dim, kv_dim, head_dim, n_heads, n_kv_heads, rope_half;
} batch_rope_kv_ctx_t;

static void batch_rope_kv_task(int bi, void *ctxp) {
    const batch_rope_kv_ctx_t *x = (const batch_rope_kv_ctx_t *)ctxp;
    run_state_t *s = x->s;
    const model_config_t *c = x->c;
    const int head_dim = x->head_dim, n_heads = x->n_heads, n_kv_heads = x->n_kv_heads, kv_dim = x->kv_dim;
    const int pos = x->start_pos + bi;
    float *q_pos = x->q_batch + (size_t)bi * x->q_dim;
    float *k_pos = x->k_batch + (size_t)bi * kv_dim;
    float *v_pos = x->v_batch + (size_t)bi * kv_dim;
    const float *cos_pos = s->rope_cos + (size_t)pos * x->rope_half;
    const float *sin_pos = s->rope_sin + (size_t)pos * x->rope_half;

    if (x->qnw) {
        for (int h = 0; h < n_heads; h++)
            rmsnorm(q_pos + h * head_dim, q_pos + h * head_dim, x->qnw, head_dim, c->rms_norm_eps);
        for (int h = 0; h < n_kv_heads; h++)
            rmsnorm(k_pos + h * head_dim, k_pos + h * head_dim, x->knw, head_dim, c->rms_norm_eps);
    }
    rope(q_pos, k_pos, head_dim, n_heads, n_kv_heads, cos_pos, sin_pos, c->rope_type, x->rope_half);

    uint8_t *kp = x->kcl + (size_t)pos * s->kv_row_size_k;
    uint8_t *vp = x->vcl + (size_t)pos * s->kv_row_size_v;
    if (s->kv_hadamard_k && s->kv_type_k != KV_CACHE_F16)
        for (int hkv = 0; hkv < n_kv_heads; hkv++)
            picolm_hadamard_transform(k_pos + hkv * head_dim, head_dim, s->kv_hadamard_size);
    if (s->kv_type_k == KV_CACHE_Q8_0) quantize_row_q8_0(k_pos, kp, kv_dim);
    else if (s->kv_type_k == KV_CACHE_Q4_0) quantize_row_q4_0(k_pos, kp, kv_dim);
    else if (s->kv_type_k == KV_CACHE_TQ3)
        for (int hkv = 0; hkv < n_kv_heads; hkv++)
            quantize_row_tq3(k_pos + hkv * head_dim, kp + hkv * s->kv_head_stride_k, head_dim);
    else if (s->kv_type_k == KV_CACHE_TQ4)
        for (int hkv = 0; hkv < n_kv_heads; hkv++)
            quantize_row_tq4(k_pos + hkv * head_dim, kp + hkv * s->kv_head_stride_k, head_dim);
    else
        for (int hkv = 0; hkv < n_kv_heads; hkv++) {
            const float *k_head = k_pos + hkv * head_dim;
            uint16_t *kf = (uint16_t *)(kp + hkv * s->kv_head_stride_k);
            for (int d2 = 0; d2 < head_dim; d2++) kf[d2] = fp32_to_fp16(k_head[d2]);
        }
    if (s->kv_hadamard_v && s->kv_type_v != KV_CACHE_F16)
        for (int hkv = 0; hkv < n_kv_heads; hkv++)
            picolm_hadamard_transform(v_pos + hkv * head_dim, head_dim, s->kv_hadamard_size);
    if (s->kv_type_v == KV_CACHE_Q8_0) quantize_row_q8_0(v_pos, vp, kv_dim);
    else if (s->kv_type_v == KV_CACHE_Q4_0) quantize_row_q4_0(v_pos, vp, kv_dim);
    else if (s->kv_type_v == KV_CACHE_TQ3)
        for (int hkv = 0; hkv < n_kv_heads; hkv++)
            quantize_row_tq3(v_pos + hkv * head_dim, vp + hkv * s->kv_head_stride_v, head_dim);
    else if (s->kv_type_v == KV_CACHE_TQ4)
        for (int hkv = 0; hkv < n_kv_heads; hkv++)
            quantize_row_tq4(v_pos + hkv * head_dim, vp + hkv * s->kv_head_stride_v, head_dim);
    else
        for (int hkv = 0; hkv < n_kv_heads; hkv++) {
            const float *v_head = v_pos + hkv * head_dim;
            uint16_t *vf = (uint16_t *)(vp + hkv * s->kv_head_stride_v);
            for (int d2 = 0; d2 < head_dim; d2++) vf[d2] = fp32_to_fp16(v_head[d2]);
        }
}

/* Row-parallel helpers for the rest of the per-layer serial work in batched prefill. */
typedef struct { float *dst; const float *src; size_t dst_stride, src_stride, n; } batch_rowcopy_ctx_t;
static void batch_rowcopy_task(int idx, void *p) {
    const batch_rowcopy_ctx_t *x = (const batch_rowcopy_ctx_t *)p;
    memcpy(x->dst + (size_t)idx * x->dst_stride, x->src + (size_t)idx * x->src_stride, x->n * sizeof(float));
}
typedef struct { float *dst; size_t stride; } batch_rowzero_ctx_t;
static void batch_rowzero_task(int idx, void *p) {
    const batch_rowzero_ctx_t *x = (const batch_rowzero_ctx_t *)p;
    memset(x->dst + (size_t)idx * x->stride, 0, x->stride * sizeof(float));
}
typedef struct { float *x, *a, *f; int dim; } batch_add2_ctx_t;
static void batch_add2_task(int idx, void *p) {
    const batch_add2_ctx_t *c = (const batch_add2_ctx_t *)p;
    float *x = c->x + (size_t)idx * c->dim; const float *a = c->a + (size_t)idx * c->dim, *f = c->f + (size_t)idx * c->dim;
    for (int d2 = 0; d2 < c->dim; d2++) x[d2] += a[d2] + f[d2];
}
/* Reusable compact copy buffer for the attention output (was a malloc/free of n_tokens*q_dim
 * floats per layer: fresh mmap pages faulted in serially on every layer). */
static float *prefill_attn_out_buf(size_t floats) {
    static PICOLM_TLS float *buf; static PICOLM_TLS size_t cap;
    if (cap < floats) { free(buf); buf = (float *)malloc(floats * sizeof(float)); cap = buf ? floats : 0; }
    return buf;
}

/* ---- GPTNeoX (Krake v2) batched prefill ----
 * Same as GPT-2 prefill but:
 * - Has RoPE (partial rotary) instead of learned pos embd
 * - Uses parallel residual
 * - No positional embedding tensor
 */
static float *model_forward_prefill_gptneox(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt) {
    (void)interrupt;
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    /* Bounds check */
    if (start_pos + n_tokens > c->max_seq_len) {
        int orig = n_tokens;
        n_tokens = c->max_seq_len - start_pos;
        if (n_tokens <= 0) {
            fprintf(stderr, "WARN: prefill_gptneox start_pos=%d >= max_seq_len=%d, skipping\n",
                    start_pos, c->max_seq_len);
            return s->logits;
        }
        fprintf(stderr, "WARN: prefill_gptneox truncating %d->%d tokens\n", orig, n_tokens);
    }

    int dim = c->n_embd;
    int n_ffn = c->n_ffn;
    int n_heads = c->n_heads;
    int n_kv_heads = c->n_kv_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int seq_len = c->max_seq_len;
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : head_dim;
    int half_dim = rope_dim / 2;
    int max_dim = (3 * dim > dim) ? 3 * dim : dim;

    /* Allocate batch buffers: x, xb, xb2, q(3*dim), k, v, hb */
    size_t bs = (size_t)n_tokens;
    size_t sz = bs * (dim + max_dim + dim + 3 * dim + 2 * kv_dim + n_ffn);
    float *buf = (float *)malloc(sz * sizeof(float));
    if (!buf) { fprintf(stderr, "OOM: GPTNeoX prefill batch\n"); exit(1); }
    float *p = buf;
    float *x_batch = p;    p += bs * dim;
    float *xb_batch = p;   p += bs * max_dim;
    float *xb2_batch = p;  p += bs * dim;
    float *q_batch = p;    p += bs * 3 * dim;
    float *k_batch = p;    p += bs * kv_dim;
    float *v_batch = p;    p += bs * kv_dim;
    float *hb_batch = p;   p += bs * n_ffn;

    /* Embedding lookup (NO positional embedding) */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        for (int bi = 0; bi < n_tokens; bi++) {
            const void *embd_row = (const uint8_t *)w->token_embd + (size_t)tokens[bi] * row_bytes;
            dequantize_row(embd_row, x_batch + bi * dim, dim, w->type_token_embd);
        }
    }

    int n_active_layers = c->n_layers;
    for (int slot = 0; slot < n_active_layers; slot++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            BENCH_LAYER_END(l, 1);
            continue;
        }
#endif

        /* ---- Attention branch: LayerNorm ---- */
        for (int bi = 0; bi < n_tokens; bi++)
            layernorm(xb_batch + bi * dim, x_batch + bi * dim,
                      s->attn_norm_w[l], s->attn_norm_b[l], dim, c->rms_norm_eps);

        /* Fused QKV projection (batched): [dim, 3*dim] */
        tensor_set_repacked(m->repack_used[2 + l * 9] ? m->repack_buffers[2 + l * 9] : NULL);
        matmul_batch(q_batch, xb_batch, n_tokens, lw->attn_qkv, dim, 3 * dim, lw->type_attn_qkv);
        tensor_set_repacked(NULL);
        /* Add bias */
        if (lw->attn_qkv_bias) {
            const float *bias = (const float *)lw->attn_qkv_bias;
            for (int bi = 0; bi < n_tokens; bi++) {
                float *q = q_batch + bi * 3 * dim;
                for (int i = 0; i < 3 * dim; i++) q[i] += bias[i];
            }
        }

        /* Split Q, K, V from fused output */
        {
            for (int bi = 0; bi < n_tokens; bi++) {
                float *qf = q_batch + bi * 3 * dim;
                memcpy(xb2_batch + bi * dim, qf, dim * sizeof(float));
                memcpy(k_batch + bi * kv_dim, qf + dim, kv_dim * sizeof(float));
                memcpy(v_batch + bi * kv_dim, qf + 2 * dim, kv_dim * sizeof(float));
            }
        }

        /* Per-position RoPE and KV cache store */
        {
            uint8_t *kcl = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
            uint8_t *vcl = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;
            for (int bi = 0; bi < n_tokens; bi++) {
                int pos = start_pos + bi;
                float *q_pos = xb2_batch + bi * dim;
                float *k_pos = k_batch + bi * kv_dim;
                float *v_pos = v_batch + bi * kv_dim;

                /* Apply RoPE */
                rope(q_pos, k_pos, head_dim, n_heads, n_kv_heads,
                     s->rope_cos + (size_t)pos * half_dim,
                     s->rope_sin + (size_t)pos * half_dim,
                     c->rope_type, half_dim);

                /* Store K */
                uint8_t *kp = kcl + (size_t)pos * s->kv_row_size_k;
                if (s->kv_type_k == KV_CACHE_Q8_0) {
                    quantize_row_q8_0(k_pos, kp, kv_dim);
                } else if (s->kv_type_k == KV_CACHE_Q4_0) {
                    quantize_row_q4_0(k_pos, kp, kv_dim);
                } else if (s->kv_type_k == KV_CACHE_TQ3) {
                    for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                        quantize_row_tq3(k_pos + hkv * head_dim,
                            kp + hkv * s->kv_head_stride_k, head_dim);
                    }
                } else if (s->kv_type_k == KV_CACHE_TQ4) {
                    for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                        quantize_row_tq4(k_pos + hkv * head_dim,
                            kp + hkv * s->kv_head_stride_k, head_dim);
                    }
                } else {
                    uint16_t *kf = (uint16_t *)kp;
                    for (int d2 = 0; d2 < kv_dim; d2++) kf[d2] = fp32_to_fp16(k_pos[d2]);
                }

                /* Store V */
                uint8_t *vp = vcl + (size_t)pos * s->kv_row_size_v;
                if (s->kv_type_v == KV_CACHE_Q8_0) {
                    quantize_row_q8_0(v_pos, vp, kv_dim);
                } else if (s->kv_type_v == KV_CACHE_Q4_0) {
                    quantize_row_q4_0(v_pos, vp, kv_dim);
                } else if (s->kv_type_v == KV_CACHE_TQ3) {
                    for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                        quantize_row_tq3(v_pos + hkv * head_dim,
                            vp + hkv * s->kv_head_stride_v, head_dim);
                    }
                } else if (s->kv_type_v == KV_CACHE_TQ4) {
                    for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                        quantize_row_tq4(v_pos + hkv * head_dim,
                            vp + hkv * s->kv_head_stride_v, head_dim);
                    }
                } else {
                    uint16_t *vf = (uint16_t *)vp;
                    for (int d2 = 0; d2 < kv_dim; d2++) vf[d2] = fp32_to_fp16(v_pos[d2]);
                }
            }
        }

        /* Rotate Q for TQ4 */
        if (s->kv_type_k == KV_CACHE_TQ4) {
            for (int bi = 0; bi < n_tokens; bi++) {
                float *q_pos = xb2_batch + bi * dim;
                for (int h = 0; h < n_heads; h++) {
                    picolm_hadamard_transform(q_pos + h * head_dim, head_dim, TQ4_BLOCK_SIZE);
                }
            }
        }

        /* Attention (batched) - Q is in xb2_batch (compact), output to xb_batch */
        memset(xb_batch, 0, (size_t)n_tokens * max_dim * sizeof(float));
        {
            batch_attention_layer(xb_batch, xb2_batch,
                                  s->key_cache + (size_t)l * seq_len * s->kv_row_size_k,
                                  s->val_cache + (size_t)l * seq_len * s->kv_row_size_v,
                                  n_tokens, start_pos,
                                  n_heads, n_kv_heads, head_dim,
                                  dim, s->kv_type_k, s->kv_type_v,
                                  s->kv_row_size_k, s->kv_row_size_v,
                                  s->kv_head_stride_k, s->kv_head_stride_v,
                                  1.0f / sqrtf((float)head_dim),
                                  0 /* GPTNeoX has no SWA */);
        }

        /* Output projection (batched) */
        tensor_set_repacked(m->repack_used[5 + l * 9] ? m->repack_buffers[5 + l * 9] : NULL);
        matmul_batch(xb2_batch, xb_batch, n_tokens, lw->attn_output, q_dim, dim, lw->type_attn_output);
        tensor_set_repacked(NULL);
        if (lw->attn_output_bias) {
            const float *bias = (const float *)lw->attn_output_bias;
            for (int bi = 0; bi < n_tokens; bi++) {
                float *xb = xb2_batch + bi * dim;
                for (int i = 0; i < dim; i++) xb[i] += bias[i];
            }
        }

        /* ---- FFN branch (in parallel): LayerNorm on original x ---- */
        for (int bi = 0; bi < n_tokens; bi++)
            layernorm(xb_batch + bi * dim, x_batch + bi * dim,
                      s->post_attn_norm_w[l], s->post_attn_norm_b[l], dim, c->rms_norm_eps);

        /* FFN up (batched): [dim, n_ffn] */
        tensor_set_repacked(m->repack_used[8 + l * 9] ? m->repack_buffers[8 + l * 9] : NULL);
        matmul_batch(hb_batch, xb_batch, n_tokens, lw->ffn_up, dim, n_ffn, lw->type_ffn_up);
        tensor_set_repacked(NULL);
        if (lw->ffn_up_bias) {
            const float *bias = (const float *)lw->ffn_up_bias;
            for (int bi = 0; bi < n_tokens; bi++) {
                float *hb = hb_batch + bi * n_ffn;
                for (int i = 0; i < n_ffn; i++) hb[i] += bias[i];
            }
        }

        /* GELU activation (batched) */
        for (int bi = 0; bi < n_tokens; bi++)
            gelu(hb_batch + bi * n_ffn, n_ffn);

        /* FFN down (batched): [n_ffn, dim] */
        tensor_set_repacked(m->repack_used[7 + l * 9] ? m->repack_buffers[7 + l * 9] : NULL);
        matmul_batch(xb_batch, hb_batch, n_tokens, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
        tensor_set_repacked(NULL);
        if (lw->ffn_down_bias) {
            const float *bias = (const float *)lw->ffn_down_bias;
            for (int bi = 0; bi < n_tokens; bi++) {
                float *xb = xb_batch + bi * dim;
                for (int i = 0; i < dim; i++) xb[i] += bias[i];
            }
        }

        /* Parallel residual: x += attn_out + ffn_out */
        for (int bi = 0; bi < n_tokens; bi++) {
            float *x = x_batch + bi * dim;
            float *attn = xb2_batch + bi * dim;
            float *ffn = xb_batch + bi * dim;
            for (int i = 0; i < dim; i++) {
                x[i] = x[i] + attn[i] + ffn[i];
            }
        }

        /* Per-layer residual dump, same format as the generic path and the GPU,
         * so the batched GPT-2/Spark prefill can be diffed layer by layer. */
        if (cpu_layer_dbg_pos >= 0 && l < cpu_layer_dbg_n) {
            int bi = cpu_layer_dbg_pos - start_pos;
            if (bi >= 0 && bi < n_tokens) {
                const float *x = x_batch + bi * dim;
                fprintf(stderr, "[LNDBG] CPU l=%d pos=%d x={%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f,%.6f}\n",
                        l, cpu_layer_dbg_pos, x[0],x[1],x[2],x[3],x[4],x[5],x[6],x[7]);
            }
        }

#ifdef PICOLM_VIZ
        viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
#endif
        BENCH_LAYER_END(l, 1);
    }

    /* Final LayerNorm (last token) */
    layernorm(s->x, x_batch + (n_tokens - 1) * dim,
              s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);
    (void)m;  /* suppress unused */

    /* Output projection -> logits */
    tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
    matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    tensor_set_repacked(NULL);

    free(buf);
    return s->logits;
}

/* ================================================================
 * Batched attention for prefill: computes attention for all tokens
 * and all heads in a single batched operation per layer.
 *
 * Replaces the per-token attention_head() loop with:
 *   1. K@Q^T: batched score computation per head
 *   2. Causal mask + softmax per score row
 *   3. V@softmax: batched weighted V accumulation
 *
 * GQA: each Q head h maps to KV head h/kv_mul.
 * Batch prefill: all prompt tokens processed at once.
 * Projection matmuls batched (weights read once). Attention batched.
 * ================================================================ */

/* ================================================================
 * Spark-X2.5 batched prefill (M4)
 *
 * Batched version of model_forward_spark25. Uses matmul_batch for
 * all projections, batch_attention_layer for attention, and per-token
 * loops for RMSNorm, RoPE, KV cache store, gate sigmoid, and GeGLU.
 * ================================================================ */
static float *model_forward_prefill_spark25(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt) {
    (void)interrupt;
    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;

    /* Bounds check */
    if (start_pos + n_tokens > c->max_seq_len) {
        int orig = n_tokens;
        n_tokens = c->max_seq_len - start_pos;
        if (n_tokens <= 0) {
            fprintf(stderr, "WARN: prefill_spark25 start_pos=%d >= max_seq_len=%d, skipping\n",
                    start_pos, c->max_seq_len);
            return s->logits;
        }
        fprintf(stderr, "WARN: prefill_spark25 truncating %d->%d tokens\n", orig, n_tokens);
    }

    int dim = c->n_embd;
    int n_ffn = c->n_ffn;
    int n_heads = c->n_heads;
    int n_kv_heads = c->n_kv_heads;
    int head_dim = c->head_dim;
    int q_dim = n_heads * head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int qkv_dim = q_dim + kv_dim + kv_dim;
    int seq_len = c->max_seq_len;
    int rope_dim = (c->rope_dim > 0) ? c->rope_dim : c->head_dim;
    int half_dim = rope_dim / 2;
    int rope_dim_swa = c->rope_dim_swa > 0 ? c->rope_dim_swa : rope_dim;
    int swa_half_dim = rope_dim_swa / 2;

    /* Batch buffers: x, xb (RMSNorm output / matmul I/O), xb2 (attn_inp copy / output proj),
     * q (fused QKV), hb (gate), hb2 (up), spark_gate
     * xb_batch uses stride dim everywhere: RMSNorm writes dim, matmul_batch reads/writes dim.
     * Allocate at max(dim, q_dim) to be safe, but dim is the operative stride. */
    size_t bs = (size_t)n_tokens;
    size_t xb_stride = (size_t)(dim > q_dim ? dim : q_dim);
    size_t sz = bs * (dim + xb_stride + dim + qkv_dim + n_ffn + n_ffn + n_heads);
    float *buf = (float *)malloc(sz * sizeof(float));
    if (!buf) { fprintf(stderr, "OOM: Spark-X2.5 prefill batch\n"); exit(1); }
    float *p = buf;
    float *x_batch = p;      p += bs * dim;
    float *xb_batch = p;     p += bs * xb_stride;
    float *xb2_batch = p;    p += bs * dim;
    float *q_batch = p;      p += bs * qkv_dim;
    float *hb_batch = p;     p += bs * n_ffn;
    float *hb2_batch = p;    p += bs * n_ffn;
    float *spark_gate_batch = p;  p += bs * n_heads;

    /* Embedding lookup */
    {
        size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
        for (int bi = 0; bi < n_tokens; bi++) {
            const void *embd_row = (const uint8_t *)w->token_embd + (size_t)tokens[bi] * row_bytes;
            dequantize_row(embd_row, x_batch + bi * dim, dim, w->type_token_embd);
        }
    }

    PP_BEGIN();
    int n_active_layers = c->n_layers;
    for (int slot = 0; slot < n_active_layers; slot++) {
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

#ifdef PICOLM_VIZ
        if (viz_layer_skip(l)) {
            BENCH_LAYER_END(l, 1);
            continue;
        }
#endif

        int ri = 2 + l * 9;

        /* ---- Attention block ---- */

        /* RMSNorm (batched, threaded across tokens) */
        {
            batch_rmsnorm_ctx_t rctx = { xb_batch, x_batch, s->attn_norm_w[l], dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, batch_rmsnorm_task, &rctx);
        }
        PP_MARK(0);

        /* Save attn_inp for gate (contiguous copy, both stride dim) */
        memcpy(xb2_batch, xb_batch, (size_t)n_tokens * dim * sizeof(float));

        /* Fused QKV projection (batched): [dim, qkv_dim] */
        tensor_set_repacked(m->repack_used[ri] ? m->repack_buffers[ri] : NULL);
        matmul_batch(q_batch, xb_batch, n_tokens, lw->attn_qkv, dim, qkv_dim, lw->type_attn_qkv);
        tensor_set_repacked(NULL);
        PP_MARK(1);

        /* Per-position RoPE and KV cache store */
        {
            int is_swa = c->n_swa_layer[l] > 0;
            int rhalf = is_swa ? swa_half_dim : half_dim;
            const float *cos_base = is_swa ? s->rope_cos_swa : s->rope_cos;
            const float *sin_base = is_swa ? s->rope_sin_swa : s->rope_sin;
            uint8_t *kcl = s->key_cache + (size_t)l * seq_len * s->kv_row_size_k;
            uint8_t *vcl = s->val_cache + (size_t)l * seq_len * s->kv_row_size_v;

            for (int bi = 0; bi < n_tokens; bi++) {
                int pos = start_pos + bi;
                float *qkv = q_batch + bi * qkv_dim;
                float *q_ptr = qkv;
                float *k_ptr = qkv + q_dim;
                float *v_ptr = qkv + q_dim + kv_dim;

                /* Apply RoPE */
                rope(q_ptr, k_ptr, head_dim, n_heads, n_kv_heads,
                     cos_base + (size_t)pos * rhalf,
                     sin_base + (size_t)pos * rhalf,
                     c->rope_type, rhalf);

                /* Store K */
                uint8_t *kp = kcl + (size_t)pos * s->kv_row_size_k;
                if (s->kv_type_k == KV_CACHE_Q8_0) {
                    quantize_row_q8_0(k_ptr, kp, kv_dim);
                } else if (s->kv_type_k == KV_CACHE_Q4_0) {
                    quantize_row_q4_0(k_ptr, kp, kv_dim);
                } else {
                    uint16_t *kf = (uint16_t *)kp;
                    for (int d2 = 0; d2 < kv_dim; d2++) kf[d2] = fp32_to_fp16(k_ptr[d2]);
                }

                /* Store V */
                uint8_t *vp = vcl + (size_t)pos * s->kv_row_size_v;
                if (s->kv_type_v == KV_CACHE_Q8_0) {
                    quantize_row_q8_0(v_ptr, vp, kv_dim);
                } else if (s->kv_type_v == KV_CACHE_Q4_0) {
                    quantize_row_q4_0(v_ptr, vp, kv_dim);
                } else {
                    uint16_t *vf = (uint16_t *)vp;
                    for (int d2 = 0; d2 < kv_dim; d2++) vf[d2] = fp32_to_fp16(v_ptr[d2]);
                }
            }
        }
        PP_MARK(3);

        /* Attention (batched) - extract Q from fused QKV into xb_batch (compact layout).
         * Q is at offset 0 within each QKV row (stride qkv_dim), but batch_attention_layer
         * expects contiguous Q with stride q_dim, so we compact it.
         * xb2_batch holds the saved attn_inp (post-RMSNorm) for the head-wise gate. */
        {
            for (int bi = 0; bi < n_tokens; bi++) {
                memcpy(xb_batch + bi * q_dim, q_batch + bi * qkv_dim, q_dim * sizeof(float));
            }
        }

        /* Batch attention: Q in xb_batch, output to q_batch (reuse, has enough space) */
        memset(q_batch, 0, (size_t)n_tokens * q_dim * sizeof(float));
        {
            int is_swa = c->n_swa_layer[l] > 0;
            batch_attention_layer(q_batch, xb_batch,
                                  s->key_cache + (size_t)l * seq_len * s->kv_row_size_k,
                                  s->val_cache + (size_t)l * seq_len * s->kv_row_size_v,
                                  n_tokens, start_pos,
                                  n_heads, n_kv_heads, head_dim,
                                  q_dim, s->kv_type_k, s->kv_type_v,
                                  s->kv_row_size_k, s->kv_row_size_v,
                                  s->kv_head_stride_k, s->kv_head_stride_v,
                                  1.0f / sqrtf((float)head_dim),
                                  is_swa ? c->n_swa : 0);
        }
        PP_MARK(4);

        /* Head-wise sigmoid gate - use saved attn_inp from xb2_batch */
        tensor_set_repacked(NULL);
        if (pp_on == 1) pp_t = pp_now();
        /* Batched gate matmul: [n_tokens, dim] x [dim, n_heads] -> [n_tokens, n_heads] */
        matmul_batch(spark_gate_batch, xb2_batch, n_tokens, lw->attn_gate, dim, n_heads, lw->type_attn_gate);
        /* Batched sigmoid + per-head scale (vectorised) */
        spark_gate_scale(q_batch, spark_gate_batch, n_tokens, n_heads, head_dim);
        if (pp_on == 1) pp_acc[7] += pp_now() - pp_t;

        /* Output projection (batched): [q_dim, dim] - attn out in q_batch */
        tensor_set_repacked(m->repack_used[ri+3] ? m->repack_buffers[ri+3] : NULL);
        matmul_batch(xb2_batch, q_batch, n_tokens, lw->attn_output, q_dim, dim, lw->type_attn_output);
        tensor_set_repacked(NULL);

        /* Residual: x += attn_out (SIMD vec_add) */
        for (int bi = 0; bi < n_tokens; bi++)
            vec_add(x_batch + bi * dim, xb2_batch + bi * dim, dim);
        PP_MARK(5);

        /* ---- FFN block (GeGLU) ---- */

        /* RMSNorm (batched, threaded across tokens) */
        {
            batch_rmsnorm_ctx_t rctx = { xb_batch, x_batch, s->post_attn_norm_w[l], dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, batch_rmsnorm_task, &rctx);
        }

        /* Gate and Up projections (batched) */
        tensor_set_repacked(m->repack_used[ri+4] ? m->repack_buffers[ri+4] : NULL);
        matmul_batch(hb_batch, xb_batch, n_tokens, lw->ffn_gate, dim, n_ffn, lw->type_ffn_gate);
        tensor_set_repacked(NULL);

        tensor_set_repacked(m->repack_used[ri+6] ? m->repack_buffers[ri+6] : NULL);
        matmul_batch(hb2_batch, xb_batch, n_tokens, lw->ffn_up, dim, n_ffn, lw->type_ffn_up);
        tensor_set_repacked(NULL);

        /* GELU(gate) * up - threaded across tokens */
        {
            gelu_mul_ctx_t gctx = { hb_batch, hb2_batch, n_ffn };
            tensor_parallel_for(n_tokens, gelu_mul_task, &gctx);
        }

        /* Down projection (batched): [n_ffn, dim] */
        tensor_set_repacked(m->repack_used[ri+5] ? m->repack_buffers[ri+5] : NULL);
        matmul_batch(xb_batch, hb_batch, n_tokens, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
        tensor_set_repacked(NULL);

        /* Residual: x += ffn_out (SIMD vec_add) */
        for (int bi = 0; bi < n_tokens; bi++)
            vec_add(x_batch + bi * dim, xb_batch + bi * dim, dim);
        PP_MARK(6);

#ifdef PICOLM_VIZ
        viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
#endif
        BENCH_LAYER_END(l, 1);
    }
    pp_report(n_tokens, n_active_layers);

    /* Final RMSNorm (last token) */
    rmsnorm(s->x, x_batch + (n_tokens - 1) * dim, s->output_norm_w, dim, c->rms_norm_eps);

    /* Output projection -> logits */
    tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
    matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    tensor_set_repacked(NULL);

    free(buf);
    return s->logits;
}

/* ================================================================
 * model_forward_prefill: CPU batched prefill for standard Llama-family
 * models (Qwen, SmolLM, Mistral, etc.)
 *
 * ================================================================ */

static float *model_forward_prefill_range_ex(model_t *m, const int *tokens, int n_tokens, int start_pos,
                                   volatile int *interrupt, int l_lo, int l_hi,
                                   int do_embed, int do_output,
                                   const float *x_in, int x_in_stride, float *x_out,
                                   int all_logits, float *out_logits);

float *model_forward_prefill(model_t *m, const int *tokens, int n_tokens, int start_pos, volatile int *interrupt) {
    return model_forward_prefill_range(m, tokens, n_tokens, start_pos, interrupt,
                                       0, m->config.n_layers - m->config.n_mtp_layers,
                                       1, 1, NULL, 0, NULL);
}

float *model_forward_prefill_range(model_t *m, const int *tokens, int n_tokens, int start_pos,
                                   volatile int *interrupt, int l_lo, int l_hi,
                                   int do_embed, int do_output,
                                   const float *x_in, int x_in_stride, float *x_out) {
    return model_forward_prefill_range_ex(m, tokens, n_tokens, start_pos, interrupt,
                                           l_lo, l_hi, do_embed, do_output,
                                           x_in, x_in_stride, x_out, 0, NULL);
}

int model_forward_prefill_logits(model_t *m, const int *tokens, int n_tokens,
                                 int start_pos, float *out_logits)
{
    if (!m || !tokens || !out_logits || n_tokens <= 0) return -1;
    if (start_pos + n_tokens > m->config.max_seq_len) return -1;
    if (n_tokens == 1) {
        float *l = model_forward(m, tokens[0], start_pos);
        if (!l) return -1;
        memcpy(out_logits, l, (size_t)m->config.vocab_size * sizeof(float));
        return 0;
    }
    /* Architectures whose batched prefill returns only last-position
     * logits: fall back to per-token forwards, which are correct for
     * every position. The standard Llama-family path below handles
     * all_logits natively. */
    if (m->config.is_gemma4 || m->config.is_qwen4 || m->config.is_gemma3n ||
        m->config.is_muse_glimmer || m->config.is_falcon_h1 ||
        m->config.is_hieronymus || m->config.is_daughter ||
        m->config.is_deepseek2 || m->config.is_glm5 || m->config.is_gpt2 ||
        m->config.is_gptneox || m->config.is_spark25 || m->config.is_ergo ||
        m->config.is_deepseek41) {
        for (int i = 0; i < n_tokens; i++) {
            float *l = model_forward(m, tokens[i], start_pos + i);
            if (!l) return -1;
            memcpy(out_logits + (size_t)i * m->config.vocab_size, l,
                   (size_t)m->config.vocab_size * sizeof(float));
        }
        return 0;
    }
    return model_forward_prefill_range_ex(m, tokens, n_tokens, start_pos, NULL,
                                           0, m->config.n_layers - m->config.n_mtp_layers,
                                           1, 1, NULL, 0, NULL, 1, out_logits) != NULL ? 0 : -1;
}

static float *model_forward_prefill_range_ex(model_t *m, const int *tokens, int n_tokens, int start_pos,
                                   volatile int *interrupt, int l_lo, int l_hi,
                                   int do_embed, int do_output,
                                   const float *x_in, int x_in_stride, float *x_out,
                                   int all_logits, float *out_logits) {
    /* Bounds check: truncate n_tokens if start_pos + n_tokens exceeds max_seq_len */
    if (start_pos + n_tokens > m->config.max_seq_len) {
        int orig = n_tokens;
        n_tokens = m->config.max_seq_len - start_pos;
        if (n_tokens <= 0) {
            fprintf(stderr, "WARN: prefill start_pos=%d >= max_seq_len=%d, skipping\n",
                    start_pos, m->config.max_seq_len);
            return m->state.logits;
        }
        fprintf(stderr, "WARN: prefill truncating %d->%d tokens (start_pos=%d, max_seq_len=%d)\n",
                orig, n_tokens, start_pos, m->config.max_seq_len);
    }
    if (m->config.is_gemma4) return gemma4_forward_prefill(m, tokens, n_tokens, start_pos);
    /* CPU attention path: the host KV mirror is lazy, create it now. */
    if (!kv_mirror_ensure(m)) return NULL;

    /* A one-token prefill is a decode step — BUT ONLY when running the full
     * layer range. When called as the CPU tail of a PICOLM_NGL hybrid split
     * (l_lo > 0), delegating to model_forward() would rerun ALL layers from
     * 0 with gpu_ok=1, clobbering the GPU prefill's work and poisoning the
     * CUDA context. In that case, fall through to the batched prefill path
     * which respects l_lo/l_hi. */
    if (n_tokens == 1 && l_lo == 0 && l_hi == m->config.n_layers - m->config.n_mtp_layers) {
        return model_forward(m, tokens[0], start_pos);
    }

    /* Qwen4: batched prefill with HC streams, QSA attention, PLE, MoE.
     * Falls back to per-token for n_tokens==1 (bitwise identity). */
    if (m->config.is_qwen4) {
        g_is_prefill = 1;
        float *ret = model_forward_prefill_qwen4(m, tokens, n_tokens, start_pos, interrupt);
        g_is_prefill = 0;
        return ret;
    }
    /* TODO: Gemma-3n batched prefill not yet implemented -- falls back to per-token forward */
    if (m->config.is_gemma3n) {
        g_is_prefill = 1;
        for (int i = 0; i < n_tokens; i++) {
            if (interrupt && *interrupt) break;
            (void)model_forward(m, tokens[i], start_pos + i);
        }
        g_is_prefill = 0;
        return m->state.logits;
    }
    /* Muse Glimmer 1.5: batched prefill (see model_muse_glimmer.c).
     * PICOLM_MG_NO_BATCH=1 forces the per-token decode loop. */
    if (m->config.is_muse_glimmer) {
        return model_forward_prefill_muse_glimmer(m, tokens, n_tokens, start_pos, interrupt);
    }
    /* Falcon-H1: batched prefill (projections batched; the Mamba2 core
     * runs serially per token -- see model_falconh1.c) */
    if (m->config.is_falcon_h1) {
        return model_forward_prefill_falconh1(m, tokens, n_tokens, start_pos, interrupt);
    }
    /* Hieronymus-2.4M: per-token prefill (the loop + engram make a batched
     * prefill awkward; the model is tiny so per-token is fine). */
    if (m->config.is_hieronymus || m->config.is_daughter) {
        g_is_prefill = 1;
        for (int i = 0; i < n_tokens; i++) {
            if (interrupt && *interrupt) break;
            (void)model_forward(m, tokens[i], start_pos + i);
        }
        g_is_prefill = 0;
        return m->state.logits;
    }
    /* DeepSeek V3 (MLA): batched prefill (projections batched; attention
     * scoring and MoE per-token). PICOLM_DS2_NO_BATCH=1 forces the per-token
     * decode path for output-parity debugging. */
    if (m->config.is_deepseek2) {
        g_is_prefill = 1;
        float *ret = model_forward_prefill_deepseek2(m, tokens, n_tokens, start_pos, interrupt);
        g_is_prefill = 0;
        return ret;
    }

    /* SenseNova-Loop: batched prefill lives in model_forward_prefill_range
     * (mHC route/merge batched; GDN cores per-token via mhc_sublayer_only).
     * PICOLM_MHC_TOKENWISE=1 forces the mHC layer bodies through the decode
     * path (sensenova_layer) for output-parity debugging. */

    /* GLM-5: batched prefill (KDA projections batched, sequential KDA tail,
     * per-token MLA). Falls back to the per-token path if the prefill arena
     * is missing or the chunk size is exceeded. */
    if (m->config.is_glm5) {
        g_is_prefill = 1;
        float *ret = model_forward_prefill_glm5(m, tokens, n_tokens, start_pos, interrupt);
        g_is_prefill = 0;
        return ret;
    }
    /* GPT-2 batched prefill */
    if (m->config.is_gpt2) {
        return model_forward_prefill_gpt2(m, tokens, n_tokens, start_pos, interrupt);
    }
    /* GPTNeoX (Krake v2) batched prefill */
    if (m->config.is_gptneox) {
        return model_forward_prefill_gptneox(m, tokens, n_tokens, start_pos, interrupt);
    }
    /* Spark-X2.5: batched prefill */
    if (m->config.is_spark25) {
        return model_forward_prefill_spark25(m, tokens, n_tokens, start_pos, interrupt);
    }
    /* Amazon Ergo: batched prefill */
    if (m->config.is_ergo) {
        g_is_prefill = 1;
        float *ret = model_forward_prefill_ergo(m, tokens, n_tokens, start_pos, interrupt);
        g_is_prefill = 0;
        return ret;
    }
    /* DeepSeek V4.1-Flash: batched prefill (projections, mHC, MoE and the
     * output projection batched over the chunk; attention scoring, the
     * compressor pool and the indexer stay per token). Falls back to the
     * verified per-token path when PICOLM_DSV41_NO_BATCH is set, for a
     * single-token chunk, or if the batch arena is missing.
     *
     * g_is_prefill must be set around it: bench_emit() keys its Prefill/Gen
     * reporting on it, and without it --benchmark prints nothing for this
     * architecture. */
    if (m->config.is_deepseek41) {
        g_is_prefill = 1;
        float *ret = model_forward_prefill_dsv41(m, tokens, n_tokens, start_pos,
                                                m->state.logits, &m->state);
        g_is_prefill = 0;
        return ret;
    }

    /* Tell the dumper where "the last prompt token" is (for standard arches). */
    if (n_tokens > 0) qprobe_set_last_pos(start_pos + n_tokens - 1);

    model_config_t *c = &m->config;
    model_weights_t *w = &m->weights;
    run_state_t *s = &m->state;
    int dim = c->n_embd, n_ffn = c->n_ffn;
    int bi;
    /* qprobe: this batched prefill is a separate code path from
     * model_forward_range() and used to emit NO captures at all, so a qprobe
     * run against it failed the comparability gate (arch/n_vocab/pos missing)
     * and produced nothing to diff. Emit the same capture points here:
     *   l%d_res_in - the residual entering layer l (an x_batch row), which is
     *                what llama.cpp's llama_get_embeddings_layer_inp(il) holds;
     *   final      - the normed last-token hidden state before the LM head.
     * Only the probe target token is captured, same as the per-token path. */
    const int qp_pos = qprobe_target_pos();
    const int qp_tok = (qp_pos >= start_pos && qp_pos < start_pos + n_tokens)
                     ? qp_pos - start_pos : -1;
    if (qp_tok >= 0) {
        /* Prefer the GGUF's own spelling: the reference reports
         * "qwen35moe" where this used to say "qwen35", which alone was enough
         * to block the comparator. Fall back to the flag-derived name when the
         * arch string was not captured. */
        const char *arch = c->arch_name[0] ? c->arch_name : "qwen35";
        if (!c->arch_name[0]) {
            if (c->is_gpt2) arch = "gpt2";
            else if (c->is_gptneox) arch = "gptneox";
            else if (c->is_deepseek2) arch = "deepseek2";
            else if (c->is_spark25) arch = "spark2_5";
        }
        qprobe_begin(arch, qprobe_model(m), qprobe_prompt(m), c->vocab_size, qp_pos);
    }

    int n_heads = c->n_heads, n_kv_heads = c->n_kv_heads, head_dim = c->head_dim;
    int kv_dim = n_kv_heads * head_dim;
    int q_dim = n_heads * head_dim, seq_len = c->max_seq_len;
    /* Attention-logit scale: some models override 1/sqrt(head_dim)
     * (granite.attention.scale = 1/128, mistral3.attention.temperature_scale).
     * Config value 0.0f => use the default. */
    const float attn_scale = (c->attn_score_scale > 0.0f)
        ? c->attn_score_scale : 1.0f / sqrtf((float)head_dim);
    /* Qwen3.5 full attention layers have interleaved Q+gate */
    int q_full_dim = (c->has_ssm) ? (q_dim * 2) : q_dim;
    int max_dim = (q_full_dim > dim) ? q_full_dim : dim;
    size_t bs = (size_t)n_tokens;

    int xb2_stride = dim;
    /* hb/hb2 buffers need to be large enough for FFN (n_ffn) OR gate storage (q_dim) on SSM+attn layers */
    int ffn_buf_size = n_ffn;
    if (q_dim > ffn_buf_size) ffn_buf_size = q_dim;
    /* qg_batch holds the de-interleaved per-head Q+gate blocks. It must be a
     * SEPARATE buffer from q_batch: the de-interleave reads q_batch at stride
     * q_full_dim and previously wrote back into the same allocation at stride
     * q_dim, so token bi's destination overlapped token bi-1's source window.
     * That only worked because the loop runs in increasing bi and each source
     * is consumed before it can be clobbered -- any reordering, threading or
     * vectorisation of that loop would silently corrupt Q and the gate. */
    /* TODO(stride-invariants): the nine buffers below are carved out of ONE
     * malloc and addressed as raw float*, each with its own implicit per-token
     * stride. Every bug of this class found so far was invisible to the
     * compiler, to ASan (an overflow inside the enclosing allocation is not a
     * heap overflow) and to the type system -- it only showed up as wrong
     * numbers:
     *   - xb_batch is max_dim-strided for the attention block but dim-strided
     *     for the FFN block (documented at its declaration);
     *   - xb2_batch is dim-strided, but ssm_prefill_layer wrote the
     *     value_dim-wide gated norm into it, overrunning 16 KB into q_batch
     *     (fixed in d8741d8 by giving the gated norm its own vd_buf);
     *   - hb2_batch is ffn_buf_size-strided, but the attention gate was
     *     written into it at q_dim stride (fixed by adding gate_batch);
     *   - q_batch was de-interleaved in place at a different stride from the
     *     one it was read at (fixed by adding qg_batch).
     * Four separate instances of the same mistake in one function is a
     * structural problem, not four unlucky edits.
     *
     * Suggested fix, roughly 200 lines and debug-build only: wrap each buffer
     * in a {float *p; int stride; size_t cap;} record and route every access
     * through a checked accessor that asserts the caller's assumed stride
     * matches the declared one, plus a bounds check. This would have caught all
     * four above at the first execution. Doing it as a plain debug build (no
     * release-mode cost) is enough -- the bugs are deterministic, not racy.
     * The multi-float region comment at each declaration should stay either
     * way; it is currently the only record of the intended stride. */
    size_t sz = bs * (dim + max_dim + dim + q_full_dim + 2 * kv_dim +
                      2 * ffn_buf_size + q_full_dim + q_dim +
                      (c->is_sensenova_loop ? 4 * dim + 8 : 0));
    float *buf = (float *)malloc(sz * sizeof(float));
    if (!buf) { fprintf(stderr, "OOM: prefill batch\n"); exit(1); }
    float *p = buf;
    float *x_batch = p;  p += bs * dim;
    /* xb_batch is allocated at stride max_dim because the attention block
     * writes the q_dim-wide attention output into it. That stride is NOT used
     * consistently, and each region must be read back with the stride it was
     * written with:
     *   - attention block:  stride max_dim  (see the attn_out_batch copy below)
     *   - FFN block:        stride dim      (matmul_dual_batch / matmul_batch
     *                                        take a contiguous, dim-strided
     *                                        activation matrix)
     * These two never overlap in time, so the mixed use is safe today, but a
     * single block switching conventions corrupts every token except the first
     * -- which is exactly the class of bug that produced the Q de-interleave
     * aliasing fixed above. If you add code here, state which stride it uses. */
    float *xb_batch = p; p += bs * max_dim; /* attention: stride max_dim; FFN: stride dim */
    float *xb2_batch = p; p += bs * dim;
    float *q_batch = p;  p += bs * q_full_dim;
    float *k_batch = p;  p += bs * kv_dim;
    float *v_batch = p;  p += bs * kv_dim;
    float *hb_batch = p; p += bs * ffn_buf_size;
    float *hb2_batch = p; p += bs * ffn_buf_size;
    float *qg_batch = p;  p += bs * q_full_dim; /* de-interleaved Q + gate */
    /* gate_batch holds the per-head attention gate (Qwen3.5 SSM-attention
     * layers). It used to live inside hb2_batch, which is otherwise used at
     * stride ffn_buf_size (= n_ffn = 17408), while the gate was written and
     * read at stride q_dim (= 6144) -- two different strides into one buffer.
     * That happened to work because the gate is consumed before the FFN
     * touches hb2_batch, but it made the stride of hb2_batch impossible to
     * reason about. Give the gate its own allocation. */
    float *gate_batch = p; p += bs * q_dim;

    /* SenseNova mHC batched-prefill scratch: second residual stream,
     * routed branch (norm source for the sublayers), router GEMM input
     * concat [a;b] (2*dim), router raw logits (8 per token, gates are
     * formed in place by mhc_route_finish). Unused on other models. */
    float *mhc_strb = NULL, *mhc_branch = NULL, *mhc_concat = NULL, *mhc_routl = NULL;
    if (c->is_sensenova_loop) {
        mhc_strb   = p; p += bs * (size_t)dim;
        mhc_branch = p; p += bs * (size_t)dim;
        mhc_concat = p; p += bs * (size_t)2 * dim;
        mhc_routl  = p; p += bs * 8;
    }

    /* Embedding lookup. With do_embed == 0 the caller supplies the residual in
     * x_in ([n_tokens][x_in_stride]) -- BATCHED, so it goes into x_batch, which
     * is the buffer this function's layer loop reads. (The single-token path in
     * model_forward_range() is different: there the residual is already in s->x
     * and there is nothing to copy.) */
    if (!do_embed) {
        if (x_in && x_in_stride > 0) {
            for (int _bi = 0; _bi < n_tokens; _bi++)
                memcpy(x_batch + (size_t)_bi * dim,
                       x_in + (size_t)_bi * (size_t)x_in_stride,
                       (size_t)dim * sizeof(float));
        }
    } else {
        if (w->type_token_embd == GGUF_TYPE_Q4_0_4_4) {
            /* Q4_0_4_4: rows are interleaved in groups of 4 */
            int nb = dim / 32;
            size_t group_bytes = (size_t)nb * sizeof(block_q4_0x4);
                        for (bi = 0; bi < n_tokens; bi++) {
                int group = tokens[bi] / 4;
                int r = tokens[bi] % 4;
                const block_q4_0x4 *blocks = (const block_q4_0x4 *)((const uint8_t *)w->token_embd + (size_t)group * group_bytes);
                float *dst = x_batch + bi * dim;
                for (int i = 0; i < nb; i++) {
                    float d = fp16_to_fp32_lookup(blocks[i].d[r]);
                    for (int k = 0; k < 4; k++) {
                        for (int j = 0; j < 4; j++) {
                            uint8_t byte = blocks[i].qs[k * 16 + r * 4 + j];
                            int v0 = (int8_t)(byte << 4) >> 4;
                            int v1 = (int8_t)(byte & 0xF0) >> 4;
                            dst[i * 32 + k * 8 + j * 2]     = d * (float)v0;
                            dst[i * 32 + k * 8 + j * 2 + 1] = d * (float)v1;
                        }
                    }
                }
            }
        } else if (w->type_token_embd == GGUF_TYPE_Q4_0_4_8) {
            /* Q4_0_4_8: rows interleaved in groups of 4, blocklen=8 */
            int nb = dim / 32;
            size_t group_bytes = (size_t)nb * sizeof(block_q4_0x4);
                        for (bi = 0; bi < n_tokens; bi++) {
                int group = tokens[bi] / 4;
                int r = tokens[bi] % 4;
                const block_q4_0x4 *blocks = (const block_q4_0x4 *)((const uint8_t *)w->token_embd + (size_t)group * group_bytes);
                float *dst = x_batch + bi * dim;
                for (int i = 0; i < nb; i++) {
                    float d = fp16_to_fp32_lookup(blocks[i].d[r]);
                    for (int k = 0; k < 2; k++) {
                        for (int j = 0; j < 8; j++) {
                            uint8_t byte = blocks[i].qs[k * 32 + r * 8 + j];
                            int v0 = (int8_t)(byte << 4) >> 4;
                            int v1 = (int8_t)(byte & 0xF0) >> 4;
                            dst[i * 32 + k * 16 + j * 2]     = d * (float)v0;
                            dst[i * 32 + k * 16 + j * 2 + 1] = d * (float)v1;
                        }
                    }
                }
            }
        } else {
            size_t row_bytes = gguf_type_row_size(w->type_token_embd, dim);
                        for (bi = 0; bi < n_tokens; bi++) {
                const void *er = (const uint8_t *)w->token_embd + (size_t)tokens[bi] * row_bytes;
                dequantize_row(er, x_batch + bi * dim, dim, w->type_token_embd);
            }
        }
    }

    /* Profiling counters */
    int attn_ordinal = 0; /* KV cache ordinal for attention layers (SSM models) */
    /* SenseNova mHC: A/B fallback to the per-token decode body
     * (sensenova_layer) inside the prefill loop, for output-parity
     * debugging of the batched route/merge path. */
    const int mhc_prefill_tokenwise = getenv("PICOLM_MHC_TOKENWISE") != NULL;
#ifdef PICOLM_GPU
    int gpu_ok = m->gpu.active;
    int gpu_dev = m->gpu.device;
    /* PICOLM_PREFILL_CPU: force all GPU dispatches in prefill to CPU fallback.
     * Setting gpu_ok=0 disables every if(gpu_ok) branch in this function,
     * and tensor_set_gpu_tensor(NULL) prevents matmul/matmul_batch from
     * dispatching to GPU. SSM layers also pass NULL for gpu_lw. */
    if (getenv("PICOLM_PREFILL_CPU")) {
        gpu_ok = 0;
    }
#endif
    int n_active_layers = c->n_layers - c->n_mtp_layers;
    if (l_lo < 0) l_lo = 0;
    if (l_hi < l_lo) l_hi = l_lo;
    if (l_hi > n_active_layers) l_hi = n_active_layers;
    /* A PARTIAL range is the CPU half of the hybrid split: no GPU weight
     * handles may be installed for it. m->gpu.layers[l] is only populated for
     * layers inside the GPU range, so every if (gpu_ok) branch below would
     * otherwise hand a host matmul a GPU tensor whose weights were never
     * uploaded. Verified: without this the prefill tail's logits drift by a
     * median of 3-4.6 against full offload. */
    if (l_lo > 0 || l_hi < n_active_layers) {
#ifdef PICOLM_GPU
        gpu_ok = 0;
        /* The GPU prefill loop leaves the global tensor handle and repack
         * pointer installed from the last layer it ran. This function is the
         * CPU half of the split, so clear them: otherwise the first matmul
         * here can still dispatch to a GPU tensor whose weights belong to a
         * DIFFERENT layer (or were never uploaded at all). */
        tensor_set_gpu_tensor(NULL, 0);
        tensor_set_repacked(NULL);
#endif
    }
    for (int slot = l_lo; slot < l_hi; slot++) {
        /* Check for client disconnect interrupt */
        if (interrupt && *interrupt) {
            free(buf);
            return NULL;
        }
#ifdef PICOLM_VIZ
        int l = viz_layer_permute(slot);
#else
        int l = slot;
#endif
        layer_weights_t *lw = &w->layers[l];
        BENCH_LAYER_START();

        /* qprobe l%d_res_in: residual entering this layer. x_batch is
         * dim-strided; see the stride notes above the prefill arena. */
        if (qp_tok >= 0)
            qprobe_layer(l, "in", x_batch + (size_t)qp_tok * dim, dim, qp_pos);

#ifdef PICOLM_VIZ
        /* Layer skip: toggled by VNC mouse click, zero overhead when unused */
        if (viz_layer_skip(l)) {
            /* Pass through: batch stays unchanged, no computation */
#ifdef PICOLM_VIZ
            viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
#endif
            BENCH_LAYER_END(l, 1);
            continue;
        }
#endif

        /* SenseNova-Loop mHC blocks (kinds 1/4/2), fully batched: the router
         * GEMMs run through matmul_batch ([n,2*dim] x [2*dim,8], F32), the
         * per-token router finish (rms scale + bias + sinkhorn + branch
         * formation) and the merges run as tensor_parallel_for tasks, and
         * the sublayers reuse the batched machinery:
         *   - attention sublayers fall through to the shared batched
         *     attention + FFN block below, with the norm sources and the
         *     two residual adds swapped for route/merge (mhc_attn flag);
         *   - GDN sublayers run per-token ssm_forward with
         *     mhc_sublayer_only=1 (core only: norm + conv/state + out
         *     proj, no residual, no FFN -- matching the Qwen3.5 SSM-layer
         *     prefill default, which is also per-token), then a batched
         *     FFN tail.
         * Stream layout per token: a = x_batch row, b = mhc_strb row.
         * kind 1 seeds b = a; kind 4 carries; kind 2 merges and folds
         * the average into a. Kind-0 layers fall through untouched.
         * Scratch: sensenova_layer()/s->x is NOT used here; per-token
         * GDN cores borrow s->x/s->xb2 which are dead across layer
         * iterations of this loop. */
        if (c->is_sensenova_loop && c->mhc_layer_kinds[l] != 0 &&
            !mhc_prefill_tokenwise) {
            const uint8_t mhc_kind = c->mhc_layer_kinds[l];
            const int mhc_gdn = c->has_ssm && !lw->is_attn_layer;
            const size_t dim4 = (size_t)dim * sizeof(float);

            if (mhc_kind == 1) {
                /* enter: both streams start from the block input */
                memcpy(mhc_strb, x_batch, (size_t)n_tokens * dim * sizeof(float));
            }
            /* ---- sublayer 1 router: concat [a;b] -> GEMM -> finish ---- */
            for (bi = 0; bi < n_tokens; bi++) {
                memcpy(mhc_concat + (size_t)bi * 2 * dim, x_batch + (size_t)bi * dim, dim4);
                memcpy(mhc_concat + (size_t)bi * 2 * dim + dim, mhc_strb + (size_t)bi * dim, dim4);
            }
            tensor_set_repacked(NULL);
            matmul_batch(mhc_routl, mhc_concat, n_tokens, lw->mhc_attn_w, 2 * dim, 8, GGUF_TYPE_F32);
            {
                mhc_route_ctx_t rc = { mhc_branch, mhc_routl, x_batch, mhc_strb,
                                       mhc_routl, (const float *)lw->mhc_attn_b, dim };
                tensor_parallel_for(n_tokens, mhc_route_task, &rc);
            }

            if (mhc_gdn) {
                /* GDN core per token: y1 -> xb_batch (dim stride; the
                 * attention block that owns xb_batch's max_dim stride is
                 * skipped on these layers). */
                for (bi = 0; bi < n_tokens; bi++) {
                    memcpy(s->x, mhc_branch + (size_t)bi * dim, dim4);
                    s->mhc_sublayer_only = 1;
                    ssm_forward(m, s, s->x, s->xb2, lw, l, start_pos + bi, NULL);
                    s->mhc_sublayer_only = 0;
                    memcpy(xb_batch + (size_t)bi * dim, s->xb2, dim4);
                }
                /* merge 1: streams += routed y1 */
                {
                    mhc_merge_ctx_t mc = { x_batch, mhc_strb, xb_batch, mhc_routl, dim, 0 };
                    tensor_parallel_for(n_tokens, mhc_merge_task, &mc);
                }
                /* ---- sublayer 2 router (FFN) ---- */
                for (bi = 0; bi < n_tokens; bi++) {
                    memcpy(mhc_concat + (size_t)bi * 2 * dim, x_batch + (size_t)bi * dim, dim4);
                    memcpy(mhc_concat + (size_t)bi * 2 * dim + dim, mhc_strb + (size_t)bi * dim, dim4);
                }
                matmul_batch(mhc_routl, mhc_concat, n_tokens, lw->mhc_ffn_w, 2 * dim, 8, GGUF_TYPE_F32);
                {
                    mhc_route_ctx_t rc = { mhc_branch, mhc_routl, x_batch, mhc_strb,
                                           mhc_routl, (const float *)lw->mhc_ffn_b, dim };
                    tensor_parallel_for(n_tokens, mhc_route_task, &rc);
                }
                /* batched FFN sublayer: norm(branch) -> gate/up -> silu*mul -> down */
                {
                    batch_rmsnorm_ctx_t fc = { xb_batch, mhc_branch, s->post_attn_norm_w[l], dim, c->rms_norm_eps };
                    tensor_parallel_for(n_tokens, batch_rmsnorm_task, &fc);
                }
                matmul_dual_batch(hb_batch, hb2_batch, xb_batch, n_tokens,
                                  lw->ffn_gate, lw->ffn_up, dim, n_ffn,
                                  lw->type_ffn_gate, lw->type_ffn_up);
                {
                    silu_mul_ctx_t sctx = { hb_batch, hb2_batch, n_ffn };
                    tensor_parallel_for(n_tokens, silu_mul_task, &sctx);
                }
                matmul_batch(xb2_batch, hb_batch, n_tokens, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
                /* merge 2 (+ exit average on kind-2 blocks) */
                {
                    mhc_merge_ctx_t mc = { x_batch, mhc_strb, xb2_batch, mhc_routl, dim,
                                           mhc_kind == 2 };
                    tensor_parallel_for(n_tokens, mhc_merge_task, &mc);
                }
                steer_hook(l, x_batch, n_tokens, dim, start_pos);
#ifdef PICOLM_VIZ
                viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
#endif
                BENCH_LAYER_END(l, 1);
                if (_PICOLM_DBG_RUNTIME && (l < 3 || l == c->n_layers - 1
                                            || getenv("PICOLM_SSM_DBG")[0] == '2')) {
                    int lt = n_tokens - 1;
                    fprintf(stderr, "[CPU PFX l=%d] bx_last[:4]={%.6f,%.6f,%.6f,%.6f}\n", l, x_batch[(size_t)lt*dim], x_batch[(size_t)lt*dim+1], x_batch[(size_t)lt*dim+2], x_batch[(size_t)lt*dim+3]);
                }
                continue;
            }

            /* mHC attention layer: fall through to the shared batched
             * attention + FFN block. mhc_attn (declared below, outside the
             * if) swaps the norm sources and the residual adds for
             * route/merge. gates1 live in mhc_routl until the
             * post-attention hook runs router 2. */
        }
        const int mhc_attn = c->is_sensenova_loop && c->mhc_layer_kinds[l] != 0
                             && !(c->has_ssm && !lw->is_attn_layer);
        const int mhc_exit = mhc_attn && c->mhc_layer_kinds[l] == 2;
        const size_t dim4 = (size_t)dim * sizeof(float);

        /* A/B fallback: run the mHC layer bodies per token through the
         * decode path (sensenova_layer). Slower (per-token GDN cores AND
         * per-token attention/FFN), but bit-comparable to model_forward_
         * range for parity debugging of the batched route/merge above. */
        if (c->is_sensenova_loop && c->mhc_layer_kinds[l] != 0 &&
            mhc_prefill_tokenwise) {
            const uint8_t tk = c->mhc_layer_kinds[l];
            for (bi = 0; bi < n_tokens; bi++) {
                /* streams_active MUST be recomputed per token: it is passed
                 * by pointer and sensenova_layer mutates it (kind-1 seeds,
                 * kind-2 clears). Sharing one variable across the token loop
                 * let token 0's kind-2 exit clear the flag for tokens 1..n,
                 * which then RESEEDED str_b at the same kind-2 layer instead
                 * of merging the carried streams. */
                int streams_active =
                    (l > c->mhc_loop_first && l < c->mhc_loop_start2 + c->mhc_loop_shift);
                memcpy(s->x, x_batch + (size_t)bi * dim, dim * sizeof(float));
                /* The second mHC stream is per-token state that must persist
                 * across layers: spill/restore it around each token's layer
                 * body (s->mhc_str_b holds ONE token's stream). Kind-1 seeds
                 * it from x inside the layer; kind-2 leaves it dead. */
                if (tk != 1)
                    memcpy(s->mhc_str_b, mhc_strb + (size_t)bi * dim, dim * sizeof(float));
                sensenova_layer(m, s, l, start_pos + bi, &streams_active);
                if (tk != 2)
                    memcpy(mhc_strb + (size_t)bi * dim, s->mhc_str_b, dim * sizeof(float));
                memcpy(x_batch + (size_t)bi * dim, s->x, dim * sizeof(float));
            }
            steer_hook(l, x_batch, n_tokens, dim, start_pos);
#ifdef PICOLM_VIZ
            viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
#endif
            BENCH_LAYER_END(l, 1);
            if (_PICOLM_DBG_RUNTIME && (l < 3 || l == c->n_layers - 1
                                        || getenv("PICOLM_SSM_DBG")[0] == '2')) {
                int lt = n_tokens - 1;
                fprintf(stderr, "[CPU PFX l=%d] bx_last[:4]={%.6f,%.6f,%.6f,%.6f}\n", l, x_batch[(size_t)lt*dim], x_batch[(size_t)lt*dim+1], x_batch[(size_t)lt*dim+2], x_batch[(size_t)lt*dim+3]);
            }
            continue;
        }

        if (c->has_ssm && !lw->is_attn_layer) {
            if (m->ssm_batched_prefill) {
                /* Batched SSM layer prefill (--ssm-batched) */
#ifdef PICOLM_GPU
                ssm_prefill_layer(m, s, x_batch, xb_batch, xb2_batch,
                                  hb_batch, hb2_batch, lw, l,
                                  n_tokens, start_pos, xb2_stride,
                                  gpu_ok ? (void **)m->gpu.layers : NULL);
#else
                ssm_prefill_layer(m, s, x_batch, xb_batch, xb2_batch,
                                  hb_batch, hb2_batch, lw, l,
                                  n_tokens, start_pos, xb2_stride, NULL);
#endif
            } else {
                /* Per-token SSM fallback (default) - uses s->x/s->xb2 like original */
                for (bi = 0; bi < n_tokens; bi++) {
                    memcpy(s->x, x_batch + bi * dim, dim * sizeof(float));
                    float *ssm_residual = s->xb2;
#ifdef PICOLM_GPU
                    ssm_forward(m, s, s->x, ssm_residual, lw, l, start_pos + bi,
                                gpu_ok ? &m->gpu.layers[l] : NULL);
#else
                    ssm_forward(m, s, s->x, ssm_residual, lw, l, start_pos + bi, NULL);
#endif
                    memcpy(x_batch + bi * dim, s->x, dim * sizeof(float));
                }
            }
            steer_hook(l, x_batch, n_tokens, dim, start_pos);
#ifdef PICOLM_VIZ
            /* Push every token of the batch (rows = absolute positions) */
            viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
#endif
            BENCH_LAYER_END(l, 1);
            continue;
        }

        PP_BEGIN();
        /* LayerNorm for GPT-2/StableLM, RMSNorm for others (parallelized over tokens)
         * SenseNova mHC attention layers: norm source is the routed branch
         * (mhc_branch), not the residual stream x_batch. */
        if (c->is_gpt2 || c->is_stablelm) {
            for (bi = 0; bi < n_tokens; bi++) {
                layernorm(xb_batch + bi * dim, x_batch + bi * dim,
                          s->attn_norm_w[l], s->attn_norm_b[l], dim, c->rms_norm_eps);
            }
        } else {
            batch_rmsnorm_ctx_t rctx = { xb_batch, mhc_attn ? mhc_branch : x_batch,
                                         s->attn_norm_w[l], dim, c->rms_norm_eps };
            tensor_parallel_for(n_tokens, batch_rmsnorm_task, &rctx);
            if (qp_tok >= 0) qprobe_layer(l, "attn_norm", xb_batch + (size_t)qp_tok * dim, dim, qp_pos);
        }
        /* Save normalized input for parallel residual FFN */
        if (c->use_parallel_residual) {
            for (bi = 0; bi < n_tokens; bi++)
                memcpy(hb2_batch + bi * ffn_buf_size, xb_batch + bi * dim, dim * sizeof(float));
        }

        /* Diagnostic: dump pre-RMSNorm input to first attention layer */

        /* Diagnostic: dump RMSNorm'd input to first attention layer */
        if (getenv("PICOLM_L0DBG") && l == 0) {
            int lt = n_tokens - 1;
            fprintf(stderr, "[L0DBG CPU xb_rmsnorm][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                xb_batch[lt*dim], xb_batch[lt*dim+1], xb_batch[lt*dim+2], xb_batch[lt*dim+3]);
        }

        PP_MARK(0);
        /* Q projection (batched) */
        tensor_set_repacked(m->repack_used[2+l*9] ? m->repack_buffers[2+l*9] : NULL);
#ifdef PICOLM_GPU
        if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)m->gpu.layers[l].attn_q, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
        { int this_q_dim = (c->has_ssm && lw->is_attn_layer) ? q_full_dim : q_dim;
          matmul_batch(q_batch, xb_batch, n_tokens, lw->attn_q, dim, this_q_dim, lw->type_attn_q);
          if (getenv("PICOLM_L0DBG") && l == 0) {
              int lt = n_tokens - 1;
              fprintf(stderr, "[L0DBG CPU bq][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                  q_batch[lt*q_full_dim], q_batch[lt*q_full_dim+1], q_batch[lt*q_full_dim+2], q_batch[lt*q_full_dim+3]);
          }
          if(_SSM_DBG && l==3){
              int lt=n_tokens-1; double qr=0;for(int _i=0;_i<q_dim;_i++)qr+=q_batch[lt*q_full_dim+_i]*q_batch[lt*q_full_dim+_i];
              fprintf(stderr,"[DBG CPU attn_Q l=%d] last_token_rms=%.6f\n",l,sqrt(qr/q_dim));}
        }
        /* NGL debug: dump Q projection output for first 3 GPU layers (stub) */
        tensor_set_repacked(NULL);

        /* For Qwen3.5: de-interleave per-head Q+gate into block layout.
         * GGUF stores [Q_0, Gate_0, Q_1, Gate_1, ...] (per-head interleaved).
         * Gate stored in gate_batch (its own buffer) to survive K/V writes. */
        { float *qwen35_gate_batch = NULL;
          if (c->has_ssm && lw->is_attn_layer) {
              qwen35_gate_batch = gate_batch;
              /* Read from q_batch (stride q_full_dim), write to the separate
               * qg_batch buffer at stride q_dim, then publish. No aliasing. */
              for (bi = 0; bi < n_tokens; bi++) {
                  float *qg_raw = q_batch + bi * q_full_dim;
                  float *q_block = qg_batch + bi * q_dim;
                  float *gate_block = qwen35_gate_batch + bi * q_dim;
                  for (int h = 0; h < n_heads; h++) {
                      memcpy(q_block + h * head_dim, qg_raw + h * 2 * head_dim,
                             head_dim * sizeof(float));
                      memcpy(gate_block + h * head_dim, qg_raw + h * 2 * head_dim + head_dim,
                             head_dim * sizeof(float));
                  }
              }
              for (bi = 0; bi < n_tokens; bi++)
                  memcpy(q_batch + bi * q_dim, qg_batch + bi * q_dim,
                         (size_t)q_dim * sizeof(float));
          }
        }

        PP_MARK(1);
        /* K+V projection (batched dual) */
        tensor_set_repacked(m->repack_used[3+l*9] ? m->repack_buffers[3+l*9] : NULL);
        matmul_dual_batch(k_batch, v_batch, xb_batch, n_tokens,
                          lw->attn_k, lw->attn_v, dim, kv_dim,
                          lw->type_attn_k, lw->type_attn_v);
        tensor_set_repacked(NULL);
        /* GLM-4.5: Q/K/V biases (q_batch is q_dim-strided here: no Q+gate) */
        if (lw->attn_q_bias || lw->attn_k_bias || lw->attn_v_bias) {
            for (bi = 0; bi < n_tokens; bi++) {
                if (lw->attn_q_bias) vec_add(q_batch + (size_t)bi * q_dim, (const float *)lw->attn_q_bias, q_dim);
                if (lw->attn_k_bias) vec_add(k_batch + (size_t)bi * kv_dim, (const float *)lw->attn_k_bias, kv_dim);
                if (lw->attn_v_bias) vec_add(v_batch + (size_t)bi * kv_dim, (const float *)lw->attn_v_bias, kv_dim);
            }
        }

        PP_MARK(2);
        /* Per-position: RoPE, KV store */
        {
            int this_attn_ord = c->has_ssm ? attn_ordinal++ : l;
            /* GQA layout: [layer][pos] * kv_row_size_gqa */
            uint8_t *kcl = s->key_cache + (size_t)this_attn_ord * seq_len * s->kv_row_size_k;
            uint8_t *vcl = s->val_cache + (size_t)this_attn_ord * seq_len * s->kv_row_size_v;
                        /* rope_dim_pf / rope_half_pf: loop-invariant, computed once.
                 * rope_half_pf is the table row stride (rope_dim/2), NOT head_dim/2.
                 * For most models rope_dim == head_dim so both are equal, but for
                 * partial-RoPE models (StableLM/Clio: rope_dim=32, head_dim=128)
                 * using head_dim/2 reads past the correct table row. */
                int rope_dim_pf = (c->rope_dim > 0) ? c->rope_dim : head_dim;
                int rope_half_pf = rope_dim_pf / 2;
                /* Parallel over tokens unless the GPU Q/K-norm path (per-token device calls) is active. */
                int rk_par = n_tokens >= 8 && !(lw->attn_q_norm
#ifdef PICOLM_GPU
                                                && gpu_ok && m->gpu.active
#endif
                                                ) && !getenv("PICOLM_PREFILL_SERIAL_ROPE");
                if (rk_par) {
                    batch_rope_kv_ctx_t rkc = { s, c, lw->attn_q_norm ? s->attn_q_norm_w[l] : NULL,
                                                lw->attn_q_norm ? s->attn_k_norm_w[l] : NULL,
                                                q_batch, k_batch, v_batch, kcl, vcl, start_pos,
                                                q_dim, kv_dim, head_dim, n_heads, n_kv_heads, rope_half_pf };
                    tensor_parallel_for(n_tokens, batch_rope_kv_task, &rkc);
                } else
                for (bi = 0; bi < n_tokens; bi++) {
                    int pos = start_pos + bi;
                    float *q_pos = q_batch + bi * q_dim;
                    float *k_pos = k_batch + bi * kv_dim;
                    float *v_pos = v_batch + bi * kv_dim;

                const float *cos_pos = s->rope_cos + (size_t)pos * rope_half_pf;
                const float *sin_pos = s->rope_sin + (size_t)pos * rope_half_pf;

                /* QK-norm (Qwen3) */
                if (lw->attn_q_norm) {
                    float *qnw = s->attn_q_norm_w[l];
                    float *knw = s->attn_k_norm_w[l];
                    int qk_done = 0;
#ifdef PICOLM_GPU
                    if (gpu_ok && m->gpu.active) {
                        if (picolm_gpu_rmsnorm_batched(q_pos, q_pos, qnw, head_dim, c->rms_norm_eps, n_heads, 0, m->gpu.device) &&
                            picolm_gpu_rmsnorm_batched(k_pos, k_pos, knw, head_dim, c->rms_norm_eps, n_kv_heads, 0, m->gpu.device)) {
                            qk_done = 1;
                        }
                    }
#endif
                    if (!qk_done) {
                        for (int h = 0; h < n_heads; h++)
                            rmsnorm(q_pos + h * head_dim, q_pos + h * head_dim, qnw, head_dim, c->rms_norm_eps);
                        for (int h = 0; h < n_kv_heads; h++)
                            rmsnorm(k_pos + h * head_dim, k_pos + h * head_dim, knw, head_dim, c->rms_norm_eps);
                    }
                }

                rope(q_pos, k_pos, head_dim, n_heads, n_kv_heads, cos_pos, sin_pos, c->rope_type, rope_half_pf);
                /* Debug: compute score for first Q token, KV pos 0, head 0 */
                if (l == 3 && pos == 0 && _SSM_DBG) {
                    float cpu_score = 0.0f;
                    for (int d = 0; d < head_dim; d++)
                        cpu_score += q_pos[d] * k_pos[d];
                    cpu_score /= sqrtf((float)head_dim);
                    fprintf(stderr, "ATNDBG: CPU l=%d q0[:4]={%.6f,%.6f,%.6f,%.6f} k0[:4]={%.6f,%.6f,%.6f,%.6f} score=%.6f\n",
                            l, q_pos[0], q_pos[1], q_pos[2], q_pos[3],
                            k_pos[0], k_pos[1], k_pos[2], k_pos[3], cpu_score);
                }

                /* KV cache store: GQA row quantization */
                {
                    uint8_t *kp = kcl + (size_t)pos * s->kv_row_size_k;
                    uint8_t *vp = vcl + (size_t)pos * s->kv_row_size_v;
                    /* Hadamard rotation of K before quantization (prefill) */
                    if (s->kv_hadamard_k && s->kv_type_k != KV_CACHE_F16) {
                        for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                            picolm_hadamard_transform(k_pos + hkv * head_dim, head_dim, s->kv_hadamard_size);
                        }
                    }
                    if (s->kv_type_k == KV_CACHE_Q8_0) {
                        quantize_row_q8_0(k_pos, kp, kv_dim);
                    } else if (s->kv_type_k == KV_CACHE_Q4_0) {
                        quantize_row_q4_0(k_pos, kp, kv_dim);
                    } else if (s->kv_type_k == KV_CACHE_TQ3) {
                        for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                            quantize_row_tq3(k_pos + hkv * head_dim,
                                kp + hkv * s->kv_head_stride_k, head_dim);
                        }
                    } else if (s->kv_type_k == KV_CACHE_TQ4) {
                        for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                            quantize_row_tq4(k_pos + hkv * head_dim,
                                kp + hkv * s->kv_head_stride_k, head_dim);
                        }
                    } else {
                        /* FP16: store each head at its offset within the GQA row */
                        for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                            float *k_head = k_pos + hkv * head_dim;
                            uint16_t *kf = (uint16_t *)(kp + hkv * s->kv_head_stride_k);
                            for (int d2 = 0; d2 < head_dim; d2++)
                                kf[d2] = fp32_to_fp16(k_head[d2]);
                        }
                    }
                    /* Phase 1.5: GPU KV store for this chunk is done once,
                     * after the bi loop below, as a single bulk copy -
                     * see "GPU KV cache: bulk store" below. */
                    /* Hadamard rotation of V before quantization (prefill) */
                    if (s->kv_hadamard_v && s->kv_type_v != KV_CACHE_F16) {
                        for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                            picolm_hadamard_transform(v_pos + hkv * head_dim, head_dim, s->kv_hadamard_size);
                        }
                    }
                    if (s->kv_type_v == KV_CACHE_Q8_0) {
                        quantize_row_q8_0(v_pos, vp, kv_dim);
                    } else if (s->kv_type_v == KV_CACHE_Q4_0) {
                        quantize_row_q4_0(v_pos, vp, kv_dim);
                    } else if (s->kv_type_v == KV_CACHE_TQ3) {
                        for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                            quantize_row_tq3(v_pos + hkv * head_dim,
                                vp + hkv * s->kv_head_stride_v, head_dim);
                        }
                    } else if (s->kv_type_v == KV_CACHE_TQ4) {
                        for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                            quantize_row_tq4(v_pos + hkv * head_dim,
                                vp + hkv * s->kv_head_stride_v, head_dim);
                        }
                    } else {
                        for (int hkv = 0; hkv < n_kv_heads; hkv++) {
                            float *v_head = v_pos + hkv * head_dim;
                            uint16_t *vf = (uint16_t *)(vp + hkv * s->kv_head_stride_v);
                            for (int d2 = 0; d2 < head_dim; d2++)
                                vf[d2] = fp32_to_fp16(v_head[d2]);
                        }
                    }
                    }
            }

            /* Phase 1.5: GPU KV cache bulk store. kcl/vcl already hold
             * n_tokens contiguous F16 GQA rows starting at start_pos
             * (identical layout to the device cache) -- one async copy
             * per K/V per chunk, replacing n_tokens*n_kv_heads launches. */
            #ifdef PICOLM_GPU
            if (gpu_ok && m->gpu.kv_active &&
                kv_type_gpu_capable(s->kv_type_k) && kv_type_gpu_capable(s->kv_type_v)) {
                picolm_gpu_kv_store_rows(1, this_attn_ord, start_pos, n_tokens,
                                         kcl + (size_t)start_pos * s->kv_row_size_k,
                                         s->kv_row_size_k, n_kv_heads, head_dim,
                                         seq_len, gpu_dev);
                picolm_gpu_kv_store_rows(0, this_attn_ord, start_pos, n_tokens,
                                         vcl + (size_t)start_pos * s->kv_row_size_v,
                                         s->kv_row_size_v, n_kv_heads, head_dim,
                                         seq_len, gpu_dev);
                }
#endif

            /* Zero init xb_batch for attention accumulation */
            if (n_tokens >= 8) { batch_rowzero_ctx_t zc = { xb_batch, (size_t)max_dim }; tensor_parallel_for(n_tokens, batch_rowzero_task, &zc); }
            else memset(xb_batch, 0, (size_t)n_tokens * max_dim * sizeof(float));

            /* Hadamard rotation of Q before attention (prefill) */
            if (s->kv_hadamard_k) {
                for (bi = 0; bi < n_tokens; bi++) {
                    float *q_pos = q_batch + bi * q_dim;
                    for (int h = 0; h < n_heads; h++) {
                        picolm_hadamard_transform(q_pos + h * head_dim, head_dim, s->kv_hadamard_size);
                    }
                }
            } else if (s->kv_type_k == KV_CACHE_TQ3 || s->kv_type_k == KV_CACHE_TQ4) {
                /* TQ3/TQ4 K: Q is NOT rotated in the batched prefill path.
                 *
                 * Both TQ cache types store K WHT-rotated, but every reader of
                 * the K cache in this path inverts that rotation when it
                 * dequantizes the rows -- attn_pack_k_row() ->
                 * ad_deq_tq_row(inv_wht=1) for the tiled path, and
                 * ad_deq_tq_row/scale_add_tq3_f32 in attention_group_ref() for
                 * the grouped path -- so scores are plain dot products in head
                 * space and the query must stay in the original domain.
                 *
                 * Rotating Q here (as TQ4 used to) computed
                 * dot(rotated_Q, unrotated_K): garbage scores that collapsed
                 * the softmax of an otherwise-healthy TQ4 K cache (top logit
                 * 12.5 -> 3.0 against a -13.9 uniform baseline), so the model
                 * emitted one repeated token. Only the readers that keep K in
                 * the rotated domain may rotate Q: attn_core() ->
                 * vec_dot_tq4_f32 on the single-token decode path, and
                 * ad_chunk_impl() -> ad_deq_row(is_k=1) ->
                 * ad_deq_tq_row(inv_wht=0) on the generic decode path. */
            }

            /* Clear GPU tensor: batch_attention_layer's internal matmul_batch
             * calls use KV cache tiles (F16 on CPU), NOT GPU weight tensors.
             * Stale gpu_tensor from attn_q projection would cause the GPU
             * dispatch to use the wrong tensor dimensions and crash. */
#ifdef PICOLM_GPU
            tensor_set_gpu_tensor(NULL, 0);
#endif
            #ifdef PICOLM_GPU
            /* Phase 1: GPU attention prefill path */
            if (gpu_ok && m->gpu.kv_active && kv_type_gpu_capable(s->kv_type_k) && kv_type_gpu_capable(s->kv_type_v) &&
                s->kv_head_stride_k == s->kv_head_stride_v) {
                if (picolm_gpu_attention_prefill(xb_batch, q_batch,
                                                  this_attn_ord, start_pos, n_tokens,
                                                  n_heads, c->n_kv_heads, head_dim,
                                                  seq_len, gpu_dev, c->n_swa_layer[l])) {
                    /* GPU attention succeeded */
                } else {
                    batch_attention_layer(xb_batch, q_batch, kcl, vcl,
                                          n_tokens, start_pos,
                                          n_heads, c->n_kv_heads, head_dim,
                                          max_dim, (int)s->kv_type_k, (int)s->kv_type_v,
                                          s->kv_row_size_k, s->kv_row_size_v,
                                          s->kv_head_stride_k, s->kv_head_stride_v,
                                          attn_scale,
                                          c->n_swa_layer[l]);
                }
            } else
#endif
            {
                PP_MARK(3);
                /* Batched attention: all tokens, all heads, one thread dispatch */
                batch_attention_layer(xb_batch, q_batch, kcl, vcl,
                                      n_tokens, start_pos,
                                      n_heads, c->n_kv_heads, head_dim,
                                      max_dim, (int)s->kv_type_k, (int)s->kv_type_v,
                                      s->kv_row_size_k, s->kv_row_size_v,
                                      s->kv_head_stride_k, s->kv_head_stride_v,
                                      attn_scale,
                                      c->n_swa_layer[l]);
            }
        }
        PP_MARK(4);
        /* Dump attn_raw (pre-gate) for comparison */
        if (_SSM_DBG && l == 3) {
            int lt = n_tokens - 1;
            fprintf(stderr, "[DBG CPU attn_raw l=%d] last[:4]={%.6f,%.6f,%.6f,%.6f}\n", l,
                xb_batch[lt*max_dim], xb_batch[lt*max_dim+1], xb_batch[lt*max_dim+2], xb_batch[lt*max_dim+3]);
            /* Per-KV-head RMS */
            fprintf(stderr, "[DBG CPU attn_raw l=3] per-kv-head RMS:");
            for (int kh = 0; kh < c->n_kv_heads; kh++) {
                double r = 0;
                for (int qh = kh * (n_heads / c->n_kv_heads);
                     qh < (kh + 1) * (n_heads / c->n_kv_heads); qh++) {
                    for (int d = 0; d < head_dim; d++)
                        r += xb_batch[lt*max_dim + qh*head_dim + d] *
                             xb_batch[lt*max_dim + qh*head_dim + d];
                }
                r = sqrt(r / (head_dim * (n_heads / c->n_kv_heads)));
                fprintf(stderr, " h%d=%.4f", kh, (float)r);
            }
            fprintf(stderr, "\n");
        }

        /* Hadamard rotation of attention output back to original space (prefill) */
        if (s->kv_hadamard_v) {
            for (bi = 0; bi < n_tokens; bi++) {
                float *xb_pos = xb_batch + bi * max_dim;
                for (int h = 0; h < n_heads; h++) {
                    picolm_hadamard_transform(xb_pos + h * head_dim, head_dim, s->kv_hadamard_size);
                }
            }
        } else if (s->kv_type_v == KV_CACHE_TQ3) {
            /* TQ3 V-path: scale_add_tq3_f32 already applies inverse WHT internally */
        } else if (s->kv_type_v == KV_CACHE_TQ4) {
            /* TQ4 V-path: scale_add_tq4_f32 already applies inverse WHT internally */
        }

        /* Dump gate values for comparison */
        if (_SSM_DBG && l == 3) {
            int lt = n_tokens - 1;
            fprintf(stderr, "[DBG CPU attn_gate l=%d] last[:4]={%.6f,%.6f,%.6f,%.6f}\n", l, gate_batch[lt*q_dim], gate_batch[lt*q_dim+1], gate_batch[lt*q_dim+2], gate_batch[lt*q_dim+3]);
        }
        /* Dump attention output for comparison - BEFORE gate sigmoid */
        if (_SSM_DBG && l == 3) {
            int lt = n_tokens - 1;
            fprintf(stderr,"[DBG CPU attn_O l=3 per-head RMS (pre-gate): ");
            for(int h=0;h<n_heads;h++){double hr=0;for(int d=0;d<head_dim;d++)hr+=xb_batch[lt*max_dim+h*head_dim+d]*xb_batch[lt*max_dim+h*head_dim+d];fprintf(stderr,"h%d=%.4f ",h,sqrt(hr/head_dim));}
            fprintf(stderr,"\n");
        }
        /* Apply Qwen3.5 attention gate (sigmoid, element-wise multiply on attention output before proj) */
        if (c->has_ssm && lw->is_attn_layer) {
                        for (bi = 0; bi < n_tokens; bi++) {
                float *xb = xb_batch + bi * max_dim;
                float *gate = gate_batch + bi * q_dim;
                for (int i = 0; i < q_dim; i++) {
                    float g = 1.0f / (1.0f + expf(-gate[i]));
                    xb[i] *= g;
                }
            }
        }
        /* After gate sigmoid */
        if (_SSM_DBG && l == 3) {
            int lt = n_tokens - 1;
            double cr2=0;for(int _i=0;_i<q_dim;_i++)cr2+=xb_batch[lt*max_dim+_i]*xb_batch[lt*max_dim+_i];
            fprintf(stderr, "[DBG CPU attn_gated l=%d] last[:4]={%.6f,%.6f,%.6f,%.6f} token_rms=%.6f\n", l, xb_batch[lt*max_dim], xb_batch[lt*max_dim+1], xb_batch[lt*max_dim+2], xb_batch[lt*max_dim+3], sqrt(cr2/q_dim));
        }
        /* Output projection (batched) */
        /* Note: xb_batch has stride max_dim, but attention output is q_dim wide.
         * matmul_batch requires stride == n, so we copy to compact buffer. */
        { float *attn_out_batch = NULL;
          if (max_dim > q_dim) {
              attn_out_batch = prefill_attn_out_buf((size_t)n_tokens * q_dim);
              if (attn_out_batch) {
                  batch_rowcopy_ctx_t cc = { attn_out_batch, xb_batch, (size_t)q_dim, (size_t)max_dim, (size_t)q_dim };
                  tensor_parallel_for(n_tokens, batch_rowcopy_task, &cc);
              }
          }
          tensor_set_repacked(m->repack_used[6+l*9] ? m->repack_buffers[6+l*9] : NULL);
#ifdef PICOLM_GPU
          if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)m->gpu.layers[l].attn_output, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
          matmul_batch(xb2_batch, attn_out_batch ? attn_out_batch : xb_batch, n_tokens, lw->attn_output, q_dim, dim, lw->type_attn_output);
          if (qp_tok >= 0) qprobe_layer(l, "attn", xb2_batch + (size_t)qp_tok * dim, dim, qp_pos);
          if (getenv("PICOLM_L0DBG") && l == 0) {
              int lt = n_tokens - 1;
              fprintf(stderr, "[L0DBG CPU outproj][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                  xb2_batch[lt*dim], xb2_batch[lt*dim+1], xb2_batch[lt*dim+2], xb2_batch[lt*dim+3]);
          }
          if (_SSM_DBG && l == 3) {
              int lt = n_tokens - 1;
              fprintf(stderr, "[DBG CPU outproj l=%d] last[:4]={%.6f,%.6f,%.6f,%.6f}\n", l, xb2_batch[lt*dim], xb2_batch[lt*dim+1], xb2_batch[lt*dim+2], xb2_batch[lt*dim+3]);
          }
        }
                tensor_set_repacked(NULL);

        /* Residual: x += attn_out (deferred for parallel residual).
         * SenseNova mHC attention layers: the attention output y (xb2_batch)
         * is NOT added -- it is routed into the two streams (merge 1), then
         * router 2 forms the FFN branch from the updated streams. gates1
         * (attn router) are replaced in mhc_routl by gates2 (FFN router). */
        if (mhc_attn) {
            {
                mhc_merge_ctx_t mc = { x_batch, mhc_strb, xb2_batch, mhc_routl, dim, 0 };
                tensor_parallel_for(n_tokens, mhc_merge_task, &mc);
            }
            for (bi = 0; bi < n_tokens; bi++) {
                memcpy(mhc_concat + (size_t)bi * 2 * dim, x_batch + (size_t)bi * dim, dim4);
                memcpy(mhc_concat + (size_t)bi * 2 * dim + dim, mhc_strb + (size_t)bi * dim, dim4);
            }
            tensor_set_repacked(NULL);
            matmul_batch(mhc_routl, mhc_concat, n_tokens, lw->mhc_ffn_w, 2 * dim, 8, GGUF_TYPE_F32);
            {
                mhc_route_ctx_t rc = { mhc_branch, mhc_routl, x_batch, mhc_strb,
                                       mhc_routl, (const float *)lw->mhc_ffn_b, dim };
                tensor_parallel_for(n_tokens, mhc_route_task, &rc);
            }
        } else if (!c->use_parallel_residual) {
            batch_add_ctx_t ac = { x_batch, xb2_batch, dim };
            tensor_parallel_for(n_tokens, batch_add_task, &ac);
        }
        if (getenv("PICOLM_L0DBG") && l == 0) {
            int lt = n_tokens - 1;
            fprintf(stderr, "[L0DBG CPU bx_post_attn][:4]={%.6f,%.6f,%.6f,%.6f}\n",
                x_batch[lt*dim], x_batch[lt*dim+1], x_batch[lt*dim+2], x_batch[lt*dim+3]);
        }

        PP_MARK(5);
        /* FFN (MoE or dense) */
        if (c->has_moe && lw->ffn_gate_exps) {
            for (bi = 0; bi < n_tokens; bi++) {
                rmsnorm(xb_batch + bi * dim, x_batch + bi * dim, s->post_attn_norm_w[l], dim, c->rms_norm_eps);
            }
#ifdef PICOLM_GPU
            tensor_set_gpu_tensor(NULL, 0);   /* else the router matmul runs on attn_output's GPU copy */
#endif
            moe_forward_batch(m, s, xb_batch, xb2_batch, n_tokens, lw);
            for (bi = 0; bi < n_tokens; bi++) {
                float *a = x_batch + bi * dim, *b = xb2_batch + bi * dim;
                for (int d2 = 0; d2 < dim; d2++) a[d2] += b[d2];
            }
        } else {
            /* FFN RMSNorm (skip for parallel residual: uses saved normalized input).
             * SenseNova mHC: norm source is the FFN router's branch. */
            if (!c->use_parallel_residual) {
                batch_rmsnorm_ctx_t fc = { xb_batch, mhc_attn ? mhc_branch : x_batch,
                                           s->post_attn_norm_w[l], dim, c->rms_norm_eps };
                tensor_parallel_for(n_tokens, batch_rmsnorm_task, &fc);
                if (qp_tok >= 0) qprobe_layer(l, "ffn_norm", xb_batch + (size_t)qp_tok * dim, dim, qp_pos);
            }

            /* FFN gate+up (batched dual) */
            tensor_set_repacked(m->repack_used[7+l*9] ? m->repack_buffers[7+l*9] : NULL);
            if (c->use_parallel_residual) {
                /* Parallel residual: FFN input is the saved attn_norm output in
                 * hb2_batch (saved before attention). The up output needs n_ffn
                 * space but xb_batch is only max_dim wide -- writing there
                 * overflows into q/k/v/hb/hb2 batch buffers.
                 * Fix: copy the saved input from hb2_batch back to xb_batch
                 * (dim-sized, fits), then use hb2_batch as the up output.
                 * xb_batch is free at this point: the attention output was
                 * consumed by the o_proj matmul and written to xb2_batch. */
                for (bi = 0; bi < n_tokens; bi++)
                    memcpy(xb_batch + bi * max_dim, hb2_batch + bi * ffn_buf_size, dim * sizeof(float));
                matmul_dual_batch(hb_batch, hb2_batch, xb_batch, n_tokens,
                                  lw->ffn_gate, lw->ffn_up, dim, n_ffn,
                                  lw->type_ffn_gate, lw->type_ffn_up);
            } else {
                matmul_dual_batch(hb_batch, hb2_batch, xb_batch, n_tokens,
                                  lw->ffn_gate, lw->ffn_up, dim, n_ffn,
                                  lw->type_ffn_gate, lw->type_ffn_up);
            }
            tensor_set_repacked(NULL);
            if (qp_tok >= 0) {
                qprobe_layer(l, "gate", hb_batch + (size_t)qp_tok * n_ffn, n_ffn, qp_pos);
                qprobe_layer(l, "up", hb2_batch + (size_t)qp_tok * n_ffn, n_ffn, qp_pos);
            }

            /* SiLU + mul (parallelized over tokens) */
            {
                silu_mul_ctx_t sctx = { hb_batch, hb2_batch, n_ffn };
                tensor_parallel_for(n_tokens, silu_mul_task, &sctx);
            }
            if (qp_tok >= 0)
                qprobe_layer(l, "swiglu", hb_batch + (size_t)qp_tok * n_ffn, n_ffn, qp_pos);

            /* FFN down (batched) */
            tensor_set_repacked(m->repack_used[8+l*9] ? m->repack_buffers[8+l*9] : NULL);
#ifdef PICOLM_GPU
            if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)m->gpu.layers[l].ffn_down, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
            if (c->use_parallel_residual) {
                matmul_batch(xb_batch, hb_batch, n_tokens, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
                tensor_set_repacked(NULL);
                /* Parallel residual: add both attn_out (in xb2_batch) and ffn_out (in xb_batch) */
                {
                    batch_add2_ctx_t a2 = { x_batch, xb2_batch, xb_batch, dim };
                    tensor_parallel_for(n_tokens, batch_add2_task, &a2);
                }
            } else {
                matmul_batch(xb2_batch, hb_batch, n_tokens, lw->ffn_down, n_ffn, dim, lw->type_ffn_down);
                tensor_set_repacked(NULL);
                if (qp_tok >= 0) qprobe_layer(l, "ffn", xb2_batch + (size_t)qp_tok * dim, dim, qp_pos);
                /* Residual: x += ffn_out. SenseNova mHC: routed merge into
                 * both streams instead; kind-2 (exit) blocks then fold the
                 * average of the two streams into x_batch. */
                if (mhc_attn) {
                    mhc_merge_ctx_t mc = { x_batch, mhc_strb, xb2_batch, mhc_routl, dim, mhc_exit };
                    tensor_parallel_for(n_tokens, mhc_merge_task, &mc);
                } else {
                    batch_add_ctx_t fa = { x_batch, xb2_batch, dim };
                    tensor_parallel_for(n_tokens, batch_add_task, &fa);
                }
            }
        }
        steer_hook(l, x_batch, n_tokens, dim, start_pos);
        PP_MARK(6);
        /* Per-layer RMS tracking (CPU) */
        /* Per-layer RMS tracking (debug only, disabled) */
        /* if ((l % 5 == 0 || l >= c->n_layers - 3) && n_tokens == 1) { ... } */
#ifdef PICOLM_VIZ
        viz_push_batch(l, start_pos, x_batch, n_tokens, dim);
#endif
        if (_PICOLM_DBG_RUNTIME && (l < 3 || l == c->n_layers - 1
                                    || getenv("PICOLM_SSM_DBG")[0] == '2')) {
            int lt = n_tokens - 1;
            fprintf(stderr, "[CPU PFX l=%d] bx_last[:4]={%.6f,%.6f,%.6f,%.6f}\n", l, x_batch[lt*dim], x_batch[lt*dim+1], x_batch[lt*dim+2], x_batch[lt*dim+3]);
        }
        BENCH_LAYER_END(l, 1);
    }

    pp_report(n_tokens, c->n_layers);
    if (all_logits && out_logits) {
        /* Per-position logits: norm every row, then one batched head
         * projection. out_logits[i] predicts the token at
         * start_pos + i + 1. */
        float *normed = (float *)malloc((size_t)n_tokens * (size_t)dim * sizeof(float));
        if (!normed) { fprintf(stderr, "OOM: prefill all-logits\n"); free(buf); return NULL; }
        for (int _bi = 0; _bi < n_tokens; _bi++) {
            float *src = x_batch + (size_t)_bi * dim;
            float *dst = normed + (size_t)_bi * dim;
            if (s->output_norm_b) layernorm(dst, src, s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);
            else rmsnorm(dst, src, s->output_norm_w, dim, c->rms_norm_eps);
        }
        tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
#ifdef PICOLM_GPU
        if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)m->gpu.output, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
        matmul_batch(out_logits, normed, n_tokens, w->output, dim, c->vocab_size, w->type_output);
        tensor_set_repacked(NULL);
#ifdef PICOLM_GPU
        tensor_set_gpu_tensor(NULL, 0);
#endif
        free(normed);
        free(buf);
        return s->logits;
    }
    if (!do_output) {
        if (x_out) {
            for (int _bi = 0; _bi < n_tokens; _bi++)
                memcpy(x_out + (size_t)_bi * dim,
                       x_batch + (size_t)_bi * dim,
                       (size_t)dim * sizeof(float));
        }
        free(buf);
        return s->logits;
    }
    /* Final norm + output (last token only) */
    float *last_x = x_batch + (n_tokens - 1) * dim;
    if (s->output_norm_b) {
        layernorm(s->x, last_x, s->output_norm_w, s->output_norm_b, dim, c->rms_norm_eps);
    } else {
        rmsnorm(s->x, last_x, s->output_norm_w, dim, c->rms_norm_eps);
    }
    tensor_set_repacked(m->repack_used[1] ? m->repack_buffers[1] : NULL);
    /* Diagnostic: dump CPU prefill hidden state before output projection */
    if (getenv("PICOLM_DBG")) {
        double cr=0; for(int _i=0;_i<dim;_i++){float a=s->x[_i];cr+=a*a;}
        for(int _i=0;_i<32;_i++) fprintf(stderr,"%s%.6f",_i?",":"",s->x[_i]);
        fprintf(stderr, "} rms_full=%.6f\n",sqrtf(cr/dim));
        fflush(stderr);
    }
#ifdef PICOLM_GPU
    if (gpu_ok) tensor_set_gpu_tensor((picolm_gpu_tensor_t *)m->gpu.output, gpu_dev); else tensor_set_gpu_tensor(NULL, 0);
#endif
    if (qp_tok >= 0) qprobe_final(s->x, dim, qp_pos);
    matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    tensor_set_repacked(NULL);
    if (qp_tok >= 0) {
        qprobe_logits(s->logits, c->vocab_size, qp_pos);
        qprobe_end();
    }

    /* DEBUG: dump top-5 logits for last prefill token */
    if (getenv("PICOLM_DBG_PREFILL")) {
        float *logits = s->logits;
        int vocab = c->vocab_size;
        int top_n = 5;
        /* Find top-N logits */
        for (int k = 0; k < top_n; k++) {
            float best = -1e30f; int best_i = -1;
            for (int v = 0; v < vocab; v++) {
                if (logits[v] > best) { best = logits[v]; best_i = v; }
            }
            fprintf(stderr, "[PREFILL_LOGIT] top[%d]: token=%d val=%.4f\n", k, best_i, best);
            logits[best_i] = -1e30f; /* mask for next iteration */
        }
        /* Restore */
        matmul(s->logits, s->x, w->output, dim, c->vocab_size, w->type_output);
    }

    /* Clear GPU tensor handle so generation path doesn't inherit stale handle */
#ifdef PICOLM_GPU
    tensor_set_gpu_tensor(NULL, 0);
#endif

    /* Diagnostic: dump CPU prefill logits top-5 */
    { extern void ssm_prefill_step_prof_report(void); ssm_prefill_step_prof_report(); }
    free(buf);
    return s->logits;
}

