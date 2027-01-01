/* kvstream_mock: compiles the REAL backend_gpu_kvstream.cuh on the CPU against a mock GPU runtime and checks
 * its output against a double-precision reference.
 *
 *   make test-kv-stream-mock        (preprocesses  K<<<cfg>>>(args)  into  K(mock_cfg(cfg), args)  with sed)
 *
 * What the mock models faithfully (this is what a missing fence/ordering bug needs to show up):
 *   - streams are queues; ops run LAZILY, in random interleavings across streams, one whole op at a time;
 *   - cudaMemcpyAsync reads its source and writes its destination when the op EXECUTES, not when enqueued;
 *   - cudaStreamWaitEvent binds to the most recent cudaEventRecord made BEFORE the call (no record => no-op);
 *   - host-blocking calls (StreamSynchronize / DeviceSynchronize) just run the scheduler;
 *   - fresh device allocations are filled with garbage (0xCD) or NaN bytes (PICOLM_KV_STREAM_POISON=1).
 * What it does NOT model: real kernels (the mock kernels implement the same contract: span window, partial
 * (max,sum,acc) layout with split_off/n_splits_total, chained (O,m,l) state), timing, or hardware limits. The
 * FA3 chain itself is proven separately by tests/fa3_emu.cpp, the schedule by tests/test_kv_stream.c.
 *
 * KV "formats": type 0 = bf16-truncated (2 B/elem), type 1 = int8 with a per-head float scale (hd+4 B/head).
 * Using type 1 for K and 0 for V exercises mixed strides and the per-position quant store path. */
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <deque>
#include <functional>
#include <algorithm>
#include <random>
#include <string>
#include <thread>
#include <mutex>
#include <chrono>
#include <memory>
#include <atomic>
using std::min;

#define PICOLM_GPU_MAX_DEVICES 1
#define gpuSuccess 0
#define gpuMemcpyHostToDevice 1
#define gpuMemcpyDeviceToHost 2
#define gpuHostRegisterPortable 1
#define gpuEventDisableTiming 2
#define cudaStreamNonBlocking 1
#define ATTN_DECODE_MAX_SPLITS 512
#define ATTN_DECODE_TARGET_CHUNK 64
typedef int gpuStream_t;
typedef int gpuEvent_t;
struct dim3 { unsigned x, y, z; dim3(unsigned a = 1, unsigned b = 1, unsigned c = 1) : x(a), y(b), z(c) {} };
struct MockCfg { dim3 grid; int block; size_t smem; gpuStream_t stream; };
static MockCfg mock_cfg(dim3 g, int b, size_t sm, gpuStream_t s) { return MockCfg{g, b, sm, s}; }
static MockCfg mock_cfg(int g, int b, size_t sm, gpuStream_t s) { return MockCfg{dim3((unsigned)g), b, sm, s}; }
static MockCfg mock_cfg(dim3 g, int b, unsigned sm, gpuStream_t s) { return MockCfg{g, b, sm, s}; }

/* ------------------------------------------------------------------ mock runtime */
struct MOp { std::function<void()> run; int ev = -1; long gen = 0; bool wait = false; };
struct MEv { long rec = 0, done = 0; };
static std::vector<std::deque<MOp>> g_streams(1);
static std::vector<MEv> g_events(1);
static std::mt19937 g_rng(1);
static int g_deadlock = 0;
static int g_starve = -1;                 /* stream that is only rarely scheduled (lets other streams run far ahead of it) */
static unsigned long long g_ops_run = 0;

static std::recursive_mutex g_mu;
static bool mock_step_nolock()
{
    std::vector<int> ok;
    for (size_t s = 0; s < g_streams.size(); s++) {
        if (g_streams[s].empty()) continue;
        const MOp &o = g_streams[s].front();
        if (o.wait && g_events[(size_t)o.ev].done < o.gen) continue;
        ok.push_back((int)s);
    }
    if (ok.empty()) return false;
    if (g_starve >= 0 && ok.size() > 1 && g_rng() % 40 != 0)
        ok.erase(std::remove(ok.begin(), ok.end(), g_starve), ok.end());
    if (ok.empty()) return false;
    const int s = ok[g_rng() % ok.size()];
    MOp o = std::move(g_streams[(size_t)s].front());
    g_streams[(size_t)s].pop_front();
    if (!o.wait && o.run) o.run();
    g_ops_run++;
    return true;
}
static bool mock_step() { std::lock_guard<std::recursive_mutex> l(g_mu); return mock_step_nolock(); }
/* Block the calling thread until done() holds, executing queued "GPU" ops meanwhile (like a host thread waiting on
 * a device that runs by itself). Gives up after ~20 s without progress: that is a deadlock in the code under test. */
static void mock_wait(const std::function<bool()> &done, const char *what)
{
    long idle = 0;
    for (;;) {
        { std::lock_guard<std::recursive_mutex> l(g_mu);
          if (done()) return;
          if (mock_step_nolock()) { idle = 0; continue; } }
        if (++idle > 400000) { fprintf(stderr, "MOCK DEADLOCK in %s\n", what); exit(2); }
        std::this_thread::sleep_for(std::chrono::microseconds(50));
    }
}
static int gpuStreamSynchronize(gpuStream_t s) { mock_wait([s] { return g_streams[(size_t)s].empty(); }, "StreamSynchronize"); return 0; }
static int gpuDeviceSynchronize()
{
    mock_wait([] { for (auto &q : g_streams) if (!q.empty()) return false; return true; }, "DeviceSynchronize");
    return 0;
}
static int gpuSetDevice(int) { return 0; }
static int gpuEventSynchronize(gpuEvent_t e)
{
    long g; { std::lock_guard<std::recursive_mutex> l(g_mu); g = g_events[(size_t)e].rec; }
    if (g == 0) return 0;
    mock_wait([e, g] { return g_events[(size_t)e].done >= g; }, "EventSynchronize");
    return 0;
}
static int gpuStreamCreateWithFlags(gpuStream_t *s, int) { std::lock_guard<std::recursive_mutex> l(g_mu); g_streams.emplace_back(); *s = (int)g_streams.size() - 1; return 0; }
static int gpuStreamDestroy(gpuStream_t) { return 0; }
static int gpuEventCreateWithFlags(gpuEvent_t *e, int) { std::lock_guard<std::recursive_mutex> l(g_mu); g_events.emplace_back(); *e = (int)g_events.size() - 1; return 0; }
static int gpuEventDestroy(gpuEvent_t) { return 0; }
static int gpuEventCreate(gpuEvent_t *e) { return gpuEventCreateWithFlags(e, 0); }
static int gpuEventElapsedTime(float *ms, gpuEvent_t, gpuEvent_t) { *ms = 0.25f; return 0; }
static int gpuEventRecord(gpuEvent_t e, gpuStream_t s)
{
    std::lock_guard<std::recursive_mutex> l(g_mu);
    const long g = ++g_events[(size_t)e].rec;
    MOp o; o.run = [e, g] { g_events[(size_t)e].done = std::max(g_events[(size_t)e].done, g); };
    g_streams[(size_t)s].push_back(std::move(o));
    return 0;
}
static int gpuStreamWaitEvent(gpuStream_t s, gpuEvent_t e, unsigned)
{
    std::lock_guard<std::recursive_mutex> l(g_mu);
    const long g = g_events[(size_t)e].rec;          /* binds to the record made so far; none => returns immediately */
    if (g == 0) return 0;
    MOp o; o.wait = true; o.ev = e; o.gen = g;
    g_streams[(size_t)s].push_back(std::move(o));
    return 0;
}
/* host memory the test declares PAGEABLE (not page-locked): the driver stages those copies */
static std::vector<std::pair<const char *, size_t>> g_pageable;
static bool is_pageable(const void *p) { for (auto &r : g_pageable) if ((const char *)p >= r.first && (const char *)p < r.first + r.second) return true; return false; }
static int gpuMemcpyAsync(void *dst, const void *src, size_t n, int kind, gpuStream_t s)
{
    if (kind == gpuMemcpyHostToDevice && is_pageable(src)) {            /* pageable H2D: source is captured at CALL time */
        auto tmp = std::make_shared<std::vector<char>>((const char *)src, (const char *)src + n);
        MOp o; o.run = [dst, tmp] { memcpy(dst, tmp->data(), tmp->size()); };
        std::lock_guard<std::recursive_mutex> l(g_mu); g_streams[(size_t)s].push_back(std::move(o)); return 0;
    }
    if (kind == gpuMemcpyDeviceToHost && is_pageable(dst)) {            /* pageable D2H: the call returns only when the copy is done */
        auto done = std::make_shared<bool>(false);
        MOp o; o.run = [dst, src, n, done] { memcpy(dst, src, n); *done = true; };
        { std::lock_guard<std::recursive_mutex> l(g_mu); g_streams[(size_t)s].push_back(std::move(o)); }
        mock_wait([done] { return *done; }, "pageable D2H memcpy");
        return 0;
    }
    MOp o; o.run = [dst, src, n] { memcpy(dst, src, n); };
    std::lock_guard<std::recursive_mutex> l(g_mu); g_streams[(size_t)s].push_back(std::move(o));
    return 0;
}
/* an independent "GPU": executes queued ops with random pauses so the host threads run ahead of it */
static std::atomic<bool> g_gpu_run{false};
static std::thread g_gpu_thread;
static void gpu_thread_start()
{
    g_gpu_run = true;
    g_gpu_thread = std::thread([] {
        std::mt19937 r(12345);
        while (g_gpu_run) {
            { std::lock_guard<std::recursive_mutex> l(g_mu); mock_step_nolock(); }
            const unsigned x = r() % 16;
            if (x == 0) std::this_thread::sleep_for(std::chrono::microseconds(r() % 300)); else std::this_thread::yield();
        }
    });
}
static void gpu_thread_stop() { g_gpu_run = false; if (g_gpu_thread.joinable()) g_gpu_thread.join(); }
static size_t g_dev_alloc_cap = (size_t)-1;           /* gpuMalloc refuses single allocations larger than this */
static std::vector<void *> g_allocs;
static int gpuMalloc(void **p, size_t n)
{
    std::lock_guard<std::recursive_mutex> l(g_mu);
    if (n > g_dev_alloc_cap) { *p = nullptr; return 2; }
    *p = malloc(n ? n : 1);
    memset(*p, 0xCD, n);                              /* uninitialised device memory must never be read */
    g_allocs.push_back(*p);
    return *p ? 0 : 1;
}
static int gpuFree(void *p) { std::lock_guard<std::recursive_mutex> l(g_mu); if (!p) return 0; for (auto &a : g_allocs) if (a == p) { free(p); a = nullptr; return 0; } return 0; }
static int gpuMemset(void *p, int v, size_t n) { memset(p, v, n); return 0; }
static int g_reg_mode = 0;                /* 1: the "driver" refuses ranges that are not page aligned (what some Windows setups do) */
static int g_reg_live = 0, g_reg_calls = 0;
static int gpuHostRegister(void *p, size_t, unsigned) { g_reg_calls++; if (g_reg_mode == 2) return 1; if (g_reg_mode == 1 && ((uintptr_t)p & 4095)) return 1; g_reg_live++; return 0; }
static int gpuHostUnregister(void *) { g_reg_live--; return 0; }
static size_t g_host_limit = (size_t)-1, g_host_used = 0;      /* mock page-lock cap, to exercise the failure + diagnostics path */
static std::vector<std::pair<void *, size_t>> g_host_blocks;
static int gpuMallocHost(void **p, size_t n) {
    if (g_host_used + n > g_host_limit) { *p = nullptr; return 2; }
    *p = malloc(n); if (!*p) return 2; g_host_used += n; g_host_blocks.push_back({*p, n}); return 0;
}
static int gpuFreeHost(void *p) {
    for (auto &b : g_host_blocks) if (b.first == p) { g_host_used -= b.second; b.first = nullptr; break; }
    free(p); return 0;
}
static size_t g_mock_free = (size_t)3 << 30;         /* what cudaMemGetInfo reports as free */
static int gpuMemGetInfo(size_t *f, size_t *t) { *f = g_mock_free; *t = (size_t)24 << 30; return 0; }
static const char *gpuGetErrorString(int e) { return e ? "mock driver refusal" : "no error"; }
static int gpuGetLastError() { return 0; }
#ifdef _WIN32      /* build with -D_WIN32 to type-check the Windows-only diagnostic block */
struct MEMORYSTATUSEX { unsigned long dwLength, dwMemoryLoad; unsigned long long ullTotalPhys, ullAvailPhys, ullTotalPageFile, ullAvailPageFile, ullTotalVirtual, ullAvailVirtual, ullAvailExtendedVirtual; };
static int GlobalMemoryStatusEx(MEMORYSTATUSEX *m) { m->dwMemoryLoad = 61; m->ullTotalPhys = 80ull << 30; m->ullAvailPhys = 31ull << 30; m->ullTotalPageFile = 90ull << 30; m->ullAvailPageFile = 40ull << 30; return 1; }
#endif
static int gpu_ok(int e, const char *what) { if (e) fprintf(stderr, "gpu_ok failed: %s\n", what); return e == 0; }
static void gpu_dispatch_print(const char *) {}

typedef struct { gpuStream_t stream; int has_imma; float *attn_partial; size_t attn_partial_cap; int device; } gpu_device_ctx_t;
static gpu_device_ctx_t g_ctx = {0, 1, nullptr, 0, 0};
static int g_prof_calls = 0;
extern "C" int picolm_gpu_prof_slot(const char *) { return 1; }
extern "C" void picolm_gpu_prof_begin(int) { g_prof_calls++; }
extern "C" void picolm_gpu_prof_end(int) {}
extern "C" void picolm_gpu_prof_report(void) { g_prof_calls += 1000; }
static gpu_device_ctx_t *find_ctx(int) { return &g_ctx; }
static int select_ctx(gpu_device_ctx_t *) { return 1; }
static int reserve(float **ptr, size_t *cap, size_t bytes)
{
    if (*cap >= bytes) return 1;
    gpuFree(*ptr); void *p = nullptr; gpuMalloc(&p, bytes); *ptr = (float *)p; *cap = bytes; return 1;
}
static uint16_t *g_kv_k_dev[1], *g_kv_v_dev[1];
static size_t g_kv_k_cap[1], g_kv_v_cap[1];
static int g_kv_host_valid[1];

#include "backend_kv_stream.h"
#include "backend_kv_watermark.h"
#include "backend_gpu_kvstream_state.h"

/* ------------------------------------------------------------------ mock KV formats + kernels */
static int g_hd = 64, g_nkv = 2;
static inline uint16_t f2b(float f) { uint32_t u; memcpy(&u, &f, 4); return (uint16_t)(u >> 16); }
static inline float b2f(uint16_t h) { uint32_t u = (uint32_t)h << 16; float f; memcpy(&f, &u, 4); return f; }
static inline size_t head_bytes(int type, int hd) { return type == 0 ? (size_t)hd * 2 : (size_t)hd + 4; }
/* quantise+dequantise one head of hd floats into `out` bytes; returns the value each element decodes to */
static void quant_head(uint8_t *out, const float *x, int type, int hd, float *deq)
{
    if (type == 0) { for (int i = 0; i < hd; i++) { uint16_t b = f2b(x[i]); memcpy(out + 2 * i, &b, 2); deq[i] = b2f(b); } return; }
    float mx = 0; for (int i = 0; i < hd; i++) mx = std::max(mx, std::fabs(x[i]));
    const float sc = mx > 0 ? mx / 127.f : 1.f; memcpy(out, &sc, 4);
    for (int i = 0; i < hd; i++) { int q = (int)std::lround(x[i] / sc); q = std::max(-127, std::min(127, q)); ((int8_t *)(out + 4))[i] = (int8_t)q; deq[i] = q * sc; }
}
static inline float load_el(const uint8_t *head, int type, int d)
{
    if (type == 0) { uint16_t b; memcpy(&b, head + 2 * d, 2); return b2f(b); }
    float sc; memcpy(&sc, head, 4); return ((const int8_t *)(head + 4))[d] * sc;
}

static void picolm_gpu_kv_pack_store_kernel(MockCfg c, uint16_t *dst, const float *src, int total)
{ MOp o; o.run = [=] { for (int i = 0; i < total; i++) dst[i] = f2b(src[i]); }; g_streams[(size_t)c.stream].push_back(std::move(o)); }
static void picolm_gpu_kv_pack_store_strided_kernel(MockCfg c, uint16_t *dst, const float *src, int kv_dim, int n, int stride)
{ MOp o; o.run = [=] { for (int t = 0; t < n; t++) for (int i = 0; i < kv_dim; i++) dst[(size_t)t * kv_dim + i] = f2b(src[(size_t)t * stride + i]); }; g_streams[(size_t)c.stream].push_back(std::move(o)); }
static void picolm_gpu_kv_quant_store_kernel(MockCfg c, uint8_t *dst, const float *src, int kv_dim, int type)
{
    MOp o; o.run = [=] { float tmp[512]; for (int h = 0; h < kv_dim / g_hd; h++) quant_head(dst + h * head_bytes(type, g_hd), src + h * g_hd, type, g_hd, tmp); };
    g_streams[(size_t)c.stream].push_back(std::move(o));
}

static int g_use_warp = 0, g_use_tile = 0;
static int g_n_swa = 0;   /* SWA window for the current scenario (0 = full attention) */
static int attn_decode_warp_ok(int, int, int, int) { return g_use_warp; }
static int attn_decode_tile_ok(int, int, int, int) { return g_use_tile; }
static int attn_decode_tile_keys(void) { return 64; }

static void mock_decode_partials(float *pmax, float *psum, float *pacc, const float *q, const uint8_t *kb, const uint8_t *vb,
    int ord, int pos, int n_heads, int n_kv, int hd, int max_seq, size_t kps, size_t khs, size_t vhs, int n_splits, int chunk, int n_swa, int kt,
    int t_lo, int t_hi, int total, int off, size_t vps, int vt)
{
    const int kv_mul = n_heads / n_kv;
    for (int kh = 0; kh < n_kv; kh++) for (int sp = 0; sp < n_splits; sp++) {
        int t0 = t_lo + sp * chunk, t1 = std::min(t0 + chunk, t_hi);
        if (n_swa > 0) { int win = pos - n_swa + 1; if (t0 < win) t0 = win; }
        for (int g = 0; g < kv_mul; g++) {
            const float *qh = q + (size_t)(kh * kv_mul + g) * hd;
            double m = -1e30, l = 0; std::vector<double> acc(hd, 0.0);
            for (int t = t0; t < t1; t++) {
                const uint8_t *kr = kb + ((size_t)ord * max_seq + t) * kps + (size_t)kh * khs;
                const uint8_t *vr = vb + ((size_t)ord * max_seq + t) * vps + (size_t)kh * vhs;
                double s = 0; for (int d = 0; d < hd; d++) s += (double)qh[d] * load_el(kr, kt, d); s /= std::sqrt((double)hd);
                const double mn = std::max(m, s), r = std::exp(m - mn), w = std::exp(s - mn);
                l = l * r + w; for (int d = 0; d < hd; d++) acc[d] = acc[d] * r + w * load_el(vr, vt, d);
                m = mn;
            }
            const size_t idx = ((size_t)kh * total + off + sp) * kv_mul + g;
            pmax[idx] = (float)m; psum[idx] = (float)l; for (int d = 0; d < hd; d++) pacc[idx * hd + d] = (float)acc[d];
        }
    }
}
static int picolm_gpu_attention_decode_warp_launch(dim3 grid, gpuStream_t stream, float *pmax, float *psum, float *pacc, const float *q,
    const uint16_t *kv_k, const uint16_t *kv_v, int ord, int pos, int n_heads, int n_kv, int hd, int max_seq, size_t kps, size_t khs,
    size_t vhs, int n_splits, int chunk, int n_swa, int kt, int t_lo, int t_hi, int total, int off, size_t vps, int vt)
{
    const uint8_t *kb = (const uint8_t *)kv_k, *vb = (const uint8_t *)kv_v;
    (void)grid;
    MOp o; o.run = [=] { mock_decode_partials(pmax, psum, pacc, q, kb, vb, ord, pos, n_heads, n_kv, hd, max_seq, kps, khs, vhs, n_splits, chunk, n_swa, kt, t_lo, t_hi, total, off, vps, vt); };
    g_streams[(size_t)stream].push_back(std::move(o)); return 1;
}
/* the tile kernel has the warp launcher's contract (verified separately by tests/decode_tile_emu.cpp): same partials */
static int picolm_gpu_attention_decode_tile_launch(dim3 grid, gpuStream_t stream, float *pmax, float *psum, float *pacc, const float *q,
    const uint16_t *kv_k, const uint16_t *kv_v, int ord, int pos, int n_heads, int n_kv, int hd, int max_seq, size_t kps, size_t khs,
    size_t vhs, int n_splits, int chunk, int n_swa, int kt, int t_lo, int t_hi, int total, int off, size_t vps, int vt)
{ return picolm_gpu_attention_decode_warp_launch(grid, stream, pmax, psum, pacc, q, kv_k, kv_v, ord, pos, n_heads, n_kv, hd, max_seq, kps, khs, vhs, n_splits, chunk, n_swa, kt, t_lo, t_hi, total, off, vps, vt); }
static void picolm_gpu_attention_decode_split_kernel(MockCfg c, float *pmax, float *psum, float *pacc, const float *q, const uint16_t *kv_k,
    const uint16_t *kv_v, int ord, int pos, int n_heads, int n_kv, int hd, int max_seq, size_t kps, size_t khs, size_t vhs, int n_splits,
    int chunk, int n_swa, int kt, int t_lo, int t_hi, int total, int off, size_t vps, int vt)
{
    const uint8_t *kb = (const uint8_t *)kv_k, *vb = (const uint8_t *)kv_v;
    MOp o; o.run = [=] { mock_decode_partials(pmax, psum, pacc, q, kb, vb, ord, pos, n_heads, n_kv, hd, max_seq, kps, khs, vhs, n_splits, chunk, n_swa, kt, t_lo, t_hi, total, off, vps, vt); };
    g_streams[(size_t)c.stream].push_back(std::move(o));
}
static void picolm_gpu_attention_decode_merge_kernel(MockCfg c, float *xb, const float *pmax, const float *psum, const float *pacc,
    int n_heads, int n_kv, int hd, int total)
{
    MOp o; o.run = [=] {
        const int kv_mul = n_heads / n_kv;
        for (int kh = 0; kh < n_kv; kh++) for (int g = 0; g < kv_mul; g++) {
            double gm = -1e30; for (int s = 0; s < total; s++) gm = std::max(gm, (double)pmax[((size_t)kh * total + s) * kv_mul + g]);
            double den = 0; std::vector<double> num(hd, 0.0);
            for (int s = 0; s < total; s++) {
                const size_t idx = ((size_t)kh * total + s) * kv_mul + g; const double w = std::exp((double)pmax[idx] - gm);
                den += w * psum[idx]; for (int d = 0; d < hd; d++) num[d] += w * pacc[idx * hd + d];
            }
            for (int d = 0; d < hd; d++) xb[(size_t)(kh * kv_mul + g) * hd + d] = (float)(den > 0 ? num[d] / den : 0.0);
        }
    };
    g_streams[(size_t)c.stream].push_back(std::move(o));
}
static int picolm_gpu_attention_prefill_fa3_launch_ex(gpuStream_t stream, float *out, const float *q, const void *kv_k, const void *kv_v,
    int ord, int start_pos, int n_tokens, int n_heads, int n_kv, int hd, int max_seq, size_t kps, size_t khs, size_t vps, size_t vhs,
    int n_swa, int kt, int vt, int span_lo, int span_hi, float *wstate, int wflags)
{
    (void)ord; (void)max_seq;
    if (span_lo < 0 || span_lo % 64) return 0;
    const uint8_t *kb = (const uint8_t *)kv_k, *vb = (const uint8_t *)kv_v;     /* span pointers: key span_lo is row 0 */
    MOp o; o.run = [=] {
        const int kv_mul = n_heads / n_kv;
        for (int t = 0; t < n_tokens; t++) for (int h = 0; h < n_heads; h++) {
            const int kh = h / kv_mul, qpos = start_pos + t;
            float *st = wstate ? wstate + ((size_t)t * n_heads + h) * (hd + 2) : nullptr;
            double m = -1e30, l = 0; std::vector<double> acc(hd, 0.0);
            if (wflags & 1) { for (int d = 0; d < hd; d++) acc[d] = st[d]; m = st[hd]; l = st[hd + 1]; }
            const float *qh = q + ((size_t)t * n_heads + h) * hd;
            for (int key = std::max(span_lo, n_swa > 0 ? qpos - n_swa + 1 : span_lo); key < std::min(span_hi, qpos + 1); key++) {
                const uint8_t *kr = kb + (size_t)(key - span_lo) * kps + (size_t)kh * khs, *vr = vb + (size_t)(key - span_lo) * vps + (size_t)kh * vhs;
                double s = 0; for (int d = 0; d < hd; d++) s += (double)qh[d] * load_el(kr, kt, d); s /= std::sqrt((double)hd);
                const double mn = std::max(m, s), r = std::exp(m - mn), w = std::exp(s - mn);
                l = l * r + w; for (int d = 0; d < hd; d++) acc[d] = acc[d] * r + w * load_el(vr, vt, d);
                m = mn;
            }
            if (wflags & 2) { for (int d = 0; d < hd; d++) st[d] = (float)acc[d]; st[hd] = (float)m; st[hd + 1] = (float)l; }
            else for (int d = 0; d < hd; d++) out[((size_t)t * n_heads + h) * hd + d] = (float)(l > 0 ? acc[d] / l : 0.0);
        }
    };
    g_streams[(size_t)stream].push_back(std::move(o)); return 1;
}

/* the code under test, with  K<<<cfg>>>(args)  rewritten by the Makefile into  K(mock_cfg(cfg), args) */
#include "kvstream_mock_pp.inc"

/* ------------------------------------------------------------------ the experiment */
struct Model {
    int n_ord = 3, n_heads = 4, n_kv = 2, hd = 16, kt = 0, vt = 0, max_seq = 3072;
    size_t khs, vhs, kps, vps; int kv_dim;
    std::vector<std::vector<float>> tk, tv;           /* truth: dequantised K/V values the device must reproduce */
    std::vector<uint8_t> host_k, host_v;
    std::mt19937 rng{7};
    int fails = 0; double worst = 0; long checks = 0;
};
static Model M;

static void write_truth_rows(std::vector<float> &truth, int pos, int n, const std::vector<float> &rows, int type)
{
    std::vector<uint8_t> tmp(head_bytes(type, M.hd));
    for (int t = 0; t < n; t++) for (int h = 0; h < M.n_kv; h++)
        quant_head(tmp.data(), &rows[(size_t)t * M.kv_dim + h * M.hd], type, M.hd, &truth[(size_t)(pos + t) * M.kv_dim + h * M.hd]);
}
static void ref_attention(int ord, int qpos, const float *q, float *out)
{
    const int kv_mul = M.n_heads / M.n_kv;
    for (int h = 0; h < M.n_heads; h++) {
        const int kh = h / kv_mul; double m = -1e30, l = 0; std::vector<double> acc(M.hd, 0.0);
        for (int t = g_n_swa > 0 ? std::max(0, qpos - g_n_swa + 1) : 0; t <= qpos; t++) {
            double s = 0; for (int d = 0; d < M.hd; d++) s += (double)q[(size_t)h * M.hd + d] * M.tk[ord][(size_t)t * M.kv_dim + kh * M.hd + d];
            s /= std::sqrt((double)M.hd);
            const double mn = std::max(m, s), r = std::exp(m - mn), w = std::exp(s - mn);
            l = l * r + w; for (int d = 0; d < M.hd; d++) acc[d] = acc[d] * r + w * M.tv[ord][(size_t)t * M.kv_dim + kh * M.hd + d];
            m = mn;
        }
        for (int d = 0; d < M.hd; d++) out[(size_t)h * M.hd + d] = (float)(acc[d] / l);
    }
}

struct PassBufs { std::vector<float> k, v, q, out, exp; };
struct Pending { std::string what; int start, n; std::vector<PassBufs> pb; };
static std::vector<Pending> g_pending;     /* passes enqueued but not yet synchronised (the device may still be working on them) */

static void flush_pending()
{
    gpuDeviceSynchronize();
    for (Pending &P : g_pending) for (int o = 0; o < M.n_ord; o++) {
        PassBufs &b = P.pb[(size_t)o];
        double mx = 0, ref = 0;
        for (size_t i = 0; i < b.out.size(); i++) {
            if (std::isnan(b.exp[i])) continue;
            const double e = std::fabs((double)b.out[i] - b.exp[i]);
            if (!(e <= 1e9)) mx = 1e9; else mx = std::max(mx, e);
            ref = std::max(ref, (double)std::fabs(b.exp[i]));
        }
        const double rel = mx / (ref > 1e-6 ? ref : 1.0);
        M.checks++; M.worst = std::max(M.worst, rel);
        if (!(rel < 2e-5)) { if (M.fails < 8) printf("FAIL %s: start=%d n=%d layer %d err %.3e (|o|max %.3f)\n", P.what.c_str(), P.start, P.n, o, mx, ref); M.fails++; }
    }
    g_pending.clear();
}

/* One model forward pass over positions [start, start+n): every attention layer, then ONE device sync (like the model). */
static void forward_pass(int start, int n, const char *what, bool defer = false)
{
    std::vector<PassBufs> pb((size_t)M.n_ord);
    std::normal_distribution<float> nd(0.f, 1.f);
    for (int o = 0; o < M.n_ord; o++) {
        PassBufs &b = pb[(size_t)o];
        b.k.resize((size_t)n * M.kv_dim); b.v.resize(b.k.size()); b.q.resize((size_t)n * M.n_heads * M.hd);
        b.out.assign((size_t)n * M.n_heads * M.hd, -777.f); b.exp.resize(b.out.size());
        for (auto &x : b.k) x = nd(M.rng);
        for (auto &x : b.v) x = nd(M.rng);
        for (auto &x : b.q) x = nd(M.rng);
        write_truth_rows(M.tk[(size_t)o], start, n, b.k, M.kt); write_truth_rows(M.tv[(size_t)o], start, n, b.v, M.vt);
        if (!kvs_store(&g_ctx, 1, o, start, n, b.k.data(), M.kv_dim, M.kt, M.kps, 0, 0) ||
            !kvs_store(&g_ctx, 0, o, start, n, b.v.data(), M.kv_dim, M.vt, M.vps, 0, 0)) { printf("FAIL %s: store refused\n", what); M.fails++; return; }
        b.exp.assign(b.out.size(), std::nanf(""));                  /* NaN = "not sampled, skip" */
        { std::vector<int> sel; sel.push_back(0); sel.push_back(n - 1); sel.push_back(n / 2);
          for (int i = 0; i < 5 && n > 3; i++) sel.push_back((int)(M.rng() % (unsigned)n));
          for (int t : sel) ref_attention(o, start + t, &b.q[(size_t)t * M.n_heads * M.hd], &b.exp[(size_t)t * M.n_heads * M.hd]); }
        int ok;
        if (n == 1) ok = kvs_attn_decode(b.out.data(), b.q.data(), o, start, M.n_heads, M.n_kv, M.hd, M.max_seq, &g_ctx, 0, g_n_swa, M.kps, M.khs, M.vps, M.vhs, M.kt, M.vt);
        else        ok = kvs_attn_prefill(b.out.data(), b.q.data(), o, start, n, M.n_heads, M.n_kv, M.hd, M.max_seq, &g_ctx, 0, g_n_swa, M.kps, M.khs, M.vps, M.vhs, M.kt, M.vt);
        if (!ok) { printf("FAIL %s: attention refused (layer %d)\n", what, o); M.fails++; return; }
    }
    g_pending.push_back(Pending{what, start, n, std::move(pb)});
    if (!defer) flush_pending();
}

static int g_budget_min = 0;               /* PICOLM_KV_STREAM_MIB=auto: allocate with KVS_BUDGET_MIN (no resident prefix), grow later */
static int g_force_pageable = 0;           /* PICOLM_KV_STREAM_PAGEABLE=1 route */
static int g_prepinned = 0;               /* mirror came from picolm_gpu_host_alloc: reg_bytes = 0 */
static int setup(int kt, int vt, int R_tokens, int ubatch, int S, int W, int max_seq, int seed, int warp)
{
    M.kt = kt; M.vt = vt; M.max_seq = max_seq; M.hd = 16; g_hd = M.hd; M.n_kv = 2; g_nkv = 2; M.kv_dim = M.n_kv * M.hd;
    M.khs = head_bytes(kt, M.hd); M.vhs = head_bytes(vt, M.hd); M.kps = M.khs * M.n_kv; M.vps = M.vhs * M.n_kv;
    M.tk.assign((size_t)M.n_ord, std::vector<float>((size_t)max_seq * M.kv_dim, 0.f)); M.tv = M.tk;
    M.host_k.assign((size_t)M.n_ord * max_seq * M.kps, 0xEE); M.host_v.assign((size_t)M.n_ord * max_seq * M.vps, 0xEE);
    M.rng.seed(seed); g_rng.seed(seed * 7919 + 1); g_use_warp = warp;
    g_starve = (seed % 3 == 0) ? -1 : (seed % 3 == 1 ? 2 /* d2h */ : 1 /* h2d */);
    const int T = (ubatch + KVS_PAGE - 1) / KVS_PAGE + 1;
    const size_t per_tok = (M.kps + M.vps) * M.n_ord;
    const size_t budget = g_budget_min ? KVS_BUDGET_MIN : per_tok * (size_t)T * KVS_PAGE + (M.kps + M.vps) * (size_t)S * W + per_tok * (size_t)R_tokens + 1;
    if (g_budget_min) R_tokens = 0;
    char b[32]; snprintf(b, sizeof b, "%d", S); setenv("PICOLM_KV_STREAM_SLOTS", b, 1); snprintf(b, sizeof b, "%d", W); setenv("PICOLM_KV_STREAM_WAVE", b, 1);
    memset(&g_kvs[0], 0, sizeof g_kvs[0]);
    g_pageable.clear();
    if (g_reg_mode == 2 || g_force_pageable) { g_pageable.push_back({(const char *)M.host_k.data(), M.host_k.size()}); g_pageable.push_back({(const char *)M.host_v.data(), M.host_v.size()}); }
    const int rc = picolm_gpu_kv_stream_alloc(budget, M.n_ord, M.kps, M.vps, max_seq, ubatch, M.host_k.data(), M.host_v.data(), M.host_k.data(), g_prepinned ? 0 : M.host_k.size(), 0);
    if (rc != 1) { printf("FAIL setup rc=%d\n", rc); return 0; }
    if (g_kvs[0].plan.R != R_tokens) { printf("FAIL setup: R=%d wanted %d\n", g_kvs[0].plan.R, R_tokens); return 0; }
    return 1;
}

static void run_scenario(const char *name, int kt, int vt, int R, int ubatch, int S, int W, int seed, int warp)
{
    const int f0 = M.fails; const long c0 = M.checks;
    const int max_seq = 3072;
    if (!setup(kt, vt, R, ubatch, S, W, max_seq, seed, warp)) { M.fails++; return; }
    const bool conc = g_kvs[0].pageable;
    if (conc) gpu_thread_start();
    if (conc) printf("   [pageable mirror: copy threads + concurrent mock GPU]\n");
    char what[160]; int pos = 0;
    while (pos < 2300) { int n = std::min(ubatch, 2300 - pos); snprintf(what, sizeof what, "%s prefill", name);
        forward_pass(pos, n, what, g_rng() % 4 != 0); pos += n; }
    flush_pending();
    for (int i = 0; i < 14; i++) { snprintf(what, sizeof what, "%s decode", name); forward_pass(pos, 1, what); pos++; }
    /* rewind inside the cold region, then decode: the tail must be refilled from the host mirror */
    pos = 900; for (int i = 0; i < 8; i++) { snprintf(what, sizeof what, "%s rewind-decode", name); forward_pass(pos, 1, what); pos++; }
    /* rewind and re-prefill a chunk that straddles the resident/cold boundary */
    pos = std::max(0, R - 100); snprintf(what, sizeof what, "%s rewind-prefill", name); forward_pass(pos, std::min(ubatch, 300), what, true); pos += std::min(ubatch, 300);
    for (int i = 0; i < 4; i++) { snprintf(what, sizeof what, "%s decode2", name); forward_pass(pos, 1, what); pos++; }
    /* restore: the host rows are replaced wholesale (slot load), device copies must be refilled lazily */
    {
        const int N = 2000; std::normal_distribution<float> nd(0.f, 1.f);
        for (int o = 0; o < M.n_ord; o++) {
            std::vector<float> rk((size_t)N * M.kv_dim), rv(rk.size()); for (auto &x : rk) x = nd(M.rng); for (auto &x : rv) x = nd(M.rng);
            write_truth_rows(M.tk[(size_t)o], 0, N, rk, M.kt); write_truth_rows(M.tv[(size_t)o], 0, N, rv, M.vt);
            std::vector<uint8_t> hk((size_t)N * M.kps), hv((size_t)N * M.vps), tmp(M.khs); float deq[512];
            for (int t = 0; t < N; t++) for (int h = 0; h < M.n_kv; h++) {
                quant_head(&hk[(size_t)t * M.kps + h * M.khs], &rk[(size_t)t * M.kv_dim + h * M.hd], M.kt, M.hd, deq);
                quant_head(&hv[(size_t)t * M.vps + h * M.vhs], &rv[(size_t)t * M.kv_dim + h * M.hd], M.vt, M.hd, deq);
            }
            kvs_host_rows_changed(0, o, 1, 0, N, hk.data()); kvs_host_rows_changed(0, o, 0, 0, N, hv.data());
        }
        snprintf(what, sizeof what, "%s after-restore", name);
        for (int i = 0; i < 3; i++) forward_pass(N + i, 1, what);
    }
    gpuDeviceSynchronize();
    if (conc) gpu_thread_stop();
    printf("%-34s R=%-5d S=%d W=%-5d  %s  checks=%ld  %s  (refilled pages %llu, waves %llu)\n", name, R, S, W, warp ? "warp " : "split",
           M.checks - c0, M.fails == f0 ? "ok" : "FAIL", g_kvs[0].st_refill_pages, g_kvs[0].st_waves);
    kvs_free(0);
    if (g_reg_live != 0) { printf("FAIL %s: %d host registrations leaked after free\n", name, g_reg_live); M.fails++; }
}


/* ---- /slots save + restore, exactly as server.c drives it --------------------------------------------------------
 * save:    picolm_gpu_kv_flush_to_cpu(model->state.key_cache ...)  [the mirror itself]  -> kvcache_save reads the mirror
 * restore: kvcache_load fills the mirror, then picolm_gpu_kv_upload_layer(...) per attention layer (host_rows == mirror)
 * CLI:     picolm_gpu_kv_upload_from_cpu(separate CPU cache)  ->  kvs_upload_from_cpu
 * The host mirror is deliberately trashed between save and restore, so a restore that does not really bring the SAVED
 * rows back to the device (or hands attention a stale resident/tail copy) produces wrong output. */
static std::vector<float> g_snapk[8], g_snapv[8];
static void check_saved_rows(const std::vector<uint8_t> &sk, const std::vector<uint8_t> &sv, int ord, int P, const char *what)
{
    for (int t = 0; t < P; t++) for (int h = 0; h < M.n_kv; h++) for (int d = 0; d < M.hd; d++) {
        const float gk = load_el(&sk[(size_t)t * M.kps + h * M.khs], M.kt, d), gv = load_el(&sv[(size_t)t * M.vps + h * M.vhs], M.vt, d);
        if (gk != g_snapk[ord][(size_t)t * M.kv_dim + h * M.hd + d] || gv != g_snapv[ord][(size_t)t * M.kv_dim + h * M.hd + d]) {
            if (M.fails < 8) printf("FAIL %s: saved row mismatch layer %d pos %d head %d dim %d\n", what, ord, t, h, d);
            M.fails++; return;
        }
    }
}
static void run_slot_scenario(const char *name, int kt, int vt, int R, int ubatch, int S, int W, int seed, int warp)
{
    const int f0 = M.fails;
    if (!setup(kt, vt, R, ubatch, S, W, 3072, seed, warp)) { M.fails++; return; }
    const bool conc = g_kvs[0].pageable; if (conc) gpu_thread_start();
    char what[160]; int pos = 0;
    while (pos < 1800) { int n = std::min(ubatch, 1800 - pos); snprintf(what, sizeof what, "%s prefill", name); forward_pass(pos, n, what, g_rng() % 3 != 0); pos += n; }
    flush_pending();
    for (int i = 0; i < 6; i++) { snprintf(what, sizeof what, "%s decode", name); forward_pass(pos, 1, what); pos++; }
    const int P = pos;                                                      /* the state we "save" */

    /* ---- save: flush into the mirror itself (what /slots does), then read it out like kvcache_save ---- */
    if (!kvs_flush_to_cpu(M.host_k.data(), M.host_v.data(), M.n_ord, M.max_seq, P, M.kps, M.vps, 0)) { printf("FAIL %s: flush_to_cpu(mirror) returned 0\n", name); M.fails++; }
    std::vector<std::vector<uint8_t>> sk((size_t)M.n_ord), sv((size_t)M.n_ord);
    for (int o = 0; o < M.n_ord; o++) {
        g_snapk[o] = M.tk[(size_t)o]; g_snapv[o] = M.tv[(size_t)o];         /* what the saved rows must decode to */
        sk[(size_t)o].assign(M.host_k.begin() + (size_t)o * M.max_seq * M.kps, M.host_k.begin() + ((size_t)o * M.max_seq + P) * M.kps);
        sv[(size_t)o].assign(M.host_v.begin() + (size_t)o * M.max_seq * M.vps, M.host_v.begin() + ((size_t)o * M.max_seq + P) * M.vps);
        check_saved_rows(sk[(size_t)o], sv[(size_t)o], o, P, name);
    }
    /* flush into a DIFFERENT cpu buffer must give the same bytes */
    {   std::vector<uint8_t> ck((size_t)M.n_ord * M.max_seq * M.kps, 0), cv((size_t)M.n_ord * M.max_seq * M.vps, 0);
        if (!kvs_flush_to_cpu(ck.data(), cv.data(), M.n_ord, M.max_seq, P, M.kps, M.vps, 0)) { printf("FAIL %s: flush_to_cpu(separate) returned 0\n", name); M.fails++; }
        for (int o = 0; o < M.n_ord; o++) {
            std::vector<uint8_t> a(ck.begin() + (size_t)o * M.max_seq * M.kps, ck.begin() + ((size_t)o * M.max_seq + P) * M.kps), b(cv.begin() + (size_t)o * M.max_seq * M.vps, cv.begin() + ((size_t)o * M.max_seq + P) * M.vps);
            check_saved_rows(a, b, o, P, name);
        }
    }
    /* more generation after the save (this is what the restore must discard) */
    for (int i = 0; i < 30; i++) { snprintf(what, sizeof what, "%s decode-after-save", name); forward_pass(pos, 1, what); pos++; }

    for (int variant = 0; variant < 3; variant++) {
        /* trash the mirror, put the saved rows back (kvcache_load), reset the reference to the saved state */
        kvs_drain_d2h(0);
        std::fill(M.host_k.begin(), M.host_k.end(), (uint8_t)0xEE); std::fill(M.host_v.begin(), M.host_v.end(), (uint8_t)0xEE);
        for (int o = 0; o < M.n_ord; o++) { M.tk[(size_t)o] = g_snapk[o]; M.tv[(size_t)o] = g_snapv[o]; }
        std::vector<uint8_t> ck, cv;
        if (variant < 2) {                                                  /* server: kvcache_load fills the mirror in place */
            for (int o = 0; o < M.n_ord; o++) {
                memcpy(&M.host_k[(size_t)o * M.max_seq * M.kps], sk[(size_t)o].data(), sk[(size_t)o].size());
                memcpy(&M.host_v[(size_t)o * M.max_seq * M.vps], sv[(size_t)o].data(), sv[(size_t)o].size());
            }
            if (variant == 0)      /* /slots restore: picolm_gpu_kv_upload_layer(is_k, ao, n, mirror rows ...) per layer */
                for (int o = 0; o < M.n_ord; o++) { kvs_host_rows_changed(0, o, 1, 0, P, &M.host_k[(size_t)o * M.max_seq * M.kps]); kvs_host_rows_changed(0, o, 0, 0, P, &M.host_v[(size_t)o * M.max_seq * M.vps]); }
            else                   /* same bytes, upload_from_cpu(mirror pointers) */
                kvs_upload_from_cpu(M.host_k.data(), M.host_v.data(), M.n_ord, M.max_seq, P, M.kps, M.vps, 0);
        } else {                                                            /* CLI --cache: a separate CPU cache is uploaded */
            ck.assign((size_t)M.n_ord * M.max_seq * M.kps, 0); cv.assign((size_t)M.n_ord * M.max_seq * M.vps, 0);
            for (int o = 0; o < M.n_ord; o++) { memcpy(&ck[(size_t)o * M.max_seq * M.kps], sk[(size_t)o].data(), sk[(size_t)o].size()); memcpy(&cv[(size_t)o * M.max_seq * M.vps], sv[(size_t)o].data(), sv[(size_t)o].size()); }
            kvs_upload_from_cpu(ck.data(), cv.data(), M.n_ord, M.max_seq, P, M.kps, M.vps, 0);
        }
        gpuDeviceSynchronize();
        pos = P;
        for (int i = 0; i < 5; i++) { snprintf(what, sizeof what, "%s after-restore v%d", name, variant); forward_pass(pos, 1, what); pos++; }
        /* and a prefill chunk on top of the restored state (straddles page boundaries) */
        snprintf(what, sizeof what, "%s restore-prefill v%d", name, variant); forward_pass(pos, std::min(ubatch, 400), what, true); pos += std::min(ubatch, 400);
        flush_pending();
    }
    gpuDeviceSynchronize();
    if (conc) gpu_thread_stop();
    printf("%-34s R=%-5d S=%d W=%-5d  slot save/restore x3 paths   %s\n", name, R, S, W, M.fails == f0 ? "ok" : "FAIL");
    kvs_free(0);
}


/* ---- resident prefix growth into leftover VRAM (picolm_gpu_kv_stream_grow), mid-session, with and without an
 * allocation failure that forces the "halve the growth and retry" path ---- */
static int expected_after_grow(int cur, int add, int cap_pages)      /* mirrors the halve-and-retry loop in picolm_gpu_kv_stream_grow */
{
    int p = cur + add;
    while (p > cap_pages) { if (p <= cur) break; p = cur + (p - cur) / 2; }
    return p;
}
static void run_grow_scenario(const char *name, int kt, int vt, int seed, int fail_big, int minimal = 0)
{
    const int f0 = M.fails; const int R0 = minimal ? 0 : 256, ubatch = 512;
    g_budget_min = minimal;
    if (!setup(kt, vt, R0, ubatch, 3, 1024, 3072, seed, 0)) { M.fails++; return; }
    const bool conc = g_kvs[0].pageable; if (conc) gpu_thread_start();
    char what[160]; int pos = 0;
    while (pos < 1500) { int n = std::min(ubatch, 1500 - pos); snprintf(what, sizeof what, "%s prefill", name); forward_pass(pos, n, what, true); pos += n; }
    flush_pending();
    for (int i = 0; i < 4; i++) { snprintf(what, sizeof what, "%s decode", name); forward_pass(pos, 1, what); pos++; }
    const size_t per_page = (M.kps + M.vps) * (size_t)M.n_ord * KVS_PAGE;
    g_mock_free = per_page * 6 + ((size_t)1 << 20);                       /* room for 6 more pages beyond the 1 MiB margin */
    if (fail_big) g_dev_alloc_cap = (size_t)4 * KVS_PAGE * M.n_ord * std::max(M.kps, M.vps);   /* K or V resident may be at most 4 pages: 7 requested -> must retry smaller */
    const int ok = picolm_gpu_kv_stream_grow(0, (size_t)1 << 20);
    g_dev_alloc_cap = (size_t)-1; g_mock_free = (size_t)3 << 30;
    const int R1 = g_kvs[0].plan.R;
    const int want_R = expected_after_grow(R0 / KVS_PAGE, 6, fail_big ? 4 : 1 << 20) * KVS_PAGE;
    if (minimal && g_kvs[0].plan.bytes_resident != (size_t)R1 / KVS_PAGE * per_page) { printf("FAIL %s: resident bytes bookkeeping wrong\n", name); M.fails++; }
    if (!ok || R1 != want_R) { printf("FAIL %s: grow ok=%d R %d -> %d (expected %d)\n", name, ok, R0, R1, want_R); M.fails++; }
    for (int i = 0; i < 6; i++) { snprintf(what, sizeof what, "%s decode-after-grow", name); forward_pass(pos, 1, what); pos++; }
    snprintf(what, sizeof what, "%s prefill-after-grow", name); forward_pass(pos, 400, what, true); pos += 400;
    flush_pending();
    pos = 600; for (int i = 0; i < 3; i++) { snprintf(what, sizeof what, "%s rewind-decode", name); forward_pass(pos, 1, what); pos++; }
    gpuDeviceSynchronize(); if (conc) gpu_thread_stop();
    printf("%-34s R %d -> %d  %s\n", name, R0, R1, M.fails == f0 ? "ok" : "FAIL");
    g_budget_min = 0;
    kvs_free(0);
}


/* grow with no spare VRAM: must be a loud no-op (R unchanged), not an error, and attention must keep working */
static void run_nogrow_scenario(const char *name, int seed, int ndec = 4)
{
    const int f0 = M.fails;
    if (!setup(0, 0, 256, 512, 3, 1024, 3072, seed, 0)) { M.fails++; return; }
    const bool conc = g_kvs[0].pageable; if (conc) gpu_thread_start();
    char what[160]; int pos = 0;
    while (pos < 1200) { int n = std::min(512, 1200 - pos); snprintf(what, sizeof what, "%s prefill", name); forward_pass(pos, n, what, true); pos += n; }
    flush_pending();
    const int R0 = g_kvs[0].plan.R;
    g_mock_free = (size_t)100 << 20;                                        /* below the 512 MiB margin */
    const int ok = picolm_gpu_kv_stream_grow(0, (size_t)512 << 20);
    g_mock_free = (size_t)3 << 30;
    if (!ok || g_kvs[0].plan.R != R0) { printf("FAIL %s: no-spare grow changed R (%d -> %d) or failed\n", name, R0, g_kvs[0].plan.R); M.fails++; }
    for (int i = 0; i < ndec; i++) { snprintf(what, sizeof what, "%s decode", name); forward_pass(pos, 1, what); pos++; }
    gpuDeviceSynchronize(); if (conc) gpu_thread_stop();
    printf("%-34s R stays %d  %s\n", name, R0, M.fails == f0 ? "ok" : "FAIL");
    kvs_free(0);
}

static void test_pinned_alloc()
{
    g_host_limit = (size_t)300 << 20; g_host_used = 0;
    void *p = picolm_gpu_host_alloc((size_t)600 << 20, 0);         /* over the cap: must fail, print the diag, leak nothing */
    if (p || g_host_used != 0) { printf("FAIL: capped pinned alloc returned %p, %zu bytes still held\n", p, g_host_used); M.fails++; }
    g_host_limit = (size_t)-1;
    p = picolm_gpu_host_alloc((size_t)8 << 20, 0);
    if (!p || ((unsigned char *)p)[12345] != 0) { printf("FAIL: pinned alloc not zeroed / failed\n"); M.fails++; }
    picolm_gpu_host_free(p);
    if (g_host_used != 0) { printf("FAIL: pinned free leaked\n"); M.fails++; }
    printf("pinned alloc / cap / diagnostics path                                          %s\n", M.fails ? "FAIL" : "ok");
}

int main()
{
    const bool only_pageable = getenv("KVM_ONLY_PAGEABLE") != nullptr;   /* mutation runs: skip the single-threaded scenarios */
    test_pinned_alloc();
    /* hd=64, 2 kv heads, 4 q heads, 3 layers */
    for (int seed = 1; seed <= (only_pageable ? 0 : 6); seed++) {
        run_scenario("f16/f16 R=512",              0, 0, 512,  512, 3, 1024, seed, 0);
        run_scenario("f16/f16 R=0 (all cold)",     0, 0, 0,    512, 2, 256,  seed, 1);
        run_scenario("int8 K + f16 V mixed",       1, 0, 768,  256, 3, 512,  seed, 0);
        run_scenario("f16 K + int8 V mixed, warp", 0, 1, 256,  512, 4, 1024, seed, 1);
        run_scenario("int8/int8 big waves",        1, 1, 1024, 512, 2, 1024, seed, 0);
        g_n_swa = 512;  /* SWA window (Glimmer-style): prefill + decode, R < window and R > window */
        run_scenario("SWA W=512 f16/f16",        0, 0, 256,  512, 3, 1024, seed, 1);
        run_scenario("SWA W=512 f16/f16 R=1024",  0, 0, 1024, 512, 3, 1024, seed, 0);
        g_n_swa = 0;
    }
    /* host-mirror pinning paths: driver refuses the whole unaligned range -> chunked aligned fallback; and a
     * mirror that is already page-locked (cudaMallocHost) -> no registration at all */
    if (!only_pageable) {
    g_reg_mode = 1; g_reg_calls = 0;
    run_scenario("reg fallback: chunked aligned",  0, 0, 512,  512, 3, 1024, 21, 0);
    if (g_reg_calls < 2) { printf("FAIL: chunked fallback was not exercised (%d register calls)\n", g_reg_calls); M.fails++; }
    g_reg_mode = 0; g_reg_calls = 0; g_prepinned = 1;
    run_scenario("mirror pre-pinned (no register)", 1, 0, 512, 512, 3, 1024, 22, 0);
    if (g_reg_calls != 0) { printf("FAIL: pre-pinned mirror was registered again\n"); M.fails++; }
    g_prepinned = 0;
    }
    /* pageable mirror (the driver caps page-locked memory, ~1 GiB on some Windows setups): two copy threads, event rings,
     * host-side waits. Registration is refused outright (mode 2) so the fallback is taken exactly as on a real cap. */
    g_reg_mode = 2;
    for (int seed = 1; seed <= 4; seed++) {
        run_scenario("pageable f16/f16 R=512",       0, 0, 512,  512, 3, 1024, seed, 0);
        run_scenario("pageable f16/f16 R=0 small W", 0, 0, 0,    512, 2, 256,  seed, 1);
        run_scenario("pageable int8 K + f16 V",      1, 0, 768,  256, 3, 512,  seed, 0);
    }
    /* pageable without staging: (a) staging switched off, (b) the pinned bounce buffers cannot be allocated */
    setenv("PICOLM_KV_STREAM_STAGE_THREADS", "0", 1);
    run_scenario("pageable, staging off (driver copies)", 0, 0, 512, 512, 3, 1024, 41, 0);
    unsetenv("PICOLM_KV_STREAM_STAGE_THREADS");
    g_host_limit = 1024; g_host_used = 0;
    run_scenario("pageable, bounce pin fails -> fallback", 1, 0, 256, 512, 3, 1024, 42, 1);
    g_host_limit = (size_t)-1;
    for (int th = 1; th <= 3; th += 2) {            /* 1 = no helper threads, 3 = more threads than most CI boxes have */
        char b[8]; snprintf(b, sizeof b, "%d", th); setenv("PICOLM_KV_STREAM_STAGE_THREADS", b, 1);
        run_scenario(th == 1 ? "pageable staged, 1 thread" : "pageable staged, 3 threads", 0, 1, 256, 512, 3, 1024, 50 + th, 0);
    }
    unsetenv("PICOLM_KV_STREAM_STAGE_THREADS");
    g_reg_mode = 0; g_force_pageable = 1; setenv("PICOLM_KV_STREAM_PAGEABLE", "1", 1);
    run_scenario("pageable via env, mixed warp",     0, 1, 256,  512, 4, 1024, 31, 1);
    unsetenv("PICOLM_KV_STREAM_PAGEABLE"); g_force_pageable = 0;
    /* /slots save + restore on both mirror kinds */
    g_reg_mode = 0;
    if (!only_pageable) for (int seed = 1; seed <= 3; seed++) {
        run_slot_scenario("slots pinned   f16/f16",       0, 0, 512, 512, 3, 1024, seed, 0);
        run_slot_scenario("slots pinned   int8 K+f16 V",  1, 0, 256, 256, 3, 512,  seed, 1);
    }
    g_reg_mode = 2;
    for (int seed = 1; seed <= 3; seed++) {
        run_slot_scenario("slots pageable f16/f16",       0, 0, 512, 512, 3, 1024, seed, 0);
        run_slot_scenario("slots pageable int8 K+f16 V",  1, 0, 256, 256, 3, 512,  seed, 1);
    }
    /* resident growth */
    for (int seed = 1; seed <= 2; seed++) {
        g_reg_mode = 0; if (!only_pageable) { run_grow_scenario("grow pinned   f16/f16", 0, 0, seed, 0); run_grow_scenario("grow pinned   retry smaller", 1, 0, seed, 1); }
        g_reg_mode = 2; run_grow_scenario("grow pageable f16/f16", 0, 0, seed, 0); run_grow_scenario("grow pageable retry smaller", 0, 1, seed, 1);
    }
    g_reg_mode = 0; if (!only_pageable) run_nogrow_scenario("no spare VRAM: grow is a no-op", 1);
    g_reg_mode = 2; run_nogrow_scenario("no spare VRAM, pageable", 2, 140);
    /* auto: minimal arena (no resident prefix), everything cold until the grow step hands it the leftover VRAM */
    for (int seed = 1; seed <= 2; seed++) {
        g_reg_mode = 0; if (!only_pageable) { run_grow_scenario("auto pinned   min + grow", 0, 0, seed, 0, 1); run_grow_scenario("auto pinned   min + grow, retry", 1, 0, seed, 1, 1); }
        g_reg_mode = 2; run_grow_scenario("auto pageable min + grow", 0, 1, seed, 0, 1); run_grow_scenario("auto pageable min + grow, retry", 1, 0, seed, 1, 1);
    }
    g_reg_mode = 0;
    /* streaming runtime with the tile decode kernel selected (its numerics are covered by tests/decode_tile_emu.cpp) */
    g_use_tile = 1; g_reg_mode = 0;
    if (!only_pageable) run_scenario("tile path f16/f16", 0, 0, 512, 512, 3, 1024, 61, 0);
    g_reg_mode = 2; run_scenario("tile path pageable int8 K + f16 V", 1, 0, 256, 512, 3, 1024, 62, 0);
    g_use_tile = 0; g_reg_mode = 0;
    setenv("PICOLM_KV_STREAM_POISON", "1", 1);
    run_scenario("poisoned (NaN) f16/f16",         0, 0, 512,  512, 3, 1024, 11, 0);
    printf("mock ops executed: %llu   worst rel err %.2e   %s\n", g_ops_run, M.worst, M.fails ? "FAILED" : "all ok");
    return M.fails ? 1 : 0;
}
