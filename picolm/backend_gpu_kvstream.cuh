/* backend_gpu_kvstream.cuh - GPU KV streaming runtime. #included by backend_gpu_host_misc.cu (single TU: it
 * needs find_ctx/select_ctx/gpu_ok/reserve, the g_kv_* statics and kv_strides_for).
 *
 * The model of what lives where, and the fence rules, are in backend_kv_stream.h (pure C, unit-tested by
 * tests/test_kv_stream.c). This file only EXECUTES it: it turns the schedule's COPY/KERNEL ops into
 * cudaMemcpyAsync/event/kernel calls, and keeps the host mirror (write-through) and the device copies
 * (resident prefix, circular tail) coherent.
 *
 *   host mirror  s->key_cache/val_cache  [ord][max_seq][row]   authoritative, page-locked (gpuHostRegister)
 *   resident     res_k/res_v             [ord][R][row]          rows [0,R), permanent
 *   tail         tail_k/tail_v           [ord][T*PAGE][row]     last T pages, page p in slot p % T
 *   ring         ring_k[s]/ring_v[s]     [W*PAGE... tokens][row] one layer's wave per slot, shared by layers
 *
 * Streams: ctx->stream (compute, existing), s_h2d (wave uploads), s_d2h (write-back of new rows).
 *
 * Every span of keys is handed to the existing kernels through a SHIFTED BASE POINTER so that the kernel's own
 * address arithmetic  base + (layer*max_seq + key)*pos_stride  lands inside the span's allocation. Kernels
 * therefore never learn about the memory layout; they only gained a key window and a place to put partials.
 *
 * Supported: full-attention layers only (no SWA), CUDA sm_80+ (FA3 prefill). Anything else is refused at
 * alloc time and the caller keeps the normal KV path. */

#include <algorithm>
#include <vector>
/* picolm_gpu_kv_stream_alloc(): budget value meaning "smallest working arena, grow it later" */
#define KVS_BUDGET_MIN ((size_t)1)
extern "C" void picolm_gpu_prof_report(void);
#define KVS_FAIL(...) do { fprintf(stderr, "[KVS] FATAL: " __VA_ARGS__); fprintf(stderr, "\n"); fflush(stderr); exit(1); } while (0)

/* ---------------------------------------------------------------- store-kernel launcher (shared) */
static int kvs_store_launch(gpu_device_ctx_t *ctx, int kv_type, int kv_dim, uint8_t *dst_row, size_t row_bytes,
                            const float *src_dev, int n_positions, int src_stride)
{
    if (kv_type != 0) {
        if ((kv_dim % 32) != 0) return 0;
        const int n_threads = 128, groups = kv_dim / 32, n_blocks = (groups + 3) / 4;
        for (int t = 0; t < n_positions; t++) {
            const float *src_pos = src_dev + (size_t)t * (src_stride > 0 ? src_stride : kv_dim);
            picolm_gpu_kv_quant_store_kernel<<<n_blocks, n_threads, 0, ctx->stream>>>(
                dst_row + (size_t)t * row_bytes, src_pos, kv_dim, kv_type);
        }
        return gpu_ok(gpuGetLastError(), "kvs quant store");
    }
    uint16_t *dst16 = (uint16_t *)dst_row;
    const int total = n_positions * kv_dim, n_threads = 256, n_blocks = min((total + n_threads - 1) / n_threads, 4096);
    if (src_stride > 0 && src_stride != kv_dim)
        picolm_gpu_kv_pack_store_strided_kernel<<<n_blocks, n_threads, 0, ctx->stream>>>(dst16, src_dev, kv_dim, n_positions, src_stride);
    else
        picolm_gpu_kv_pack_store_kernel<<<n_blocks, n_threads, 0, ctx->stream>>>(dst16, src_dev, total);
    return gpu_ok(gpuGetLastError(), "kvs pack store");
}

/* ---------------------------------------------------------------- addressing helpers */
static inline uint8_t *kvs_res_row(kvs_state_t *st, int is_k, int ord, int row)
{ return (is_k ? st->res_k : st->res_v) + ((size_t)ord * st->plan.R + row) * (is_k ? st->row_k : st->row_v); }
static inline uint8_t *kvs_tail_row(kvs_state_t *st, int is_k, int ord, int row)
{ return (is_k ? st->tail_k : st->tail_v) + ((size_t)ord * st->plan.T_pages * KVS_PAGE + row) * (is_k ? st->row_k : st->row_v); }
static inline uint8_t *kvs_host_row(kvs_state_t *st, int is_k, int ord, int pos)
{ return (is_k ? st->host_k : st->host_v) + ((size_t)ord * st->max_seq + pos) * (is_k ? st->row_k : st->row_v); }

#include <thread>
#include <mutex>
#include <condition_variable>
#include <deque>
#include <functional>
#include <chrono>

/* ---------------------------------------------------------------- pageable mode: copy threads
 * When the host mirror cannot be page-locked (Windows caps page-locked memory per process, sometimes at ~1 GiB),
 * cudaMemcpyAsync with a pageable host side is staged by the driver and may BLOCK the calling thread. So all mirror
 * traffic runs on two threads, FIFO each: h2d (waves) and d2h (write-through). The main thread keeps enqueueing
 * kernels and only waits where correctness needs it:
 *   - before it enqueues the wait for READY(k) it waits until the copy thread has recorded that event (cudaStreamWaitEvent
 *     binds to the record made so far);
 *   - before a store reuses a tail slot it waits for the write-back job that last read that slot;
 *   - at the start of every pass it waits for all write-backs of earlier passes (waves read rows from the mirror). */
struct kvs_wk_t {
    std::mutex mu; std::condition_variable cv;
    std::deque<std::function<void()>> qh, qd;
    std::thread th, td;
    bool stop = false;
    long h_sub = 0, h_done = 0, d_sub = 0, d_done = 0;
    int err = 0, device = 0;
};

static void kvs_wk_loop(kvs_wk_t *w, int h2d)
{
    gpuSetDevice(w->device);
    for (;;) {
        std::function<void()> job;
        {
            std::unique_lock<std::mutex> l(w->mu);
            std::deque<std::function<void()>> &q = h2d ? w->qh : w->qd;
            w->cv.wait(l, [&] { return w->stop || !q.empty(); });
            if (q.empty()) return;                      /* stop requested and nothing left */
            job = std::move(q.front()); q.pop_front();
        }
        job();
        { std::lock_guard<std::mutex> l(w->mu); if (h2d) w->h_done++; else w->d_done++; }
        w->cv.notify_all();
    }
}
static long kvs_wk_submit(kvs_state_t *st, int h2d, std::function<void()> f)
{
    kvs_wk_t *w = (kvs_wk_t *)st->wk;
    std::unique_lock<std::mutex> l(w->mu);
    std::deque<std::function<void()>> &q = h2d ? w->qh : w->qd;
    w->cv.wait(l, [&] { return q.size() < 128; });     /* backpressure: bounds how far a copy thread can lag the event rings */
    q.push_back(std::move(f));
    const long seq = h2d ? ++w->h_sub : ++w->d_sub;
    w->cv.notify_all();
    return seq;
}
static void kvs_wk_wait(kvs_state_t *st, int h2d, long seq)
{
    kvs_wk_t *w = (kvs_wk_t *)st->wk;
    std::unique_lock<std::mutex> l(w->mu);
    w->cv.wait(l, [&] { return (h2d ? w->h_done : w->d_done) >= seq; });
}
static void kvs_wk_idle(kvs_state_t *st, int h2d, int d2h)
{
    kvs_wk_t *w = (kvs_wk_t *)st->wk;
    std::unique_lock<std::mutex> l(w->mu);
    w->cv.wait(l, [&] { return (!h2d || w->h_done >= w->h_sub) && (!d2h || w->d_done >= w->d_sub); });
}

/* Small persistent pool for parallel memcpy: the calling thread works too. Chunks are claimed under the lock, so a helper
 * can never run a stale job. */
struct kvs_pool_t {
    std::vector<std::thread> th; std::mutex mu; std::condition_variable cv_work, cv_done;
    std::function<void(int)> fn; int next = 0, total = 0, finished = 0; unsigned gen = 0; bool stop = false;
    explicit kvs_pool_t(int helpers) { for (int i = 0; i < helpers; i++) th.emplace_back([this] { loop(); }); }
    ~kvs_pool_t() { { std::lock_guard<std::mutex> l(mu); stop = true; } cv_work.notify_all(); for (auto &t : th) t.join(); }
    bool claim(std::function<void(int)> &f, int &c) {
        std::lock_guard<std::mutex> l(mu);
        if (next >= total) return false;
        f = fn; c = next++; return true;
    }
    void work() {
        std::function<void(int)> f; int c;
        while (claim(f, c)) { f(c); std::lock_guard<std::mutex> l(mu); if (++finished >= total) cv_done.notify_all(); }
    }
    void loop() {
        unsigned seen = 0;
        for (;;) {
            { std::unique_lock<std::mutex> l(mu); cv_work.wait(l, [&] { return stop || gen != seen; }); if (stop) return; seen = gen; }
            work();
        }
    }
    void run(int chunks, const std::function<void(int)> &f) {
        if (th.empty() || chunks <= 1) { for (int c = 0; c < chunks; c++) f(c); return; }
        { std::lock_guard<std::mutex> l(mu); fn = f; total = chunks; finished = 0; next = 0; gen++; }
        cv_work.notify_all();
        work();
        std::unique_lock<std::mutex> l(mu);
        cv_done.wait(l, [&] { return finished >= total; });
    }
};
/* copy two regions (K rows, V rows) in parallel */
static void kvs_par_copy2(kvs_pool_t *pool, uint8_t *d1, const uint8_t *s1, size_t n1, uint8_t *d2, const uint8_t *s2, size_t n2)
{
    const size_t min_chunk = (size_t)512 << 10;
    const int nth = pool ? (int)pool->th.size() + 1 : 1;
    int c1 = (int)std::min<size_t>((size_t)nth, std::max<size_t>(1, n1 / min_chunk)), c2 = (int)std::min<size_t>((size_t)nth, std::max<size_t>(1, n2 / min_chunk));
    if (!pool || (n1 + n2) < 2 * min_chunk) { memcpy(d1, s1, n1); memcpy(d2, s2, n2); return; }
    pool->run(c1 + c2, [=](int c) {
        const bool first = c < c1; const int i = first ? c : c - c1, cn = first ? c1 : c2;
        const size_t n = first ? n1 : n2, a = n * (size_t)i / (size_t)cn, b = n * (size_t)(i + 1) / (size_t)cn;
        memcpy((first ? d1 : d2) + a, (first ? s1 : s2) + a, b - a);
    });
}

static double kvs_now_ms();
static void kvs_stats_tick(kvs_state_t *st)
{
    if (st->prof_every > 0 && !st->stats && (++st->passes % (unsigned long long)st->prof_every) == 0) picolm_gpu_prof_report();   /* cumulative table, see PICOLM_GPU_PROF */
    if (!st->stats) return;
    if (++st->passes % 64) return;
    if (st->prof_every > 0 && (st->passes % (unsigned long long)st->prof_every) == 0) picolm_gpu_prof_report();
    const double now = kvs_now_ms();
    if (st->last_ms > 0 && st->st_waves > st->snap_waves) {
        const double dt = now - st->last_ms, mib = (double)(st->st_h2d_bytes - st->snap_h2d) / 1048576.0;
        fprintf(stderr, "[KVS] last 64 passes: %.0f ms, %llu waves, %.0f MiB streamed = %.1f GB/s", dt, st->st_waves - st->snap_waves, mib, mib * 1.048576 / dt);
        if (st->pageable) {
            const double dstage = st->ms_stage - st->snap_stage;
            fprintf(stderr, "; staging memcpy %.1f GB/s (%.0f ms), bounce-slot wait %.0f ms, main waited %.0f ms for copies + %.0f ms for write-backs",
                    dstage > 0 ? (double)(st->bytes_staged - st->snap_staged) / (dstage * 1e6) : 0.0, dstage, st->ms_bounce_wait - st->snap_bounce,
                    st->ms_main_wait - st->snap_main, st->ms_drain - st->snap_drain);
        }
        fprintf(stderr, "\n");
        if (st->tm_n > 0) {                                  /* GPU-side view, from the timed sample of waves */
            double stall = 0, dma = 0, bytes = 0; int n = 0;
            for (int i = 0; i < st->tm_n; i++) {
                float a = 0, b = 0;
                gpuEventSynchronize(st->tm_sb[i]); gpuEventSynchronize(st->tm_db[i]);
                if (gpuEventElapsedTime(&a, st->tm_sa[i], st->tm_sb[i]) != gpuSuccess || gpuEventElapsedTime(&b, st->tm_da[i], st->tm_db[i]) != gpuSuccess) { gpuGetLastError(); continue; }
                stall += a; dma += b; bytes += (double)st->tm_bytes[i]; n++;
            }
            if (n) fprintf(stderr, "[KVS]   GPU view (%d timed waves): compute stream stalled %.0f us/wave waiting for copies (~%.0f ms per pass); "
                                   "DMA to VRAM took %.0f us/wave = %.1f GB/s\n", n, stall / n * 1000.0,
                           stall / n * (double)(st->st_waves - st->snap_waves) / 64.0, dma / n * 1000.0, dma > 0 ? bytes / (dma * 1e6) : 0.0);
        }
    }
    if (st->stats && st->last_ms > 0)
        fprintf(stderr, "[KVS]   host: main thread spent %.1f ms/pass inside the streaming attention calls (waits included); GPU: first->last attention layer spans %.1f ms/pass (%llu passes timed)\n",
                (st->ms_host_layer - st->snap_host_layer) / 64.0,
                st->n_gpu_span > st->snap_n_gpu_span ? (st->ms_gpu_span - st->snap_gpu_span) / (double)(st->n_gpu_span - st->snap_n_gpu_span) : 0.0, st->n_gpu_span - st->snap_n_gpu_span);
    st->snap_host_layer = st->ms_host_layer; st->snap_gpu_span = st->ms_gpu_span; st->snap_n_gpu_span = st->n_gpu_span;
    st->tm_n = 0;
    st->last_ms = now; st->snap_waves = st->st_waves; st->snap_h2d = st->st_h2d_bytes; st->snap_stage = st->ms_stage; st->snap_bounce = st->ms_bounce_wait;
    st->snap_main = st->ms_main_wait; st->snap_drain = st->ms_drain; st->snap_staged = st->bytes_staged;
}

static double kvs_now_ms()
{
    return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count();
}

static void kvs_drain_d2h(int device)
{
    kvs_state_t *st = &g_kvs[device];
    if (!st->on) return;
    if (st->pageable) kvs_wk_idle(st, 1, 1);            /* nothing may read or write the mirror behind the caller's back */
    else gpuStreamSynchronize(st->s_d2h);
}

/* ---------------------------------------------------------------- alloc / free */
static void kvs_free(int device)
{
    kvs_state_t *st = &g_kvs[device];
    if (!st->on) return;
    if (st->pageable && st->wk) {
        kvs_wk_t *w = (kvs_wk_t *)st->wk;
        kvs_wk_idle(st, 1, 1);
        { std::lock_guard<std::mutex> l(w->mu); w->stop = true; }
        w->cv.notify_all();
        if (w->th.joinable()) w->th.join();
        if (w->td.joinable()) w->td.join();
        delete w; st->wk = NULL;
    }
    gpuDeviceSynchronize();
    if (st->pool) { delete (kvs_pool_t *)st->pool; st->pool = NULL; }
    for (int i = 0; i < KVS_NB; i++) { if (st->bounce[i]) gpuFreeHost(st->bounce[i]); if (st->ev_bounce[i]) gpuEventDestroy(st->ev_bounce[i]); }
    /* res_k/res_v ARE g_kv_k_dev/g_kv_v_dev: picolm_gpu_kv_free()/the next alloc owns them */
    gpuFree(st->tail_k); gpuFree(st->tail_v);
    for (int i = 0; i < KVS_MAXS; i++) { if (st->ring_k[i]) gpuFree(st->ring_k[i]); if (st->ring_v[i]) gpuFree(st->ring_v[i]); }
    if (st->wstate) gpuFree(st->wstate);
    for (int i = 0; i < KVS_EVR; i++) { if (st->ev_ready[i]) gpuEventDestroy(st->ev_ready[i]); if (st->ev_free[i]) gpuEventDestroy(st->ev_free[i]); if (st->ev_st[i]) gpuEventDestroy(st->ev_st[i]); }
    if (st->ev_store) gpuEventDestroy(st->ev_store);
    if (st->pass_ea) gpuEventDestroy(st->pass_ea); if (st->pass_eb) gpuEventDestroy(st->pass_eb);
    for (int i = 0; i < KVS_TM; i++) { if (st->tm_sa[i]) gpuEventDestroy(st->tm_sa[i]); if (st->tm_sb[i]) gpuEventDestroy(st->tm_sb[i]); if (st->tm_da[i]) gpuEventDestroy(st->tm_da[i]); if (st->tm_db[i]) gpuEventDestroy(st->tm_db[i]); }
    if (st->ev_wb) { for (int o = 0; o < st->n_ord; o++) if (st->ev_wb[o]) gpuEventDestroy(st->ev_wb[o]); free(st->ev_wb); }
    if (st->s_h2d) gpuStreamDestroy(st->s_h2d);
    if (st->s_d2h) gpuStreamDestroy(st->s_d2h);
    for (int i = 0; i < st->reg_n; i++) gpuHostUnregister(st->reg_ptrs[i]);
    free(st->wb_valid); free(st->tail_pg); free(st->res_valid); free(st->slot_wt_seq);
    if (getenv("PICOLM_KV_STREAM_STATS")) {
        fprintf(stderr, "[KVS] waves=%llu H2D=%.1f MiB D2H=%.1f MiB refilled_pages=%llu resident=%d tok\n", st->st_waves,
                st->st_h2d_bytes / 1048576.0, st->st_d2h_bytes / 1048576.0, st->st_refill_pages, st->plan.R);
        if (st->pageable)
            fprintf(stderr, "[KVS] copy threads: staging memcpy %.0f ms (%.1f GB/s), waiting for a free bounce slot %.0f ms; "
                            "main thread waited %.0f ms for copies to be issued and %.0f ms for write-backs at pass start\n",
                    st->ms_stage, st->ms_stage > 0 ? st->bytes_staged / (st->ms_stage * 1e6) : 0.0, st->ms_bounce_wait,
                    st->ms_main_wait, st->ms_drain);
    }
    memset(st, 0, sizeof(*st));
    g_kv_host_valid[device] = 0;
}

/* Why can't we page-lock this much? Prints what decides it (free RAM, commit headroom, free VRAM) and measures how
 * much the driver will actually page-lock, in 128 MiB pieces that are released again. Once per process. */
static void kvs_pinned_diag(size_t want)
{
    static int done = 0;
    if (done) return;
    done = 1;
    size_t fb = 0, tb = 0;
    gpuMemGetInfo(&fb, &tb);
    fprintf(stderr, "[KVS diag] wanted %.2f GiB page-locked; VRAM free %.2f of %.2f GiB\n", want / 1073741824.0, fb / 1073741824.0, tb / 1073741824.0);
#ifdef _WIN32
    MEMORYSTATUSEX ms; memset(&ms, 0, sizeof ms); ms.dwLength = sizeof ms;
    if (GlobalMemoryStatusEx(&ms))
        fprintf(stderr, "[KVS diag] RAM available %.2f of %.2f GiB (%lu%% in use); commit headroom %.2f of %.2f GiB (RAM + pagefile)\n",
                ms.ullAvailPhys / 1073741824.0, ms.ullTotalPhys / 1073741824.0, (unsigned long)ms.dwMemoryLoad,
                ms.ullAvailPageFile / 1073741824.0, ms.ullTotalPageFile / 1073741824.0);
#endif
    const size_t step = (size_t)128 << 20;
    static void *ptrs[256];
    int n = 0, e = 0;
    while (n < 256 && (size_t)n * step < want + step) {
        e = (int)gpuMallocHost(&ptrs[n], step);
        if (e != gpuSuccess) { gpuGetLastError(); break; }
        n++;
    }
    fprintf(stderr, "[KVS diag] the driver page-locked %.2f GiB in 128 MiB pieces before %s\n", n * 0.125,
            e ? gpuGetErrorString((decltype(gpuGetLastError()))e) : "reaching the wanted size");
    for (int i = 0; i < n; i++) gpuFreeHost(ptrs[i]);
}

/* Page-locked, zeroed host memory for the KV mirror (cudaMallocHost: driver-owned, page aligned, no registration
 * semantics to trip over). The model frees it with picolm_gpu_host_free(). NULL on failure. */
extern "C" void *picolm_gpu_host_alloc(size_t bytes, int device)
{
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return NULL;
    void *p = NULL;
    const int e = (int)gpuMallocHost(&p, bytes);
    if (e != gpuSuccess || !p) {
        gpuGetLastError();
        fprintf(stderr, "INFO: pinned host allocation of %.2f GiB failed: %s (%d)\n", bytes / 1073741824.0, gpuGetErrorString((decltype(gpuGetLastError()))e), e);
        kvs_pinned_diag(bytes);
        return NULL;
    }
    memset(p, 0, bytes);
    return p;
}
extern "C" void picolm_gpu_host_free(void *p) { if (p) gpuFreeHost(p); }

/* Page-lock [base, base+bytes) for async copies. Whole range first; if the driver refuses, retry the page-aligned
 * interior in chunks (heap pointers are not page aligned and some drivers/OSes are picky about huge single
 * registrations). The sub-page head/tail stay pageable: a copy touching them is merely staged, still correct. */
static int kvs_register_host(kvs_state_t *st, void *base, size_t bytes)
{
    int e = (int)gpuHostRegister(base, bytes, gpuHostRegisterPortable);
    if (e == gpuSuccess) { st->reg_ptrs[st->reg_n++] = base; return 1; }
    gpuGetLastError();
    fprintf(stderr, "INFO: KV streaming: registering the whole %.2f GiB mirror failed: %s (%d); retrying page-aligned chunks\n",
            bytes / 1073741824.0, gpuGetErrorString((decltype(gpuGetLastError()))e), e);
    const size_t pg = 4096;
    uintptr_t a0 = ((uintptr_t)base + pg - 1) & ~(uintptr_t)(pg - 1), a1 = ((uintptr_t)base + bytes) & ~(uintptr_t)(pg - 1);
    if (a1 <= a0) return 0;
    size_t chunk = (size_t)256 << 20;
    while ((a1 - a0 + chunk - 1) / chunk > 60) chunk *= 2;
    for (uintptr_t a = a0; a < a1; a += chunk) {
        const size_t n = (size_t)(a + chunk <= a1 ? chunk : a1 - a);
        e = (int)gpuHostRegister((void *)a, n, gpuHostRegisterPortable);
        if (e != gpuSuccess) {
            gpuGetLastError();
            fprintf(stderr, "INFO: KV streaming: chunk at +%.2f GiB (%.0f MiB) failed: %s (%d); pinned so far %.2f GiB\n",
                    (double)(a - a0) / 1073741824.0, n / 1048576.0, gpuGetErrorString((decltype(gpuGetLastError()))e), e,
                    (double)(a - a0) / 1073741824.0);
            for (int i = 0; i < st->reg_n; i++) gpuHostUnregister(st->reg_ptrs[i]);
            st->reg_n = 0;
            kvs_pinned_diag(bytes);
            return 0;
        }
        st->reg_ptrs[st->reg_n++] = (void *)a;
    }
    return 1;
}

/* How fast can this machine move pinned host memory into VRAM? Times a few wave-sized DMAs (page-locked source: the first bounce
 * slot when there is one, else the page-locked mirror). This is the ceiling for decode once the context outgrows the resident
 * prefix; a Gen4 x16 link gives ~22-25 GB/s, Gen3 x16 / Gen4 x8 ~11-13, Gen3 x8 / Gen4 x4 ~6-7. Not measured in pageable-without-bounce mode. */
static void kvs_probe_h2d(kvs_state_t *st, size_t wave_rows)
{
    const uint8_t *sk = NULL, *sv = NULL;
    const size_t nk = wave_rows * st->row_k, nv = wave_rows * st->row_v;
    if (st->nb > 0 && st->bounce[0]) { sk = st->bounce[0]; sv = st->bounce[0] + nk; }
    else if (!st->pageable) { sk = st->host_k; sv = st->host_v; }
    if (!sk || !st->ring_k[0] || !st->ring_v[0]) return;
    /* A PCIe link idles at a low speed (seen: 1.7 GB/s on a cold link, 13 GB/s once busy) and ramps up under load, so keep it busy for
     * ~250 ms first and report the first-copy rate separately. */
    double cold = 0.0;
    {
        const double t0 = kvs_now_ms();
        gpuMemcpyAsync(st->ring_k[0], sk, nk, gpuMemcpyHostToDevice, st->s_h2d);
        gpuMemcpyAsync(st->ring_v[0], sv, nv, gpuMemcpyHostToDevice, st->s_h2d);
        gpuStreamSynchronize(st->s_h2d);
        const double ms = kvs_now_ms() - t0;
        cold = ms > 0 ? (double)(nk + nv) / (ms * 1e6) : 0.0;
    }
    const double tw = kvs_now_ms();
    while (kvs_now_ms() - tw < 250.0) {
        for (int r = 0; r < 4; r++) {
            gpuMemcpyAsync(st->ring_k[0], sk, nk, gpuMemcpyHostToDevice, st->s_h2d);
            gpuMemcpyAsync(st->ring_v[0], sv, nv, gpuMemcpyHostToDevice, st->s_h2d);
        }
        gpuStreamSynchronize(st->s_h2d);
    }
    const int reps = 16;
    const double t0 = kvs_now_ms();
    for (int r = 0; r < reps; r++) {
        gpuMemcpyAsync(st->ring_k[0], sk, nk, gpuMemcpyHostToDevice, st->s_h2d);
        gpuMemcpyAsync(st->ring_v[0], sv, nv, gpuMemcpyHostToDevice, st->s_h2d);
    }
    gpuStreamSynchronize(st->s_h2d);
    const double ms = kvs_now_ms() - t0;
    fprintf(stderr, "INFO: KV streaming: measured pinned host->VRAM copy rate: %.1f GB/s on a warm link (%d x %.1f MiB in %.1f ms; first copy on the idle link: %.1f GB/s)\n",
            ms > 0 ? (double)reps * (nk + nv) / (ms * 1e6) : 0.0, reps, (nk + nv) / 1048576.0, ms, cold);
    gpuGetLastError();
}

/* Returns 0 = failed / unsupported (caller keeps the normal path), 1 = streaming active,
 * 2 = the whole cache fits in `budget` (caller should use the normal allocation). */
extern "C" int
picolm_gpu_kv_stream_alloc(size_t budget, int n_ord, size_t row_k, size_t row_v, int max_seq, int ubatch,
                           void *host_k, void *host_v, void *reg_base, size_t reg_bytes, int device)
{
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
#ifdef __HIP__
    fprintf(stderr, "INFO: KV streaming needs the CUDA FA3 prefill kernel; not available on HIP\n");
    (void)budget; (void)n_ord; (void)row_k; (void)row_v; (void)max_seq; (void)ubatch; (void)host_k; (void)host_v; (void)reg_base; (void)reg_bytes;
    return 0;
#else
    if (!ctx->has_imma) { fprintf(stderr, "INFO: KV streaming needs sm_80+ (FA3 prefill)\n"); return 0; }
    /* reg_bytes == 0: the mirror is already page-locked (allocated by picolm_gpu_host_alloc) */
    if (!host_k || !host_v || n_ord < 1 || max_seq < KVS_PAGE) return 0;
    if (kvs_active(device)) kvs_free(device);

    int S = 3, W = 8192;
    { const char *e = getenv("PICOLM_KV_STREAM_SLOTS"); if (e && atoi(e) >= 2) S = atoi(e); if (S > KVS_MAXS) S = KVS_MAXS; }
    { const char *e = getenv("PICOLM_KV_STREAM_WAVE");  if (e && atoi(e) >= KVS_PAGE) W = atoi(e); }
    kvs_state_t *st = &g_kvs[device];
    memset(st, 0, sizeof(*st));
    if (budget == KVS_BUDGET_MIN) {
        /* `auto`: the smallest arena that works (tail + ring, no resident prefix). The resident prefix is grown afterwards
         * by picolm_gpu_kv_stream_grow() into the VRAM that is REALLY left once every other buffer exists. */
        const int Tp = std::max(2, (ubatch + KVS_PAGE - 1) / KVS_PAGE + 1), Wp = std::max(1, (W + KVS_PAGE - 1) / KVS_PAGE);
        budget = (row_k + row_v) * (size_t)n_ord * (size_t)Tp * KVS_PAGE + (row_k + row_v) * (size_t)std::max(S, 2) * (size_t)Wp * KVS_PAGE + 1;
    }
    if (!kvs_plan_make(&st->plan, budget, n_ord, row_k, row_v, max_seq, ubatch, S, W)) {
        fprintf(stderr, "INFO: KV streaming: %.0f MiB is too small for tail+ring (min needed ~%.0f MiB)\n",
                budget / 1048576.0, ((double)(row_k + row_v) * n_ord * (ubatch + 2 * KVS_PAGE)) / 1048576.0);
        memset(st, 0, sizeof(*st)); return 0;
    }
    if (!st->plan.streaming) { memset(st, 0, sizeof(*st)); return 2; }
    const kvs_plan_t *p = &st->plan;
    st->n_ord = n_ord; st->max_seq = max_seq; st->row_k = row_k; st->row_v = row_v;
    st->host_k = (uint8_t *)host_k; st->host_v = (uint8_t *)host_v;
    st->poison = getenv("PICOLM_KV_STREAM_POISON") ? 1 : 0;
    st->stats = getenv("PICOLM_KV_STREAM_STATS") ? 1 : 0;
    { const char *e = getenv("PICOLM_KV_STREAM_PROF_EVERY"); st->prof_every = e ? atoi(e) : 0; }
    for (int i = 0; i < KVS_EVR; i++) st->tm_of_wave[i] = -1;

    /* page-lock the host mirror: cudaMemcpyAsync from pageable memory silently degrades to a synchronous
     * staged copy, which would serialise the whole pipeline. */
    if (reg_bytes) {
        const char *fp = getenv("PICOLM_KV_STREAM_PAGEABLE");
        if (fp && fp[0] == '1') {
            st->pageable = 1;
        } else if (!reg_base || !kvs_register_host(st, reg_base, reg_bytes)) {
            if (getenv("PICOLM_KV_STREAM_NO_PAGEABLE")) {
                fprintf(stderr, "INFO: KV streaming: could not page-lock the %.2f GiB host KV mirror\n", reg_bytes / 1073741824.0);
                memset(st, 0, sizeof(*st)); return 0;
            }
            fprintf(stderr, "INFO: KV streaming: the host KV mirror (%.2f GiB) cannot be page-locked here; using the pageable fallback "
                            "(copy threads, slower than pinned)\n", reg_bytes / 1073741824.0);
            st->pageable = 1;
        } else { st->reg_base = reg_base; st->reg_bytes = reg_bytes; st->host_registered = 1; }
    }

    const size_t res_bytes_k = (size_t)n_ord * p->R * row_k, res_bytes_v = (size_t)n_ord * p->R * row_v;
    const size_t tail_rows = (size_t)p->T_pages * KVS_PAGE, wave_rows = (size_t)p->W_pages * KVS_PAGE;
    int ok = 1;
    uint8_t *rk = NULL, *rv = NULL;
    ok &= gpu_ok(gpuMalloc((void **)&rk, res_bytes_k ? res_bytes_k : 256), "kvs resident K");
    ok &= ok && gpu_ok(gpuMalloc((void **)&rv, res_bytes_v ? res_bytes_v : 256), "kvs resident V");
    ok &= ok && gpu_ok(gpuMalloc((void **)&st->tail_k, (size_t)n_ord * tail_rows * row_k), "kvs tail K");
    ok &= ok && gpu_ok(gpuMalloc((void **)&st->tail_v, (size_t)n_ord * tail_rows * row_v), "kvs tail V");
    for (int i = 0; ok && i < p->S; i++) {
        ok &= gpu_ok(gpuMalloc((void **)&st->ring_k[i], wave_rows * row_k), "kvs ring K");
        ok &= ok && gpu_ok(gpuMalloc((void **)&st->ring_v[i], wave_rows * row_v), "kvs ring V");
    }
    if (ok) {
        int nb = 0;
#ifdef __HIP__
        nb = hipStreamNonBlocking;
#else
        nb = cudaStreamNonBlocking;
#endif
        ok &= gpu_ok(gpuStreamCreateWithFlags(&st->s_h2d, nb), "kvs h2d stream");
        ok &= ok && gpu_ok(gpuStreamCreateWithFlags(&st->s_d2h, nb), "kvs d2h stream");
        for (int i = 0; ok && i < KVS_EVR; i++) {
            ok &= gpu_ok(gpuEventCreateWithFlags(&st->ev_ready[i], gpuEventDisableTiming), "kvs event");
            ok &= ok && gpu_ok(gpuEventCreateWithFlags(&st->ev_free[i], gpuEventDisableTiming), "kvs event");
            ok &= ok && gpu_ok(gpuEventCreateWithFlags(&st->ev_st[i], gpuEventDisableTiming), "kvs event");
        }
        ok &= ok && gpu_ok(gpuEventCreateWithFlags(&st->ev_store, gpuEventDisableTiming), "kvs event");
        st->ev_wb = (gpuEvent_t *)calloc((size_t)n_ord, sizeof(gpuEvent_t));
        st->wb_valid = (int *)calloc((size_t)n_ord, sizeof(int));
        st->res_valid = (int *)calloc((size_t)n_ord, sizeof(int));
        st->tail_pg = (int *)malloc((size_t)n_ord * p->T_pages * sizeof(int));
        st->slot_wt_seq = (long *)calloc((size_t)2 * n_ord * p->T_pages, sizeof(long));
        if (!st->ev_wb || !st->wb_valid || !st->res_valid || !st->tail_pg || !st->slot_wt_seq) ok = 0;
        for (int o = 0; ok && o < n_ord; o++) ok &= gpu_ok(gpuEventCreateWithFlags(&st->ev_wb[o], gpuEventDisableTiming), "kvs event");
        if (ok && st->stats) { ok &= gpu_ok(gpuEventCreate(&st->pass_ea), "kvs timing event") && gpu_ok(gpuEventCreate(&st->pass_eb), "kvs timing event"); }
        if (ok && st->stats)
            for (int i = 0; ok && i < KVS_TM; i++)
                ok &= gpu_ok(gpuEventCreate(&st->tm_sa[i]), "kvs timing event") && gpu_ok(gpuEventCreate(&st->tm_sb[i]), "kvs timing event")
                   && gpu_ok(gpuEventCreate(&st->tm_da[i]), "kvs timing event") && gpu_ok(gpuEventCreate(&st->tm_db[i]), "kvs timing event");
        for (int i = 0; ok && i < n_ord * p->T_pages; i++) st->tail_pg[i] = -1;
    }
    if (!ok) {
        /* hand rk/rv to the common free path through g_kv_*, then unwind */
        g_kv_k_dev[device] = (uint16_t *)rk; g_kv_v_dev[device] = (uint16_t *)rv;
        g_kv_k_cap[device] = res_bytes_k; g_kv_v_cap[device] = res_bytes_v;
        st->on = 1; kvs_free(device);
        if (g_kv_k_dev[device]) { gpuFree(g_kv_k_dev[device]); g_kv_k_dev[device] = NULL; g_kv_k_cap[device] = 0; }
        if (g_kv_v_dev[device]) { gpuFree(g_kv_v_dev[device]); g_kv_v_dev[device] = NULL; g_kv_v_cap[device] = 0; }
        return 0;
    }
    if (g_kv_k_dev[device]) gpuFree(g_kv_k_dev[device]);
    if (g_kv_v_dev[device]) gpuFree(g_kv_v_dev[device]);
    st->res_k = rk; st->res_v = rv;
    g_kv_k_dev[device] = (uint16_t *)rk; g_kv_v_dev[device] = (uint16_t *)rv;   /* non-NULL: existing guards keep passing */
    g_kv_k_cap[device] = res_bytes_k ? res_bytes_k : 256; g_kv_v_cap[device] = res_bytes_v ? res_bytes_v : 256;
    if (st->poison) {                                  /* NaN-ish bytes: a stale/unfenced read shows up as garbage output */
        gpuMemset(st->tail_k, 0xFF, (size_t)n_ord * tail_rows * row_k); gpuMemset(st->tail_v, 0xFF, (size_t)n_ord * tail_rows * row_v);
        for (int i = 0; i < p->S; i++) { gpuMemset(st->ring_k[i], 0xFF, wave_rows * row_k); gpuMemset(st->ring_v[i], 0xFF, wave_rows * row_v); }
        gpuMemset(rk, 0xFF, res_bytes_k); gpuMemset(rv, 0xFF, res_bytes_v);
    }
    kvs_sched_init(&st->sched, p);
    if (st->pageable) {
        /* Staging: a few threads copy mirror -> pinned bounce slots (CPU memory bandwidth is far above PCIe), then the DMA
         * to the ring runs at full PCIe speed. Without it the driver stages pageable copies single-threaded (~7 GB/s). */
        int nthr = 4;
        { unsigned hw = std::thread::hardware_concurrency(); if (hw && hw / 4 < (unsigned)nthr) nthr = (int)std::max(2u, hw / 4); }
        { const char *e = getenv("PICOLM_KV_STREAM_STAGE_THREADS"); if (e) nthr = atoi(e); }
        int nb = 4;
        { const char *e = getenv("PICOLM_KV_STREAM_BOUNCE_SLOTS"); if (e) nb = atoi(e); }
        if (nb > KVS_NB) nb = KVS_NB;
        st->bounce_bytes = wave_rows * (row_k + row_v);
        if (nthr >= 1 && nb >= 2) {
            int got = 0, okb = 1;
            for (int i = 0; i < nb && okb; i++) {
                if (gpuMallocHost((void **)&st->bounce[i], st->bounce_bytes) != gpuSuccess) { gpuGetLastError(); st->bounce[i] = NULL; okb = 0; break; }
                if (gpuEventCreateWithFlags(&st->ev_bounce[i], gpuEventDisableTiming) != gpuSuccess) { gpuFreeHost(st->bounce[i]); st->bounce[i] = NULL; okb = 0; break; }
                got++;
            }
            if (!okb || got < 2) {
                for (int i = 0; i < KVS_NB; i++) { if (st->bounce[i]) { gpuFreeHost(st->bounce[i]); st->bounce[i] = NULL; } if (st->ev_bounce[i]) { gpuEventDestroy(st->ev_bounce[i]); st->ev_bounce[i] = 0; } }
                fprintf(stderr, "INFO: KV streaming: could not page-lock %d x %.0f MiB bounce buffers; falling back to driver-staged copies (slower)\n", nb, st->bounce_bytes / 1048576.0);
                st->nb = 0;
            } else {
                st->nb = got; st->stage_threads = nthr;
                st->pool = new kvs_pool_t(nthr - 1);
            }
        }
        kvs_wk_t *w = new kvs_wk_t(); w->device = device; st->wk = w;
        w->th = std::thread(kvs_wk_loop, w, 1); w->td = std::thread(kvs_wk_loop, w, 0);
    }
    kvs_probe_h2d(st, wave_rows);                         /* after the bounce buffers exist */
    st->on = 1;
    g_kv_host_valid[device] = 0;
    fprintf(stderr, "INFO: KV streaming ON: budget %.0f MiB = resident %d tok (%.0f MiB) + tail %d tok (%.0f MiB) + ring %d x %d tok (%.0f MiB); "
                    "context %d tok, host mirror %.2f GiB %s%s\n",
            budget / 1048576.0, p->R, p->bytes_resident / 1048576.0, p->T_pages * KVS_PAGE, p->bytes_tail / 1048576.0,
            p->S, p->W_pages * KVS_PAGE, p->bytes_ring / 1048576.0, max_seq, ((double)max_seq * n_ord * (row_k + row_v)) / 1073741824.0,
            st->pageable ? (st->nb ? "PAGEABLE (staged: parallel copy -> pinned bounce)" : "PAGEABLE (driver-staged copies)") : "pinned", st->poison ? " [POISON]" : "");
    return 1;
#endif
}

/* ---------------------------------------------------------------- coherence: lazy refill / invalidate */
/* Rows [0, pos) of `ord` (or all layers when ord<0) were rewritten behind our back (host rows replaced,
 * cache cleared, rewind): forget the device copies that cover them; they are refilled from the host mirror
 * the next time attention needs them. */
static void kvs_invalidate_from(int device, int ord, int pos)
{
    kvs_state_t *st = &g_kvs[device];
    if (!st->on) return;
    const int T = st->plan.T_pages, o0 = ord < 0 ? 0 : ord, o1 = ord < 0 ? st->n_ord : ord + 1;
    for (int o = o0; o < o1 && o < st->n_ord; o++) {
        if (st->res_valid[o] > pos) st->res_valid[o] = pos;
        for (int sl = 0; sl < T; sl++) {
            int pg = st->tail_pg[o * T + sl];
            if (pg >= 0 && (pg + 1) * KVS_PAGE > pos) st->tail_pg[o * T + sl] = -1;
        }
    }
}

static int kvs_host_rows_changed(int device, int ord, int is_k, int start_pos, int n_positions, const void *host_rows)
{
    kvs_state_t *st = &g_kvs[device];
    if (ord < 0 || ord >= st->n_ord || start_pos < 0 || start_pos + n_positions > st->max_seq) return 0;
    kvs_drain_d2h(device);                                  /* never race a write-back with the memcpy below */
    uint8_t *dst = kvs_host_row(st, is_k, ord, start_pos);
    if ((const uint8_t *)host_rows != dst)
        memcpy(dst, host_rows, (size_t)n_positions * (is_k ? st->row_k : st->row_v));
    kvs_invalidate_from(device, ord, start_pos);
    return 1;
}

/* Make tail page `pg` of layer `ord` hold rows [pg*PAGE, upto) from the host mirror unless it already holds that page. */
static void kvs_tail_need(gpu_device_ctx_t *ctx, kvs_state_t *st, int ord, int pg, int upto)
{
    const int T = st->plan.T_pages, slot = pg % T;
    if (st->tail_pg[ord * T + slot] == pg) return;
    kvs_drain_d2h((int)(st - g_kvs));
    const int lo = pg * KVS_PAGE, hi = upto < (pg + 1) * KVS_PAGE ? upto : (pg + 1) * KVS_PAGE;
    if (hi > lo) {
        for (int kk = 1; kk >= 0; kk--) {
            const size_t rb = kk ? st->row_k : st->row_v;
            gpu_ok(gpuMemcpyAsync(kvs_tail_row(st, kk, ord, slot * KVS_PAGE), kvs_host_row(st, kk, ord, lo), (size_t)(hi - lo) * rb,
                                  gpuMemcpyHostToDevice, ctx->stream), "kvs tail refill");
        }
        st->st_refill_pages++;
    }
    st->tail_pg[ord * T + slot] = pg;
}

/* Everything attention over keys [0,n) of layer `ord` reads from resident/tail must be valid. */
static void kvs_ensure(gpu_device_ctx_t *ctx, kvs_state_t *st, int ord, int n)
{
    const kvs_plan_t *p = &st->plan;
    const int need_res = n < p->R ? n : p->R;
    if (st->res_valid[ord] < need_res) {
        kvs_drain_d2h((int)(st - g_kvs));
        const int lo = st->res_valid[ord];
        for (int kk = 1; kk >= 0; kk--) {
            const size_t rb = kk ? st->row_k : st->row_v;
            gpu_ok(gpuMemcpyAsync(kvs_res_row(st, kk, ord, lo), kvs_host_row(st, kk, ord, lo), (size_t)(need_res - lo) * rb,
                                  gpuMemcpyHostToDevice, ctx->stream), "kvs resident refill");
        }
        st->res_valid[ord] = need_res;
        st->st_refill_pages += (size_t)(need_res - lo + KVS_PAGE - 1) / KVS_PAGE;
    }
    if (n > p->R) {
        const int last = (n - 1) / KVS_PAGE;
        for (int pg = kvs_tail_first_page(p, n); pg <= last; pg++) kvs_tail_need(ctx, st, ord, pg, n);
    }
}

/* ---------------------------------------------------------------- write path: store + write-through */
static int kvs_store(gpu_device_ctx_t *ctx, int is_k, int ord, int pos, int cnt, const float *src,
                     int kv_dim, int kv_type, size_t row_bytes, int device, int src_stride)
{
    kvs_state_t *st = &g_kvs[device];
    const kvs_plan_t *p = &st->plan;
    if (ord < 0 || ord >= st->n_ord || pos < 0 || cnt < 1 || pos + cnt > st->max_seq) return 0;
    if (row_bytes != (is_k ? st->row_k : st->row_v)) KVS_FAIL("row size %zu != planned %zu", row_bytes, is_k ? st->row_k : st->row_v);
    if (cnt > (p->T_pages - 1) * KVS_PAGE) KVS_FAIL("store of %d rows exceeds the tail (%d); raise PICOLM_PREFILL_UBATCH before load", cnt, (p->T_pages - 1) * KVS_PAGE);

    /* appending to a partly filled tail page: that page must already be on the device */
    if (pos >= p->R && pos % KVS_PAGE) kvs_tail_need(ctx, st, ord, pos / KVS_PAGE, pos);
    /* a store that STARTS a tail page reuses a slot whose previous page may still be read by its write-back */
    int slots[64];
    const int nent = kvs_tail_entries(p, pos, cnt, slots, 64);
    if (nent > 0) {
        if (st->pageable) {            /* the write-back is a host job: wait for the one that last read each slot */
            for (int i = 0; i < nent; i++) kvs_wk_wait(st, 0, st->slot_wt_seq[((size_t)(is_k ? 0 : 1) * st->n_ord + ord) * p->T_pages + slots[i]]);
        } else if (st->wb_valid[ord]) gpuStreamWaitEvent(ctx->stream, st->ev_wb[ord], 0);
    }

    kvs_run_t runs[16];
    const int nr = kvs_write_runs(p, pos, cnt, runs, 16);
    if (nr < 0) return 0;
    uint8_t *dst[16];
    for (int r = 0; r < nr; r++) {
        dst[r] = runs[r].is_tail ? kvs_tail_row(st, is_k, ord, runs[r].dev_row) : kvs_res_row(st, is_k, ord, runs[r].dev_row);
        const float *s = src + (size_t)(runs[r].pos - pos) * (src_stride > 0 ? src_stride : kv_dim);
        if (!kvs_store_launch(ctx, kv_type, kv_dim, dst[r], row_bytes, s, runs[r].cnt, src_stride)) return 0;
    }
    for (int r = 0; r < nr; r++) {
        if (!runs[r].is_tail) {
            if (runs[r].pos <= st->res_valid[ord] && runs[r].pos + runs[r].cnt > st->res_valid[ord])
                st->res_valid[ord] = runs[r].pos + runs[r].cnt;
        } else {
            for (int pg = runs[r].pos / KVS_PAGE; pg * KVS_PAGE < runs[r].pos + runs[r].cnt; pg++)
                st->tail_pg[ord * p->T_pages + pg % p->T_pages] = pg;
        }
    }
    /* write-through: the host mirror is authoritative, cold pages are re-fetched from it */
    if (st->pageable) {
        const int ei = (int)(st->st_ctr++ % KVS_EVR);
        gpuEventRecord(st->ev_st[ei], ctx->stream);
        kvs_run_t rr[16]; uint8_t *dd[16]; uint8_t *hh[16];
        for (int r = 0; r < nr; r++) { rr[r] = runs[r]; dd[r] = dst[r]; hh[r] = kvs_host_row(st, is_k, ord, runs[r].pos); st->st_d2h_bytes += (size_t)runs[r].cnt * row_bytes; }
        kvs_wk_t *w = (kvs_wk_t *)st->wk; gpuStream_t sd = st->s_d2h; gpuEvent_t ev = st->ev_st[ei];
        const long seq = kvs_wk_submit(st, 0, [=] {
            gpuStreamWaitEvent(sd, ev, 0);
            for (int r = 0; r < nr; r++)       /* pageable destination: returns once the data is in the mirror */
                if (gpuMemcpyAsync(hh[r], dd[r], (size_t)rr[r].cnt * row_bytes, gpuMemcpyDeviceToHost, sd) != gpuSuccess) w->err = 1;
        });
        for (int r = 0; r < nr; r++) if (runs[r].is_tail)
            for (int pg = runs[r].pos / KVS_PAGE; pg * KVS_PAGE < runs[r].pos + runs[r].cnt; pg++)
                st->slot_wt_seq[((size_t)(is_k ? 0 : 1) * st->n_ord + ord) * p->T_pages + pg % p->T_pages] = seq;
        return 1;
    }
    gpuEventRecord(st->ev_store, ctx->stream);
    gpuStreamWaitEvent(st->s_d2h, st->ev_store, 0);
    for (int r = 0; r < nr; r++) {
        gpu_ok(gpuMemcpyAsync(kvs_host_row(st, is_k, ord, runs[r].pos), dst[r], (size_t)runs[r].cnt * row_bytes,
                              gpuMemcpyDeviceToHost, st->s_d2h), "kvs write-through");
        st->st_d2h_bytes += (size_t)runs[r].cnt * row_bytes;
    }
    gpuEventRecord(st->ev_wb[ord], st->s_d2h);
    st->wb_valid[ord] = 1;
    return 1;
}

/* ---------------------------------------------------------------- one attention layer over spans */
typedef int (*kvs_launch_fn)(void *u, const kvs_span_t *sp, int idx, int n_launch, const uint8_t *kp, const uint8_t *vp);

static void kvs_span_ptrs(kvs_state_t *st, int ord, const kvs_span_t *sp, int ring_slot, const uint8_t **kp, const uint8_t **vp)
{
    if (sp->kind == KVS_RES)       { *kp = kvs_res_row(st, 1, ord, sp->t_lo);  *vp = kvs_res_row(st, 0, ord, sp->t_lo); }
    else if (sp->kind == KVS_TAIL) { *kp = kvs_tail_row(st, 1, ord, sp->tail_slot * KVS_PAGE); *vp = kvs_tail_row(st, 0, ord, sp->tail_slot * KVS_PAGE); }
    else                           { *kp = st->ring_k[ring_slot]; *vp = st->ring_v[ring_slot]; }
}

static void kvs_exec_copy(gpu_device_ctx_t *ctx, kvs_state_t *st, const kvs_op_t *o)
{
    const int slot = o->slot, rows = o->t_hi - o->t_lo;
    st->st_h2d_bytes += (size_t)rows * (st->row_k + st->row_v);
    st->st_waves++;
    const int tmi = (st->stats && (o->wave % 5) == 0 && st->tm_n < KVS_TM) ? st->tm_n++ : -1;
    st->tm_of_wave[o->wave % KVS_EVR] = tmi;
    if (tmi >= 0) st->tm_bytes[tmi] = (size_t)rows * (st->row_k + st->row_v);
    if (st->pageable) {
        /* the copy thread issues the (staged, possibly blocking) copies and records READY(k); the main thread
         * waits for that record before it enqueues the kernel's wait (see kvs_layer) */
        const kvs_op_t op = *o; kvs_state_t *s = st; kvs_wk_t *w = (kvs_wk_t *)st->wk;
        st->copy_seq[o->wave % KVS_EVR] = kvs_wk_submit(st, 1, [=] {
            const uint8_t *hk = kvs_host_row(s, 1, op.ord, op.t_lo), *hv = kvs_host_row(s, 0, op.ord, op.t_lo);
            const size_t nk = (size_t)rows * s->row_k, nv = (size_t)rows * s->row_v;
            if (s->nb > 0) {
                /* stage into a pinned bounce slot (waits for the DMA that last used it), then a real async DMA */
                const int bi = (int)(s->bounce_ctr++ % s->nb);
                const double t0 = kvs_now_ms();
                if (s->bounce_valid[bi]) gpuEventSynchronize(s->ev_bounce[bi]);
                const double t1 = kvs_now_ms();
                uint8_t *bk = s->bounce[bi], *bv = bk + nk;
                kvs_par_copy2((kvs_pool_t *)s->pool, bk, hk, nk, bv, hv, nv);
                s->ms_bounce_wait += t1 - t0; s->ms_stage += kvs_now_ms() - t1; s->bytes_staged += nk + nv;
                if (op.wait_wave_free >= 0) gpuStreamWaitEvent(s->s_h2d, s->ev_free[op.wait_wave_free % KVS_EVR], 0);   /* FREE(k-S) */
                if (tmi >= 0) gpuEventRecord(s->tm_da[tmi], s->s_h2d);
                if (gpuMemcpyAsync(s->ring_k[op.slot], bk, nk, gpuMemcpyHostToDevice, s->s_h2d) != gpuSuccess) w->err = 1;
                if (gpuMemcpyAsync(s->ring_v[op.slot], bv, nv, gpuMemcpyHostToDevice, s->s_h2d) != gpuSuccess) w->err = 1;
                if (tmi >= 0) gpuEventRecord(s->tm_db[tmi], s->s_h2d);
                gpuEventRecord(s->ev_bounce[bi], s->s_h2d); s->bounce_valid[bi] = 1;                                  /* bounce slot reusable after the DMA */
            } else {
                if (op.wait_wave_free >= 0) gpuStreamWaitEvent(s->s_h2d, s->ev_free[op.wait_wave_free % KVS_EVR], 0);   /* FREE(k-S) */
                if (gpuMemcpyAsync(s->ring_k[op.slot], hk, nk, gpuMemcpyHostToDevice, s->s_h2d) != gpuSuccess) w->err = 1;
                if (gpuMemcpyAsync(s->ring_v[op.slot], hv, nv, gpuMemcpyHostToDevice, s->s_h2d) != gpuSuccess) w->err = 1;
            }
            gpuEventRecord(s->ev_ready[op.wave % KVS_EVR], s->s_h2d);                                              /* READY(k) */
        });
        return;
    }
    if (o->wait_wave_free >= 0) gpuStreamWaitEvent(st->s_h2d, st->ev_free[o->wait_wave_free % KVS_EVR], 0);   /* FREE(k-S) */
    if (st->wb_valid[o->ord])   gpuStreamWaitEvent(st->s_h2d, st->ev_wb[o->ord], 0);                          /* host rows final */
    if (tmi >= 0) gpuEventRecord(st->tm_da[tmi], st->s_h2d);
    gpu_ok(gpuMemcpyAsync(st->ring_k[slot], kvs_host_row(st, 1, o->ord, o->t_lo), (size_t)rows * st->row_k, gpuMemcpyHostToDevice, st->s_h2d), "kvs wave K");
    gpu_ok(gpuMemcpyAsync(st->ring_v[slot], kvs_host_row(st, 0, o->ord, o->t_lo), (size_t)rows * st->row_v, gpuMemcpyHostToDevice, st->s_h2d), "kvs wave V");
    if (tmi >= 0) gpuEventRecord(st->tm_db[tmi], st->s_h2d);
    gpuEventRecord(st->ev_ready[o->wave % KVS_EVR], st->s_h2d);                                                /* READY(k) */
    (void)ctx;
}

/* Runs attention for layer `ord` over keys [0,n): resident span, ring waves (with the copies the schedule says
 * are due), tail spans. `fn` launches the actual kernel for one span. Returns 1 on success. */
static int kvs_layer(gpu_device_ctx_t *ctx, kvs_state_t *st, int device, int ord, int n, int win_lo, kvs_launch_fn fn, void *u,
                     kvs_span_t *sp, int ns)
{
    const kvs_plan_t *p = &st->plan;
    static kvs_op_t ops[4096];
    (void)device;
    if (ord < 0 || ord >= st->n_ord) return 0;
    if (ord == 0) {
        if (st->pageable) { const double t0 = kvs_now_ms(); kvs_wk_idle(st, 0, 1); st->ms_drain += kvs_now_ms() - t0; }   /* waves of this pass read rows written back by EARLIER passes */
        kvs_stats_tick(st);
        if (st->stats) {
            if (st->pass_ev_valid) { float ms = 0; gpuEventSynchronize(st->pass_eb); if (gpuEventElapsedTime(&ms, st->pass_ea, st->pass_eb) == gpuSuccess) { st->ms_gpu_span += ms; st->n_gpu_span++; } else gpuGetLastError(); st->pass_ev_valid = 0; }
            gpuEventRecord(st->pass_ea, ctx->stream);
        }
    }
    /* Per-layer scheduling: this layer's win_lo (0 = full history) sets its wave count. begin_pass
     * resets k_copy = k_kern, which is a no-op because the previous layer's pump already issued
     * every copy its kernels unblocked. */
    kvs_sched_begin_pass(&st->sched, ord, 1, n, win_lo);
    st->pass_active = 1; st->pass_n = n;
    if (st->pageable && ((kvs_wk_t *)st->wk)->err) KVS_FAIL("a host<->device copy thread failed (see earlier CUDA errors)");
    st->last_ord = ord;
    kvs_ensure(ctx, st, ord, n);

    int nwave = 0, first_wave = 0, res_idx = -1;
    for (int i = 0; i < ns; i++) { if (sp[i].kind == KVS_RES) res_idx = i; if (sp[i].kind == KVS_WAVE) { if (!nwave) first_wave = i; nwave++; } }
    if (2 * nwave + p->S + 4 > 4096) KVS_FAIL("%d waves per layer is more than the schedule buffer holds; raise PICOLM_KV_STREAM_WAVE", nwave);
    const int no = kvs_sched_layer(&st->sched, ord, win_lo, ops, 4096);
    int launched = 0, res_done = res_idx < 0, ki = 0;
    for (int i = 0; i < no; i++) {
        const kvs_op_t *o = &ops[i];
        if (o->kind == KVS_OP_COPY) { kvs_exec_copy(ctx, st, o); continue; }
        if (!res_done) {                                   /* resident span first: it needs no copy, so it hides the first waves' latency */
            const uint8_t *kp, *vp; kvs_span_ptrs(st, ord, &sp[res_idx], 0, &kp, &vp);
            if (!fn(u, &sp[res_idx], launched++, ns, kp, vp)) return 0;
            res_done = 1;
        }
        if (ki >= nwave) KVS_FAIL("schedule has more waves (%d) than spans (%d)", ki + 1, nwave);
        const kvs_span_t *w = &sp[first_wave + ki];
        if (o->ord != ord || o->t_lo != w->t_lo || o->t_hi != w->t_hi)
            KVS_FAIL("schedule/span mismatch: op (ord %d [%d,%d)) vs layer %d span [%d,%d)", o->ord, o->t_lo, o->t_hi, ord, w->t_lo, w->t_hi);
        if (st->pageable) { const double t0 = kvs_now_ms(); kvs_wk_wait(st, 1, st->copy_seq[o->wave % KVS_EVR]); st->ms_main_wait += kvs_now_ms() - t0; }   /* copy thread has recorded READY(k) */
        const int tmi = st->tm_of_wave[o->wave % KVS_EVR];
        if (tmi >= 0) gpuEventRecord(st->tm_sa[tmi], ctx->stream);
        gpuStreamWaitEvent(ctx->stream, st->ev_ready[o->wave % KVS_EVR], 0);             /* READY(k) */
        if (tmi >= 0) gpuEventRecord(st->tm_sb[tmi], ctx->stream);
        const uint8_t *kp, *vp; kvs_span_ptrs(st, ord, w, o->slot, &kp, &vp);
        if (!fn(u, w, launched++, ns, kp, vp)) return 0;
        gpuEventRecord(st->ev_free[o->wave % KVS_EVR], ctx->stream);                     /* FREE(k) */
        ki++;
    }
    if (ki != nwave) KVS_FAIL("layer %d consumed %d of %d waves", ord, ki, nwave);
    if (!res_done) {
        const uint8_t *kp, *vp; kvs_span_ptrs(st, ord, &sp[res_idx], 0, &kp, &vp);
        if (!fn(u, &sp[res_idx], launched++, ns, kp, vp)) return 0;
    }
    for (int i = 0; i < ns; i++) if (sp[i].kind == KVS_TAIL) {
        const uint8_t *kp, *vp; kvs_span_ptrs(st, ord, &sp[i], 0, &kp, &vp);
        if (!fn(u, &sp[i], launched++, ns, kp, vp)) return 0;
    }
    if (launched != ns) KVS_FAIL("launched %d of %d spans", launched, ns);
    if (st->stats && ord == st->n_ord - 1) { gpuEventRecord(st->pass_eb, ctx->stream); st->pass_ev_valid = 1; }
    return 1;
}

/* ---------------------------------------------------------------- decode */
typedef struct {
    gpu_device_ctx_t *ctx; float *pmax, *psum, *pacc; const float *q;
    int ord, pos, n_heads, n_kv, hd, max_seq, kt, vt, warp, tile, total, n_swa;
    size_t kps, khs, vps, vhs; size_t shared_bytes;
    int cnt[KVS_MAX_SPANS], off[KVS_MAX_SPANS], chunk[KVS_MAX_SPANS];
} kvs_dec_t;

static int kvs_dec_launch(void *uu, const kvs_span_t *sp, int idx, int n_launch, const uint8_t *kp, const uint8_t *vp)
{
    kvs_dec_t *d = (kvs_dec_t *)uu; (void)n_launch;
    /* shifted base: base + (ord*max_seq + key)*pos_stride  ==  span pointer for key == t_lo */
    const uint8_t *kb = (const uint8_t *)((uintptr_t)kp - ((size_t)d->ord * d->max_seq + sp->t_lo) * d->kps);
    const uint8_t *vb = (const uint8_t *)((uintptr_t)vp - ((size_t)d->ord * d->max_seq + sp->t_lo) * d->vps);
    dim3 grid((unsigned)d->n_kv, (unsigned)d->cnt[idx], 1);
    const int ps = picolm_gpu_prof_slot(sp->kind == KVS_RES ? "kvs decode kernel: resident" : sp->kind == KVS_WAVE ? "kvs decode kernel: wave" : "kvs decode kernel: tail");
    picolm_gpu_prof_begin(d->ctx->device);
    if (d->tile) {
        if (!picolm_gpu_attention_decode_tile_launch(grid, d->ctx->stream, d->pmax, d->psum, d->pacc, d->q,
                (const uint16_t *)kb, (const uint16_t *)vb, d->ord, d->pos, d->n_heads, d->n_kv, d->hd, d->max_seq,
                d->kps, d->khs, d->vhs, d->cnt[idx], d->chunk[idx], 0, d->kt, sp->t_lo, sp->t_hi, d->total, d->off[idx], d->vps, d->vt))
            KVS_FAIL("tile decode kernel refused its shape in streaming mode");
    } else if (d->warp) {
        if (!picolm_gpu_attention_decode_warp_launch(grid, d->ctx->stream, d->pmax, d->psum, d->pacc, d->q,
                (const uint16_t *)kb, (const uint16_t *)vb, d->ord, d->pos, d->n_heads, d->n_kv, d->hd, d->max_seq,
                d->kps, d->khs, d->vhs, d->cnt[idx], d->chunk[idx], d->n_swa, d->kt, sp->t_lo, sp->t_hi, d->total, d->off[idx], d->vps, d->vt))
            KVS_FAIL("warp decode kernel refused its shape in streaming mode");
    } else {
        picolm_gpu_attention_decode_split_kernel<<<grid, 256, (unsigned)d->shared_bytes, d->ctx->stream>>>(
            d->pmax, d->psum, d->pacc, d->q, (const uint16_t *)kb, (const uint16_t *)vb, d->ord, d->pos, d->n_heads, d->n_kv,
            d->hd, d->max_seq, d->kps, d->khs, d->vhs, d->cnt[idx], d->chunk[idx], d->n_swa, d->kt, sp->t_lo, sp->t_hi, d->total,
            d->off[idx], d->vps, d->vt);
    }
    picolm_gpu_prof_end(ps);
    return gpu_ok(gpuGetLastError(), "kvs decode span");
}

static int kvs_attn_decode(float *xb_dev, const float *q_dev, int ord, int pos, int n_heads, int n_kv_heads, int head_dim,
                           int max_seq_len, gpu_device_ctx_t *ctx, int device, int n_swa,
                           size_t kps, size_t khs, size_t vps, size_t vhs, int kt, int vt)
{
    kvs_state_t *st = &g_kvs[device];
    (void)max_seq_len;
    if (kps != st->row_k || vps != st->row_v) KVS_FAIL("kv strides %zu/%zu != planned rows %zu/%zu", kps, vps, st->row_k, st->row_v);
    static int no_gpu_attn = -1;
    if (no_gpu_attn < 0) no_gpu_attn = getenv("PICOLM_ATTN_DECODE_CPU") ? 1 : 0;
    if (no_gpu_attn) KVS_FAIL("PICOLM_ATTN_DECODE_CPU cannot be combined with KV streaming");

    const int n = pos + 1, kv_mul = n_heads / n_kv_heads;
    const int win_lo = n_swa > 0 ? (n - n_swa > 0 ? n - n_swa : 0) : 0;   /* SWA: only keys >= win_lo are read */
    static kvs_span_t sp[KVS_MAX_SPANS];
    const int ns = kvs_spans_window(&st->plan, n, win_lo, sp, KVS_MAX_SPANS);
    if (ns <= 0 || ns > ATTN_DECODE_MAX_SPLITS) KVS_FAIL("%d spans for %d keys (max %d)", ns, n, ATTN_DECODE_MAX_SPLITS);

    static kvs_dec_t d;
    d.ctx = ctx; d.q = q_dev; d.ord = ord; d.pos = pos; d.n_heads = n_heads; d.n_kv = n_kv_heads; d.hd = head_dim;
    d.max_seq = st->max_seq; d.kt = kt; d.vt = vt; d.kps = kps; d.khs = khs; d.vps = vps; d.vhs = vhs;
    d.n_swa = n_swa;
    d.tile = attn_decode_tile_ok(head_dim, kv_mul, kt, vt);
    d.warp = d.tile ? 0 : attn_decode_warp_ok(head_dim, kv_mul, kt, vt);

    /* split budget: the same total the whole-history launch would use, shared out by span length */
    const int eff_n = n - win_lo;   /* SWA: only the window length is live */
    int target = d.tile ? (n + attn_decode_tile_keys() - 1) / attn_decode_tile_keys()
               : d.warp ? (384 + n_kv_heads - 1) / n_kv_heads : (eff_n + ATTN_DECODE_TARGET_CHUNK - 1) / ATTN_DECODE_TARGET_CHUNK;
    if (target > ATTN_DECODE_MAX_SPLITS) target = ATTN_DECODE_MAX_SPLITS;
    if (target < ns) target = ns;
    int total = 0;
    for (int i = 0; i < ns; i++) {
        const int len = sp[i].t_hi - sp[i].t_lo;
        int c = (int)((long long)target * len / eff_n); if (c < 1) c = 1;
        const int cmax = (len + 15) / 16; if (c > cmax) c = cmax;       /* keep >= 16 keys per split */
        d.cnt[i] = c; total += c;
    }
    while (total > ATTN_DECODE_MAX_SPLITS) {                              /* trim the largest until it fits the merge kernel */
        int bi = 0; for (int i = 1; i < ns; i++) if (d.cnt[i] > d.cnt[bi]) bi = i;
        if (d.cnt[bi] <= 1) KVS_FAIL("cannot fit %d spans in %d splits", ns, ATTN_DECODE_MAX_SPLITS);
        d.cnt[bi]--; total--;
    }
    { int off = 0; for (int i = 0; i < ns; i++) { d.off[i] = off; off += d.cnt[i]; d.chunk[i] = (sp[i].t_hi - sp[i].t_lo + d.cnt[i] - 1) / d.cnt[i]; } }
    d.total = total;

    const size_t need = (size_t)n_heads * total * (head_dim + 2) * sizeof(float);
    if (!reserve(&ctx->attn_partial, &ctx->attn_partial_cap, need)) return 0;
    d.pmax = ctx->attn_partial; d.psum = d.pmax + (size_t)n_heads * total; d.pacc = d.psum + (size_t)n_heads * total;
    /* identical to the split-kernel launch in attn_decode_dispatch */
    d.shared_bytes = 2 * head_dim * sizeof(uint16_t) + 256 * sizeof(float) + (size_t)kv_mul * head_dim * sizeof(float)
                   + (size_t)kv_mul * sizeof(float) + (size_t)kv_mul * sizeof(float) + 2 * sizeof(float);

    const double th0 = st->stats ? kvs_now_ms() : 0.0;
    const int ps_layer = picolm_gpu_prof_slot("kvs decode attn layer (stream time)");
    picolm_gpu_prof_begin(device);
    if (!kvs_layer(ctx, st, device, ord, n, win_lo, kvs_dec_launch, &d, sp, ns)) return 0;

    /* merge across ALL spans */
    const int ps_merge = picolm_gpu_prof_slot("kvs decode merge");
    picolm_gpu_prof_begin(device);
    const size_t merge_shared = (size_t)kv_mul * 2 * sizeof(float) + (size_t)kv_mul * ATTN_DECODE_MAX_SPLITS * sizeof(float);
    dim3 grid_merge((unsigned)n_kv_heads, (unsigned)kv_mul, 1);                  /* one block per query head */
    picolm_gpu_attention_decode_merge_kernel<<<grid_merge, 128, (unsigned)merge_shared, ctx->stream>>>(
        xb_dev, d.pmax, d.psum, d.pacc, n_heads, n_kv_heads, head_dim, total);
    picolm_gpu_prof_end(ps_merge);
    picolm_gpu_prof_end(ps_layer);
    if (st->stats) st->ms_host_layer += kvs_now_ms() - th0;
    gpu_dispatch_print(d.tile ? "attn_decode_stream_tile" : d.warp ? "attn_decode_stream_warp" : "attn_decode_stream_split");
    return gpu_ok(gpuGetLastError(), "kvs decode merge");
}

/* ---------------------------------------------------------------- prefill (FA3, chained spans) */
typedef struct {
    gpu_device_ctx_t *ctx; float *out; const float *q; float *wstate;
    int ord, start_pos, n_tokens, n_heads, n_kv, hd, max_seq, kt, vt, n_swa;
    size_t kps, khs, vps, vhs;
} kvs_pf_t;

static int kvs_pf_launch(void *uu, const kvs_span_t *sp, int idx, int n_launch, const uint8_t *kp, const uint8_t *vp)
{
    kvs_pf_t *d = (kvs_pf_t *)uu;
    const int flags = n_launch == 1 ? 0 : ((idx > 0 ? 1 : 0) | (idx < n_launch - 1 ? 2 : 0));
    if (!picolm_gpu_attention_prefill_fa3_launch_ex(d->ctx->stream, d->out, d->q, kp, vp, d->ord, d->start_pos, d->n_tokens,
            d->n_heads, d->n_kv, d->hd, d->max_seq, d->kps, d->khs, d->vps, d->vhs, d->n_swa, d->kt, d->vt,
            sp->t_lo, sp->t_hi, d->wstate, flags))
        KVS_FAIL("FA3 refused a streamed span (hd=%d kt=%d vt=%d); set PICOLM_FA3_DEBUG=1 for the reason", d->hd, d->kt, d->vt);
    return 1;
}

static int kvs_attn_prefill(float *xb_out_dev, const float *q_dev, int ord, int start_pos, int n_tokens, int n_heads,
                            int n_kv_heads, int head_dim, int max_seq_len, gpu_device_ctx_t *ctx, int device, int n_swa,
                            size_t kps, size_t khs, size_t vps, size_t vhs, int kt, int vt)
{
    kvs_state_t *st = &g_kvs[device];
    (void)max_seq_len;
    if (kps != st->row_k || vps != st->row_v) KVS_FAIL("kv strides %zu/%zu != planned rows %zu/%zu", kps, vps, st->row_k, st->row_v);
    const int n = start_pos + n_tokens;
    /* SWA: keys below start_pos - n_swa + 1 are outside every query row's window (FA3 masks them per row).
     * Floor to a multiple of 64: FA3 requires span_lo % 64 == 0; the extra keys are masked. */
    int win_lo = n_swa > 0 ? (start_pos - n_swa + 1 > 0 ? start_pos - n_swa + 1 : 0) : 0;
    win_lo = (win_lo / 64) * 64;
    static kvs_span_t sp[KVS_MAX_SPANS];
    const int ns = kvs_spans_window(&st->plan, n, win_lo, sp, KVS_MAX_SPANS);
    if (ns <= 0) return 0;

    static kvs_pf_t d;
    d.ctx = ctx; d.out = xb_out_dev; d.q = q_dev; d.ord = ord; d.start_pos = start_pos; d.n_tokens = n_tokens;
    d.n_heads = n_heads; d.n_kv = n_kv_heads; d.hd = head_dim; d.max_seq = st->max_seq; d.kt = kt; d.vt = vt; d.n_swa = n_swa;
    d.kps = kps; d.khs = khs; d.vps = vps; d.vhs = vhs; d.wstate = NULL;
    if (ns > 1) {
        const size_t need = (size_t)n_tokens * n_heads * (head_dim + 2) * sizeof(float);
        if (!reserve(&st->wstate, &st->wstate_cap, need)) return 0;
        d.wstate = st->wstate;
    }
    const double th0 = st->stats ? kvs_now_ms() : 0.0;
    const int ps_layer = picolm_gpu_prof_slot("kvs prefill attn layer (stream time)");
    picolm_gpu_prof_begin(device);
    if (!kvs_layer(ctx, st, device, ord, n, win_lo, kvs_pf_launch, &d, sp, ns)) return 0;
    picolm_gpu_prof_end(ps_layer);
    if (st->stats) st->ms_host_layer += kvs_now_ms() - th0;
    gpu_dispatch_print("attn_prefill_stream_fa3");
    return 1;
}

/* ---------------------------------------------------------------- host-visible mirror API (slot save/restore, CPU fallback)
 * The wrappers in backend_gpu_host_misc.cu only dispatch here, so these are exercised by tests/kvstream_mock.cpp. */

/* Write-through already keeps the host mirror current: "flush" = wait for the write-back to land, then (only when the
 * caller wants the rows in a DIFFERENT buffer) copy them out. /slots save passes the mirror itself. */
static int kvs_flush_to_cpu(uint8_t *cpu_k, uint8_t *cpu_v, int n_attn_ord, int max_seq, int n_pos,
                            size_t row_sz_k, size_t row_sz_v, int device)
{
    kvs_state_t *st = &g_kvs[device];
    if (!cpu_k || !cpu_v) return 0;
    if (n_pos < 1 || n_pos > max_seq) n_pos = max_seq;
    kvs_drain_d2h(device);
    if (cpu_k != st->host_k || cpu_v != st->host_v) {
        if (row_sz_k != st->row_k || row_sz_v != st->row_v) return 0;
        for (int o = 0; o < n_attn_ord && o < st->n_ord; o++) {
            memcpy(cpu_k + (size_t)o * max_seq * row_sz_k, st->host_k + (size_t)o * st->max_seq * st->row_k, (size_t)n_pos * row_sz_k);
            memcpy(cpu_v + (size_t)o * max_seq * row_sz_v, st->host_v + (size_t)o * st->max_seq * st->row_v, (size_t)n_pos * row_sz_v);
        }
    }
    kvwm_commit(&g_kv_host_valid[device], n_pos);
    return 1;
}

static int kvs_sync_host(uint8_t *cpu_k, uint8_t *cpu_v, int n_attn_ord, int max_seq, int pos_to,
                         size_t row_sz_k, size_t row_sz_v, int device)
{
    kvs_state_t *st = &g_kvs[device];
    int from = 0, to = 0;
    kvs_drain_d2h(device);
    if (cpu_k != st->host_k || cpu_v != st->host_v) {
        if (row_sz_k != st->row_k || row_sz_v != st->row_v) return 0;
        if (!kvwm_plan_sync(g_kv_host_valid[device], pos_to, max_seq, &from, &to)) return 1;
        for (int o = 0; o < n_attn_ord && o < st->n_ord; o++) {
            memcpy(cpu_k + ((size_t)o * max_seq + from) * row_sz_k, st->host_k + ((size_t)o * st->max_seq + from) * st->row_k, (size_t)(to - from) * row_sz_k);
            memcpy(cpu_v + ((size_t)o * max_seq + from) * row_sz_v, st->host_v + ((size_t)o * st->max_seq + from) * st->row_v, (size_t)(to - from) * row_sz_v);
        }
        kvwm_commit(&g_kv_host_valid[device], to);
    } else {
        kvwm_commit(&g_kv_host_valid[device], pos_to < max_seq ? pos_to : max_seq);
    }
    return 1;
}

/* The CPU-side cache (just filled by kvcache_load / a CLI --cache restore) becomes the mirror's content; the device
 * copies are forgotten and refilled lazily by the next attention pass. */
static int kvs_upload_from_cpu(const uint8_t *cpu_k, const uint8_t *cpu_v, int n_attn_ord, int max_seq_len, int n_pos,
                               size_t row_sz_k, size_t row_sz_v, int device)
{
    kvs_state_t *st = &g_kvs[device];
    if (!cpu_k || !cpu_v) return 0;
    if (n_pos < 1 || n_pos > max_seq_len) n_pos = max_seq_len;
    kvs_drain_d2h(device);
    if (cpu_k != st->host_k || cpu_v != st->host_v) {
        if (row_sz_k != st->row_k || row_sz_v != st->row_v) return 0;
        for (int o = 0; o < n_attn_ord && o < st->n_ord; o++) {
            memcpy(st->host_k + (size_t)o * st->max_seq * st->row_k, cpu_k + (size_t)o * max_seq_len * row_sz_k, (size_t)n_pos * row_sz_k);
            memcpy(st->host_v + (size_t)o * st->max_seq * st->row_v, cpu_v + (size_t)o * max_seq_len * row_sz_v, (size_t)n_pos * row_sz_v);
        }
    }
    kvs_invalidate_from(device, -1, 0);
    return 1;
}

/* ---------------------------------------------------------------- grow the resident prefix into leftover VRAM
 * The arena is sized BEFORE the pipeline / prefill-batch / Q8-scratch buffers exist, so `auto` has to reserve room for
 * them blind. Once everything else is allocated, whatever is still free (minus a safety margin for lazily allocated
 * scratch) is worth more as resident prefix than as headroom: every resident token is a token that no longer crosses
 * PCIe on every decode step. The resident arena is only a CACHE of the host mirror, so this is safe: free it, allocate
 * a bigger one, and let the next attention pass refill it lazily. Returns 1 if the cache is usable afterwards. */
extern "C" int picolm_gpu_kv_stream_grow(int device, size_t margin_bytes)
{
    if (!kvs_active(device)) return 0;
    kvs_state_t *st = &g_kvs[device];
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return 0;
    kvs_plan_t *p = &st->plan;
    const size_t per_page = (st->row_k + st->row_v) * (size_t)st->n_ord * KVS_PAGE;
    const double tok_per_mib = 1048576.0 / ((double)per_page / KVS_PAGE);
    const int maxp = (st->max_seq + KVS_PAGE - 1) / KVS_PAGE, cur = p->R / KVS_PAGE;
    size_t fb = 0, tb = 0;
    gpuMemGetInfo(&fb, &tb);
    fprintf(stderr, "INFO: KV streaming: VRAM free after all buffers were allocated: %.0f MiB (kept free as margin: %.0f MiB); resident prefix is %d tok\n",
            fb / 1048576.0, margin_bytes / 1048576.0, p->R);
    if (cur >= maxp) { fprintf(stderr, "INFO: KV streaming: the whole %d-token context is already resident\n", st->max_seq); return 1; }
    if (fb <= margin_bytes || (fb - margin_bytes) / per_page < 1) {
        fprintf(stderr, "INFO: KV streaming: NO spare VRAM to grow the resident prefix (free %.0f MiB, margin %.0f MiB): the cold part of the context will be streamed "
                        "on every step. Each extra 100 MiB would keep ~%.0f more tokens resident. Options: lower PICOLM_KV_STREAM_MARGIN_MIB (risk: OOM in lazily "
                        "allocated buffers), a smaller model/quant, a smaller -c, or a smaller KV type (tq4/tq4 holds ~1.9x more tokens per MiB than q8_0/q8_0).\n",
                fb / 1048576.0, margin_bytes / 1048576.0, 100.0 * tok_per_mib);
        return 1;
    }
    const size_t spare = fb - margin_bytes;
    long add = (long)(spare / per_page);
    if (add > maxp - cur) add = maxp - cur;
    gpuDeviceSynchronize();
    gpuFree(st->res_k); gpuFree(st->res_v);
    st->res_k = st->res_v = NULL; g_kv_k_dev[device] = NULL; g_kv_v_dev[device] = NULL;
    int pages = cur + (int)add;
    uint8_t *nk = NULL, *nv = NULL;
    for (;;) {
        const size_t bk = (size_t)pages * KVS_PAGE * st->n_ord * st->row_k, bv = (size_t)pages * KVS_PAGE * st->n_ord * st->row_v;
        const int e1 = (int)gpuMalloc((void **)&nk, bk ? bk : 256);
        const int e2 = e1 == gpuSuccess ? (int)gpuMalloc((void **)&nv, bv ? bv : 256) : e1;
        if (e1 == gpuSuccess && e2 == gpuSuccess) break;
        gpuGetLastError();
        if (nk) { gpuFree(nk); nk = NULL; } if (nv) { gpuFree(nv); nv = NULL; }
        if (pages <= cur) KVS_FAIL("could not re-allocate the %d-token resident KV prefix that was just freed", p->R);
        pages = cur + (pages - cur) / 2;                  /* the estimate was optimistic: halve the growth and retry */
    }
    if (st->poison) { gpuMemset(nk, 0xFF, (size_t)pages * KVS_PAGE * st->n_ord * st->row_k); gpuMemset(nv, 0xFF, (size_t)pages * KVS_PAGE * st->n_ord * st->row_v); }
    st->res_k = nk; st->res_v = nv;
    g_kv_k_dev[device] = (uint16_t *)nk; g_kv_v_dev[device] = (uint16_t *)nv;
    g_kv_k_cap[device] = (size_t)pages * KVS_PAGE * st->n_ord * st->row_k; g_kv_v_cap[device] = (size_t)pages * KVS_PAGE * st->n_ord * st->row_v;
    p->R = pages * KVS_PAGE;
    p->bytes_resident = per_page * (size_t)pages;
    for (int o = 0; o < st->n_ord; o++) st->res_valid[o] = 0;        /* refilled lazily from the host mirror */
    fprintf(stderr, "INFO: KV streaming: resident prefix grown to %d tokens (%.0f MiB) using the VRAM left after all buffers were allocated"
                    " (margin %.0f MiB)\n", p->R, p->bytes_resident / 1048576.0, margin_bytes / 1048576.0);
    return 1;
}
