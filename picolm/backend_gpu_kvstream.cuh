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
    /* res_k/res_v ARE g_kv_k_dev/g_kv_v_dev: picolm_gpu_kv_free()/the next alloc owns them */
    gpuFree(st->tail_k); gpuFree(st->tail_v);
    for (int i = 0; i < KVS_MAXS; i++) { if (st->ring_k[i]) gpuFree(st->ring_k[i]); if (st->ring_v[i]) gpuFree(st->ring_v[i]); }
    if (st->wstate) gpuFree(st->wstate);
    for (int i = 0; i < KVS_EVR; i++) { if (st->ev_ready[i]) gpuEventDestroy(st->ev_ready[i]); if (st->ev_free[i]) gpuEventDestroy(st->ev_free[i]); if (st->ev_st[i]) gpuEventDestroy(st->ev_st[i]); }
    if (st->ev_store) gpuEventDestroy(st->ev_store);
    if (st->ev_wb) { for (int o = 0; o < st->n_ord; o++) if (st->ev_wb[o]) gpuEventDestroy(st->ev_wb[o]); free(st->ev_wb); }
    if (st->s_h2d) gpuStreamDestroy(st->s_h2d);
    if (st->s_d2h) gpuStreamDestroy(st->s_d2h);
    for (int i = 0; i < st->reg_n; i++) gpuHostUnregister(st->reg_ptrs[i]);
    free(st->wb_valid); free(st->tail_pg); free(st->res_valid); free(st->slot_wt_seq);
    if (getenv("PICOLM_KV_STREAM_STATS"))
        fprintf(stderr, "[KVS] waves=%llu H2D=%.1f MiB D2H=%.1f MiB refilled_pages=%llu\n", st->st_waves,
                st->st_h2d_bytes / 1048576.0, st->st_d2h_bytes / 1048576.0, st->st_refill_pages);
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
        kvs_wk_t *w = new kvs_wk_t(); w->device = device; st->wk = w;
        w->th = std::thread(kvs_wk_loop, w, 1); w->td = std::thread(kvs_wk_loop, w, 0);
    }
    st->on = 1;
    g_kv_host_valid[device] = 0;
    fprintf(stderr, "INFO: KV streaming ON: budget %.0f MiB = resident %d tok (%.0f MiB) + tail %d tok (%.0f MiB) + ring %d x %d tok (%.0f MiB); "
                    "context %d tok, host mirror %.2f GiB %s%s\n",
            budget / 1048576.0, p->R, p->bytes_resident / 1048576.0, p->T_pages * KVS_PAGE, p->bytes_tail / 1048576.0,
            p->S, p->W_pages * KVS_PAGE, p->bytes_ring / 1048576.0, max_seq, ((double)max_seq * n_ord * (row_k + row_v)) / 1073741824.0,
            st->pageable ? "PAGEABLE (copy threads)" : "pinned", st->poison ? " [POISON]" : "");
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
    if (sp->kind == KVS_RES)       { *kp = kvs_res_row(st, 1, ord, 0);  *vp = kvs_res_row(st, 0, ord, 0); }
    else if (sp->kind == KVS_TAIL) { *kp = kvs_tail_row(st, 1, ord, sp->tail_slot * KVS_PAGE); *vp = kvs_tail_row(st, 0, ord, sp->tail_slot * KVS_PAGE); }
    else                           { *kp = st->ring_k[ring_slot]; *vp = st->ring_v[ring_slot]; }
}

static void kvs_exec_copy(gpu_device_ctx_t *ctx, kvs_state_t *st, const kvs_op_t *o)
{
    const int slot = o->slot, rows = o->t_hi - o->t_lo;
    st->st_h2d_bytes += (size_t)rows * (st->row_k + st->row_v);
    st->st_waves++;
    if (st->pageable) {
        /* the copy thread issues the (staged, possibly blocking) copies and records READY(k); the main thread
         * waits for that record before it enqueues the kernel's wait (see kvs_layer) */
        const kvs_op_t op = *o; kvs_state_t *s = st; kvs_wk_t *w = (kvs_wk_t *)st->wk;
        st->copy_seq[o->wave % KVS_EVR] = kvs_wk_submit(st, 1, [=] {
            if (op.wait_wave_free >= 0) gpuStreamWaitEvent(s->s_h2d, s->ev_free[op.wait_wave_free % KVS_EVR], 0);   /* FREE(k-S) */
            if (gpuMemcpyAsync(s->ring_k[op.slot], kvs_host_row(s, 1, op.ord, op.t_lo), (size_t)rows * s->row_k, gpuMemcpyHostToDevice, s->s_h2d) != gpuSuccess) w->err = 1;
            if (gpuMemcpyAsync(s->ring_v[op.slot], kvs_host_row(s, 0, op.ord, op.t_lo), (size_t)rows * s->row_v, gpuMemcpyHostToDevice, s->s_h2d) != gpuSuccess) w->err = 1;
            gpuEventRecord(s->ev_ready[op.wave % KVS_EVR], s->s_h2d);                                              /* READY(k) */
        });
        return;
    }
    if (o->wait_wave_free >= 0) gpuStreamWaitEvent(st->s_h2d, st->ev_free[o->wait_wave_free % KVS_EVR], 0);   /* FREE(k-S) */
    if (st->wb_valid[o->ord])   gpuStreamWaitEvent(st->s_h2d, st->ev_wb[o->ord], 0);                          /* host rows final */
    gpu_ok(gpuMemcpyAsync(st->ring_k[slot], kvs_host_row(st, 1, o->ord, o->t_lo), (size_t)rows * st->row_k, gpuMemcpyHostToDevice, st->s_h2d), "kvs wave K");
    gpu_ok(gpuMemcpyAsync(st->ring_v[slot], kvs_host_row(st, 0, o->ord, o->t_lo), (size_t)rows * st->row_v, gpuMemcpyHostToDevice, st->s_h2d), "kvs wave V");
    gpuEventRecord(st->ev_ready[o->wave % KVS_EVR], st->s_h2d);                                                /* READY(k) */
    (void)ctx;
}

/* Runs attention for layer `ord` over keys [0,n): resident span, ring waves (with the copies the schedule says
 * are due), tail spans. `fn` launches the actual kernel for one span. Returns 1 on success. */
static int kvs_layer(gpu_device_ctx_t *ctx, kvs_state_t *st, int device, int ord, int n, kvs_launch_fn fn, void *u,
                     kvs_span_t *sp, int ns)
{
    const kvs_plan_t *p = &st->plan;
    static kvs_op_t ops[4096];
    (void)device;
    if (ord < 0 || ord >= st->n_ord) return 0;
    if (!st->pass_active || ord <= st->last_ord || n != st->pass_n) {
        if (ord != 0) KVS_FAIL("attention pass began at layer ordinal %d (expected 0); streaming needs every attention layer in order", ord);
        if (st->pageable) kvs_wk_idle(st, 0, 1);      /* waves of this pass read rows written back by EARLIER passes */
        kvs_sched_begin_pass(&st->sched, 0, st->n_ord, n);
        st->pass_active = 1; st->pass_n = n;
    }
    if (st->pageable && ((kvs_wk_t *)st->wk)->err) KVS_FAIL("a host<->device copy thread failed (see earlier CUDA errors)");
    st->last_ord = ord;
    kvs_ensure(ctx, st, ord, n);

    int nwave = 0, first_wave = 0, res_idx = -1;
    for (int i = 0; i < ns; i++) { if (sp[i].kind == KVS_RES) res_idx = i; if (sp[i].kind == KVS_WAVE) { if (!nwave) first_wave = i; nwave++; } }
    if (2 * nwave + p->S + 4 > 4096) KVS_FAIL("%d waves per layer is more than the schedule buffer holds; raise PICOLM_KV_STREAM_WAVE", nwave);
    const int no = kvs_sched_layer(&st->sched, ord, ops, 4096);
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
        if (st->pageable) kvs_wk_wait(st, 1, st->copy_seq[o->wave % KVS_EVR]);           /* copy thread has recorded READY(k) */
        gpuStreamWaitEvent(ctx->stream, st->ev_ready[o->wave % KVS_EVR], 0);             /* READY(k) */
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
    return 1;
}

/* ---------------------------------------------------------------- decode */
typedef struct {
    gpu_device_ctx_t *ctx; float *pmax, *psum, *pacc; const float *q;
    int ord, pos, n_heads, n_kv, hd, max_seq, kt, vt, warp, total;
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
    if (d->warp) {
        if (!picolm_gpu_attention_decode_warp_launch(grid, d->ctx->stream, d->pmax, d->psum, d->pacc, d->q,
                (const uint16_t *)kb, (const uint16_t *)vb, d->ord, d->pos, d->n_heads, d->n_kv, d->hd, d->max_seq,
                d->kps, d->khs, d->vhs, d->cnt[idx], d->chunk[idx], 0, d->kt, sp->t_lo, sp->t_hi, d->total, d->off[idx], d->vps, d->vt))
            KVS_FAIL("warp decode kernel refused its shape in streaming mode");
    } else {
        picolm_gpu_attention_decode_split_kernel<<<grid, 256, (unsigned)d->shared_bytes, d->ctx->stream>>>(
            d->pmax, d->psum, d->pacc, d->q, (const uint16_t *)kb, (const uint16_t *)vb, d->ord, d->pos, d->n_heads, d->n_kv,
            d->hd, d->max_seq, d->kps, d->khs, d->vhs, d->cnt[idx], d->chunk[idx], 0, d->kt, sp->t_lo, sp->t_hi, d->total,
            d->off[idx], d->vps, d->vt);
    }
    return gpu_ok(gpuGetLastError(), "kvs decode span");
}

static int kvs_attn_decode(float *xb_dev, const float *q_dev, int ord, int pos, int n_heads, int n_kv_heads, int head_dim,
                           int max_seq_len, gpu_device_ctx_t *ctx, int device, int n_swa,
                           size_t kps, size_t khs, size_t vps, size_t vhs, int kt, int vt)
{
    kvs_state_t *st = &g_kvs[device];
    (void)max_seq_len;
    if (n_swa > 0) KVS_FAIL("sliding-window attention layer reached streamed KV (unsupported)");
    if (kps != st->row_k || vps != st->row_v) KVS_FAIL("kv strides %zu/%zu != planned rows %zu/%zu", kps, vps, st->row_k, st->row_v);
    static int no_gpu_attn = -1;
    if (no_gpu_attn < 0) no_gpu_attn = getenv("PICOLM_ATTN_DECODE_CPU") ? 1 : 0;
    if (no_gpu_attn) KVS_FAIL("PICOLM_ATTN_DECODE_CPU cannot be combined with KV streaming");

    const int n = pos + 1, kv_mul = n_heads / n_kv_heads;
    static kvs_span_t sp[KVS_MAX_SPANS];
    const int ns = kvs_spans(&st->plan, n, sp, KVS_MAX_SPANS);
    if (ns <= 0 || ns > ATTN_DECODE_MAX_SPLITS) KVS_FAIL("%d spans for %d keys (max %d)", ns, n, ATTN_DECODE_MAX_SPLITS);

    static kvs_dec_t d;
    d.ctx = ctx; d.q = q_dev; d.ord = ord; d.pos = pos; d.n_heads = n_heads; d.n_kv = n_kv_heads; d.hd = head_dim;
    d.max_seq = st->max_seq; d.kt = kt; d.vt = vt; d.kps = kps; d.khs = khs; d.vps = vps; d.vhs = vhs;
    d.warp = attn_decode_warp_ok(head_dim, kv_mul, kt, vt);

    /* split budget: the same total the whole-history launch would use, shared out by span length */
    int target = d.warp ? (384 + n_kv_heads - 1) / n_kv_heads : (n + ATTN_DECODE_TARGET_CHUNK - 1) / ATTN_DECODE_TARGET_CHUNK;
    if (target > ATTN_DECODE_MAX_SPLITS) target = ATTN_DECODE_MAX_SPLITS;
    if (target < ns) target = ns;
    int total = 0;
    for (int i = 0; i < ns; i++) {
        const int len = sp[i].t_hi - sp[i].t_lo;
        int c = (int)((long long)target * len / n); if (c < 1) c = 1;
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

    if (!kvs_layer(ctx, st, device, ord, n, kvs_dec_launch, &d, sp, ns)) return 0;

    /* merge across ALL spans */
    const size_t merge_shared = (size_t)kv_mul * 2 * sizeof(float) + (size_t)kv_mul * ATTN_DECODE_MAX_SPLITS * sizeof(float);
    dim3 grid_merge((unsigned)n_kv_heads, (unsigned)kv_mul, 1);                  /* one block per query head */
    picolm_gpu_attention_decode_merge_kernel<<<grid_merge, 128, (unsigned)merge_shared, ctx->stream>>>(
        xb_dev, d.pmax, d.psum, d.pacc, n_heads, n_kv_heads, head_dim, total);
    gpu_dispatch_print(d.warp ? "attn_decode_stream_warp" : "attn_decode_stream_split");
    return gpu_ok(gpuGetLastError(), "kvs decode merge");
}

/* ---------------------------------------------------------------- prefill (FA3, chained spans) */
typedef struct {
    gpu_device_ctx_t *ctx; float *out; const float *q; float *wstate;
    int ord, start_pos, n_tokens, n_heads, n_kv, hd, max_seq, kt, vt;
    size_t kps, khs, vps, vhs;
} kvs_pf_t;

static int kvs_pf_launch(void *uu, const kvs_span_t *sp, int idx, int n_launch, const uint8_t *kp, const uint8_t *vp)
{
    kvs_pf_t *d = (kvs_pf_t *)uu;
    const int flags = n_launch == 1 ? 0 : ((idx > 0 ? 1 : 0) | (idx < n_launch - 1 ? 2 : 0));
    if (!picolm_gpu_attention_prefill_fa3_launch_ex(d->ctx->stream, d->out, d->q, kp, vp, d->ord, d->start_pos, d->n_tokens,
            d->n_heads, d->n_kv, d->hd, d->max_seq, d->kps, d->khs, d->vps, d->vhs, 0, d->kt, d->vt,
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
    if (n_swa > 0) KVS_FAIL("sliding-window attention layer reached streamed KV (unsupported)");
    if (kps != st->row_k || vps != st->row_v) KVS_FAIL("kv strides %zu/%zu != planned rows %zu/%zu", kps, vps, st->row_k, st->row_v);
    const int n = start_pos + n_tokens;
    static kvs_span_t sp[KVS_MAX_SPANS];
    const int ns = kvs_spans(&st->plan, n, sp, KVS_MAX_SPANS);
    if (ns <= 0) return 0;

    static kvs_pf_t d;
    d.ctx = ctx; d.out = xb_out_dev; d.q = q_dev; d.ord = ord; d.start_pos = start_pos; d.n_tokens = n_tokens;
    d.n_heads = n_heads; d.n_kv = n_kv_heads; d.hd = head_dim; d.max_seq = st->max_seq; d.kt = kt; d.vt = vt;
    d.kps = kps; d.khs = khs; d.vps = vps; d.vhs = vhs; d.wstate = NULL;
    if (ns > 1) {
        const size_t need = (size_t)n_tokens * n_heads * (head_dim + 2) * sizeof(float);
        if (!reserve(&st->wstate, &st->wstate_cap, need)) return 0;
        d.wstate = st->wstate;
    }
    if (!kvs_layer(ctx, st, device, ord, n, kvs_pf_launch, &d, sp, ns)) return 0;
    gpu_dispatch_print("attn_prefill_stream_fa3");
    return 1;
}
