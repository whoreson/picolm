/* backend_gpu_kvstream_state.h - state + forward declarations for GPU KV streaming.
 * Shared by backend_gpu_host_misc.cu and the CPU mock-GPU test (tests/kvstream_mock.cpp), so both see the same
 * struct. Needs gpuStream_t/gpuEvent_t, gpu_device_ctx_t, PICOLM_GPU_MAX_DEVICES and backend_kv_stream.h. */
#ifndef PICOLM_BACKEND_GPU_KVSTREAM_STATE_H
#define PICOLM_BACKEND_GPU_KVSTREAM_STATE_H
/* ---- KV streaming (see backend_kv_stream.h and backend_gpu_kvstream.cuh) --------------------------
 * Off unless the model loader called picolm_gpu_kv_stream_alloc(). When on, g_kv_k_dev/g_kv_v_dev point at
 * the RESIDENT PREFIX arena ([ord][R][row]), not at a full [ord][max_seq][row] cache, so every function in
 * this file that indexes them directly must take the streaming branch first. */
#define KVS_MAXS 8
typedef struct {
    int on;
    kvs_plan_t plan;
    int n_ord, max_seq;
    size_t row_k, row_v;                         /* bytes per (position, layer) */
    uint8_t *res_k, *res_v;                      /* resident prefix  [ord][R][row] */
    uint8_t *tail_k, *tail_v;                    /* circular tail    [ord][T_pages*PAGE][row] */
    uint8_t *ring_k[KVS_MAXS], *ring_v[KVS_MAXS];/* S wave slots, W tokens of ONE layer each */
    uint8_t *host_k, *host_v;                    /* host mirror [ord][max_seq][row] (owned by the model) */
    void *reg_base; size_t reg_bytes; int host_registered;
    void *reg_ptrs[64]; int reg_n;               /* ranges registered with gpuHostRegister (each unregistered at free) */
    gpuStream_t s_h2d, s_d2h;
#define KVS_EVR 256                              /* per-wave event rings: wave k uses index k % KVS_EVR (a lagging copy thread must not bind to a NEWER record) */
    gpuEvent_t ev_ready[KVS_EVR], ev_free[KVS_EVR], ev_st[KVS_EVR], ev_store, *ev_wb;
    int pageable;                                /* host mirror is NOT page-locked: transfers go through copy threads */
    void *wk;                                    /* kvs_wk_t* (copy threads), pageable mode only */
    long copy_seq[KVS_EVR];                      /* H2D job number of the copy for wave k (pageable mode) */
    long st_ctr;                                 /* store counter -> ev_st ring */
    /* pageable mode, H2D: waves are staged by a few threads into a small pinned bounce ring, then DMA'd at full PCIe speed */
#define KVS_NB 8
    uint8_t *bounce[KVS_NB]; int nb; size_t bounce_bytes; gpuEvent_t ev_bounce[KVS_NB]; int bounce_valid[KVS_NB]; long bounce_ctr;
    void *pool; int stage_threads;
    long *slot_wt_seq;                           /* [2][ord][T] D2H job number that last read each tail slot (pageable mode) */
    int *wb_valid;                               /* [ord] ev_wb recorded at least once */
    int *tail_pg;                                /* [ord][T_pages] page held by each tail slot, -1 none */
    int *res_valid;                              /* [ord] resident rows [0,res_valid) are valid */
    kvs_sched_t sched;
    int pass_active, pass_n, last_ord;
    float *wstate; size_t wstate_cap;            /* FA3 chained state */
    int poison;
    unsigned long long st_waves, st_h2d_bytes, st_d2h_bytes, st_refill_pages;
    double ms_stage, ms_bounce_wait, ms_main_wait, ms_drain;   /* PICOLM_KV_STREAM_STATS timing */
    unsigned long long bytes_staged;
#define KVS_TM 2048
    /* PICOLM_KV_STREAM_STATS: every 5th wave is timed on the GPU: tm_s* = how long the compute stream stalled waiting for the
     * wave's copy (READY), tm_d* = how long the DMA of the wave itself took (excluding its wait for the ring slot) */
    gpuEvent_t tm_sa[KVS_TM], tm_sb[KVS_TM], tm_da[KVS_TM], tm_db[KVS_TM]; size_t tm_bytes[KVS_TM]; int tm_n; int tm_of_wave[KVS_EVR];
    gpuEvent_t pass_ea, pass_eb; int pass_ev_valid; int prof_every;   /* GPU span first->last attention layer of a pass (stats) */
    double ms_host_layer, ms_gpu_span, snap_host_layer, snap_gpu_span; unsigned long long n_gpu_span, snap_n_gpu_span;
    int stats; unsigned long long passes, snap_waves, snap_h2d, snap_staged;         /* PICOLM_KV_STREAM_STATS: periodic rate lines */
    double last_ms, snap_stage, snap_bounce, snap_main, snap_drain;
} kvs_state_t;
static kvs_state_t g_kvs[PICOLM_GPU_MAX_DEVICES];
static inline int kvs_active(int device) { return device >= 0 && device < PICOLM_GPU_MAX_DEVICES && g_kvs[device].on; }
static void kvs_free(int device);
static void kvs_invalidate_from(int device, int ord /* -1 = all */, int pos);
static void kvs_drain_d2h(int device);       /* pinned: sync the write-back stream; pageable: wait until the copy threads are idle */
static int kvs_store(gpu_device_ctx_t *ctx, int is_k, int ord, int pos, int cnt, const float *src,
                     int kv_dim, int kv_type, size_t row_bytes, int device, int src_stride);
static int kvs_host_rows_changed(int device, int ord, int is_k, int start_pos, int n_positions, const void *host_rows);
#endif
