/* backend_kv_stream.h - GPU KV streaming: sizing, span decomposition and the copy/compute fence schedule.
 *
 * PURE C, no GPU calls. Everything here is integer logic so that it can be proven on a CPU
 * (tests/test_kv_stream.c) instead of being debugged on a GPU. The backend (CUDA/HIP) only EXECUTES the ops
 * this header emits.
 *
 * Model (per attention ordinal, keys [0, n)):
 *
 *     |<-- resident prefix [0,R) -->|<---- cold, streamed in waves ---->|<-- tail (last T_pages pages) -->|
 *      permanent in VRAM             host mirror -> ring slot (H2D)       circular page buffer in VRAM
 *
 *  - Host mirror (s->key_cache/val_cache, same [ord][max_seq][row] layout as today) is authoritative:
 *    every KV row is written through to it (D2H) after it is stored on the device.
 *  - A WAVE is a run of up to W_pages pages of ONE layer, uploaded into ring slot (k % S). The ring is shared
 *    by all attention layers. Waves are consumed in order; attention over a wave is one kernel launch whose
 *    partial result is merged (decode: split-K merge; FA3 prefill: chained (O,m,l) state).
 *  - Positions >= R are written into the tail (page p lives in tail slot p % T_pages), positions < R are
 *    written straight into the resident prefix.
 *
 * Fences (host enqueue order matters: an event must be RECORDED before another stream WAITS on it):
 *    COPY(k)   waits  FREE(k-S)   = kernel of wave k-S finished reading the slot   (copy stream waits compute)
 *    KERNEL(k) waits  READY(k)    = copy of wave k finished                         (compute waits copy stream)
 *    TAIL_FENCE(slot) before the store that starts a new page in a tail slot: the previous occupant's D2H
 *    write-back must have finished reading it.
 */
#ifndef PICOLM_BACKEND_KV_STREAM_H
#define PICOLM_BACKEND_KV_STREAM_H

#include <stddef.h>

#define KVS_PAGE 256            /* tokens per page; multiple of every attention tile (BN 32/64) */
#define KVS_MAX_SPANS 4096

typedef struct {
    int    streaming;           /* 0: everything fits, R == max_seq, no ring / tail */
    int    n_ord;               /* attention layers on this device */
    size_t row_k, row_v;        /* bytes per (position, layer) for K and V */
    int    max_seq;
    int    R;                   /* resident prefix, tokens (multiple of KVS_PAGE, <= max_seq rounded up) */
    int    T_pages;             /* tail pages (circular) */
    int    W_pages;             /* pages per wave */
    int    S;                   /* ring slots */
    size_t bytes_resident, bytes_ring, bytes_tail;
} kvs_plan_t;

/* Choose R/T/W/S for a device KV budget. ubatch = largest prefill chunk (tail must hold it plus a page).
 * Returns 1 on success. If the whole KV fits the budget, streaming=0 and R=max_seq. */
static int kvs_plan_make(kvs_plan_t *p, size_t budget, int n_ord, size_t row_k, size_t row_v,
                         int max_seq, int ubatch, int S, int W_tokens)
{
    size_t per_tok = (row_k + row_v) * (size_t)n_ord, b1 = row_k + row_v;
    int maxp = (max_seq + KVS_PAGE - 1) / KVS_PAGE;
    p->n_ord = n_ord; p->row_k = row_k; p->row_v = row_v; p->max_seq = max_seq;
    p->S = S < 2 ? 2 : S;
    p->W_pages = (W_tokens + KVS_PAGE - 1) / KVS_PAGE; if (p->W_pages < 1) p->W_pages = 1;
    p->T_pages = (ubatch + KVS_PAGE - 1) / KVS_PAGE + 1; if (p->T_pages < 2) p->T_pages = 2;
    if (per_tok * (size_t)maxp * KVS_PAGE <= budget) {            /* all resident */
        p->streaming = 0; p->R = maxp * KVS_PAGE; p->T_pages = 0; p->W_pages = 0; p->S = 0;
        p->bytes_resident = per_tok * (size_t)p->R; p->bytes_ring = p->bytes_tail = 0;
        return 1;
    }
    p->streaming = 1;
    p->bytes_tail = per_tok * (size_t)p->T_pages * KVS_PAGE;
    p->bytes_ring = b1 * (size_t)p->S * p->W_pages * KVS_PAGE;
    if (p->bytes_tail + p->bytes_ring >= budget) return 0;
    {
        size_t left = budget - p->bytes_tail - p->bytes_ring;
        size_t rp = left / (per_tok * KVS_PAGE);                   /* resident pages */
        if (rp > (size_t)maxp) rp = (size_t)maxp;
        p->R = (int)rp * KVS_PAGE;
        p->bytes_resident = per_tok * (size_t)p->R;
    }
    return 1;
}

typedef enum { KVS_RES = 0, KVS_WAVE = 1, KVS_TAIL = 2 } kvs_kind;
typedef struct { kvs_kind kind; int t_lo, t_hi; int tail_slot; } kvs_span_t;   /* keys [t_lo,t_hi) */

/* first page held in the tail when the sequence has n keys (n >= 1) */
static int kvs_tail_first_page(const kvs_plan_t *p, int n)
{
    int last = (n - 1) / KVS_PAGE, f = last - p->T_pages + 1, r = p->R / KVS_PAGE;
    return f > r ? f : r;
}

/* Decompose keys [0,n) into spans in ascending order: resident, cold waves, tail (<=2 runs: the circular tail
 * splits where the slot index wraps). Returns the span count (<0 on overflow). */
static int kvs_spans_window(const kvs_plan_t *p, int n, int win_lo, kvs_span_t *out, int cap);
static int kvs_spans(const kvs_plan_t *p, int n, kvs_span_t *out, int cap)
{
    return kvs_spans_window(p, n, 0, out, cap);
}

/* Window-aware decomposition: only keys in [win_lo, n) may be read. win_lo must be exact (callers floor it
 * to a multiple of 64 for FA3 prefill, where FA3 masks keys below the true window start; decode kernels
 * read exactly [t_lo, t_hi), so flooring there would drop keys). Resident/wave/tail spans all start at
 * or above win_lo, so SWA layers never stream cold waves for keys already outside their window. */
static int kvs_spans_window(const kvs_plan_t *p, int n, int win_lo, kvs_span_t *out, int cap)
{
    int c = 0, tf, t0, res_end;
    if (n <= 0) return 0;
    if (!p->streaming) { out[0].kind = KVS_RES; out[0].t_lo = win_lo > 0 ? win_lo : 0; out[0].t_hi = n; out[0].tail_slot = -1; return 1; }
    if (win_lo < 0) win_lo = 0;
    if (win_lo > n) win_lo = n;
    res_end = n < p->R ? n : p->R;
    if (res_end > win_lo) { out[c].kind = KVS_RES; out[c].t_lo = win_lo; out[c].t_hi = res_end; out[c].tail_slot = -1; c++; }
    if (n <= p->R) return c;
    tf = kvs_tail_first_page(p, n);
    t0 = p->R > win_lo ? p->R : win_lo;
    while (t0 < tf * KVS_PAGE) {                                  /* cold waves */
        int t1 = t0 + p->W_pages * KVS_PAGE; if (t1 > tf * KVS_PAGE) t1 = tf * KVS_PAGE;
        if (c >= cap) return -1;
        out[c].kind = KVS_WAVE; out[c].t_lo = t0; out[c].t_hi = t1; out[c].tail_slot = -1; c++; t0 = t1;
    }
    {                                                             /* tail: break where (page % T_pages) wraps */
        int pg = tf, last = (n - 1) / KVS_PAGE;
        if (pg < win_lo / KVS_PAGE) pg = win_lo / KVS_PAGE;      /* window starts mid-tail: page-aligned, kernels mask keys below win_lo */
        while (pg <= last) {
            int slot = pg % p->T_pages, run = p->T_pages - slot, e = pg + run - 1;
            if (e > last) e = last;
            if (c >= cap) return -1;
            out[c].kind = KVS_TAIL; out[c].t_lo = pg * KVS_PAGE;
            out[c].t_hi = (e + 1) * KVS_PAGE < n ? (e + 1) * KVS_PAGE : n;
            out[c].tail_slot = slot; c++; pg = e + 1;
        }
    }
    return c;
}

/* Where does a write of cnt rows at pos go? Splits at region/page-run boundaries (resident | tail run | wrap). */
typedef struct { int is_tail; int pos, cnt; int dev_row; } kvs_run_t;   /* dev_row: row index inside the region */
static int kvs_write_runs(const kvs_plan_t *p, int pos, int cnt, kvs_run_t *out, int cap)
{
    int c = 0;
    if (!p->streaming) { out[0].is_tail = 0; out[0].pos = pos; out[0].cnt = cnt; out[0].dev_row = pos; return 1; }
    while (cnt > 0) {
        kvs_run_t *r;
        if (c >= cap) return -1;
        r = &out[c++];
        r->pos = pos;
        if (pos < p->R) {
            int k = p->R - pos; if (k > cnt) k = cnt;
            r->is_tail = 0; r->cnt = k; r->dev_row = pos;
        } else {
            int pg = pos / KVS_PAGE, slot = pg % p->T_pages;
            int run_end = (pg + (p->T_pages - slot)) * KVS_PAGE;          /* end of this circular run */
            int k = run_end - pos; if (k > cnt) k = cnt;
            r->is_tail = 1; r->cnt = k; r->dev_row = slot * KVS_PAGE + pos % KVS_PAGE;
        }
        pos += r->cnt; cnt -= r->cnt;
    }
    return c;
}

/* Pages that a write [pos,pos+cnt) STARTS (first row of the page is inside the write) and that live in the
 * tail: each needs TAIL_FENCE(slot) before the store, because the slot's previous page may still be read by
 * its D2H write-back. */
static int kvs_tail_entries(const kvs_plan_t *p, int pos, int cnt, int *slots, int cap)
{
    int c = 0, pg, last;
    if (!p->streaming || cnt <= 0) return 0;
    last = (pos + cnt - 1) / KVS_PAGE;
    for (pg = (pos + KVS_PAGE - 1) / KVS_PAGE; pg <= last; pg++)
        if (pg * KVS_PAGE >= p->R && c < cap) slots[c++] = pg % p->T_pages;
    return c;
}

/* ------------------------------------------------------------------ wave schedule (host enqueue order) */
typedef enum { KVS_OP_COPY, KVS_OP_KERNEL } kvs_op_kind;
typedef struct {
    kvs_op_kind kind;
    long wave;                  /* global wave number k (monotonic across layers AND passes) */
    int  slot;                  /* k % S */
    int  ord, t_lo, t_hi;
    long wait_wave_free;        /* COPY: kernel of this wave must have finished (-1: none)  [FREE(k-S)] */
} kvs_op_t;

typedef struct {
    const kvs_plan_t *plan;
    long k_copy, k_kern;        /* next wave to copy / to launch a kernel for */
    long pass_end;              /* one past the last wave of the current layer */
    long layer_start;           /* k_kern at entry of the current layer */
    int  pass_n, first_ord, n_ords;
    int  cur_win_lo;            /* window start for the layer currently being scheduled */
    int  broken_no_free_fence;  /* TEST ONLY: mutation that drops FREE(k-S) so the test can prove it detects it */
} kvs_sched_t;

static void kvs_sched_init(kvs_sched_t *s, const kvs_plan_t *p)
{
    s->plan = p; s->k_copy = s->k_kern = s->pass_end = 0; s->pass_n = 0; s->first_ord = s->n_ords = 0;
    s->cur_win_lo = 0;
    s->broken_no_free_fence = 0;
}

/* waves per layer for keys [0,n) */
static int kvs_cold_waves_window(const kvs_plan_t *p, int n, int win_lo);
static int kvs_cold_waves(const kvs_plan_t *p, int n)
{
    return kvs_cold_waves_window(p, n, 0);
}

/* waves per layer for keys [win_lo,n) (win_lo floored to 64 by kvs_spans_window) */
static int kvs_cold_waves_window(const kvs_plan_t *p, int n, int win_lo)
{
    kvs_span_t sp[KVS_MAX_SPANS]; int c = kvs_spans_window(p, n, win_lo, sp, KVS_MAX_SPANS), i, w = 0;
    for (i = 0; i < c; i++) if (sp[i].kind == KVS_WAVE) w++;
    return w;
}

/* A pass = one decode token or one prefill ubatch. Scheduling is per layer: kvs_sched_begin_pass is called
 * once per attention layer (with that layer's win_lo) before kvs_sched_layer for it, so SWA layers (few/no
 * cold waves) and full-attention layers share the same global wave numbering without a uniform per-layer
 * wave count. k_copy/k_kern are never reset mid-pass except that begin_pass sets k_copy = k_kern, which
 * is a no-op because the previous layer's pump already issued every copy its kernels unblocked. */
static void kvs_sched_begin_pass(kvs_sched_t *s, int first_ord, int n_ords, int n, int win_lo)
{
    s->first_ord = first_ord; s->n_ords = n_ords; s->pass_n = n;
    s->cur_win_lo = win_lo;
    s->k_copy = s->k_kern;                           /* everything before was fully issued */
    s->layer_start = s->k_kern;
    s->pass_end = s->k_kern + (long)kvs_cold_waves_window(s->plan, n, win_lo);
}

static int kvs_wave_info(const kvs_sched_t *s, long k, int *ord, int *t_lo, int *t_hi)
{
    kvs_span_t sp[KVS_MAX_SPANS]; int c, i;
    long idx = k - s->layer_start;
    if (idx < 0 || k >= s->pass_end) return 0;
    *ord = s->first_ord;
    c = kvs_spans_window(s->plan, s->pass_n, s->cur_win_lo, sp, KVS_MAX_SPANS);
    for (i = 0; i < c; i++) if (sp[i].kind == KVS_WAVE) {
        if (idx == 0) { *t_lo = sp[i].t_lo; *t_hi = sp[i].t_hi; return 1; }
        idx--;
    }
    return 0;
}

/* Issue every copy that is allowed now: copy k needs the kernel of wave k-S to have been ENQUEUED already
 * (its FREE event recorded), i.e. k < k_kern + S. Returns the number of ops appended. */
static int kvs_sched_pump(kvs_sched_t *s, kvs_op_t *ops, int cap)
{
    int c = 0;
    const kvs_plan_t *p = s->plan;
    while (s->k_copy < s->pass_end && (s->k_copy < s->k_kern + p->S || s->broken_no_free_fence) && c < cap) {
        kvs_op_t *o = &ops[c++];
        o->kind = KVS_OP_COPY; o->wave = s->k_copy; o->slot = (int)(s->k_copy % p->S);
        kvs_wave_info(s, s->k_copy, &o->ord, &o->t_lo, &o->t_hi);
        o->wait_wave_free = (s->k_copy >= p->S && !s->broken_no_free_fence) ? s->k_copy - p->S : -1;
        s->k_copy++;
    }
    return c;
}

/* Called once per attention layer, in layer order, at the point where the model enqueues that layer's
 * attention. Appends: (copies already due) + one KERNEL per wave of this layer, each followed by the copies it
 * unblocks. After the last wave of layer L the pump has already enqueued the first S waves of layer L+1, so
 * those copies overlap the SSM/FFN layers that the model enqueues next (the hybrid-model overlap). */
static int kvs_sched_layer(kvs_sched_t *s, int ord, int win_lo, kvs_op_t *ops, int cap)
{
    int c = 0, per = kvs_cold_waves_window(s->plan, s->pass_n, win_lo), j;
    s->cur_win_lo = win_lo;
    (void)ord;
    c += kvs_sched_pump(s, ops + c, cap - c);
    for (j = 0; j < per && c < cap; j++) {
        kvs_op_t *o = &ops[c++];
        o->kind = KVS_OP_KERNEL; o->wave = s->k_kern; o->slot = (int)(s->k_kern % s->plan->S); o->wait_wave_free = -1;
        kvs_wave_info(s, s->k_kern, &o->ord, &o->t_lo, &o->t_hi);
        s->k_kern++;
        c += kvs_sched_pump(s, ops + c, cap - c);
    }
    return c;
}

#endif
