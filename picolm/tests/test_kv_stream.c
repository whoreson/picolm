/* test_kv_stream: randomized proof of backend_kv_stream.h (sizing, span decomposition, write placement and the
 * copy/compute fence schedule) - the exact logic the GPU backend will execute.
 *
 *   cc -std=c99 -O2 -Wall -I. tests/test_kv_stream.c -o test_kv_stream && ./test_kv_stream
 *   ./test_kv_stream --mutate   drops the FREE(k-S) fence from the schedule; the async simulation MUST fail,
 *                               proving the test can see a ring-slot overwrite race.
 *
 * 1. plan:   budget respected, page alignment, tail large enough for a prefill ubatch.
 * 2. spans:  union of spans is exactly [0,n), ascending, waves <= W, tail <= T pages and its slot mapping is
 *            collision-free, tail spans <= 2.
 * 3. writes: kvs_write_runs covers [pos,pos+cnt) exactly, never straddles the circular wrap, and every row that
 *            attention will read afterwards is reachable (page still in tail / resident); new tail pages are
 *            reported by kvs_tail_entries.
 * 4. async:  the op list is executed on a two-stream timeline (compute / copy) with RANDOM durations and exact
 *            event semantics (a wait on an event that was not yet recorded in host order is an error). Each
 *            kernel must find its own wave's data in its slot: no copy into that slot may overlap the kernel,
 *            and no copy may start before the kernel of wave k-S has finished. */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "backend_kv_stream.h"

static unsigned long long rs = 88172645463325252ULL;
static unsigned rnd(void) { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (unsigned)(rs >> 11); }
static int rr(int lo, int hi) { return lo + (int)(rnd() % (unsigned)(hi - lo + 1)); }
static double rd(double lo, double hi) { return lo + (hi - lo) * ((rnd() & 0xFFFFF) / 1048575.0); }

static int fails;
#define CHECK(c, ...) do { if (!(c)) { if (fails < 12) { printf("FAIL %s:%d: ", __FILE__, __LINE__); printf(__VA_ARGS__); printf("\n"); } fails++; } } while (0)

static void make_plan(kvs_plan_t *p, int *ubatch_out)
{
    int ubatch = (int[]){64, 256, 512, 1024}[rr(0, 3)];
    int n_ord = rr(1, 16), max_seq = rr(2000, 300000);
    size_t rk = (size_t)(rr(1, 8)) * 128, rv = (size_t)(rr(1, 8)) * 64;
    int S = rr(2, 4), W = (int[]){256, 1024, 2048, 8192, 16384}[rr(0, 4)];
    size_t per_tok = (rk + rv) * (size_t)n_ord;
    size_t full = per_tok * (size_t)max_seq;
    size_t budget = (size_t)(rd(0.02, 1.3) * (double)full);
    if (budget < per_tok * 4096) budget = per_tok * 4096;
    if (!kvs_plan_make(p, budget, n_ord, rk, rv, max_seq, ubatch, S, W)) { p->max_seq = -1; }
    else {
        size_t tot = p->bytes_resident + p->bytes_ring + p->bytes_tail;
        CHECK(tot <= budget, "plan over budget %zu > %zu", tot, budget);
        CHECK(p->R % KVS_PAGE == 0, "R not page aligned");
        if (p->streaming) {
            CHECK(p->T_pages * KVS_PAGE >= ubatch + KVS_PAGE, "tail too small for ubatch");
            CHECK(p->R < ((max_seq + KVS_PAGE - 1) / KVS_PAGE) * KVS_PAGE, "streaming plan with full residency");
        } else CHECK(p->R >= max_seq, "resident plan shorter than max_seq");
    }
    *ubatch_out = ubatch;
}

static void test_spans(const kvs_plan_t *p)
{
    static kvs_span_t sp[KVS_MAX_SPANS];
    int it;
    for (it = 0; it < 12; it++) {
        int n = rr(1, p->max_seq), c, i, t = 0, tail_spans = 0, tail_tok = 0;
        unsigned char *slot_used = 0;
        c = kvs_spans(p, n, sp, KVS_MAX_SPANS);
        if (c < 0) continue;                                    /* absurd wave count for this random plan */
        for (i = 0; i < c; i++) {
            CHECK(sp[i].t_lo == t, "gap/overlap: span %d starts %d expected %d", i, sp[i].t_lo, t);
            CHECK(sp[i].t_hi > sp[i].t_lo && sp[i].t_hi <= n, "bad span end");
            if (sp[i].kind != KVS_RES) CHECK(sp[i].t_lo % KVS_PAGE == 0, "span start not page aligned");
            if (sp[i].kind == KVS_WAVE) CHECK(sp[i].t_hi - sp[i].t_lo <= p->W_pages * KVS_PAGE, "wave too large");
            if (sp[i].kind == KVS_WAVE) CHECK(sp[i].t_lo >= p->R, "wave inside resident prefix");
            if (sp[i].kind == KVS_TAIL) { tail_spans++; tail_tok += sp[i].t_hi - sp[i].t_lo; CHECK(i == c - 1 || sp[i + 1].kind == KVS_TAIL, "tail not last"); }
            t = sp[i].t_hi;
        }
        CHECK(t == n, "spans end at %d, n=%d", t, n);
        CHECK(tail_spans <= 2, "tail spans %d", tail_spans);
        CHECK(tail_tok <= p->T_pages * KVS_PAGE, "tail tokens %d > T", tail_tok);
        if (p->streaming && n > p->R) {                          /* slot mapping collision-free */
            slot_used = (unsigned char *)calloc((size_t)p->T_pages, 1);
            for (i = 0; i < c; i++) if (sp[i].kind == KVS_TAIL) {
                int pg;
                for (pg = sp[i].t_lo / KVS_PAGE; pg * KVS_PAGE < sp[i].t_hi; pg++) {
                    int s = pg % p->T_pages;
                    CHECK(!slot_used[s], "tail slot %d used twice", s); slot_used[s] = 1;
                }
            }
            free(slot_used);
        }
    }
}

/* SWA: spans cover [win_lo,n) only, no wave below win_lo, and cold_waves_window agrees with spans */
static void test_spans_window(const kvs_plan_t *p)
{
    static kvs_span_t sp[KVS_MAX_SPANS];
    int it;
    if (!p->streaming) return;
    for (it = 0; it < 12; it++) {
        int n = rr(1, p->max_seq), W = (int[]){512, 1024, 2048, 4096}[rr(0, 3)];
        int win_lo = n > W ? n - W : 0, c, i, t = -1, waves = 0;
        c = kvs_spans_window(p, n, win_lo, sp, KVS_MAX_SPANS);
        CHECK(c > 0, "window spans empty n=%d win_lo=%d", n, win_lo);
        for (i = 0; i < c; i++) {
            CHECK(sp[i].t_lo >= win_lo - KVS_PAGE, "span starts below window: %d win_lo=%d", sp[i].t_lo, win_lo);
            CHECK(sp[i].t_lo < sp[i].t_hi && sp[i].t_hi <= n, "bad window span");
            if (sp[i].kind == KVS_WAVE) { waves++; CHECK(sp[i].t_lo >= win_lo - KVS_PAGE, "wave below window"); }
            if (i > 0) CHECK(sp[i].t_lo >= sp[i - 1].t_hi, "spans overlap");
            t = sp[i].t_hi;
        }
        CHECK(t == n, "window spans end %d != n %d", t, n);
        CHECK(waves == kvs_cold_waves_window(p, n, win_lo), "cold_waves_window mismatch");
    }
}

static void test_writes(const kvs_plan_t *p, int ubatch)
{
    kvs_run_t runs[16]; int slots[64], it;
    for (it = 0; it < 60; it++) {
        int cnt = rr(1, ubatch), pos = rr(0, p->max_seq > cnt ? p->max_seq - cnt : 0), c, i, covered = pos, ne, pg, n_after = pos + cnt;
        if (pos + cnt > p->max_seq) continue;
        c = kvs_write_runs(p, pos, cnt, runs, 16);
        CHECK(c > 0, "write_runs overflow");
        for (i = 0; i < c; i++) {
            CHECK(runs[i].pos == covered, "write run gap");
            covered += runs[i].cnt;
            if (p->streaming && runs[i].is_tail) {
                CHECK(runs[i].pos >= p->R, "tail run below R");
                CHECK(runs[i].dev_row >= 0 && runs[i].dev_row + runs[i].cnt <= p->T_pages * KVS_PAGE, "tail run exceeds buffer / wraps");
            }
            if (p->streaming && !runs[i].is_tail) CHECK(runs[i].pos + runs[i].cnt <= p->R, "resident run beyond R");
        }
        CHECK(covered == pos + cnt, "write runs cover %d..%d expected end %d", pos, covered, pos + cnt);
        if (p->streaming) {                                      /* everything just written must be readable next */
            int first_tail = kvs_tail_first_page(p, n_after);
            for (pg = (pos < p->R ? p->R : pos) / KVS_PAGE; pg * KVS_PAGE < n_after; pg++)
                CHECK(pg >= first_tail, "written page %d already evicted from tail (first %d)", pg, first_tail);
            ne = kvs_tail_entries(p, pos, cnt, slots, 64);
            {   /* entered pages = pages >= R whose first row lies in [pos,pos+cnt) */
                int want = 0;
                for (pg = (pos + KVS_PAGE - 1) / KVS_PAGE; pg <= (pos + cnt - 1) / KVS_PAGE; pg++) if (pg * KVS_PAGE >= p->R) want++;
                CHECK(ne == want, "tail_entries %d != %d", ne, want);
            }
        }
    }
}

/* ---- two-stream asynchronous simulation ---- */
#define MAXW 200000
static double kst[MAXW], ken[MAXW], cst[MAXW], cen[MAXW];       /* per wave: kernel start/end, copy start/end */
static unsigned char kseen[MAXW], cseen[MAXW];
static int c_ord[MAXW], c_lo[MAXW], c_hi[MAXW], k_ord[MAXW], k_lo[MAXW], k_hi[MAXW];

static int run_async(kvs_plan_t *p, int broken, int *violations)
{
    static kvs_op_t ops[4096];
    kvs_sched_t sc; int pass, npass = rr(2, 4);
    double tc = 0, tcopy = 0;
    long total = 0;
    int n_attn = p->n_ord, L, bw = 1, any_wave = 0;
    kvs_sched_init(&sc, p);
    sc.broken_no_free_fence = broken;
    memset(kseen, 0, sizeof kseen); memset(cseen, 0, sizeof cseen);
    {   /* worst case wave count over all passes must fit the tables */
        int n_hi = p->max_seq;
        if ((long)kvs_cold_waves(p, n_hi) * n_attn * 4 > MAXW - 8) return -1;
    }
    {
        int n = rr(p->R + KVS_PAGE, p->max_seq > p->R + 4 * KVS_PAGE ? p->max_seq : p->R + 4 * KVS_PAGE);
        if (n > p->max_seq) n = p->max_seq;
        for (pass = 0; pass < npass; pass++) {
            int layer, nn = n + pass * rr(1, 600);
            if (nn > p->max_seq) nn = p->max_seq;
            for (layer = 0; layer < n_attn; layer++) {
                /* alternate full-history and SWA windows (2048) to exercise per-layer win_lo */
                int win_lo = (layer % 2 == 0 && nn > 2048) ? nn - 2048 : 0;
                kvs_sched_begin_pass(&sc, layer, 1, nn, win_lo);
                int c = kvs_sched_layer(&sc, layer, win_lo, ops, 4096), i;
                tc += rd(0.0, 3.0);                                  /* SSM / FFN layers between attention layers */
                for (i = 0; i < c; i++) {
                    kvs_op_t *o = &ops[i];
                    long k = o->wave;
                    if (o->kind == KVS_OP_COPY) {
                        double s = tcopy;
                        if (o->wait_wave_free >= 0) {
                            if (!kseen[o->wait_wave_free]) { (*violations)++; CHECK(0, "COPY %ld waits on FREE(%ld) not yet recorded", k, o->wait_wave_free); }
                            else if (ken[o->wait_wave_free] > s) s = ken[o->wait_wave_free];
                        }
                        cst[k] = s; cen[k] = s + rd(0.2, 4.0) * (double)(o->t_hi - o->t_lo) / 4096.0 + rd(0.0, 0.3);
                        tcopy = cen[k]; cseen[k] = 1; c_ord[k] = o->ord; c_lo[k] = o->t_lo; c_hi[k] = o->t_hi;
                        any_wave = 1;
                    } else {
                        double s = tc;
                        if (!cseen[k]) { (*violations)++; CHECK(0, "KERNEL %ld enqueued before its COPY", k); }
                        else if (cen[k] > s) s = cen[k];
                        kst[k] = s; ken[k] = s + rd(0.05, 1.5); tc = ken[k]; kseen[k] = 1;
                        k_ord[k] = o->ord; k_lo[k] = o->t_lo; k_hi[k] = o->t_hi;
                        if (cseen[k] && (c_ord[k] != o->ord || c_lo[k] != o->t_lo || c_hi[k] != o->t_hi)) { (*violations)++; CHECK(0, "kernel %ld reads different data than copied", k); }
                    }
                }
            }
            total = sc.k_kern;
            (void)L; (void)bw;
        }
    }
    {   /* slot integrity: no OTHER copy into the slot may overlap a kernel's read interval */
        long k, j;
        for (k = 0; k < total; k++) {
            if (!kseen[k]) continue;
            for (j = k % p->S; j < sc.k_copy; j += p->S) {
                if (j == k || !cseen[j]) continue;
                if (cst[j] < ken[k] && cen[j] > kst[k] && j > k) {
                    (*violations)++; CHECK(0, "copy %ld overwrote slot while kernel %ld was reading it (copy [%.2f,%.2f] kernel [%.2f,%.2f])", j, k, cst[j], cen[j], kst[k], ken[k]);
                    return 0;
                }
            }
        }
    }
    return any_wave;
}

int main(int argc, char **argv)
{
    int mutate = argc > 1 && !strcmp(argv[1], "--mutate"), trial, async_runs = 0, async_with_waves = 0, async_bad = 0;
    for (trial = 0; trial < (mutate ? 400 : 1500); trial++) {
        kvs_plan_t p; int ubatch, viol = 0, r;
        make_plan(&p, &ubatch);
        if (p.max_seq < 0) continue;
        if (!mutate) { test_spans(&p); test_spans_window(&p); test_writes(&p, ubatch); }
        if (p.streaming) {
            r = run_async(&p, mutate, &viol);
            if (r >= 0) { async_runs++; if (r > 0) async_with_waves++; if (viol) async_bad++; }
        }
    }
    if (mutate) {
        printf("mutation (no FREE fence): %d of %d streaming simulations detected a race\n", async_bad, async_runs);
        printf(async_bad ? "mutation DETECTED (expected)\n" : "mutation NOT detected -> test is blind\n");
        return async_bad ? 1 : 0;       /* non-zero on purpose: the broken scheduler must fail */
    }
    printf("plans ok; %d async simulations (%d with cold waves), %d fence/slot violations\n", async_runs, async_with_waves, async_bad);
    printf(fails ? "FAILED (%d)\n" : "all ok\n", fails);
    return fails ? 1 : 0;
}
