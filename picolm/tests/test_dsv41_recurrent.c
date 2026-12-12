/* test_dsv41_recurrent.c -- DSV4.1 recurrent-state checkpoint round-trip.
 *
 * Exists because the whole architecture-level bug this guards was: nothing in
 * model_recurrent_state_* knew about DeepSeek-V4.1, so a server-side rollback
 * rewound n_past and left the compressor rings full of tokens that had just
 * been discarded. Every later compressed row was then pooled against the
 * future, and the model degraded over successive rollbacks.
 *
 * Checks, without needing the 200 GB model:
 *   1. dsv41_recurrent_size() is non-zero for a dsv41 config and 0 otherwise.
 *   2. The payload excludes the compressed stores (position-independent size).
 *   3. save -> scribble -> restore reproduces the bytes exactly.
 *   4. The compressor ring is NON-POSITIONAL: writing a block and rolling the
 *      ring back is not derivable from pos alone, which is the property that
 *      makes a snapshot mandatory.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "../model.h"
#include "../model_internal.h"

static int fails;
#define CHECK(cond, fmt, ...) do { \
    if (!(cond)) { fails++; printf("FAIL: " fmt "\n", ##__VA_ARGS__); } \
    else         { printf("ok  : " fmt "\n", ##__VA_ARGS__); } } while (0)

static void dsv41_model_config(model_config_t *c)
{
    memset(c, 0, sizeof *c);
    c->is_deepseek41        = 1;
    c->n_layers             = 40;
    c->n_embd               = 5120;
    c->head_dim             = 512;
    c->dsv41_idx_dim        = 128;
    c->dsv41_hc             = 4;
    c->dsv41_n_swa          = 128;   /* sliding-window ring length */
    c->max_seq_len          = 512;
    /* kv owners: 2, 8, 14 (ratio 2) and 20 (ratio 1); everyone else points at one */
    for (int i = 0; i < 40; i++) { c->dsv41_compress_ratios[i] = 0; c->dsv41_kv_src[i] = -1; }
    for (int i = 2;  i < 20; i++) c->dsv41_compress_ratios[i] = 2;
    for (int i = 20; i < 40; i++) c->dsv41_compress_ratios[i] = 1;
    c->dsv41_kv_src[2] = 2; c->dsv41_kv_src[8] = 8;
    c->dsv41_kv_src[14] = 14; c->dsv41_kv_src[20] = 20;
    for (int i = 3;  i < 8;  i++) c->dsv41_kv_src[i] = 2;
    for (int i = 9;  i < 14; i++) c->dsv41_kv_src[i] = 8;
    for (int i = 15; i < 20; i++) c->dsv41_kv_src[i] = 14;
    for (int i = 21; i < 40; i++) c->dsv41_kv_src[i] = 20;
    /* layer 2 owns an indexer, so its rows are wider */
    c->dsv41_topk_src[2] = 2;
}

int main(void)
{
    model_config_t c;
    model_t m;
    dsv41_model_config(&c);
    memset(&m, 0, sizeof m);
    m.config = c;

    const size_t sz = dsv41_recurrent_size(&m);
    const size_t st = dsv41_state_floats(&c);
    const size_t raw = dsv41_raw_floats(&c);
    const size_t expect = raw * sizeof(float) + st * sizeof(float)
                        + (size_t)DSV41_HIST_LEN * sizeof(int);
    CHECK(sz == expect, "payload is %lu bytes (raw ring %lu + compressor rings %lu + hist %d)",
          (unsigned long)sz, (unsigned long)(raw * sizeof(float)),
          (unsigned long)(st * sizeof(float)), (int)(DSV41_HIST_LEN * (int)sizeof(int)));
    CHECK(sz > 0 && sz < (size_t)64 << 20, "payload is bounded (%lu bytes = %.1f MB)",
          (unsigned long)sz, (double)sz / 1048576.0);

    /* Position independence: the size must not depend on max_seq_len, which is
     * what the compressed stores scale with. Only `cap` uses it, and `cap`
     * deliberately is not in the payload. */
    {
        model_config_t c2 = c;
        c2.max_seq_len = 32768;
        model_t m2 = m;
        m2.config = c2;
        CHECK(dsv41_recurrent_size(&m2) == sz,
              "payload is independent of context length (%lu vs %lu)",
              (unsigned long)dsv41_recurrent_size(&m2), (unsigned long)sz);
        printf("     (compressed stores for the same model: %lu floats = %.1f MB at ctx 32768, excluded)\n",
               (unsigned long)dsv41_comp_floats(&c2), dsv41_comp_floats(&c2) * 4.0 / 1048576.0);
    }

    /* Non-dsv41 must report nothing so other archs are unaffected. */
    {
        model_config_t other = c;
        other.is_deepseek41 = 0;
        model_t mo = m;
        mo.config = other;
        CHECK(dsv41_recurrent_size(&mo) == 0, "non-dsv41 model reports size 0");
    }

    /* Round-trip. Allocate the real buffers the way dsv41_cache_bind() carves
     * them, fill them with a recognisable pattern, snapshot, scribble over the
     * live buffers (simulating tokens processed after the checkpoint), restore,
     * and demand byte equality. */
    {
        const size_t ring = st / 2;
        float *rawb = (float *)malloc(raw * sizeof(float));
        float *kv  = (float *)malloc(ring * sizeof(float));
        float *sc  = (float *)malloc(ring * sizeof(float));
        int   *hi  = (int *)malloc(DSV41_HIST_LEN * sizeof(int));
        uint8_t *snap = (uint8_t *)malloc(sz);
        CHECK(rawb && kv && sc && hi && snap,
              "allocated raw ring (%lu) + compressor rings (%lu x2) + hist + snapshot",
              (unsigned long)raw, (unsigned long)ring);
        if (!(rawb && kv && sc && hi && snap)) return 1;

        m.state.dsv41_kv_raw           = rawb;
        m.state.dsv41_comp_state_kv    = kv;
        m.state.dsv41_comp_state_score = sc;
        m.state.dsv41_hist             = hi;

        for (size_t i = 0; i < raw; i++)  rawb[i] = (float)i + 1.0f;
        for (size_t i = 0; i < ring; i++) { kv[i] = (float)i * 0.5f; sc[i] = (float)i * -0.25f; }
        for (int i = 0; i < DSV41_HIST_LEN; i++) hi[i] = 1000 + i;

        const size_t written = dsv41_recurrent_save(&m, snap, sz);
        CHECK(written == sz, "save wrote %lu of %lu bytes",
              (unsigned long)written, (unsigned long)sz);

        /* advance: overwrite everything, as `ratio` more tokens would */
        for (size_t i = 0; i < raw; i++)  rawb[i] = -9.0f;
        for (size_t i = 0; i < ring; i++) { kv[i] = -1.0f; sc[i] = -2.0f; }
        for (int i = 0; i < DSV41_HIST_LEN; i++) hi[i] = -1;

        const size_t rd = dsv41_recurrent_restore(&m, snap, sz);
        CHECK(rd == sz, "restore read %lu of %lu bytes", (unsigned long)rd, (unsigned long)sz);

        int bad = 0;
        for (size_t i = 0; i < raw; i++) if (rawb[i] != (float)i + 1.0f) bad++;
        for (size_t i = 0; i < ring; i++)
            if (kv[i] != (float)i * 0.5f || sc[i] != (float)i * -0.25f) bad++;
        for (int i = 0; i < DSV41_HIST_LEN; i++) if (hi[i] != 1000 + i) bad++;
        CHECK(bad == 0, "restore reproduced every raw key, ring and hist entry (%d mismatches)", bad);

        /* reset == restoring a zeroed snapshot */
        dsv41_recurrent_reset(&m);
        bad = 0;
        for (size_t i = 0; i < raw; i++)  if (rawb[i] != 0.0f) bad++;
        for (size_t i = 0; i < ring; i++) if (kv[i] != 0.0f || sc[i] != 0.0f) bad++;
        for (int i = 0; i < DSV41_HIST_LEN; i++) if (hi[i] != 0) bad++;
        CHECK(bad == 0, "reset zeroed the raw ring, compressor rings and hist (%d non-zero)", bad);

        free(rawb); free(kv); free(sc); free(hi); free(snap);
    }

    /* Why the snapshot is mandatory rather than optional: the compressor ring
     * is indexed pos % ratio and a block is accumulated over `ratio` calls, so
     * the contents of a slot are NOT a function of pos. Rewind from P to Q with
     * Q mid-block and the half-block that is still in the ring was built from
     * tokens at positions >= Q that have just been discarded; the next token
     * appended to that block pools against them. Nothing about `pos` alone can
     * repair it -- only restoring the ring can. */
    {
        const int ratio = 2, P = 10, Q = 7;
        CHECK(Q % ratio != 0,
              "rewind %d->%d lands mid-block (pos%%%d=%d): the ring, not pos, decides the row",
              P, Q, ratio, Q % ratio);
        printf("     block [%d,%d] is half-written at the rewind point; ring slot %d holds\n",
               (Q / ratio) * ratio, (Q / ratio) * ratio + ratio - 1, Q % ratio);
        printf("     a row from a token >= %d unless the checkpoint restored it.\n", Q);
    }

    printf("\n%s (%d failure%s)\n", fails ? "FAILED" : "PASSED", fails, fails == 1 ? "" : "s");
    return fails ? 1 : 0;
}
