/* DSV4.1-Flash recurrent (per-sequence) state checkpointing.
 *
 * Kept in its own translation unit, not in model_deepseek41.c: this code runs
 * on the server's checkpoint/rollback path, and pulling it out means that path
 * does not drag in the whole forward pass and every SIMD kernel it references
 * (which is also what makes tests/test_dsv41_recurrent.c able to link against
 * it on its own).
 *
 * See model_internal.h for what is in the payload and, more importantly, why
 * the compressor rings have to be: they are a genuine recurrence, not a
 * positional cache.
 */
#include "model.h"
#include "model_internal.h"
#include <stdio.h>
#include <string.h>

/* ================================================================
 * DSV4.1 recurrent state checkpointing (see model_internal.h for why the
 * compressor rings and the Engram ring must be in the payload).
 * ================================================================ */

/* Floats in the raw sliding-window key ring: [n_layers][n_swa][head_dim]. */
size_t dsv41_raw_floats(const model_config_t *c)
{
    return (size_t)c->n_layers * (size_t)c->dsv41_n_swa * (size_t)c->head_dim;
}

/* Fixed payload, in bytes. Position-independent by construction: the rings are
 * sized by the model geometry, not by how far the sequence has got, and the
 * compressed stores are excluded on purpose (every row that can be observed
 * after a rewind is recomputed from the restored ring before it is read). */
/* ================================================================
 * Compressed-KV geometry. These four are pure functions of the config and are
 * the single source of truth for how the persistent caches are carved; the
 * forward pass (model_deepseek41.c) and allocate_run_state() both use them, so
 * the carve and the walk cannot drift apart.
 * ================================================================ */

/* Row stride of the compressed store that layer il reads: head_dim, plus
 * indexer_head_dim when that layer also owns an indexer (the index K is packed
 * into the same row, as in deepseek41.cpp: [comp | ik] -> cpy_k). */
int dsv41_comp_row_wide(const model_config_t *c, int il)
{
    int w = c->head_dim;
    if (c->dsv41_topk_src[il] == il) w += c->dsv41_idx_dim;
    return w;
}

/* Rows a layer's compressed store must hold for a given context length. */
int dsv41_comp_cap(const model_config_t *c, int il)
{
    const int ratio = c->dsv41_compress_ratios[il];
    if (ratio <= 0) return 0;
    int ctx = c->max_seq_len > 0 ? c->max_seq_len : 4096;
    return ctx / ratio + 2;
}

/* Total floats for the two compressed stores. CSA and HCA are separate
 * buffers (different ratios => different capacities), and a layer only owns
 * storage if it is its own kv source. */
size_t dsv41_comp_floats(const model_config_t *c)
{
    size_t total = 0;
    for (int il = 0; il < c->n_layers; il++) {
        if (c->dsv41_kv_src[il] != il) continue;
        const int cap = dsv41_comp_cap(c, il);
        if (!cap) continue;
        total += (size_t)cap * dsv41_comp_row_wide(c, il);
    }
    return total;
}

/* Compressor rings: one per kv-owning layer, `ratio` rows of width floats,
 * two planes (kv and score). */
size_t dsv41_state_floats(const model_config_t *c)
{
    size_t total = 0;
    for (int il = 0; il < c->n_layers; il++) {
        if (c->dsv41_kv_src[il] != il) continue;
        const int ratio = c->dsv41_compress_ratios[il];
        if (ratio <= 0) continue;
        const int coff  = (ratio == 4) ? 2 : 1;       /* V4 CSA = 4, V4.1 CSA = 2 */
        const int width = coff * c->head_dim;
        const int rows  = (ratio == 4) ? 2 * ratio : ratio;
        total += (size_t)2 * rows * width;            /* kv + score rings */
    }
    return total;
}

size_t dsv41_recurrent_size(const model_t *m)
{
    const model_config_t *c = &m->config;
    if (!c->is_deepseek41) return 0;
    /* raw key ring, both compressor ring planes, then the Engram token ring */
    return dsv41_raw_floats(c) * sizeof(float)
         + dsv41_state_floats(c) * sizeof(float)
         + (size_t)DSV41_HIST_LEN * sizeof(int);
}

size_t dsv41_recurrent_save(const model_t *m, uint8_t *buf, size_t buf_size)
{
    const model_config_t *c = &m->config;
    const run_state_t *s = &m->state;
    if (!c->is_deepseek41) return 0;

    const size_t need = dsv41_recurrent_size(m);
    if (buf_size < need) {
        fprintf(stderr, "dsv41 recurrent save: buffer too small (%lu < %lu)\n",
                (unsigned long)buf_size, (unsigned long)need);
        return 0;
    }
    /* A hidden model has no caches to snapshot; report 0 rather than write
     * uninitialised bytes, so the caller treats it as "nothing to restore". */
    if (!s->dsv41_kv_raw || !s->dsv41_comp_state_kv ||
        !s->dsv41_comp_state_score || !s->dsv41_hist) {
        fprintf(stderr, "dsv41 recurrent save: state not allocated\n");
        return 0;
    }

    size_t off = 0;
    const size_t raw_bytes = dsv41_raw_floats(c) * sizeof(float);
    memcpy(buf + off, s->dsv41_kv_raw, raw_bytes);
    off += raw_bytes;
    const size_t st_bytes = dsv41_state_floats(c) / 2 * sizeof(float);
    memcpy(buf + off, s->dsv41_comp_state_kv, st_bytes);
    off += st_bytes;
    memcpy(buf + off, s->dsv41_comp_state_score, st_bytes);
    off += st_bytes;
    memcpy(buf + off, s->dsv41_hist, (size_t)DSV41_HIST_LEN * sizeof(int));
    off += (size_t)DSV41_HIST_LEN * sizeof(int);

    return off;
}

size_t dsv41_recurrent_restore(model_t *m, const uint8_t *buf, size_t buf_size)
{
    const model_config_t *c = &m->config;
    run_state_t *s = &m->state;
    if (!c->is_deepseek41) return 0;

    const size_t need = dsv41_recurrent_size(m);
    if (buf_size < need) {
        fprintf(stderr, "dsv41 recurrent restore: buffer too small (%lu < %lu)\n",
                (unsigned long)buf_size, (unsigned long)need);
        return 0;
    }
    if (!s->dsv41_kv_raw || !s->dsv41_comp_state_kv ||
        !s->dsv41_comp_state_score || !s->dsv41_hist) {
        fprintf(stderr, "dsv41 recurrent restore: state not allocated\n");
        return 0;
    }

    size_t off = 0;
    const size_t raw_bytes = dsv41_raw_floats(c) * sizeof(float);
    memcpy(s->dsv41_kv_raw, buf + off, raw_bytes);
    off += raw_bytes;
    const size_t st_bytes = dsv41_state_floats(c) / 2 * sizeof(float);
    memcpy(s->dsv41_comp_state_kv, buf + off, st_bytes);
    off += st_bytes;
    memcpy(s->dsv41_comp_state_score, buf + off, st_bytes);
    off += st_bytes;
    memcpy(s->dsv41_hist, buf + off, (size_t)DSV41_HIST_LEN * sizeof(int));
    off += (size_t)DSV41_HIST_LEN * sizeof(int);

    return off;
}

/* Zero the rings: equivalent to a snapshot taken at position 0, without
 * allocating one. Also the only correct thing to do on a full reset -- leaving
 * the rings populated while the KV cache is cleared would let the first block
 * of the new sequence pool against bytes from the old one. */
void dsv41_recurrent_reset(model_t *m)
{
    const model_config_t *c = &m->config;
    run_state_t *s = &m->state;
    if (!c->is_deepseek41) return;

    const size_t raw_bytes = dsv41_raw_floats(c) * sizeof(float);
    if (s->dsv41_kv_raw && raw_bytes)
        memset(s->dsv41_kv_raw, 0, raw_bytes);
    const size_t st_bytes = dsv41_state_floats(c) / 2 * sizeof(float);
    if (s->dsv41_comp_state_kv && st_bytes)
        memset(s->dsv41_comp_state_kv, 0, st_bytes);
    if (s->dsv41_comp_state_score && st_bytes)
        memset(s->dsv41_comp_state_score, 0, st_bytes);
    if (s->dsv41_hist)
        memset(s->dsv41_hist, 0, (size_t)DSV41_HIST_LEN * sizeof(int));
}

