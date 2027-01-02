#include "model.h"
#include "tensor.h"
#include "quant.h"

#include <stdio.h>
#include <string.h>
#include <stdlib.h>
/* DJGPP: no alloca.h needed, uses __builtin_alloca */
#if !defined(_WIN32) && !defined(__DJGPP__) && !defined(__FreeBSD__)
#include <alloca.h>
#endif
#include <errno.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <fcntl.h>
/* POSIX type polyfills for MSVC (MinGW/MSYS2 provides these natively) */
#if defined(_MSC_VER)
#ifndef ssize_t
typedef SSIZE_T ssize_t;
#endif
#ifndef off_t
typedef long long off_t;
#endif
#endif
#elif !defined(PICOLM_DOS)
#include <sys/types.h>
#include <sys/mman.h>
#include <fcntl.h>
#include <unistd.h>
#else
#include <fcntl.h>
#include <unistd.h>
#endif

/* ================================================================
 * KV Cache Persistence: save/load KV state to skip prompt prefill
 *
 * File format v2 (legacy): 7 uint32_t header + K/V data (all layers)
 * File format v3: 9 uint32_t header + K/V data (all layers)
 * File format v4 (SSM-aware, buffered I/O):
 *   13 uint32_t header + layer bitmap + K/V (attn only) + SSM state
 * ================================================================ */

/* DeepSeek-V2/V3 MLA: one [LROW] float row per layer and position. */
static size_t ds2_cache_size(const model_config_t *c, int n_pos)
{
    return (size_t)c->n_layers * (size_t)n_pos *
           (size_t)(c->glm5_kv_lora + c->ds2_rope) * sizeof(float);
}

static size_t ds2_cache_copy(const model_t *m, uint8_t *buf, size_t buf_size,
                             int n_pos, int restore)
{
    const model_config_t *c = &m->config;
    const size_t need = ds2_cache_size(c, n_pos);
    if (n_pos < 0 || n_pos > c->max_seq_len || buf_size < need ||
        c->n_layers <= 0 || !m->state.ds2.mla_kv) return 0;
    const size_t layer_bytes = need / (size_t)c->n_layers;
    for (int l = 0; l < c->n_layers; l++) {
        float *rows = m->state.ds2.mla_kv + (size_t)l * m->state.ds2.mla_kv_layer_stride;
        if (restore) memcpy(rows, buf + (size_t)l * layer_bytes, layer_bytes);
        else         memcpy(buf + (size_t)l * layer_bytes, rows, layer_bytes);
    }
    return need;
}

size_t model_latent_cache_size(const model_t *m, int n_pos)
{
    if (m->config.is_deepseek2) return ds2_cache_size(&m->config, n_pos);
    return model_glm5_snapshot_size(m, n_pos);
}

size_t model_latent_cache_save(const model_t *m, uint8_t *buf, size_t buf_size, int n_pos)
{
    if (m->config.is_deepseek2) return ds2_cache_copy(m, buf, buf_size, n_pos, 0);
    return model_glm5_state_save(m, buf, buf_size, n_pos);
}

size_t model_latent_cache_restore(model_t *m, const uint8_t *buf, size_t buf_size, int n_pos)
{
    if (m->config.is_deepseek2)
        return ds2_cache_copy(m, (uint8_t *)buf, buf_size, n_pos, 1);
    return model_glm5_state_restore(m, buf, buf_size, n_pos);
}

/* Flush buffered write to file descriptor. Returns 0 on success, -1 on error. */
static int _kv_errno;   /* errno of the last failure inside kvcache_save */

static int _kv_flush(int fd, uint8_t *buf, size_t *buf_off) {
    if (*buf_off == 0) return 0;
    ssize_t w;
#ifdef _WIN32
    w = (ssize_t)_write(fd, (const char *)buf, (unsigned)*buf_off);
#else
    w = write(fd, buf, *buf_off);
#endif
    if (w != (ssize_t)*buf_off) {
        /* Report WHY. A silent -1 from here is what made "/slots?action=save"
         * return a bare "Failed to save slot" with a 0-byte file on disk and
         * no clue which of open/write/close failed or with what errno. */
        int e = errno;
        _kv_errno = e;
        fprintf(stderr, "kvcache_save: write failed (%zd of %zu bytes, errno=%d: %s)\n",
                w, *buf_off, e, strerror(e));
#ifdef _WIN32
        _close(fd);
#else
        close(fd);
#endif
        return -1;
    }
    *buf_off = 0;
    return 0;
}

/* Ensure at least 'need' bytes available in read buffer. Returns 0 on success.
 * Uses lseek to seek to the correct file offset on refill, since the kernel's
 * file offset may be ahead of what the buffer has consumed. */
static int _kv_ensure(int fd, uint8_t *buf, size_t buf_size,
                      size_t need, size_t *buf_avail, size_t *buf_pos,
                      size_t *file_offset) {
    if (*buf_pos + need <= *buf_avail) return 0;
    /* Seek to where the buffer data started + bytes consumed before this buffer load */
    size_t consume_start = *file_offset;
    size_t consumed_in_buf = *buf_pos;
    size_t next_offset = consume_start + consumed_in_buf;
    #ifdef _WIN32
    if (_lseeki64(fd, (off_t)next_offset, SEEK_SET) < 0) {
#else
    if (lseek(fd, (off_t)next_offset, SEEK_SET) < 0) {
#endif
#ifdef _WIN32
        _close(fd);
#else
        close(fd);
#endif
        return -1;
    }
    ssize_t r;
#ifdef _WIN32
    r = (ssize_t)_read(fd, (char *)buf, (unsigned)buf_size);
#else
    r = read(fd, (void *)buf, buf_size);
#endif
    if (r <= 0) {
#ifdef _WIN32
        _close(fd);
#else
        close(fd);
#endif
        return -1;
    }
    *file_offset = next_offset;
    *buf_avail = (size_t)r;
    *buf_pos = 0;
    if (*buf_avail < need) {
#ifdef _WIN32
        _close(fd);
#else
        close(fd);
#endif
        return -1;
    }
    return 0;
}

/* Close file descriptor (cross-platform wrapper) */
static void _kv_close(int fd) {
#ifdef _WIN32
    _close(fd);
#else
    close(fd);
#endif
}

int kvcache_save_ex(const model_t *m, const char *path, int n_pos, const int *tokens,
                    int *out_errno) {
    _kv_errno = 0;
    const model_config_t *c = &m->config;
    const run_state_t *s = &m->state;

    if (n_pos <= 0 || n_pos > c->max_seq_len) return -1;
    if (c->is_gemma4) {
        /* Its KV rings are private to model_gemma4.c and not serialised: a
         * file written here would reload as an empty attention history. */
        fprintf(stderr, "kvcache_save: not supported for Gemma-4\n");
        return -1;
    }

    /* The host KV mirror is lazy; a save reads it, so it must exist. The cast
     * is deliberate: ensure() only allocates, it does not modify anything the
     * caller can observe, and without it a save in a session that never ran a
     * CPU attention path would read a NULL cache. */
    if (!kv_mirror_ensure((model_t *)m)) {
        fprintf(stderr, "kvcache_save: cannot allocate the host KV mirror\n");
        _kv_errno = ENOMEM;
        if (out_errno) *out_errno = ENOMEM;
        return -1;
    }

#ifdef _WIN32
    int fd = _open(path, _O_WRONLY | _O_CREAT | _O_TRUNC | _O_BINARY, 0644);
#else
    int fd = open(path, O_WRONLY | O_CREAT | O_TRUNC, 0644);
#endif
    if (fd < 0) {
        int e = errno;
        _kv_errno = e;
        fprintf(stderr, "kvcache_save: cannot open %s (errno=%d: %s)\n",
                path, e, strerror(e));
        if (out_errno) *out_errno = e;
        return -1;
    }

    /* 128 KB intermediate buffer for batching I/O */
    size_t buf_size = 1 << 17;
    uint8_t *buf = alloca(buf_size);
    size_t buf_off = 0;

    /* Qwen4: the PLE conv history is appended behind the GDN state blob. */
    size_t ssm_sz = model_ssm_snapshot_size(m) + (c->is_qwen4 ? qwen4_extra_state_size(m) : 0);
    size_t glm5_sz = model_latent_cache_size(m, n_pos);
    /* Recurrent blob for architectures that are neither SSM-shaped nor GLM-5:
     * today that is DeepSeek-V4.1, whose compressor rings and Engram n-gram
     * ring are a live recurrence and are NOT reconstructible from position.
     * Without this a --cache reload continued from a compressor that belonged
     * to a later position (see picolm.c's "KV cache: ... restored SSM
     * checkpoint" path, which is only reachable when this size is non-zero).
     * Small and position-independent (28 KB for V4.1), so it is written as a
     * plain trailing blob rather than streamed per layer. */
    size_t rec_sz = (c->has_ssm || glm5_sz > 0 || ssm_sz > 0) ? 0
                                                             : model_recurrent_state_size(m);
    /* Version 7: v6 plus header[15] = rec_sz. Version 6: split glm5_sz into
     * lo/hi uint32_t pair to handle models where the GLM-5 state exceeds 4 GB
     * (e.g. GLM-5 with 193K context produces ~4.5 GB of MLA latent cache). */
    int version = rec_sz > 0 ? 7 : (glm5_sz > 0 ? 6 : 4);

    /* Version 4: 13 uint32_t entries. Version 5/6 append [13..14] = glm5
     * state size split into lo/hi. Version 7 appends [15] = the generic
     * recurrent blob size. Keep earlier versions at their own word counts so
     * files written for other architectures stay byte-compatible with readers
     * that only know those versions. */
    uint32_t header[16] = {
        KVCACHE_MAGIC | (uint32_t)version,
        (uint32_t)n_pos,
        (uint32_t)c->n_layers,
        (uint32_t)c->n_kv_heads,
        (uint32_t)c->head_dim,
        (uint32_t)s->kv_type_k,
        (uint32_t)s->kv_type_v,
        (uint32_t)s->kv_hadamard_k,
        (uint32_t)s->kv_hadamard_v,
        (uint32_t)c->has_ssm,
        (uint32_t)ssm_sz,
        (uint32_t)s->kv_layer_count,
        (uint32_t)n_pos,
        (uint32_t)(glm5_sz & 0xFFFFFFFF),
        (uint32_t)(glm5_sz >> 32),
        (uint32_t)rec_sz,
    };
    size_t header_words = (version >= 7) ? 16 : (version >= 5) ? 15 : 13;
    memcpy(buf + buf_off, header, header_words * sizeof(uint32_t));
    buf_off += header_words * sizeof(uint32_t);

    /* Token sequence: streamed, because n_pos * 4 bytes exceeds buf_size for
     * any prompt longer than 32K tokens.
     *
     * The previous code did
     *     if (buf_off + tk_sz > buf_size) flush();
     *     uint32_t *tk = (uint32_t *)(buf + buf_off);
     *     for (i < n_pos) tk[i] = tokens[i];
     * which (a) only flushed *once*, so a block larger than the buffer still
     * overflowed it, and (b) wrote straight past the flush. With a 70K-token
     * agentic session tk_sz is 282 KB against a 128 KB alloca, so this wrote
     * 154 KB beyond `buf` -- over the guard page, hence the SIGSEGV at
     * model_kv_cache.c:179. Chunk it like every other section does. */
    if (tokens && n_pos > 0) {
        /* NB: the destination is written with memcpy, not a uint32_t store.
         * buf_off is 4-aligned in practice (header + n_layers bytes), but the
         * correctness of this loop must not depend on that: a misaligned
         * uint32_t store is undefined behaviour and is flagged by UBSan. An
         * earlier revision of this fix used one and the standalone harness in
         * the commit message caught it. */
        size_t tk_i = 0;                         /* index into tokens[] */
        while (tk_i < (size_t)n_pos) {
            if (buf_off + 4 > buf_size) { if (_kv_flush(fd, buf, &buf_off)) return -1; }
            size_t room = buf_size - buf_off;
            size_t nfit = room / 4;              /* whole entries that fit */
            size_t left = (size_t)n_pos - tk_i;
            if (nfit > left) nfit = left;
            if (nfit == 0) { if (_kv_flush(fd, buf, &buf_off)) return -1; continue; }
            for (size_t j = 0; j < nfit; j++) {
                uint32_t v = (uint32_t)tokens[tk_i + j];
                memcpy(buf + buf_off + j * 4, &v, 4);
            }
            buf_off += nfit * 4;
            tk_i += nfit;
        }
    }

    /* Layer type bitmap */
    if (buf_off + (size_t)c->n_layers > buf_size) { if (_kv_flush(fd, buf, &buf_off)) return -1; }
    memcpy(buf + buf_off, s->kv_layer_map, (size_t)c->n_layers);
    buf_off += (size_t)c->n_layers;

    /* KV cache: only attention layers, using kv_ordinal for offsets */
    size_t pos_stride_k = s->kv_row_size_k;
    size_t pos_stride_v = s->kv_row_size_v;
    for (int l = 0; l < c->n_layers; l++) {
        if (!s->kv_layer_map[l]) continue;
        int ao = s->kv_layer_ordinal[l];
        const uint8_t *kcache_l = s->key_cache + (size_t)ao * c->max_seq_len * pos_stride_k;
        for (int p = 0; p < n_pos; p++) {
            if (buf_off + pos_stride_k > buf_size) { if (_kv_flush(fd, buf, &buf_off)) return -1; }
            memcpy(buf + buf_off, kcache_l + (size_t)p * pos_stride_k, pos_stride_k);
            buf_off += pos_stride_k;
        }
    }
    for (int l = 0; l < c->n_layers; l++) {
        if (!s->kv_layer_map[l]) continue;
        int ao = s->kv_layer_ordinal[l];
        const uint8_t *vcache_l = s->val_cache + (size_t)ao * c->max_seq_len * pos_stride_v;
        for (int p = 0; p < n_pos; p++) {
            if (buf_off + pos_stride_v > buf_size) { if (_kv_flush(fd, buf, &buf_off)) return -1; }
            memcpy(buf + buf_off, vcache_l + (size_t)p * pos_stride_v, pos_stride_v);
            buf_off += pos_stride_v;
        }
    }

    /* SSM state: stream directly to file in per-layer chunks to avoid
     * allocating a massive buffer for 27B+ models.
     * Layout: [conv_state_l0][conv_state_l1]...[state_l0][state_l1]... */
    if (c->has_ssm && ssm_sz > 0) {
        int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;

        /* First pass: save all conv_states */
        for (int l = 0; l < c->n_layers; l++) {
            int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
            if (!is_ssm_l) continue;
            if (!s->ssm_conv_state[l]) continue;
            size_t sz = (size_t)(c->ssm_d_conv - 1) * conv_dim * sizeof(float);
            /* Stream in buf_size chunks */
            const uint8_t *src = (const uint8_t *)s->ssm_conv_state[l];
            while (sz > 0) {
                size_t chunk = sz < buf_size ? sz : buf_size;
                if (buf_off + chunk > buf_size) { if (_kv_flush(fd, buf, &buf_off)) return -1; }
                memcpy(buf + buf_off, src, chunk);
                buf_off += chunk;
                src += chunk;
                sz -= chunk;
            }
        }
        /* Second pass: save all ssm_states */
        for (int l = 0; l < c->n_layers; l++) {
            int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
            if (!is_ssm_l) continue;
            if (!s->ssm_state[l]) continue;
            size_t sz = (size_t)c->ssm_d_state * c->ssm_d_inner * sizeof(float);
            const uint8_t *src = (const uint8_t *)s->ssm_state[l];
            while (sz > 0) {
                size_t chunk = sz < buf_size ? sz : buf_size;
                if (buf_off + chunk > buf_size) { if (_kv_flush(fd, buf, &buf_off)) return -1; }
                memcpy(buf + buf_off, src, chunk);
                buf_off += chunk;
                src += chunk;
                sz -= chunk;
            }
        }
        /* Qwen4: PLE conv history */
        if (c->is_qwen4) {
            size_t xsz = qwen4_extra_state_size(m);
            if (xsz > 0) {
                uint8_t *xbuf = (uint8_t *)malloc(xsz);
                if (!xbuf) return -1;
                qwen4_extra_state_save(m, xbuf, xsz);
                const uint8_t *src = xbuf;
                size_t rem = xsz;
                while (rem > 0) {
                    size_t chunk = rem < buf_size ? rem : buf_size;
                    if (buf_off + chunk > buf_size) { if (_kv_flush(fd, buf, &buf_off)) { free(xbuf); return -1; } }
                    memcpy(buf + buf_off, src, chunk);
                    buf_off += chunk; src += chunk; rem -= chunk;
                }
                free(xbuf);
            }
        }
    }

    /* GLM-5 state blob (v5): MLA latent caches + KDA states, streamed.
     * model_glm5_state_save needs a buffer; reuse the I/O buffer in chunks
     * by saving in one go (the blob is at most ~200 MB for 128K ctx, and
     * callers that save typically have the RAM; for large n_pos the caller
     * should stream, but the API is buffer-based). */
    if (glm5_sz > 0) {
        uint8_t *glm5_buf = malloc(glm5_sz);
        if (!glm5_buf) {
            fprintf(stderr, "kvcache_save: glm5 state OOM (%zu bytes)\n", glm5_sz);
            _kv_close(fd); return -1;
        }
        size_t written = model_latent_cache_save(m, glm5_buf, glm5_sz, n_pos);
        if (written != glm5_sz) {
            fprintf(stderr, "kvcache_save: glm5 state short write (%zu/%zu)\n", written, glm5_sz);
            free(glm5_buf); _kv_close(fd); return -1;
        }
        const uint8_t *src = glm5_buf;
        size_t sz = glm5_sz;
        while (sz > 0) {
            size_t chunk = sz < buf_size ? sz : buf_size;
            if (buf_off + chunk > buf_size) { if (_kv_flush(fd, buf, &buf_off)) { free(glm5_buf); return -1; } }
            memcpy(buf + buf_off, src, chunk);
            buf_off += chunk;
            src += chunk;
            sz -= chunk;
        }
        free(glm5_buf);
    }

    /* Generic recurrent blob (v7): DeepSeek-V4.1's compressor rings + Engram
     * n-gram ring. Trailing, so a reader that does not know v7 simply never
     * reaches it. */
    if (rec_sz > 0) {
        uint8_t *rbuf = (uint8_t *)malloc(rec_sz);
        if (!rbuf) {
            fprintf(stderr, "kvcache_save: recurrent state OOM (%lu bytes)\n",
                    (unsigned long)rec_sz);
            _kv_close(fd); return -1;
        }
        if (model_recurrent_state_save(m, rbuf, rec_sz) != rec_sz) {
            fprintf(stderr, "kvcache_save: recurrent state short save (%lu bytes)\n",
                    (unsigned long)rec_sz);
            free(rbuf); _kv_close(fd); return -1;
        }
        const uint8_t *src = rbuf;
        size_t sz = rec_sz;
        while (sz > 0) {
            size_t chunk = sz < buf_size ? sz : buf_size;
            if (buf_off + chunk > buf_size) { if (_kv_flush(fd, buf, &buf_off)) { free(rbuf); return -1; } }
            memcpy(buf + buf_off, src, chunk);
            buf_off += chunk;
            src += chunk;
            sz -= chunk;
        }
        free(rbuf);
    }

    if (_kv_flush(fd, buf, &buf_off)) { if (out_errno) *out_errno = _kv_errno; return -1; }
    _kv_close(fd);
    fprintf(stderr, "\nKV cache saved: %d positions to %s\n", n_pos, path);
    if (out_errno) *out_errno = 0;
    return 0;
}

/* Backwards-compatible entry point: same behaviour, errno discarded. */
int kvcache_save(const model_t *m, const char *path, int n_pos, const int *tokens) {
    return kvcache_save_ex(m, path, n_pos, tokens, NULL);
}

int kvcache_load(model_t *m, const char *path, int **tokens_out) {
    *tokens_out = NULL;
    if (m->config.is_gemma4) return 0; /* see kvcache_save_ex() */
    const model_config_t *c = &m->config;
    run_state_t *s = &m->state;

    /* The host KV mirror is lazy; a load writes into it. */
    if (!kv_mirror_ensure(m)) {
        fprintf(stderr, "kvcache_load: cannot allocate the host KV mirror\n");
        return 0;
    }


#ifdef _WIN32
    int fd = _open(path, _O_RDONLY | _O_BINARY);
#else
    int fd = open(path, O_RDONLY);
#endif
    if (fd < 0) {
        return 0;
    }

    size_t buf_size = 1 << 17;
    uint8_t *buf = alloca(buf_size);
    size_t buf_avail = 0;
    size_t buf_pos = 0;
    size_t file_offset = 0;  /* tracks file offset of the start of current buffer load */

    uint32_t header[16];
    int version = 4;

    /* Try v6/v5/v4: all start with 13 common words; v5 appends 1 word
     * (glm5_sz_lo, truncated), v6 appends 2 words (glm5_sz_lo, glm5_sz_hi).
     * Read only the 13 common ones first, then consume the extra words based
     * on version. */
    if (_kv_ensure(fd, buf, buf_size, sizeof(uint32_t) * 13, &buf_avail, &buf_pos, &file_offset)) {
        return 0;
    }
    memcpy(header, buf + buf_pos, sizeof(uint32_t) * 13);
    buf_pos += sizeof(uint32_t) * 13;
    header[13] = 0;
    header[14] = 0;
    header[15] = 0;

    if ((header[0] & 0xFFFFFFF0) != KVCACHE_MAGIC ||
        ((header[0] & 0xF) != 4 && (header[0] & 0xF) != 5 && (header[0] & 0xF) != 6 &&
         (header[0] & 0xF) != 7)) {
        /* Fall back to v3 (9 entries) */
        #ifdef _WIN32
        if (_lseeki64(fd, 0, SEEK_SET) < 0) { _kv_close(fd); return 0; }
#else
        if (lseek(fd, 0, SEEK_SET) < 0) { _kv_close(fd); return 0; }
#endif
        buf_avail = 0; buf_pos = 0;
        {
            ssize_t r;
#ifdef _WIN32
            r = (ssize_t)_read(fd, (char *)buf, (unsigned)buf_size);
#else
            r = read(fd, (void *)buf, buf_size);
#endif
            if (r > (ssize_t)(sizeof(uint32_t) * 9)) {
                memcpy(header, buf, sizeof(uint32_t) * 9);
                memset(header + 9, 0, 4 * sizeof(uint32_t));
                version = 3;
                buf_pos = sizeof(uint32_t) * 9;
                buf_avail = (size_t)r;
            } else {
                /* Fall back to v2 (7 entries) */
                #ifdef _WIN32
                if (_lseeki64(fd, 0, SEEK_SET) < 0) { _kv_close(fd); return 0; }
#else
                if (lseek(fd, 0, SEEK_SET) < 0) { _kv_close(fd); return 0; }
#endif
                buf_avail = 0; buf_pos = 0;
#ifdef _WIN32
                r = (ssize_t)_read(fd, (char *)buf, (unsigned)buf_size);
#else
                r = read(fd, (void *)buf, buf_size);
#endif
                if (r > (ssize_t)(sizeof(uint32_t) * 7)) {
                    memcpy(header, buf, sizeof(uint32_t) * 7);
                    memset(header + 7, 0, 6 * sizeof(uint32_t));
                    version = 2;
                    buf_pos = sizeof(uint32_t) * 7;
                    buf_avail = (size_t)r;
                } else {
                    _kv_close(fd); return 0;
                }
            }
        }
    }

    if ((header[0] & (uint32_t)~0xF) != KVCACHE_MAGIC) {
        fprintf(stderr, "kvcache_load: invalid magic\n");
        _kv_close(fd); return 0;
    }
    if (version == 4) version = (int)(header[0] & 0xF);   /* 4, 5, 6 or 7 */

    int n_pos = (int)header[1];
    int file_layers = (int)header[2];
    int file_n_kv_heads = (int)header[3];
    int file_head_dim = (int)header[4];
    int has_ssm = (version >= 4) ? (int)header[9] : 0;

    /* v5: the 14th header word is the GLM-5 state blob size (uint32_t, may
     * be truncated for >4 GB blobs).
     * v6: two words, glm5_sz_lo and glm5_sz_hi (full 64-bit). */
    unsigned has_glm5 = 0;
    size_t glm5_sz_from_file = 0;
    if (version >= 5) {
        if (_kv_ensure(fd, buf, buf_size, sizeof(uint32_t), &buf_avail, &buf_pos, &file_offset)) {
            free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
        }
        memcpy(&header[13], buf + buf_pos, sizeof(uint32_t));
        buf_pos += sizeof(uint32_t);
        if (version >= 6) {
            if (_kv_ensure(fd, buf, buf_size, sizeof(uint32_t), &buf_avail, &buf_pos, &file_offset)) {
                free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
            }
            memcpy(&header[14], buf + buf_pos, sizeof(uint32_t));
            buf_pos += sizeof(uint32_t);
            glm5_sz_from_file = (size_t)header[13] | ((size_t)header[14] << 32);
        } else {
            /* v5: single uint32_t, may be truncated. We'll cross-check below. */
            glm5_sz_from_file = (size_t)header[13];
        }
        has_glm5 = 1;
    }
    if (version >= 7) {
        if (_kv_ensure(fd, buf, buf_size, sizeof(uint32_t), &buf_avail, &buf_pos, &file_offset)) {
            free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
        }
        memcpy(&header[15], buf + buf_pos, sizeof(uint32_t));
        buf_pos += sizeof(uint32_t);
        /* A v7 file only carries an SSM/GLM-5 blob in a model that has one;
         * clear the GLM-5 flag so the per-layer KDA walk is not attempted on a
         * file that has no KDA section. */
        has_glm5 = (glm5_sz_from_file > 0) ? 1 : 0;
    }

    if (file_layers != c->n_layers || file_n_kv_heads != c->n_kv_heads ||
        file_head_dim != c->head_dim) {
        fprintf(stderr, "kvcache_load: model mismatch (layers=%d/%d, kv_heads=%d/%d, head_dim=%d/%d)\n",
                file_layers, c->n_layers, file_n_kv_heads, c->n_kv_heads,
                file_head_dim, c->head_dim);
        _kv_close(fd); return 0;
    }
    if (n_pos > c->max_seq_len) {
        fprintf(stderr, "kvcache_load: cached %d positions exceeds max_seq_len %d\n",
                n_pos, c->max_seq_len);
        _kv_close(fd); return 0;
    }
    if (header[5] != s->kv_type_k || header[6] != s->kv_type_v) {
        fprintf(stderr, "kvcache_load: KV type mismatch (file k=%d v=%d vs current k=%d v=%d)\n",
                header[5], header[6], s->kv_type_k, s->kv_type_v);
        _kv_close(fd); return 0;
    }
    if (header[7] != (uint32_t)s->kv_hadamard_k || header[8] != (uint32_t)s->kv_hadamard_v) {
        fprintf(stderr, "kvcache_load: Hadamard mismatch (file K=%d V=%d vs current K=%d V=%d)\n",
                header[7], header[8], s->kv_hadamard_k, s->kv_hadamard_v);
        _kv_close(fd); return 0;
    }

    /* Token sequence (v4 only) */
    if (version >= 4 && n_pos > 0) {
        size_t tk_sz = (size_t)n_pos * sizeof(uint32_t);
        /* Read tokens: may span multiple buffer reads */
        *tokens_out = malloc(tk_sz);
        if (*tokens_out) {
            uint32_t *tk = (uint32_t *)*tokens_out;
            size_t tk_off = 0;
            while (tk_off < tk_sz) {
                size_t need = tk_sz - tk_off;
                if (need > buf_size) need = buf_size;
                if (_kv_ensure(fd, buf, buf_size, need, &buf_avail, &buf_pos, &file_offset)) {
                    free(*tokens_out);
                    *tokens_out = NULL;
                    return 0;
                }
                size_t copy = need;
                if (copy > tk_sz - tk_off) copy = tk_sz - tk_off;
                memcpy((uint8_t *)tk + tk_off, buf + buf_pos, copy);
                tk_off += copy;
                buf_pos += copy;
            }
            /* Convert uint32_t to int array in place */
            /* Already uint32_t, cast to int* is fine */
        }
    }

    /* Layer type bitmap (v4 only; v2/v3: all layers are attention) */
    uint8_t layer_map[MAX_LAYERS];
    if (version >= 4) {
        if (_kv_ensure(fd, buf, buf_size, (size_t)c->n_layers, &buf_avail, &buf_pos, &file_offset)) {
            return 0;
        }
        memcpy(layer_map, buf + buf_pos, (size_t)c->n_layers);
        buf_pos += (size_t)c->n_layers;
    } else {
        memset(layer_map, 1, (size_t)c->n_layers);
    }

    /* Load KV cache */
    size_t pos_stride_k = s->kv_row_size_k;
    size_t pos_stride_v = s->kv_row_size_v;
    for (int l = 0; l < c->n_layers; l++) {
        int has_kv = (version >= 4) ? layer_map[l] : 1;
        if (!has_kv) continue;
        int ao = (version >= 4) ? s->kv_layer_ordinal[l] : l;
        uint8_t *kcache_l = s->key_cache + (size_t)ao * c->max_seq_len * pos_stride_k;
        for (int p = 0; p < n_pos; p++) {
            if (_kv_ensure(fd, buf, buf_size, pos_stride_k, &buf_avail, &buf_pos, &file_offset)) return 0;
            memcpy(kcache_l + (size_t)p * pos_stride_k, buf + buf_pos, pos_stride_k);
            buf_pos += pos_stride_k;
        }
    }
    for (int l = 0; l < c->n_layers; l++) {
        int has_kv = (version >= 4) ? layer_map[l] : 1;
        if (!has_kv) continue;
        int ao = (version >= 4) ? s->kv_layer_ordinal[l] : l;
        uint8_t *vcache_l = s->val_cache + (size_t)ao * c->max_seq_len * pos_stride_v;
        for (int p = 0; p < n_pos; p++) {
            if (_kv_ensure(fd, buf, buf_size, pos_stride_v, &buf_avail, &buf_pos, &file_offset)) return 0;
            memcpy(vcache_l + (size_t)p * pos_stride_v, buf + buf_pos, pos_stride_v);
            buf_pos += pos_stride_v;
        }
    }

    /* Load SSM state (v4 only): stream directly from file, per-layer */
    if (has_ssm && header[10] > 0) {
        size_t ssm_sz = header[10];
        int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
        size_t bytes_left = ssm_sz;

        /* First pass: restore all conv_states */
        for (int l = 0; l < c->n_layers && bytes_left > 0; l++) {
            int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
            if (!is_ssm_l) continue;
            if (!s->ssm_conv_state[l]) continue;
            size_t sz = (size_t)(c->ssm_d_conv - 1) * conv_dim * sizeof(float);
            if (sz > bytes_left) { free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0; }
            uint8_t *dst = (uint8_t *)s->ssm_conv_state[l];
            size_t remain = sz;
            while (remain > 0) {
                size_t need = remain < buf_size ? remain : buf_size;
                if (_kv_ensure(fd, buf, buf_size, need, &buf_avail, &buf_pos, &file_offset)) { free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0; }
                size_t copy = need < remain ? need : remain;
                memcpy(dst, buf + buf_pos, copy);
                dst += copy;
                buf_pos += copy;
                remain -= copy;
                bytes_left -= copy;
            }
        }
        /* Second pass: restore all ssm_states */
        for (int l = 0; l < c->n_layers && bytes_left > 0; l++) {
            int is_ssm_l = c->is_falcon_h1 || !m->weights.layers[l].is_attn_layer;
            if (!is_ssm_l) continue;
            if (!s->ssm_state[l]) continue;
            size_t sz = (size_t)c->ssm_d_state * c->ssm_d_inner * sizeof(float);
            if (sz > bytes_left) { free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0; }
            uint8_t *dst = (uint8_t *)s->ssm_state[l];
            size_t remain = sz;
            while (remain > 0) {
                size_t need = remain < buf_size ? remain : buf_size;
                if (_kv_ensure(fd, buf, buf_size, need, &buf_avail, &buf_pos, &file_offset)) { free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0; }
                size_t copy = need < remain ? need : remain;
                memcpy(dst, buf + buf_pos, copy);
                dst += copy;
                buf_pos += copy;
                remain -= copy;
                bytes_left -= copy;
            }
        }
        /* Qwen4: PLE conv history (appended behind the GDN blob) */
        if (c->is_qwen4) {
            size_t xsz = qwen4_extra_state_size(m);
            if (xsz > 0 && bytes_left >= xsz) {
                uint8_t *xbuf = (uint8_t *)malloc(xsz);
                if (!xbuf) { free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0; }
                size_t remain = xsz; uint8_t *dst = xbuf;
                while (remain > 0) {
                    size_t need = remain < buf_size ? remain : buf_size;
                    if (_kv_ensure(fd, buf, buf_size, need, &buf_avail, &buf_pos, &file_offset)) {
                        free(xbuf); free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
                    }
                    memcpy(dst, buf + buf_pos, need);
                    dst += need; buf_pos += need; remain -= need; bytes_left -= need;
                }
                qwen4_extra_state_restore(m, xbuf, xsz);
                free(xbuf);
            }
        }
    }

    /* GLM-5 state blob (v5/v6): MLA latent caches + KDA states. Same layout as
     * model_glm5_state_save. Streamed like the SSM blob so we never hold a
     * second full-size copy. */
    if (has_glm5) {
        size_t expect = model_latent_cache_size(m, n_pos);
        /* v5 files store glm5_sz as a single uint32_t, which truncates for
         * blobs > 4 GB. Detect truncation: if the file value is smaller than
         * the expected size computed from n_pos, use the expected size instead
         * (the actual data in the file was written at full size). */
        size_t glm5_sz = glm5_sz_from_file;
        if (version < 6 && glm5_sz_from_file < expect && expect > 0) {
            fprintf(stderr, "kvcache_load: v5 glm5_sz truncated in header "
                    "(file %zu, restored to %zu for %d positions)\n",
                    glm5_sz_from_file, expect, n_pos);
            glm5_sz = expect;
        } else if (glm5_sz_from_file != expect && expect > 0) {
            fprintf(stderr, "kvcache_load: glm5 state size mismatch "
                    "(file %zu vs expected %zu for %d positions)\n",
                    glm5_sz_from_file, expect, n_pos);
            free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
        }
        if (glm5_sz > 0) {
            uint8_t *glm5_buf = malloc(glm5_sz);
            if (!glm5_buf) {
                fprintf(stderr, "kvcache_load: glm5 state OOM (%zu bytes)\n", glm5_sz);
                free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
            }
            uint8_t *dst = glm5_buf;
            size_t remain = glm5_sz;
            while (remain > 0) {
                size_t need = remain < buf_size ? remain : buf_size;
                if (_kv_ensure(fd, buf, buf_size, need, &buf_avail, &buf_pos, &file_offset)) {
                    free(glm5_buf); free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
                }
                size_t copy = need < remain ? need : remain;
                memcpy(dst, buf + buf_pos, copy);
                dst += copy;
                buf_pos += copy;
                remain -= copy;
            }
            size_t got = model_latent_cache_restore(m, glm5_buf, glm5_sz, n_pos);
            free(glm5_buf);
            if (got != glm5_sz) {
                fprintf(stderr, "kvcache_load: glm5 state restore incomplete (%zu/%zu)\n",
                        got, glm5_sz);
                free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
            }
        }
    }

    /* Generic recurrent blob (v7): DeepSeek-V4.1's compressor rings + Engram
     * ring, written by kvcache_save_ex() behind everything else. */
    const size_t rec_sz = (version >= 7) ? (size_t)header[15] : 0;
    if (rec_sz > 0) {
        const size_t expect = model_recurrent_state_size(m);
        if (expect == 0) {
            fprintf(stderr, "kvcache_load: file carries %lu bytes of recurrent state "
                    "but this model has none\n", (unsigned long)rec_sz);
            free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
        }
        if (expect != rec_sz) {
            fprintf(stderr, "kvcache_load: recurrent state size mismatch "
                    "(file %lu vs expected %lu)\n",
                    (unsigned long)rec_sz, (unsigned long)expect);
            free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
        }
        uint8_t *rbuf = (uint8_t *)malloc(rec_sz);
        if (!rbuf) {
            fprintf(stderr, "kvcache_load: recurrent state OOM (%lu bytes)\n",
                    (unsigned long)rec_sz);
            free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
        }
        size_t remain = rec_sz; uint8_t *dst = rbuf;
        while (remain > 0) {
            size_t need = remain < buf_size ? remain : buf_size;
            if (_kv_ensure(fd, buf, buf_size, need, &buf_avail, &buf_pos, &file_offset)) {
                free(rbuf); free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
            }
            size_t copy = need < remain ? need : remain;
            memcpy(dst, buf + buf_pos, copy);
            dst += copy; buf_pos += copy; remain -= copy;
        }
        size_t got = model_recurrent_state_restore(m, rbuf, rec_sz);
        free(rbuf);
        if (got != rec_sz) {
            fprintf(stderr, "kvcache_load: recurrent state restore incomplete (%lu/%lu)\n",
                    (unsigned long)got, (unsigned long)rec_sz);
            free(*tokens_out); *tokens_out = NULL; _kv_close(fd); return 0;
        }
    }

    _kv_close(fd);
    fprintf(stderr, "\nKV cache loaded: %d positions from %s", n_pos, path);
    if (has_ssm && header[10] > 0) {
        fprintf(stderr, " + SSM state (%.1f MB)", (double)(size_t)header[10] / (1024.0 * 1024.0));
    }
    if (version >= 7 && header[15] > 0) {
        fprintf(stderr, " + recurrent state (%.3f MB)",
                (double)(size_t)header[15] / (1024.0 * 1024.0));
    }
    if (has_glm5) {
        size_t glm5_display = (version >= 6)
            ? ((size_t)header[13] | ((size_t)header[14] << 32))
            : model_latent_cache_size(m, n_pos);
        if (glm5_display > 0) {
            fprintf(stderr, " + GLM5 state (%.1f MB)", (double)glm5_display / (1024.0 * 1024.0));
        }
    }
    fprintf(stderr, "\n");
    /* Qwen4: PLE hashes the preceding tokens; repopulate the positional token log. */
    if (m->config.is_qwen4 && *tokens_out) qwen4_set_token_log(m, (const int *)*tokens_out, n_pos);
    return n_pos;
}

/* Count attention layers (for GPU KV cache sizing / flush). */
int picolm_count_attn_layers(const model_t *m) {
    int n = 0;
    for (int i = 0; i < m->config.n_layers; i++) {
        if (m->weights.layers[i].is_attn_layer) n++;
    }
    /* For pure-attention models without the SSM flag, all layers are
     * attention layers, so n == n_layers.  If is_attn_layer is never
     * set (old models without the flag), return n_layers as fallback. */
    return n > 0 ? n : m->config.n_layers;
}


