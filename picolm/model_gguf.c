#include "model.h"
#include "tensor.h"
#include "quant.h"
#include "model_internal.h"
#include <inttypes.h>
#include <stdio.h>
#ifndef PRIu64
#define PRIu64 "llu"
#endif
#ifndef PRId64
#define PRId64 "lld"
#endif
/* SSM verification debug (used in GGUF parsing) */
#ifdef PICOLM_SSM_VERIFY
#define _SSM_DBG 1
#else
#define _SSM_DBG (0)
#endif
#include <string.h>
#include <stdlib.h>
#include <errno.h>
#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#elif !defined(PICOLM_DOS)
#include <sys/mman.h>
#include <sys/stat.h>
#include <fcntl.h>
#include <unistd.h>
#include <stdint.h>
#endif

static uint8_t read_u8(reader_t *r) {
    uint8_t v = r->data[r->pos];
    r->pos += 1;
    return v;
}

static uint16_t read_u16(reader_t *r) {
    uint16_t v;
    memcpy(&v, r->data + r->pos, 2);
    r->pos += 2;
    return v;
}

static uint32_t read_u32(reader_t *r) {
    uint32_t v;
    memcpy(&v, r->data + r->pos, 4);
    r->pos += 4;
    return GGUF_LE32(v);
}

static int32_t read_i32(reader_t *r) {
    int32_t v;
    memcpy(&v, r->data + r->pos, 4);
    r->pos += 4;
    return (int32_t)GGUF_LE32((uint32_t)v);
}

static uint64_t read_u64(reader_t *r) {
    uint64_t v;
    memcpy(&v, r->data + r->pos, 8);
    r->pos += 8;
    return GGUF_LE64(v);
}

static float read_f32(reader_t *r) {
    uint32_t vi;
    memcpy(&vi, r->data + r->pos, 4);
    r->pos += 4;
    vi = GGUF_LE32(vi);
    float v;
    memcpy(&v, &vi, 4);
    return v;
}

typedef struct { const char *str; uint64_t len; } gguf_str_t;

static gguf_str_t read_gguf_string(reader_t *r) {
    gguf_str_t s;
    s.len = read_u64(r);
    s.str = (const char *)(r->data + r->pos);
    r->pos += s.len;
    return s;
}

static int str_eq(gguf_str_t s, const char *lit) {
    size_t n = strlen(lit);
    return s.len == n && memcmp(s.str, lit, n) == 0;
}

/* True if key ends with `suffix` (e.g. key="gemma3.attention.sliding_window",
 * suffix=".attention.sliding_window"). Architecture-agnostic on purpose: it
 * lets SWA-related keys (see below) be picked up for ANY architecture
 * string the GGUF file declares -- current ones (gemma3, gemma3n) and any
 * future one -- without hardcoding each family's name here. */
static int key_has_suffix(gguf_str_t s, const char *suffix) {
    size_t n = strlen(suffix);
    return s.len >= n && memcmp(s.str + (s.len - n), suffix, n) == 0;
}

/* Arch key-prefix normalization.
 * The GGUF spec puts general.architecture first, so by the time any
 * arch-prefixed key arrives the is_* flags are known. Both GLM-5
 * spellings ("glm5next" and "glm5-next") are canonicalised to
 * "glm5next" so the existing str_eq chains only need one spelling.
 * SenseNova-Loop shares the Qwen3.5 hybrid layout (GDN + fused Q|gate
 * attention + post-norm + rope sections), so its keys are rewritten to
 * "qwen35." and fall through to the existing qwen35 matchers. Keys
 * with no qwen35 equivalent (mhc.*, attention.recurrent_layers,
 * full_attention_interval) are matched separately on the raw key.
 * Returns a pointer to a static buffer when rewriting, else original. */
static char arch_keybuf[256];
static gguf_str_t arch_normalize_key(gguf_str_t key, int is_glm5, int is_sensenova, int is_qwen4, int is_deepseek41, int is_glm4moe, int is_hieronymus, int is_muse_glimmer) {
    if (is_glm5 && key.len >= 10 && memcmp(key.str, "glm5-next.", 10) == 0) {
        size_t rest = key.len - 9; /* "glm5-next." -> "glm5next." loses 1 char */
        if (rest < sizeof(arch_keybuf) - 1) {
            memcpy(arch_keybuf, "glm5next.", 9);
            memcpy(arch_keybuf + 9, key.str + 10, key.len - 10);
            arch_keybuf[9 + key.len - 10] = 0;
            gguf_str_t out; out.str = arch_keybuf; out.len = 9 + key.len - 10;
            return out;
        }
    }
    if (is_sensenova && key.len >= 15 && memcmp(key.str, "sensenova_loop.", 15) == 0) {
        size_t rest = key.len - 15;
        if (rest < sizeof(arch_keybuf) - 8) {
            memcpy(arch_keybuf, "qwen35.", 7);
            memcpy(arch_keybuf + 7, key.str + 15, rest);
            arch_keybuf[7 + rest] = 0;
            gguf_str_t out; out.str = arch_keybuf; out.len = 7 + rest;
            return out;
        }
    }
    /* Qwen4 ("qwen4exp."): shares the Qwen3.5 hybrid key set. expert_* keys
     * map to the "qwen35moe." spelling the MoE matchers already use; every
     * other key maps to "qwen35.". Qwen4-only keys (hyper_connection.low_rank,
     * attention.indexer.*, attention.compress_ratios, ple.*) are matched on
     * the rewritten "qwen35." spelling further down. */
    if (is_qwen4 && key.len >= 9 && memcmp(key.str, "qwen4exp.", 9) == 0) {
        size_t rest = key.len - 9;
        int moe = rest >= 7 && memcmp(key.str + 9, "expert_", 7) == 0;
        const char *pfx = moe ? "qwen35moe." : "qwen35.";
        size_t pl = moe ? 10 : 7;
        if (rest < sizeof(arch_keybuf) - 16) {
            memcpy(arch_keybuf, pfx, pl);
            memcpy(arch_keybuf + pl, key.str + 9, rest);
            arch_keybuf[pl + rest] = 0;
            gguf_str_t out; out.str = arch_keybuf; out.len = pl + rest;
            return out;
        }
    }
    /* GLM-4.5 (glm4moe): the generic keys are the qwen35moe ones (same names,
     * NEOX rope picked by the "qwen" key prefix); the MoE routing keys are
     * matched by suffix under is_glm4moe. */
    if (is_glm4moe && key.len >= 8 && memcmp(key.str, "glm4moe.", 8) == 0) {
        size_t rest = key.len - 8;
        if (rest < sizeof(arch_keybuf) - 11) {
            memcpy(arch_keybuf, "qwen35moe.", 10);
            memcpy(arch_keybuf + 10, key.str + 8, rest);
            arch_keybuf[10 + rest] = 0;
            gguf_str_t out; out.str = arch_keybuf; out.len = 10 + rest;
            return out;
        }
    }
    /* DeepSeek V4.1-Flash: "deepseek41." -> "deepseek41." (no-op rewrite,
     * but the generic key matchers below need "deepseek41." in their OR chains.
     * We normalize to the standard "llama." form for keys that are shared
     * across architectures, so the existing matchers don't need updating.
     * DeepSeek V4.1-specific keys are handled by the cfg->is_deepseek41
     * conditional matchers further down. */
    if (is_deepseek41 && key.len >= 11 && memcmp(key.str, "deepseek41.", 11) == 0) {
        /* Map to "llama." for generic keys that the standard matchers expect.
         * The deepseek41-specific keys (compress_ratios, kv_source_layers, etc.)
         * are matched on the original "deepseek41." prefix by conditional matchers. */
        const char *suffix = key.str + 11;
        /* Only normalize keys that are known to be shared with llama/standard arches.
         * DeepSeek-specific keys pass through unchanged. */
        int is_generic = 0;
        if (strncmp(suffix, "block_count", 11) == 0) is_generic = 1;
        else if (strncmp(suffix, "context_length", 14) == 0) is_generic = 1;
        else if (strncmp(suffix, "embedding_length", 16) == 0 &&
                 key.len == 11 + 16) is_generic = 1;
        else if (strncmp(suffix, "attention.head_count", 20) == 0) is_generic = 1;
        else if (strncmp(suffix, "attention.head_count_kv", 23) == 0) is_generic = 1;
        else if (strncmp(suffix, "attention.key_length", 20) == 0) is_generic = 1;
        else if (strncmp(suffix, "attention.value_length", 22) == 0) is_generic = 1;
        else if (strncmp(suffix, "attention.layer_norm_rms_epsilon", 30) == 0) is_generic = 1;
        else if (strncmp(suffix, "rope.scaling", 12) == 0) is_generic = 1;
        else if (strncmp(suffix, "rope.freq_base", 14) == 0) is_generic = 1;
        else if (strncmp(suffix, "rope.dimension_count", 20) == 0) is_generic = 1;
        else if (strncmp(suffix, "expert_count", 12) == 0) is_generic = 1;
        else if (strncmp(suffix, "expert_used_count", 17) == 0) is_generic = 1;
        else if (strncmp(suffix, "expert_feed_forward_length", 26) == 0) is_generic = 1;
        else if (strncmp(suffix, "expert_gating_func", 18) == 0) is_generic = 1;
        else if (strncmp(suffix, "expert_weights_scale", 20) == 0) is_generic = 1;
        else if (strncmp(suffix, "expert_weights_norm", 19) == 0) is_generic = 1;
        else if (strncmp(suffix, "vocab_size", 10) == 0) is_generic = 1;
        else if (strncmp(suffix, "tokenizer", 9) == 0) is_generic = 1;

        if (is_generic) {
            size_t rest = key.len - 11;
            if (rest < sizeof(arch_keybuf) - 6) {
                memcpy(arch_keybuf, "llama.", 6);
                memcpy(arch_keybuf + 6, suffix, rest);
                arch_keybuf[6 + rest] = 0;
                gguf_str_t out; out.str = arch_keybuf; out.len = 6 + rest;
                return out;
            }
        }
    }
    /* Hieronymus-2.4M: "hieronymus." generic keys -> "llama." so the standard
     * matchers handle them. Hieronymus-specific keys (loop_*, eng_*, relu2)
     * pass through unchanged and are matched by is_hieronymus matchers. */
    if (is_hieronymus && key.len >= 12 && memcmp(key.str, "hieronymus.", 11) == 0) {
        const char *suffix = key.str + 11;
        int is_generic = 0;
        if (strncmp(suffix, "block_count", 11) == 0) is_generic = 1;
        else if (strncmp(suffix, "context_length", 14) == 0) is_generic = 1;
        else if (strncmp(suffix, "embedding_length", 16) == 0 && key.len == 11 + 16) is_generic = 1;
        else if (strncmp(suffix, "feed_forward_length", 19) == 0) is_generic = 1;
        else if (strncmp(suffix, "attention.head_count", 20) == 0) is_generic = 1;
        else if (strncmp(suffix, "attention.head_count_kv", 23) == 0) is_generic = 1;
        else if (strncmp(suffix, "attention.key_length", 20) == 0) is_generic = 1;
        else if (strncmp(suffix, "attention.value_length", 22) == 0) is_generic = 1;
        else if (strncmp(suffix, "attention.layer_norm_rms_epsilon", 30) == 0) is_generic = 1;
        else if (strncmp(suffix, "rope.freq_base", 14) == 0) is_generic = 1;
        else if (strncmp(suffix, "rope.dimension_count", 20) == 0) is_generic = 1;
        else if (strncmp(suffix, "vocab_size", 10) == 0) is_generic = 1;
        if (is_generic) {
            size_t rest = key.len - 11;
            if (rest < sizeof(arch_keybuf) - 6) {
                memcpy(arch_keybuf, "llama.", 6);
                memcpy(arch_keybuf + 6, suffix, rest);
                arch_keybuf[6 + rest] = 0;
                gguf_str_t out; out.str = arch_keybuf; out.len = 6 + rest;
                return out;
            }
        }
    }
    /* Muse Glimmer 1.5 ("muse-glimmer."): generic keys -> "llama." so the
     * standard matchers handle them. Exact-length guards where a prefix
     * would over-match: embedding_length, head_count vs head_count_kv,
     * rope.freq_base vs rope.freq_base_swa. attention.value_length is
     * deliberately NOT rewritten (no generic handler; dedicated matcher
     * asserts it equals head_dim). final_logit_softcapping, logit_scale
     * and rope.freq_base_swa likewise pass through for dedicated matchers.
     * sliding_window / sliding_window_pattern pass through (suffix-based). */
    if (is_muse_glimmer && key.len >= 13 && memcmp(key.str, "muse-glimmer.", 13) == 0) {
        const char *suffix = key.str + 13;
        int is_generic = 0;
        if (strncmp(suffix, "block_count", 11) == 0 && key.len == 13 + 11) is_generic = 1;
        else if (strncmp(suffix, "context_length", 14) == 0 && key.len == 13 + 14) is_generic = 1;
        else if (strncmp(suffix, "embedding_length", 16) == 0 && key.len == 13 + 16) is_generic = 1;
        else if (strncmp(suffix, "feed_forward_length", 19) == 0 && key.len == 13 + 19) is_generic = 1;
        else if (strncmp(suffix, "attention.head_count_kv", 23) == 0 && key.len == 13 + 23) is_generic = 1;
        else if (strncmp(suffix, "attention.head_count", 20) == 0 && key.len == 13 + 20) is_generic = 1;
        else if (strncmp(suffix, "attention.key_length", 20) == 0 && key.len == 13 + 20) is_generic = 1;
        else if (strncmp(suffix, "attention.layer_norm_rms_epsilon", 30) == 0 && key.len == 13 + 30) is_generic = 1;
        else if (strncmp(suffix, "rope.freq_base", 14) == 0 && key.len == 13 + 14) is_generic = 1;
        else if (strncmp(suffix, "rope.dimension_count", 20) == 0 && key.len == 13 + 20) is_generic = 1;
        else if (strncmp(suffix, "vocab_size", 10) == 0 && key.len == 13 + 10) is_generic = 1;
        if (is_generic) {
            size_t rest = key.len - 13;
            if (rest < sizeof(arch_keybuf) - 6) {
                memcpy(arch_keybuf, "llama.", 6);
                memcpy(arch_keybuf + 6, suffix, rest);
                arch_keybuf[6 + rest] = 0;
                gguf_str_t out; out.str = arch_keybuf; out.len = 6 + rest;
                return out;
            }
        }
    }
    return key;
}
static uint64_t skip_meta_value(reader_t *r, uint32_t vtype, int *is_numeric);
/* Read a numeric GGUF array into out[0..max) (u64). *n_total gets the real
 * element count. Used for the Qwen4 PLE / compress_ratios arrays. */
static void q4_read_u64_array(reader_t *r, uint32_t vtype, uint64_t *out, int max,
                              int *n_total) {
    int dummy;
    if (vtype != GGUF_META_ARRAY) {
        uint64_t v = skip_meta_value(r, vtype, &dummy);
        if (max > 0) out[0] = v;
        *n_total = 1;
        return;
    }
    uint32_t et = read_u32(r);
    uint64_t n = read_u64(r);
    for (uint64_t i = 0; i < n; i++) {
        uint64_t v = skip_meta_value(r, et, &dummy);
        if (i < (uint64_t)max) out[i] = v;
    }
    *n_total = (int)n;
}
/* Forward declarations */
static uint64_t skip_meta_value(reader_t *r, uint32_t vtype, int *is_numeric);
static int gguf_format_value(char *buf, int buflen, reader_t *r, uint32_t vtype);

/* Format a single scalar GGUF metadata value into buf (up to buflen-1 chars).
 * Returns number of chars written (not counting null terminator). */
static int gguf_format_value(char *buf, int buflen, reader_t *r, uint32_t vtype) {
    switch (vtype) {
        case GGUF_META_UINT8:   return snprintf(buf, buflen, "%u", read_u8(r));
        case GGUF_META_INT8:    return snprintf(buf, buflen, "%d", (int8_t)read_u8(r));
        case GGUF_META_UINT16:  return snprintf(buf, buflen, "%u", read_u16(r));
        case GGUF_META_INT16:   return snprintf(buf, buflen, "%d", (int16_t)read_u16(r));
        case GGUF_META_UINT32:  return snprintf(buf, buflen, "%u", read_u32(r));
        case GGUF_META_INT32:   return snprintf(buf, buflen, "%d", read_i32(r));
        case GGUF_META_UINT64:  return snprintf(buf, buflen, "%" PRIu64, read_u64(r));
        case GGUF_META_INT64:   return snprintf(buf, buflen, "%" PRId64, (int64_t)read_u64(r));
        case GGUF_META_FLOAT32: return snprintf(buf, buflen, "%g", (double)read_f32(r));
        case GGUF_META_FLOAT64: { uint64_t raw = read_u64(r); double d; memcpy(&d, &raw, 8);
#if defined(__APPLE__) && defined(__ppc__)
            /* Big-endian: GGUF stores LE */
            { uint64_t sw; memcpy(&sw, &raw, 8); sw = GGUF_LE64(sw); memcpy(&d, &sw, 8); }
#endif
            return snprintf(buf, buflen, "%g", d); }
        case GGUF_META_BOOL:    return snprintf(buf, buflen, "%s", read_u8(r) ? "true" : "false");
        case GGUF_META_STRING: {
            gguf_str_t s = read_gguf_string(r);
            int n = (int)s.len < buflen - 1 ? (int)s.len : buflen - 1;
            memcpy(buf, s.str, (size_t)n);
            buf[n] = '\0';
            return n;
        }
        case GGUF_META_ARRAY: {
            uint32_t arr_type = read_u32(r);
            uint64_t arr_len  = read_u64(r);
            if (arr_len == 0) { buf[0] = '['; buf[1] = ']'; buf[2] = '\0'; return 2; }
            /* Sample first few elements, skip the rest */
            int written = snprintf(buf, buflen, "[");
            uint64_t show = arr_len < 4 ? arr_len : 3;
            for (uint64_t i = 0; i < show; i++) {
                char valbuf[64];
                gguf_format_value(valbuf, (int)sizeof(valbuf), r, arr_type);
                written += snprintf(buf + written, buflen - written, "%s%s",
                    i > 0 ? ", " : "", valbuf);
            }
            /* Skip remaining elements */
            { int dummy;
              for (uint64_t i = show; i < arr_len; i++) {
                  skip_meta_value(r, arr_type, &dummy);
              } }
            written += snprintf(buf + written, buflen - written,
                arr_len > 4 ? ", ..%lu..]" : "]", (unsigned long)(arr_len - show));
            return written;
        }
        default: return snprintf(buf, buflen, "<type %u>", vtype);
    }
}

/* Format an ARRAY metadata value in full (all elements) into buf.
 * Used by model_list_kv() for per-layer arrays (recurrent_layers,
 * mhc.layer_kinds, rope sections, ...) where the truncated 3-element
 * preview of gguf_format_value() hides the information that matters.
 * Caller must have skipped the array type/length header already? No --
 * like gguf_format_value(), this reads the header itself. Returns the
 * number of chars written. */
static int gguf_format_array_full(char *buf, int buflen, reader_t *r) {
    uint32_t arr_type = read_u32(r);
    uint64_t arr_len  = read_u64(r);
    int written = snprintf(buf, (size_t)buflen, "[");
    uint64_t shown = 0;
    for (uint64_t i = 0; i < arr_len; i++) {
        char valbuf[64];
        /* Stop FORMATTING once the buffer is full, but keep READING: the
         * caller's reader must stay positioned after the whole array,
         * otherwise the next metadata key is parsed from mid-array data
         * and the walk eventually runs off the end of the mmap (SIGBUS). */
        if (written < buflen - 8) {
            gguf_format_value(valbuf, (int)sizeof(valbuf), r, arr_type);
            shown++;
            written += snprintf(buf + written, (size_t)(buflen - written), "%s%s",
                                i > 0 ? ", " : "", valbuf);
        } else {
            skip_meta_value(r, arr_type, NULL);
        }
    }
    /* Ellipsis marker when the array was truncated for display */
    if (shown < arr_len)
        written += snprintf(buf + written, (size_t)(buflen - written), ", ...; %" PRIu64 " more]", arr_len - shown);
    else
        written += snprintf(buf + written, (size_t)(buflen - written), "]");
    return written;
}

/* Read a feed_forward_length value: scalar or array of scalars.
 * Returns the max value in the array (or the scalar value).
 * This handles Gemma-3n E2B models where feed_forward_length is an array
 * [8192, 8192, ...] rather than a single scalar. */
static uint64_t read_ffn_length(reader_t *r, uint32_t vtype) {
    if (vtype == GGUF_META_ARRAY) {
        uint32_t arr_type = read_u32(r);
        uint64_t arr_len  = read_u64(r);
        uint64_t max_val = 0;
        for (uint64_t i = 0; i < arr_len; i++) {
            uint64_t v = skip_meta_value(r, arr_type, NULL);
            if (v > max_val) max_val = v;
        }
        return max_val;
    }
    return skip_meta_value(r, vtype, NULL);
}

static uint64_t skip_meta_value(reader_t *r, uint32_t vtype, int *is_numeric) {
    if (is_numeric) *is_numeric = 1;
    switch (vtype) {
        case GGUF_META_UINT8:   return read_u8(r);
        case GGUF_META_INT8:    return (uint64_t)(int64_t)(int8_t)read_u8(r);
        case GGUF_META_UINT16:  return read_u16(r);
        case GGUF_META_INT16:   return (uint64_t)(int64_t)(int16_t)read_u16(r);
        case GGUF_META_UINT32:  return read_u32(r);
        case GGUF_META_INT32:   return (uint64_t)(int64_t)read_i32(r);
        case GGUF_META_UINT64:  return read_u64(r);
        case GGUF_META_INT64:   return read_u64(r);
        /* is_numeric is optional: --list-kv's array formatter and every
         * array-element read pass NULL. Writing through it unconditionally
         * was a guaranteed SIGSEGV on the first FLOAT32/64/STRING element of
         * any ARRAY metadata value (e.g. tokenizer.ggml.scores). */
        case GGUF_META_FLOAT32: { read_f32(r); if (is_numeric) *is_numeric = 0; return 0; }
        case GGUF_META_FLOAT64: { r->pos += 8; if (is_numeric) *is_numeric = 0; return 0; }
        case GGUF_META_BOOL:    return read_u8(r);
        case GGUF_META_STRING:  { read_gguf_string(r); if (is_numeric) *is_numeric = 0; return 0; }
        case GGUF_META_ARRAY: {
            if (is_numeric) *is_numeric = 0;
            uint32_t arr_type = read_u32(r);
            uint64_t arr_len  = read_u64(r);
            int dummy;
            for (uint64_t i = 0; i < arr_len; i++) {
                skip_meta_value(r, arr_type, &dummy);
            }
            return 0;
        }
        default:
            fprintf(stderr, "Unknown GGUF metadata type: %u\n", vtype);
            exit(1);
    }
}

/* Warn when a config key is skipped due to unexpected vtype.
 * Call this instead of bare skip_meta_value() when the else-branch
 * of a vtype check silently drops a value that SHOULD have been read. */
static void skip_meta_value_warn(reader_t *r, uint32_t vtype, const char *key_name) {
    int dummy;
    fprintf(stderr, "WARNING: key \"%s\" has unexpected GGUF type %u, skipping (value may be incorrect)\n",
            key_name, vtype);
    skip_meta_value(r, vtype, &dummy);
}

/* RoPE scaling type string -> enum (matches llama.cpp's LLAMA_ROPE_SCALING_TYPE_*).
 * 0=none, 1=linear, 2=yarn, 3=longrope. Unrecognized strings default to
 * linear, matching llama.cpp's behavior for forward-compatibility. */
static int parse_rope_scaling_type(reader_t *r, uint32_t vtype) {
    if (vtype != GGUF_META_STRING) { int dummy; skip_meta_value(r, vtype, &dummy); return 1; }
    gguf_str_t s = read_gguf_string(r);
    if (s.len == 4 && memcmp(s.str, "none", 4) == 0) return 0;
    if (s.len == 6 && memcmp(s.str, "linear", 6) == 0) return 1;
    if (s.len == 4 && memcmp(s.str, "yarn", 4) == 0) return 2;
    if (s.len == 8 && memcmp(s.str, "longrope", 8) == 0) return 3;
    return 1;
}

/* Forward declarations for split mmap helpers */
static int mmap_one_file(split_mmap_t *s, const char *path);
static int split_path_prefix(char *prefix, size_t maxlen, const char *split_path);
static void split_path_build(char *path, size_t maxlen, const char *prefix, int split_no, int split_count);

int mmap_file(model_t *m, const char *path) {
    /* Store path for split derivation later */
    strncpy(m->first_split_path, path, sizeof(m->first_split_path) - 1);
    m->first_split_path[sizeof(m->first_split_path) - 1] = '\0';

    /* .ffug = pre-processed big-endian swap (GGUF backwards) -- skip runtime swap */
    size_t plen = strlen(path);
    if (plen >= 5 && strcmp(path + plen - 5, ".ffug") == 0) {
        m->be_preprocessed = 1;
    }

    /* Mmap as split 0 */
    if (mmap_one_file(&m->splits[0], path) != 0) return -1;

    /* Backward compat: legacy fields point to split 0 */
    m->mmap_addr = m->splits[0].mmap_addr;
    m->mmap_size = m->splits[0].mmap_size;
#ifdef _WIN32
    m->file_handle = m->splits[0].file_handle;
    m->map_handle  = m->splits[0].map_handle;
#elif !defined(PICOLM_DOS)
    m->fd = m->splits[0].fd;
#endif
    m->n_splits = 1;

    prepare_mmap(m->mmap_addr, m->mmap_size);
    return 0;
}


/* ================================================================
 * Split GGUF support
 * ================================================================
 *
 * GGUF split files use the naming convention:
 *   <prefix>-NNNNN-of-NNNNN.gguf  (1-based, zero-padded to 5 digits)
 *
 * Each split is a complete, valid GGUF file. Only the first split
 * (index 0) contains full metadata. Tensor offsets are per-file.
 */

#define MAX_SPLIT_FILES 64

/* Extract the prefix from a split file path.
 * Pattern: <prefix>-DDDDD-of-DDDDD.gguf (e.g. "/path/model-Q4_0-split-00001-of-00003.gguf")
 * Returns the prefix part (everything before "-DDDDD-of-").
 * Returns 1 on success, 0 on failure (path doesn't match split convention). */
static int split_path_prefix(char *prefix, size_t maxlen, const char *split_path) {
    size_t plen = strlen(split_path);
    /* Suffix is: -DDDDD-of-DDDDD.gguf = 20 chars. Minimum total path: 24 chars. */
    if (plen < 24) return 0;

    const char *suf = split_path + plen - 20;
    /* Must end with .gguf */
    if (strcmp(suf + 15, ".gguf") != 0) return 0;
    /* First char must be dash */
    if (suf[0] != '-') return 0;
    /* DDDDD-of-DDDDD: positions 1-5 are digits, 6-9 are "-of-", 10-14 are digits */
    for (int i = 1; i <= 5; i++) {
        if (suf[i] < '0' || suf[i] > '9') return 0;
    }
    if (suf[6] != '-' || suf[7] != 'o' || suf[8] != 'f' || suf[9] != '-') return 0;
    for (int i = 10; i <= 14; i++) {
        if (suf[i] < '0' || suf[i] > '9') return 0;
    }

    size_t plen2 = (size_t)(suf - split_path);
    if (plen2 >= maxlen) return 0;
    memcpy(prefix, split_path, plen2);
    prefix[plen2] = '\0';
    return 1;
}

/* Construct a split file path from prefix, split_no (0-based), and split_count. */
static void split_path_build(char *path, size_t maxlen, const char *prefix, int split_no, int split_count) {
    /* Suffix "-NNNNN-of-NNNNN.gguf" is exactly 18 chars */
    if (maxlen < 19) { path[0] = '\0'; return; }
    int plen = snprintf(path, maxlen, "%s", prefix);
    snprintf(path + plen, maxlen - (size_t)plen, "-%05d-of-%05d.gguf", split_no + 1, split_count);
}

/* Mmap a single split file into a split_mmap_t struct. */
static int mmap_one_file(split_mmap_t *s, const char *path) {
#ifdef _WIN32
    HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                            OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ERROR: cannot open model file '%s': %s\n",
                path, GetLastError() > 0 ? "file not found or access denied" : "unknown error");
        return -1;
    }
    LARGE_INTEGER fsize;
    GetFileSizeEx(fh, &fsize);
    s->mmap_size = (size_t)fsize.QuadPart;
    HANDLE mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mh) {
        fprintf(stderr, "ERROR: cannot map model file '%s' into memory\n", path);
        CloseHandle(fh);
        return -1;
    }
    void *addr = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!addr) {
        fprintf(stderr, "ERROR: cannot view mapped model file '%s'\n", path);
        CloseHandle(mh);
        CloseHandle(fh);
        return -1;
    }
    s->mmap_addr  = addr;
    s->file_handle = fh;
    s->map_handle  = mh;
#elif defined(PICOLM_DOS)
    /* DOS: no mmap, load entire file into malloc'd memory */
    FILE *f = fopen(path, "rb");
    if (!f) {
        fprintf(stderr, "ERROR: cannot open model file '%s': %s\n", path, strerror(errno));
        return -1;
    }
    fseek(f, 0, SEEK_END);
    long fsize = ftell(f);
    fseek(f, 0, SEEK_SET);
    s->mmap_size = (size_t)fsize;
    void *buf = malloc(s->mmap_size);
    if (!buf || fread(buf, 1, s->mmap_size, f) != s->mmap_size) {
        fprintf(stderr, "ERROR: failed to read model file '%s': %s\n", path, strerror(errno));
        fclose(f);
        free(buf);
        return -1;
    }
    fclose(f);
    s->mmap_addr = buf;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) {
        fprintf(stderr, "ERROR: cannot open model file '%s': %s\n", path, strerror(errno));
        return -1;
    }
    /* Get file size: prefer fstat, but fall back to lseek on platforms where
     * fstat returns garbage (e.g. iPhoneOS 1 on original iPhone, where
     * st_size is a 7.6-exabyte nonsense value that truncates to 0 on 32-bit). */
    struct stat st;
    fstat(fd, &st);
    off_t fsize = st.st_size;
    if (fsize < 0) {
        fprintf(stderr, "ERROR: cannot stat model file '%s': %s\n", path, strerror(errno));
        close(fd);
        return -1;
    }
#if defined(__SIZEOF_SIZE_T__) && __SIZEOF_SIZE_T__ < 8
    /* On 32-bit platforms, size_t is 32-bit. Files larger than ~4 GB
     * cannot be mmap'd and will silently truncate, causing misleading
     * "corruption" errors later. Reject them early.
     * Use uintmax_t to avoid sign-wrap when off_t is also 32-bit. */
    if ((uintmax_t)fsize > (uintmax_t)SIZE_MAX) {
        fprintf(stderr, "ERROR: model file '%s' is %lld bytes, which exceeds the 32-bit address space limit (~4 GB). "
                "Use a smaller quantization or a 64-bit OS.\n", path, (long long)fsize);
        close(fd);
        return -1;
    }
#endif
    s->mmap_size = (size_t)fsize;
    if (s->mmap_size == 0) {
        off_t off = lseek(fd, 0, SEEK_END);
        if (off > 0) {
            lseek(fd, 0, SEEK_SET);
#if defined(__SIZEOF_SIZE_T__) && __SIZEOF_SIZE_T__ < 8
            if ((uintmax_t)off > (uintmax_t)SIZE_MAX) {
                fprintf(stderr, "ERROR: model file '%s' is %lld bytes (lseek), exceeds 32-bit limit.\n",
                        path, (long long)off);
                close(fd);
                return -1;
            }
#endif
            s->mmap_size = (size_t)off;
        }
    }
    /* PROT_READ only: PROT_WRITE causes COW fault storms over CIFS/NFS on
     * large models (see 9c1b3a5). PPC big-endian needs write access for the
     * in-place byte-swap loop; it uses mprotect() around the swap region. */
    void *addr = mmap(NULL, s->mmap_size, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) {
        /* Fallback: some platforms (e.g. iPhoneOS 1) have broken file-backed
         * mmap. Load entire file into malloc'd memory instead. */
        void *buf = malloc(s->mmap_size);
        if (buf && s->mmap_size > 0) {
            size_t total = 0;
            while (total < s->mmap_size) {
                ssize_t n = read(fd, (char*)buf + total, s->mmap_size - total);
                if (n <= 0) break;
                total += (size_t)n;
            }
            close(fd);
            if (total == s->mmap_size) {
                fprintf(stderr, "WARN: mmap failed (%s), using malloc+read fallback for '%s'\n",
                        strerror(errno), path);
                s->mmap_addr = buf;
                s->fd = -1; /* signal: malloc'd, not mmap'd */
                return 0;
            }
            free(buf);
        }
        fprintf(stderr, "ERROR: cannot map model file '%s': %s\n", path, strerror(errno));
        close(fd);
        return -1;
    }
    s->mmap_addr = addr;
    s->fd = fd;
#endif
    return 0;
}

/* Unmap a single split file. */
void munmap_one_file(split_mmap_t *s) {
    if (!s->mmap_addr) return;
#ifdef _WIN32
    UnmapViewOfFile(s->mmap_addr);
    CloseHandle(s->map_handle);
    CloseHandle(s->file_handle);
#elif defined(PICOLM_DOS)
    free(s->mmap_addr);
#else
    if (s->fd >= 0) {
        /* Normal mmap path */
        munmap(s->mmap_addr, s->mmap_size);
        close(s->fd);
    } else {
        /* malloc+read fallback (broken mmap platforms like iPhoneOS 1) */
        free(s->mmap_addr);
    }
#endif
    s->mmap_addr = NULL;
}

/* ---- Tensor listing ---- */

const char *gguf_type_name(uint32_t type) {
    switch (type) {
        case 0:  return "f32";
        case 1:  return "f16";
        case 2:  return "q4_0";
        case 3:  return "q4_1";
        case 6:  return "q5_0";
        case 7:  return "q5_1";
        case 8:  return "q8_0";
        case 9:  return "q8_1";
        case 10: return "q2_k";
        case 11: return "q3_k";
        case 12: return "q4_k";
        case 13: return "q5_k";
        case 14: return "q6_k";
        case 15: return "q8_k";
        case 16: return "iq2_xxs";
        case 17: return "iq2_xs";
        case 18: return "iq3_xxs";
        case 218: return "iq3_xxs_r4";
        case 223: return "iq4_xs_r8";
        case 210: return "q2_k_r4";
        case 19: return "iq1_s";
        case 20: return "iq4_nl";   /* GGML_TYPE_IQ4_NL (was mislabeled iq4_xxs) */
        case 21: return "iq3_s";
        case 22: return "iq2_s";
        case 23: return "iq4_xs";
        case 24: return "i8";       /* GGML_TYPE_I8 */
        case 25: return "i16";      /* GGML_TYPE_I16 */
        case 26: return "i32";      /* GGML_TYPE_I32 */
        case 27: return "i64";      /* GGML_TYPE_I64 */
        case 28: return "f64";      /* GGML_TYPE_F64 */
        case 29: return "iq1_m";    /* GGML_TYPE_IQ1_M */
        case 30: return "bf16";
        case 31: return "q4_0_4_4";
        case 32: return "q4_0_4_8";
        case 33: return "q4_0_8_8";
        case 34: return "q4i_0_8_8";
        case 35: return "tq1_0";
        case 36: return "tq2_0";
        case 37: return "mxfp4";  /* historical/mislabelled: real MXFP4 is 39 */
        case 38: return "q8_4";
        case 39: return "mxfp4";  /* GGML_TYPE_MXFP4 (mainline & ik_llama) */
        case 40: return "nvfp4";  /* GGML_TYPE_NVFP4 (mainline, not in ik branch) */
        case 41: return "q1_0";  /* GGML_TYPE_Q1_0_G128 (Bonsai) / GGML_TYPE_Q1_0 (mainline) */
        case 42: return "q2_0";  /* GGML_TYPE_Q2_0 */
        case 43: return "f8_e4m3";  /* GGML_TYPE_F8_E4M3 (mainline) */
        case 133: return "q6_0";
        /* ik_llama repacked types */
        case 202: return "q4_0_r8";
        case 203: return "q8_0_r8";
        case 208: return "q8_0_r8";  /* also 208 in some GGUFs */
        case 212: return "q4_k_r4";
        case 213: return "q5_k_r4";
        case 214: return "q6_k_r4";
        case 137: return "iq2_k";
        case 138: return "iq3_k";
        case 337: return "iq2_k_r4";
        case 338: return "iq3_k_r4";
        case 139: return "iq4_k";
        case 339: return "iq4_k_r4";
        case 340: return "iq5_k_r4";
        case 140: return "iq5_k";
        case 141: return "iq6_k";
        case 220: return "iq4_nl_r4";
        case 399: return "q8_k_r8";
        default: return "unknown";
    }
}

/* Scan Q8_0 tensor data for -128 bytes (PICOLM_SCAN_NEG128=1).
 * Returns total number of -128 bytes found, -1 on error.
 * Scans the GGUF file directly using the tensor metadata. */
#if !defined(_WIN32) && !defined(PICOLM_DOS)
int model_scan_neg128(const char *path) {
    uint8_t *addr = NULL;
    size_t fsize = 0;
    int rc = -1;
    int neg128_count = 0;
    int q8_element_count = 0;
    int fd = -1;
    const int q8block = 34; /* sizeof(block_q8_0) */
    const int q8vals = 32;

    fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "ERROR: cannot open '%s': %s\n", path, strerror(errno)); return -1; }
    { struct stat st;
      if (fstat(fd, &st) >= 0) fsize = (size_t)st.st_size;
    }
    addr = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (!addr || addr == (void*)-1) { fprintf(stderr, "ERROR: cannot map '%s'\n", path); goto out; }

    reader_t r = { .data = addr, .pos = 0, .size = fsize };
    uint32_t magic = read_u32(&r);
    if (magic != GGUF_MAGIC) { fprintf(stderr, "Not a GGUF\n"); goto out; }
    uint32_t version = read_u32(&r);
    uint64_t n_tensors = read_u64(&r);
    uint64_t n_metadata = read_u64(&r);
    for (uint64_t i = 0; i < n_metadata; i++) {
        read_gguf_string(&r); /* key */
        uint32_t t = read_u32(&r);
        int dummy;
        skip_meta_value(&r, t, &dummy);
    }
    for (uint64_t i = 0; i < n_tensors; i++) {
        gguf_str_t name = read_gguf_string(&r);
        uint32_t n_dims = read_u32(&r);
        uint64_t dims[4] = {0};
        for (uint32_t d = 0; d < n_dims; d++) dims[d] = read_u64(&r);
        uint32_t type = read_u32(&r);
        uint64_t offset = read_u64(&r);
        if (version == 1) offset *= 4;

        if (type == GGUF_TYPE_Q8_0) {
            uint64_t total_elements = 1;
            for (uint32_t d = 0; d < n_dims; d++) total_elements *= dims[d];
            uint64_t n_blocks = total_elements / q8vals;
            uint8_t *tensor_base = addr + offset;
            size_t tensor_end = (size_t)tensor_base + (size_t)n_blocks * q8block;
            if (tensor_base < addr || tensor_end > addr + fsize) {
                fprintf(stderr, "SCAN: tensor out of bounds (offset=%lu, blocks=%lu, fsize=%zu)\n",
                        (unsigned long)offset, (unsigned long)n_blocks, fsize);
                continue;
            }
            for (uint64_t b = 0; b < n_blocks; b++) {
                int8_t *qs = (int8_t *)(tensor_base + (size_t)b * q8block + 2);
                for (int j = 0; j < q8vals; j++) {
                    if (qs[j] == -128) neg128_count++;
                    q8_element_count++;
                }
            }
        }
    }

    rc = neg128_count;
out:
    if (addr && addr != MAP_FAILED) munmap(addr, fsize);
    if (fd >= 0) close(fd);
    return rc;
}
#else
/* DOS: mmap is not available; scan not supported (debug utility only). */
int model_scan_neg128(const char *path) { (void)path; return 0; }
#endif

int model_list_tensors(const char *path) {
    uint8_t *addr = NULL;
    size_t fsize = 0;
    char *buf = NULL;
    int rc = -1;
#ifdef _WIN32
    HANDLE fh = INVALID_HANDLE_VALUE;
    HANDLE mh = NULL;
#else
    int fd = -1;
#endif

#ifdef _WIN32
    fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL,
                     OPEN_EXISTING, FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ERROR: cannot open model file '%s'\n", path);
        return -1;
    }

    { LARGE_INTEGER ls;
      GetFileSizeEx(fh, &ls);
      fsize = (size_t)ls.QuadPart; }

    mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL);
    if (!mh) {
        fprintf(stderr, "ERROR: cannot map model file '%s' into memory\n", path);
        goto out;
    }

    addr = MapViewOfFile(mh, FILE_MAP_READ, 0, 0, 0);
    if (!addr) {
        fprintf(stderr, "ERROR: cannot view mapped model file '%s'\n", path);
        goto out;
    }
#elif defined(PICOLM_DOS)
    {
        FILE *f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "ERROR: cannot open model file '%s': %s\n", path, strerror(errno)); return -1; }
        fseek(f, 0, SEEK_END);
        fsize = (size_t)ftell(f);
        fseek(f, 0, SEEK_SET);
        addr = malloc(fsize);
        if (!addr || fread(addr, 1, fsize, f) != fsize) {
            fprintf(stderr, "ERROR: failed to read model file '%s'\n", path);
            addr = NULL; fclose(f); goto out;
        }
        fclose(f);
    }
#else
    fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "ERROR: cannot open model file '%s': %s\n", path, strerror(errno)); return -1; }

    { struct stat st;
      off_t off;
      if (fstat(fd, &st) >= 0) fsize = (size_t)st.st_size;
      else fsize = 0;
      if (fsize == 0) {
          off = lseek(fd, 0, SEEK_END);
          if (off > 0) { lseek(fd, 0, SEEK_SET); fsize = (size_t)off; }
      }
      addr = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
      if (addr == MAP_FAILED) {
          fprintf(stderr, "ERROR: cannot map model file '%s': %s\n", path, strerror(errno));
          addr = NULL; goto out;
      } }
#endif

    reader_t r = { .data = addr, .pos = 0, .size = fsize };

    { uint32_t magic = read_u32(&r);
      if (magic != GGUF_MAGIC) {
          fprintf(stderr, "ERROR: '%s' is not a valid GGUF file (bad magic 0x%08X)\n", path, magic);
          goto out;
      } }

    uint32_t version = read_u32(&r);
    if (version < 2 || version > 3) {
        fprintf(stderr, "ERROR: '%s' has unsupported GGUF version %u (need v2 or v3)\n", path, version);
        goto out;
    }
    uint64_t n_tensors = read_u64(&r);
    uint64_t n_metadata = read_u64(&r);

    /* Skip metadata, but remember where the table starts (the split-GGUF note
     * below needs a second pass over the same key/value stream). */
    uint64_t split_count = 0, split_tensors = 0;
    for (uint64_t i = 0; i < n_metadata; i++) {
        gguf_str_t key = read_gguf_string(&r);
        uint32_t vtype = read_u32(&r);
        int dummy;
        if (key.len == 11 && memcmp(key.str, "split.count", 11) == 0) {
            split_count = skip_meta_value(&r, vtype, &dummy);
            continue;
        }
        if (key.len == 19 && memcmp(key.str, "split.tensors.count", 19) == 0) {
            split_tensors = skip_meta_value(&r, vtype, &dummy);
            continue;
        }
        skip_meta_value(&r, vtype, &dummy);
    }

    /*
     * Build the entire output (GGUF header + tensor table) into a buffer,
     * then write it in a single fwrite() to avoid the "bit-bang"
     * one-write-per-line problem when stdout is redirected to a slow
     * destination (e.g. network share).
     */
    /* Buffer sizing: static header ~1.1KB + n_tensors * 112 bytes/line
     * (the %-52s %-20s %-16s %-12s %u\n format never exceeds 112 bytes).
     * The old 96-byte estimate was too small, silently truncating the
     * tensor list for larger models (APPEND drops lines on overflow). */
    { size_t buf_size = 1280 + n_tensors * 112 + 256;
      buf = malloc(buf_size);
      if (!buf) {
          fprintf(stderr, "ERROR: out of memory\n");
          goto out;
      }

      size_t pos = 0;
      /* Safe append macro: clamps on truncation. Supports zero or more variadic args. */
      #ifdef __clang__
#pragma clang diagnostic push
#pragma clang diagnostic ignored "-Wgnu-zero-variadic-macro-arguments"
#endif
      #define APPEND(fmt, ...) do {                                          \
          int _r = snprintf(buf + pos, buf_size - pos, fmt, ##__VA_ARGS__);  \
          if (_r > 0) pos += (size_t)_r < (buf_size - pos) ? (size_t)_r : 0; \
      } while (0)

      /* Split GGUFs: shard 0 of a 5-way split typically holds ONLY metadata
       * (split.count / split.tensors.count) and has n_tensors == 0, so listing
       * the first shard alone prints an empty table -- which is how the
       * DeepSeek-V4.1 inventory was lost once already. Say so explicitly
       * instead of printing "0 tensors" as if the file were empty.
       * (split.count is usually U16, so read it during the main pass above
       * rather than through a second, type-fragile scan.) */
      {
          uint64_t sc = split_count, stc = split_tensors;
          if (sc == 0 && stc == 0) {
              /* Fall back to the filename convention "<base>-NNNNN-of-MMMMM.gguf". */
              const char *dash_of = strstr(path, "-of-");
              if (dash_of) {
                  const char *q = dash_of;
                  while (q > path && q[-1] >= '0' && q[-1] <= '9') q--;
                  if (dash_of - q == 5) sc = (uint64_t)atoi(dash_of + 4);
              }
          }
          if (sc > 1) {
              APPEND("# split GGUF: shard 1 of %" PRIu64 ", %" PRIu64
                     " tensors across all shards, %" PRIu64 " in this one.\n",
                     sc, stc, n_tensors);
              APPEND("%s", "# Sibling-shard tensor names are NOT listed here. To inventory a\n");
              APPEND("%s", "# split model, load it with PicoLM (it maps every shard) or list a\n");
              APPEND("%s", "# shard that actually holds tensors.\n\n");
          }
      }
      APPEND("GGUF v%u: %" PRIu64 " metadata entries, %" PRIu64 " tensors\n\n",
             version, n_metadata, n_tensors);
      APPEND("%-52s %-20s %-16s %-12s %s\n",
             "Name", "ne[] (raw GGUF order)", "matmul(n,d)", "Type", "Type ID");
      APPEND("%-52s %-20s %-16s %-12s %s\n",
             "----", "-------------------", "------------", "----", "-------");
      APPEND("%s", "NOTE: ne[] is printed in RAW GGUF order (dims innermost-first, exactly as\n");
      APPEND("%s", "  stored). ne[0] is the contiguous row length; ne[1] is the row count.\n");
      APPEND("%s", "  This is the SAME order as --list-tensors' output for every rank, and the\n");
      APPEND("%s", "  same order ggml prints. It is NOT the [out x in] math convention.\n");
      APPEND("%s", "\n");
      APPEND("%s", "matmul(out, x, W, n, d, type) reads d rows of n elements, so for a 2-D\n");
      APPEND("%s", "  weight  n = ne[0] (input length),  d = ne[1] (output length).\n");
      APPEND("%s", "  Passing them the other way round silently produces a wrong-shaped result:\n");
      APPEND("%s", "  always cross-check against the matmul(n,d) column below.\n");
      APPEND("%s", "  Tensors with rank != 2 have no single n,d and show '-' (slice them first).\n");
      APPEND("%s", "\n");

      for (uint64_t i = 0; i < n_tensors; i++) {
          gguf_str_t name = read_gguf_string(&r);
          uint32_t n_dims = read_u32(&r);
          uint64_t dims[4] = {0};
          for (uint32_t d = 0; d < n_dims; d++) dims[d] = read_u64(&r);
          uint32_t type = read_u32(&r);
          (void)read_u64(&r); /* offset */

          char nbuf[56];
          size_t nlen = name.len < sizeof(nbuf) ? name.len : sizeof(nbuf);
          memcpy(nbuf, name.str, nlen);
          nbuf[nlen] = '\0';
          if (name.len >= sizeof(nbuf)) {
              nbuf[nlen-4] = '.'; nbuf[nlen-3] = '.'; nbuf[nlen-2] = '.';
          }

          /* GGUF stores dims INNERMOST-FIRST, which is exactly ggml's ne[] order:
           *   dims[0] = innermost (contiguous, = row length for a 2-D weight)
           *   dims[1] = next up          (= row count for a 2-D weight)
           * We print ne[] verbatim, for EVERY rank, so the listing matches ggml
           * and the GGUF spec. The previous code printed 2-D tensors transposed
           * as [out x in] while printing 3-D tensors in raw order, which made the
           * table self-inconsistent and led directly to a matmul(n,d) mix-up.
           *
           * The matmul column spells out the argument order for 2-D weights:
           *   matmul(out, x, W, n, d) reads d rows of n elements =>
           *   n = ne[0] (input length), d = ne[1] (output length).
           * For attn_q with ne = {4096, 8192}: n=4096, d=8192.
           * Note this is the REVERSE of the "[out x in]" math convention. */
          char dstr[40];
          {
              char *dp = dstr;
              int drem = (int)(sizeof(dstr) - 1);
              int n = snprintf(dp, (size_t)drem + 1, "%" PRIu64, dims[0]);
              if (n > 0 && n < drem) { dp += n; drem -= n; } else drem = 0;
              for (uint32_t d = 1; d < n_dims && drem > 1; d++) {
                  n = snprintf(dp, (size_t)drem + 1, ",%" PRIu64, dims[d]);
                  if (n > 0 && n < drem) { dp += n; drem -= n; } else { drem = 0; break; }
              }
              if (drem > 0) *dp = '\0';
              else dstr[sizeof(dstr) - 1] = '\0';
          }

          /* matmul(n,d) is only meaningful for a single 2-D weight matrix. */
          char mstr[32];
          if (n_dims == 2) {
              snprintf(mstr, sizeof(mstr), "n=%" PRIu64 ",d=%" PRIu64, dims[0], dims[1]);
          } else if (n_dims == 1) {
              snprintf(mstr, sizeof(mstr), "%s", "vector");
          } else {
              snprintf(mstr, sizeof(mstr), "%s", "-");
          }

          APPEND("%-52s %-20s %-16s %-12s %u\n",
                 nbuf, dstr, mstr, gguf_type_name(type), type);
      }
#ifdef __clang__
#pragma clang diagnostic pop
#endif
      #undef APPEND

      fwrite(buf, 1, pos, stdout);
      fflush(stdout);
    }

    rc = 0;
out:
    free(buf);
#ifdef _WIN32
    if (addr) UnmapViewOfFile(addr);
    if (mh) CloseHandle(mh);
    if (fh != INVALID_HANDLE_VALUE) CloseHandle(fh);
#elif defined(PICOLM_DOS)
    if (addr) free(addr);
#else
    if (addr) munmap(addr, fsize);
    if (fd >= 0) close(fd);
#endif
    return rc;
}

/* ---- GGUF tensor dump (raw file bytes -> dequantized floats) ---- */

/*
 * model_dump_tensor(): print the first `n_show` elements of `n_rows` rows of a
 * named tensor, dequantized from the RAW file bytes with PicoLM's own
 * dequantize_row().
 *
 * This is the big-endian debugging workhorse: unlike the runtime tensors, it
 * shows exactly what is in the file, with NO big-endian F16-scale swap applied.
 * Comparing the same tensor between a LE host (correct output) and a BE host
 * isolates a byte-swap bug from an inference bug immediately.
 *
 * CLI: --dump-tensor name[:row[:nrows[:nelem]]]
 * Env: PICOLM_DUMP_TENSOR=same syntax (dumped right after model load)
 *
 * Returns 0 on success.
 */
int model_dump_tensor(const char *path, const char *spec) {
    if (!path || !spec) return -1;

    char tname[256];
    long row0 = 0, nrows = 1, nelem = 8;
    {
        const char *c1 = strchr(spec, ':');
        size_t tlen = c1 ? (size_t)(c1 - spec) : strlen(spec);
        if (tlen >= sizeof(tname)) tlen = sizeof(tname) - 1;
        memcpy(tname, spec, tlen);
        tname[tlen] = '\0';
        if (c1) {
            row0 = strtol(c1 + 1, NULL, 10);
            const char *c2 = strchr(c1 + 1, ':');
            if (c2) {
                nrows = strtol(c2 + 1, NULL, 10);
                const char *c3 = strchr(c2 + 1, ':');
                if (c3) nelem = strtol(c3 + 1, NULL, 10);
            }
        }
    }
    if (nrows <= 0) nrows = 1;
    if (nelem < 0) nelem = 0;

#ifdef _WIN32
    fprintf(stderr, "ERROR: --dump-tensor is not supported on Windows builds\n");
    (void)path;
    return -1;
#elif defined(PICOLM_DOS)
    fprintf(stderr, "ERROR: --dump-tensor is not supported on DOS builds\n");
    return -1;
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "ERROR: cannot open '%s': %s\n", path, strerror(errno)); return -1; }

    size_t fsize = 0;
    { struct stat st;
      if (fstat(fd, &st) >= 0) fsize = (size_t)st.st_size; }
    if (fsize == 0) { close(fd); fprintf(stderr, "ERROR: empty model file\n"); return -1; }

    uint8_t *addr = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
    if (addr == MAP_FAILED) { close(fd); fprintf(stderr, "ERROR: cannot map '%s'\n", path); return -1; }

    reader_t r = { .data = addr, .pos = 0, .size = fsize };
    int rc = -1;
    uint8_t *buf = NULL;

    uint32_t magic = read_u32(&r);
    if (magic != GGUF_MAGIC) { fprintf(stderr, "ERROR: not a GGUF file\n"); goto out; }
    uint32_t version = read_u32(&r);
    uint64_t n_tensors = read_u64(&r);
    uint64_t n_metadata = read_u64(&r);

    uint64_t alignment = 32;
    for (uint64_t i = 0; i < n_metadata; i++) {
        gguf_str_t key = read_gguf_string(&r);
        uint32_t vtype = read_u32(&r);
        size_t vpos = r.pos;
        int dummy = 0;
        skip_meta_value(&r, vtype, &dummy);
        if (key.len == 22 && !memcmp(key.str, "general.alignment", 17 + 5)) {
            if (vtype == 4) { uint32_t a = 0; memcpy(&a, addr + vpos, 4);
                              alignment = GGUF_LE32(a); }
            else if (vtype == 10) { uint64_t a = 0; memcpy(&a, addr + vpos, 8);
                                    alignment = GGUF_LE64(a); }
        }
    }

    int found = 0;
    uint64_t t_offset = 0, t_ne0 = 0, t_ne1 = 1;
    uint32_t t_type = 0, t_ndim = 0;

    for (uint64_t i = 0; i < n_tensors; i++) {
        gguf_str_t name = read_gguf_string(&r);
        uint32_t n_dims = read_u32(&r);
        uint64_t dims[4] = {0, 0, 0, 0};
        for (uint32_t d = 0; d < n_dims && d < 4; d++) dims[d] = read_u64(&r);
        uint32_t type = read_u32(&r);
        uint64_t offset = read_u64(&r);
        if (version == 1) offset *= 4;

        if (!found && name.len == strlen(tname) && !memcmp(name.str, tname, name.len)) {
            found = 1;
            t_offset = offset;
            t_type = type;
            t_ndim = n_dims;
            t_ne0 = dims[0];
            t_ne1 = (n_dims >= 2) ? dims[1] : 1;
            for (uint32_t d = 2; d < n_dims && d < 4; d++) t_ne1 *= dims[d];
        }
    }

    if (!found) {
        fprintf(stderr, "ERROR: tensor '%s' not found in '%s'\n", tname, path);
        goto out;
    }

    {
        /* Tensor data begins after the tensor-info table, padded to alignment. */
        uint64_t base = (r.pos + alignment - 1) & ~(alignment - 1);
        size_t n = (size_t)t_ne0;

        size_t bpr = 0;
        switch ((gguf_type_t)t_type) {
            case GGUF_TYPE_F32:  bpr = n * 4; break;
            case GGUF_TYPE_F16:  bpr = n * 2; break;
            case GGUF_TYPE_BF16: bpr = n * 2; break;
            case GGUF_TYPE_Q8_0: bpr = n / 32 * sizeof(block_q8_0); break;
            case GGUF_TYPE_Q4_0: bpr = n / 32 * sizeof(block_q4_0); break;
            case GGUF_TYPE_Q4_1: bpr = n / 32 * sizeof(block_q4_1); break;
            case GGUF_TYPE_Q5_0: bpr = n / 32 * sizeof(block_q5_0); break;
            case GGUF_TYPE_Q5_1: bpr = n / 32 * sizeof(block_q5_1); break;
            case GGUF_TYPE_Q2_K: bpr = n / 256 * sizeof(block_q2_K); break;
            case GGUF_TYPE_Q3_K: bpr = n / 256 * sizeof(block_q3_K); break;
            case GGUF_TYPE_Q4_K: bpr = n / 256 * sizeof(block_q4_K); break;
            case GGUF_TYPE_Q5_K: bpr = n / 256 * sizeof(block_q5_K); break;
            case GGUF_TYPE_Q6_K: bpr = n / 256 * sizeof(block_q6_K); break;
            case GGUF_TYPE_IQ6_K: bpr = n / 256 * sizeof(block_iq6_k); break;
            case GGUF_TYPE_IQ5_K: bpr = n / 256 * sizeof(block_iq5_k); break;
            case GGUF_TYPE_IQ5_K_R4: bpr = n / 256 * sizeof(block_iq5_k_r4) / 4; break;
            case GGUF_TYPE_Q6_0: bpr = n / 32 * sizeof(block_q6_0); break;
            case GGUF_TYPE_IQ4_NL: bpr = n / 32 * sizeof(block_iq4_nl); break;
            case GGUF_TYPE_MXFP4:  bpr = n / 32 * sizeof(block_mxfp4); break;
            case GGUF_TYPE_Q2_0: bpr = n / 128 * sizeof(block_q2_0); break;
            case GGUF_TYPE_Q1_0: bpr = n / 128 * sizeof(block_q1_0); break;
            case GGUF_TYPE_IQ3_XXS:   bpr = n / 256 * sizeof(block_iq3_xxs); break;
            case GGUF_TYPE_Q5_K_R4:    bpr = n / 256 * sizeof(block_q5_k_r4) / 4; break;
            /* R4/R8: bpr is the per-row share of one interleaved group. */
            case GGUF_TYPE_IQ3_XXS_R4: bpr = n / 256 * sizeof(block_iq3_xxs_r4) / 4; break;
            case GGUF_TYPE_IQ4_XS_R8:  bpr = n / 256 * sizeof(block_iq4_xs_r8) / 8; break;
            default:
                fprintf(stderr, "ERROR: --dump-tensor: unsupported type %u (%s)\n",
                        t_type, gguf_type_name((gguf_type_t)t_type));
                goto out;
        }

        uint64_t need = base + t_offset + (uint64_t)bpr * (uint64_t)(row0 + nrows);
        if ((size_t)need > fsize) {
            fprintf(stderr, "ERROR: --dump-tensor: tensor exceeds file size\n");
            goto out;
        }

        buf = (uint8_t *)malloc(n * sizeof(float));
        if (!buf) { fprintf(stderr, "ERROR: out of memory\n"); goto out; }
        float *f = (float *)buf;

        fprintf(stderr, "DUMP tensor '%s' ne0=%" PRIu64 " ne1=%" PRIu64
                        " type=%s(%u) file_off=%" PRIu64 " (raw, BE-only-HACKED-notes: no swap)\n",
                tname, t_ne0, t_ne1, gguf_type_name((gguf_type_t)t_type),
                t_type, base + t_offset);

        for (long rr = 0; rr < nrows; rr++) {
            long row = row0 + rr;
            if ((uint64_t)row >= t_ne1) break;
            const uint8_t *rowp = addr + base + t_offset + (uint64_t)row * bpr;
            if (t_type == GGUF_TYPE_F32) memcpy(f, rowp, n * sizeof(float));
            else if (t_type == GGUF_TYPE_Q5_K_R4) {
                /* Row-interleaved: the group base is what the dequantizer wants. */
                const uint8_t *gp = addr + base + t_offset +
                                    (uint64_t)(row / 4) * bpr * 4;
                dequantize_row_q5_k_r4_single((const block_q5_k_r4 *)gp, f, (int)n, row % 4);
            }
            else if (t_type == GGUF_TYPE_IQ3_XXS_R4) {
                /* Row-interleaved: the group base is what the dequantizer wants. */
                const uint8_t *gp = addr + base + t_offset +
                                    (uint64_t)(row / 4) * bpr * 4;
                dequantize_row_iq3_xxs_r4_single(gp, f, (int)n, row % 4);
            }
            else if (t_type == GGUF_TYPE_IQ4_XS_R8) {
                const uint8_t *gp = addr + base + t_offset +
                                    (uint64_t)(row / 8) * bpr * 8;
                dequantize_row_iq4_xs_r8_single(gp, f, (int)n, row % 8);
            }
            else if (t_type == GGUF_TYPE_IQ5_K_R4) {
                const uint8_t *gp = addr + base + t_offset +
                                    (uint64_t)(row / 4) * bpr * 4;
                dequantize_row_iq5_k_r4_single((const block_iq5_k_r4 *)gp, f, (int)n, row % 4);
            }
            else dequantize_row(rowp, f, (int)n, (gguf_type_t)t_type);
            printf("DUMP %s[%ld] n=%zu:", tname, row, n);
            long lim = (nelem < (long)n) ? nelem : (long)n;
            for (long i = 0; i < lim; i++) printf(" %.6f", f[i]);
            printf("\n");
        }
        fflush(stdout);
        rc = 0;
    }
out:
    free(buf);
    munmap(addr, fsize);
    close(fd);
    return rc;
#endif
}

/* ---- GGUF KV List ---- */

int model_list_kv(const char *path) {
    uint8_t *addr = NULL;
    size_t fsize = 0;
    char *buf = NULL;
    int rc = -1;
#ifdef _WIN32
    HANDLE fh = CreateFileA(path, GENERIC_READ, FILE_SHARE_READ, NULL, OPEN_EXISTING,
                            FILE_ATTRIBUTE_NORMAL, NULL);
    if (fh == INVALID_HANDLE_VALUE) {
        fprintf(stderr, "ERROR: cannot open model file '%s'\n", path);
        return -1;
    }
    { LARGE_INTEGER sz;
      GetFileSizeEx(fh, &sz);
      fsize = (size_t)sz.QuadPart; }
    HANDLE mh = CreateFileMappingA(fh, NULL, PAGE_READONLY, 0, 0, NULL);
    if (mh) {
        addr = (uint8_t *)MapViewOfFile(mh, FILE_MAP_READ, 0, 0, fsize);
    }
#elif defined(PICOLM_DOS)
    {
        FILE *f = fopen(path, "rb");
        if (!f) { fprintf(stderr, "ERROR: cannot open model file '%s': %s\n", path, strerror(errno)); return -1; }
        fseek(f, 0, SEEK_END);
        fsize = (size_t)ftell(f);
        fseek(f, 0, SEEK_SET);
        addr = malloc(fsize);
        if (!addr || fread(addr, 1, fsize, f) != fsize) {
            fprintf(stderr, "ERROR: failed to read model file '%s'\n", path);
            addr = NULL; fclose(f); goto out;
        }
        fclose(f);
    }
#else
    int fd = open(path, O_RDONLY);
    if (fd < 0) { fprintf(stderr, "ERROR: cannot open model file '%s': %s\n", path, strerror(errno)); return -1; }
    { struct stat st;
      off_t off;
      if (fstat(fd, &st) >= 0) fsize = (size_t)st.st_size;
      else fsize = 0;
      if (fsize == 0) {
          off = lseek(fd, 0, SEEK_END);
          if (off > 0) { lseek(fd, 0, SEEK_SET); fsize = (size_t)off; }
      }
      addr = mmap(NULL, fsize, PROT_READ, MAP_PRIVATE, fd, 0);
      if (addr == MAP_FAILED) { addr = NULL; goto out; } }
#endif

    if (!addr) {
        fprintf(stderr, "ERROR: failed to map model file '%s'\n", path);
        goto out;
    }

    reader_t r = { .data = addr, .pos = 0, .size = fsize };

    { uint32_t magic = read_u32(&r);
      if (magic != GGUF_MAGIC) {
          fprintf(stderr, "ERROR: '%s' is not a valid GGUF file (bad magic 0x%08X)\n", path, magic);
          goto out;
      } }

    uint32_t version = read_u32(&r);
    if (version < 2 || version > 3) {
        fprintf(stderr, "ERROR: '%s' has unsupported GGUF version %u (need v2 or v3)\n", path, version);
        goto out;
    }
    uint64_t n_tensors = read_u64(&r);
    uint64_t n_metadata = read_u64(&r);

    /* Buffer: key + value per entry, plus header. A single metadata value can be
     * large (tokenizer.chat_template is several KB), so allow a generous fixed
     * slab per entry instead of 128 bytes; otherwise long values are silently
     * truncated. The APPEND macro already guards against overruns. */
    { size_t buf_size = 4096 + (size_t)n_metadata * 8192;
      buf = malloc(buf_size);
      if (!buf) {
          fprintf(stderr, "ERROR: out of memory\n");
          goto out;
      }

      size_t pos = 0;
      #define APPEND(fmt, ...) do {                                          \
          int _r = snprintf(buf + pos, buf_size - pos, fmt, __VA_ARGS__);    \
          if (_r > 0) pos += (size_t)_r < (buf_size - pos) ? (size_t)_r : 0; \
      } while (0)

      APPEND("GGUF v%u: %" PRIu64 " metadata entries, %" PRIu64 " tensors\n\n",
             version, n_metadata, n_tensors);
      APPEND("%-44s %-8s %s\n", "Key", "Type", "Value");
      APPEND("%-44s %-8s %s\n", "---", "----", "-----");

      for (uint64_t i = 0; i < n_metadata; i++) {
          gguf_str_t key = read_gguf_string(&r);
          uint32_t vtype = read_u32(&r);

          /* Type name */
          static const char *vtype_names[] = {
              "U8","I8","U16","I16","U32","I32","F32",
              "BOOL","STR","ARR","F64","U64","I64","BYTES"
          };
          const char *tname = (vtype < 14) ? vtype_names[vtype] : "???";

          /* Truncate key for display */
          char keybuf[48];
          size_t klen = key.len < sizeof(keybuf) - 1 ? key.len : sizeof(keybuf) - 4;
          memcpy(keybuf, key.str, klen);
          keybuf[klen] = '\0';
          if (key.len >= sizeof(keybuf) - 1) {
              keybuf[klen-3] = '.'; keybuf[klen-2] = '.'; keybuf[klen-1] = '.';
          }

          /* Format the value (use large buffer for chat templates etc.)
          * Numeric/bool arrays are expanded in FULL: the per-layer config
          * arrays (attention.recurrent_layers, mhc.layer_kinds,
          * rope.dimension_sections, head_count_kv patterns, ...) carry one
          * entry per layer, and the truncated 3-element preview hides the
          * pattern that actually matters. String arrays (vocab, merges,
          * chat_template) keep the truncated preview. */
          char valbuf[65536];
          if (vtype == GGUF_META_ARRAY) {
              /* element type = the u32 right after the key; peek without
               * consuming (gguf_format_array_full re-reads it) */
              uint32_t at;
              { reader_t save = r; at = read_u32(&r); r = save; }
              if (at != GGUF_META_STRING) {
                  gguf_format_array_full(valbuf, (int)sizeof(valbuf), &r);
              } else {
                  gguf_format_value(valbuf, (int)sizeof(valbuf), &r, vtype);
              }
          } else {
              gguf_format_value(valbuf, (int)sizeof(valbuf), &r, vtype);
          }

          /* Replace newlines in value with \\n for single-line display, or print multiline */
          /* Check if multiline */
          if (strchr(valbuf, '\n')) {
              /* Print key on its own line, then value indented */
              APPEND("%s [%s]:\n", keybuf, tname);
              /* Indent each line of value */
              const char *line = valbuf;
              while (*line) {
                  const char *nl = strchr(line, '\n');
                  if (nl) {
                      APPEND("  %.*s\n", (int)(nl - line), line);
                      line = nl + 1;
                  } else {
                      APPEND("  %s\n", line);
                      break;
                  }
              }
          } else {
              APPEND("%-44s %-8s %s\n", keybuf, tname, valbuf);
          }
      }
      #undef APPEND

      fwrite(buf, 1, pos, stdout);
      fflush(stdout);
    }

    rc = 0;
out:
    free(buf);
#ifdef _WIN32
    if (addr) UnmapViewOfFile(addr);
    if (mh) CloseHandle(mh);
    if (fh != INVALID_HANDLE_VALUE) CloseHandle(fh);
#elif defined(PICOLM_DOS)
    if (addr) free(addr);
#else
    if (addr) munmap(addr, fsize);
    if (fd >= 0) close(fd);
#endif
    return rc;
}

/* ---- GGUF Parser ---- */

int parse_gguf(model_t *m, int max_seq_len) {
    reader_t r = { .data = (const uint8_t *)m->mmap_addr, .pos = 0, .size = m->mmap_size };
    model_config_t *cfg = &m->config;

    uint32_t magic = read_u32(&r);
    if (magic != GGUF_MAGIC) {
        fprintf(stderr, "ERROR: model file is not a valid GGUF (bad magic 0x%08X)\n", magic);
        return -1;
    }

    uint32_t version = read_u32(&r);
    if (version < 2 || version > 3) {
        fprintf(stderr, "ERROR: model has unsupported GGUF version %u (need v2 or v3)\n", version);
        return -1;
    }

    uint64_t n_tensors  = read_u64(&r);
    uint64_t n_metadata = read_u64(&r);

    cfg->alignment = 32;
    cfg->rope_freq_base = 10000.0f;
    cfg->rms_norm_eps = 1e-5f;
    cfg->rope_type = 0;  /* llama pairwise */
    cfg->rope_dim = 0;   /* 0 = use head_dim (default) */
    /* RoPE scaling defaults (llama.cpp: absent scaling.type => "linear" with
     * freq_scale=1.0, which is a pure no-op -- identical to vanilla RoPE). */
    cfg->rope_scaling_type = 1;      /* linear */
    cfg->rope_freq_scale = 1.0f;
    cfg->rope_attn_factor = 1.0f;
    cfg->rope_beta_fast = 32.0f;
    cfg->rope_beta_slow = 1.0f;
    cfg->rope_ctx_orig = 0;          /* 0 = resolve to max_seq_len once context_length is known */
    cfg->rope_yarn_log_mul = 0.0f;
    cfg->rope_ext_factor = -1.0f;    /* unset; resolved after parsing (1.0 for yarn, 0.0 otherwise) */
    cfg->rope_yarn_attn_factor = 1.0f;
    cfg->rope_scaling_alpha = 0.0f;
    cfg->rope_finetuned = 0;
    cfg->max_seq_len = 2048;
    cfg->weight_type = GGUF_TYPE_F16;
    cfg->n_layer_sparsity = 0;
    /* Model-specified scaling factors (Granite 4.x): defaults = no scaling */
    cfg->attn_score_scale = 0.0f;  /* 0 = use 1/sqrt(head_dim) */
    cfg->embd_scale = 1.0f;
    cfg->logit_scale = 1.0f;
    cfg->f_sparsity_std_mul = 0.0f;
    cfg->n_swa = 0;
    cfg->swa_period = 0;
    memset(cfg->swa_layer_bool, 0, sizeof(cfg->swa_layer_bool));
    cfg->has_swa_pattern = 0;
    cfg->n_swa_pattern_len = 0;
    cfg->rope_freq_base_swa_set = 0;
    cfg->rope_freq_base_swa = 10000.0f;
    cfg->f_attention_scale = 0.0f;  /* 0 = use 1/sqrt(head_dim) default */
    cfg->n_altup = 0;
    cfg->i_altup_act = -1;
    cfg->n_embd_altup = 0;
    cfg->n_layer_kv_from_start = -1;
    cfg->f_final_logit_softcapping = 0.0f;
    cfg->laurel_rank = 0;
    cfg->q4_ple_layer = -1;
    m->tok_bos_id = 1;
    m->tok_eos_id = 2;
    m->tok_add_bos = 1;
    m->tok_add_space_prefix = 1;

    int ds2_have_v_mla = 0;
    for (uint64_t i = 0; i < n_metadata; i++) {
        gguf_str_t key = read_gguf_string(&r);
        uint32_t vtype = read_u32(&r);

        /* Canonicalise "glm5-next." prefix to "glm5next." so the str_eq
         * chains below only need one spelling. No-op for other arches and
         * for the already-canonical "glm5next." spelling. */
        key = arch_normalize_key(key, cfg->is_glm5, cfg->is_sensenova_loop, cfg->is_qwen4, cfg->is_deepseek41, cfg->is_glm4moe, cfg->is_hieronymus, cfg->is_muse_glimmer);

        if (str_eq(key, "general.architecture")) {
            int dummy;
            gguf_str_t arch;
            if (vtype == GGUF_META_STRING) {
                arch = read_gguf_string(&r);
                /* Keep the spelling for reporting (qprobe arch field). */
                {
                    size_t _an = arch.len < sizeof(cfg->arch_name) - 1
                               ? (size_t)arch.len : sizeof(cfg->arch_name) - 1;
                    memcpy(cfg->arch_name, arch.str, _an);
                    cfg->arch_name[_an] = '\0';
                }
                /* Check if architecture value contains "qwen3" (qwen3 or qwen35) */
                for (uint64_t k = 0; k + 5 <= arch.len; k++) {
                    if (arch.str[k] == 'q' && arch.str[k+1] == 'w' && arch.str[k+2] == 'e' &&
                        arch.str[k+3] == 'n' && arch.str[k+4] == '3') {
                        cfg->is_qwen = 1; break;
                    }
                }
                /* Check for gemma3n */
                for (uint64_t k = 0; k + 7 <= arch.len; k++) {
                    if (arch.str[k] == 'g' && arch.str[k+1] == 'e' && arch.str[k+2] == 'm' &&
                        arch.str[k+3] == 'm' && arch.str[k+4] == 'a' && arch.str[k+5] == '3' &&
                        arch.str[k+6] == 'n') {
                        cfg->is_gemma3n = 1; break;
                    }
                }
                if (arch.len == 4 && strncmp(arch.str, "gpt2", 4) == 0) {
                    cfg->is_gpt2 = 1;
                }
                /* Check for stablelm (Clio) */
                for (uint64_t k = 0; k + 8 <= arch.len; k++) {
                    if (arch.str[k] == 's' && arch.str[k+1] == 't' && arch.str[k+2] == 'a' &&
                        arch.str[k+3] == 'b' && arch.str[k+4] == 'l' && arch.str[k+5] == 'e' &&
                        arch.str[k+6] == 'l' && arch.str[k+7] == 'm') {
                        cfg->is_stablelm = 1; break;
                    }
                }
                /* Check for gptneox (Krake v2) */
                for (uint64_t k = 0; k + 7 <= arch.len; k++) {
                    if (arch.str[k] == 'g' && arch.str[k+1] == 'p' && arch.str[k+2] == 't' &&
                        arch.str[k+3] == 'n' && arch.str[k+4] == 'e' && arch.str[k+5] == 'o' &&
                        arch.str[k+6] == 'x') {
                        cfg->is_gptneox = 1; break;
                    }
                }
                /* Check for GLM-5.3-Flash: "glm5next" or "glm5-next" */
                if ((arch.len == 8 && memcmp(arch.str, "glm5next", 8) == 0) ||
                    (arch.len == 9 && memcmp(arch.str, "glm5-next", 9) == 0)) {
                    cfg->is_glm5 = 1;
                }
                /* Check for DeepSeek V3: "deepseek2" (MLA + MoE).
                 * V3.2 uses "deepseek32" and is NOT handled yet; V4 uses
                 * "deepseek4" with a different (non-MLA) attention. */
                if (arch.len == 9 && memcmp(arch.str, "deepseek2", 9) == 0) {
                    cfg->is_deepseek2 = 1;
                    cfg->has_moe = 1;
                }
                /* GLM-4.5 / 4.5-Air: "glm4moe" */
                if (arch.len == 7 && memcmp(arch.str, "glm4moe", 7) == 0) {
                    cfg->is_glm4moe = 1;
                    cfg->has_moe = 1;
                }
                /* Check for SenseNova-Loop: "sensenova_loop" */
                if (arch.len == 14 && memcmp(arch.str, "sensenova_loop", 14) == 0) {
                    cfg->is_sensenova_loop = 1;
                    /* Same post-norm, fused Q|gate, GDN hybrid family as
                     * qwen35: qwen35 BPE tokenizer, NEOX half-split rope,
                     * GDN linear-attention layers. */
                    cfg->is_qwen = 1;
                    cfg->has_ssm = 1;
                }
                /* Qwen4 (llama.cpp LLM_ARCH_QWEN4EXP): GDN/attention hybrid with
                 * hyper-connections, QSA sparse attention and PLE. Same BPE
                 * family, NEOX-style rope and fused Q|gate attention as qwen35. */
                if ((arch.len == 8 && memcmp(arch.str, "qwen4exp", 8) == 0) ||
                    (arch.len == 5 && memcmp(arch.str, "qwen4", 5) == 0) ||
                    (arch.len == 8 && memcmp(arch.str, "qwen4moe", 8) == 0)) {
                    cfg->is_qwen4 = 1;
                    cfg->is_qwen = 1;
                    cfg->has_ssm = 1;
                }
                /* Check for Spark-X2.5: "spark2_5" */
                if (arch.len == 8 && memcmp(arch.str, "spark2_5", 8) == 0) {
                    cfg->is_spark25 = 1;
                }
                /* Check for IBM Granite 4.x: "granite" */
                if (arch.len == 7 && memcmp(arch.str, "granite", 7) == 0) {
                    cfg->is_granite = 1;
                }
                /* Check for Mistral/Ministral 3: "mistral3" */
                if (arch.len == 8 && memcmp(arch.str, "mistral3", 8) == 0) {
                    cfg->is_mistral3 = 1;
                }
                /* Check for Gemma 4: "gemma4" (own loader, model_gemma4.c) */
                if (arch.len == 6 && memcmp(arch.str, "gemma4", 6) == 0) {
                    cfg->is_gemma4 = 1;
                }
                /* Check for Amazon Ergo: "ergo" */
                if (arch.len == 4 && memcmp(arch.str, "ergo", 4) == 0) {
                    cfg->is_ergo = 1;
                    cfg->has_moe = 1;
                }
                /* Check for DeepSeek V4.1-Flash: "deepseek41" */
                if (arch.len == 10 && memcmp(arch.str, "deepseek41", 10) == 0) {
                    cfg->is_deepseek41 = 1;
                    cfg->has_moe = 1;
                }
                /* Check for Hieronymus-2.4M: "hieronymus" (looped Win-3.1
                 * transformer; own forward in model_hieronymus.c). The loop is
                 * expanded to passes, so block_count == number of passes, and
                 * each pass has its own KV cache slot. */
                if (arch.len == 10 && memcmp(arch.str, "hieronymus", 10) == 0) {
                    cfg->is_hieronymus = 1;
                    cfg->rope_type = 0;    /* llama pairwise */
                }
                /* Falcon-H1: hybrid attn + Mamba2 (every layer).
                 * RoPE: llama.cpp maps LLM_ARCH_FALCON_H1 to LLAMA_ROPE_TYPE_NEOX
                 * ("pairs of head values are offset by n_rot/2"), i.e. the
                 * half-split style where q[i] pairs with q[i+half] -- PicoLM
                 * rope_type 1.  NOT the pairwise/consecutive (rope_type 0). */
                if (arch.len == 9 && memcmp(arch.str, "falcon-h1", 9) == 0) {
                    cfg->is_falcon_h1 = 1;
                    cfg->has_ssm = 1;
                    cfg->rope_type = 1;
                }
                /* Muse Glimmer 1.5: "muse-glimmer" (dense SwiGLU, SWA/GQA,
                 * QK-norm, attention gate; pairwise RoPE -- conversion
                 * unpermuted Q/K). */
                if (arch.len == 12 && memcmp(arch.str, "muse-glimmer", 12) == 0) {
                    cfg->is_muse_glimmer = 1;
                    cfg->rope_type = 0;
                }
            } else {
                skip_meta_value(&r, vtype, &dummy);
            }
        } else


        if (str_eq(key, "glm5next.embedding_length") || str_eq(key, "deepseek2.embedding_length") || str_eq(key, "llama.embedding_length") || str_eq(key, "general.embedding_length")
            || str_eq(key, "qwen2.embedding_length") || str_eq(key, "qwen3.embedding_length") || str_eq(key, "qwen35.embedding_length") || str_eq(key, "qwen35moe.embedding_length")
            || str_eq(key, "gemma3n.embedding_length") || str_eq(key, "gpt2.embedding_length") || str_eq(key, "stablelm.embedding_length")
            || str_eq(key, "gptneox.embedding_length") || str_eq(key, "spark2_5.embedding_length") || str_eq(key, "mistral3.embedding_length") || str_eq(key, "granite.embedding_length") || str_eq(key, "ergo.embedding_length")
            || str_eq(key, "falcon-h1.embedding_length")) {
            int dummy; cfg->n_embd = (int)skip_meta_value(&r, vtype, &dummy);
            /* RoPE convention per family.
             *
             * This used to claim "Qwen3 and Qwen3.5 use pairwise RoPE (same as
             * Llama); only set rope_type=1 for qwen2". That is WRONG. ik_llama
             * (the implementation these GGUFs were quantised for) classifies
             * LLM_ARCH_QWEN, QWEN2, QWEN2MOE, QWEN3, QWEN3MOE, QWEN3NEXT,
             * QWEN35 and QWEN35MOE all as LLAMA_ROPE_TYPE_NEOX -- see
             * llama_rope_type() in llama.cpp, where those cases share the NEOX
             * group with PHI2/GEMMA/STARCODER2. Only LLAMA/BAICHUAN and friends
             * are LLAMA_ROPE_TYPE_NORM (pairwise).
             *
             * Measured on Qwen3.6-27B vs the ik oracle (5-token prompt, greedy,
             * identical token ids), switching this on fixes the full-attention
             * layers and the near-tie divergence at pos 8:
             *
             *            cos(pos4)  cos(pos8)  rmsdiff(pos8)  top-5 at pos8
             *   pairwise  0.99994    0.99355      0.2139      top-3/4 swapped
             *   NEOX      0.99995    0.99783      0.1247      exact match
             *
             * Every position improves. Note the rotation is genuinely
             * different, not a reordering: with rope_dim=64 and head_dim=256,
             * NEOX pairs q[i] with q[i+32] while pairwise pairs q[2i] with
             * q[2i+1].
             *
             * Gemma-3n stays pairwise if its key does not look like qwen/qwen2
             * below -- it has its own branch. */
            if (key.len >= 4 && key.str[0] == 'q' && key.str[1] == 'w'
                && key.str[2] == 'e' && key.str[3] == 'n') {
                /* qwen, qwen2*, qwen3*, qwen35*, qwen35moe* -> half-split RoPE.
                 * Prefix match rather than a fixed offset, so plain QWEN
                 * ("qwen.embedding_length") is covered as well. */
                cfg->rope_type = 1;
            }
            /* TODO(rope-type-by-arch): decide rope_type from the parsed
             * general.architecture string, not from a key-name prefix.
             *
             * As written, ANY architecture not listed above silently keeps the
             * default rope_type = 0 (pairwise). That default is only correct
             * for the llama/baichuan family. The half-split (NEOX-style) set
             * per ik_llama's llama_rope_type() also includes PHI2, PHI3,
             * GEMMA/GEMMA2/GEMMA3/GEMMA4, STARCODER2, OPENELM, GPTNEOX,
             * CODESHELL, DOTS1, HUNYUAN_MOE, OPENAI_MOE, BAILINGMOE2,
             * MINIMAX_M2, MIMO2, SEED_OSS and STEP35 -- every one of those
             * would be rotated pairwise here and produce plausibly-fluent but
             * wrong output, exactly as Qwen3.5/3.6 did before 7dc3bf4.
             *
             * Note gemma3n already sets rope_type=1 in its own branch below,
             * and gptneox sets it = 1 in its branch -- but those are set from
             * *flag* detection, not from this key, so the ordering matters and
             * is fragile. An explicit arch -> rope_type := {PAIRWISE, NEOX,
             * MROPE, IMROPE, NONE} table, applied once right after
             * general.architecture is parsed, would remove the guesswork.
             *
             * Before changing this, note QWEN35/QWEN35MOE are IMROPE in
             * ik_llama, which is NOT the same enum as NEOX (40 vs 2) -- they
             * only coincide because ggml runs the same half-split loop for
             * `is_neox || is_mrope` and text-only inference supplies the same
             * scalar for all four mrope position components. If PicoLM ever
             * supports multimodal Qwen3-VL/Qwen3.5-VL, plain half-split will
             * no longer be sufficient and the mrope section layout will have to
             * be implemented. See notes/picolm/qwen36_divergence_findings.md. */
        } else if (cfg->is_glm4moe && str_eq(key, "qwen35moe.feed_forward_length")) {
            cfg->n_ffn = (int)read_ffn_length(&r, vtype);   /* dense lead layers */
        } else if (str_eq(key, "glm5next.feed_forward_length") || str_eq(key, "deepseek2.feed_forward_length") || str_eq(key, "llama.feed_forward_length") || str_eq(key, "general.feed_forward_length")
            || str_eq(key, "qwen2.feed_forward_length") || str_eq(key, "qwen3.feed_forward_length") || str_eq(key, "qwen35.feed_forward_length")
            || str_eq(key, "gemma3n.feed_forward_length") || str_eq(key, "gpt2.feed_forward_length") || str_eq(key, "stablelm.feed_forward_length")
            || str_eq(key, "gptneox.feed_forward_length") || str_eq(key, "spark2_5.feed_forward_length") || str_eq(key, "mistral3.feed_forward_length") || str_eq(key, "granite.feed_forward_length") || str_eq(key, "ergo.feed_forward_length")
            || str_eq(key, "falcon-h1.feed_forward_length")) {
            cfg->n_ffn = (int)read_ffn_length(&r, vtype);
        } else if (str_eq(key, "glm5next.attention.head_count") || str_eq(key, "deepseek2.attention.head_count") || str_eq(key, "llama.attention.head_count")
            || str_eq(key, "qwen2.attention.head_count") || str_eq(key, "qwen3.attention.head_count") || str_eq(key, "qwen35.attention.head_count") || str_eq(key, "qwen35moe.attention.head_count")
            || str_eq(key, "gemma3n.attention.head_count") || str_eq(key, "gpt2.attention.head_count") || str_eq(key, "stablelm.attention.head_count")
            || str_eq(key, "gptneox.attention.head_count") || str_eq(key, "spark2_5.attention.head_count") || str_eq(key, "mistral3.attention.head_count") || str_eq(key, "granite.attention.head_count") || str_eq(key, "ergo.attention.head_count")
            || str_eq(key, "falcon-h1.attention.head_count")) {
            int dummy; cfg->n_heads = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "llama.attention.head_count_kv")
            || str_eq(key, "deepseek2.attention.head_count_kv")
            || str_eq(key, "qwen2.attention.head_count_kv") || str_eq(key, "qwen3.attention.head_count_kv") || str_eq(key, "qwen35.attention.head_count_kv") || str_eq(key, "qwen35moe.attention.head_count_kv")
            || str_eq(key, "gemma3n.attention.head_count_kv") || str_eq(key, "gpt2.attention.head_count_kv") || str_eq(key, "stablelm.attention.head_count_kv")
            || str_eq(key, "gptneox.attention.head_count_kv") || str_eq(key, "spark2_5.attention.head_count_kv") || str_eq(key, "mistral3.attention.head_count_kv") || str_eq(key, "granite.attention.head_count_kv") || str_eq(key, "ergo.attention.head_count_kv")
            || str_eq(key, "falcon-h1.attention.head_count_kv")) {
            int dummy; cfg->n_kv_heads = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "attention.key_length")
            || str_eq(key, "llama.attention.key_length")
            || str_eq(key, "deepseek2.attention.key_length")
            || str_eq(key, "qwen2.attention.key_length")
            || str_eq(key, "qwen3.attention.key_length") || str_eq(key, "qwen35.attention.key_length")
            || str_eq(key, "qwen35moe.attention.key_length")
            || str_eq(key, "gemma3n.attention.key_length")
            || str_eq(key, "spark2_5.attention.key_length") || str_eq(key, "mistral3.attention.key_length") || str_eq(key, "granite.attention.key_length") || str_eq(key, "ergo.attention.key_length")
            || str_eq(key, "falcon-h1.attention.key_length")) {
            /* Explicit head_dim (Qwen3/3.5/Gemma-3n/Mistral-Nemo may differ from n_embd/n_heads).
             * GLM-5: attention.key_length is the KDA qkv output dim (d_inner), NOT
             * head_dim. head_dim for MLA comes from attention.key_length_mla. We
             * keep it only as a fallback; the authoritative value comes from the
             * attn_q tensor shape (see the tensor mapping loop), because some
             * GGUFs put the latent dim here instead. */
            int dummy;
            if (!cfg->is_glm5) cfg->head_dim = (int)skip_meta_value(&r, vtype, &dummy);
            else { int v = (int)skip_meta_value(&r, vtype, &dummy);
                   if (cfg->glm5_kda_d_inner <= 0) cfg->glm5_kda_d_inner = v; }
        } else if (str_eq(key, "glm5next.block_count") || str_eq(key, "deepseek2.block_count") || str_eq(key, "llama.block_count")
            || str_eq(key, "qwen2.block_count") || str_eq(key, "qwen3.block_count") || str_eq(key, "qwen35.block_count") || str_eq(key, "qwen35moe.block_count")
            || str_eq(key, "gemma3n.block_count") || str_eq(key, "gpt2.block_count") || str_eq(key, "stablelm.block_count")
            || str_eq(key, "gptneox.block_count") || str_eq(key, "spark2_5.block_count") || str_eq(key, "mistral3.block_count") || str_eq(key, "granite.block_count") || str_eq(key, "ergo.block_count")
            || str_eq(key, "falcon-h1.block_count")) {
            int dummy; cfg->n_layers = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "glm5next.context_length") || str_eq(key, "deepseek2.context_length") || str_eq(key, "llama.context_length")
            || str_eq(key, "qwen2.context_length") || str_eq(key, "qwen3.context_length") || str_eq(key, "qwen35.context_length") || str_eq(key, "qwen35moe.context_length")
            || str_eq(key, "gemma3n.context_length") || str_eq(key, "gpt2.context_length") || str_eq(key, "stablelm.context_length")
            || str_eq(key, "gptneox.context_length") || str_eq(key, "spark2_5.context_length") || str_eq(key, "mistral3.context_length") || str_eq(key, "granite.context_length") || str_eq(key, "ergo.context_length")
            || str_eq(key, "falcon-h1.context_length")) {
            int dummy; cfg->max_seq_len = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "llama.rope.freq_base")
            || str_eq(key, "deepseek2.rope.freq_base")
            || str_eq(key, "qwen2.rope.freq_base") || str_eq(key, "qwen3.rope.freq_base") || str_eq(key, "qwen35.rope.freq_base") || str_eq(key, "qwen35moe.rope.freq_base")
            || str_eq(key, "gemma3n.rope.freq_base") || str_eq(key, "gptneox.rope.freq_base")
            || str_eq(key, "spark2_5.rope.freq_base") || str_eq(key, "mistral3.rope.freq_base") || str_eq(key, "granite.rope.freq_base") || str_eq(key, "ergo.rope.freq_base")
            || str_eq(key, "falcon-h1.rope.freq_base")) {
            if (vtype == GGUF_META_FLOAT32) {
                cfg->rope_freq_base = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "qwen35.rope.dimension_count")
            || str_eq(key, "qwen35moe.rope.dimension_count")
            || str_eq(key, "deepseek2.rope.dimension_count")
            || str_eq(key, "llama.rope.dimension_count") || str_eq(key, "stablelm.rope.dimension_count")
            || str_eq(key, "gptneox.rope.dimension_count")
            || str_eq(key, "spark2_5.rope.dimension_count") || str_eq(key, "mistral3.rope.dimension_count") || str_eq(key, "granite.rope.dimension_count") || str_eq(key, "ergo.rope.dimension_count")) {
            int dummy; cfg->rope_dim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "spark2_5.rope.dimension_count_swa")) {
            int dummy; cfg->rope_dim_swa = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "spark2_5.rope.freq_base_swa")) {
            if (vtype == GGUF_META_FLOAT32) {
                cfg->rope_freq_base_swa = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "rope.dimension_sections")
            || str_eq(key, "qwen35.rope.dimension_sections")
            || str_eq(key, "qwen35moe.rope.dimension_sections")) {
            /* ARRAY of I32 (elem_type=5): [11, 11, 10, 0] for Qwen3.5 */
            if (vtype == GGUF_META_ARRAY) {
                uint32_t elem_type = read_u32(&r);
                uint64_t elem_count = read_u64(&r);
                cfg->rope_dim = 0;
                for (uint64_t ei = 0; ei < elem_count; ei++) {
                    if (elem_type == 4 || elem_type == 5) { /* U32 or I32 */
                        int32_t v = read_i32(&r);
                        cfg->rope_dim += v;
                    } else {
                        /* skip this element */
                        if (elem_type == 0 || elem_type == 1) r.pos += 1;
                        else if (elem_type == 2 || elem_type == 3) r.pos += 2;
                        else if (elem_type == 6 || elem_type == 7 || elem_type == 11 || elem_type == 12) r.pos += 8;
                        else r.pos += 4;
                    }
                }
                /* rope.dimension_sections [11,11,10,0] sums to 32, *2 = 64 =
                 * rope_dim. For qwen35 this matcher resets rope_dim to 0 so
                 * the full head_dim rotates (MTP multi-rope preparation); the
                 * SenseNova-Loop derive block re-reads dimension_count (64)
                 * AFTER this since it comes later in the GGUF KV stream. */
                cfg->rope_dim = 0;
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        /* ---- RoPE scaling metadata (linear / YaRN / LongRoPE) ----
         * %s is one of: llama, qwen2, qwen3, qwen35, qwen35moe, gemma3n. */
        } else if (str_eq(key, "llama.rope.scaling.type")
            || str_eq(key, "deepseek2.rope.scaling.type")
            || str_eq(key, "qwen2.rope.scaling.type") || str_eq(key, "qwen3.rope.scaling.type")
            || str_eq(key, "qwen35.rope.scaling.type") || str_eq(key, "qwen35moe.rope.scaling.type")
            || str_eq(key, "gemma3n.rope.scaling.type") || str_eq(key, "mistral3.rope.scaling.type") || str_eq(key, "granite.rope.scaling.type")) {
            cfg->rope_scaling_type = parse_rope_scaling_type(&r, vtype);
        } else if (str_eq(key, "llama.rope.scaling.factor")
            || str_eq(key, "deepseek2.rope.scaling.factor")
            || str_eq(key, "qwen2.rope.scaling.factor") || str_eq(key, "qwen3.rope.scaling.factor")
            || str_eq(key, "qwen35.rope.scaling.factor") || str_eq(key, "qwen35moe.rope.scaling.factor")
            || str_eq(key, "gemma3n.rope.scaling.factor") || str_eq(key, "mistral3.rope.scaling.factor") || str_eq(key, "granite.rope.scaling.factor")) {
            /* GGUF stores the INVERSE of freq_scale: factor=0.5 => freq_scale=2.0 */
            if (vtype == GGUF_META_FLOAT32) {
                float factor = read_f32(&r);
                cfg->rope_freq_scale = (factor == 0.0f) ? 1.0f : 1.0f / factor;
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.rope.scale_linear") || str_eq(key, "qwen2.rope.scale_linear")) {
            /* Legacy key, only honored if scaling.factor hasn't already set it */
            if (vtype == GGUF_META_FLOAT32) {
                float factor = read_f32(&r);
                if (cfg->rope_freq_scale == 1.0f) {
                    cfg->rope_freq_scale = (factor == 0.0f) ? 1.0f : 1.0f / factor;
                }
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.rope.scaling.original_context_length")
            || str_eq(key, "deepseek2.rope.scaling.original_context_length")
            || str_eq(key, "qwen2.rope.scaling.original_context_length")
            || str_eq(key, "qwen3.rope.scaling.original_context_length")
            || str_eq(key, "qwen35.rope.scaling.original_context_length")
            || str_eq(key, "qwen35moe.rope.scaling.original_context_length")
            || str_eq(key, "gemma3n.rope.scaling.original_context_length") || str_eq(key, "mistral3.rope.scaling.original_context_length") || str_eq(key, "granite.rope.scaling.original_context_length")) {
            int dummy; cfg->rope_ctx_orig = (uint32_t)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "llama.rope.scaling.attn_factor")
            || str_eq(key, "qwen2.rope.scaling.attn_factor") || str_eq(key, "qwen3.rope.scaling.attn_factor")) {
            if (vtype == GGUF_META_FLOAT32) {
                cfg->rope_attn_factor = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.rope.scaling.yarn_ext_factor")
            || str_eq(key, "qwen2.rope.scaling.yarn_ext_factor") || str_eq(key, "qwen3.rope.scaling.yarn_ext_factor") || str_eq(key, "mistral3.rope.scaling.yarn_ext_factor") || str_eq(key, "granite.rope.scaling.yarn_ext_factor")) {
            if (vtype == GGUF_META_FLOAT32) {
                cfg->rope_ext_factor = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.rope.scaling.yarn_attn_factor")
            || str_eq(key, "qwen2.rope.scaling.yarn_attn_factor") || str_eq(key, "qwen3.rope.scaling.yarn_attn_factor") || str_eq(key, "mistral3.rope.scaling.yarn_attn_factor") || str_eq(key, "granite.rope.scaling.yarn_attn_factor")) {
            if (vtype == GGUF_META_FLOAT32) {
                cfg->rope_yarn_attn_factor = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.rope.scaling.yarn_beta_fast")
            || str_eq(key, "qwen2.rope.scaling.yarn_beta_fast") || str_eq(key, "qwen3.rope.scaling.yarn_beta_fast") || str_eq(key, "mistral3.rope.scaling.yarn_beta_fast") || str_eq(key, "granite.rope.scaling.yarn_beta_fast")) {
            if (vtype == GGUF_META_FLOAT32) {
                cfg->rope_beta_fast = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.rope.scaling.yarn_beta_slow")
            || str_eq(key, "qwen2.rope.scaling.yarn_beta_slow") || str_eq(key, "qwen3.rope.scaling.yarn_beta_slow") || str_eq(key, "mistral3.rope.scaling.yarn_beta_slow") || str_eq(key, "granite.rope.scaling.yarn_beta_slow")) {
            if (vtype == GGUF_META_FLOAT32) {
                cfg->rope_beta_slow = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.rope.scaling.yarn_log_multiplier")
            || str_eq(key, "deepseek2.rope.scaling.yarn_log_multiplier")
            || str_eq(key, "qwen3.rope.scaling.yarn_log_multiplier") || str_eq(key, "mistral3.rope.scaling.yarn_log_multiplier") || str_eq(key, "granite.rope.scaling.yarn_log_multiplier")) {
            /* DeepSeek-V2-style mscale special case */
            if (vtype == GGUF_META_FLOAT32) {
                cfg->rope_yarn_log_mul = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.rope.scaling.alpha")) {
            /* NTK-aware alpha (XDRoPE); parsed but currently unused */
            if (vtype == GGUF_META_FLOAT32) {
                cfg->rope_scaling_alpha = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.rope.scaling.finetuned")) {
            if (vtype == GGUF_META_BOOL) {
                cfg->rope_finetuned = read_u8(&r) ? 1 : 0;
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.attention.layer_norm_rms_epsilon")
            || str_eq(key, "qwen2.attention.layer_norm_rms_epsilon")
            || str_eq(key, "qwen3.attention.layer_norm_rms_epsilon") || str_eq(key, "qwen35.attention.layer_norm_rms_epsilon") || str_eq(key, "qwen35moe.attention.layer_norm_rms_epsilon")
            || str_eq(key, "gemma3n.attention.layer_norm_rms_epsilon")
            || str_eq(key, "gpt2.attention.layer_norm_epsilon") || str_eq(key, "stablelm.attention.layer_norm_epsilon")
            || str_eq(key, "glm5next.attention.layer_norm_rms_epsilon")
            || str_eq(key, "deepseek2.attention.layer_norm_rms_epsilon")
            || str_eq(key, "gptneox.attention.layer_norm_epsilon")
            || str_eq(key, "spark2_5.attention.layer_norm_rms_epsilon") || str_eq(key, "mistral3.attention.layer_norm_rms_epsilon") || str_eq(key, "granite.attention.layer_norm_rms_epsilon")
            || str_eq(key, "falcon-h1.attention.layer_norm_rms_epsilon")) {
            /* Read epsilon from GGUF (F32 type=6 or F64 type=11 in metadata) */
            if (vtype == GGUF_META_FLOAT32) { /* F32 */
                cfg->rms_norm_eps = read_f32(&r);
            } else if (vtype == 11) { /* F64 */
                uint64_t vi;
                memcpy(&vi, r.data + r.pos, 8); r.pos += 8;
                vi = GGUF_LE64(vi);
                double val; memcpy(&val, &vi, 8);
                cfg->rms_norm_eps = (float)val;
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "qwen35.ssm.conv_kernel") || str_eq(key, "qwen35moe.ssm.conv_kernel") || str_eq(key, "qwen3.ssm.conv_kernel") || str_eq(key, "falcon-h1.ssm.conv_kernel")) {
            int dummy; cfg->ssm_d_conv = (int)skip_meta_value(&r, vtype, &dummy); cfg->has_ssm = 1;
        } else if (str_eq(key, "qwen35.ssm.state_size") || str_eq(key, "qwen35moe.ssm.state_size") || str_eq(key, "qwen3.ssm.state_size") || str_eq(key, "falcon-h1.ssm.state_size")) {
            int dummy; cfg->ssm_d_state = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.ssm.group_count") || str_eq(key, "qwen35moe.ssm.group_count") || str_eq(key, "qwen3.ssm.group_count") || str_eq(key, "falcon-h1.ssm.group_count")) {
            int dummy; cfg->ssm_n_group = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.ssm.time_step_rank") || str_eq(key, "qwen35moe.ssm.time_step_rank") || str_eq(key, "qwen3.ssm.time_step_rank") || str_eq(key, "falcon-h1.ssm.time_step_rank")) {
            int dummy; cfg->ssm_dt_rank = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.ssm.inner_size") || str_eq(key, "qwen35moe.ssm.inner_size") || str_eq(key, "qwen3.ssm.inner_size") || str_eq(key, "falcon-h1.ssm.inner_size")) {
            int dummy; cfg->ssm_d_inner = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.attention.recurrent_layers")) {
            /* SenseNova-Loop: bool[n_layers], 1 = GDN/recurrent layer.
             * Authoritative layer-type source when present (the
             * attn_k-tensor-presence fallback also works: attention blocks
             * carry attn_k, GDN blocks carry attn_qkv without attn_k). */
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                cfg->mhc_recurrent_len = (n > (uint64_t)MAX_LAYERS) ? MAX_LAYERS : (int)n;
                for (uint64_t ei = 0; ei < n; ei++) {
                    if (et == GGUF_META_BOOL || et == GGUF_META_UINT8 || et == GGUF_META_INT8) {
                        uint8_t v = read_u8(&r);
                        if (ei < (uint64_t)MAX_LAYERS) cfg->layer_type[ei] = v ? 1 : 0;
                    } else {
                        int dummy; skip_meta_value(&r, et, &dummy);
                    }
                }
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "qwen35.full_attention_interval")) {
            /* Fallback GDN/attention period when recurrent_layers is absent:
             * layer i is GDN iff (i+1) % interval != 0. */
            int dummy; cfg->full_attention_interval = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.hyper_connection.low_rank")) {
            int dummy; cfg->q4_hc_lr = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.attention.indexer.head_count")) {
            int dummy; cfg->q4_idx_nh = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.attention.indexer.key_length")) {
            int dummy; cfg->q4_idx_dim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.attention.indexer.top_k")) {
            int dummy; cfg->q4_idx_topk = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.attention.compress_ratios")) {
            uint64_t tmp[MAX_LAYERS]; int n = 0;
            q4_read_u64_array(&r, vtype, tmp, MAX_LAYERS, &n);
            cfg->q4_n_ratio = n > MAX_LAYERS ? MAX_LAYERS : n;
            for (int i = 0; i < cfg->q4_n_ratio; i++) cfg->q4_ratio[i] = (uint32_t)tmp[i];
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.ple.layers")) {
            uint64_t tmp[8]; int n = 0;
            q4_read_u64_array(&r, vtype, tmp, 8, &n);
            if (n > 1) cfg->q4_ple_layer = -2;      /* unsupported: validated later */
            else if (n == 1) cfg->q4_ple_layer = (int)tmp[0];
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.ple.ngram_size")) {
            int dummy; cfg->q4_ple_ngram = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.ple.heads_per_ngram")) {
            int dummy; cfg->q4_ple_per = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.ple.conv_kernel")) {
            int dummy; cfg->q4_ple_kconv = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.ple.eos_token_id")) {
            int dummy; cfg->q4_ple_eos = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.ple.image_token_id")) {
            int dummy; cfg->q4_ple_img = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.embedding_length_per_layer_input")) {
            int dummy; cfg->q4_ple_hdim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.ple.layer_multipliers")) {
            q4_read_u64_array(&r, vtype, cfg->q4_ple_mult, 8, &cfg->q4_ple_n_mult);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.ple.head_offsets")) {
            q4_read_u64_array(&r, vtype, cfg->q4_ple_off, 64, &cfg->q4_ple_n_off);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35.ple.head_vocab_sizes")) {
            q4_read_u64_array(&r, vtype, cfg->q4_ple_vocab, 64, &cfg->q4_ple_n_vocab);
        } else if (cfg->is_qwen4 && str_eq(key, "qwen35moe.expert_weights_scale")) {
            cfg->q4_moe_scale = read_f32(&r);
        } else if (cfg->is_qwen4 && vtype == GGUF_META_ARRAY &&
                   str_eq(key, "qwen35moe.expert_feed_forward_length")) {
            /* per-layer array: PicoLM keeps one value; require all equal */
            uint64_t tmp[MAX_LAYERS]; int n = 0;
            q4_read_u64_array(&r, vtype, tmp, MAX_LAYERS, &n);
            int lim = n > MAX_LAYERS ? MAX_LAYERS : n;
            for (int i = 0; i < lim; i++) if (tmp[i] > 0) { cfg->n_ff_exp = (int)tmp[i]; break; }
            for (int i = 0; i < lim; i++)
                if (tmp[i] > 0 && (int)tmp[i] != cfg->n_ff_exp)
                    fprintf(stderr, "WARN: qwen4: per-layer expert_feed_forward_length differs "
                            "(layer %d: %d vs %d); only a uniform value is supported\n",
                            i, (int)tmp[i], cfg->n_ff_exp);
            cfg->n_ffn = cfg->n_ff_exp;
        } else if (str_eq(key, "qwen35.mhc.streams")) {
            int dummy; cfg->n_mhc_streams = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.hyper_connection.count")) {
            /* New GGUF name for mhc.streams (SenseNova-Loop v2) */
            int dummy; cfg->n_mhc_streams = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.hyper_connection.start")) {
            int dummy; cfg->glm5_hc_start = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.hyper_connection.end")) {
            int dummy; cfg->glm5_hc_end = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.hyper_connection.sinkhorn_iterations")) {
            int dummy; cfg->glm5_sinkhorn_iters = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.hyper_connection.fixed_identity")) {
            int dummy; (void)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.hyper_connection.pre_scale")) {
            float v = read_f32(&r); (void)v;
        } else if (str_eq(key, "qwen35.loop.start")) {
            int dummy; (void)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.loop.end")) {
            int dummy; (void)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.loop.count")) {
            int dummy; (void)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.nextn_predict_layers")) {
            /* MTP head count (Qwen3.5+, SenseNova-Loop v2) */
            int dummy; cfg->n_mtp_layers = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "qwen35.mhc.layer_kinds")) {
            /* i32[n_layers]: 0=plain block, 1=mHC enter (seed both streams
             * from the residual), 4=mHC interior (carry streams),
             * 2=mHC exit (merge streams back, average). The looped segment
             * is stored once and re-entered: layer_kinds[28..51] repeats
             * layer_kinds[4..27] while those layers own no tensors. */
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                for (uint64_t ei = 0; ei < n; ei++) {
                    uint8_t kind = 0;
                    if (et == GGUF_META_INT32 || et == GGUF_META_UINT32) {
                        int v = (et == GGUF_META_INT32) ? read_i32(&r) : (int)read_u32(&r);
                        kind = (uint8_t)(v == 1 ? 1 : (v == 2 ? 2 : (v == 0 ? 0 : 4)));
                    } else if (et == GGUF_META_BOOL || et == GGUF_META_UINT8 || et == GGUF_META_INT8) {
                        kind = read_u8(&r) ? 4 : 0;
                    } else {
                        int dummy; skip_meta_value(&r, et, &dummy);
                    }
                    if (ei < (uint64_t)MAX_LAYERS) cfg->mhc_layer_kinds[ei] = kind;
                }
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        /* Gemma-3n specific config */
        } else if (str_eq(key, "gemma3n.altup.num_inputs")) {
            int dummy; cfg->n_altup = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "gemma3n.altup.active_idx")) {
            int dummy; cfg->i_altup_act = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "gemma3n.embedding_length_per_layer_input")) {
            int dummy; cfg->n_embd_altup = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "gemma3n.attention.shared_kv_layers")) {
            /* shared_kv_layers can be f32 or u32 depending on GGUF provenance.
             * E4B GGUFs store it as f32, E2B GGUFs store it as u32.
             * Value is the number of layers from the END that share KV.
             * n_layer_kv_from_start = n_layers - shared_kv_layers */
            int shared_kv = 0;
            if (vtype == GGUF_META_FLOAT32) {
                shared_kv = (int)read_f32(&r);
            } else {
                shared_kv = (int)skip_meta_value(&r, vtype, NULL);
            }
            cfg->n_layer_kv_from_start = cfg->n_layers - shared_kv;
        } else if (key_has_suffix(key, ".attention.sliding_window")
                   || str_eq(key, "attention.sliding_window")) {
            /* Generic across architectures on purpose -- see key_has_suffix().
             * May legitimately be a scalar or (rarely) a per-layer array of
             * window sizes; read_ffn_length() already handles both (max of
             * the array, or the scalar) and is not actually FFN-specific. */
            cfg->n_swa = (int)read_ffn_length(&r, vtype);
        } else if (key_has_suffix(key, ".attention.sliding_window_pattern")
                   || str_eq(key, "attention.sliding_window_pattern")) {
            /* ARRAY of bool: one entry per transformer layer, true = SWA,
             * false = full/"global" attention -- exactly what llama.cpp
             * exports for the Gemma-3 family (and, going forward, any
             * other architecture using the same convention). Read it in
             * full into swa_layer_bool[]; n_swa_layer[] itself is resolved
             * from this once n_layers is known, right after this parse
             * loop finishes (see "Resolve per-layer SWA window sizes"
             * below). */
            if (vtype == GGUF_META_ARRAY) {
                uint32_t arr_type = read_u32(&r);
                uint64_t arr_len  = read_u64(&r);
                cfg->has_swa_pattern = 1;
                cfg->n_swa_pattern_len = (int)(arr_len > (uint64_t)MAX_LAYERS ? (uint64_t)MAX_LAYERS : arr_len);
                for (uint64_t k = 0; k < arr_len; k++) {
                    int dummy;
                    uint64_t v = skip_meta_value(&r, arr_type, &dummy);
                    if (k < (uint64_t)MAX_LAYERS) cfg->swa_layer_bool[k] = (uint8_t)(v != 0);
                }
            } else {
                int dummy; skip_meta_value(&r, vtype, &dummy);
            }
        }
        /* MoE specific config (qwen35moe / deepseek41)
         * deepseek41.expert_* keys are normalized to llama.expert_* by arch_normalize_key,
         * so we match on llama.expert_* as well. */
        else if (str_eq(key, "glm5next.expert_count") || str_eq(key, "qwen35moe.expert_count")
                 || str_eq(key, "llama.expert_count")) {
            int dummy; cfg->n_expert = (int)skip_meta_value(&r, vtype, &dummy); cfg->has_moe = 1;
        } else if (str_eq(key, "glm5next.expert_used_count") || str_eq(key, "qwen35moe.expert_used_count")
                 || str_eq(key, "llama.expert_used_count")) {
            int dummy; cfg->n_expert_used = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "glm5next.expert_feed_forward_length") || str_eq(key, "qwen35moe.expert_feed_forward_length")
                 || str_eq(key, "llama.expert_feed_forward_length")) {
            int dummy; cfg->n_ff_exp = (int)skip_meta_value(&r, vtype, &dummy);
            /* NOTE: GLM-5 keeps n_ffn = the *dense* feed_forward_length (12288)
             * because n_ffn also sizes s->hb/hb2 which the MoE path reuses as
             * a [n_embd] output buffer. Clobbering it to n_ff_exp (2048) makes
             * that buffer too small. Qwen35moe has no dense FFN, so it keeps
             * the old reuse. */
            if (!cfg->is_glm5 && !cfg->is_glm4moe) cfg->n_ffn = cfg->n_ff_exp;
        } else if (str_eq(key, "glm5next.expert_shared_feed_forward_length") || str_eq(key, "qwen35moe.expert_shared_feed_forward_length")
                 || str_eq(key, "llama.expert_shared_feed_forward_length")) {
            int dummy; cfg->n_ff_shexp = (int)skip_meta_value(&r, vtype, &dummy);
        }
        /* Generic MoE config keys (normalized from deepseek41.* -> llama.* by arch_normalize_key) */
        else if (str_eq(key, "llama.expert_gating_func")) {
            int dummy; cfg->expert_gating_func = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "llama.expert_weights_scale")) {
            /* F32 key: skip_meta_value() returns 0 for floats, so reading it
             * that way silently made the router scale 0.0 -- every routed
             * expert contributed nothing and the MoE degenerated to the
             * shared expert alone (which still produced plausible text). */
            if (vtype == GGUF_META_FLOAT32) {
                cfg->glm5_moe_scale = read_f32(&r);
                cfg->glm5_moe_scale_set = 1;
            } else if (vtype == 11) {   /* F64 */
                uint64_t vi; memcpy(&vi, r.data + r.pos, 8); r.pos += 8;
                vi = GGUF_LE64(vi);
                double dv; memcpy(&dv, &vi, 8);
                cfg->glm5_moe_scale = (float)dv;
                cfg->glm5_moe_scale_set = 1;
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "llama.expert_weights_norm")) {
            int dummy; (void)skip_meta_value(&r, vtype, &dummy);
        }
        /* Gemma-3n: laurel_rank is derived from tensor shapes, not from KV */
        /* Gemma-3n: final_logit_softcapping default */
        /* StableLM: parallel residual */
        else if (str_eq(key, "stablelm.use_parallel_residual")
            || str_eq(key, "gptneox.use_parallel_residual")) {
            cfg->use_parallel_residual = read_u8(&r) ? 1 : 0;
        } else if (str_eq(key, "general.alignment")) {
            int dummy; cfg->alignment = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "llama.vocab_size")
            || str_eq(key, "qwen2.vocab_size") || str_eq(key, "qwen3.vocab_size") || str_eq(key, "qwen35.vocab_size") || str_eq(key, "qwen35moe.vocab_size")
            || str_eq(key, "gemma3n.vocab_size") || str_eq(key, "gpt2.vocab_size") || str_eq(key, "gptneox.vocab_size")
            || str_eq(key, "glm5next.vocab_size") || str_eq(key, "spark2_5.vocab_size") || str_eq(key, "mistral3.vocab_size") || str_eq(key, "granite.vocab_size")
            || str_eq(key, "falcon-h1.vocab_size")) {
            int dummy; cfg->vocab_size = (int)skip_meta_value(&r, vtype, &dummy);
        }
        /* ---- Hieronymus-2.4M: loop + engram metadata (arch-specific keys) ---- */
        else if (cfg->is_hieronymus && str_eq(key, "hieronymus.relu2")) {
            int dummy; cfg->hiero_relu2 = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.loop_start")) {
            int dummy; cfg->hiero_loop_start = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.loop_end")) {
            int dummy; cfg->hiero_loop_end = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.loop_times")) {
            int dummy; cfg->hiero_loop_times = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.loop_passes")) {
            /* array of pass indices where the loop blend gate applies. Written
             * to the CONFIG (not m->weights.hiero) because the weights struct is
             * memset later in the tensor-loading pass; config survives and is
             * copied into weights.hiero after the memset. */
            if (vtype == GGUF_META_ARRAY) {
                uint32_t arr_type = read_u32(&r);
                uint64_t arr_len  = read_u64(&r);
                for (uint64_t j = 0; j < arr_len && j < 8; j++) {
                    uint64_t v;
                    if (arr_type == GGUF_META_UINT32) v = read_u32(&r);
                    else if (arr_type == GGUF_META_INT32) { int32_t x = read_i32(&r); v = (uint64_t)(uint32_t)x; }
                    else { int dummy; skip_meta_value(&r, arr_type, &dummy); v = 0; }
                    cfg->hiero_loop_pass[j] = (int)v;
                    if ((int)arr_len > cfg->hiero_n_loop) cfg->hiero_n_loop = (int)arr_len;
                }
            } else { int dummy; skip_meta_value(&r, vtype, &dummy); }
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.eng_vlayer")) {
            int dummy; cfg->hiero_eng_vlayer = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.eng_buckets")) {
            int dummy; cfg->hiero_eng_buckets = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.eng_dim")) {
            int dummy; cfg->hiero_eng_dim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.v3")) {
            int dummy; cfg->hiero_v3 = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.peri_ln")) {
            int dummy; cfg->hiero_peri_ln = (int)skip_meta_value(&r, vtype, &dummy);
            if (cfg->hiero_peri_ln) cfg->hiero_v3 = 1; /* v3 is the only peri-LN variant */
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.canon_a")) {
            int dummy; cfg->hiero_canon_a = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.val_res")) {
            int dummy; cfg->hiero_val_res = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.head_gate")) {
            int dummy; cfg->hiero_head_gate = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.ngram_ple")) {
            int dummy; cfg->hiero_ngram_ple = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.qk_norm")) {
            int dummy; cfg->hiero_qk_norm = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.ple_edim")) {
            int dummy; cfg->hiero_ple_edim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.ple_head_dim")) {
            int dummy; cfg->hiero_ple_head_dim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.ple_sites")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t arr_type = read_u32(&r);
                uint64_t arr_len = read_u64(&r);
                for (uint64_t j = 0; j < arr_len && j < 16; j++) {
                    uint64_t v;
                    if (arr_type == GGUF_META_UINT32) v = read_u32(&r);
                    else if (arr_type == GGUF_META_INT32) { int32_t x = read_i32(&r); v = (uint64_t)(uint32_t)x; }
                    else { int dummy; skip_meta_value(&r, arr_type, &dummy); v = 0; }
                    cfg->hiero_ple_sites[j] = (int)v;
                    if ((int)arr_len > cfg->hiero_n_ple_sites) cfg->hiero_n_ple_sites = (int)arr_len;
                }
            } else { int dummy; skip_meta_value(&r, vtype, &dummy); }
        } else if (cfg->is_hieronymus && str_eq(key, "hieronymus.ple_primes")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t arr_type = read_u32(&r);
                uint64_t arr_len = read_u64(&r);
                for (uint64_t j = 0; j < arr_len && j < 8; j++) {
                    uint64_t v;
                    if (arr_type == GGUF_META_UINT32) v = read_u32(&r);
                    else if (arr_type == GGUF_META_INT32) { int32_t x = read_i32(&r); v = (uint64_t)(uint32_t)x; }
                    else { int dummy; skip_meta_value(&r, arr_type, &dummy); v = 0; }
                    cfg->hiero_ple_primes[j] = (int)v;
                }
            } else { int dummy; skip_meta_value(&r, vtype, &dummy); }
        } else if (str_eq(key, "tokenizer.ggml.bos_token_id")) {
            int dummy; m->tok_bos_id = (uint32_t)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "tokenizer.ggml.model")) {
            /* Set default BOS token based on tokenizer model type */
            if (vtype == GGUF_META_STRING) {
                gguf_str_t model_name = read_gguf_string(&r);
                if (model_name.len == 4 && strncmp(model_name.str, "gpt2", 4) == 0) {
                    /* gpt2 tokenizer: BOS=11, like llama.cpp */
                    if (m->tok_bos_id == 1) m->tok_bos_id = 11;
                    m->tok_unknown_model = 1; /* clear when pre=smollm etc is seen */
                } else if (model_name.len == 5 && strncmp(model_name.str, "llama", 5) == 0) {
                    /* llama tokenizer: BOS=1 (already default). SentencePiece/SPM
                     * vocab: force the old SPM tokenizer even on archs that would
                     * otherwise pick the native BPE one (e.g. llama.cpp Ergo). */
                    m->tok_is_llama_spm = 1;
                    m->tok_unknown_model = 0;
                }
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "tokenizer.ggml.eos_token_id")) {
            int dummy; m->tok_eos_id = (uint32_t)skip_meta_value(&r, vtype, &dummy);
        /* ---- DeepSeek V3 (GGUF arch "deepseek2") ----
         * MLA attention (partial RoPE on a compressed latent) + MoE FFN.
         * The generic keys (embedding_length, head_count, block_count,
         * rope.*, attention.key_length, expert_*) are handled by the
         * matchers above; this block covers the MLA-only ones. */
        /* Mainline-style MLA metadata: key_length/value_length are the latent
         * cache widths (kv_lora+rope, kv_lora); per-head widths are *_mla. */
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.attention.key_length_mla")) {
            int dummy; cfg->glm5_mla_head_dim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.attention.value_length_mla")) {
            int dummy; cfg->ds2_head_v = (int)skip_meta_value(&r, vtype, &dummy);
            ds2_have_v_mla = 1;
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.attention.value_length")) {
            int dummy; int v = (int)skip_meta_value(&r, vtype, &dummy);
            if (!ds2_have_v_mla) cfg->ds2_head_v = v;
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.attention.q_lora_rank")) {
            int dummy; cfg->glm5_q_lora = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.attention.kv_lora_rank")) {
            int dummy; cfg->glm5_kv_lora = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.expert_weights_scale")) {
            if (vtype == GGUF_META_FLOAT32) { cfg->glm5_moe_scale = read_f32(&r); cfg->glm5_moe_scale_set = 1; }
            else { skip_meta_value(&r, vtype, NULL); }
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.expert_weights_norm")) {
            if (vtype == GGUF_META_BOOL) { cfg->glm5_moe_norm = (int)read_u8(&r); }
            else { skip_meta_value(&r, vtype, NULL); }
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.expert_gating_func")) {
            int dummy; cfg->expert_gating_func = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.expert_shared_count")) {
            int dummy; cfg->n_expert_shared = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.leading_dense_block_count")) {
            int dummy; cfg->n_layer_dense_lead = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm4moe && str_eq(key, "qwen35moe.expert_weights_scale")) {
            if (vtype == GGUF_META_FLOAT32) { cfg->glm5_moe_scale = read_f32(&r); cfg->glm5_moe_scale_set = 1; }
            else { skip_meta_value(&r, vtype, NULL); }
        } else if (cfg->is_glm4moe && str_eq(key, "qwen35moe.expert_weights_norm")) {
            if (vtype == GGUF_META_BOOL) { cfg->glm5_moe_norm = (int)read_u8(&r); }
            else { skip_meta_value(&r, vtype, NULL); }
        } else if (cfg->is_glm4moe && str_eq(key, "qwen35moe.expert_gating_func")) {
            int dummy; cfg->expert_gating_func = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm4moe && str_eq(key, "qwen35moe.expert_shared_count")) {
            int dummy; cfg->n_expert_shared = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm4moe && str_eq(key, "qwen35moe.leading_dense_block_count")) {
            int dummy; cfg->n_layer_dense_lead = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.expert_count")) {
            int dummy; cfg->n_expert = (int)skip_meta_value(&r, vtype, &dummy); cfg->has_moe = 1;
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.expert_used_count")) {
            int dummy; cfg->n_expert_used = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.expert_feed_forward_length")) {
            int dummy; cfg->n_ff_exp = (int)skip_meta_value(&r, vtype, &dummy);
            /* n_ffn stays the DENSE feed_forward_length (18432): the MoE path
             * reuses s->hb/hb2 as [n_embd] staging buffers. See the GLM-5 note. */
        } else if (cfg->is_deepseek2 && str_eq(key, "deepseek2.vocab_size")) {
            int dummy; cfg->vocab_size = (int)skip_meta_value(&r, vtype, &dummy);
        /* ---- DeepSeek V4.1-Flash (deepseek41) ----
         * Plain MQA KV (no MLA), low-rank Q projection, per-head q-norm,
         * sliding-window 128, compressed KV (CSA ratio 2 / HCA ratio 1),
         * lightning indexer, engram/PLE, mHC 4-stream with single-pass lag,
         * MoE on every layer (sqrt-softplus gating, clamp 10, ungated shexp). */
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.q_lora_rank")
                   || (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.q_lora_rank"))) {
            int dummy; cfg->dsv41_q_lora = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.output_lora_rank")) {
            int dummy; cfg->dsv41_o_lora = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.output_group_count")) {
            int dummy; cfg->dsv41_o_groups = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.sliding_window")) {
            int dummy; cfg->dsv41_n_swa = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.compress_rope_freq_base")) {
            cfg->dsv41_compress_rope_base = read_f32(&r);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.compress_ratios")) {
            /* Per-layer array of compress ratios: 0=raw, 2=CSA, 1=HCA.
             * May be longer than n_layers; we only read the first n_layers. */
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                int limit = (int)(n < (uint64_t)MAX_LAYERS ? n : MAX_LAYERS);
                cfg->dsv41_n_compress = limit;
                for (int i = 0; i < limit; i++) {
                    int dummy; uint64_t v = skip_meta_value(&r, et, &dummy);
                    cfg->dsv41_compress_ratios[i] = (int)v;
                }
                /* drain remaining */
                for (uint64_t i = (uint64_t)limit; i < n; i++) skip_meta_value(&r, et, NULL);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.kv_source_layers")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                int cnt = (int)(n < (uint64_t)MAX_LAYERS ? n : MAX_LAYERS);
                cfg->dsv41_n_kv_src = cnt;
                for (int i = 0; i < cnt; i++) {
                    int dummy; cfg->dsv41_kv_src[i] = (int)skip_meta_value(&r, et, &dummy);
                }
                for (uint64_t i = (uint64_t)cnt; i < n; i++) skip_meta_value(&r, et, NULL);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.indexer.source_layers")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                int cnt = (int)(n < (uint64_t)MAX_LAYERS ? n : MAX_LAYERS);
                cfg->dsv41_n_idx_src = cnt;
                /* Store in dsv41_topk_src for now; will be used to derive sources */
                for (int i = 0; i < cnt; i++) {
                    int dummy; cfg->dsv41_topk_src[i] = (int)skip_meta_value(&r, et, &dummy);
                }
                for (uint64_t i = (uint64_t)cnt; i < n; i++) skip_meta_value(&r, et, NULL);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.indexer.head_count")) {
            int dummy; cfg->dsv41_idx_nh = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.indexer.key_length")) {
            int dummy; cfg->dsv41_idx_dim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.indexer.top_k")) {
            int dummy; cfg->dsv41_idx_topk = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.indexer.candidate_source_layer")) {
            int dummy; cfg->dsv41_cand_src = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.indexer.candidate_top_k_blocks")) {
            int dummy; cfg->dsv41_cand_topk_blocks = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.attention.indexer.candidate_block_size")) {
            int dummy; cfg->dsv41_cand_block_size = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.hyper_connection.count")) {
            int dummy; cfg->dsv41_hc = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.sinkhorn_iterations")) {
            int dummy; cfg->dsv41_hc_iters = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.hyper_connection.epsilon")) {
            cfg->dsv41_hc_eps = read_f32(&r);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.swiglu_clamp_exp")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                int limit = (int)(n < (uint64_t)MAX_LAYERS ? n : MAX_LAYERS);
                cfg->dsv41_n_clamp = limit;
                for (int i = 0; i < limit; i++) {
                    cfg->dsv41_clamp_exp[i] = (et == GGUF_META_FLOAT32) ? read_f32(&r) : (float)skip_meta_value(&r, et, NULL);
                }
                for (uint64_t i = (uint64_t)limit; i < n; i++) skip_meta_value(&r, et, NULL);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.swiglu_clamp_shexp")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                int limit = (int)(n < (uint64_t)MAX_LAYERS ? n : MAX_LAYERS);
                for (int i = 0; i < limit; i++) {
                    cfg->dsv41_clamp_shexp[i] = (et == GGUF_META_FLOAT32) ? read_f32(&r) : (float)skip_meta_value(&r, et, NULL);
                }
                for (uint64_t i = (uint64_t)limit; i < n; i++) skip_meta_value(&r, et, NULL);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.ple.layers")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                int cnt = (int)(n < 8 ? n : 8);
                cfg->dsv41_n_ple_layers = cnt;
                for (int i = 0; i < cnt; i++) {
                    int dummy; cfg->dsv41_ple_layers[i] = (int)skip_meta_value(&r, et, &dummy);
                }
                for (uint64_t i = (uint64_t)cnt; i < n; i++) skip_meta_value(&r, et, NULL);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.ple.ngram_size")) {
            int dummy; cfg->dsv41_ple_ngram = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.ple.heads_per_ngram")) {
            int dummy; cfg->dsv41_ple_heads = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.embedding_length_per_layer_input")) {
            int dummy; cfg->dsv41_ple_hdim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.ple.layer_multipliers")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                if (cfg->dsv41_n_ple_layers > 0 && cfg->dsv41_ple_ngram > 0) {
                    cfg->dsv41_ple_mult = malloc(n * sizeof(uint64_t));
                    if (cfg->dsv41_ple_mult) {
                        for (uint64_t i = 0; i < n; i++)
                            cfg->dsv41_ple_mult[i] = skip_meta_value(&r, et, NULL);
                    } else {
                        for (uint64_t i = 0; i < n; i++) skip_meta_value(&r, et, NULL);
                    }
                } else {
                    for (uint64_t i = 0; i < n; i++) skip_meta_value(&r, et, NULL);
                }
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.ple.head_offsets")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                /* Allocate enough for all layers x (ngram-1)*heads */
                int sz = cfg->dsv41_n_ple_layers * (cfg->dsv41_ple_ngram - 1) * cfg->dsv41_ple_heads;
                if (sz > 0) cfg->dsv41_ple_off = malloc(sz * sizeof(uint32_t));
                if (cfg->dsv41_ple_off) {
                    int cnt = (int)(n < (uint64_t)sz ? n : (uint64_t)sz);
                    for (int i = 0; i < cnt; i++)
                        cfg->dsv41_ple_off[i] = (uint32_t)skip_meta_value(&r, et, NULL);
                    for (uint64_t i = (uint64_t)cnt; i < n; i++) skip_meta_value(&r, et, NULL);
                } else {
                    for (uint64_t i = 0; i < n; i++) skip_meta_value(&r, et, NULL);
                }
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.ple.head_vocab_sizes")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                int sz = cfg->dsv41_n_ple_layers * (cfg->dsv41_ple_ngram - 1) * cfg->dsv41_ple_heads;
                if (sz > 0) cfg->dsv41_ple_prime = malloc(sz * sizeof(uint32_t));
                if (cfg->dsv41_ple_prime) {
                    int cnt = (int)(n < (uint64_t)sz ? n : (uint64_t)sz);
                    for (int i = 0; i < cnt; i++)
                        cfg->dsv41_ple_prime[i] = (uint32_t)skip_meta_value(&r, et, NULL);
                    for (uint64_t i = (uint64_t)cnt; i < n; i++) skip_meta_value(&r, et, NULL);
                } else {
                    for (uint64_t i = 0; i < n; i++) skip_meta_value(&r, et, NULL);
                }
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.engram.vocab_size")) {
            int dummy; cfg->dsv41_engram_vocab_size = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.engram.compressed_vocab_size")) {
            int dummy; cfg->dsv41_engram_comp_size = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.engram.pad_token_id")) {
            int dummy; cfg->dsv41_engram_pad_id = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_deepseek41 && str_eq(key, "deepseek41.engram.token_map")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t et = read_u32(&r);
                uint64_t n = read_u64(&r);
                if (cfg->dsv41_engram_vocab_size > 0) {
                    cfg->dsv41_engram_token_map = malloc(cfg->dsv41_engram_vocab_size * sizeof(uint32_t));
                    if (cfg->dsv41_engram_token_map) {
                        int cnt = (int)(n < (uint64_t)cfg->dsv41_engram_vocab_size ? n : (uint64_t)cfg->dsv41_engram_vocab_size);
                        for (int i = 0; i < cnt; i++)
                            cfg->dsv41_engram_token_map[i] = (uint32_t)skip_meta_value(&r, et, NULL);
                        for (uint64_t i = (uint64_t)cnt; i < n; i++) skip_meta_value(&r, et, NULL);
                    } else {
                        for (uint64_t i = 0; i < n; i++) skip_meta_value(&r, et, NULL);
                    }
                } else {
                    for (uint64_t i = 0; i < n; i++) skip_meta_value(&r, et, NULL);
                }
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        /* ---- GLM-5.3-Flash (glm5next / glm5-next) ----
         * Prefix-agnostic suffix match: the GGUF arch string may be either
         * spelling, and the KV keys carry it verbatim. */
        } else if (cfg->is_glm5 && key_has_suffix(key, ".attention.head_count_kv")) {
            /* Per-layer array: 0 = KDA layer, 1 = MLA layer (n_kv_heads=1).
             * Also sets n_kv_heads to the max (1) for generic code paths. */
            if (vtype == GGUF_META_ARRAY) {
                uint32_t etype = read_u32(&r);
                uint64_t n = read_u64(&r);
                if (etype == GGUF_META_INT32 || etype == GGUF_META_UINT32) {
                    int mla_seen = 0;
                    for (uint64_t i = 0; i < n; i++) {
                        int64_t v = read_i32(&r);
                        if (i < (uint64_t)MAX_LAYERS) {
                            cfg->glm5_layer_is_mla[i] = (v > 0) ? 1 : 0;
                            if (v > 0) mla_seen = 1;
                        }
                    }
                    cfg->glm5_mla_pattern_len = (int)n;
                    if (n < (uint64_t)MAX_LAYERS)
                        memset(cfg->glm5_layer_is_mla + n, 0, MAX_LAYERS - n);
                    (void)mla_seen;
                    cfg->n_kv_heads = 1;  /* MLA layers have 1 KV head */
                } else {
                    skip_meta_value(&r, vtype, NULL);
                }
            } else {
                skip_meta_value(&r, vtype, NULL);
            }
        } else if (cfg->is_glm5 && key_has_suffix(key, ".attention.layer_norm_epsilon")) {
            /* GLM-5 carries TWO normalisation epsilons:
             *   attention.layer_norm_rms_epsilon (1e-5) -> every RMSNorm
             *   attention.layer_norm_epsilon     (1e-6) -> the DSA indexer's
             *                                              LayerNorm (with bias)
             * They must not share a field: whichever KV was parsed last used to
             * win, which silently set the RMS eps to 1e-6 and scaled every
             * hc_pre/adam norm by ~0.5%. */
            if (vtype == GGUF_META_FLOAT32) { cfg->glm5_ln_eps = read_f32(&r); }
            else { skip_meta_value(&r, vtype, NULL); }
        } else if (cfg->is_glm5 && key_has_suffix(key, ".attention.q_lora_rank")) {
            int dummy; cfg->glm5_q_lora = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".attention.kv_lora_rank")) {
            int dummy; cfg->glm5_kv_lora = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".attention.key_length_mla")) {
            int dummy; cfg->glm5_mla_head_dim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".attention.value_length_mla")) {
            int dummy; cfg->glm5_mla_head_dim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".kda.head_dim")) {
            int dummy; cfg->glm5_kda_dim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".kda.gate_lower_bound")) {
            if (vtype == GGUF_META_FLOAT32) { cfg->glm5_kda_lower_bound = read_f32(&r); }
            else { skip_meta_value(&r, vtype, NULL); }
        } else if (cfg->is_glm5 && key_has_suffix(key, ".ssm.conv_kernel")) {
            int dummy; cfg->ssm_d_conv = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".attention.indexer.head_count")) {
            int dummy; cfg->glm5_idx_nh = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".attention.indexer.key_length")) {
            int dummy; cfg->glm5_idx_dim = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".attention.indexer.top_k")) {
            int dummy; cfg->glm5_idx_topk = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".attention.indexer.kpool")) {
            int dummy; cfg->glm5_idx_kpool = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".hyper_connection.count")) {
            int dummy; cfg->glm5_hc = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".hyper_connection.sinkhorn_iterations")) {
            int dummy; cfg->glm5_sinkhorn_iters = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".hyper_connection.epsilon")) {
            if (vtype == GGUF_META_FLOAT32) { cfg->glm5_hc_eps = read_f32(&r); }
            else { skip_meta_value(&r, vtype, NULL); }
        } else if (cfg->is_glm5 && key_has_suffix(key, ".expert_weights_scale")) {
            if (vtype == GGUF_META_FLOAT32) { cfg->glm5_moe_scale = read_f32(&r); cfg->glm5_moe_scale_set = 1; }
            else { skip_meta_value(&r, vtype, NULL); }
        } else if (cfg->is_glm5 && key_has_suffix(key, ".expert_weights_norm")) {
            if (vtype == GGUF_META_BOOL) { cfg->glm5_moe_norm = (int)read_u8(&r); }
            else { skip_meta_value(&r, vtype, NULL); }
        } else if (cfg->is_glm5 && key_has_suffix(key, ".leading_dense_block_count")) {
            int dummy; cfg->n_layer_dense_lead = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".nextn_predict_layers")) {
            int dummy; cfg->n_mtp_layers = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_glm5 && key_has_suffix(key, ".swiglu_clamp_exp")) {
            /* Per-layer array of f32; we take the first value (all 10.0 in practice). */
            if (vtype == GGUF_META_ARRAY) {
                uint32_t etype = read_u32(&r);
                uint64_t n = read_u64(&r);
                if (etype == GGUF_META_FLOAT32) {
                    for (uint64_t i = 0; i < n; i++) {
                        float v = read_f32(&r);
                        if (i == 0) cfg->glm5_clamp_exp = v;
                    }
                } else { skip_meta_value(&r, vtype, NULL); }
            } else { skip_meta_value(&r, vtype, NULL); }
        } else if (cfg->is_glm5 && key_has_suffix(key, ".swiglu_clamp_shexp")) {
            if (vtype == GGUF_META_ARRAY) {
                uint32_t etype = read_u32(&r);
                uint64_t n = read_u64(&r);
                if (etype == GGUF_META_FLOAT32) {
                    for (uint64_t i = 0; i < n; i++) {
                        float v = read_f32(&r);
                        if (i == 0) cfg->glm5_clamp_shexp = v;
                    }
                } else { skip_meta_value(&r, vtype, NULL); }
            } else { skip_meta_value(&r, vtype, NULL); }
        /* ---- Amazon Ergo specific KV handlers ---- */
        } else if (cfg->is_ergo && str_eq(key, "ergo.leading_dense_block_count")) {
            int dummy; cfg->n_layer_dense_lead = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_ergo && str_eq(key, "ergo.expert_count")) {
            int dummy; cfg->n_expert = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_ergo && str_eq(key, "ergo.expert_used_count")) {
            int dummy; cfg->n_expert_used = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_ergo && str_eq(key, "ergo.expert_feed_forward_length")) {
            int dummy; cfg->n_ff_exp = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_ergo && str_eq(key, "ergo.expert_shared_feed_forward_length")) {
            int dummy; cfg->n_ff_shexp = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_ergo && str_eq(key, "ergo.attention.global_period")) {
            int dummy; cfg->ergo_global_period = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (cfg->is_ergo && str_eq(key, "ergo.expert_weights_norm")) {
            /* Written by llama.cpp's conversion/ergo.py only: its presence means
             * the ERGO_MIX sigmoid gate is pre-baked into the weights. */
            cfg->ergo_prebaked_gates = 1;
            skip_meta_value(&r, vtype, NULL);
        } else if (cfg->is_ergo && str_eq(key, "ergo.expert_gating_func")) {
            cfg->ergo_prebaked_gates = 1;
            skip_meta_value(&r, vtype, NULL);
        } else if (cfg->is_ergo && str_eq(key, "ergo.expert_weights_scale")) {
            if (vtype == GGUF_META_FLOAT32) {
                cfg->ergo_expert_scale = read_f32(&r);
            } else { skip_meta_value(&r, vtype, NULL); }
        } else if (str_eq(key, "tokenizer.ggml.pre")) {
            /* Detect space marker type for tokenization.
             * GPT-2 BPE tokenizers use literal spaces, not U+2581. */
            if (vtype == GGUF_META_STRING) {
                gguf_str_t pre = read_gguf_string(&r);
                if (pre.len >= 6 && strncmp(pre.str, "smollm", 6) == 0) {
                    m->tok_space_marker = 1; /* U+0100 */
                    m->tok_unknown_model = 0; /* smollm pre-tokenizer works with SPM */
                } else if (pre.len == 5 && strncmp(pre.str, "qwen4", 5) == 0) {
                    /* Qwen4: Qwen3.5 pretokenizer + ignore_merges (llama.cpp
                     * llama-vocab.cpp: LLAMA_VOCAB_PRE_TYPE_QWEN35, ignore_merges=true). */
                    m->tok_space_marker = 3;
                    m->tok_unknown_model = 0;
                    cfg->tok_ignore_merges = 1;
                } else if (pre.len >= 6 && strncmp(pre.str, "qwen35", 6) == 0) {
                    m->tok_space_marker = 3; /* qwen35: U+0100, no prefix on first token */
                    m->tok_unknown_model = 0;
                } else if (pre.len == 4 && strncmp(pre.str, "glm4", 4) == 0) {
                    /* GLM-4/GLM-5: GPT-2 byte-level BPE, \p{N}{1,3} digit grouping.
                     * Handled by qwen_tokenize.c with QWEN_PRETOK_GLM4. */
                    m->tok_space_marker = 0; /* literal space */
                    m->tok_unknown_model = 0;
                    cfg->is_glm4_tok = 1;
                    /* GLM-4/GLM-5 use add_bos=false: the chat template itself
                     * starts with [gMASK]<sop>, so prepending BOS would emit
                     * <sop> twice. GGUFs from this family omit the KV, hence the
                     * explicit default here (an explicit KV still wins). */
                    m->tok_add_bos = 0;
                } else if (pre.len == 11 && strncmp(pre.str, "deepseek-v3", 11) == 0) {
                    /* DeepSeek V3 (and V4): GPT-2 byte-level BPE with the
                     * DeepSeek pretokenizer regex. Handled entirely by
                     * qwen_tokenize.c with QWEN_PRETOK_DEEPSEEK3. */
                    m->tok_space_marker = 0; /* literal space */
                    m->tok_unknown_model = 0;
                } else if (pre.len == 6 && strncmp(pre.str, "tekken", 6) == 0) {
                    /* Mistral Tekken tokenizer (Mistral-Nemo-2407 and later).
                     * Same GPT-2-style byte-level BPE vocab/merges representation as
                     * Qwen, but with Tekken's own pretokenizer regex. Handled entirely
                     * by qwen_tokenize.c (native BPE path); tok_space_marker is unused
                     * for this path (only consulted by the old SPM tokenizer.c). */
                    cfg->is_tekken = 1;
                    m->tok_unknown_model = 0;
                } else if (pre.len >= 10 && strncmp(pre.str, "llama-bpe", 9) == 0) {
                    /* llama-bpe: GPT-2 BPE with Llama preprocessing - unsupported, use U+0100 as best guess */
                    m->tok_space_marker = 1;
                } else if (pre.len >= 5 && strncmp(pre.str, "gpt-2", 5) == 0) {
                    /* gpt-2: standard GPT-2 BPE preprocessing */
                    m->tok_space_marker = 0; /* uses literal space, handled by Qwen tokenizer */
                    m->tok_unknown_model = 0;
                } else if (pre.len == 4 && strncmp(pre.str, "olmo", 4) == 0) {
                    /* OLMo/GPTNeoX: GPT-2 BPE with ByteLevel pretokenizer.
                     * Uses literal spaces, handled by qwen_tokenize.c BPE path.
                     * tok_space_marker is unused for this path. */
                    m->tok_unknown_model = 0;
                } else if (pre.len == 8 && strncmp(pre.str, "spark2_5", 8) == 0) {
                    /* Spark-X2.5: GPT-2 BPE with Spark pretokenizer.
                     * Handled by qwen_tokenize.c (QWEN_PRETOK_SPARK25). */
                    m->tok_unknown_model = 0;
                } else if (pre.len == 4 && strncmp(pre.str, "ergo", 4) == 0) {
                    /* Amazon Ergo: GPT-2 BPE with special <ctrl0>..<ctrl100> tokens.
                     * Uses literal spaces, handled by qwen_tokenize.c BPE path. */
                    m->tok_unknown_model = 0;
                } else if (pre.len == 9 && strncmp(pre.str, "joyai-llm", 9) == 0) {
                    /* DeepSeek V4.1: GPT-2 BPE with joyai-llm preprocessing.
                     * Uses literal spaces, handled by qwen_tokenize.c BPE path.
                     * The actual regex is DeepSeek-V3 style; the tokenizer path
                     * selects it via QWEN_PRETOK_DEEPSEEK_V3 in qwen_tokenize.c. */
                    m->tok_unknown_model = 0;
                    m->tok_space_marker = 0; /* literal space, GPT-2 BPE */
                } else if (pre.len == 8 && strncmp(pre.str, "inkling2", 8) == 0) {
                    /* Muse Glimmer 1.5: GPT-2 byte-level BPE with the GPT-4o
                     * pretokenizer, ignore_merges (llama-vocab.cpp: pre ==
                     * "inkling2" -> LLAMA_VOCAB_PRE_TYPE_GPT4O,
                     * clean_spaces=false, ignore_merges=true). Handled by
                     * qwen_tokenize.c (QWEN_PRETOK_GPT4O). */
                    m->tok_space_marker = 0; /* literal space */
                    cfg->tok_ignore_merges = 1;
                    m->tok_unknown_model = 0;
                } else if (pre.len == 7 && strncmp(pre.str, "kimi-k2", 7) == 0) {
                    /* Kimi K2: GPT-2 BPE vocab-only tokenizer (no merges).
                     * Each pretokenized chunk maps directly to a vocab entry.
                     * Custom pretokenizer regex (Han chars, letters w/ contractions,
                     * 1-3 digit numbers, punctuation, whitespace). */
                    m->tok_unknown_model = 0;
                    m->tok_space_marker = 0; /* literal space */
                    cfg->is_kimi_k2 = 1;
                } else if (pre.len == 9 && strncmp(pre.str, "falcon-h1", 9) == 0) {
                    cfg->is_qwen = 1;
                    cfg->tok_ignore_merges = 1;
                    m->tok_add_bos = 1;
                    m->tok_space_marker = 0;
                    m->tok_unknown_model = 0;
                } else {
                    m->tok_space_marker = 0; /* U+2581 (default, SPM models) */
                }
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "tokenizer.ggml.add_bos_token")) {
            int dummy; m->tok_add_bos = (int)skip_meta_value(&r, vtype, &dummy);
            m->tok_add_bos_set = 1;
        } else if (str_eq(key, "tokenizer.ggml.add_space_prefix")) {
            int dummy; m->tok_add_space_prefix = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "tokenizer.ggml.tokens")) {
            if (vtype != GGUF_META_ARRAY) {
                int dummy; skip_meta_value(&r, vtype, &dummy);
            } else {
                uint32_t arr_type = read_u32(&r);
                uint64_t arr_len  = read_u64(&r);
                m->tok_tokens_data = r.data + r.pos;
                m->tok_n_tokens = arr_len;
                int dummy;
                for (uint64_t j = 0; j < arr_len; j++) {
                    skip_meta_value(&r, arr_type, &dummy);
                }
            }
        } else if (str_eq(key, "tokenizer.ggml.scores")) {
            if (vtype != GGUF_META_ARRAY) {
                int dummy; skip_meta_value(&r, vtype, &dummy);
            } else {
                uint32_t arr_type = read_u32(&r);
                uint64_t arr_len  = read_u64(&r);
                (void)arr_type;
                m->tok_scores_data = r.data + r.pos;
                m->tok_n_scores = arr_len;
                r.pos += arr_len * 4;
            }
        } else if (str_eq(key, "tokenizer.ggml.merges")) {
            if (vtype != GGUF_META_ARRAY) {
                int dummy; skip_meta_value(&r, vtype, &dummy);
            } else {
                uint32_t arr_type = read_u32(&r);
                uint64_t arr_len  = read_u64(&r);
                if (arr_type == GGUF_META_STRING) {
                    m->tok_merges_data = r.data + r.pos;
                    m->tok_n_merges = arr_len;
                }
                { const uint8_t *pp = r.data + r.pos;
                  uint64_t nn = arr_len;
                  for (uint64_t ii = 0; ii < nn; ii++) {
                      uint64_t sl; memcpy(&sl, pp, 8); sl = GGUF_LE64(sl); pp += 8 + sl; }
                  r.pos = (size_t)(pp - r.data); }
            }
        } else if (str_eq(key, "tokenizer.ggml.token_type")) {
            if (vtype != GGUF_META_ARRAY) {
                int dummy; skip_meta_value(&r, vtype, &dummy);
            } else {
                uint32_t arr_type = read_u32(&r);
                uint64_t arr_len  = read_u64(&r);
                if (arr_type == GGUF_META_INT32 || arr_type == GGUF_META_UINT32) {
                    m->tok_token_type_data = r.data + r.pos;
                    m->tok_n_token_type = arr_len;
                    r.pos += arr_len * 4;
                } else {
                    int dummy;
                    for (uint64_t j = 0; j < arr_len; j++) {
                        skip_meta_value(&r, arr_type, &dummy);
                    }
                }
            }
        /* Split GGUF metadata */
        } else if (str_eq(key, "split.count")) {
            int dummy; m->split_count = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "split.no")) {
            int dummy; m->split_no = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "split.tensors.count")) {
            int dummy; m->split_tensors_count = (int)skip_meta_value(&r, vtype, &dummy);
        } else if (str_eq(key, "granite.attention.scale")
            || str_eq(key, "mistral3.attention.temperature_scale")) {
            /* Attention-logit scale: Granite 4.x stores 1/sqrt(head_dim)
             * explicitly (attention.scale); Mistral 3 stores an attention
             * temperature (temperature_scale, e.g. 0.1). 0.0f = default. */
            if (vtype == GGUF_META_FLOAT32) {
                cfg->attn_score_scale = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
        } else if (str_eq(key, "granite.embedding_scale")
            || str_eq(key, "granite.residual_scale")
            || str_eq(key, "granite.logit_scale")) {
            float v = 1.0f;
            if (vtype == GGUF_META_FLOAT32) {
                v = read_f32(&r);
            } else {
                skip_meta_value_warn(&r, vtype, key.str);
            }
            if (str_eq(key, "granite.embedding_scale")) {
                cfg->embd_scale = v;
            } else if (str_eq(key, "granite.logit_scale")) {
                cfg->logit_scale = v;
            } else if (v != 1.0f) {
                fprintf(stderr, "WARN: granite.residual_scale=%g is not supported; ignoring\n", v);
            }
        } else if (cfg->is_muse_glimmer && str_eq(key, "muse-glimmer.final_logit_softcapping")) {
            if (vtype == GGUF_META_FLOAT32) cfg->f_final_logit_softcapping = read_f32(&r);
            else skip_meta_value_warn(&r, vtype, key.str);
        } else if (cfg->is_muse_glimmer && str_eq(key, "muse-glimmer.logit_scale")) {
            if (vtype == GGUF_META_FLOAT32) cfg->logit_scale = read_f32(&r);
            else skip_meta_value_warn(&r, vtype, key.str);
        } else if (cfg->is_muse_glimmer && str_eq(key, "muse-glimmer.rope.freq_base_swa")) {
            if (vtype == GGUF_META_FLOAT32) { cfg->rope_freq_base_swa = read_f32(&r); cfg->rope_freq_base_swa_set = 1; }
            else skip_meta_value_warn(&r, vtype, key.str);
        } else if (cfg->is_muse_glimmer && str_eq(key, "muse-glimmer.attention.value_length")) {
            /* No generic handler: reference asserts head_k == head_v. */
            int dummy; int v = (int)skip_meta_value(&r, vtype, &dummy);
            if (cfg->head_dim > 0 && v != cfg->head_dim)
                fprintf(stderr, "WARN: muse-glimmer attention.value_length=%d != head_dim=%d\n", v, cfg->head_dim);
        } else {
            int dummy; skip_meta_value(&r, vtype, &dummy);
        }
    }

    /* Gemma 4: the gemma4.* keys are read by model_gemma4.c */
    if (cfg->is_gemma4 && gemma4_parse_meta(m) != 0) return -1;

    /* Resolve YaRN original context length: if the GGUF didn't give an
     * explicit "*.rope.scaling.original_context_length", default to the
     * model's own trained context length (n_ctx_train), matching
     * llama-hparams.h. This must happen BEFORE the -c/--ctx-size override
     * below, since that overrides max_seq_len to whatever the user wants
     * to run at (often larger, when the whole point is context extension). */
    if (cfg->rope_ctx_orig == 0) {
        cfg->rope_ctx_orig = (uint32_t)cfg->max_seq_len;
    }

    /* Apply user-specified context length override (-c option) */
    if (max_seq_len > 0) {
        cfg->max_seq_len = max_seq_len;
    } else if (cfg->is_deepseek41 && cfg->max_seq_len > 65536) {
        /* DeepSeek V4.1 advertises context_length = 1048576. Honouring that
         * without -c sizes the KV/compressor state for a million tokens, which
         * for this model is multiple GB of RAM for a context nothing here can
         * fill in reasonable time, and on a small box it just OOMs. Say so
         * rather than letting the allocation fail somewhere less obvious.
         * (main.txt: "ALWAYS limit context size with the -c option!") */
        fprintf(stderr,
                "NOTE: deepseek41 advertises context_length=%d; pass -c N to cap it.\n"
                "      The compressed-KV stores, compressor rings and raw window are all\n"
                "      sized from this, so an uncapped run reserves far more RAM than a\n"
                "      prompt of this size needs. e.g. -c 4096.\n",
                cfg->max_seq_len);
    }

    /* ---- Split GGUF: detect and prepare ---- */
    {
        int total_splits = m->split_count > 1 ? m->split_count : 1;
        m->n_splits = total_splits;

        if (total_splits > 1) {
            /* Derive prefix from first split path */
            char prefix[512];
            if (!split_path_prefix(prefix, sizeof(prefix), m->first_split_path)) {
                fprintf(stderr, "Split model: could not derive prefix from path '%s'\n", m->first_split_path);
                return -1;
            }

            fprintf(stderr, "Split model: %d splits, total tensors=%d\n",
                    total_splits, m->split_tensors_count);

            /* Mmap remaining splits */
            for (int si = 1; si < total_splits; si++) {
                char split_path[512];
                split_path_build(split_path, sizeof(split_path), prefix, si, total_splits);

                if (mmap_one_file(&m->splits[si], split_path) != 0) {
                    /* Clean up already-mapped splits */
                    for (int sj = 1; sj <= si; sj++) munmap_one_file(&m->splits[sj]);
                    return -1;
                }
                prepare_mmap(m->splits[si].mmap_addr, m->splits[si].mmap_size);
            }
        }
    }

    /* Validate required config fields before using them */
    if (cfg->n_embd <= 0 || cfg->n_heads <= 0 || cfg->n_layers <= 0) {
        fprintf(stderr, "Model architecture not recognized (n_embd=%d n_heads=%d n_layers=%d)\n",
                cfg->n_embd, cfg->n_heads, cfg->n_layers);
        return -1;
    }

    /* head_dim: use GGUF's attention.key_length if set (Qwen3), else derive */
    if (cfg->head_dim <= 0) {
        cfg->head_dim = cfg->n_embd / cfg->n_heads;
    }

    /* GPT-2 defaults: no GQA, MHA with n_kv_heads = n_heads */
    if (cfg->is_gpt2) {
        if (cfg->n_kv_heads <= 0) cfg->n_kv_heads = cfg->n_heads;
        /* GPT-2 uses learned positional embeddings, not RoPE */
        cfg->rope_type = -1; /* -1 = no RoPE */
    }

    /* StableLM defaults */
    if (cfg->is_stablelm) {
        if (cfg->rope_freq_base <= 0) cfg->rope_freq_base = 10000.0f;
        if (cfg->rope_dim <= 0) cfg->rope_dim = cfg->head_dim;
        /* Clio/StableLM: no space prefix prepend (transformers doesn't prepend) */
        m->tok_add_space_prefix = 0;
        /* StableLM uses HF half-split RoPE (rope_type=1), NOT llama pairwise (0).
         * The GGUF conversion does NOT permute Q/K weight rows, so PicoLM must
         * pair (q[i], q[i+half]) instead of (q[2i], q[2i+1]).
         * Verified: PicoLM bq[:4] matches HF q_proj[:4] unpermuted. */
        cfg->rope_type = 1;
    }

    /* GPTNeoX (Krake v2) defaults */
    if (cfg->is_gptneox) {
        if (cfg->n_kv_heads <= 0) cfg->n_kv_heads = cfg->n_heads; /* MHA, no GQA */
        if (cfg->rope_freq_base <= 0) cfg->rope_freq_base = 10000.0f;
        if (cfg->rope_dim <= 0) cfg->rope_dim = cfg->head_dim;
        /* GPTNeoX uses NeoX split-halves RoPE (rope_type=1), NOT pairwise (0).
         * Verified: llama.cpp uses GGML_ROPE_TYPE_NEOX for GPTNeoX.
         * Pairs (q[i], q[i+half_rot]) instead of (q[2i], q[2i+1]). */
        cfg->rope_type = 1;
        /* GPTNeoX uses parallel residual */
        if (!cfg->use_parallel_residual) cfg->use_parallel_residual = 1;
    }

    /* Spark-X2.5 defaults */
    if (cfg->is_spark25) {
        if (cfg->n_kv_heads <= 0) cfg->n_kv_heads = cfg->n_heads;
        if (cfg->rope_freq_base <= 0) cfg->rope_freq_base = 5000000.0f;
        if (cfg->rope_dim <= 0) cfg->rope_dim = cfg->head_dim;
        if (cfg->rope_dim_swa <= 0) cfg->rope_dim_swa = cfg->head_dim;
        if (cfg->rope_freq_base_swa <= 0) cfg->rope_freq_base_swa = 10000.0f;
        /* Spark uses GPT-NeoX RoPE (consecutive pairs, llama.cpp: LLAMA_ROPE_TYPE_NEOX) */
        cfg->rope_type = 1;
    }

    /* Gemma-3n defaults */
    if (cfg->is_gemma3n) {
        if (cfg->n_altup <= 0) cfg->n_altup = 4;
        if (cfg->i_altup_act < 0) cfg->i_altup_act = 0;
        if (cfg->n_embd_altup <= 0) cfg->n_embd_altup = 256;
        if (cfg->n_layer_kv_from_start < 0) cfg->n_layer_kv_from_start = cfg->n_layers;
        if (cfg->f_final_logit_softcapping <= 0) cfg->f_final_logit_softcapping = 30.0f;
        /* Gemma-3n uses NeoX-style RoPE (split halves), not Llama pairwise */
        cfg->rope_type = 1;
        /* Attention scale: 1.0 (no 1/sqrt(head_dim) scaling, QK-norm handles it) */
        cfg->f_attention_scale = 1.0f;
        /* Activation sparsity: first 10 layers use gaussian_topk */
        cfg->n_layer_sparsity = 10;
        cfg->f_sparsity_std_mul = 1.6448533535003662f;
        /* SWA: period 5, window 512. SWA layers use freq_base=10000 */
        cfg->swa_period = 5;
        cfg->rope_freq_base_swa = 10000.0f;
    }

    /* Muse Glimmer 1.5 defaults */
    if (cfg->is_muse_glimmer) {
        if (cfg->n_kv_heads <= 0) cfg->n_kv_heads = cfg->n_heads;
        if (cfg->rope_freq_base <= 0) cfg->rope_freq_base = 500000.0f;
        if (cfg->rope_dim <= 0) cfg->rope_dim = cfg->head_dim;
        cfg->rope_type = 0; /* pairwise/NORM: conversion unpermuted Q/K */
        /* Fallback only when the GGUF gave no explicit pattern; the
         * explicit sliding_window_pattern in the shipped GGUF wins. */
        cfg->swa_period = 4;
        if (!cfg->rope_freq_base_swa_set && cfg->rope_freq_base > 0)
            cfg->rope_freq_base_swa = cfg->rope_freq_base;
    }

    /* Amazon Ergo defaults */
    if (cfg->is_ergo) {
        if (cfg->n_kv_heads <= 0) cfg->n_kv_heads = cfg->n_heads;
        if (cfg->rope_dim <= 0) cfg->rope_dim = cfg->head_dim;
        /* Ergo uses pairwise (Llama-style) RoPE: consecutive pairs (2i,2i+1) */
        cfg->rope_type = 0;
        /* Default expert scale if not set */
        if (cfg->ergo_expert_scale <= 0.0f) cfg->ergo_expert_scale = 2.82843f;
        /* Default global_period if not explicitly set */
        if (cfg->ergo_global_period <= 0) cfg->ergo_global_period = 4;
        /* Default leading dense blocks */
        if (cfg->n_layer_dense_lead <= 0) cfg->n_layer_dense_lead = 1;
    }

    /* ---- Resolve per-layer SWA window sizes (n_swa_layer[]) ----
     * This is the single step that turns whatever the GGUF file (or the
     * family defaults just above) provided into the per-layer array every
     * attention code path actually consults -- CPU decode/prefill, every
     * GPU backend's decode/prefill kernels, all of it (see model.h's
     * n_swa_layer[] doc comment). Runs once n_layers is final, in
     * priority order:
     *   1. an explicit per-layer boolean pattern read from the GGUF file
     *      itself (has_swa_pattern, from any "*.attention.sliding_window_
     *      pattern" key -- architecture-agnostic, see key_has_suffix());
     *   2. a period, either read directly from the GGUF or defaulted for
     *      a known family above (e.g. Gemma-3n's swa_period=5);
     *   3. if only a window size was given with no pattern/period at all,
     *      every layer is SWA (covers "one fixed window for the whole
     *      model" architectures, e.g. Gemma-3's simple case);
     *   4. otherwise every entry is 0 (full attention) -- the no-op case
     *      for every model family that predates SWA (Llama, Mistral, Qwen,
     *      GPT-2, ...) and the only case those families ever hit.
     * A brand new SWA architecture in the future needs nothing beyond
     * whichever of the above its GGUF export already matches -- no
     * attention-kernel changes, on any backend, ever again. */
    memset(cfg->n_swa_layer, 0, sizeof(cfg->n_swa_layer));
    /* Ergo: explicit global_period-based SWA pattern takes priority.
     * Layers where (l+1) % global_period == 0 use global attention,
     * all others use sliding window. */
    if (cfg->is_ergo && cfg->ergo_global_period > 0 && cfg->n_swa > 0) {
        for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
            cfg->n_swa_layer[l] = ((l + 1) % cfg->ergo_global_period == 0) ? 0 : cfg->n_swa;
        }
    } else if (cfg->n_swa > 0) {
        if (cfg->has_swa_pattern) {
            for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
                int is_swa = (l < cfg->n_swa_pattern_len) ? cfg->swa_layer_bool[l] : 0;
                cfg->n_swa_layer[l] = is_swa ? cfg->n_swa : 0;
            }
        } else if (cfg->swa_period > 0) {
            for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
                int is_swa = (l % cfg->swa_period) < (cfg->swa_period - 1);
                cfg->n_swa_layer[l] = is_swa ? cfg->n_swa : 0;
            }
        } else {
            for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) cfg->n_swa_layer[l] = cfg->n_swa;
        }
    }
    /* ---- Parse tensor info entries (split-aware) ---- */
    /* tensor_info_t with split_idx */
    typedef struct {
        gguf_str_t name;
        uint32_t   n_dims;
        uint64_t   dims[4];
        uint32_t   type;
        uint64_t   offset;
        int        split_idx;
    } tensor_info_t;

    /* Total tensor count: use split.tensors.count if split, else header n_tensors */
    uint64_t total_tensor_count = (m->split_tensors_count > 0) ? (uint64_t)m->split_tensors_count : n_tensors;

    /* calloc, not malloc: tensor entries with n_dims == 0 (scalar tensors,
     * e.g. hieronymus.eng_gate_scale) never write dims[], so dims[] must
     * start zeroed -- an uninitialized dims[0] makes the bounds check
     * below compute a bogus row size and reject the file. */
    tensor_info_t *tinfos = (tensor_info_t *)calloc(total_tensor_count, sizeof(tensor_info_t));
    if (!tinfos) { fprintf(stderr, "OOM allocating tensor info\n"); return -1; }

    /* Parse tensor tables from each split */
    {
        uint64_t tidx = 0;
        for (int si = 0; si < m->n_splits; si++) {
            reader_t sr;
            uint64_t s_n_tensors;

            if (si == 0) {
                /* Split 0: we already parsed metadata, reader 'r' is positioned after it.
                 * We need the per-file n_tensors. Re-read header to get it, then reuse
                 * the existing reader position (after metadata) for tensor entries. */
                {
                    reader_t hr = (reader_t){ .data = (const uint8_t *)m->splits[0].mmap_addr,
                                              .pos = 0, .size = m->splits[0].mmap_size };
                    (void)read_u32(&hr); /* magic */
                    (void)read_u32(&hr); /* version */
                    s_n_tensors = read_u64(&hr);
                }
                /* Continue reading tensor entries from 'r' (positioned after metadata) */
                for (uint64_t ti = 0; ti < s_n_tensors; ti++) {
                    tinfos[tidx].name     = read_gguf_string(&r);
                    tinfos[tidx].n_dims   = read_u32(&r);
                    for (uint32_t d = 0; d < tinfos[tidx].n_dims; d++) {
                        tinfos[tidx].dims[d] = read_u64(&r);
                    }
                    tinfos[tidx].type     = read_u32(&r);
                    tinfos[tidx].offset   = read_u64(&r);
                    tinfos[tidx].split_idx = 0;
                    tidx++;
                }
                /* tensor_data_base for split 0: after all tensor entries in split 0 */
                m->tensor_data_base[0] = (r.pos + cfg->alignment - 1) & ~((size_t)cfg->alignment - 1);
            } else {
                /* Other splits: parse from scratch */
                sr = (reader_t){ .data = (const uint8_t *)m->splits[si].mmap_addr,
                                .pos = 0, .size = m->splits[si].mmap_size };
                (void)read_u32(&sr); /* magic */
                (void)read_u32(&sr); /* version */
                s_n_tensors = read_u64(&sr);
                uint64_t s_n_metadata = read_u64(&sr);
                for (uint64_t mi = 0; mi < s_n_metadata; mi++) {
                    (void)read_gguf_string(&sr);
                    uint32_t svtype = read_u32(&sr);
                    int dummy;
                    skip_meta_value(&sr, svtype, &dummy);
                }

                for (uint64_t ti = 0; ti < s_n_tensors; ti++) {
                    tinfos[tidx].name     = read_gguf_string(&sr);
                    tinfos[tidx].n_dims   = read_u32(&sr);
                    for (uint32_t d = 0; d < tinfos[tidx].n_dims; d++) {
                        tinfos[tidx].dims[d] = read_u64(&sr);
                    }
                    tinfos[tidx].type     = read_u32(&sr);
                    tinfos[tidx].offset   = read_u64(&sr);
                    tinfos[tidx].split_idx = si;
                    tidx++;
                }
                /* tensor_data_base: after tensor entries */
                m->tensor_data_base[si] = (sr.pos + cfg->alignment - 1) & ~((size_t)cfg->alignment - 1);
            }
        }
        /* Verify tensor count matches */
        if (tidx != total_tensor_count) {
            fprintf(stderr, "Split model: expected %lu tensors but got %lu\n",
                    (unsigned long)total_tensor_count, (unsigned long)tidx);
            free(tinfos);
            return -1;
        }
    }

    /* Detect MTP (Multi-Token Prediction) layers by scanning for "nextn" tensors */
    cfg->has_mtp = 0;
    cfg->n_mtp_layers = 0;
    for (uint64_t i = 0; i < total_tensor_count; i++) {
        if (strstr(tinfos[i].name.str, "nextn.") && tinfos[i].name.len > 0) {
            cfg->has_mtp = 1;
            break;
        }
    }

    model_weights_t *w = &m->weights;
    memset(w, 0, sizeof(*w));

    /* Hieronymus: restore the loop/engram metadata that the metadata pass wrote
     * to the config. The memset just zeroed m->weights.hiero (including these
     * fields, which were set from the GGUF metadata), so copy them back. The
     * per-tensor pointers (loop_g1/g2, eng_table, ...) are re-set by the tensor
     * matchers below. */
    if (cfg->is_hieronymus) {
        hieronymus_weights_t *hw = &w->hiero;
        hw->n_loop      = cfg->hiero_n_loop;
        for (int i = 0; i < 8; i++) hw->loop_pass[i] = cfg->hiero_loop_pass[i];
        hw->eng_vlayer  = cfg->hiero_eng_vlayer;
        hw->eng_buckets = cfg->hiero_eng_buckets;
        hw->eng_dim     = cfg->hiero_eng_dim;
        /* v3 PLE metadata (tensor pointers are bound below). */
        hw->ple_n_sites = cfg->hiero_n_ple_sites;
        hw->ple_edim = cfg->hiero_ple_edim;
        hw->ple_head_dim = cfg->hiero_ple_head_dim;
        for (int i = 0; i < 8; i++) hw->ple_primes[i] = cfg->hiero_ple_primes[i];
        hw->ple_offs[0] = 0;
        for (int i = 1; i < 8; i++) hw->ple_offs[i] = hw->ple_offs[i - 1] + hw->ple_primes[i - 1];
        for (int i = 0; i < cfg->hiero_n_ple_sites && i < 16; i++)
            hw->ple_site_pass[i] = cfg->hiero_ple_sites[i];
    }

    /* GLM-5 / DeepSeek V3: allocate the per-layer extension array (zeroed).
     * DeepSeek reuses the same struct: mla_q_a / mla_q_b / mla_kv_a_mqa /
     * mla_k_b / mla_v_b / exp_probs_b all have the same meaning. */
    if (cfg->is_glm5 || cfg->is_deepseek2) {
        w->glm5 = (glm5_layer_weights_t *)calloc(MAX_LAYERS, sizeof(glm5_layer_weights_t));
        if (!w->glm5) { fprintf(stderr, "OOM: glm5 layer weights\n"); return -1; }
    }

    if (cfg->is_qwen4) {
        w->q4 = (qwen4_layer_weights_t *)calloc(MAX_LAYERS, sizeof(qwen4_layer_weights_t));
        if (!w->q4) { fprintf(stderr, "OOM: qwen4 layer weights\n"); return -1; }
        w->q4g.ple_scale = 1.0f;
    }

    if (cfg->is_deepseek41) {
        w->dsv41 = (dsv41_layer_weights_t *)calloc(MAX_LAYERS, sizeof(dsv41_layer_weights_t));
        if (!w->dsv41) { fprintf(stderr, "OOM: dsv41 layer weights\n"); return -1; }
        w->dsv41_per_layer_embd_scale = 1.0f;
    }

    for (uint64_t i = 0; i < total_tensor_count; i++) {
        /* Resolve tensor pointer from the correct split's mmap region */
        int si = tinfos[i].split_idx;
        size_t off = m->tensor_data_base[si] + tinfos[i].offset;
        gguf_type_t qtype = (gguf_type_t)tinfos[i].type;
        /* Normalize ik_llama GGUF type aliases: 208 is Q8_0_R8 in some GGUFs
         * (same layout as 203, just a different type ID assignment). */
        if (qtype == (gguf_type_t)208)
            qtype = GGUF_TYPE_Q8_0_R8;
        /* Check tensor data is within file bounds. A scalar tensor
         * (n_dims == 0) is a single element, whatever its type. */
        size_t row_sz = gguf_type_row_size(qtype, tinfos[i].n_dims ? (int)tinfos[i].dims[0] : 1);
            size_t rows = 1;
            for (uint32_t _d = 1; _d < tinfos[i].n_dims; _d++) rows *= tinfos[i].dims[_d];
            size_t sz = rows * row_sz;
            if (off + sz > m->splits[si].mmap_size) {
                fprintf(stderr, "ERROR: tensor '%.*s' data extends beyond file bounds (offset=%lu, size=%lu, file=%lu). Model is corrupted or incomplete.\n",
                        (int)tinfos[i].name.len, tinfos[i].name.str, (unsigned long)off, (unsigned long)sz, (unsigned long)m->splits[si].mmap_size);
                free(tinfos);
                return -1;
            }
        const void *ptr = (const uint8_t *)m->splits[si].mmap_addr + off;

        if (str_eq(tinfos[i].name, "token_embd.weight")) {
            w->token_embd = ptr; w->type_token_embd = qtype;
            if (tinfos[i].n_dims >= 2) w->hiero.emb_row_len = (int)tinfos[i].dims[0];
        } else if (str_eq(tinfos[i].name, "output_norm.weight")) {
            w->output_norm = ptr; w->type_output_norm = qtype;
        } else if (str_eq(tinfos[i].name, "output_norm.bias")) {
            w->output_norm_bias = ptr; /* GPT-2: [n_embd] F32 */
        } else if (str_eq(tinfos[i].name, "output.weight")) {
            w->output = ptr; w->type_output = qtype;
            if (tinfos[i].n_dims >= 2) w->hiero.emb_row_len = (int)tinfos[i].dims[0];
        } else if (str_eq(tinfos[i].name, "position_embd.weight")) {
            w->position_embd = ptr; w->type_position_embd = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.g1")) {
            w->hiero.g1 = ptr; w->hiero.type_g1 = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.g2")) {
            w->hiero.g2 = ptr; w->hiero.type_g2 = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.g1_post")) {
            w->hiero.g1_post = ptr; w->hiero.type_g1_post = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.g2_post")) {
            w->hiero.g2_post = ptr; w->hiero.type_g2_post = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.canon_w")) {
            w->hiero.canon_w = ptr; w->hiero.type_canon_w = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.v_lambdas")) {
            w->hiero.v_lambdas = ptr; w->hiero.type_v_lambdas = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.attn_gate_w")) {
            w->hiero.attn_gate_w = ptr; w->hiero.type_attn_gate_w = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.attn_gate_b")) {
            w->hiero.attn_gate_b = ptr; w->hiero.type_attn_gate_b = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.ple_table")) {
            w->hiero.ple_table = ptr; w->hiero.type_ple_table = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.canon_lut")) {
            w->hiero.canon_lut = ptr; w->hiero.type_canon_lut = qtype;
        } else if (cfg->is_hieronymus && tinfos[i].name.len > 21 &&
                   memcmp(tinfos[i].name.str, "hieronymus.ple_sites.", 21) == 0) {
            /* hieronymus.ple_sites.<i>.<n_eng|w_g|b_g|w_v|g_eng_post> */
            const char *rest = tinfos[i].name.str + 21;
            int si = 0;
            while (rest[si] >= '0' && rest[si] <= '9') { si = si * 10 + (rest[si] - '0'); rest++; }
            if (rest[0] == '.') rest++;
            if (si >= 0 && si < 16) {
                    hiero_ple_site_t *site = &w->hiero.ple_sites[si];
                size_t rlen = (size_t)(tinfos[i].name.str + tinfos[i].name.len - rest);
                if (rlen == 5 && memcmp(rest, "n_eng", 5) == 0) { site->n_eng = ptr; site->type_n_eng = qtype; }
                else if (rlen == 3 && memcmp(rest, "w_g", 3) == 0) { site->w_g = ptr; site->type_w_g = qtype; if (tinfos[i].n_dims >= 2) site->row_len_g = (int)tinfos[i].dims[0]; }
                else if (rlen == 3 && memcmp(rest, "b_g", 3) == 0) { site->b_g = ptr; site->type_b_g = qtype; }
                else if (rlen == 3 && memcmp(rest, "w_v", 3) == 0) { site->w_v = ptr; site->type_w_v = qtype; if (tinfos[i].n_dims >= 2) site->row_len_v = (int)tinfos[i].dims[0]; }
                else if (rlen == 10 && memcmp(rest, "g_eng_post", 10) == 0) { site->g_eng_post = ptr; site->type_g_eng_post = qtype; }

            }
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.loop_gate")) {
            /* [n_loop] blend gates for the loop-repeat passes */
            hieronymus_weights_t *hw = &w->hiero;
            if (qtype == GGUF_TYPE_F32) {
                const float *g = (const float *)ptr;
                for (int j = 0; j < hw->n_loop && j < 8; j++) hw->loop_gate[j] = g[j];
            } else {
                float tmp[8];
                dequantize_row(ptr, tmp, hw->n_loop, qtype);
                for (int j = 0; j < hw->n_loop && j < 8; j++) hw->loop_gate[j] = tmp[j];
            }
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.loop_g1")) {
            /* [n_loop][n_embd] attention-norm gains for the loop-repeat passes */
            w->hiero.loop_g1 = ptr; w->hiero.type_loop_g1 = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.loop_g2")) {
            /* [n_loop][n_embd] post-attention-norm gains for the loop-repeat passes */
            w->hiero.loop_g2 = ptr; w->hiero.type_loop_g2 = qtype;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.eng_table")) {
            w->hiero.eng_table = ptr; w->hiero.type_eng_table = qtype;
            if (tinfos[i].n_dims >= 2) w->hiero.eng_table_row_len = (int)tinfos[i].dims[0];
            w->hiero.eng_post_loop = 1;   /* 2/3/4-gram post_loop hash variant */
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.eng_proj")) {
            w->hiero.eng_proj = ptr; w->hiero.type_eng_proj = qtype;
            if (tinfos[i].n_dims >= 2) w->hiero.eng_proj_row_len = (int)tinfos[i].dims[0];
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.eng_gate_scale")) {
            float v; dequantize_row(ptr, &v, 1, qtype);
            w->hiero.eng_gate_scale = v;
        } else if (cfg->is_hieronymus && str_eq(tinfos[i].name, "hieronymus.eng_gate_bias")) {
            float v; dequantize_row(ptr, &v, 1, qtype);
            w->hiero.eng_gate_bias = v;
        } else {
            int layer = -1;
            char suffix[64] = {0};

            if (tinfos[i].name.len > 4 && memcmp(tinfos[i].name.str, "blk.", 4) == 0) {
                const char *p = tinfos[i].name.str + 4;
                const char *end = tinfos[i].name.str + tinfos[i].name.len;
                layer = 0;
                while (p < end && *p >= '0' && *p <= '9') {
                    layer = layer * 10 + (*p - '0');
                    p++;
                }
                if (p < end && *p == '.') {
                    p++;
                    size_t slen = (size_t)(end - p);
                    if (slen < sizeof(suffix)) {
                        memcpy(suffix, p, slen);
                        suffix[slen] = '\0';
                    }
                }
            }

            if (layer >= 0 && layer < MAX_LAYERS) {
                layer_weights_t *lw = &w->layers[layer];
                glm5_layer_weights_t *gw = w->glm5 ? &w->glm5[layer] : NULL;
                if (strcmp(suffix, "attn_norm.weight") == 0) {
                    lw->attn_norm = ptr; lw->type_attn_norm = qtype;
                } else if (strcmp(suffix, "attn_q.weight") == 0) {
                    lw->attn_q = ptr;
                    lw->row_len_q = (int)tinfos[i].dims[0]; lw->type_attn_q = qtype;
                    if (cfg->is_glm5 && tinfos[i].n_dims >= 2) {
                        /* attn_q only exists on KDA layers: [n_embd, d_inner].
                         * d_inner = dims[1] (output rows). This is authoritative:
                         * attention.key_length is unreliable across GGUF versions. */
                        cfg->glm5_kda_d_inner = (int)tinfos[i].dims[1];
                        cfg->glm5_kda_d_inner_set = 1;
                    }
                } else if (strcmp(suffix, "attn_k.weight") == 0) {
                    lw->attn_k = ptr;
                    lw->row_len_k = (int)tinfos[i].dims[0]; lw->type_attn_k = qtype; lw->is_attn_layer = 1;
                } else if (strcmp(suffix, "attn_v.weight") == 0) {
                    lw->attn_v = ptr;
                    lw->row_len_v = (int)tinfos[i].dims[0]; lw->type_attn_v = qtype; lw->is_attn_layer = 1;
                } else if (strcmp(suffix, "attn_output.weight") == 0) {
                    lw->attn_output = ptr;
                    lw->row_len_out = (int)tinfos[i].dims[0]; lw->type_attn_output = qtype;
                } else if (strcmp(suffix, "attn_q_norm.weight") == 0) {
                    lw->attn_q_norm = ptr; lw->type_attn_q_norm = qtype;
                } else if (strcmp(suffix, "attn_k_norm.weight") == 0) {
                    lw->attn_k_norm = ptr; lw->type_attn_k_norm = qtype;
                } else if (strcmp(suffix, "ffn_norm.weight") == 0 ||
                           strcmp(suffix, "ffn_norm") == 0) {
                    /* Ergo: ffn_norm is the FFN-input RMSNorm (E_FN), separate from
                     * post_attn_norm which is the attention ERGO_MIX norm weight (E_AP).
                     * For other models, ffn_norm is the same as post_attn_norm.
                     * NOTE: Falcon-H1 (and its safetensors) name this tensor
                     * "ffn_norm" WITHOUT the ".weight" suffix, unlike every other
                     * model family -- accept both spellings. */
                    if (cfg->is_ergo) {
                        lw->ffn_input_norm = ptr; lw->type_ffn_input_norm = qtype;
                    } else {
                        lw->post_attn_norm = ptr; lw->type_post_attn_norm = qtype;
                    }
                } else if (strcmp(suffix, "post_attn_norm.weight") == 0) {
                    /* Ergo: this is E_AP (attention ERGO_MIX norm weight).
                     * For other models this shouldn't appear (they use ffn_norm or
                     * post_attention_norm instead). Bind to post_attn_norm for reuse. */
                    lw->post_attn_norm = ptr; lw->type_post_attn_norm = qtype;
                } else if (strcmp(suffix, "post_attention_norm.weight") == 0) {
                    /* Standard models (Llama, Qwen2/3/3.5/3.6): this is the
                     * FFN pre-norm (alias for ffn_norm).
                     * Gemma-3n / Muse-Glimmer: separate attention post-norm
                     * (ffn_norm exists too). */
                    if (cfg->is_gemma3n || cfg->is_muse_glimmer) {
                        lw->attn_post_norm = ptr; lw->type_attn_post_norm = qtype;
                    } else {
                        lw->post_attn_norm = ptr; lw->type_post_attn_norm = qtype;
                    }
                } else if (strcmp(suffix, "ffn_gate.weight") == 0) {
                    lw->ffn_gate = ptr;
                    lw->row_len_gate = (int)tinfos[i].dims[0]; lw->type_ffn_gate = qtype;
                } else if (strcmp(suffix, "ffn_down.weight") == 0) {
                    lw->ffn_down = ptr;
                    lw->row_len_down = (int)tinfos[i].dims[0]; lw->type_ffn_down = qtype;
                } else if (strcmp(suffix, "ffn_up.weight") == 0) {
                    lw->ffn_up = ptr; lw->type_ffn_up = qtype;
                }
                /* LongRoPE per-dimension frequency factors, F32 [n_rot/2] */
                else if (strcmp(suffix, "rope_factors_long.weight") == 0) {
                    lw->rope_factors_long = ptr;
                } else if (strcmp(suffix, "rope_factors_short.weight") == 0) {
                    lw->rope_factors_short = ptr;
                } else if (strcmp(suffix, "rope_freqs.weight") == 0) {
                    lw->rope_freqs = ptr;
                }
                /* MoE tensors (qwen35moe) */
                else if (strcmp(suffix, "ffn_gate_exps.weight") == 0) {
                    lw->ffn_gate_exps = ptr; lw->type_ffn_gate_exps = qtype;
                } else if (strcmp(suffix, "ffn_up_exps.weight") == 0) {
                    lw->ffn_up_exps = ptr; lw->type_ffn_up_exps = qtype;
                } else if (strcmp(suffix, "ffn_down_exps.weight") == 0) {
                    lw->ffn_down_exps = ptr; lw->type_ffn_down_exps = qtype;
                } else if (strcmp(suffix, "ffn_gate_inp.weight") == 0) {
                    lw->ffn_gate_inp = ptr; lw->type_ffn_gate_inp = qtype;
                } else if (strcmp(suffix, "ffn_gate_inp_shexp.weight") == 0) {
                    lw->ffn_gate_inp_shexp = ptr; lw->type_ffn_gate_inp_shexp = qtype;
                } else if (strcmp(suffix, "ffn_gate_shexp.weight") == 0) {
                    lw->ffn_gate_shexp = ptr; lw->type_ffn_gate_shexp = qtype;
                    /* Some GGUFs leave out expert_shared_feed_forward_length:
                     * the shared expert's width is the tensor's output rows. */
                    if (cfg->n_ff_shexp <= 0 && tinfos[i].n_dims >= 2)
                        cfg->n_ff_shexp = (int)tinfos[i].dims[1];
                } else if (strcmp(suffix, "ffn_up_shexp.weight") == 0) {
                    lw->ffn_up_shexp = ptr; lw->type_ffn_up_shexp = qtype;
                } else if (strcmp(suffix, "ffn_down_shexp.weight") == 0) {
                    lw->ffn_down_shexp = ptr; lw->type_ffn_down_shexp = qtype;
                }
                /* Amazon Ergo specific tensors */
                else if (strcmp(suffix, "attn_residual.weight") == 0) {
                    lw->attn_residual = ptr; lw->type_attn_residual = qtype;
                } else if (strcmp(suffix, "post_ffn_norm.weight") == 0) {
                    lw->post_ffn_norm = ptr; lw->type_post_ffn_norm = qtype;
                } else if (strcmp(suffix, "ffn_residual.weight") == 0) {
                    lw->ffn_residual = ptr; lw->type_ffn_residual = qtype;
                } else if (strcmp(suffix, "ffn_exp_norm.weight") == 0) {
                    lw->ffn_exp_norm = ptr; /* F32 */
                } else if (strcmp(suffix, "ffn_shexp_norm.weight") == 0) {
                    lw->ffn_shexp_norm = ptr; /* F32 */
                } else if (strcmp(suffix, "exp_probs_b.weight") == 0) {
                    lw->exp_probs_b = ptr; /* F32 */
                }
                /* ---- Amazon Ergo, llama.cpp converter naming (conversion/ergo.py) ----
                 * Same slots, different names. The two residual tensors hold the
                 * PRE-BAKED scale (see cfg->ergo_prebaked_gates), not the raw ds4
                 * gate logits, and the post norm holds norm*sigmoid(w). The forward
                 * pass only branches on the flag. */
                else if (cfg->is_ergo && strcmp(suffix, "attn_resid_scale.weight") == 0) {
                    lw->attn_residual = ptr; lw->type_attn_residual = qtype;
                } else if (cfg->is_ergo && strcmp(suffix, "ffn_resid_scale.weight") == 0) {
                    lw->ffn_residual = ptr; lw->type_ffn_residual = qtype;
                } else if (cfg->is_ergo && strcmp(suffix, "post_ffw_norm.weight") == 0) {
                    lw->post_ffn_norm = ptr; lw->type_post_ffn_norm = qtype;
                } else if (cfg->is_ergo && strcmp(suffix, "ffn_post_exp_norm.weight") == 0) {
                    lw->ffn_exp_norm = ptr; /* F32 */
                } else if (cfg->is_ergo && strcmp(suffix, "ffn_post_shexp_norm.weight") == 0) {
                    lw->ffn_shexp_norm = ptr; /* F32 */
                } else if (cfg->is_ergo && strcmp(suffix, "exp_probs_b.bias") == 0) {
                    lw->exp_probs_b = ptr; /* F32 */
                }
                /* ---- DeepSeek V4.1-Flash (deepseek41) per-layer tensors ----
                 * Uses dsv41_layer_weights_t (w->dsv41[layer]).
                 * Tensors shared with generic layer_weights_t:
                 *   attn_norm, attn_q_a, attn_q_a_norm, attn_q_b, ffn_norm,
                 *   ffn_gate_inp, exp_probs_b.bias, ffn_gate_exps, ffn_up_exps,
                 *   ffn_down_exps, ffn_gate_shexp, ffn_up_shexp, ffn_down_shexp
                 *   (same names as GLM-5/MoE models, mapped by generic handlers above).
                 * DeepSeek V4.1-specific tensors mapped below. */
#define D41W(sfx, field) \
                else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, sfx) == 0) { \
                    w->dsv41[layer].field = ptr; w->dsv41[layer].type_##field = qtype; }
                D41W("attn_q_a.weight", attn_q_a)
                D41W("attn_q_b.weight", attn_q_b)
                D41W("attn_kv.weight", attn_kv)
                D41W("attn_output_a.weight", attn_output_a)
                D41W("attn_output_b.weight", attn_output_b)
                D41W("hc_attn_fn.weight", hc_attn_fn)
                D41W("hc_ffn_fn.weight", hc_ffn_fn)
                D41W("attn_compressor_kv.weight", attn_compressor_kv)
                D41W("attn_compressor_gate.weight", attn_compressor_gate)
                D41W("indexer.attn_k.weight", idx_attn_k)
                D41W("indexer.attn_q_b.weight", idx_attn_q_b)
                D41W("indexer.proj.weight", idx_proj)
                D41W("engram_kv.weight", engram_kv)
#undef D41W
                /* DeepSeek V4.1: F32-only small tensors (no qtype field needed) */
                else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "attn_q_a_norm.weight") == 0) {
                    w->dsv41[layer].attn_q_a_norm = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "attn_kv_a_norm.weight") == 0) {
                    w->dsv41[layer].attn_kv_a_norm = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "hc_attn_base.weight") == 0) {
                    w->dsv41[layer].hc_attn_base = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "hc_attn_scale.weight") == 0) {
                    w->dsv41[layer].hc_attn_scale = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "hc_ffn_base.weight") == 0) {
                    w->dsv41[layer].hc_ffn_base = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "hc_ffn_scale.weight") == 0) {
                    w->dsv41[layer].hc_ffn_scale = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "attn_sinks.weight") == 0) {
                    w->dsv41[layer].attn_sinks = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "attn_compressor_norm.weight") == 0) {
                    w->dsv41[layer].attn_compressor_norm = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "indexer.k_norm.weight") == 0) {
                    w->dsv41[layer].idx_k_norm = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "engram_gate.weight") == 0) {
                    w->dsv41[layer].engram_gate = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "exp_probs_b.bias") == 0) {
                    w->dsv41[layer].exp_probs_b = ptr;
                } else if (cfg->is_deepseek41 && w->dsv41 && strcmp(suffix, "exp_probs_b_vl.bias") == 0) {
                    w->dsv41[layer].exp_probs_b_vl = ptr;
                }
                /* SSM tensors (Qwen3.5) / GPT-2 fused QKV */
                else if (strcmp(suffix, "attn_qkv.weight") == 0) {
                    lw->attn_qkv = ptr; lw->type_attn_qkv = qtype;
                    /* Only set is_attn_layer for GPT-2/GPTNeoX/Spark models. SSM models with
                     * attn_qkv (Qwen3.6 hybrid) should not be marked as attention
                     * layers here -- the separate attn_k/attn_v loaders set it for
                     * mixed-arch layers that have those tensors. */
                    if (m->config.is_gpt2 || m->config.is_gptneox || m->config.is_spark25) lw->is_attn_layer = 1;
                } else if (strcmp(suffix, "attn_qkv_gate.weight") == 0) {
                    /* SenseNova-Loop v2: fused attn_qkv + attn_gate_ssm.
                     * Stored as [n_embd, conv_dim + value_dim], split at load. */
                    lw->attn_qkv_gate = ptr; lw->type_attn_qkv_gate = qtype;
                } else if (strcmp(suffix, "attn_gate.weight") == 0) {
                    if (cfg->is_muse_glimmer) {
                        /* Muse-Glimmer: [n_embd, n_heads*head_dim] gate
                         * (wqkv_gate), distinct from Spark's head-wise gate. */
                        lw->attn_gate_w = ptr; lw->type_attn_gate_w = qtype;
                    } else if (cfg->is_spark25) {
                        /* Spark-X2.5: [n_embd, n_head] head-wise gate */
                        lw->attn_gate = ptr; lw->type_attn_gate = qtype;
                    } else {
                        /* SSM (Qwen3.5): [n_embd, value_dim] gate */
                        lw->attn_gate_ssm = ptr; lw->type_attn_gate_ssm = qtype;
                    }
                } else if (!cfg->is_glm5 && strcmp(suffix, "ssm_a") == 0) {
                    lw->ssm_a = ptr; lw->type_ssm_a = qtype;
                } else if (strcmp(suffix, "ssm_alpha.weight") == 0) {
                    lw->ssm_alpha = ptr; lw->type_ssm_alpha = qtype;
                } else if (!cfg->is_glm5 && strcmp(suffix, "ssm_beta_alpha.weight") == 0) {
                    /* SenseNova-Loop v2: fused ssm_beta + ssm_alpha.
                     * Stored as [n_embd, 2*dt_rank], split at load.
                     * Name order "beta_alpha" means beta is first half. */
                    lw->ssm_beta_alpha = ptr; lw->type_ssm_beta_alpha = qtype;
                } else if (!cfg->is_glm5 && strcmp(suffix, "ssm_beta.weight") == 0) {
                    lw->ssm_beta = ptr; lw->type_ssm_beta = qtype;
                } else if (!cfg->is_glm5 && strcmp(suffix, "ssm_conv1d.weight") == 0) {
                    lw->ssm_conv1d = ptr; lw->type_ssm_conv1d = qtype;
                } else if (!cfg->is_glm5 && strcmp(suffix, "ssm_dt.bias") == 0) {
                    lw->ssm_dt = ptr; lw->type_ssm_dt = qtype;
                } else if (!cfg->is_glm5 && strcmp(suffix, "ssm_norm.weight") == 0) {
                    lw->ssm_norm = ptr;
                } else if (!cfg->is_glm5 && strcmp(suffix, "ssm_out.weight") == 0) {
                    lw->ssm_out = ptr; lw->type_ssm_out = qtype;
                } else if (cfg->is_falcon_h1 && strcmp(suffix, "ssm_in.weight") == 0) {
                    lw->ssm_in = ptr; lw->type_ssm_in = qtype;
                } else if (cfg->is_falcon_h1 && strcmp(suffix, "ssm_d") == 0) {
                    lw->ssm_d = ptr;
                } else if (cfg->is_falcon_h1 && strcmp(suffix, "ssm_conv1d.bias") == 0) {
                    lw->ssm_conv1d_b = ptr;
                }
                /* ---- Qwen4 hyper-connection / QSA indexer / PLE tensors ---- */
#define Q4W(sfx, field) \
                else if (cfg->is_qwen4 && w->q4 && strcmp(suffix, sfx) == 0) { \
                    w->q4[layer].field = ptr; w->q4[layer].type_##field = qtype; }
                Q4W("hc_attn_norm.weight", hc_attn_norm)
                Q4W("hc_attn_up.weight", hc_attn_up)
                Q4W("hc_attn_down.weight", hc_attn_down)
                Q4W("hc_attn_inject.weight", hc_attn_inject)
                Q4W("hc_attn_down_inject.weight", hc_attn_down_inject)
                Q4W("hc_ffn_norm.weight", hc_ffn_norm)
                Q4W("hc_ffn_up.weight", hc_ffn_up)
                Q4W("hc_ffn_down.weight", hc_ffn_down)
                Q4W("hc_ffn_inject.weight", hc_ffn_inject)
                Q4W("hc_ffn_down_inject.weight", hc_ffn_down_inject)
                Q4W("indexer.q_proj.weight", idx_q_proj)
                Q4W("indexer.k_proj.weight", idx_k_proj)
                Q4W("indexer.q_norm.weight", idx_q_norm)
                Q4W("indexer.k_norm.weight", idx_k_norm)
                Q4W("ple_key.weight", ple_key)
                Q4W("ple_value.weight", ple_value)
                Q4W("ple_norm_key.weight", ple_norm_key)
                Q4W("ple_norm_query.weight", ple_norm_query)
                Q4W("ple_norm_conv.weight", ple_norm_conv)
                Q4W("ple_conv1d.weight", ple_conv1d)
#undef Q4W
                /* ---- SenseNova-Loop mHC routers (F32, [2*n_embd, 8]) ----
                 * Present on every mHC block (layer_kinds != 0); absent on
                 * plain blocks (kind 0). Always F32 and tiny (8192x8), so
                 * no quant type is recorded. */
                else if (cfg->is_sensenova_loop && strcmp(suffix, "mhc_attn.weight") == 0) {
                    lw->mhc_attn_w = ptr;
                } else if (cfg->is_sensenova_loop && strcmp(suffix, "mhc_attn.bias") == 0) {
                    lw->mhc_attn_b = ptr;
                } else if (cfg->is_sensenova_loop && strcmp(suffix, "mhc_ffn.weight") == 0) {
                    lw->mhc_ffn_w = ptr;
                } else if (cfg->is_sensenova_loop && strcmp(suffix, "mhc_ffn.bias") == 0) {
                    lw->mhc_ffn_b = ptr;
                } else if (cfg->is_sensenova_loop && strcmp(suffix, "hc_attn_fn.weight") == 0) {
                    lw->mhc_attn_w = ptr;
                } else if (cfg->is_sensenova_loop && strcmp(suffix, "hc_attn_fn.bias") == 0) {
                    lw->mhc_attn_b = ptr;
                } else if (cfg->is_sensenova_loop && strcmp(suffix, "hc_ffn_fn.weight") == 0) {
                    lw->mhc_ffn_w = ptr;
                } else if (cfg->is_sensenova_loop && strcmp(suffix, "hc_ffn_fn.bias") == 0) {
                    lw->mhc_ffn_b = ptr;
                }
                /* ---- GLM-5.3-Flash (glm5next) per-layer tensors ----
                 * KDA conv/gate tensors use ssm_* names that clash with the
                 * Qwen SSM fields, so intercept them into the glm5 slots.
                 * attn_q/k/v and attn_output are shared with MLA (a layer is
                 * either KDA or MLA, never both); they land in the generic
                 * lw-> fields and the forward pass disambiguates via
                 * cfg->glm5_layer_is_mla[]. */
                else if (cfg->is_glm5 && strcmp(suffix, "ssm_conv1d_q.weight") == 0) {
                    gw->kda_conv_q = ptr;
                } else if (cfg->is_glm5 && strcmp(suffix, "ssm_conv1d_k.weight") == 0) {
                    gw->kda_conv_k = ptr;
                } else if (cfg->is_glm5 && strcmp(suffix, "ssm_conv1d_v.weight") == 0) {
                    gw->kda_conv_v = ptr;
                } else if (cfg->is_glm5 && strcmp(suffix, "ssm_f_a.weight") == 0) {
                    gw->kda_f_a = ptr; gw->type_kda_f_a = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "ssm_f_b.weight") == 0) {
                    gw->kda_f_b = ptr; gw->type_kda_f_b = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "ssm_g_a.weight") == 0) {
                    gw->kda_g_a = ptr; gw->type_kda_g_a = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "ssm_g_b.weight") == 0) {
                    gw->kda_g_b = ptr; gw->type_kda_g_b = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "ssm_beta.weight") == 0) {
                    gw->kda_beta = ptr; gw->type_kda_beta = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "ssm_a") == 0) {
                    gw->kda_a = ptr;
                } else if ((cfg->is_glm5 || cfg->is_deepseek2) && strcmp(suffix, "exp_probs_b.bias") == 0) {
                    gw->exp_probs_b = ptr;
                } else if (cfg->is_deepseek2 && strcmp(suffix, "ffn_exp_probs_b.bias") == 0) {
                    /* llama.cpp naming for the same tensor (LLM_TENSOR_FFN_EXP_PROBS_B) */
                    gw->exp_probs_b = ptr;
                } else if (cfg->is_glm5 && strcmp(suffix, "ssm_dt.bias") == 0) {
                    gw->kda_dt_bias = ptr;
                } else if (cfg->is_glm5 && strcmp(suffix, "ssm_norm.weight") == 0) {
                    gw->kda_norm = ptr;
                }
                else if (cfg->is_glm5 && strcmp(suffix, "hc_attn_fn.weight") == 0) {
                    gw->hc_attn_fn = ptr; gw->type_hc_attn_fn = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "hc_attn_base.weight") == 0) {
                    gw->hc_attn_base = ptr;
                } else if (cfg->is_glm5 && strcmp(suffix, "hc_attn_scale.weight") == 0) {
                    gw->hc_attn_scale = ptr;
                } else if (cfg->is_glm5 && strcmp(suffix, "hc_ffn_fn.weight") == 0) {
                    gw->hc_ffn_fn = ptr; gw->type_hc_ffn_fn = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "hc_ffn_base.weight") == 0) {
                    gw->hc_ffn_base = ptr;
                } else if (cfg->is_glm5 && strcmp(suffix, "hc_ffn_scale.weight") == 0) {
                    gw->hc_ffn_scale = ptr;
                }
                /* GLM-5 MLA (absorbed, NoPE) and DeepSeek V3 MLA (absorbed,
                 * partial RoPE): attn_q_a/q_a_norm/q_b/kv_a_mqa/kv_a_norm +
                 * split k_b/v_b + attn_output (generic name). DeepSeek's
                 * combined attn_kv_b is decomposed after loading. */
                else if ((cfg->is_glm5 || cfg->is_deepseek2) && strcmp(suffix, "attn_q_a.weight") == 0) {
                    gw->mla_q_a = ptr; gw->type_mla_q_a = qtype;
                } else if ((cfg->is_glm5 || cfg->is_deepseek2) && strcmp(suffix, "attn_q_a_norm.weight") == 0) {
                    gw->mla_q_a_norm = ptr;
                } else if ((cfg->is_glm5 || cfg->is_deepseek2) && strcmp(suffix, "attn_q_b.weight") == 0) {
                    gw->mla_q_b = ptr; gw->type_mla_q_b = qtype;
                } else if ((cfg->is_glm5 || cfg->is_deepseek2) && strcmp(suffix, "attn_kv_a_mqa.weight") == 0) {
                    gw->mla_kv_a_mqa = ptr; gw->type_mla_kv_a_mqa = qtype;
                } else if ((cfg->is_glm5 || cfg->is_deepseek2) && strcmp(suffix, "attn_kv_a_norm.weight") == 0) {
                    gw->mla_kv_a_norm = ptr;
                } else if ((cfg->is_glm5 || cfg->is_deepseek2) && strcmp(suffix, "attn_k_b.weight") == 0) {
                    gw->mla_k_b = ptr; gw->type_mla_k_b = qtype;
                } else if ((cfg->is_glm5 || cfg->is_deepseek2) && strcmp(suffix, "attn_v_b.weight") == 0) {
                    gw->mla_v_b = ptr; gw->type_mla_v_b = qtype;
                } else if (cfg->is_deepseek2 && strcmp(suffix, "attn_kv_b.weight") == 0) {
                    /* Combined [kv_lora, NH*(nope+head_v)]; decomposed after load. */
                    gw->mla_kv_b = ptr; gw->type_mla_kv_b = qtype;
                } else if (cfg->is_deepseek2 && strcmp(suffix, "attn_q.weight") == 0) {
                    /* "lite" variants (V2-Lite, GigaChat3, Kanana-2): no
                     * q_lora_rank, so Q is projected directly. */
                    gw->mla_q = ptr; gw->type_mla_q = qtype;
                }
                /* GLM-5 DSA indexer (MLA layers only) */
                else if (cfg->is_glm5 && strcmp(suffix, "indexer.k_norm.weight") == 0) {
                    gw->idx_k_norm_w = ptr;
                } else if (cfg->is_glm5 && strcmp(suffix, "indexer.k_norm.bias") == 0) {
                    gw->idx_k_norm_b = ptr;
                } else if (cfg->is_glm5 && strcmp(suffix, "indexer.proj.weight") == 0) {
                    gw->idx_proj = ptr; gw->type_idx_proj = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "indexer.attn_k.weight") == 0) {
                    gw->idx_attn_k = ptr; gw->type_idx_attn_k = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "indexer.attn_q_b.weight") == 0) {
                    gw->idx_q_b = ptr; gw->type_idx_q_b = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "indexer_compressor_gate.weight") == 0) {
                    gw->idx_gate = ptr; gw->type_idx_gate = qtype;
                } else if (cfg->is_glm5 && strcmp(suffix, "indexer_compressor_ape.weight") == 0) {
                    gw->idx_ape = ptr; gw->type_idx_ape = qtype;
                }
                /* GLM-5 NextN (MTP) block, layer n_layers-1 */
                else if (cfg->is_glm5 && strncmp(suffix, "nextn.", 6) == 0) {
                    const char *ns = suffix + 6;
                    if (strcmp(ns, "eh_proj.weight") == 0) {
                        m->weights.glm5g.nextn_eh_proj = ptr; m->weights.glm5g.type_nextn_eh_proj = qtype;
                    } else if (strcmp(ns, "enorm.weight") == 0) {
                        m->weights.glm5g.nextn_enorm = ptr;
                    } else if (strcmp(ns, "hnorm.weight") == 0) {
                        m->weights.glm5g.nextn_hnorm = ptr;
                    } else if (strcmp(ns, "shared_head_norm.weight") == 0) {
                        m->weights.glm5g.nextn_shared_head_norm = ptr;
                    }
                }
                /* GLM-4.5 (glm4moe): separate Q/K/V biases and the router's
                 * expert-selection bias (all F32) */
                else if (cfg->is_glm4moe && strcmp(suffix, "attn_q.bias") == 0 && qtype == GGUF_TYPE_F32) {
                    lw->attn_q_bias = ptr;
                } else if (cfg->is_glm4moe && strcmp(suffix, "attn_k.bias") == 0 && qtype == GGUF_TYPE_F32) {
                    lw->attn_k_bias = ptr;
                } else if (cfg->is_glm4moe && strcmp(suffix, "attn_v.bias") == 0 && qtype == GGUF_TYPE_F32) {
                    lw->attn_v_bias = ptr;
                } else if (cfg->is_glm4moe && strcmp(suffix, "exp_probs_b.bias") == 0 && qtype == GGUF_TYPE_F32) {
                    lw->exp_probs_b = ptr;
                }
                /* GPT-2 bias tensors (all F32) */
                else if (strcmp(suffix, "attn_qkv.bias") == 0) {
                    lw->attn_qkv_bias = ptr;
                } else if (strcmp(suffix, "attn_output.bias") == 0) {
                    lw->attn_output_bias = ptr;
                } else if (strcmp(suffix, "ffn_up.bias") == 0) {
                    lw->ffn_up_bias = ptr;
                } else if (strcmp(suffix, "ffn_down.bias") == 0) {
                    lw->ffn_down_bias = ptr;
                }
                /* GPT-2 LayerNorm bias tensors (F32) */
                else if (strcmp(suffix, "attn_norm.bias") == 0) {
                    lw->attn_norm_bias = ptr;
                } else if (strcmp(suffix, "ffn_norm.bias") == 0) {
                    lw->post_attn_norm_bias = ptr;
                }
                /* Gemma-3n tensors */
                else if (strcmp(suffix, "attn_post_norm.weight") == 0) {
                    lw->attn_post_norm = ptr; lw->type_attn_post_norm = qtype;
                } else if (strcmp(suffix, "post_ffw_norm.weight") == 0) {
                    lw->post_ffw_norm = ptr; lw->type_post_ffw_norm = qtype;
                } else if (strcmp(suffix, "per_layer_inp_gate.weight") == 0
                        || strcmp(suffix, "inp_gate.weight") == 0) {
                    lw->per_layer_inp_gate = ptr; lw->type_per_layer_inp_gate = qtype;
                } else if (strcmp(suffix, "per_layer_proj.weight") == 0
                        || strcmp(suffix, "proj.weight") == 0) {
                    lw->per_layer_proj = ptr; lw->type_per_layer_proj = qtype;
                } else if (strcmp(suffix, "per_layer_post_norm.weight") == 0
                        || strcmp(suffix, "post_norm.weight") == 0) {
                    lw->per_layer_post_norm = ptr; lw->type_per_layer_post_norm = qtype;
                } else if (strcmp(suffix, "altup_correct_coef.weight") == 0) {
                    lw->altup_correct_coef = ptr;
                } else if (strcmp(suffix, "altup_correct_scale.weight") == 0) {
                    lw->altup_correct_scale = ptr;
                } else if (strcmp(suffix, "altup_predict_coef.weight") == 0) {
                    lw->altup_predict_coef = ptr;
                } else if (strcmp(suffix, "altup_router.weight") == 0) {
                    lw->altup_router = ptr; lw->type_altup_router = qtype;
                } else if (strcmp(suffix, "altup_router_norm.weight") == 0) {
                    lw->altup_router_norm = ptr;
                } else if (strcmp(suffix, "laurel_l.weight") == 0) {
                    lw->laurel_l = ptr; lw->type_laurel_l = qtype;
                    if (layer == 0 && _SSM_DBG) fprintf(stderr, "DBG laurel_l type=%d\n", qtype);
                    /* Derive laurel_rank from tensor shape [n_embd, laurel_rank] */
                    for (uint64_t ti = 0; ti < total_tensor_count; ti++) {
                        if (tinfos[ti].name.len > 4 && memcmp(tinfos[ti].name.str, "blk.", 4) == 0) {
                            const char *p = tinfos[ti].name.str + 4;
                            int bl = 0;
                            while (*p >= '0' && *p <= '9') { bl = bl * 10 + (*p - '0'); p++; }
                            if (*p != '.' || bl != layer) continue;
                            p++; /* skip dot */
                            if (strncmp(p, "laurel_l.weight", 15) == 0 && tinfos[ti].n_dims >= 2) {
                                cfg->laurel_rank = (int)tinfos[ti].dims[1];
                                break;
                            }
                        }
                    }
                } else if (strcmp(suffix, "laurel_r.weight") == 0) {
                    lw->laurel_r = ptr; lw->type_laurel_r = qtype;
                    if (layer == 0 && _SSM_DBG) fprintf(stderr, "DBG laurel_r type=%d\n", qtype);
                } else if (strcmp(suffix, "laurel_post_norm.weight") == 0) {
                    lw->laurel_post_norm = ptr;
                }
            } else if (cfg->is_qwen4) {
                /* Qwen4 global tensors (not under blk.) */
                if (str_eq(tinfos[i].name, "output_hc_norm.weight")) {
                    w->q4g.hc_head_norm = ptr; w->q4g.type_hc_head_norm = qtype;
                } else if (str_eq(tinfos[i].name, "output_hc_down.weight")) {
                    w->q4g.hc_head_down = ptr; w->q4g.type_hc_head_down = qtype;
                } else if (str_eq(tinfos[i].name, "output_hc_up.weight")) {
                    w->q4g.hc_head_up = ptr; w->q4g.type_hc_head_up = qtype;
                } else if (str_eq(tinfos[i].name, "per_layer_token_embd.weight")) {
                    w->q4g.ple_table = ptr; w->q4g.type_ple_table = qtype;
                    w->q4g.ple_table_rows = tinfos[i].n_dims >= 2 ? tinfos[i].dims[1] : 0;
                    if (tinfos[i].n_dims >= 1 && cfg->q4_ple_hdim <= 0)
                        cfg->q4_ple_hdim = (int)tinfos[i].dims[0];
                } else if (str_eq(tinfos[i].name, "per_layer_token_embd.scale")) {
                    w->q4g.ple_scale = ((const float *)ptr)[0];
                }
            } else if (cfg->is_deepseek41) {
                /* DeepSeek V4.1: per_layer_token_embd is mmap-only (393 GB).
                 * Never dequantise or copy. */
                if (str_eq(tinfos[i].name, "per_layer_token_embd.weight")) {
                    w->dsv41_per_layer_token_embd = ptr;
                    w->type_dsv41_per_layer_token_embd = qtype;
                } else if (str_eq(tinfos[i].name, "per_layer_token_embd.scale")) {
                    w->dsv41_per_layer_embd_scale = ((const float *)ptr)[0];
                }
            } else if (cfg->is_gemma3n) {
                /* Gemma-3n global tensors (not under blk.) */
                if (str_eq(tinfos[i].name, "altup_proj.weight")) {
                    w->altup_proj = ptr; w->type_altup_proj = qtype;
                } else if (str_eq(tinfos[i].name, "altup_unembd_proj.weight")) {
                    w->altup_unembd_proj = ptr; w->type_altup_unembd_proj = qtype;
                } else if (str_eq(tinfos[i].name, "per_layer_token_embd.weight")) {
                    w->per_layer_tok_embd = ptr; w->type_per_layer_tok_embd = qtype;
                } else if (str_eq(tinfos[i].name, "per_layer_model_proj.weight")) {
                    w->per_layer_model_proj = ptr; w->type_per_layer_model_proj = qtype;
                } else if (str_eq(tinfos[i].name, "per_layer_proj_norm.weight")) {
                    w->per_layer_proj_norm = ptr;
                    if (_SSM_DBG) fprintf(stderr, "DBG per_layer_proj_norm type=%d\n", qtype);
                }
            }
        }
    }

    if (!w->output) {
        w->output = w->token_embd;
        w->type_output = w->type_token_embd;
    }

    if (cfg->vocab_size == 0) {
        for (uint64_t i = 0; i < total_tensor_count; i++) {
            if (str_eq(tinfos[i].name, "token_embd.weight")) {
                if (tinfos[i].n_dims >= 2) {
                    int d0 = (int)tinfos[i].dims[0];
                    int d1 = (int)tinfos[i].dims[1];
                    cfg->vocab_size = (d0 == cfg->n_embd) ? d1 : d0;
                }
                break;
            }
        }
    }
    if (cfg->vocab_size == 0 && m->tok_n_tokens > 0) {
        cfg->vocab_size = (int)m->tok_n_tokens;
    }

    // For SSM models, the first layer may not have attn_q
    if (cfg->has_ssm && w->layers[0].type_attn_q == 0) {
        cfg->weight_type = w->layers[0].type_attn_qkv;
    } else if (cfg->is_gpt2 || cfg->is_gptneox) {
        cfg->weight_type = w->layers[0].type_attn_qkv;
    } else {
        cfg->weight_type = w->layers[0].type_attn_q;
    }

    /* GLM-4.5 (glm4moe): defaults for the routing keys, shared-expert width. */
    if (cfg->is_glm4moe) {
        if (cfg->n_expert_shared <= 0) cfg->n_expert_shared = 1;
        if (cfg->n_ff_shexp <= 0) cfg->n_ff_shexp = cfg->n_ff_exp * cfg->n_expert_shared;
        if (!cfg->glm5_moe_scale_set) cfg->glm5_moe_scale = 1.0f;
        if (cfg->expert_gating_func <= 0) cfg->expert_gating_func = 2;   /* sigmoid */
        cfg->rope_type = 1;   /* NEOX half-split over rope.dimension_count dims */
        if (cfg->n_expert > 256 || cfg->n_expert_used > 8) {
            fprintf(stderr, "ERROR: glm4moe: %d experts / %d used not supported (max 256 / 8)\n",
                    cfg->n_expert, cfg->n_expert_used);
            return -1;
        }
        fprintf(stderr, "  glm4moe: %d dense lead layer(s), %d experts top-%d, ff_exp %d, shared %d x %d, "
                "gating %d, norm %d, scale %.3f, rope %d of %d\n",
                cfg->n_layer_dense_lead, cfg->n_expert, cfg->n_expert_used, cfg->n_ff_exp,
                cfg->n_expert_shared, cfg->n_ff_shexp, cfg->expert_gating_func, cfg->glm5_moe_norm,
                (double)cfg->glm5_moe_scale, cfg->rope_dim, cfg->head_dim);
    }

    /* DeepSeek V3 (deepseek2): derive config and validate. */
    if (cfg->is_deepseek2) {
        /* attention.key_length went into cfg->head_dim above (the generic
         * matcher), and rope.dimension_count into cfg->rope_dim. */
        if (cfg->glm5_mla_head_dim <= 0) cfg->glm5_mla_head_dim = cfg->head_dim;
        if (cfg->glm5_mla_head_dim <= 0) cfg->glm5_mla_head_dim = 192;
        if (cfg->ds2_rope <= 0) cfg->ds2_rope = (cfg->rope_dim > 0) ? cfg->rope_dim : 64;
        if (cfg->ds2_head_v <= 0) cfg->ds2_head_v = 128;
        cfg->ds2_nope = cfg->glm5_mla_head_dim - cfg->ds2_rope;
        if (cfg->ds2_nope <= 0) {
            fprintf(stderr, "ERROR: deepseek2: key_length_mla(%d) <= rope.dimension_count(%d)\n",
                    cfg->glm5_mla_head_dim, cfg->ds2_rope);
            return -1;
        }
        /* Validate that k_hd and v_hd are reasonable (not the latent cache width).
         * k_hd should be <= head_dim/4 and != kv_lora_rank. If k_hd == kv_lora_rank
         * (e.g. 512 == 512), the *_mla keys were probably not parsed. */
        if (cfg->glm5_mla_head_dim == cfg->glm5_kv_lora) {
            fprintf(stderr, "WARN: deepseek2: k_hd(%d) == kv_lora_rank(%d), "
                    "check that key_length_mla was parsed (not key_length)\n",
                    cfg->glm5_mla_head_dim, cfg->glm5_kv_lora);
        }
        if (cfg->glm5_kv_lora <= 0) cfg->glm5_kv_lora = 512;
        cfg->ds2_has_q_lora = (cfg->glm5_q_lora > 0) ? 1 : 0;
        if (cfg->n_expert_shared <= 0) cfg->n_expert_shared = 1;
        if (cfg->n_ff_shexp <= 0) cfg->n_ff_shexp = cfg->n_ff_exp;
        if (!cfg->glm5_moe_scale_set) cfg->glm5_moe_scale = 1.0f;
        if (cfg->n_expert_used <= 0) cfg->n_expert_used = 8;
        cfg->rope_dim = cfg->ds2_rope;   /* ONLY rope.dimension_count dims rotate */
        cfg->rope_type = 0;              /* LLAMA_ROPE_TYPE_NORM == pairwise */
        cfg->has_ssm = 0;
        /* The generic head_dim must be the K head width (192), so that any
         * shared code sizing by head_dim is right. */
        cfg->head_dim = cfg->glm5_mla_head_dim;
        /* The MLA latent cache has ONE key/value head (MQA after absorption). */
        cfg->n_kv_heads = 1;
        if (cfg->n_layer_dense_lead < 0) cfg->n_layer_dense_lead = 0;
        if (cfg->n_layer_dense_lead > cfg->n_layers) cfg->n_layer_dense_lead = cfg->n_layers;
        /* Detect whether attn_k_b / attn_v_b are shipped split, or only the
         * combined attn_kv_b (then wk_b/wv_b are derived at load time). */
        cfg->ds2_wkv_b_split = 0;
        {
            int have_k = 0, have_kv = 0;
            for (uint64_t ti = 0; ti < total_tensor_count; ti++) {
                const char *nm = tinfos[ti].name.str;
                size_t nl = tinfos[ti].name.len;
                if (nl > 15 && memcmp(nm + nl - 15, "attn_k_b.weight", 15) == 0) have_k = 1;
                if (nl > 16 && memcmp(nm + nl - 16, "attn_kv_b.weight", 16) == 0) have_kv = 1;
            }
            cfg->ds2_wkv_b_split = (have_k && !have_kv) ? 1 : 0;
        }
        /* n_ffn must remain the dense FFN width so s->hb/hb2 are big enough
         * for the MoE path's [n_embd] staging reuse (same rule as GLM-5). */
        if (cfg->n_ffn <= 0) cfg->n_ffn = 18432;
        fprintf(stderr, "deepseek2: L=%d D=%d H=%d qlora=%d kv_lora=%d k_hd=%d v_hd=%d nope=%d rope=%d "
                        "dense_lead=%d experts=%d(top%d) ff_exp=%d ff_shexp=%d scale=%.2f "
                        "n_ffn=%d yarn=%d/%u wkv_b_split=%d\n",
                cfg->n_layers, cfg->n_embd, cfg->n_heads, cfg->glm5_q_lora,
                cfg->glm5_kv_lora, cfg->glm5_mla_head_dim, cfg->ds2_head_v,
                cfg->ds2_nope, cfg->ds2_rope, cfg->n_layer_dense_lead,
                cfg->n_expert, cfg->n_expert_used, cfg->n_ff_exp, cfg->n_ff_shexp,
                (double)cfg->glm5_moe_scale, cfg->n_ffn, cfg->rope_scaling_type,
                (unsigned)cfg->rope_ctx_orig, cfg->ds2_wkv_b_split);
    }

    /* GLM-5.3-Flash (glm5next): derive config, validate, classify layers. */
    if (cfg->is_glm5) {
        if (cfg->glm5_hc <= 0) cfg->glm5_hc = 4;
        if (cfg->glm5_sinkhorn_iters <= 0) cfg->glm5_sinkhorn_iters = 20;
        if (cfg->glm5_hc_eps <= 0.0f) cfg->glm5_hc_eps = 1e-6f;
        if (cfg->glm5_kda_dim <= 0) cfg->glm5_kda_dim = 128;
        if (cfg->ssm_d_conv <= 0) cfg->ssm_d_conv = 4;
        /* d_inner (KDA qkv output dim) is derived from the attn_q tensor shape
         * (dims[1] = output rows = n_kda_heads * kda_dim) during tensor mapping.
         * attention.key_length is only a fallback (some GGUF revisions store the
         * MLA latent dim there instead of d_inner). */
        if (!cfg->glm5_kda_d_inner_set || cfg->glm5_kda_d_inner <= 0) {
            fprintf(stderr, "ERROR: glm5: no KDA layers (attn_q) found to derive d_inner\n");
            return -1;
        }
        if (cfg->glm5_kda_d_inner % cfg->glm5_kda_dim != 0) {
            fprintf(stderr, "ERROR: glm5: d_inner=%d not a multiple of kda.head_dim=%d\n",
                    cfg->glm5_kda_d_inner, cfg->glm5_kda_dim);
            return -1;
        }
        cfg->glm5_n_kda_heads = cfg->glm5_kda_d_inner / cfg->glm5_kda_dim;
        if (cfg->glm5_kda_d_inner != cfg->n_heads * cfg->glm5_kda_dim)
            fprintf(stderr, "glm5: NOTE d_inner=%d but n_heads(%d)*kda_dim(%d)=%d\n",
                    cfg->glm5_kda_d_inner, cfg->n_heads, cfg->glm5_kda_dim,
                    cfg->n_heads * cfg->glm5_kda_dim);
        if (cfg->glm5_idx_kpool <= 0) cfg->glm5_idx_kpool = 4;
        /* MLA head dim: key_length_mla (256), not key_length (512 = kv_lora+rot) */
        if (cfg->glm5_mla_head_dim <= 0) cfg->glm5_mla_head_dim = 256;
        /* head_dim for the generic code: MLA absorbs K into the latent, so the
         * "head dim" that matters for RoPE etc. is 0 (NoPE, no rotary). */
        cfg->head_dim = cfg->glm5_mla_head_dim;
        cfg->has_moe = 1;             /* MoE from layer n_dense_lead onward */
        cfg->has_ssm = 0;             /* KDA is not the Qwen SSM path */
        cfg->rope_dim = 0;            /* NoPE */
        cfg->rope_type = 0;
        /* Classify layers: head_count_kv[l] > 0 => MLA, else KDA. The array
         * was stored into glm5_layer_is_mla during KV parse. */
        if (cfg->glm5_mla_pattern_len > 0 && cfg->glm5_mla_pattern_len < cfg->n_layers)
            fprintf(stderr, "WARN: glm5: head_count_kv has %d entries for %d layers\n",
                    cfg->glm5_mla_pattern_len, cfg->n_layers);
        /* Trunk layers = n_layers - n_mtp_layers. nextn_predict_layers was
         * parsed from the KV metadata; also count trailing blocks that carry
         * "nextn." tensors (belt and braces, and the authoritative source when
         * the KV is absent). NOTE: this must happen BEFORE the layer
         * classification below, which uses n_layer_kv_from_start. */
        {
            int mtp = 0;
            for (int i = cfg->n_layers - 1; i >= 0; i--) {
                int has_nextn = 0;
                for (uint64_t ti = 0; ti < total_tensor_count; ti++) {
                    const char *nm = tinfos[ti].name.str;
                    if (!nm || strncmp(nm, "blk.", 4) != 0) continue;
                    const char *q = nm + 4;
                    int bl = 0;
                    while (*q >= '0' && *q <= '9') { bl = bl * 10 + (*q - '0'); q++; }
                    if (*q != '.') continue;
                    if (bl == i && strstr(nm, "nextn.")) { has_nextn = 1; break; }
                }
                if (has_nextn) mtp++;
                else break;   /* MTP layers are contiguous at the end */
            }
            if (mtp > 0) cfg->n_mtp_layers = mtp;
        }
        cfg->n_layer_kv_from_start = cfg->n_layers - cfg->n_mtp_layers;
        if (cfg->n_layer_kv_from_start <= 0 || cfg->n_layer_kv_from_start > cfg->n_layers)
            cfg->n_layer_kv_from_start = cfg->n_layers;
        int n_mla = 0, n_kda = 0;
        for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
            if (l >= cfg->n_layer_kv_from_start) {
                /* NextN layer: MLA-shaped but not a trunk layer. Exclude it from
                 * the MLA ordinals so the latent cache stays trunk-sized. */
                cfg->glm5_layer_mla_ord[l] = -1;
                continue;
            }
            if (cfg->glm5_layer_is_mla[l]) {
                cfg->glm5_layer_mla_ord[l] = n_mla++;
            } else {
                cfg->glm5_layer_mla_ord[l] = -1;
                n_kda++;
            }
        }
        if (n_mla == 0) {
            fprintf(stderr, "ERROR: glm5: no MLA layers found (head_count_kv array all zero?)\n");
            return -1;
        }
        cfg->glm5_n_mla = n_mla;
        /* GLM-4/5 templates begin with [gMASK]<sop>, so BOS must not be
         * prepended (it would emit <sop> twice). Honour an explicit
         * tokenizer.ggml.add_bos_token if the GGUF has one. */
        if (!m->tok_add_bos_set && cfg->is_glm4_tok) m->tok_add_bos = 0;
        cfg->glm5_n_kda = n_kda;
        if (getenv("PICOLM_DBG_GLM5")) {
            int mapped = 0;
            for (int l = 0; l < cfg->n_layers; l++)
                if (w->glm5 && w->glm5[l].hc_attn_fn) mapped++;
            fprintf(stderr, "GLM5 map check: w->glm5=%p, layers with hc_attn_fn=%d/%d\n",
                    (void*)w->glm5, mapped, cfg->n_layers);
            for (int l = 0; l < cfg->n_layers && l < 8; l++)
                fprintf(stderr, "  l=%d is_mla=%d hc_attn_fn=%p base=%p attn_q=%p\n",
                        l, cfg->glm5_layer_is_mla[l],
                        w->glm5 ? w->glm5[l].hc_attn_fn : NULL,
                        w->glm5 ? w->glm5[l].hc_attn_base : NULL,
                        w->layers[l].attn_q);
        }
        /* Enable the DSA k-pool indexer only when the model actually carries
         * indexer weights on an MLA layer and the kpool geometry is sane.
         * Indexer proj must be F32: the reference multiplies it by
         * 1/sqrt(d*nh) before use, and re-quantizing would change the top-k
         * ordering (which is discrete -- errors do not degrade gracefully). */
        cfg->glm5_use_dsa = 0;
        if (cfg->glm5_idx_nh > 0 && cfg->glm5_idx_dim > 0 &&
            cfg->glm5_idx_kpool > 0 && cfg->glm5_idx_topk > 0) {
            int with_weights = 0, missing = 0;
            for (int l = 0; l < cfg->n_layers; l++) {
                if (!cfg->glm5_layer_is_mla[l] || cfg->glm5_layer_mla_ord[l] < 0) continue;
                const glm5_layer_weights_t *g = &w->glm5[l];
                if (g->idx_attn_k && g->idx_gate && g->idx_q_b && g->idx_proj &&
                    g->idx_ape && g->idx_k_norm_w && g->idx_k_norm_b) with_weights++;
                else missing++;
            }
            cfg->glm5_use_dsa = (with_weights > 0);
            if (getenv("PICOLM_DBG_GLM5") || getenv("PICOLM_GLM5_STATS"))
                fprintf(stderr, "glm5: DSA indexer %s (%d MLA layers with weights, %d without)\n",
                        cfg->glm5_use_dsa ? "ENABLED" : "disabled", with_weights, missing);
        }
        /* OFF by default, matching the reference build: ik_llama.cpp declares
         * cparams.dsa but never assigns it or exposes a CLI flag, so the
         * shipped implementation always runs DENSE MLA. Verified on the tiny
         * oracle model: with a 17-token prompt (> kpool=4, so the indexer does
         * activate) ik's greedy tokens match PicoLM's dense path exactly and
         * differ from PicoLM's DSA path.
         *
         * PICOLM_GLM5_DSA=1 turns the indexer on. It is implemented and
         * exercised, but it is not bit-comparable against this reference; only
         * enable it for long-context work where sparse attention is wanted. */
        if (!getenv("PICOLM_GLM5_DSA")) cfg->glm5_use_dsa = 0;
        if (getenv("PICOLM_DBG_GLM5") || cfg->glm5_use_dsa) {
            fprintf(stderr, "glm5: %d layers (%d MLA, %d KDA), hc=%d, q_lora=%d, kv_lora=%d, "
                    "mla_hd=%d, kda_dim=%d, idx=%d/%d/%d, dsa=%d, moe=%d/%d scale=%.2f\n",
                    cfg->n_layers, n_mla, n_kda, cfg->glm5_hc, cfg->glm5_q_lora,
                    cfg->glm5_kv_lora, cfg->glm5_mla_head_dim, cfg->glm5_kda_dim,
                    cfg->glm5_idx_nh, cfg->glm5_idx_topk, cfg->glm5_idx_kpool,
                    cfg->glm5_use_dsa,
                    cfg->n_expert, cfg->n_expert_used, cfg->glm5_moe_scale);
        }
    }

    /* ---- DeepSeek V4.1-Flash: derive config, validate, compute source arrays ---- */
    if (cfg->is_deepseek41) {
        /* Defaults */
        if (cfg->dsv41_hc <= 0) cfg->dsv41_hc = 4;
        if (cfg->dsv41_hc_iters <= 0) cfg->dsv41_hc_iters = 20;
        if (cfg->dsv41_hc_eps <= 0.0f) cfg->dsv41_hc_eps = 1e-6f;
        if (cfg->dsv41_n_swa <= 0) cfg->dsv41_n_swa = 128;
        if (cfg->dsv41_compress_rope_base <= 0) cfg->dsv41_compress_rope_base = 160000.0f;
        if (cfg->dsv41_idx_topk <= 0) cfg->dsv41_idx_topk = 512;

        /* Validate gating func: must be 4 (sqrt_softplus) */
        if (cfg->expert_gating_func != 0 && cfg->expert_gating_func != 4) {
            fprintf(stderr, "ERROR: deepseek41: expert_gating_func=%d, expected 4 (sqrt_softplus)\n",
                    cfg->expert_gating_func);
            return -1;
        }

        /* Validate MQA: head_count_kv must be 1 */
        if (cfg->n_kv_heads != 1) {
            fprintf(stderr, "WARN: deepseek41: n_kv_heads=%d, expected 1 (MQA)\n", cfg->n_kv_heads);
        }

        /* Derive nope/rope from key_length and rope.dimension_count */
        cfg->dsv41_nope = cfg->head_dim - cfg->rope_dim;
        cfg->dsv41_rope = cfg->rope_dim;
        if (cfg->dsv41_nope <= 0) cfg->dsv41_nope = cfg->head_dim - 64;
        if (cfg->dsv41_rope <= 0) cfg->dsv41_rope = 64;

        /* Derive per-layer source arrays from kv_source_layers and indexer.source_layers.
         * For each layer l, dsv41_kv_src[l] = last kv_source <= l (or -1).
         * dsv41_topk_src[l] = last index_source <= l (or -1).
         * NOTE: the raw source arrays are stored in dsv41_kv_src[0..n_kv_src-1]
         * and dsv41_topk_src[0..n_idx_src-1] from KV parsing. We must save them
         * BEFORE overwriting these arrays with the per-layer derived values. */
        {
            int kv_src_raw[MAX_LAYERS], n_kvs = 0;
            int idx_src_raw[MAX_LAYERS], n_idxs = 0;
            for (int i = 0; i < cfg->dsv41_n_kv_src; i++)
                kv_src_raw[n_kvs++] = cfg->dsv41_kv_src[i];
            for (int i = 0; i < cfg->dsv41_n_idx_src; i++)
                idx_src_raw[n_idxs++] = cfg->dsv41_topk_src[i];

            /* Now initialize derived arrays to -1 and fill in */
            memset(cfg->dsv41_kv_src, -1, sizeof(int) * MAX_LAYERS);
            memset(cfg->dsv41_topk_src, -1, sizeof(int) * MAX_LAYERS);

            for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
                /* Find the last kv_source <= l that has the SAME compress ratio.
                 *
                 * "Last kv_source <= l" alone is wrong as soon as the ratio
                 * alternates: T0 has ratios [0,0,2,1,2,1] with sources {2,3},
                 * so layer 4 (ratio 2) would read layer 3's HCA store (ratio 1)
                 * and, on the real model, a consumer could read a store of the
                 * wrong width. The reference requires
                 *   compress_ratios[kv_src[il]] == compress_ratios[il]
                 * (see deepseek41.cpp load_arch_hparams). */
                const int ratio_l = (l < cfg->dsv41_n_compress) ? cfg->dsv41_compress_ratios[l] : 0;
                for (int si = 0; si < n_kvs; si++) {
                    const int cand = kv_src_raw[si];
                    if (cand > l) continue;
                    const int rc = (cand < cfg->dsv41_n_compress) ? cfg->dsv41_compress_ratios[cand] : 0;
                    if (ratio_l != 0 && rc != ratio_l) continue;
                    cfg->dsv41_kv_src[l] = cand;
                }
                /* Find last index_source <= l */
                for (int si = 0; si < n_idxs; si++)
                    if (idx_src_raw[si] <= l)
                        cfg->dsv41_topk_src[l] = idx_src_raw[si];
            }
        }

        /* Validate compress_ratios against source arrays */
        for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
            int ratio = (l < cfg->dsv41_n_compress) ? cfg->dsv41_compress_ratios[l] : 0;
            if (ratio != 0) {
                /* Must have a valid kv_source of the same ratio */
                if (cfg->dsv41_kv_src[l] < 0) {
                    fprintf(stderr, "WARN: deepseek41: layer %d has ratio=%d but no kv_source\n",
                            l, ratio);
                } else {
                    const int src = cfg->dsv41_kv_src[l];
                    const int rs = (src < cfg->dsv41_n_compress) ? cfg->dsv41_compress_ratios[src] : 0;
                    if (rs != ratio)
                        fprintf(stderr, "WARN: deepseek41: layer %d (ratio %d) reads kv_source "
                                "layer %d (ratio %d)\n", l, ratio, src, rs);
                }
                /* The index source must be at or after the kv source, since the
                 * index K is appended to the compressed row the kv source writes. */
                if (cfg->dsv41_topk_src[l] >= 0 && cfg->dsv41_topk_src[l] < cfg->dsv41_kv_src[l])
                    fprintf(stderr, "WARN: deepseek41: layer %d index source %d precedes kv "
                            "source %d\n", l, cfg->dsv41_topk_src[l], cfg->dsv41_kv_src[l]);
            }
        }

        /* Ensure clamp arrays have defaults for all layers */
        for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
            if (l >= cfg->dsv41_n_clamp || cfg->dsv41_clamp_exp[l] <= 0)
                cfg->dsv41_clamp_exp[l] = 10.0f;
            if (l >= cfg->dsv41_n_clamp || cfg->dsv41_clamp_shexp[l] <= 0)
                cfg->dsv41_clamp_shexp[l] = 10.0f;
        }

        /* V4.1 has no YaRN for the main rope (only for compressed KV).
         * The two ratio-0 layers use plain rope with freq_base=10000. */

        /* Shared expert has same FF dim as routed experts (no separate GGUF key) */
        if (cfg->n_ff_shexp <= 0) cfg->n_ff_shexp = cfg->n_ff_exp;

        /* Print derived config */
        fprintf(stderr, "deepseek41: L=%d D=%d H=%d head_dim=%d q_lora=%d o_groups=%d o_lora=%d "
                        "hc=%d swa=%d experts=%d(top%d) ff_exp=%d ff_shexp=%d\n",
                cfg->n_layers, cfg->n_embd, cfg->n_heads, cfg->head_dim,
                cfg->dsv41_q_lora, cfg->dsv41_o_groups, cfg->dsv41_o_lora,
                cfg->dsv41_hc, cfg->dsv41_n_swa,
                cfg->n_expert, cfg->n_expert_used,
                cfg->n_ff_exp, cfg->n_ff_shexp);
        fprintf(stderr, "deepseek41: nope=%d rope=%d compress_base=%.0f idx=%dx%d topk=%d "
                        "ple_layers=%d ngram=%d heads=%d hdim=%d\n",
                cfg->dsv41_nope, cfg->dsv41_rope, cfg->dsv41_compress_rope_base,
                cfg->dsv41_idx_nh, cfg->dsv41_idx_dim, cfg->dsv41_idx_topk,
                cfg->dsv41_n_ple_layers, cfg->dsv41_ple_ngram,
                cfg->dsv41_ple_heads, cfg->dsv41_ple_hdim);
        /* Print source arrays */
        {
            char buf[512] = {0};
            int pos = 0;
            pos += snprintf(buf + pos, sizeof(buf) - pos, "deepseek41: kv_src=[");
            for (int l = 0; l < cfg->n_layers && pos < (int)sizeof(buf) - 40; l++)
                pos += snprintf(buf + pos, sizeof(buf) - pos, "%d,%d ", l, cfg->dsv41_kv_src[l]);
            pos += snprintf(buf + pos, sizeof(buf) - pos, "] idx_src=[");
            for (int l = 0; l < cfg->n_layers && pos < (int)sizeof(buf) - 40; l++)
                pos += snprintf(buf + pos, sizeof(buf) - pos, "%d,%d ", l, cfg->dsv41_topk_src[l]);
            strncat(buf, "]\n", sizeof(buf) - strlen(buf) - 1);
            fprintf(stderr, "%s", buf);
        }
        /* Per-layer tensor presence dump (PICOLM_DSV41_DUMP=1) */
        if (getenv("PICOLM_DSV41_DUMP")) {
            fprintf(stderr, "deepseek41: tensor presence per layer:\n");
            for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
                const dsv41_layer_weights_t *d = w->dsv41 ? &w->dsv41[l] : NULL;
                const layer_weights_t *lw = &w->layers[l];
                fprintf(stderr, "  L%02d: attn_kv=%s attn_out_a=%s attn_out_b=%s "
                        "hc_a_fn=%s hc_f_fn=%s comp_kv=%s idx_k=%s engram_kv=%s "
                        "gate_exps=%s up_exps=%s down_exps=%s gate_sh=%s up_sh=%s down_sh=%s\n",
                        l,
                        d && d->attn_kv ? "ok" : "--",
                        d && d->attn_output_a ? "ok" : "--",
                        d && d->attn_output_b ? "ok" : "--",
                        d && d->hc_attn_fn ? "ok" : "--",
                        d && d->hc_ffn_fn ? "ok" : "--",
                        d && d->attn_compressor_kv ? "ok" : "--",
                        d && d->idx_attn_k ? "ok" : "--",
                        d && d->engram_kv ? "ok" : "--",
                        lw->ffn_gate_exps ? "ok" : "--",
                        lw->ffn_up_exps ? "ok" : "--",
                        lw->ffn_down_exps ? "ok" : "--",
                        lw->ffn_gate_shexp ? "ok" : "--",
                        lw->ffn_up_shexp ? "ok" : "--",
                        lw->ffn_down_shexp ? "ok" : "--");
            }
        }
    }

    /* ---- Derive mhc_layer_kinds from hyper_connection.start/end ----
     * When the GGUF lacks the mhc.layer_kinds array (v2 format), synthesize
     * it from hyper_connection.start/end and the loop count. */
    if (cfg->is_sensenova_loop && cfg->glm5_hc_start > 0 && cfg->glm5_hc_end > cfg->glm5_hc_start) {
        int has_any_kind = 0;
        for (int i = 0; i < cfg->n_layers && i < MAX_LAYERS; i++) {
            if (cfg->mhc_layer_kinds[i] != 0) { has_any_kind = 1; break; }
        }
        if (!has_any_kind) {
            int hc_start = cfg->glm5_hc_start;
            int hc_end = cfg->glm5_hc_end;
            int loop_len = hc_end - hc_start;
            int avail = cfg->n_layers - hc_start;
            int loop_count = avail / loop_len;
            if (loop_count < 1) loop_count = 1;
            for (int rep = 0; rep < loop_count; rep++) {
                int base = hc_start + rep * loop_len;
                int enter = base;
                int exit_l = base + loop_len - 1;
                if (enter < cfg->n_layers && enter < MAX_LAYERS)
                    cfg->mhc_layer_kinds[enter] = 1;
                for (int i = enter + 1; i < exit_l && i < cfg->n_layers && i < MAX_LAYERS; i++)
                    cfg->mhc_layer_kinds[i] = 4;
                if (exit_l < cfg->n_layers && exit_l < MAX_LAYERS)
                    cfg->mhc_layer_kinds[exit_l] = 2;
            }
        }
    }

    /* ---- SenseNova-Loop derive: layer types, loop aliasing ----
     * The 24-block mHC segment is stored ONCE in the GGUF and executed
     * TWICE: blocks [first, first+shift) own tensors, blocks
     * [start2, start2+shift) alias them (struct copy = pointer aliasing,
     * zero extra RAM). layer_type[] is taken from the
     * attention.recurrent_layers KV when present, else from tensor
     * presence (attn_k => attention, else GDN). */
    if (cfg->is_sensenova_loop) {
        int first_enter = -1, n_enter = 0;
        cfg->mhc_loop_first = -1;
        cfg->mhc_loop_start2 = -1;
        cfg->mhc_loop_shift = 0;
        for (int i = 0; i < cfg->n_layers && i < MAX_LAYERS; i++) {
            if (cfg->mhc_layer_kinds[i] == 1) {
                if (n_enter == 0) {
                    first_enter = i;
                } else if (n_enter == 1) {
                    cfg->mhc_loop_start2 = i;
                    cfg->mhc_loop_shift = i - first_enter;
                    break;
                }
                n_enter++;
            }
        }
        cfg->mhc_loop_first = first_enter;
        /* Layer type fallback from tensor presence when the KV is absent */
        if (cfg->mhc_recurrent_len <= 0) {
            int interval = cfg->full_attention_interval > 0 ?
                           cfg->full_attention_interval : 4;
            for (int i = 0; i < cfg->n_layers && i < MAX_LAYERS; i++) {
                cfg->layer_type[i] = ((i + 1) % interval != 0) ? 1 : 0;
            }
        }
        /* Loop aliasing: layers [start2, start2+shift) point at the first
         * visit's weights. Runs BEFORE the cross-check below, because the
         * cross-check reads tensor presence and aliased layers only have
         * tensors after the aliasing copy. */
        if (cfg->mhc_loop_start2 > 0 && cfg->mhc_loop_shift > 0) {
            for (int i = cfg->mhc_loop_start2;
                 i < cfg->mhc_loop_start2 + cfg->mhc_loop_shift && i < cfg->n_layers &&
                 i < MAX_LAYERS; i++) {
                int src = i - cfg->mhc_loop_shift;
                if (src < 0 || src >= MAX_LAYERS) continue;
                w->layers[i] = w->layers[src];
            }
            fprintf(stderr, "sensenova_loop: %d layers, mHC streams=%d, loop blocks %d..%d "
                    "alias %d..%d (shift %d)\n",
                    cfg->n_layers, cfg->n_mhc_streams,
                    cfg->mhc_loop_start2, cfg->mhc_loop_start2 + cfg->mhc_loop_shift - 1,
                    cfg->mhc_loop_first, cfg->mhc_loop_first + cfg->mhc_loop_shift - 1,
                    cfg->mhc_loop_shift);
        }
        /* Cross-check KV vs tensor presence; tensor presence wins for the
         * aliased range (blocks 28..51 carry no tensors of their own but
         * alias 4..27, so their attn_k presence is decided by the source).
         * Runs AFTER the aliasing above for exactly that reason. */
        int mism = 0;
        for (int i = 0; i < cfg->n_layers && i < MAX_LAYERS; i++) {
            int attn_by_tensor = w->layers[i].attn_k != NULL;
            int attn_by_kv = cfg->mhc_recurrent_len > 0 ? !cfg->layer_type[i] : attn_by_tensor;
            if (attn_by_tensor != attn_by_kv) {
                if (mism < 4)
                    fprintf(stderr, "sensenova: layer %d recurrent_layers=%d "
                            "but has attn_k=%d (tensor presence wins)\n",
                            i, cfg->mhc_recurrent_len > 0 ? (int)!cfg->layer_type[i] : -1,
                            attn_by_tensor);
                mism++;
                cfg->layer_type[i] = attn_by_tensor ? 0 : 1;
            }
        }
        if (cfg->n_mhc_streams != 2)
            fprintf(stderr, "sensenova_loop: WARNING mhc.streams=%d != 2; "
                    "only 2-stream routing is implemented\n", cfg->n_mhc_streams);
        /* rope.dimension_sections [11,11,10,0] sums to 32, *2 = 64 = rope_dim.
         * The qwen35 sections matcher resets rope_dim to 0 (MTP multi-rope
         * preparation, full head_dim rotates), but SenseNova rotates only
         * the first 64 of the 256-dim head. In the GGUF KV stream
         * rope.dimension_count (=64) comes AFTER rope.dimension_sections, so
         * the dimension_count matcher wins and rope_dim ends up 64. Assert
         * that here so a key-order change cannot silently break it. */
        if (cfg->is_sensenova_loop && cfg->rope_dim != 64) {
            fprintf(stderr, "sensenova_loop: rope_dim=%d (expected 64 from "
                    "rope.dimension_count); sections [11,11,10,0] sum to 32*2\n",
                    cfg->rope_dim);
        }
    }
    /* Verify required tensors for StableLM */
    if (cfg->is_stablelm) {
        for (int l = 0; l < cfg->n_layers; l++) {
            layer_weights_t *lw = &w->layers[l];
            if (!lw->attn_q || !lw->attn_k || !lw->attn_v || !lw->attn_output ||
                !lw->ffn_gate || !lw->ffn_up || !lw->ffn_down) {
                fprintf(stderr, "ERROR: StableLM model missing required tensors at layer %d\n", l);
                return -1;
            }
        }
    }

    /* Verify required tensors for GPTNeoX */
    if (cfg->is_gptneox) {
        for (int l = 0; l < cfg->n_layers; l++) {
            layer_weights_t *lw = &w->layers[l];
            if (!lw->attn_qkv || !lw->attn_output ||
                !lw->ffn_up || !lw->ffn_down) {
                fprintf(stderr, "ERROR: GPTNeoX model missing required tensors at layer %d\n", l);
                return -1;
            }
        }
    }

    /* Verify required tensors for Spark-X2.5 */
    if (cfg->is_spark25) {
        for (int l = 0; l < cfg->n_layers; l++) {
            layer_weights_t *lw = &w->layers[l];
            if (!lw->attn_qkv || !lw->attn_gate || !lw->attn_output ||
                !lw->ffn_gate || !lw->ffn_up || !lw->ffn_down) {
                fprintf(stderr, "ERROR: Spark-X2.5 model missing required tensors at layer %d\n", l);
                return -1;
            }
        }
        /* Spark GGUFs may be missing output_norm.weight. If so, we create
         * a dummy F32 all-ones buffer so the forward pass RMSNorm becomes
         * effectively a no-op (norm by 1.0). This matches the GGUF that
         * was observed in the wild. */
        if (!w->output_norm) {
            w->output_norm = calloc(cfg->n_embd, sizeof(float));
            if (!w->output_norm) {
                fprintf(stderr, "ERROR: Spark-X2.5: failed to allocate dummy output_norm\n");
                return -1;
            }
            for (int i = 0; i < cfg->n_embd; i++) {
                ((float *)w->output_norm)[i] = 1.0f;
            }
            w->type_output_norm = GGUF_TYPE_F32;
            fprintf(stderr, "WARN: Spark-X2.5: output_norm.weight missing, using dummy (all ones)\n");
        }
    }

    /* Count MTP layers from the end: layers with "nextn" tensors.
     * GLM-5 already did this inside its derive block (before layer
     * classification); skip here so n_mtp_layers is not double-counted. */
    if (cfg->has_mtp && !cfg->is_glm5) {
        for (int i = cfg->n_layers - 1; i >= 0; i--) {
            int has_nextn = 0;
            for (uint64_t ti = 0; ti < total_tensor_count; ti++) {
                if (strstr(tinfos[ti].name.str, "blk.") == NULL) continue;
                const char *p = tinfos[ti].name.str + 4;
                int bl = 0;
                while (*p >= '0' && *p <= '9') { bl = bl * 10 + (*p - '0'); p++; }
                if (*p != '.') continue;
                if (bl == i && strstr(tinfos[ti].name.str, "nextn.")) {
                    has_nextn = 1; break;
                }
            }
            if (has_nextn) {
                cfg->n_mtp_layers++;
            } else {
                break; /* MTP layers are contiguous at the end */
            }
        }
    }

    /* ---- Qwen4: derive + validate config, synthesise output_norm ---- */
    if (cfg->is_qwen4) {
        cfg->q4_hc = cfg->n_mhc_streams;
        /* QSA pooling ratio: one value across all layers that use it. */
        cfg->q4_kpool = 0;
        for (int i = 0; i < cfg->q4_n_ratio; i++) {
            if (cfg->q4_ratio[i] > 0) {
                if (cfg->q4_kpool == 0) cfg->q4_kpool = (int)cfg->q4_ratio[i];
                else if (cfg->q4_kpool != (int)cfg->q4_ratio[i]) cfg->q4_kpool = -1;
            }
        }
        if (cfg->q4_ple_layer >= 0) {
            cfg->q4_ple_nheads = (cfg->q4_ple_ngram - 1) * cfg->q4_ple_per;
            cfg->q4_ple_hdim = cfg->q4_ple_hdim > 0 ? cfg->q4_ple_hdim : 0;
        }
        char qerr[256];
        if (qwen4_validate_config(cfg, qerr, sizeof(qerr)) != 0) {
            fprintf(stderr, "ERROR: qwen4: %s\n", qerr);
            return -1;
        }
        /* The HC head replaces output_norm; give the generic loader code a
         * harmless all-ones weight so nothing dereferences NULL. */
        if (!w->output_norm) {
            w->output_norm = calloc(cfg->n_embd, sizeof(float));
            if (!w->output_norm) { fprintf(stderr, "OOM: qwen4 output_norm\n"); return -1; }
            for (int i = 0; i < cfg->n_embd; i++) ((float *)w->output_norm)[i] = 1.0f;
            w->type_output_norm = GGUF_TYPE_F32;
        }
        /* Per-layer tensor presence checks (fail at load, not mid-generation). */
        const int n_trunk = cfg->n_layers - cfg->n_mtp_layers;
        for (int l = 0; l < n_trunk && l < MAX_LAYERS; l++) {
            qwen4_layer_weights_t *q = &w->q4[l];
            layer_weights_t *lw = &w->layers[l];
            int has_a = (q->hc_attn_down_inject || (q->hc_attn_down && q->hc_attn_inject));
            int has_f = (q->hc_ffn_down_inject || (q->hc_ffn_down && q->hc_ffn_inject));
            if (!q->hc_attn_norm || !q->hc_attn_up || !has_a ||
                !q->hc_ffn_norm || !q->hc_ffn_up || !has_f) {
                fprintf(stderr, "ERROR: qwen4: layer %d is missing hyper-connection tensors\n", l);
                return -1;
            }
            if (lw->is_attn_layer && cfg->q4_ratio[l] > 0 &&
                (!q->idx_q_proj || !q->idx_k_proj || !q->idx_q_norm || !q->idx_k_norm)) {
                fprintf(stderr, "ERROR: qwen4: QSA layer %d is missing indexer tensors\n", l);
                return -1;
            }
        }
        if (!w->q4g.hc_head_norm || !w->q4g.hc_head_down || !w->q4g.hc_head_up) {
            fprintf(stderr, "ERROR: qwen4: output_hc_{norm,down,up} tensors missing\n");
            return -1;
        }
        if (cfg->q4_ple_layer >= 0 &&
            (!w->q4g.ple_table || !w->q4[cfg->q4_ple_layer].ple_key ||
             !w->q4[cfg->q4_ple_layer].ple_value || !w->q4[cfg->q4_ple_layer].ple_conv1d ||
             !w->q4[cfg->q4_ple_layer].ple_norm_key || !w->q4[cfg->q4_ple_layer].ple_norm_query ||
             !w->q4[cfg->q4_ple_layer].ple_norm_conv)) {
            fprintf(stderr, "ERROR: qwen4: PLE layer %d is missing tensors\n", cfg->q4_ple_layer);
            return -1;
        }
        fprintf(stderr, "qwen4: hc=%d lr=%d, QSA kpool=%d top_k=%d idx=%dx%d, PLE layer=%d%s\n",
                cfg->q4_hc, cfg->q4_hc_lr, cfg->q4_kpool, cfg->q4_idx_topk,
                cfg->q4_idx_nh, cfg->q4_idx_dim, cfg->q4_ple_layer,
                cfg->n_mtp_layers ? " (MTP block present, ignored)" : "");
    }

    fprintf(stderr, "Model config:\n");
    fprintf(stderr, "  n_embd=%d, n_ffn=%d, n_heads=%d, n_kv_heads=%d\n",
            cfg->n_embd, cfg->n_ffn, cfg->n_heads, cfg->n_kv_heads);
        fprintf(stderr, "  n_layers=%d, vocab_size=%d, max_seq=%d\n",
            cfg->n_layers, cfg->vocab_size, cfg->max_seq_len);
    if (cfg->has_ssm) {
        int conv_dim = 2 * cfg->ssm_d_state * cfg->ssm_n_group + cfg->ssm_d_inner;
        fprintf(stderr, "  SSM: conv=%d state=%d groups=%d dt_rank=%d inner=%d conv_dim=%d\n",
                cfg->ssm_d_conv, cfg->ssm_d_state, cfg->ssm_n_group,
                cfg->ssm_dt_rank, cfg->ssm_d_inner, conv_dim);
        int attn_count = 0, ssm_count = 0;
        for (int i = 0; i < cfg->n_layers; i++) {
            if (w->layers[i].is_attn_layer) attn_count++; else ssm_count++;
        }
        fprintf(stderr, "  Layers: %d SSM + %d full attention\n", ssm_count, attn_count);
        /* The recurrence derives head_v_dim = ssm_d_inner / n_v_heads with
         * integer division (model_ssm.c), and n_v_heads comes from
         * ssm.time_step_rank. If inner is not a multiple of dt_rank that
         * division TRUNCATES: the last few value channels of every head are
         * never addressed, and the gated-norm loop reads one norm_w span past
         * its end. Both are silent -- no crash, just wrong numbers, and the
         * error is batch-size independent so it looks like a quantisation
         * difference. Refuse to load instead. (Found while generating a tiny
         * oracle model: inner=256 with dt_rank=12 truncated to 21.) */
        if (cfg->ssm_dt_rank > 0 && cfg->ssm_d_inner > 0 &&
            cfg->ssm_d_inner % cfg->ssm_dt_rank != 0) {
            fprintf(stderr,
                    "ERROR: SSM: inner_size=%d is not a multiple of time_step_rank=%d.\n"
                    "       head_v_dim = inner / time_step_rank would truncate to %d,\n"
                    "       dropping %d value channels per head and reading past the\n"
                    "       gated-norm weights. The model file is inconsistent.\n",
                    cfg->ssm_d_inner, cfg->ssm_dt_rank,
                    cfg->ssm_d_inner / cfg->ssm_dt_rank,
                    cfg->ssm_d_inner - (cfg->ssm_d_inner / cfg->ssm_dt_rank) * cfg->ssm_dt_rank);
            return -1;
        }
        if (cfg->ssm_dt_rank > 0 && cfg->ssm_d_state > 0 &&
            cfg->ssm_d_inner % cfg->ssm_dt_rank == 0 &&
            cfg->ssm_d_inner / cfg->ssm_dt_rank % cfg->ssm_d_state != 0) {
            /* Only a warning: head_v_dim need not be a multiple of d_state for
             * the recurrence to be well-defined, but a mismatch usually means
             * the file is describing a different architecture than we assume. */
            fprintf(stderr,
                    "WARN: SSM: head_v_dim=%d is not a multiple of state_size=%d;\n"
                    "      interpretation of this model may be wrong.\n",
                    cfg->ssm_d_inner / cfg->ssm_dt_rank, cfg->ssm_d_state);
        }
    }
    fprintf(stderr, "  head_dim=%d, rope_dim=%d, rope_base=%.1f\n", cfg->head_dim, cfg->rope_dim, (double)cfg->rope_freq_base);
    if (cfg->is_ergo) {
        fprintf(stderr, "  Ergo residuals: %s\n",
                cfg->ergo_prebaked_gates
                    ? "llama.cpp (sigmoid pre-baked: post_norm + residual*resid_scale)"
                    : "ds4/antirez (runtime ERGO_MIX sigmoid gate)");
    }
    if (cfg->has_moe) {
        fprintf(stderr, "  MoE: experts=%d used=%d ff_exp=%d ff_shexp=%d\n",
                cfg->n_expert, cfg->n_expert_used, cfg->n_ff_exp, cfg->n_ff_shexp);
    }
    if (cfg->is_gemma3n) {
        fprintf(stderr, "  Gemma-3n: altup=%d active=%d laurel_rank=%d embd_altup=%d kv_layers=%d softcap=%.1f\n",
                cfg->n_altup, cfg->i_altup_act, cfg->laurel_rank, cfg->n_embd_altup,
                cfg->n_layer_kv_from_start, (double)cfg->f_final_logit_softcapping);
    }
    if (cfg->is_spark25) {
        fprintf(stderr, "  Spark-X2.5: rope_dim=%d rope_dim_swa=%d freq_base=%.0f freq_base_swa=%.0f swa=%d\n",
                cfg->rope_dim, cfg->rope_dim_swa,
                (double)cfg->rope_freq_base, (double)cfg->rope_freq_base_swa,
                cfg->n_swa);
    }
    /* On big-endian, GGUF stores all multi-byte values as little-endian.
     * Swap F16 values in-place for all quantized block types that contain FP16 scales.
     *
     * The mmap is PROT_READ (COW mappings over CIFS fail with PROT_WRITE on
     * low-RAM machines; see 9c1b3a5). We temporarily mprotect each split to
     * PROT_READ|PROT_WRITE for the swap loop, then restore PROT_READ. */
#if defined(__APPLE__) && defined(__ppc__) || (defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__) || defined(__BIG_ENDIAN__)
#include <time.h>
    if (!m->be_preprocessed) {
        int be_start = clock();
        fprintf(stderr, "Big-endian: swapping F16 values...\n");

    /* Temporarily make all split mmap regions writable for in-place byte swap.
     * We must do this because GGUF stores all multi-byte values in LE, and the
     * quantized block scales (FP16) need swapping. Original commit 6ddcd2d used
     * PROT_READ|PROT_WRITE from the start; 9c1b3a5 changed to PROT_READ for
     * CIFS compatibility, so we use mprotect around the swap. */
    for (int _si = 0; _si < m->n_splits; _si++) {
        if (m->splits[_si].mmap_addr && m->splits[_si].mmap_size > 0) {
            mprotect(m->splits[_si].mmap_addr, m->splits[_si].mmap_size,
                     PROT_READ | PROT_WRITE);
        }
    }

    for (uint64_t i = 0; i < total_tensor_count; i++) {
        gguf_type_t qt = (gguf_type_t)tinfos[i].type;
        int _si = tinfos[i].split_idx;
        void *ptr = (void *)((uint8_t *)m->splits[_si].mmap_addr + m->tensor_data_base[_si] + tinfos[i].offset);
        size_t nrows = tinfos[i].n_dims ? tinfos[i].dims[0] : 1; /* scalar: 1 element */
        for (uint64_t d = 1; d < tinfos[i].n_dims; d++) nrows *= tinfos[i].dims[d];

        if (qt == GGUF_TYPE_F32) {
            size_t total = nrows;
            size_t _fi;
            for (_fi = 0; _fi < total; _fi++) {
                uint32_t v = ((uint32_t *)ptr)[_fi];
                ((uint32_t *)ptr)[_fi] = (v >> 24) | ((v >> 8) & 0xff00) |
                                          ((v << 8) & 0xff0000) | (v << 24);
            }
        } else if (qt == GGUF_TYPE_F16 || qt == GGUF_TYPE_BF16) {
            uint16_t *f16p = (uint16_t *)ptr;
            swap_f16_block(f16p, nrows);
        } else if (qt == GGUF_TYPE_Q8_0) {
            size_t nblocks = nrows / 32;
            for (size_t b = 0; b < nblocks; b++) {
                block_q8_0 *blk = (block_q8_0 *)((uint8_t *)ptr + b * sizeof(block_q8_0));
                blk->d = GGUF_LE16(blk->d);
            }
            /* BE swap verified: first block's d field is now in host byte order */
        } else if (qt == GGUF_TYPE_Q4_0 ||
                   qt == GGUF_TYPE_IQ4_NL ||
                   qt == GGUF_TYPE_Q4_0_4_4 || qt == GGUF_TYPE_Q4_0_8_8 ||
                   qt == GGUF_TYPE_Q4I_0_8_8 || qt == GGUF_TYPE_Q4_0_R8) {
            /* Element count per physical block group. The interleaved formats
             * pack SEVERAL rows into one block, so dividing the element count
             * by 32 (as for plain Q4_0) walks past the tensor: nblocks would be
             * 4x or 8x too large and the loop would byte-swap the `d` fields of
             * whatever tensor happens to follow in the file.
             *
             *   Q4_0 / IQ4_NL   : 32 elements per 18-byte block
             *   Q4_0_4_4        : 4 rows x 32 = 128 elements per 72-byte block
             *   Q4_0_8_8 / _R8  : 8 rows x 32 = 256 elements per 144-byte block
             *   Q4I_0_8_8       : 8 rows x 32 = 256 elements per 272-byte block
             * (Visible with a mixed-quant GGUF such as
             *  models/stories260K-stuffed.gguf: layer 1 holds q4_0_r8/q8_0_r8
             *  tensors and the logits went NaN right after it.) */
            size_t bs, elems_per_block;
            switch (qt) {
                case GGUF_TYPE_Q4_0_4_4:
                    bs = sizeof(block_q4_0x4); elems_per_block = 4 * 32; break;
                case GGUF_TYPE_Q4_0_8_8:
                case GGUF_TYPE_Q4_0_R8:
                    bs = sizeof(block_q4_0x8); elems_per_block = 8 * 32; break;
                case GGUF_TYPE_Q4I_0_8_8:
                    bs = sizeof(block_q4i_0x8); elems_per_block = 8 * 32; break;
                default: /* Q4_0, IQ4_NL */
                    bs = sizeof(block_q4_0); elems_per_block = 32; break;
            }
            size_t nblocks = nrows / elems_per_block;
            if (qt == GGUF_TYPE_Q4_0_4_4) {
                /* Q4_0_4_4: 4 FP16 deltas per block group */
                for (size_t b = 0; b < nblocks; b++) {
                    block_q4_0x4 *blk = (block_q4_0x4 *)((uint8_t *)ptr + b * bs);
                    for (int r = 0; r < 4; r++) blk->d[r] = GGUF_LE16(blk->d[r]);
                }
            } else if (qt == GGUF_TYPE_Q4_0_R8 || qt == GGUF_TYPE_Q4_0_8_8) {
                /* Q4_0_R8 / Q4_0_8_8: 8 FP16 deltas per block group */
                for (size_t b = 0; b < nblocks; b++) {
                    block_q4_0x8 *blk = (block_q4_0x8 *)((uint8_t *)ptr + b * bs);
                    for (int r = 0; r < 8; r++) blk->d[r] = GGUF_LE16(blk->d[r]);
                }
            } else if (qt == GGUF_TYPE_Q4I_0_8_8) {
                /* Q4I_0_8_8: 8 FP16 deltas per block group */
                for (size_t b = 0; b < nblocks; b++) {
                    block_q4i_0x8 *blk = (block_q4i_0x8 *)((uint8_t *)ptr + b * bs);
                    for (int r = 0; r < 8; r++) blk->d[r] = GGUF_LE16(blk->d[r]);
                }
            } else {
                for (size_t b = 0; b < nblocks; b++) {
                    block_q4_0 *blk = (block_q4_0 *)((uint8_t *)ptr + b * bs);
                    blk->d = GGUF_LE16(blk->d);
                }
            }
        } else if (qt == GGUF_TYPE_Q8_K_R8) {
            /* Q8_K_R8: 8 rows x 256 = 2048 elements per block group, with
             * 8 FP16 deltas at the front. Handled before the Q4_0 family so it
             * cannot be mistaken for a 32-element 18-byte Q4_0 block. */
            size_t nb = nrows / (8 * 256);
            for (size_t b = 0; b < nb; b++) {
                block_q8_k_r8 *blk = (block_q8_k_r8 *)((uint8_t *)ptr + b * sizeof(block_q8_k_r8));
                for (int r = 0; r < 8; r++) blk->d[r] = GGUF_LE16(blk->d[r]);
            }
        } else if (qt == GGUF_TYPE_Q2_0) {
            size_t nblocks = nrows / 128;
            for (size_t b = 0; b < nblocks; b++) {
                block_q2_0 *blk = (block_q2_0 *)((uint8_t *)ptr + b * sizeof(block_q2_0));
                blk->d = GGUF_LE16(blk->d);
            }
        } else if (qt == GGUF_TYPE_Q1_0) {
            size_t nblocks = nrows / 128;
            for (size_t b = 0; b < nblocks; b++) {
                block_q1_0 *blk = (block_q1_0 *)((uint8_t *)ptr + b * sizeof(block_q1_0));
                blk->d = GGUF_LE16(blk->d);
            }
        } else if (qt == GGUF_TYPE_Q5_K) {
            size_t nblocks = nrows / 256;
            for (size_t b = 0; b < nblocks; b++) {
                block_q5_K *blk = (block_q5_K *)((uint8_t *)ptr + b * sizeof(block_q5_K));
                blk->d = GGUF_LE16(blk->d);
                blk->dm = GGUF_LE16(blk->dm);
            }
        } else if (qt == GGUF_TYPE_Q6_K) {
            size_t nblocks = nrows / 256;
            for (size_t b = 0; b < nblocks; b++) {
                block_q6_K *blk = (block_q6_K *)((uint8_t *)ptr + b * sizeof(block_q6_K));
                blk->d = GGUF_LE16(blk->d);
            }
        } else if (qt == GGUF_TYPE_Q6_K_R4) {
            /* Q6_K_R4: 840-byte block group covers 4 rows x 256 = 1024
             * elements (not 256 like plain Q6_K), 4 FP16 deltas per group. */
            size_t nblocks = nrows / 1024;
            for (size_t b = 0; b < nblocks; b++) {
                block_q6_K_R4 *blk = (block_q6_K_R4 *)((uint8_t *)ptr + b * sizeof(block_q6_K_R4));
                for (int r = 0; r < 4; r++) blk->d[r] = GGUF_LE16(blk->d[r]);
            }
        } else if (qt == GGUF_TYPE_Q3_K) {
            size_t nblocks = nrows / 256;
            for (size_t b = 0; b < nblocks; b++) {
                block_q3_K *blk = (block_q3_K *)((uint8_t *)ptr + b * sizeof(block_q3_K));
                blk->d = GGUF_LE16(blk->d);
            }
        } else if (qt == GGUF_TYPE_Q2_K) {
            size_t nblocks = nrows / 256;
            for (size_t b = 0; b < nblocks; b++) {
                block_q2_K *blk = (block_q2_K *)((uint8_t *)ptr + b * sizeof(block_q2_K));
                blk->d = GGUF_LE16(blk->d);
                blk->dmin = GGUF_LE16(blk->dmin);
            }
        } else if (qt == GGUF_TYPE_IQ4_XS) {
            size_t nblocks = nrows / 256;
            for (size_t b = 0; b < nblocks; b++) {
                block_iq4_xs *blk = (block_iq4_xs *)((uint8_t *)ptr + b * sizeof(block_iq4_xs));
                blk->d = GGUF_LE16(blk->d);
            }
        } else if (qt == GGUF_TYPE_Q5_0) {
            size_t nblocks = nrows / 32;
            for (size_t b = 0; b < nblocks; b++) {
                block_q5_0 *blk = (block_q5_0 *)((uint8_t *)ptr + b * sizeof(block_q5_0));
                blk->d = GGUF_LE16(blk->d);
            }
        } else if (qt == GGUF_TYPE_Q5_1) {
            size_t nblocks = nrows / 32;
            for (size_t b = 0; b < nblocks; b++) {
                block_q5_1 *blk = (block_q5_1 *)((uint8_t *)ptr + b * sizeof(block_q5_1));
                blk->d = GGUF_LE16(blk->d);
                blk->m = GGUF_LE16(blk->m);
            }
        } else if (qt == GGUF_TYPE_Q6_0) {
            size_t nblocks = nrows / 32;
            for (size_t b = 0; b < nblocks; b++) {
                block_q6_0 *blk = (block_q6_0 *)((uint8_t *)ptr + b * sizeof(block_q6_0));
                blk->d = GGUF_LE16(blk->d);
            }
        } else if (qt == GGUF_TYPE_Q4_1) {
            /* Q4_1: 1 FP16 delta + 1 FP16 min per block (20 bytes, 32 values) */
            size_t nblocks = nrows / 32;
            for (size_t b = 0; b < nblocks; b++) {
                block_q4_1 *blk = (block_q4_1 *)((uint8_t *)ptr + b * sizeof(block_q4_1));
                blk->d = GGUF_LE16(blk->d);
                blk->m = GGUF_LE16(blk->m);
            }
        } else if (qt == GGUF_TYPE_Q8_0_R8 || qt == (gguf_type_t)208) {
            size_t nblocks = nrows / 256;
            for (size_t b = 0; b < nblocks; b++) {
                block_q8_0_r8 *blk = (block_q8_0_r8 *)((uint8_t *)ptr + b * sizeof(block_q8_0_r8));
                for (int r = 0; r < 8; r++) blk->d[r] = GGUF_LE16(blk->d[r]);
            }
        } else if (qt == GGUF_TYPE_IQ4_NL_R4) {
            size_t nblocks = nrows / 128;
            for (size_t b = 0; b < nblocks; b++) {
                block_iq4_nl_r4 *blk = (block_iq4_nl_r4 *)((uint8_t *)ptr + b * sizeof(block_iq4_nl_r4));
                for (int r = 0; r < 4; r++) blk->d[r] = GGUF_LE16(blk->d[r]);
            }
        } else {
            fprintf(stderr, "WARNING: big-endian BE swap: unsupported tensor type %u (%s) for tensor '%.*s' -- data will be corrupted\n",
                    (unsigned)qt, gguf_type_name(qt), (int)tinfos[i].name.len, tinfos[i].name.str);
        }
    }
        fprintf(stderr, "Big-endian: swap done (%.0fms)\n", (clock() - be_start) / (double)CLOCKS_PER_SEC * 1000);

        /* Restore mmap regions to read-only */
        for (int _si = 0; _si < m->n_splits; _si++) {
            if (m->splits[_si].mmap_addr && m->splits[_si].mmap_size > 0) {
                mprotect(m->splits[_si].mmap_addr, m->splits[_si].mmap_size, PROT_READ);
            }
        }
    } else {
        fprintf(stderr, "Big-endian: pre-processed (.ffug), skipping swap\n");
    }
#endif

    /* ---- Split fused SSM tensors ----
     * The fused tensors stack their components along the GGUF row axis (ne1).
     * Each row is independently quantized, so the split is a simple pointer
     * offset into the mmap'd data -- no dequant/requant round-trip needed.
     *
     * attn_qkv_gate: ne0=n_embd, ne1=conv_dim+value_dim (8192+4096=12288)
     *   rows [0, conv_dim)       -> attn_qkv
     *   rows [conv_dim, ne1)     -> attn_gate_ssm
     *
     * ssm_beta_alpha: ne0=n_embd, ne1=2*dt_rank (64)
     *   rows [0, dt_rank)        -> ssm_beta
     *   rows [dt_rank, 2*dt_rank) -> ssm_alpha
     *
     * NOT arch-gated. These fused spellings were introduced for SenseNova-Loop
     * v2, and the split used to run only for is_sensenova_loop/is_qwen4. But
     * converters also emit them for plain qwen35 SSM checkpoints: Huihui-Qwen3.5-9B
     * has `blk.N.attn_qkv_gate.weight` [4096, 12288] and
     * `blk.N.ssm_beta_alpha.weight` [4096, 64] and nothing else, so it failed
     * validation with "ERROR: SSM model is missing required SSM tensors" even
     * though every required matrix was present -- just fused. The split is a
     * pure row-offset into mmap'd data and the row counts are derived from the
     * config (conv_dim, ssm_dt_rank), so it is correct for any arch that has
     * these tensors. */
    {
        for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
            layer_weights_t *lw = &w->layers[l];

            /* Split attn_qkv_gate -> attn_qkv + attn_gate_ssm (row split) */
            if (lw->attn_qkv_gate && !lw->attn_qkv) {
                int conv_dim = 2 * cfg->ssm_d_state * cfg->ssm_n_group + cfg->ssm_d_inner;
                gguf_type_t qt = lw->type_attn_qkv_gate;
                size_t row_bytes = gguf_type_row_size(qt, cfg->n_embd);
                lw->attn_qkv = lw->attn_qkv_gate;
                lw->type_attn_qkv = qt;
                lw->attn_gate_ssm = (const uint8_t *)lw->attn_qkv_gate + (size_t)conv_dim * row_bytes;
                lw->type_attn_gate_ssm = qt;
            }

            /* Split ssm_beta_alpha -> ssm_beta + ssm_alpha (row split) */
            if (lw->ssm_beta_alpha && !lw->ssm_alpha) {
                gguf_type_t qt = lw->type_ssm_beta_alpha;
                size_t row_bytes = gguf_type_row_size(qt, cfg->n_embd);
                lw->ssm_beta = lw->ssm_beta_alpha;
                lw->type_ssm_beta = qt;
                lw->ssm_alpha = (const uint8_t *)lw->ssm_beta_alpha + (size_t)cfg->ssm_dt_rank * row_bytes;
                lw->type_ssm_alpha = qt;
            }
        }
    }

    /* Qwen4: split merged hc_*_down_inject [HD -> lr+hc] into down + inject by
     * row offset (rows are independently quantised; same trick as above). */
    if (cfg->is_qwen4 && w->q4) {
        const int HDm = cfg->q4_hc * cfg->n_embd;
        for (int l = 0; l < cfg->n_layers && l < MAX_LAYERS; l++) {
            qwen4_layer_weights_t *q = &w->q4[l];
            if (q->hc_attn_down_inject && !q->hc_attn_down) {
                gguf_type_t qt = q->type_hc_attn_down_inject;
                size_t rb = gguf_type_row_size(qt, HDm);
                q->hc_attn_down = q->hc_attn_down_inject; q->type_hc_attn_down = qt;
                q->hc_attn_inject = (const uint8_t *)q->hc_attn_down_inject + (size_t)cfg->q4_hc_lr * rb;
                q->type_hc_attn_inject = qt;
            }
            if (q->hc_ffn_down_inject && !q->hc_ffn_down) {
                gguf_type_t qt = q->type_hc_ffn_down_inject;
                size_t rb = gguf_type_row_size(qt, HDm);
                q->hc_ffn_down = q->hc_ffn_down_inject; q->type_hc_ffn_down = qt;
                q->hc_ffn_inject = (const uint8_t *)q->hc_ffn_down_inject + (size_t)cfg->q4_hc_lr * rb;
                q->type_hc_ffn_inject = qt;
            }
        }
    }

    free(tinfos);
    return 0;
}
