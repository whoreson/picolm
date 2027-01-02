#include "tokenizer.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <limits.h>
#include "model.h"

/* ---- GGUF string reader (reused from model.c logic) ---- */

static uint64_t read_u64_at(const uint8_t **p) {
    uint64_t v;
    memcpy(&v, *p, 8);
    *p += 8;
    return GGUF_LE64(v);
}

/* ---- FNV-1a hash (same as qwen_tokenize.c) ---- */

static uint32_t fnv1a(const char *s, int n) {
    uint32_t h = 2166136261u;
    for (int i = 0; i < n; i++) {
        h ^= (uint8_t)s[i];
        h *= 16777619u;
    }
    return h;
}

/* ---- Sorted index for binary search (kept for backward compat / decode) ---- */

static char **g_vocab_for_sort; /* global for qsort comparison */

static int cmp_sorted(const void *a, const void *b) {
    int ia = *(const int *)a;
    int ib = *(const int *)b;
    return strcmp(g_vocab_for_sort[ia], g_vocab_for_sort[ib]);
}

/* ---- Hash table: string -> token_id (open addressing, FNV-1a) ----
 *
 * This replaces the O(log V) binary search with O(1) lookup for the
 * SPM merge loop. Built at load time from the vocab strings.
 *
 * Size: 2x vocab_size to keep load factor at 0.5 (good for open addressing).
 * Power of 2 for fast modulo via bitmask. */

#define TOK_HASH_BITS 16   /* 65536 entries -- enough for 32K vocab at 0.5 load */

static int tok_hash_lookup(const tokenizer_t *t, const char *s, int len) {
    uint32_t mask = (uint32_t)t->tok_hash_cap - 1;
    uint32_t h = fnv1a(s, len) & mask;
    for (;;) {
        int id = t->tok_hash[h];
        if (id < 0) return -1;  /* empty slot = not found */
        if (t->tok_len[id] == len && memcmp(t->vocab[id], s, (size_t)len) == 0)
            return id;
        h = (h + 1) & mask;  /* linear probing */
    }
}

/* ---- Public API ---- */

int tokenizer_load(tokenizer_t *t, const model_t *m) {
    /* Callers declare `tokenizer_t tokenizer;` and pass it by address, so an
     * early NULL return here used to crash on `t->bos_id` before anything was
     * even parsed. Reset the handle first: tokenizer_free() and the many
     * error paths then see a clean, freeable object. */
    memset(t, 0, sizeof(*t));
    if (!m) {
        fprintf(stderr, "ERROR: tokenizer_load called with no model\n");
        return -1;
    }
    int vs = m->config.vocab_size;
    t->vocab_size = vs;
    t->bos_id = m->tok_bos_id;
    t->eos_id = m->tok_eos_id;
    t->space_marker = m->tok_space_marker;
    t->add_space_prefix = m->tok_add_space_prefix;
    t->token_type = NULL;
    t->n_token_type = 0;
    t->tok_hash = NULL;
    t->tok_hash_cap = 0;
    t->tok_len = NULL;

    /* Allocate vocab, scores, sorted index, tok_len, hash table */
    t->vocab = (char **)calloc((size_t)vs, sizeof(char *));
    t->scores = (float *)calloc((size_t)vs, sizeof(float));
    t->sorted_idx = (int *)malloc((size_t)vs * sizeof(int));
    t->tok_len = (int *)malloc((size_t)vs * sizeof(int));
    if (!t->vocab || !t->scores || !t->sorted_idx || !t->tok_len) {
        fprintf(stderr, "OOM allocating tokenizer\n");
        return -1;
    }

    /* Hash table: 2x vocab_size, rounded up to power of 2, minimum 65536 */
    {
        uint32_t cap = (uint32_t)vs * 2;
        if (cap < (1u << TOK_HASH_BITS)) cap = 1u << TOK_HASH_BITS;
        /* Round up to power of 2 */
        uint32_t bits = 0;
        while ((1u << bits) < cap) bits++;
        cap = 1u << bits;
        t->tok_hash_cap = (int)cap;
        t->tok_hash = (int *)calloc((size_t)cap, sizeof(int));
        if (!t->tok_hash) {
            fprintf(stderr, "OOM allocating tokenizer hash table\n");
            return -1;
        }
        memset(t->tok_hash, -1, (size_t)cap * sizeof(int));
    }

    /* Read vocab strings from GGUF metadata array */
    if (m->tok_tokens_data && m->tok_n_tokens > 0) {
        const uint8_t *p = (const uint8_t *)m->tok_tokens_data;
        uint64_t n = m->tok_n_tokens;
        if ((int)n > vs) n = (uint64_t)vs;

        for (uint64_t i = 0; i < n; i++) {
            uint64_t slen = read_u64_at(&p);
            /* Allocate and copy the string with null terminator */
            t->vocab[i] = (char *)malloc((size_t)slen + 1);
            if (t->vocab[i]) {
                memcpy(t->vocab[i], p, (size_t)slen);
                t->vocab[i][slen] = '\0';
            }
            p += slen;
        }
    }

    /* Fill any remaining entries with empty strings, cache lengths, populate hash table */
    {
        uint32_t mask = (uint32_t)t->tok_hash_cap - 1;
        for (int i = 0; i < vs; i++) {
            if (!t->vocab[i]) {
                t->vocab[i] = (char *)calloc(1, 1);
            }
            t->tok_len[i] = (int)strlen(t->vocab[i]);
            /* Insert into hash table (skip empty strings) */
            if (t->tok_len[i] > 0) {
                uint32_t h = fnv1a(t->vocab[i], t->tok_len[i]) & mask;
                for (;;) {
                    if (t->tok_hash[h] < 0) {
                        t->tok_hash[h] = i;
                        break;
                    }
                    h = (h + 1) & mask;
                }
            }
        }
    }

    /* Read scores */
    if (m->tok_scores_data && m->tok_n_scores > 0) {
        uint64_t n = m->tok_n_scores;
        if ((int)n > vs) n = (uint64_t)vs;
#if defined(__APPLE__) && defined(__ppc__)
        /* GGUF stores F32 as little-endian; swap on big-endian */
        { const uint32_t *src32 = (const uint32_t *)m->tok_scores_data;
          for (uint64_t i = 0; i < n; i++) {
              uint32_t vi = GGUF_LE32(src32[i]);
              memcpy(&t->scores[i], &vi, 4);
          }
        }
#else
        memcpy(t->scores, m->tok_scores_data, (size_t)n * sizeof(float));
#endif
    }

    /* Read token_type array (3=control, 4=user_defined) */
    if (m->tok_token_type_data && m->tok_n_token_type > 0) {
        t->token_type = (const int32_t *)m->tok_token_type_data;
        t->n_token_type = (int)m->tok_n_token_type;
        if (t->n_token_type > vs) t->n_token_type = vs;
    }

    /* Build sorted index */
    for (int i = 0; i < vs; i++) {
        t->sorted_idx[i] = i;
    }
    g_vocab_for_sort = t->vocab;
    qsort(t->sorted_idx, (size_t)vs, sizeof(int), cmp_sorted);

    /* Build special tokens cache (for SPM partitioning).
     * Collect all tokens with type 3 (control), 4 (user_defined), 5 (unknown).
     * Sorted by string length descending so longer matches are found first. */
    t->n_special_tokens = 0;
    t->special_tokens = NULL;
    if (t->token_type) {
        /* First count */
        int nspec = 0;
        int nn = t->n_token_type;
        for (int i = 0; i < nn && i < vs; i++) {
            int32_t ty = t->token_type[i];
            if (ty == 3 || ty == 4 || ty == 5) nspec++;
        }
        if (nspec > 0) {
            t->special_tokens = (int *)malloc((size_t)nspec * sizeof(int));
            int idx = 0;
            for (int i = 0; i < nn && i < vs; i++) {
                int32_t ty = t->token_type[i];
                if (ty == 3 || ty == 4 || ty == 5) {
                    t->special_tokens[idx++] = i;
                }
            }
            t->n_special_tokens = nspec;
            /* Sort by string length descending (longest first) */
            for (int i = 0; i < nspec - 1; i++) {
                for (int j = i + 1; j < nspec; j++) {
                    int li = (int)strlen(t->vocab[t->special_tokens[i]]);
                    int lj = (int)strlen(t->vocab[t->special_tokens[j]]);
                    if (lj > li) {
                        int tmp = t->special_tokens[i];
                        t->special_tokens[i] = t->special_tokens[j];
                        t->special_tokens[j] = tmp;
                    }
                }
            }
        }
    }

    /* Gemma 4: BPE merge ranks */
    t->bpe_merges = 0; t->merge_hash = NULL; t->merge_str = NULL; t->merge_len = NULL; t->n_merges = 0;
    if ((m->config.is_gemma4 || m->tok_space_marker == 1) && m->tok_merges_data && m->tok_n_merges > 0) {
        int nm = (int)m->tok_n_merges;
        uint32_t cap = 1; while (cap < (uint32_t)nm * 2) cap <<= 1;
        t->merge_hash = (int *)malloc((size_t)cap * sizeof(int));
        t->merge_str = (const char **)malloc((size_t)nm * sizeof(char *));
        t->merge_len = (int *)malloc((size_t)nm * sizeof(int));
        if (t->merge_hash && t->merge_str && t->merge_len) {
            memset(t->merge_hash, -1, (size_t)cap * sizeof(int));
            t->merge_cap = (int)cap;
            const uint8_t *p = (const uint8_t *)m->tok_merges_data;
            for (int i = 0; i < nm; i++) {
                uint64_t sl = read_u64_at(&p);
                t->merge_str[i] = (const char *)p; t->merge_len[i] = (int)sl;
                p += sl;
                uint32_t h = fnv1a(t->merge_str[i], (int)sl) & (cap - 1);
                while (t->merge_hash[h] >= 0) h = (h + 1) & (cap - 1);
                t->merge_hash[h] = i;   /* first occurrence = lowest rank wins */
            }
            t->n_merges = nm;
            t->bpe_merges = 1;
        }
    }

    fprintf(stderr, "Tokenizer loaded: %d tokens, bos=%u, eos=%u, special=%d%s\n",
            vs, t->bos_id, t->eos_id, t->n_special_tokens, t->bpe_merges ? ", BPE merges" : "");
    return 0;
}

/* ---- Gemma 4 BPE (merge ranks over UTF-8 characters) ---- */

static int merge_rank(const tokenizer_t *t, const char *a, int la, const char *b, int lb) {
    char buf[512];
    if (la + lb + 1 > (int)sizeof(buf)) return -1;
    memcpy(buf, a, (size_t)la); buf[la] = ' '; memcpy(buf + la + 1, b, (size_t)lb);
    int n = la + lb + 1;
    uint32_t mask = (uint32_t)t->merge_cap - 1;
    uint32_t h = fnv1a(buf, n) & mask;
    for (;;) {
        int id = t->merge_hash[h];
        if (id < 0) return -1;
        if (t->merge_len[id] == n && memcmp(t->merge_str[id], buf, (size_t)n) == 0) return id;
        h = (h + 1) & mask;
    }
}

static void bpe_emit(const tokenizer_t *t, const char *s, int n, int *tokens, int max_tokens, int *out_pos) {
    int id = tok_hash_lookup(t, s, n);
    if (id >= 0) { if (*out_pos < max_tokens) tokens[(*out_pos)++] = id; return; }
    static const char *hex = "0123456789ABCDEF";
    for (int i = 0; i < n; i++) {
        uint8_t ch = (uint8_t)s[i];
        char b[7] = { '<', '0', 'x', hex[ch >> 4], hex[ch & 15], '>', 0 };
        int bid = tok_hash_lookup(t, b, 6);
        if (bid >= 0 && *out_pos < max_tokens) tokens[(*out_pos)++] = bid;
    }
}

static void bpe_word(const tokenizer_t *t, const char *w, int n, int *tokens, int max_tokens, int *out_pos) {
    /* symbols = UTF-8 characters */
    int *st = (int *)malloc((size_t)(n + 1) * 3 * sizeof(int));
    if (!st) return;
    int *len = st + (n + 1), *rank = st + 2 * (n + 1);
    int ns = 0;
    for (int i = 0; i < n; ) {
        uint8_t c = (uint8_t)w[i];
        int cl = c < 0x80 ? 1 : (c >> 5) == 6 ? 2 : (c >> 4) == 14 ? 3 : (c >> 3) == 30 ? 4 : 1;
        if (i + cl > n) cl = n - i;
        st[ns] = i; len[ns] = cl; ns++; i += cl;
    }
    for (int i = 0; i + 1 < ns; i++) rank[i] = merge_rank(t, w + st[i], len[i], w + st[i + 1], len[i + 1]);
    while (ns > 1) {
        int best = -1, br = 0x7fffffff;
        for (int i = 0; i + 1 < ns; i++) if (rank[i] >= 0 && rank[i] < br) { br = rank[i]; best = i; }
        if (best < 0) break;
        len[best] += len[best + 1];
        for (int i = best + 1; i + 1 < ns; i++) { st[i] = st[i + 1]; len[i] = len[i + 1]; rank[i] = rank[i + 1]; }
        ns--;
        if (best > 0) rank[best - 1] = merge_rank(t, w + st[best - 1], len[best - 1], w + st[best], len[best]);
        if (best + 1 < ns) rank[best] = merge_rank(t, w + st[best], len[best], w + st[best + 1], len[best + 1]);
    }
    for (int i = 0; i < ns; i++) bpe_emit(t, w + st[i], len[i], tokens, max_tokens, out_pos);
    free(st);
}

/* Raw text fragment: spaces -> space marker (see below), split into runs
 * of non-newlines and runs of newlines, BPE each run. */
static void bpe_tokenize_fragment(const tokenizer_t *t, const char *frag, int frag_len,
                                  int *tokens, int max_tokens, int *out_pos) {
    char *esc = (char *)malloc((size_t)frag_len * 3 + 1);
    if (!esc) return;
    int n = 0;
    for (int i = 0; i < frag_len; i++) {
        if (frag[i] == ' ') {
            /* Space marker, mirroring spm_tokenize_fragment(): U+0100 for
             * smollm/Qwen-style BPE (space_marker 1/3), literal space for
             * marker 2, U+2581 otherwise. The merges and vocab both use
             * U+0100 for smollm (e.g. token 389 = C4 A0 42); converting to
             * U+0120 made every space-prefixed merge miss. */
            if (t->space_marker == 1 || t->space_marker == 3) {
                esc[n++] = (char)0xC4; esc[n++] = (char)0xA0;
            } else if (t->space_marker == 2) {
                esc[n++] = ' ';
            } else {
                esc[n++] = (char)0xE2; esc[n++] = (char)0x96; esc[n++] = (char)0x81;
            }
        } else if ((unsigned char)frag[i] < 0x21) {
            /* Control bytes (incl. '\n') are stored in the vocab in
             * byte-mapped form: byte b -> U+0100+b (llama.cpp's
             * unicode_byte_to_utf8: unprintable bytes get U+0100+n in
             * order). The vocab string for token 198 is C4 8A (U+010A),
             * not a raw 0x0A, so a literal '\n' lookup always missed and
             * every newline was silently dropped. Emit the mapped
             * form; bpe_word() then matches it via merge ranks / direct
             * lookup, exactly as for other symbols. */
            esc[n++] = (char)0xC4; esc[n++] = (char)(0x80 | (unsigned char)frag[i]);
        } else esc[n++] = frag[i];
    }
    for (int i = 0; i < n; ) {
        /* A run of mapped newlines (C4 8A pairs) is a separate word,
         * matching the old '\n'-run split; other text is one word. */
        int is_nl = n - i >= 2 && (unsigned char)esc[i] == 0xC4 &&
                   (unsigned char)esc[i + 1] == 0x8A;
        int j = i;
        if (is_nl) {
            while (j + 1 < n && (unsigned char)esc[j] == 0xC4 &&
                   (unsigned char)esc[j + 1] == 0x8A) j += 2;
        } else {
            while (j < n && !((unsigned char)esc[j] == 0xC4 &&
                               j + 1 < n && (unsigned char)esc[j + 1] == 0x8A)) j++;
        }
        bpe_word(t, esc + i, j - i, tokens, max_tokens, out_pos);
        i = j;
    }
    free(esc);
}

/* ---- SPM helpers ----

 * Priority-queue based SPM tokenizer (O(n log n) instead of O(n^2)).
 * Ported from llama.cpp's llm_tokenizer_spm_session.
 *
 * Algorithm:
 *   1. Split normalized text into UTF-8 character symbols (linked list)
 *   2. Seed max-heap with all adjacent pairs that form valid vocab tokens
 *   3. Pop highest-score bigram, merge symbols, check new neighbors
 *   4. Walk surviving symbols, emit token IDs via hash lookup
 *
 * Key insight: merges only happen when the concatenated string exists in
 * the vocab (tok_hash_lookup succeeds). Therefore every surviving symbol
 * (n > 0) always represents a valid vocab token. No rev_merge map needed.
 * The only exception: bytes that failed both char and <0xHH> lookup during
 * Step 1 -- these survive as single-byte symbols with no vocab match.
 * They get byte-level fallback during output.
 */

/* Symbol in the doubly-linked list of character tokens */
typedef struct {
    int prev;         /* index in syms[], or -1 */
    int next;         /* index in syms[], or -1 */
    const char *text; /* pointer into norm buffer (stable) */
    int n;            /* byte length (extended during merge, zeroed when consumed) */
} spm_sym;

/* Bigram for the max-heap */
typedef struct {
    float score;
    int left;
    int right;
    int size;   /* left.n + right.n at time of creation (for stale detection) */
} spm_bigram;

/* Max-heap: higher score = higher priority = merged first.
 * Tie-break: lower left index wins (deterministic, matches SPM spec). */
static void heap_push(spm_bigram *heap, int *hsize, spm_bigram bg) {
    int i = (*hsize)++;
    heap[i] = bg;
    while (i > 0) {
        int p = (i - 1) / 2;
        if (heap[p].score > bg.score) break;
        if (heap[p].score == bg.score && heap[p].left <= bg.left) break;
        heap[i] = heap[p];
        i = p;
    }
    heap[i] = bg;
}

static spm_bigram heap_pop(spm_bigram *heap, int *hsize) {
    spm_bigram top = heap[0];
    int last = --*hsize;
    if (*hsize > 0) {
        spm_bigram bg = heap[last];
        int i = 0;
        for (;;) {
            int c = 2 * i + 1;
            if (c >= *hsize) break;
            int c2 = c + 1;
            if (c2 < *hsize && (heap[c2].score > heap[c].score ||
                (heap[c2].score == heap[c].score && heap[c2].left < heap[c].left)))
                c = c2;
            if (bg.score > heap[c].score) break;
            if (bg.score == heap[c].score && bg.left <= heap[c].left) break;
            heap[i] = heap[c];
            i = c;
        }
        heap[i] = bg;
    }
    return top;
}

/* Try to add a bigram for adjacent symbols (left, right) to the heap.
 * Returns 1 if added, 0 if not a valid merge. */
static int try_add_bigram(const tokenizer_t *t, spm_sym *syms,
                          int left, int right, spm_bigram *heap, int *hsize) {
    if (left < 0 || right < 0) return 0;
    if (syms[left].n <= 0 || syms[right].n <= 0) return 0;

    int llen = syms[left].n;
    int rlen = syms[right].n;
    int tlen = llen + rlen;
    if (tlen > 256) return 0; /* safety limit */

    /* Inline concatenation into stack buffer */
    char merged[256];
    memcpy(merged, syms[left].text, (size_t)llen);
    memcpy(merged + llen, syms[right].text, (size_t)rlen);
    merged[tlen] = '\0';

    int tok = tok_hash_lookup(t, merged, tlen);
    if (tok < 0) return 0;

    spm_bigram bg;
    bg.left = left;
    bg.right = right;
    bg.score = t->scores[tok];
    bg.size = tlen;
    heap_push(heap, hsize, bg);
    return 1;
}

/* Emit tokens for a single surviving symbol.
 * For merged symbols: always a valid vocab token (proven above).
 * For unmatched bytes: fallback to <0xHH> per byte or skip. */
static int emit_symbol(const tokenizer_t *t, const char *text, int n,
                       int *tokens, int max_tokens, int *out_pos) {
    /* Try as a whole token first */
    int tok = tok_hash_lookup(t, text, n);
    if (tok >= 0) {
        if (*out_pos < max_tokens) tokens[(*out_pos)++] = tok;
        return 1;
    }

    /* Fallback: emit each byte as <0xHH> or skip */
    int emitted = 0;
    for (int j = 0; j < n && *out_pos < max_tokens; j++) {
        char byte_tok[8];
        int blen = snprintf(byte_tok, sizeof(byte_tok), "<0x%02X>",
                            (unsigned char)text[j]);
        int bt = tok_hash_lookup(t, byte_tok, blen);
        if (bt >= 0) {
            tokens[(*out_pos)++] = bt;
            emitted++;
        }
    }
    return emitted;
}

/* Tokenize a single raw text fragment using priority-queue SPM merge.
 * Writes tokens starting at tokens[out_pos], increments *out_pos.
 * Returns the number of new tokens appended. */
static int spm_tokenize_fragment(const tokenizer_t *t, const char *frag, int frag_len,
                                  int *tokens, int max_tokens, int *out_pos,
                                  int prepend_space) {
    const unsigned char *sp;
    int sp_len;
    if (t->space_marker == 1 || t->space_marker == 3) {
        static const unsigned char sp_0100[] = {0xC4, 0xA0};
        sp = sp_0100; sp_len = 2;
    } else if (t->space_marker == 2) {
        static const unsigned char sp_literal[] = {' '};
        sp = sp_literal; sp_len = 1;
    } else {
        static const unsigned char sp_2581[] = {0xE2, 0x96, 0x81};
        sp = sp_2581; sp_len = 3;
    }

    /* Normalize: replace spaces with space marker, optionally prepend */
    int norm_cap = frag_len * (sp_len + 1) + (prepend_space ? sp_len : 0) + 4;
    char *norm = (char *)malloc((size_t)norm_cap);
    int norm_len = 0;

    if (prepend_space) {
        for (int i = 0; i < sp_len; i++) norm[norm_len++] = (char)sp[i];
    }
    for (int i = 0; i < frag_len; i++) {
        if (frag[i] == ' ') {
            for (int j = 0; j < sp_len; j++) norm[norm_len++] = (char)sp[j];
        } else {
            norm[norm_len++] = frag[i];
        }
    }
    norm[norm_len] = '\0';

    /* Step 1: Split into UTF-8 character symbols (linked list) */
    int max_syms = norm_len + 1;
    spm_sym *syms = (spm_sym *)calloc((size_t)max_syms, sizeof(spm_sym));
    int nsyms = 0;

    for (int i = 0; i < norm_len; ) {
        int clen = 1;
        unsigned char c = (unsigned char)norm[i];
        if (c >= 0xF0) clen = 4;
        else if (c >= 0xE0) clen = 3;
        else if (c >= 0xC0) clen = 2;
        if (i + clen > norm_len) clen = norm_len - i;

        /* Try to match the whole UTF-8 sequence as a token */
        int tok = tok_hash_lookup(t, norm + i, clen);
        if (tok < 0) {
            /* Multi-byte char not in vocab. Split into individual bytes so each
             * byte gets its own symbol. This matches the old O(n^2) behavior:
             * when a full UTF-8 sequence fails, advance by 1 byte, allowing
             * <0xHH> byte tokens to be created and participate in merges with
             * neighboring real tokens. */
            clen = 1;
        }

        syms[nsyms].prev = nsyms - 1;
        syms[nsyms].next = nsyms + 1; /* will be corrected for last element */
        syms[nsyms].text = norm + i;
        syms[nsyms].n = clen;
        nsyms++;
        i += clen;
    }
    if (nsyms > 0) syms[nsyms - 1].next = -1;

    if (nsyms == 0) {
        free(norm);
        free(syms);
        return 0;
    }

    /* Step 2: Seed max-heap with all adjacent pairs that form valid tokens */
    /* Each merge adds at most 2 new bigrams, worst case: (nsyms-1) initial + 2*(nsyms-1) pushes */
    int max_heap = 3 * nsyms;
    spm_bigram *heap = (spm_bigram *)malloc((size_t)max_heap * sizeof(spm_bigram));
    int hsize = 0;

    for (int i = 1; i < nsyms; i++) {
        try_add_bigram(t, syms, i - 1, i, heap, &hsize);
    }

    /* Step 3: Process merges via priority queue (O(n log n) total) */
    while (hsize > 0) {
        spm_bigram bg = heap_pop(heap, &hsize);

        int li = bg.left;
        int ri = bg.right;

        /* Bounds check */
        if (li < 0 || li >= nsyms || ri < 0 || ri >= nsyms) continue;

        /* Stale checks: both alive, sizes match, right is immediate successor */
        if (syms[li].n == 0 || syms[ri].n == 0) continue;
        if (syms[li].n + syms[ri].n != bg.size) continue;
        if (syms[li].next != ri) continue;

        /* Merge right into left */
        syms[li].n += syms[ri].n;
        syms[ri].n = 0; /* mark consumed */

        /* Update linked list: remove right from chain */
        int rnext = syms[ri].next;
        syms[li].next = rnext;
        if (rnext >= 0) syms[rnext].prev = li;

        /* Check new neighbors */
        if (syms[li].prev >= 0)
            try_add_bigram(t, syms, syms[li].prev, li, heap, &hsize);
        if (syms[li].next >= 0)
            try_add_bigram(t, syms, li, syms[li].next, heap, &hsize);
    }

    /* Step 4: Output surviving symbols (n > 0) */
    /* Traverse linked list forward, emit each surviving symbol */
    int count = 0;
    for (int i = 0; i < nsyms; i++) {
        if (syms[i].n == 0) continue;
        if (*out_pos >= max_tokens) break;
        int emitted = emit_symbol(t, syms[i].text, syms[i].n,
                                  tokens, max_tokens, out_pos);
        count += emitted;
    }

    free(heap);
    free(syms);
    free(norm);
    return count;
}
   /* Fragment types for partitioning */
#define FRAG_TYPE_RAW   0
#define FRAG_TYPE_TOKEN 1

typedef struct {
    int type;          /* FRAG_TYPE_RAW or FRAG_TYPE_TOKEN */
    int offset;        /* offset into original text (for raw) */
    int length;        /* length in bytes (for raw) */
    int token_id;      /* token ID (for FRAG_TYPE_TOKEN) */
} frag_t;

int tokenizer_encode(const tokenizer_t *t, const char *text, int *tokens, int max_tokens, int add_bos) {
    int n_tokens = 0;

    if (add_bos && n_tokens < max_tokens) {
        tokens[n_tokens++] = (int)t->bos_id;
    }

    if (!text || !*text) return n_tokens;

    int text_len = (int)strlen(text);

    /* If no special tokens are defined, fall through to simple SPM on the whole text.
     * This preserves backward compatibility for models without special token types. */
    if (t->n_special_tokens == 0) {
        /* Use the fragment tokenizer without partitioning */
        int out_pos = n_tokens;
        int prepend_space = (t->space_marker != 3) && t->add_space_prefix;
        if (t->bpe_merges) bpe_tokenize_fragment(t, text, text_len, tokens, max_tokens, &out_pos);
        else (void)spm_tokenize_fragment(t, text, text_len, tokens, max_tokens, &out_pos, prepend_space);
        return out_pos;
    }

    /* ---- Special token partitioning ----
     * Scan text for special token occurrences (longest first),
     * splitting into fragments of raw text and token IDs. */

    /* Allocate worst-case fragments: every character could be a special match boundary.
     * In practice, it'll be far fewer. */
    int max_frags = text_len + 1;
    frag_t *frags = (frag_t *)calloc((size_t)max_frags, sizeof(frag_t));
    int n_frags = 0;

    /* We process the text left-to-right, finding the earliest special token match.
     * Among all special tokens, we find the one with the earliest occurrence;
     * if there's a tie, we prefer the longest match (since they're sorted longest-first,
     * we check in order and take the earliest offset). */
    int pos = 0; /* current position in text */
    while (pos < text_len) {
        /* Find the earliest special token match at or after pos */
        int best_offset = -1;
        int best_tok = -1;
        int best_slen = 0;

        for (int si = 0; si < t->n_special_tokens; si++) {
            int tok_id = t->special_tokens[si];
            const char *tok_str = t->vocab[tok_id];
            int tok_len = (int)strlen(tok_str);
            if (tok_len == 0) continue;

            /* Search for this special token at or after pos */
            for (int search_pos = pos; search_pos <= text_len - tok_len; search_pos++) {
                if (strncmp(text + search_pos, tok_str, (size_t)tok_len) == 0) {
                    if (best_offset < 0 || search_pos < best_offset ||
                        (search_pos == best_offset && tok_len > best_slen)) {
                        best_offset = search_pos;
                        best_tok = tok_id;
                        best_slen = tok_len;
                    }
                    break; /* found earliest occurrence of this special token */
                }
            }
        }

        if (best_offset < 0) {
            /* No more special tokens found — rest is raw text */
            if (pos < text_len) {
                frags[n_frags].type = FRAG_TYPE_RAW;
                frags[n_frags].offset = pos;
                frags[n_frags].length = text_len - pos;
                n_frags++;
            }
            break;
        }

        /* Raw text fragment before the special token match */
        if (best_offset > pos) {
            frags[n_frags].type = FRAG_TYPE_RAW;
            frags[n_frags].offset = pos;
            frags[n_frags].length = best_offset - pos;
            n_frags++;
        }

        /* Special token fragment */
        frags[n_frags].type = FRAG_TYPE_TOKEN;
        frags[n_frags].token_id = best_tok;
        n_frags++;

        pos = best_offset + best_slen;
    }

    /* Now process fragments: raw text gets SPM tokenized, tokens are inserted directly */
    int out_pos = n_tokens;
    int prev_was_special = 1; /* start of text counts as "after special" for space prefix */
    int prepend_space = (t->space_marker != 3) && t->add_space_prefix;

    for (int fi = 0; fi < n_frags; fi++) {
        if (frags[fi].type == FRAG_TYPE_TOKEN) {
            if (out_pos < max_tokens) {
                tokens[out_pos++] = frags[fi].token_id;
            }
            prev_was_special = 1;
        } else {
            /* Raw text fragment — SPM tokenize with whitespace normalization.
             * If add_space_prefix is true and previous fragment was special,
             * prepend a space marker. */
            int do_prepend = prepend_space && prev_was_special;
            if (t->bpe_merges)
                bpe_tokenize_fragment(t, text + frags[fi].offset, frags[fi].length, tokens, max_tokens, &out_pos);
            else
                (void)spm_tokenize_fragment(t, text + frags[fi].offset, frags[fi].length,
                                             tokens, max_tokens, &out_pos, do_prepend);
            prev_was_special = 0;
        }
    }

    free(frags);
    return out_pos;
}

const char *tokenizer_decode(const tokenizer_t *t, int prev_token, int token) {
    if (token < 0 || token >= t->vocab_size) return "";

    /* Only hide BOS/EOS; other special tokens (tool_call tags, etc.)
     * must still be printed so stop-word matching can see them. */
    if ((uint32_t)token == t->bos_id || (uint32_t)token == t->eos_id) return "";

    const char *str = t->vocab[token];

    /* Handle byte tokens: <0xHH> -> single byte */
    /* Must check length first to avoid OOB read on short strings */
    {
        int slen = (int)strlen(str);
        if (slen == 6 && str[0] == '<' && str[1] == '0' && str[2] == 'x' && str[5] == '>') {
            static char byte_buf[2];
            unsigned int val = 0;
            for (int i = 3; i < 5; i++) {
                val <<= 4;
                char c = str[i];
                if (c >= '0' && c <= '9') val += (unsigned)(c - '0');
                else if (c >= 'A' && c <= 'F') val += (unsigned)(c - 'A' + 10);
                else if (c >= 'a' && c <= 'f') val += (unsigned)(c - 'a' + 10);
            }
            byte_buf[0] = (char)val;
            byte_buf[1] = '\0';
            return byte_buf;
        }
    }

    /* Unescape whitespace markers in the token string.
     * llama.cpp: replace_all(word, "\xe2\x96\x81", " ");
     * Must handle ALL occurrences, not just the leading one,
     * because tokens like "  " (4-space indent) are stored as
     * multiple U+2581 markers, each representing one space.
     *
     * After BOS, ALL leading space markers are stripped (not just the
     * first one), matching SentencePiece spec where the first
     * non-control token after BOS should have all leading spaces removed.
     *
     * Only U+2581 (SentencePiece) and U+0100 (SmolLM/Qwen) are treated
     * as space markers. U+00A0 is a literal non-breaking space and is
     * NOT converted. */
    static char space_buf[256];
    int out = 0;
    const char *s = str;
    int skip_leading = (prev_token == (int)t->bos_id);
    int changed = 0;

    while (*s && out < (int)sizeof(space_buf) - 1) {
        if ((unsigned char)s[0] == 0xE2 && (unsigned char)s[1] == 0x96 && (unsigned char)s[2] == 0x81) {
            /* U+2581 SentencePiece space marker */
            if (!skip_leading) {
                space_buf[out++] = ' ';
            } else {
                /* Skip all leading space markers after BOS */
            }
            s += 3;
            changed = 1;
        } else if (t->bpe_merges && (unsigned char)s[0] >= 0xC2 && (unsigned char)s[0] < 0xE0 &&
                   (unsigned char)s[1] >= 0x80 && (unsigned char)s[1] < 0xC0) {
            /* Byte-mapped BPE vocab (SmolLM/Qwen): unprintable bytes are
             * stored as U+0100+n (llama.cpp unicode_byte_to_utf8), e.g.
             * token 198 is C4 8A (U+010A) for byte 0x0A, not a raw 0x0A.
             * Reverse the mapping here so generated text gets real bytes
             * (newlines, tabs, ...) instead of the mapped glyphs. */
            uint32_t cp = ((uint32_t)(unsigned char)s[0] & 0x1F) << 6 |
                          ((uint32_t)(unsigned char)s[1] & 0x3F);
            if (cp >= 0x100 && cp <= 0x143) {
                int n = (int)cp - 0x100;  /* index among unprintable bytes */
                uint8_t b = (n < 33) ? (uint8_t)n
                                     : (n < 67) ? (uint8_t)(0x7F + (n - 33))
                                                : (uint8_t)0xAD;
                if (b == ' ' && skip_leading) {
                    /* Leading space after BOS: strip, as before. */
                } else {
                    space_buf[out++] = (char)b;
                    skip_leading = 0;
                }
                s += 2;
                changed = 1;
            } else {
                skip_leading = 0;
                space_buf[out++] = *s++;
            }
        } else {
            /* First non-space character: stop skipping */
            skip_leading = 0;
            space_buf[out++] = *s++;
        }
    }
    if (changed) {
        space_buf[out] = '\0';
        return space_buf;
    }

    return str;
}

void tokenizer_free(tokenizer_t *t) {
    free(t->merge_hash); t->merge_hash = NULL;
    free(t->merge_str); t->merge_str = NULL;
    free(t->merge_len); t->merge_len = NULL;
    t->bpe_merges = 0;
    if (t->vocab) {
        for (int i = 0; i < t->vocab_size; i++) {
            free(t->vocab[i]);
        }
        free(t->vocab);
        t->vocab = NULL;
    }
    free(t->scores);
    t->scores = NULL;
    free(t->sorted_idx);
    t->sorted_idx = NULL;
    free(t->tok_hash);
    t->tok_hash = NULL;
    t->tok_hash_cap = 0;
    free(t->tok_len);
    t->tok_len = NULL;
    free(t->special_tokens);
    t->special_tokens = NULL;
    t->n_special_tokens = 0;
}
