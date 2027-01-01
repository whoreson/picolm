/* Native GPT-2 byte-level BPE tokenizer, shared by Qwen3.5/3.6 and Mistral
 * Tekken (Mistral-Nemo-2407 and later) models.
 * Qwen support ported from q36 (https://github.com/ambud-sh/q36) for PicoLM.
 *
 * Uses the model's GGUF metadata directly: vocab strings, merges, token_type.
 * The BPE engine (byte<->codepoint mapping, FNV hash tables, rank-based merge
 * loop) is shared across model families. Only the pretokenizer -- the
 * function that decides where to cut the input into initial chunks before
 * BPE merging -- differs, since each family ships its own pretokenizer
 * regex in tokenizer.json:
 *   - QWEN_PRETOK_DEFAULT: Qwen3.5/3.6 rules (contractions, L/N categories,
 *     whitespace handling). Also used as-is for plain GPT-2 models.
 *   - QWEN_PRETOK_TEKKEN: Mistral's Tekken pretokenizer regex (see
 *     pretok_next_tekken() below for the exact pattern it approximates).
 *
 * Selected at load time by qwen_tokenize_should_use() / qwen_tokenize_init()
 * based on model.config.is_qwen / is_gpt2 / is_tekken / from_safetensors.
 */

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "model.h"
#include "qwen_tokenize.h"

/* ---- GPT-2 byte <-> codepoint mapping ---- */
static int g_rev[512];   /* codepoint (<512) -> byte, or -1 */
static int g_fwd[256];   /* byte -> mapped codepoint */
static int g_maps_ready = 0;

static void build_maps(void) {
    int keep[256];
    memset(keep, 0, sizeof keep);
    for (int b = '!'; b <= '~'; b++) keep[b] = 1;
    for (int b = 0xA1; b <= 0xAC; b++) keep[b] = 1;
    for (int b = 0xAE; b <= 0xFF; b++) keep[b] = 1;
    for (int i = 0; i < 512; i++) g_rev[i] = -1;
    int n = 0;
    for (int b = 0; b < 256; b++) {
        int cp;
        if (keep[b]) cp = b;
        else { cp = 256 + n; n++; }
        if (cp < 512) g_rev[cp] = b;
    }
    for (int cp = 0; cp < 512; cp++) {
        if (g_rev[cp] >= 0) g_fwd[g_rev[cp]] = cp;
    }
    g_maps_ready = 1;
}

/* ---- Unicode classification for pretokenizer ---- */
typedef struct { uint32_t a, b; } urange;

static const urange UL[] = {
    {0x41,0x5A},{0x61,0x7A},{0xAA,0xAA},{0xB5,0xB5},{0xBA,0xBA},
    {0xC0,0xD6},{0xD8,0xF6},{0xF8,0x2FF},{0x370,0x5FF},{0x620,0x64A},
    {0x671,0x6D3},{0x710,0x74F},{0x780,0x7B1},{0x900,0x963},{0x971,0x9FF},
    {0xA00,0xDFF},{0xE01,0xE4F},{0xE81,0xEDF},{0xF00,0xFFF},{0x10A0,0x13FF},
    {0x1E00,0x1FFF},{0x2C00,0x2FEF},{0x3040,0x30FF},{0x3105,0x318E},
    {0x31A0,0x31BF},{0x3400,0x4DBF},{0x4E00,0x9FFF},{0xA000,0xA48F},
    {0xAC00,0xD7A3},{0xF900,0xFAFF},{0xFB00,0xFB4F},{0xFE70,0xFEFC},
    {0xFF21,0xFF3A},{0xFF41,0xFF5A},{0xFF66,0xFFDC},{0x20000,0x2FA1F}
};
static const urange UN[] = {
    {0x30,0x39},{0x660,0x669},{0x6F0,0x6F9},{0x966,0x96F},
    {0x9E6,0x9EF},{0xA66,0xA6F},{0xAE6,0xAEF},{0xB66,0xB6F},
    {0xBE6,0xBEF},{0xC66,0xC6F},{0xCE6,0xCEF},{0xD66,0xD6F},
    {0xE50,0xE59},{0xED0,0xED9},{0xF20,0xF29},{0xFF10,0xFF19}
};

static int in_ranges(uint32_t cp, const urange *r, int n) {
    for (int i = 0; i < n; i++) if (cp >= r[i].a && cp <= r[i].b) return 1;
    return 0;
}
static int is_L(uint32_t cp) { return in_ranges(cp, UL, (int)(sizeof UL/sizeof*UL)); }
static int is_N(uint32_t cp) { return in_ranges(cp, UN, (int)(sizeof UN/sizeof*UN)); }

/* Unicode Mark (Mn/Mc/Me) - combining characters, accents */
static const urange UM[] = {
    {0x0300,0x036F},{0x1AB0,0x1AFF},{0x1DC0,0x1DFF},
    {0x20D0,0x20FF},{0x2DE0,0x2DFF},{0xA66F,0xA66F},
    {0xA670,0xA672},{0xA674,0xA67D},{0xA69E,0xA69F},
    {0xA6F0,0xA6F1},{0xFB1E,0xFB1E},{0xFE00,0xFE0F},
    {0xFE20,0xFE2F},{0xFE33,0xFE34},{0xFE4D,0xFE4F},
    {0xFF9E,0xFF9F},{0x101FD,0x101FD},{0x102E0,0x102E0},
    {0x1DC00,0x1DC9F},{0x1DF00,0x1DFFF}
};
static int is_M(uint32_t cp) { return in_ranges(cp, UM, (int)(sizeof UM/sizeof*UM)); }

/* Unicode Punctuation (Pc/Pd/Ps/Pe/Pi/Pf/Po) */
static const urange UP[] = {
    {0x0020,0x0020},{0x0021,0x002F},{0x003A,0x0040},
    {0x005B,0x0060},{0x007B,0x007E},{0x0085,0x0085},
    {0x2000,0x200F},{0x2010,0x2027},{0x2030,0x205E},
    {0x3001,0x3003},{0x3008,0x3020},{0xFE30,0xFE52},
    {0xFE54, 0xFE66},{0xFF01,0xFF0F},{0xFF1A,0xFF20},
    {0xFF3B,0xFF40},{0xFF5B,0xFF65}
};
static int is_P(uint32_t cp) { return in_ranges(cp, UP, (int)(sizeof UP/sizeof*UP)); }

/* Unicode Symbol (Sm/Sc/Sk/So) */
static const urange USYM[] = {
    {0x0024,0x0024},{0x00A2,0x00A5},{0x20A0,0x20CF},
    {0x2100,0x214F},{0x2190,0x21FF},{0x2200,0x22FF},
    {0x2300,0x23FF},{0x2400,0x243F},{0x2500,0x257F},
    {0x2580,0x259F},{0x25A0,0x25FF},{0x2600,0x26FF},
    {0x2700,0x27BF},{0x27C0,0x27EF},{0x27F0,0x27FF},
    {0x2900,0x297F},{0x2980,0x29FF},{0x2A00,0x2AFF},
    {0x2E80,0x2EFF},{0x3000,0x3000},{0x3010,0x301F},
    {0x3030,0x303F},{0x3200,0x32FF},{0x3300,0x33FF}
};
static int is_S(uint32_t cp) { return in_ranges(cp, USYM, (int)(sizeof USYM/sizeof*USYM)); }

static int is_WS(uint32_t cp) {
    return cp==' '||cp=='\t'||cp=='\n'||cp=='\r'||cp==0x0B||cp==0x0C||cp==0xA0||
           (cp>=0x2000&&cp<=0x200A)||cp==0x2028||cp==0x2029||cp==0x202F||cp==0x205F||cp==0x3000;
}

/* ---- UTF-8 decoder ---- */
static int utf8_next(const char *s, int len, int *cp) {
    unsigned char c = (unsigned char)s[0];
    if (c < 0x80) { *cp = c; return 1; }
    if ((c >> 5) == 0x6 && len >= 2) { *cp = ((c&0x1F)<<6)|((unsigned char)s[1]&0x3F); return 2; }
    if ((c >> 4) == 0xE && len >= 3) { *cp = ((c&0x0F)<<12)|(((unsigned char)s[1]&0x3F)<<6)|((unsigned char)s[2]&0x3F); return 3; }
    if ((c >> 3) == 0x1E && len >= 4) { *cp = ((c&0x07)<<18)|(((unsigned char)s[1]&0x3F)<<12)|(((unsigned char)s[2]&0x3F)<<6)|((unsigned char)s[3]&0x3F); return 4; }
    *cp = c; return 1;
}

/* ---- Hash functions ---- */
static uint32_t fnv(const char *s, int n, uint32_t seed) {
    uint32_t h = 2166136261u ^ seed;
    for (int i = 0; i < n; i++) { h ^= (uint8_t)s[i]; h *= 16777619u; }
    return h;
}

/* ---- Qwen tokenizer state ---- */
enum { QWEN_TOKHASH_BITS = 19, QWEN_MRGHASH_BITS = 20 };

/* qwen_merge_t and qwen_enc_t typedefs are in qwen_tokenize.h */

static int tok_lookup(const char **vocab, int *vocab_len, int *tok_tab, int vs,
                      const char *s, int n) {
    (void)vs;
    uint32_t m = (1u << QWEN_TOKHASH_BITS) - 1;
    uint32_t h = fnv(s, n, 0) & m;
    for (;;) {
        int id = tok_tab[h];
        if (id < 0) return -1;
        if (vocab_len[id] == n && memcmp(vocab[id], s, n) == 0) return id;
        h = (h + 1) & m;
    }
}

static int merge_rank(const qwen_merge_t *merges, int *mrg_tab,
                      const char *l, int ll, const char *r, int rl) {
    uint32_t m = (1u << QWEN_MRGHASH_BITS) - 1;
    uint32_t h = (fnv(l, ll, 0) * 31u + fnv(r, rl, 7)) & m;
    for (;;) {
        int idx = mrg_tab[h];
        if (idx < 0) return -1;
        const qwen_merge_t *mg = &merges[idx];
        if (mg->ll == ll && mg->rl == rl &&
            memcmp(mg->lp, l, ll) == 0 && memcmp(mg->rp, r, rl) == 0)
            return idx;
        h = (h + 1) & m;
    }
}

/* ---- Pretokenizer ---- */
static int pretok_next_common(const char *s, int n, int glm4_digits);

/* Hieronymus-2.4M pretokenizer (mirrors hieronymus.py::_pretokenize). The text
 * is pure printable ASCII after the _clean() step, so this is byte-oriented:
 *   1. " " + lowercase ascii letter  -> " " + the full ascii-alpha run
 *   2. ' + ascii letter            -> ' + the full ascii-alpha run
 *   3. ascii letter (any case)       -> the full ascii-alpha run
 *   4. anything else                 -> a single byte */
static int g_hiero_space_any;
static int pretok_next_hiero(const char *s, int n) {
    if (n <= 0) return 0;
    unsigned char c = (unsigned char)s[0];
#define HASC_ISALPHA(b) (((b) >= 'a' && (b) <= 'z') || ((b) >= 'A' && (b) <= 'Z'))
    if (c == ' ' && n >= 2 && ((s[1] >= 'a' && s[1] <= 'z') || (g_hiero_space_any && HASC_ISALPHA((unsigned char)s[1])))) {
        int j = 2;
        while (j < n && HASC_ISALPHA((unsigned char)s[j])) j++;
        return j;
    }
    if (c == '\'' && n >= 2 && HASC_ISALPHA((unsigned char)s[1])) {
        int j = 2;
        while (j < n && HASC_ISALPHA((unsigned char)s[j])) j++;
        return j;
    }
    if (HASC_ISALPHA(c)) {
        int j = 1;
        while (j < n && HASC_ISALPHA((unsigned char)s[j])) j++;
        return j;
    }
    return 1;
}
#undef HASC_ISALPHA

static int pretok_next(const char *s, int n) {
    return pretok_next_common(s, n, 0);
}

/* GLM-4 / GLM-5.3-Flash pretokenizer.
 * Identical to the Qwen/GPT-2 DEFAULT pattern except the digit rule is
 * \p{N}{1,3} rather than a single \p{N}: runs of up to three digits group into
 * one pretoken ("000" -> one token, "1234" -> "123" + "4").
 * Reference: llama.cpp LLAMA_VOCAB_PRE_TYPE_GLM4 (llama-vocab.cpp). */
static int pretok_next_glm4(const char *s, int n) {
    return pretok_next_common(s, n, 1);
}

/* Spark-X2.5 pretokenizer.
 * Reference: llama.cpp LLAMA_VOCAB_PRE_TYPE_SPARK2_5 (llama-vocab.cpp:337).
 * Four patterns:
 *   1. \p{N}{1,3}        - 1-3 digits grouped
 *   2. [CJK]+            - CJK ideograph runs
 *   3. Complex letter/punct/whitespace rule (similar to DEFAULT with CJK)
 *   4. \p{N}             - single digit fallback
 *
 * Implementation follows the regex order: digits first, then CJK, then
 * the complex ASCII/letter rule, then single digit. */
static int pretok_next_spark25_ex(const char *s, int n, int contractions) {
    int cp, adv;
    if (n <= 0) return 0;
    adv = utf8_next(s, n, &cp);

    /* Pattern 1: \p{N}{1,3} - up to 3 digits grouped */
    if (is_N(cp)) {
        int j = adv, cnt = 1;
        while (j < n && cnt < 3) {
            int c3, a3 = utf8_next(s + j, n - j, &c3);
            if (!is_N(c3)) break;
            j += a3; cnt++;
        }
        return j;
    }

    /* Pattern 2: CJK ideograph runs [!-~]+ (simplified: CJK unified + Japanese) */
    /* Unicode ranges: 4E00-9FFF (CJK Unified), 3040-309F (Hiragana),
       30A0-30FF (Katakana), 31F0-31FF (Katakana Phonetic),
       3400-4DBF (CJK Ext A), AC00-D7AF (Hangul Syllables) */
    if ((cp >= 0x4E00 && cp <= 0x9FFF) || (cp >= 0x3040 && cp <= 0x30FF) ||
        (cp >= 0x31F0 && cp <= 0x31FF) || (cp >= 0x3400 && cp <= 0x4DBF) ||
        (cp >= 0xAC00 && cp <= 0xD7AF) || (cp >= 0x20000 && cp <= 0x2A6DF)) {
        int j = adv;
        while (j < n) {
            int c3, a3 = utf8_next(s + j, n - j, &c3);
            if (!((c3 >= 0x4E00 && c3 <= 0x9FFF) || (c3 >= 0x3040 && c3 <= 0x30FF) ||
                  (c3 >= 0x31F0 && c3 <= 0x31FF) || (c3 >= 0x3400 && c3 <= 0x4DBF) ||
                  (c3 >= 0xAC00 && c3 <= 0xD7AF) || (c3 >= 0x20000 && c3 <= 0x2A6DF)))
                break;
            j += a3;
        }
        return j;
    }

    /* Pattern 3: complex letter/punct/whitespace rule.
     * [!-~][A-Za-z]+ - ASCII punct followed by ASCII letters
     * [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ - optional non-letter/punct/symbol prefix + letters
     * ?[\p{P}\p{S}]+ - optional space + punct/symbol run
     * [\r\n] - newline
     * \s+(?!\S) - whitespace followed by more whitespace
     * \s+ - whitespace run
     *
     * Simplified: follow the DEFAULT path with CJK awareness. */

    /* Contractions (case-insensitive). Spark-X2.5 only; DeepSeek V3's regex
     * has no contraction alternative. */
    if (contractions && s[0] == '\'' && n >= 2) {
        char c1 = s[1] | 32, c2 = (n >= 3) ? (s[2] | 32) : 0;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'll')) return 3;
    }

    /* ASCII punct [!-~] followed by ASCII letters [A-Za-z]+ */
    if (cp >= 0x21 && cp <= 0x7E && !is_WS(cp) && !is_L(cp) && !is_N(cp)) {
        if (adv < n) {
            int c2; utf8_next(s + adv, n - adv, &c2);
            if ((c2 >= 'A' && c2 <= 'Z') || (c2 >= 'a' && c2 <= 'z')) {
                int j = adv;
                while (j < n) {
                    int c3; utf8_next(s + j, n - j, &c3);
                    if (!((c3 >= 'A' && c3 <= 'Z') || (c3 >= 'a' && c3 <= 'z'))) break;
                    j += 1;
                }
                if (j > adv) return j;
            }
        }
    }

    /* Optional prefix + letters [\p{L}\p{M}]+
     * Regex: [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+
     * Note: \p{P} in Unicode does NOT include space (space is \p{Z}).
     * Our is_P() incorrectly includes 0x20 in the P range, so we
     * explicitly allow space as a valid prefix character. */
    {
        int j = 0, c0 = cp, a0 = adv;
        int is_bad_prefix = (c0 == '\r' || c0 == '\n' || is_L(c0) || is_N(c0) ||
                             (is_P(c0) && c0 != ' ') || is_S(c0));
        if (!is_bad_prefix) {
            if (a0 < n) {
                int c2, a2 = utf8_next(s + a0, n - a0, &c2);
                if (is_L(c2) || is_M(c2)) {
                    j = a0 + a2;
                    while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3); if (!is_L(c3) && !is_M(c3)) break; j += a3; }
                    return j;
                }
            }
        } else if (is_L(c0) || is_M(c0)) {
            j = a0;
            while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3); if (!is_L(c3) && !is_M(c3)) break; j += a3; }
            return j;
        }
    }

    /* Optional space + punct/symbol run */
    {
        int j = 0;
        if (cp == ' ' && adv < n) {
            int c2; utf8_next(s + adv, n - adv, &c2);
            if (!is_WS(c2) && !is_L(c2) && !is_N(c2)) j = adv;
        }
        if (j > 0 || (!is_WS(cp) && !is_L(cp) && !is_N(cp))) {
            int k = j;
            while (k < n) {
                int c3, a3 = utf8_next(s + k, n - k, &c3);
                if (is_WS(c3) || is_L(c3) || is_N(c3)) break;
                k += a3;
            }
            if (k > j || j > 0) {
                while (k < n && (s[k] == '\r' || s[k] == '\n')) k++;
                if (k > 0) return k;
            }
        }
    }

    /* Newline */
    if (cp == '\r' || cp == '\n') return adv;

    /* Whitespace.
     * Replicates the Spark2.5 regex behavior:
     *   \s+(?!\S) - whitespace followed by more whitespace or end
     *   \s+        - whitespace run
     * Due to regex backtracking in std::regex, \s+(?!\S) at a position
     * like " \nend" will match only " " (1 space) because backtracking
     * finds that \s+ matching " \n" fails the (?!\S) lookahead ('e' is \S),
     * so it shrinks to " " and checks (?!\S) against '\n' (whitespace) -> success.
     * For " \n\nhello", \s+ matches " \n", (?!\S) sees '\n' (whitespace) -> success.
     *
     * For pure space runs followed by a letter, split off the last space
     * so it can serve as prefix for [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+.
     * For runs followed by digits/punct/symbols, return the full run. */
    {
        int j = 0, first_nl = -1;
        while (j < n) {
            int c3, a3 = utf8_next(s + j, n - j, &c3);
            if (!is_WS(c3)) break;
            if (first_nl < 0 && (c3 == '\r' || c3 == '\n')) first_nl = j + a3;
            j += a3;
        }
        if (first_nl > 0) {
            /* There's a newline in the run. first_nl points just past the \r or \n.
             * Check if followed by \n (i.e., \r\n sequence) and skip it too. */
            int nl_end = first_nl;
            if (s[nl_end - 1] == '\r' && nl_end < j && s[nl_end] == '\n') {
                nl_end++; /* skip \n after \r */
            }
            /* Now nl_end points just past the \r\n (or \n) boundary.
             * If there's MORE whitespace after the newline (i.e., nl_end < j and
             * s[nl_end] is whitespace), include the newline in this pretoken
             * (like \s+(?!\S) matching " \n" when followed by another \n).
             * If the newline is at the end of the ws run (nl_end >= j), or if
             * followed by non-whitespace, return only the part before the newline,
             * leaving it for the [\r\n] pattern to match separately. */
            if (nl_end < j && is_WS((uint8_t)s[nl_end])) {
                return nl_end; /* more whitespace after \n, include it */
            } else {
                /* newline at end of run or followed by non-ws.
                 * Return only the part before the \r\n. */
                return first_nl - 1;
            }
        }
        /* Pure whitespace run (no newline).
         * If followed by a letter, mark, punct, or symbol, split off the last space.
         * The letter/mark case: last space serves as prefix for
         *   [^\r\n\p{L}\p{P}\p{S}]?[\p{L}\p{M}]+ pattern.
         * The punct/symbol case: last space serves as prefix for ?[\p{P}\p{S}]+ pattern.
         * Digits and CJK create their own segment boundaries (patterns 1/2),
         * so no split needed -- return the full run. */
        if (j < n && j > adv) {
            int c_next; utf8_next(s + j, n - j, &c_next);
            if (is_L(c_next) || is_M(c_next) || is_P(c_next) || is_S(c_next)) {
                return (j - 1 == 0) ? adv : j - 1;
            }
        }
        return j;
    }

    return adv; /* fallback: single codepoint */
}

/* Spark-X2.5 (contractions enabled) and DeepSeek V3 (`deepseek-v3`, which
 * uses the same patterns minus the contraction alternative). */
static int pretok_next_spark25(const char *s, int n) {
    return pretok_next_spark25_ex(s, n, 1);
}
static int pretok_next_deepseek3(const char *s, int n) {
    return pretok_next_spark25_ex(s, n, 0);
}

/* GPT-2 pretokenizer (tokenizer.ggml.pre == "gpt-2" and "granite-docling"
 * -- IBM Granite 4.x uses the identical pattern, per llama.cpp's
 * LLAMA_VOCAB_PRE_TYPE_GRANITE_DOCLING):
 *   's|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)
 *
 * vs QWEN_PRETOK_DEFAULT: contractions are case-sensitive, digit RUNS are
 * one pretoken, an optional single space attaches to the start of a
 * letter/digit/punct run, and whitespace that cannot attach (mid-text
 * newline, extra space) is emitted one character at a time -- except a
 * whitespace run that reaches the end of the string, which is one pretoken
 * (\s+(?!\S)). Verified against llama.cpp's byte-exact tokenization. */
static int pretok_next_gpt2(const char *s, int n) {
    int cp, adv;
    /* 1: contractions (case-sensitive) */
    if (s[0] == '\'') {
        if (n >= 3 && ((s[1] == 'r' && s[2] == 'e') || (s[1] == 'v' && s[2] == 'e') ||
                       (s[1] == 'l' && s[2] == 'l'))) return 3;
        if (n >= 2 && (s[1] == 's' || s[1] == 't' || s[1] == 'm' || s[1] == 'd')) return 2;
    }
    adv = utf8_next(s, n, &cp);
    /* 2/3/4: optional leading space + (letters | digits | punct run) */
    if (cp == ' ' && adv < n) {
        int c2, a2 = utf8_next(s + adv, n - adv, &c2);
        if (is_L(c2)) {
            int j = adv + a2;
            while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3); if (!is_L(c3)) break; j += a3; }
            return j;
        }
        if (is_N(c2)) {
            int j = adv + a2;
            while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3); if (!is_N(c3)) break; j += a3; }
            return j;
        }
        if (!is_WS(c2)) {
            int j = adv + a2;
            while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3);
                             if (is_WS(c3) || is_L(c3) || is_N(c3)) break; j += a3; }
            return j;
        }
        /* space followed by whitespace: \s+(?!\S) only when the run is
         * trailing; otherwise a lone space (the next token re-examines the
         * remaining run) */
        {
            int j = 0;
            while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3); if (!is_WS(c3)) break; j += a3; }
            if (j == n) return j;
        }
        return adv;
    }
    if (is_L(cp)) {
        int j = adv;
        while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3); if (!is_L(c3)) break; j += a3; }
        return j;
    }
    if (is_N(cp)) {
        int j = adv;
        while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3); if (!is_N(c3)) break; j += a3; }
        return j;
    }
    if (is_WS(cp)) {
        int j = 0;
        while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3); if (!is_WS(c3)) break; j += a3; }
        if (j == n) return j;   /* trailing run: \s+(?!\S) */
        return adv;             /* mid-text whitespace: single char */
    }
    /* punct run (no leading space) */
    {
        int j = adv;
        while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3);
                         if (is_WS(c3) || is_L(c3) || is_N(c3)) break; j += a3; }
        return j;
    }
}

/* ---- Kimi K2 pretokenizer ----
 *
 * Based on the regex from tokenization_kimi.py (Kimi K2):
 *   [\p{Han}]+
 * | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*
 *               [\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+
 *               (?i:'s|'t|'re|'ve|'m|'ll|'d)?
 * | [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]+
 *               [\p{Ll}\p{Lm}\p{Lo}\p{M}&&[^\p{Han}]]*
 *               (?i:'s|'t|'re|'ve|'m|'ll|'d)?
 * | \p{N}{1,3}
 * |  ?[^\s\p{L}\p{N}]+[\r\n]*
 * | \s*[\r\n]+
 * | \s+(?!\S)
 * | \s+
 *
 * Helper: is the codepoint a Han (CJK) ideograph? */
static int is_han(uint32_t cp) {
    /* CJK Unified Ideographs + extensions */
    if (cp >= 0x4E00 && cp <= 0x9FFF) return 1;
    if (cp >= 0x3400 && cp <= 0x4DBF) return 1;  /* Ext-A */
    if (cp >= 0x20000 && cp <= 0x2A6DF) return 1; /* Ext-B */
    if (cp >= 0x2A700 && cp <= 0x2B73F) return 1; /* Ext-C */
    if (cp >= 0x2B740 && cp <= 0x2B81F) return 1; /* Ext-D */
    if (cp >= 0x2B820 && cp <= 0x2CEAF) return 1; /* Ext-E */
    if (cp >= 0xF900 && cp <= 0xFAFF) return 1;   /* Compatibility */
    if (cp >= 0x2F800 && cp <= 0x2FA1F) return 1;  /* Ext-G */
    return 0;
}

/* Is this codepoint Lu|Lt|Lm|Lo|M (upper-like), excluding Han? */
/* Kimi K2 pretokenizer: upper-like = Lu (uppercase) or shared (Lo/Lm/M).
 * lower-like = Ll (lowercase) or shared (Lo/Lm/M).
 * For camelCase splitting, we need Lu vs Ll distinction.
 * For non-Latin scripts (Lo) and combining marks (M), both apply. */
static int is_Lu(uint32_t cp) {
    /* Main uppercase ranges: Latin, Greek, Cyrillic, Georgian, Armenian, Fullwidth */
    if (cp >= 0x0041 && cp <= 0x005A) return 1;
    if (cp >= 0x00C0 && cp <= 0x00D6) return 1;
    if (cp >= 0x00D8 && cp <= 0x00DE) return 1;
    if (cp >= 0x0100 && cp <= 0x0136) return 1; /* Latin Extended-A/B upper (broad) */
    if (cp >= 0x0139 && cp <= 0x0147) return 1;
    if (cp >= 0x014A && cp <= 0x0178) return 1;
    if (cp >= 0x0179 && cp <= 0x0179) return 1;
    if (cp >= 0x017B && cp <= 0x017D) return 1;
    if (cp >= 0x0181 && cp <= 0x0182) return 1;
    if (cp >= 0x0184 && cp <= 0x0186) return 1;
    if (cp >= 0x0187 && cp <= 0x0189) return 1;
    if (cp >= 0x018B && cp <= 0x018B) return 1;
    if (cp >= 0x018E && cp <= 0x018F) return 1;
    if (cp >= 0x0391 && cp <= 0x03A1) return 1; /* Greek upper */
    if (cp >= 0x03A3 && cp <= 0x03AB) return 1;
    if (cp >= 0x03CF && cp <= 0x03CF) return 1;
    if (cp >= 0x03D0 && cp <= 0x03D7) return 1;
    if (cp >= 0x03DA && cp <= 0x03F4) return 1;
    if (cp >= 0x03F7 && cp <= 0x03FB) return 1;
    if (cp >= 0x03FD && cp <= 0x03FF) return 1;
    if (cp >= 0x0410 && cp <= 0x042F) return 1; /* Cyrillic upper */
    if (cp >= 0x048A && cp <= 0x0527) return 1; /* Cyrillic extended upper */
    if (cp >= 0x0531 && cp <= 0x0556) return 1; /* Armenian */
    if (cp >= 0x10A0 && cp <= 0x10C5) return 1; /* Georgian upper */
    if (cp >= 0x10C7 && cp <= 0x10C7) return 1;
    if (cp >= 0x10CD && cp <= 0x10CD) return 1;
    if (cp >= 0x13A0 && cp <= 0x13F5) return 1; /* Ethiopic */
    if (cp >= 0xFF21 && cp <= 0xFF3A) return 1; /* Fullwidth A-Z */
    return 0;
}
static int is_Ll(uint32_t cp) {
    /* Main lowercase ranges: Latin, Greek, Cyrillic, Georgian, Fullwidth */
    if (cp >= 0x0061 && cp <= 0x007A) return 1;
    if (cp >= 0x00B5 && cp <= 0x00B5) return 1;
    if (cp >= 0x00DF && cp <= 0x00F6) return 1;
    if (cp >= 0x00F8 && cp <= 0x00FF) return 1;
    if (cp >= 0x0130 && cp <= 0x0133) return 1; /* Latin Extended lower (broad) */
    if (cp >= 0x0135 && cp <= 0x0149) return 1;
    if (cp >= 0x014B && cp <= 0x0172) return 1;
    if (cp >= 0x0174 && cp <= 0x0176) return 1;
    if (cp >= 0x0178 && cp <= 0x017E) return 1;
    if (cp >= 0x017F && cp <= 0x0180) return 1;
    if (cp >= 0x0183 && cp <= 0x0183) return 1;
    if (cp >= 0x0185 && cp <= 0x0185) return 1;
    if (cp >= 0x0188 && cp <= 0x0188) return 1;
    if (cp >= 0x018C && cp <= 0x018D) return 1;
    if (cp >= 0x018F && cp <= 0x018F) return 1;
    if (cp >= 0x0192 && cp <= 0x0192) return 1;
    if (cp >= 0x03B1 && cp <= 0x03C9) return 1; /* Greek lower */
    if (cp >= 0x03D1 && cp <= 0x03D1) return 1;
    if (cp >= 0x03D5 && cp <= 0x03D7) return 1;
    if (cp >= 0x03F0 && cp <= 0x03F1) return 1;
    if (cp >= 0x03F5 && cp <= 0x03F6) return 1;
    if (cp >= 0x0430 && cp <= 0x044F) return 1; /* Cyrillic lower */
    if (cp >= 0x0450 && cp <= 0x045F) return 1; /* Cyrillic extended lower */
    if (cp >= 0x0461 && cp <= 0x04C1) return 1;
    if (cp >= 0x04CF && cp <= 0x04F5) return 1;
    if (cp >= 0x04F8 && cp <= 0x04F9) return 1;
    if (cp >= 0x0561 && cp <= 0x0587) return 1; /* Armenian lower */
    if (cp >= 0x10D0 && cp <= 0x10F5) return 1; /* Georgian lower */
    if (cp == 0x10F7) return 1;
    if (cp >= 0x10FD && cp <= 0x10FF) return 1;
    if (cp >= 0xFF41 && cp <= 0xFF5A) return 1; /* Fullwidth a-z */
    return 0;
}
/* Is this codepoint "upper-like" for the Kimi K2 regex?
 * Upper-like = Lu (uppercase) OR shared (Lo/Lm/M, non-Han).
 * These can start EITHER pattern 2 or pattern 3. */
static int is_kimi_upper_like(uint32_t cp) {
    if (is_han(cp)) return 0;
    if (is_Lu(cp)) return 1;
    /* Shared: Lo, Lm, M (non-Han, non-Lu, non-Ll letters and marks) */
    if (is_L(cp) || is_M(cp)) return 1;
    return 0;
}
/* Is this codepoint "lower-like" for the Kimi K2 regex?
 * Lower-like = Ll (lowercase) OR shared (Lo/Lm/M, non-Han). */
static int is_kimi_lower_like(uint32_t cp) {
    if (is_han(cp)) return 0;
    if (is_Ll(cp)) return 1;
    /* Shared: Lo, Lm, M (non-Han, non-Lu, non-Ll letters and marks) */
    if (is_L(cp) || is_M(cp)) return 1;
    return 0;
}

/* Check for English contractions: 's, 't, 're, 've, 'm, 'll, 'd (case-insensitive) */
static int kimi_contraction(const char *s, int n) {
    if (n >= 3 && s[0] == '\'') {
        char c1 = s[1] | 0x20;
        if (n >= 4 && ((s[1] == 'r' && s[2] == 'e') ||
                       (s[1] == 'v' && s[2] == 'e') ||
                       (s[1] == 'l' && s[2] == 'l'))) return 3;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    }
    return 0;
}

static int pretok_next_kimi_k2(const char *s, int n) {
    if (n <= 0) return 0;

    int cp, adv = utf8_next(s, n, &cp);

    /* Pattern 1: [\p{Han}]+ - Chinese characters */
    if (is_han(cp)) {
        int j = adv;
        while (j < n) {
            int c2, a2 = utf8_next(s + j, n - j, &c2);
            if (!is_han(c2)) break;
            j += a2;
        }
        return j;
    }

    /* Pattern 2 & 3: letter words with optional contractions.
     * Pattern 2: [prefix]? [UPPER-LIKE]* [LOWER-LIKE]+ [contraction]?
     * Pattern 3: [prefix]? [UPPER-LIKE]+ [LOWER-LIKE]* [contraction]?
     * prefix = [^\r\n\p{L}\p{N}]?
     * UPPER-LIKE = Lu|Lt|Lm|Lo|M minus Han
     * LOWER-LIKE = Ll|Lm|Lo|M minus Han
     * Both share Lm|Lo|M (non-case letters + marks). The distinction is
     * Lu (uppercase) vs Ll (lowercase). */
    {
        /* Determine the start offset (0 = direct letter, >0 = after prefix char) */
        int letter_start = -1;

        if (is_kimi_upper_like(cp) || is_kimi_lower_like(cp)) {
            /* Current char is a letter (upper-like or lower-like) */
            letter_start = 0;
        } else if (!is_L(cp) && !is_N(cp) && cp != '\r' && cp != '\n' && cp != 0) {
            /* Possible prefix char: check if next char is a letter */
            if (adv < n) {
                int c2, a2 = utf8_next(s + adv, n - adv, &c2);
                if (is_kimi_upper_like(c2) || is_kimi_lower_like(c2)) {
                    letter_start = adv + a2;
                }
            }
        }

        if (letter_start >= 0) {
            /* Consume upper-like chars, then lower-like chars.
             * We need at least one upper-like OR one lower-like to match.
             * Pattern 3: UPPER+LOWER*  (need at least 1 upper)
             * Pattern 2: UPPER*LOWER+  (need at least 1 lower)
             * We greedily consume both, then check which pattern matched. */
            int j = (letter_start == 0) ? adv : letter_start;
            int has_upper = 0, has_lower = 0;

            /* First pass: consume all upper-like chars */
            while (j < n) {
                int c2, a2 = utf8_next(s + j, n - j, &c2);
                if (is_kimi_upper_like(c2)) {
                    has_upper = 1;
                    j += a2;
                } else if (is_kimi_lower_like(c2)) {
                    break; /* switch to lower phase */
                } else {
                    break;
                }
            }
            /* Second pass: consume all lower-like chars */
            while (j < n) {
                int c2, a2 = utf8_next(s + j, n - j, &c2);
                if (is_kimi_lower_like(c2)) {
                    has_lower = 1;
                    j += a2;
                } else {
                    break;
                }
            }

            /* Valid match: need upper-like OR lower-like (pattern 2 or 3) */
            if (has_upper || has_lower) {
                /* Check for trailing contraction */
                int cl = kimi_contraction(s + j, n - j);
                if (cl > 0) j += cl;
                return j;
            }
        }
    }

    /* Pattern 4: \p{N}{1,3} - 1-3 digit numbers */
    if (is_N(cp)) {
        int j = adv;
        int count = 1;
        while (j < n) {
            int c2, a2 = utf8_next(s + j, n - j, &c2);
            if (!is_N(c2)) break;
            j += a2;
            count++;
            if (count >= 3) {
                /* Emit this chunk of 3, then restart */
                return j;
            }
        }
        return j;
    }

    /* Pattern 5:  ?[^\s\p{L}\p{N}]+[\r\n]* - optional space + non-word chars + optional newlines */
    {
        int j = 0;
        int cp_check = cp;
        if (cp == ' ') {
            j = adv;
            if (j < n) {
                int c2;
                utf8_next(s + j, n - j, &c2);
                cp_check = c2;
            }
        }
        /* Check if cp_check (or next char after space) is non-whitespace, non-letter, non-number */
        if (cp_check && !is_WS(cp_check) && !is_L(cp_check) && !is_N(cp_check)) {
            int pj = j;
            while (pj < n) {
                int c2, a2 = utf8_next(s + pj, n - pj, &c2);
                if (is_WS(c2) || is_L(c2) || is_N(c2)) break;
                pj += a2;
            }
            /* Match optional [\r\n]* */
            while (pj < n) {
                int c2, a2 = utf8_next(s + pj, n - pj, &c2);
                if (c2 != '\r' && c2 != '\n') break;
                pj += a2;
            }
            return pj;
        }
    }

    /* Count whitespace characters for patterns 6-8 */
    int num_ws = 0;
    int last_rn = 0;
    {
        int j = 0;
        while (j < n) {
            int c2, a2 = utf8_next(s + j, n - j, &c2);
            if (!is_WS(c2)) break;
            if (c2 == '\r' || c2 == '\n') last_rn = j + a2;
            j += a2;
            num_ws++;
        }
    }

    /* Pattern 6: \s*[\r\n]+ - whitespace containing newlines */
    if (last_rn > 0) {
        /* Find end of the whitespace+newline run */
        int j = last_rn;
        while (j < n) {
            int c2, a2 = utf8_next(s + j, n - j, &c2);
            if (!is_WS(c2)) break;
            if (c2 != '\r' && c2 != '\n') break;
            j += a2;
        }
        return j;
    }

    /* Pattern 7: \s+(?!\S) - trailing whitespace (only if not at end, then pattern 8) */
    if (num_ws > 1) {
        int j = 0;
        while (j < n) { int c2, a2 = utf8_next(s + j, n - j, &c2); if (!is_WS(c2)) break; j += a2; }
        if (j >= n) return j; /* truly trailing */
        /* Not trailing - fall through to pattern 8 */
    }

    /* Pattern 8: \s+ - general whitespace */
    if (is_WS(cp)) {
        int j = adv;
        while (j < n) {
            int c2, a2 = utf8_next(s + j, n - j, &c2);
            if (!is_WS(c2)) break;
            j += a2;
        }
        return j;
    }

    /* Fallback: single codepoint */
    return adv;
}

static int pretok_next_common(const char *s, int n, int glm4_digits) {
    int cp, adv;

    /* 1: contractions (case-insensitive) */
    if (s[0] == '\'' && n >= 2) {
        char c1 = s[1] | 32, c2 = (n >= 3) ? (s[2] | 32) : 0;
        if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) return 3;
    }

    adv = utf8_next(s, n, &cp);

    /* 2: optional non-[\r\n L N] prefix + letters */
    {
        int j = 0, c0 = cp, a0 = adv;
        if (c0 != '\r' && c0 != '\n' && !is_L(c0) && !is_N(c0)) {
            if (a0 < n) {
                int c2, a2 = utf8_next(s + a0, n - a0, &c2);
                if (is_L(c2)) {
                    j = a0 + a2;
                    while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3); if (!is_L(c3)) break; j += a3; }
                    return j;
                }
            }
        } else if (is_L(c0)) {
            j = a0;
            while (j < n) { int c3, a3 = utf8_next(s + j, n - j, &c3); if (!is_L(c3)) break; j += a3; }
            return j;
        }
    }

    /* 3: number.
     *   DEFAULT: a single digit.
     *   GLM4:    1-3 digits grouped (\p{N}{1,3}). */
    if (is_N(cp)) {
        if (!glm4_digits) return adv;
        {
            int j = adv, cnt = 1;
            while (j < n && cnt < 3) {
                int c3, a3 = utf8_next(s + j, n - j, &c3);
                if (!is_N(c3)) break;
                j += a3; cnt++;
            }
            return j;
        }
    }

    /* 4: optional space + punct run + newlines */
    {
        int j = 0;
        if (cp == ' ' && adv < n) {
            int c2;
            (void)utf8_next(s + adv, n - adv, &c2);
            if (!is_WS(c2) && !is_L(c2) && !is_N(c2)) j = adv;
        }
        if (j > 0 || (!is_WS(cp) && !is_L(cp) && !is_N(cp))) {
            int k = j;
            while (k < n) {
                int c3, a3 = utf8_next(s + k, n - k, &c3);
                if (is_WS(c3) || is_L(c3) || is_N(c3)) break;
                k += a3;
            }
            if (k > j || j > 0) {
                while (k < n && (s[k] == '\r' || s[k] == '\n')) k++;
                if (k > 0) return k;
            }
        }
    }

    /* 5/6/7: whitespace forms */
    if (is_WS(cp)) {
        int j = 0, last_nl = -1;
        while (j < n) {
            int c3, a3 = utf8_next(s + j, n - j, &c3);
            if (!is_WS(c3)) break;
            if (c3 == '\r' || c3 == '\n') last_nl = j + a3;
            j += a3;
        }
        if (last_nl > 0) return last_nl;
        if (j < n && j > adv) return (j - 1 == 0) ? adv : j - 1;
        return j;
    }

    return adv; /* fallback: single codepoint */
}

/* ---- Tekken pretokenizer (Mistral-Nemo-2407 and later) ----
 *
 * Approximates llama.cpp's LLAMA_VOCAB_PRE_TYPE_TEKKEN regex
 * (src/llama-vocab.cpp), which is itself an ASCII-only-lookahead
 * approximation of the original tokenizer.json pattern:
 *
 *   [^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+
 *   |[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*
 *   |\p{N}
 *   | ?[^\s\p{L}\p{N}]+[\r\n/]*
 *   |\s*[\r\n]+
 *   |\s+(?!\S)
 *   |\s+
 *
 * Differences from the QWEN_PRETOK_DEFAULT pattern above:
 *   - No contraction rule ('s/'t/'re/...) -- an apostrophe is just another
 *     "optional prefix" character and naturally attaches to a following
 *     letter run (e.g. "it's" -> "it" + "'s"), matching Tekken's regex
 *     (which has no contraction alternative at all).
 *   - The letter-run alternatives split on case: a run of "upper-like"
 *     codepoints (Lu/Lt/Lm/Lo/M) followed by a run of "lower-like"
 *     codepoints (Ll/Lm/Lo/M) is one pretoken; this is what makes
 *     "HelloWorld" split into "Hello"+"World" while "HELLO" and
 *     "HELLOworld" each stay whole. Letters with no case (CJK, Devanagari,
 *     Arabic, etc.) count as *both* upper-like and lower-like, so they
 *     behave the same as the QWEN_PRETOK_DEFAULT single-category letters.
 *   - The trailing run after a punctuation span also swallows '/', not
 *     just '\r'/'\n' (so "path/to/file" -> "path" + "/to" + "/file").
 *
 * Unicode classification here (is_upper/is_lower/is_mark) is a curated
 * approximation covering ASCII, Latin-1 Supplement, Latin Extended-A,
 * Greek and Cyrillic (the scripts where case actually matters for
 * Mistral's training data) plus the common combining-mark blocks, in the
 * same spirit as the is_L/is_N tables above. Any letter outside these
 * explicit upper/lower ranges (CJK, Hangul, Devanagari, Arabic, Hebrew,
 * Thai, etc., all already covered by is_L) is treated as caseless and
 * folds into both upper-like and lower-like, which is exactly the
 * behavior \p{Lo} gets in the original regex. */

static int is_tekken_upper(uint32_t cp) {
    if (cp >= 'A' && cp <= 'Z') return 1;
    if (cp >= 0xC0 && cp <= 0xD6) return 1;             /* Latin-1 uppercase */
    if (cp >= 0xD8 && cp <= 0xDE) return 1;
    if (cp >= 0x100 && cp <= 0x137 && (cp & 1) == 0) return 1; /* Latin Ext-A (approx) */
    if (cp >= 0x139 && cp <= 0x148 && (cp & 1) == 1) return 1;
    if (cp >= 0x14A && cp <= 0x177 && (cp & 1) == 0) return 1;
    if (cp == 0x178 || cp == 0x179 || cp == 0x17B || cp == 0x17D) return 1;
    if (cp == 0x386 || (cp >= 0x388 && cp <= 0x38F)) return 1; /* Greek accented caps */
    if (cp >= 0x391 && cp <= 0x3A1) return 1;            /* Greek Alpha..Rho */
    if (cp >= 0x3A3 && cp <= 0x3AB) return 1;            /* Greek Sigma..Omega/Iota/Upsilon diaeresis */
    if (cp >= 0x400 && cp <= 0x42F) return 1;            /* Cyrillic uppercase */
    return 0;
}

static int is_tekken_lower(uint32_t cp) {
    if (cp >= 'a' && cp <= 'z') return 1;
    if (cp >= 0xDF && cp <= 0xF6) return 1;              /* Latin-1 lowercase */
    if (cp >= 0xF8 && cp <= 0xFF) return 1;
    if (cp >= 0x100 && cp <= 0x137 && (cp & 1) == 1) return 1; /* Latin Ext-A (approx) */
    if (cp >= 0x139 && cp <= 0x148 && (cp & 1) == 0) return 1;
    if (cp >= 0x14A && cp <= 0x177 && (cp & 1) == 1) return 1;
    if (cp == 0x17A || cp == 0x17C || cp == 0x17E) return 1;
    if (cp >= 0x3AC && cp <= 0x3CE) return 1;            /* Greek lowercase (incl. accented/final sigma) */
    if (cp >= 0x430 && cp <= 0x45F) return 1;            /* Cyrillic lowercase */
    return 0;
}

static int is_tekken_mark(uint32_t cp) {
    if (cp >= 0x0300 && cp <= 0x036F) return 1;  /* combining diacritical marks */
    if (cp >= 0x0483 && cp <= 0x0489) return 1;  /* Cyrillic combining */
    if (cp >= 0x0591 && cp <= 0x05C7) return 1;  /* Hebrew points (approx) */
    if (cp >= 0x0610 && cp <= 0x061A) return 1;  /* Arabic marks */
    if (cp >= 0x064B && cp <= 0x065F) return 1;  /* Arabic diacritics */
    if (cp == 0x0670) return 1;
    if (cp >= 0x06D6 && cp <= 0x06ED) return 1;  /* Arabic marks (approx range) */
    if (cp >= 0x0900 && cp <= 0x0963) return 1;  /* Devanagari marks (approx range) */
    if (cp >= 0x1AB0 && cp <= 0x1AFF) return 1;
    if (cp >= 0x1DC0 && cp <= 0x1DFF) return 1;
    if (cp >= 0x20D0 && cp <= 0x20FF) return 1;
    if (cp >= 0xFE20 && cp <= 0xFE2F) return 1;
    return 0;
}

/* Lu|Lt|Lm|Lo|M : upper/titlecase, plus caseless letters and marks */
static int is_tekken_upper_like(uint32_t cp) {
    if (is_tekken_upper(cp) || is_tekken_mark(cp)) return 1;
    return is_L(cp) && !is_tekken_lower(cp); /* caseless letter */
}
/* Ll|Lm|Lo|M : lowercase, plus caseless letters and marks */
static int is_tekken_lower_like(uint32_t cp) {
    if (is_tekken_lower(cp) || is_tekken_mark(cp)) return 1;
    return is_L(cp) && !is_tekken_upper(cp); /* caseless letter */
}

/* tekken_words: optional non-[\r\n L N] prefix, then a case-aware letter
 * run -- upper-like* followed by lower-like+ (alt1), or upper-like+
 * optionally followed by lower-like* (alt2). Returns the byte length of
 * the match, or 0 if no word match starts at s. Shared by Tekken and
 * GPT-4o (llama-vocab.cpp: tekken_words / o200k_words). */
static int pretok_tekken_word(const char *s, int n) {
    int cp, adv;
    adv = utf8_next(s, n, &cp);

    int start = -1; /* byte offset where the letter run itself begins; the
                     * overall match always starts at offset 0 (either the
                     * prefix char at 0, or the letter itself at 0). */
    if (cp != '\r' && cp != '\n' && !is_L(cp) && !is_N(cp)) {
        /* cp is a candidate optional-prefix character; only consume it
         * if a letter actually follows (the regex prefix is greedy but
         * the overall alternative still requires a letter run). */
        if (adv < n) {
            int c2 = 0;
            (void)utf8_next(s + adv, n - adv, &c2);
            if (is_L(c2)) start = adv;
        }
    } else if (is_L(cp)) {
        start = 0;
    }
    if (start < 0) return 0;

    int j = start;
    while (j < n) {
        int c3, a3 = utf8_next(s + j, n - j, &c3);
        if (!is_tekken_upper_like(c3)) break;
        j += a3;
    }
    int upper_end = j;
    while (j < n) {
        int c3, a3 = utf8_next(s + j, n - j, &c3);
        if (!is_tekken_lower_like(c3)) break;
        j += a3;
    }
    int lower_end = j;

    if (lower_end > upper_end) return lower_end;   /* alt1 */
    if (upper_end > start) return upper_end;       /* alt2 */
    return 0; /* shouldn't happen (is_L implies upper_like||lower_like) */
}

/* Case-insensitive English contraction at s: 's|'t|'re|'ve|'m|'ll|'d.
 * Returns the byte length (2 or 3), or 0. */
static int contraction_len_ci(const char *s, int n) {
    if (n < 2 || s[0] != '\'') return 0;
    char c1 = (char)(s[1] | 32);
    if (c1 == 's' || c1 == 't' || c1 == 'm' || c1 == 'd') return 2;
    if (n >= 3) {
        char c2 = (char)(s[2] | 32);
        if ((c1 == 'r' && c2 == 'e') || (c1 == 'v' && c2 == 'e') ||
            (c1 == 'l' && c2 == 'l')) return 3;
    }
    return 0;
}

/* \p{N}{1,3} at s (left-aligned). Returns the byte length, or 0. */
static int pretok_digits13(const char *s, int n) {
    int cp, adv = utf8_next(s, n, &cp);
    if (!is_N(cp)) return 0;
    int j = adv, cnt = 1;
    while (j < n && cnt < 3) {
        int c3, a3 = utf8_next(s + j, n - j, &c3);
        if (!is_N(c3)) break;
        j += a3; cnt++;
    }
    return j;
}

/* ` ?[^\s\p{L}\p{N}]+[\r\n/]*` at s. Returns the byte length, or 0. */
static int pretok_next_punct_slash(const char *s, int n) {
    int cp, adv;
    adv = utf8_next(s, n, &cp);
    int j = 0; /* byte offset of the punct run (adv if a leading space qualifies) */
    if (cp == ' ' && adv < n) {
        int c2;
        (void)utf8_next(s + adv, n - adv, &c2);
        if (!is_WS(c2) && !is_L(c2) && !is_N(c2)) j = adv;
    }
    if (j == 0 && (is_WS(cp) || is_L(cp) || is_N(cp))) return 0;
    int k = j;
    while (k < n) {
        int c3, a3 = utf8_next(s + k, n - k, &c3);
        if (is_WS(c3) || is_L(c3) || is_N(c3)) break;
        k += a3;
    }
    if (k <= j) return 0;
    while (k < n && (s[k] == '\r' || s[k] == '\n' || s[k] == '/')) k++;
    return k;
}

/* \s*[\r\n]+ | \s+(?!\S) | \s+ at s. Returns the byte length, or 0. */
static int pretok_next_spaces(const char *s, int n) {
    int cp, adv;
    adv = utf8_next(s, n, &cp);
    if (!is_WS(cp)) return 0;
    int j = 0, last_nl = -1;
    while (j < n) {
        int c3, a3 = utf8_next(s + j, n - j, &c3);
        if (!is_WS(c3)) break;
        if (c3 == '\r' || c3 == '\n') last_nl = j + a3;
        j += a3;
    }
    if (last_nl > 0) return last_nl;
    if (j < n && j > adv) return (j - 1 == 0) ? adv : j - 1;
    return j;
}

static int pretok_next_tekken(const char *s, int n) {
    if (n <= 0) return 0;
    int cp, adv = utf8_next(s, n, &cp);

    int w = pretok_tekken_word(s, n);
    if (w) return w;
    if (is_N(cp)) return adv; /* single number */
    int p = pretok_next_punct_slash(s, n);
    if (p) return p;
    int sp = pretok_next_spaces(s, n);
    if (sp) return sp;
    return adv; /* fallback: single codepoint */
}

/* GPT-4o pretokenizer (llama-vocab.cpp LLAMA_VOCAB_PRE_TYPE_GPT4O, used by
 * pre == "inkling2" / Muse Glimmer 1.5):
 *   o200k_words | \p{N}{1,3} | ?[^\s\p{L}\p{N}]+[\r\n/]* |
 *   \s*[\r\n]+ | \s+(?!\S) | \s+
 * i.e. tekken_words with an optional case-insensitive contraction suffix,
 * \p{N}{1,3} instead of a single digit, and the same punct/whitespace
 * forms as Tekken. There is no standalone contraction alternative: a
 * leading "'s" matches via the word branch (prefix + letter), as in the
 * regex. */
static int pretok_next_gpt4o(const char *s, int n) {
    if (n <= 0) return 0;
    int w = pretok_tekken_word(s, n);
    if (w) return w + contraction_len_ci(s + w, n - w);
    int d = pretok_digits13(s, n);
    if (d) return d;
    int p = pretok_next_punct_slash(s, n);
    if (p) return p;
    int sp = pretok_next_spaces(s, n);
    if (sp) return sp;
    int cp, adv = utf8_next(s, n, &cp);
    (void)cp;
    return adv; /* fallback: single codepoint */
}

/* ---- BPE encode one pretoken ---- */
static int bpe_piece(qwen_enc_t *enc, const char *s, int n, int *out, int cap) {
    /* Hieronymus: the vocab is plain ASCII (printable + a single \n), so run
     * the BPE on the raw bytes directly -- no g_fwd byte remap (which would
     * UTF-8-encode the newline and break the single-byte "\n" entry). */
    if (enc->hiero_bpe && n > 0 && cap > 0) {
        char buf[2048];
        int st[512], ln[512], ns = 0, w = 0;
        for (int i = 0; i < n && ns < 512; i++) { st[ns] = w; buf[w++] = s[i]; ln[ns] = w - st[ns]; ns++; }
        for (;;) {
            int best = -1, bi = -1;
            for (int i = 0; i + 1 < ns; i++) {
                int r = merge_rank(enc->merges, enc->mrg_tab, buf + st[i], ln[i], buf + st[i + 1], ln[i + 1]);
                if (r >= 0 && (best < 0 || r < best)) { best = r; bi = i; }
            }
            if (bi < 0) break;
            ln[bi] += ln[bi + 1];
            memmove(&st[bi + 1], &st[bi + 2], (ns - bi - 2) * sizeof(int));
            memmove(&ln[bi + 1], &ln[bi + 2], (ns - bi - 2) * sizeof(int));
            ns--;
        }
        int m2 = 0;
        for (int i = 0; i < ns && m2 < cap; i++) {
            int id = tok_lookup(enc->vocab, enc->vocab_len, enc->tok_tab, enc->vocab_size, buf + st[i], ln[i]);
            if (id >= 0) out[m2++] = id;
            else for (int j = 0; j < ln[i] && m2 < cap; j++) {
                int id2 = tok_lookup(enc->vocab, enc->vocab_len, enc->tok_tab, enc->vocab_size, buf + st[i] + j, 1);
                if (id2 >= 0) out[m2++] = id2;
            }
        }
        return m2;
    }
    /* Vocab-only mode (no merges, e.g. Kimi K2): direct lookup on the raw
     * UTF-8 piece. The vocab stores UTF-8 bytes as-is, so we must NOT run
     * them through the g_fwd BPE byte-mapping which corrupts multi-byte
     * characters. */
    if (!enc->merges && n > 0 && cap > 0) {
        int id = tok_lookup(enc->vocab, enc->vocab_len, enc->tok_tab,
                            enc->vocab_size, s, n);
        if (id >= 0) { out[0] = id; return 1; }
        /* Piece not found: greedy longest-prefix match, then byte fallback. */
        for (int plen = n - 1; plen >= 1; plen--) {
            int pid = tok_lookup(enc->vocab, enc->vocab_len, enc->tok_tab,
                                 enc->vocab_size, s, plen);
            if (pid >= 0) {
                out[0] = pid;
                /* Recurse on the remainder */
                int rem = bpe_piece(enc, s + plen, n - plen, out + 1, cap - 1);
                return 1 + rem;
            }
        }
        /* Nothing matched: byte-by-byte fallback on raw UTF-8 bytes. */
        int m2 = 0;
        for (int i = 0; i < n && m2 < cap; i++) {
            int id2 = tok_lookup(enc->vocab, enc->vocab_len, enc->tok_tab,
                                 enc->vocab_size, s + i, 1);
            if (id2 >= 0) out[m2++] = id2;
        }
        return m2;
    }

    char buf[2048];
    int st[512], ln[512], ns = 0, w = 0;

    for (int i = 0; i < n && ns < 512; i++) {
        int cp = g_fwd[(uint8_t)s[i]];
        st[ns] = w;
        if (cp < 0x80) buf[w++] = (char)cp;
        else { buf[w++] = (char)(0xC0 | (cp >> 6)); buf[w++] = (char)(0x80 | (cp & 0x3F)); }
        ln[ns] = w - st[ns];
        ns++;
    }

    /* ignore_merges (Qwen4): a pretoken that is itself a vocab entry is emitted
     * as one token without running the merge loop. */
    if (enc->ignore_merges && ns == n && n > 0 && w < (int)sizeof(buf)) {
        int whole = tok_lookup(enc->vocab, enc->vocab_len, enc->tok_tab, enc->vocab_size, buf, w);
        if (whole >= 0 && cap > 0) { out[0] = whole; return 1; }
    }

    for (;;) {
        int best = -1, bi = -1;
        for (int i = 0; i + 1 < ns; i++) {
            int r = merge_rank(enc->merges, enc->mrg_tab,
                               buf + st[i], ln[i], buf + st[i + 1], ln[i + 1]);
            if (r >= 0 && (best < 0 || r < best)) { best = r; bi = i; }
        }
        if (bi < 0) break;
        ln[bi] += ln[bi + 1];
        memmove(&st[bi + 1], &st[bi + 2], (ns - bi - 2) * sizeof(int));
        memmove(&ln[bi + 1], &ln[bi + 2], (ns - bi - 2) * sizeof(int));
        ns--;
    }

    int m2 = 0;
    for (int i = 0; i < ns && m2 < cap; i++) {
        int id = tok_lookup(enc->vocab, enc->vocab_len, enc->tok_tab, enc->vocab_size,
                            buf + st[i], ln[i]);
        if (id >= 0) { out[m2++] = id; }
        else {
            for (int j = 0; j < ln[i] && m2 < cap; j++) {
                int id2 = tok_lookup(enc->vocab, enc->vocab_len, enc->tok_tab, enc->vocab_size,
                                     buf + st[i] + j, 1);
                if (id2 >= 0) out[m2++] = id2;
            }
        }
    }
    return m2;
}

/* ---- Public API ---- */

/* Check if a model should use the native GPT-2 BPE tokenizer (this file). */
int qwen_tokenize_should_use(const model_t *m) {
    /* Use the native BPE tokenizer for Qwen3/Qwen3.5 architectures, GPT-2
     * models, GPTNeoX (tokenizer.ggml.model == "gpt2", pre == "olmo"),
     * and Mistral Tekken models (tokenizer.ggml.pre == "tekken",
     * e.g. Mistral-Nemo-2407). All of these ship a GPT-2-style byte-level
     * BPE vocab/merges in GGUF, just with different pretokenizer regexes
     * (see qwen_enc_t.pretok_type / pretok_next vs pretok_next_tekken).
     * Llama SPM and other architectures should use the old tokenizer.
     * Safetensors Qwen models also use this tokenizer (from_safetensors path). */
    /* A "llama"-model (SentencePiece) vocab must use the old SPM tokenizer, even
     * if the architecture would otherwise default to the native BPE one. */
    if (m->tok_is_llama_spm) return 0;
    return m->config.is_qwen || m->config.is_gpt2 || m->config.is_tekken ||
           m->config.is_gptneox || m->config.is_glm4_tok || m->config.is_spark25 ||
           m->config.is_granite || m->config.is_deepseek2 || m->config.is_deepseek41 ||
           m->config.is_ergo || m->config.is_kimi_k2 || m->config.is_hieronymus ||
           m->config.is_muse_glimmer || m->from_safetensors;
}

/* ---- Special-token prefix trie ----
 *
 * The old encode_n() scan compared every input position against every
 * special token with memcmp(): O(text_len * n_spec). Glimmer ships 2048
 * type-3/4 tokens (mostly <|reserved_token_NNNN|>), so tokenizing the
 * 967 KB longprompt was ~2e9 memcmp calls -- 6.6 s measured, ~55% of it
 * inside libc __memcmp (perf), the rest loop overhead in encode_n.
 * Same class of fix as e44cc9b3f for the SPM tokenizer: index instead of
 * scanning. A byte trie over the special-token strings makes both
 * lookups O(walk length): longest match at a position, and "does a
 * special token start here". Most bytes have no root child, so the
 * next-special scan is effectively O(text_len).
 *
 * Semantics preserved exactly: at a position, the LONGEST special token
 * wins, and on a length tie the first one in `spec` order wins (the old
 * `l > slen` test); the next-special scan finds the earliest starting
 * position, regardless of which token matches there. Empty strings are
 * skipped: they never won a longest-match, and no GGUF vocab has one. */
static int spec_trie_ensure_node(qwen_enc_t *enc, int want) {
    if (want < enc->spec_n_nodes) return 0;
    int cap = enc->spec_n_nodes ? enc->spec_n_nodes : 1024;
    while (cap <= want) cap *= 2;
    struct qwen_spec_node *np = (struct qwen_spec_node *)
        realloc(enc->spec_nodes, (size_t)cap * sizeof(*np));
    if (!np) return -1;
    for (int i = enc->spec_n_nodes; i < cap; i++) { np[i].first_edge = -1; np[i].term_id = -1; }
    enc->spec_nodes = np;
    return 0;
}
static int spec_trie_ensure_edge(qwen_enc_t *enc, int want) {
    if (want < enc->spec_n_edges) return 0;
    int cap = enc->spec_n_edges ? enc->spec_n_edges : 1024;
    while (cap <= want) cap *= 2;
    struct qwen_spec_edge *ep = (struct qwen_spec_edge *)
        realloc(enc->spec_edges, (size_t)cap * sizeof(*ep));
    if (!ep) return -1;
    enc->spec_edges = ep;
    return 0;
}
static int spec_trie_child(const qwen_enc_t *enc, int node, unsigned char byte) {
    for (int e = enc->spec_nodes[node].first_edge; e >= 0; e = enc->spec_edges[e].next)
        if (enc->spec_edges[e].byte == byte) return enc->spec_edges[e].child;
    return -1;
}
static int spec_trie_build(qwen_enc_t *enc) {
    for (int b = 0; b < 256; b++) enc->spec_first[b] = -1;
    enc->spec_n_nodes = 0; enc->spec_n_edges = 0;
    if (spec_trie_ensure_node(enc, 0) != 0) return -1;
    enc->spec_n_nodes = 1;
    for (int si = 0; si < enc->n_spec; si++) {
        int id = enc->spec[si];
        int len = enc->vocab_len[id];
        if (len <= 0) continue;
        int node = 0;
        for (int i = 0; i < len; i++) {
            unsigned char byte = (unsigned char)enc->vocab[id][i];
            int child = spec_trie_child(enc, node, byte);
            if (child < 0) {
                if (spec_trie_ensure_node(enc, enc->spec_n_nodes) != 0) return -1;
                if (spec_trie_ensure_edge(enc, enc->spec_n_edges) != 0) return -1;
                child = enc->spec_n_nodes++;
                enc->spec_edges[enc->spec_n_edges].byte = byte;
                enc->spec_edges[enc->spec_n_edges].child = child;
                enc->spec_edges[enc->spec_n_edges].next = enc->spec_nodes[node].first_edge;
                enc->spec_nodes[node].first_edge = enc->spec_n_edges++;
                if (node == 0) enc->spec_first[byte] = child;
            }
            node = child;
        }
        if (enc->spec_nodes[node].term_id < 0) enc->spec_nodes[node].term_id = id;
    }
    return 0;
}
/* Longest special token starting at s[0..n). Returns its length and
 * stores its token id in *out_id, or 0 (and *out_id = -1) if none. */
static int spec_trie_longest(const qwen_enc_t *enc, const char *s, int n, int *out_id) {
    *out_id = -1;
    if (!enc->spec_nodes || n <= 0) return 0;
    int node = enc->spec_first[(unsigned char)s[0]];
    if (node < 0) return 0;
    int best_len = 0;
    for (int i = 0; i < n; i++) {
        if (i > 0) {
            node = spec_trie_child(enc, node, (unsigned char)s[i]);
            if (node < 0) break;
        }
        if (enc->spec_nodes[node].term_id >= 0) { best_len = i + 1; *out_id = enc->spec_nodes[node].term_id; }
    }
    return best_len;
}
/* Does any special token start at s[0..n)? */
static int spec_trie_any(const qwen_enc_t *enc, const char *s, int n) {
    int dummy;
    return spec_trie_longest(enc, s, n, &dummy) > 0;
}

/* Initialize the Qwen tokenizer from model data */
int qwen_tokenize_init(qwen_enc_t *enc, const model_t *m) {
    memset(enc, 0, sizeof(*enc));
    if (!g_maps_ready) build_maps();

    enc->pretok_type = m->config.is_muse_glimmer ? QWEN_PRETOK_GPT4O
                     : m->config.is_tekken ? QWEN_PRETOK_TEKKEN
                     : m->config.is_glm4_tok ? QWEN_PRETOK_GLM4
                     : m->config.is_spark25 ? QWEN_PRETOK_SPARK25
                     : m->config.is_granite ? QWEN_PRETOK_GPT2
                     : m->config.is_deepseek2 ? QWEN_PRETOK_DEEPSEEK3
                     : m->config.is_deepseek41 ? QWEN_PRETOK_DEEPSEEK3
                     : m->config.is_ergo ? QWEN_PRETOK_ERGO
                     : m->config.is_kimi_k2 ? QWEN_PRETOK_KIMI_K2
                     : QWEN_PRETOK_DEFAULT;
    enc->ignore_merges = m->config.tok_ignore_merges;
    enc->hiero_bpe = m->config.is_hieronymus ? 1 : 0;
    g_hiero_space_any = m->config.hiero_v3 ? 1 : 0;
    enc->hiero_space_any = g_hiero_space_any;
    enc->char_vocab = m->config.is_daughter ? 1 : 0;
    /* granite-docling (and all families): type-3+4 tokens are whole tokens
     * in EVERY mode -- verified against llama.cpp b12300, whose /tokenize
     * endpoint maps im_start/im_end and the think/tool tags to single IDs
     * (100256/100257/100274/100275) even for raw text. (An earlier
     * granite-only disable here was based on tokenizing the WRONG tag
     * bytes -- pipe form instead of the vocab's actual tag bytes.) */

    /* Guard: Qwen tokenizer requires tok_tokens_data from GGUF */
    if (!m->tok_tokens_data || !m->tok_n_tokens) {
        fprintf(stderr, "ERROR: Qwen tokenizer requested but tok_tokens_data is missing\n");
        return -1;
    }

    /* Parse vocab strings from tok_tokens_data.
     * Two formats:
     * - Safetensors: [u64 len][bytes]... (native endian, written by safetensors.c)
     * - GGUF:         [u32_le len][bytes]... (raw GGUF string array, little-endian)
     * GGUF strings are not necessarily aligned; read byte-by-byte. */
    {
        const uint8_t *pp = (const uint8_t *)m->tok_tokens_data;
        uint64_t nn = m->tok_n_tokens;
        enc->vocab_size = (int)nn;
        enc->vocab = (const char **)malloc(nn * sizeof(char*));
        if (!enc->vocab) return -1;
        enc->vocab_len = (int *)malloc(nn * sizeof(int));
        if (!enc->vocab_len) return -1;
        for (uint64_t i = 0; i < nn; i++) {
            uint32_t sl;
            /* Both Safetensors and GGUF v3 use [u64 LE len][bytes] format.
               GGUF v2 used [u32 LE len] but all current files are v3.
               Read as LE u64 to work on both BE and LE architectures. */
            uint32_t sl32 = (uint32_t)pp[0] | ((uint32_t)pp[1] << 8) |
                            ((uint32_t)pp[2] << 16) | ((uint32_t)pp[3] << 24);
            uint32_t sl32hi = (uint32_t)pp[4] | ((uint32_t)pp[5] << 8) |
                              ((uint32_t)pp[6] << 16) | ((uint32_t)pp[7] << 24);
            uint64_t sl64 = (uint64_t)sl32 | ((uint64_t)sl32hi << 32);
            sl = (uint32_t)sl64;
            pp += 8;
            enc->vocab_len[i] = (int)sl;
            enc->vocab[i] = (const char *)pp;
            pp += sl;
        }
    }
    enc->bos_id = (int)m->tok_bos_id;
    enc->eos_id = m->tok_eos_id; /* fallback: same as bos if GGUF missing it */

    /* Build token lookup hash table */
    {
        uint32_t tc = 1u << QWEN_TOKHASH_BITS;
        enc->tok_tab = (int *)malloc(tc * sizeof(int));
        if (!enc->tok_tab) return -1;
        memset(enc->tok_tab, -1, tc * sizeof(int));
        uint32_t mask = tc - 1;
        for (int id = 0; id < enc->vocab_size; id++) {
            uint32_t h = fnv(enc->vocab[id], enc->vocab_len[id], 0) & mask;
            while (enc->tok_tab[h] >= 0) h = (h + 1) & mask;
            enc->tok_tab[h] = id;
        }
    }

    /* Parse merges from GGUF metadata.
     * Kimi K2 (vocab-only, no merges): skip entirely. */
    if (m->tok_merges_data) {
        const uint8_t *p = (const uint8_t *)m->tok_merges_data;
        uint64_t n_merges = m->tok_n_merges;
        enc->n_merges = (int)n_merges;
        enc->merges = (qwen_merge_t *)malloc(sizeof(qwen_merge_t) * (size_t)enc->n_merges);
        if (!enc->merges) return -1;

        {
            uint32_t mc = 1u << QWEN_MRGHASH_BITS;
            enc->mrg_tab = (int *)malloc(mc * sizeof(int));
            if (!enc->mrg_tab) return -1;
            memset(enc->mrg_tab, -1, mc * sizeof(int));
            uint32_t mm = mc - 1;

            for (int i = 0; i < enc->n_merges; i++) {
                /* GGUF v3: [u64 LE len][bytes]. Same format as vocab strings. */
                uint32_t l32 = (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
                                ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
                uint32_t l32hi = (uint32_t)p[4] | ((uint32_t)p[5] << 8) |
                                 ((uint32_t)p[6] << 16) | ((uint32_t)p[7] << 24);
                uint64_t l64 = (uint64_t)l32 | ((uint64_t)l32hi << 32);
                uint32_t l = (uint32_t)l64;
                p += 8;
                const char *s = (const char *)p; p += l;
                int sp, ll;
                if (enc->hiero_bpe) {
                    /* Hieronymus merge record: [u16 LE left_len][left][right].
                     * The left piece may itself contain spaces, so the first-space
                     * split used by the GGUF path is ambiguous here. */
                    uint16_t ll16 = (uint16_t)((uint8_t)s[0] | ((uint8_t)s[1] << 8));
                    ll = (int)ll16;
                    sp = ll;
                    enc->merges[i].lp = s + 2;
                    enc->merges[i].ll = ll;
                    enc->merges[i].rp = s + 2 + ll;
                    enc->merges[i].rl = (int)l - 2 - ll;
                } else {
                    sp = -1;
                    for (int j = 0; j < (int)l; j++) { if (s[j] == ' ') { sp = j; break; } }
                    enc->merges[i].lp = s;
                    enc->merges[i].ll = sp;
                    enc->merges[i].rp = s + sp + 1;
                    enc->merges[i].rl = (int)l - sp - 1;
                }
                uint32_t h = (fnv(enc->merges[i].lp, enc->merges[i].ll, 0) * 31u +
                              fnv(enc->merges[i].rp, enc->merges[i].rl, 7)) & mm;
                while (enc->mrg_tab[h] >= 0) h = (h + 1) & mm;
                enc->mrg_tab[h] = i;
            }
        }
    } else {
        /* No merges: vocab-only lookup (e.g. Kimi K2). */
        enc->n_merges = 0;
        enc->merges = NULL;
        enc->mrg_tab = NULL;
    }

    /* Parse special tokens from token_type (3=control, 4=user_defined).
     * Allocate the exact count: the old fixed cap of 512 silently dropped
     * the tail (e.g. DeepSeek V3 has 818, so <｜User｜>/<｜Assistant｜> at
     * id 128803/128804 were never matched and got BPE'd to garbage). */
    if (m->tok_token_type_data) {
        const int32_t *ty = (const int32_t *)m->tok_token_type_data;
        uint64_t n = m->tok_n_token_type;
        if ((int)n > enc->vocab_size) n = (uint64_t)enc->vocab_size;
        int nspec = 0;
        for (int id = 0; id < (int)n; id++)
            if (ty[id] == 3 || ty[id] == 4) nspec++;
        enc->spec = (int *)malloc(sizeof(int) * (size_t)(nspec + 2));
        for (int id = 0; id < (int)n && enc->n_spec < nspec; id++) {
            if (ty[id] == 3 || ty[id] == 4) enc->spec[enc->n_spec++] = id;
        }
    }
    /* For GPT-2 models, explicitly add BOS/EOS as special tokens */
    if (m->config.is_gpt2 && enc->n_spec < 511) {
        if (enc->bos_id >= 0 && enc->bos_id < enc->vocab_size) {
            enc->spec[enc->n_spec++] = enc->bos_id;
        }
        if (enc->eos_id != enc->bos_id && enc->eos_id >= 0 && enc->eos_id < enc->vocab_size) {
            enc->spec[enc->n_spec++] = enc->eos_id;
        }
    }

    /* Index the special tokens for O(walk) matching in encode_n(). */
    if (spec_trie_build(enc) != 0) {
        fprintf(stderr, "ERROR: special-token trie build failed (OOM)\n");
        return -1;
    }

    return 0;
}

void qwen_tokenize_free(qwen_enc_t *enc) {
    free(enc->spec_nodes); enc->spec_nodes = NULL;
    free(enc->spec_edges); enc->spec_edges = NULL;
    enc->spec_n_nodes = enc->spec_n_edges = 0;
    free(enc->tok_tab); enc->tok_tab = NULL;
    free(enc->mrg_tab); enc->mrg_tab = NULL;
    free(enc->merges); enc->merges = NULL;
    free(enc->spec); enc->spec = NULL;
    free(enc->vocab); enc->vocab = NULL;
    free(enc->vocab_len); enc->vocab_len = NULL;
}

/* Encode text to token IDs. Returns number of tokens produced.
 * Type-3/4 special tokens are matched as whole tokens at any position
 * (longest match wins), mirroring llama.cpp's tokenizer.
 *
 * text_len is EXPLICIT. It used to be strlen(text), which silently truncated
 * the prompt at the first NUL byte. Agentic/tool sessions emit NULs (a dumped
 * `suffix[16] = '\0'` line is enough), and truncating there dropped the rest of
 * the text -- including the trailing </tool_response><|im_end|><|im_start|>
 * assistant turn -- so the model was handed a context with no turn to answer.
 * The symptom was not an error but a flat, low-confidence logits distribution
 * and an immediate EOS after one or two junk tokens. */
int qwen_tokenize_encode_n(qwen_enc_t *enc, const char *text, int text_len, int *out, int cap) {
    int n = text_len;
    int pos = 0, m2 = 0;

    /* A negative length means the caller derived it from something broken
     * (e.g. an int overflow on a >2GB prompt). Never tokenize a prefix silently. */
    if (n < 0) {
        fprintf(stderr, "qwen_tokenize_encode_n: negative text_len=%d; refusing to encode\n", text_len);
        return 0;
    }

    /* Daughter (EIM1) char-level vocab: one token per UTF-8 codepoint,
     * exact vocab match, unknown codepoints -> token 1 (the reference
     * encode(): self.id.get(ch, 1)). No pretokenizer, no merges, no BOS. */
    if (enc->char_vocab) {
        int q = 0;
        while (q < n && m2 < cap) {
            int cp;
            int adv = utf8_next(text + q, n - q, &cp);
            if (adv <= 0) adv = 1;
            int id = tok_lookup(enc->vocab, enc->vocab_len, enc->tok_tab,
                                enc->vocab_size, text + q, adv);
            out[m2++] = (id >= 0) ? id : 1;
            q += adv;
        }
        return m2;
    }

    while (pos < n && m2 < cap) {
        /* Longest special-token match at pos (prefix trie; see
         * spec_trie_build). */
        int sid = -1;
        int slen = spec_trie_longest(enc, text + pos, n - pos, &sid);
        if (sid >= 0) { out[m2++] = sid; pos += slen; continue; }

        /* Ordinary span up to the next special token. The trie walk is
         * O(1) for bytes with no root child, so this is O(n) overall --
         * the old O(n * n_spec) memcmp scan was the 6.5 s tokenize cost
         * on Glimmer (2048 special tokens). */
        int end = n;
        for (int p2 = pos + 1; p2 < n; p2++) {
            if (enc->spec_nodes && enc->spec_first[(unsigned char)text[p2]] >= 0 &&
                spec_trie_any(enc, text + p2, n - p2)) { end = p2; break; }
        }

        int q = pos;
        while (q < end && m2 < cap) {
            int pl = (enc->pretok_type == QWEN_PRETOK_GPT4O)
                      ? pretok_next_gpt4o(text + q, end - q)
                      : (enc->pretok_type == QWEN_PRETOK_TEKKEN)
                      ? pretok_next_tekken(text + q, end - q)
                      : (enc->pretok_type == QWEN_PRETOK_GLM4)
                      ? pretok_next_glm4(text + q, end - q)
                      : (enc->pretok_type == QWEN_PRETOK_SPARK25)
                      ? pretok_next_spark25(text + q, end - q)
                      : (enc->pretok_type == QWEN_PRETOK_DEEPSEEK3)
                      ? pretok_next_deepseek3(text + q, end - q)
                      : (enc->pretok_type == QWEN_PRETOK_GPT2)
                      ? pretok_next_gpt2(text + q, end - q)
                      : (enc->pretok_type == QWEN_PRETOK_ERGO)
                      ? pretok_next(text + q, end - q)
                      : (enc->pretok_type == QWEN_PRETOK_KIMI_K2)
                      ? pretok_next_kimi_k2(text + q, end - q)
                      : (enc->hiero_bpe)
                      ? pretok_next_hiero(text + q, end - q)
                      : pretok_next(text + q, end - q);
            if (pl <= 0) pl = 1;
            m2 += bpe_piece(enc, text + q, pl, out + m2, cap - m2);
            q += pl;
        }
        pos = end;
    }

    /* The loop above exits early when the output cap is reached, which silently
     * returns a TOKEN PREFIX of the prompt instead of all of it. That is the
     * same class of bug as strlen()-truncation at a NUL: the model is handed a
     * shortened context and answers it without complaint. Callers size buffers
     * from the text length (1 byte >= 1 token), so running out means a caller
     * bug -- make it loud rather than producing a quietly wrong prompt. */
    if (pos < n && m2 >= cap) {
        fprintf(stderr,
                "qwen_tokenize_encode_n: OUTPUT CAP TOO SMALL -- produced %d tokens for "
                "%d bytes of text (cap=%d). Returned value is a TOKEN PREFIX of the input; "
                "the prompt is INCOMPLETE. Size the buffer from the text length.\n",
                m2, n, cap);
    }
    return m2;
}

/* NUL-terminated convenience wrapper. Prefer qwen_tokenize_encode_n() for
 * anything that can carry embedded NUL bytes (i.e. real prompt text).
 *
 * A NUL inside `text` cannot be detected here -- that is exactly the problem,
 * which is why the _n() form exists. The one thing this wrapper CAN check is
 * that text_len was not silently shortened: callers that hand us a buffer they
 * measured themselves should use _n(). */
int qwen_tokenize_encode(qwen_enc_t *enc, const char *text, int *out, int cap) {
    return qwen_tokenize_encode_n(enc, text, (int)strlen(text), out, cap);
}

/* Decode one token ID to UTF-8 text. Returns bytes written.
 * By default, BOS and EOS are hidden (return 0).
 * Other special tokens (tool_call tags, etc.) are printed as their raw vocab bytes.
 * If add_special is 1, BOS/EOS are also printed. */
int qwen_tokenize_decode2(const qwen_enc_t *enc, int id, char *buf, int cap, int add_special) {
    if (id < 0 || id >= enc->vocab_size) return 0;

    /* Check if this is a special token */
    int is_special = 0;
    for (int si = 0; si < enc->n_spec; si++) {
        if (enc->spec[si] == id) { is_special = 1; break; }
    }

    const char *s = enc->vocab[id];
    int sl = enc->vocab_len[id];

    /* For BOS/EOS: hide unless add_special is set */
    if (is_special && id == enc->bos_id && !add_special) { buf[0] = '\0'; return 0; }
    if (is_special && id == enc->eos_id && !add_special) { buf[0] = '\0'; return 0; }

    /* For all other special tokens (tool_call, etc.), emit the raw vocab bytes */
    int w = 0;
    for (int i = 0; i < sl && w < cap - 4; ) {
        int cp;
        i += utf8_next(s + i, sl - i, &cp);
        if (cp < 512 && g_rev[cp] >= 0) {
            buf[w++] = (char)g_rev[cp];
        } else {
            /* Control bytes and special codepoints: emit raw UTF-8 */
            if (cp < 0x80) buf[w++] = (char)cp;
            else if (cp < 0x800) {
                buf[w++] = (char)(0xC0 | (cp >> 6));
                buf[w++] = (char)(0x80 | (cp & 0x3F));
            } else if (cp < 0x10000) {
                buf[w++] = (char)(0xE0 | (cp >> 12));
                buf[w++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                buf[w++] = (char)(0x80 | (cp & 0x3F));
            } else {
                buf[w++] = (char)(0xF0 | (cp >> 18));
                buf[w++] = (char)(0x80 | ((cp >> 12) & 0x3F));
                buf[w++] = (char)(0x80 | ((cp >> 6) & 0x3F));
                buf[w++] = (char)(0x80 | (cp & 0x3F));
            }
        }
    }
    buf[w] = '\0';
    return w;
}

/* Compatibility wrapper: add_special=0 */
int qwen_tokenize_decode(const qwen_enc_t *enc, int id, char *buf, int cap) {
    return qwen_tokenize_decode2(enc, id, buf, cap, 0);
}

