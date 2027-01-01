#ifndef QWEN_TOKENIZE_H
#define QWEN_TOKENIZE_H

#include "model.h"

typedef struct {
    const char *lp; int ll; const char *rp; int rl;
} qwen_merge_t;

/* Which pretokenizer regex to use. The BPE engine (hash tables, merge loop,
 * byte<->codepoint mapping) is shared; only the pretoken-boundary function
 * differs between model families. */
enum {
    QWEN_PRETOK_DEFAULT = 0, /* Qwen3.5/3.6 / GPT-2 style pretokenizer */
    QWEN_PRETOK_TEKKEN  = 1, /* Mistral Tekken pretokenizer (Mistral-Nemo-2407+) */
    QWEN_PRETOK_GLM4    = 2, /* GLM-4 / GLM-5.3-Flash: DEFAULT with \p{N}{1,3} digits */
    QWEN_PRETOK_SPARK25 = 3, /* Spark-X2.5 pretokenizer */
    QWEN_PRETOK_GPT2    = 4, /* strict GPT-2 / granite-docling pretokenizer */
    QWEN_PRETOK_DEEPSEEK3 = 5, /* DeepSeek V3: Spark2.5 patterns minus contractions */
    QWEN_PRETOK_ERGO    = 6, /* Amazon Ergo: GPT-2 BPE with ctrl tokens */
    QWEN_PRETOK_KIMI_K2 = 7, /* Kimi K2: vocab-only, no merges, custom pretok */
    QWEN_PRETOK_GPT4O   = 8, /* GPT-4o / inkling2 (Muse Glimmer): tekken words + case-insensitive contractions, \p{N}{1,3} */
};

typedef struct {
    int *tok_tab;
    int *mrg_tab;
    qwen_merge_t *merges; int n_merges;
    int *spec; int n_spec;      /* type-3+4 special tokens: whole tokens in
                                  * every mode (verified against llama.cpp
                                  * b12300: /tokenize maps im_start/im_end and
                                  * the think/tool tags to single IDs even
                                  * for raw text) */
    /* Special-token prefix trie (built by qwen_tokenize_init from `spec`).
     * Nodes are indexed 0..spec_n_nodes-1 (0 = root); each node holds a
     * linked list of outgoing edges (spec_edges, via first_edge/next) and a
     * term_id (token id of the special token ending here, -1 if none).
     * spec_first[byte] is the root child for that first byte, -1 if none --
     * most input bytes miss immediately, so finding the next special token
     * is O(text * short walk) instead of O(text * n_spec) memcmp calls
     * (2048 specs x ~1M bytes was ~2e9 memcmp calls, ~6.5 s, for Glimmer). */
    struct qwen_spec_node { int first_edge; int term_id; } *spec_nodes;
    struct qwen_spec_edge { unsigned char byte; int child; int next; } *spec_edges;
    int spec_n_nodes, spec_n_edges;
    int spec_first[256];
    const char **vocab;
    int *vocab_len;
    int vocab_size;
    int bos_id;
    int eos_id;
    int pretok_type; /* QWEN_PRETOK_DEFAULT / _TEKKEN / _GLM4 */
    int ignore_merges; /* Qwen4: if the whole pretoken is a vocab entry, emit it directly */
    int hiero_bpe;   /* Hieronymus: raw-byte BPE (no g_fwd byte remap; vocab is plain ASCII) */
    int hiero_space_any; /* Hieronymus-9.9M: space attaches to any-case word */
    int char_vocab;  /* Daughter (EIM1): char-level vocab, one UTF-8 codepoint
                      * per token, exact lookup only, unknown -> tok 1 */
} qwen_enc_t;

/* Check if a model should use the Qwen tokenizer */
int qwen_tokenize_should_use(const model_t *m);

/* Initialize the Qwen tokenizer from model data */
int qwen_tokenize_init(qwen_enc_t *enc, const model_t *m);
void qwen_tokenize_free(qwen_enc_t *enc);

/* Encode text to token IDs. Returns number of tokens produced.
 *
 * NOTE: this form takes the length from strlen(), so it silently stops at the
 * first NUL byte. Tool/agent output routinely embeds NULs, which made prefill
 * stop early and drop the trailing </tool_response><|im_end|><|im_start|>
 * assistant turn, leaving the model with no turn to answer: flat logits and an
 * immediate EOS. Use the _n() form whenever the caller knows the real length. */
int qwen_tokenize_encode(qwen_enc_t *enc, const char *text, int *out, int cap);

/* Same, but for a buffer that may contain NUL bytes (text need not be
 * NUL-terminated, and embedded NULs are tokenized as ordinary bytes). */
int qwen_tokenize_encode_n(qwen_enc_t *enc, const char *text, int text_len, int *out, int cap);

/* Decode one token ID to UTF-8 text. Returns bytes written.
 * add_special=0: hide BOS/EOS (default behavior).
 * add_special=1: print BOS/EOS too.
 * All other special tokens (tool_call tags, etc.) are always printed. */
int qwen_tokenize_decode2(const qwen_enc_t *enc, int id, char *buf, int cap, int add_special);
int qwen_tokenize_decode(const qwen_enc_t *enc, int id, char *buf, int cap);

#endif /* QWEN_TOKENIZE_H */

