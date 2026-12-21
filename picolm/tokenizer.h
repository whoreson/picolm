#ifndef TOKENIZER_H
#define TOKENIZER_H

#include "model.h"
#include <stdint.h>

typedef struct {
    char  **vocab;       /* vocab[i] = string for token i */
    float  *scores;      /* BPE merge scores */
    int     vocab_size;
    int    *sorted_idx;  /* indices sorted by vocab string for binary search */
    uint32_t bos_id;
    uint32_t eos_id;
    int space_marker; /* 0=U+2581 (default), 1=U+0100 (smollm), 2=literal space (qwen35/gpt2), 3=qwen35 */
    const int32_t *token_type;  /* token_type[i] = type of token i (3=control, 4=user_defined) */
    int n_token_type;           /* number of entries in token_type array */
    int add_space_prefix;       /* prepend space marker to input (from GGUF add_space_prefix) */
    /* Special tokens cache (for SPM partitioning) */
    int    *special_tokens;   /* token IDs of special tokens (type 3/4/5), sorted by string length desc */
    int     n_special_tokens; /* number of special tokens */
    /* Hash table for O(1) SPM bigram lookup (replaces binary search) */
    int    *tok_hash;         /* open-addressing hash table: string -> token_id */
    int     tok_hash_cap;     /* hash table capacity (power of 2) */
    int    *tok_len;          /* cached strlen per vocab entry */
    /* Gemma 4: BPE over UTF-8 characters with merge ranks (llama.cpp
     * LLAMA_VOCAB_PRE_TYPE_GEMMA4), instead of the SPM score merges. */
    int     bpe_merges;       /* 1 = use merge ranks for raw text */
    int    *merge_hash;       /* open addressing: "A B" -> rank */
    int     merge_cap;
    const char **merge_str;   /* rank -> pointer into the GGUF array */
    int    *merge_len;
    int     n_merges;
} tokenizer_t;

/* Load tokenizer data from GGUF metadata pointers in model.
 * Returns 0 on success. */
int tokenizer_load(tokenizer_t *t, const model_t *m);

/* Encode a text string into token IDs.
 * tokens must have space for at least max_tokens entries.
 * Returns number of tokens produced. */
int tokenizer_encode(const tokenizer_t *t, const char *text, int *tokens, int max_tokens, int add_bos);

/* Decode a single token ID to its string representation.
 * Returns pointer to static/vocab string (do not free). */
const char *tokenizer_decode(const tokenizer_t *t, int prev_token, int token);

/* Free tokenizer resources */
void tokenizer_free(tokenizer_t *t);

#endif /* TOKENIZER_H */
