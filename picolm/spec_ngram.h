#ifndef PICOLM_SPEC_NGRAM_H
#define PICOLM_SPEC_NGRAM_H

#include <stddef.h>
#include <stdint.h>

#define SPEC_NGRAM_EMPTY (-1)
#define SPEC_NGRAM_DEFAULT_MATCH 24
#define SPEC_NGRAM_DEFAULT_MAX 64
#define SPEC_NGRAM_DEFAULT_MIN 48
#define SPEC_NGRAM_TABLE_SIZE (4 * 1024 * 1024) /* 16 MiB hash table */

typedef struct {
    int n_match; /* n-gram lookup length */
    int n_max;   /* max draft tokens per step */
    int n_min;   /* min draft length (shorter drafts are discarded) */

    int *entries; /* hash table [hash] -> next token */
    size_t table_size;
    size_t used;

    /* Per-round state */
    size_t i_last;      /* next prompt/context position to feed to add() */
    size_t n_draft_last; /* draft length of last round */
    int n_low;          /* consecutive low-acceptance rounds */
} spec_ngram_t;

int spec_ngram_init(spec_ngram_t *s, int n_match, int n_max, int n_min);
void spec_ngram_free(spec_ngram_t *s);

void spec_ngram_add(spec_ngram_t *s, const int *tokens);
int spec_ngram_get(spec_ngram_t *s, const int *tokens);
void spec_ngram_reset(spec_ngram_t *s);

void spec_ngram_begin(spec_ngram_t *s, const int *prompt, int n_prompt);

int spec_ngram_draft(spec_ngram_t *s, const int *ctx_tokens, int ctx_len,
                      int *draft_buf);

void spec_ngram_accept(spec_ngram_t *s, int n_accepted, int n_drafted);

size_t spec_ngram_used(const spec_ngram_t *s);
size_t spec_ngram_table_size(const spec_ngram_t *s);

#endif /* PICOLM_SPEC_NGRAM_H */