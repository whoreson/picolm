#include "spec_ngram.h"

#include <stdlib.h>
#include <string.h>

static uint64_t spec_ngram_hash(const int *tokens, int n, size_t table_size)
{
    uint64_t res = 0;
    for (int i = 0; i < n; i++)
        res = res * 6364136223846793005ULL + (uint64_t)(uint32_t)tokens[i];
    return (uint64_t)(res % table_size);
}

int spec_ngram_init(spec_ngram_t *s, int n_match, int n_max, int n_min)
{
    if (!s) return -1;
    memset(s, 0, sizeof(*s));
    if (n_match <= 0 || n_max <= 0 || n_min < 0) return -1;
    s->n_match = n_match;
    s->n_max = n_max;
    s->n_min = n_min;
    s->table_size = SPEC_NGRAM_TABLE_SIZE;
    s->entries = (int *)malloc(s->table_size * sizeof(int));
    if (!s->entries) return -1;
    spec_ngram_reset(s);
    return 0;
}

void spec_ngram_free(spec_ngram_t *s)
{
    if (!s) return;
    free(s->entries);
    memset(s, 0, sizeof(*s));
}

void spec_ngram_add(spec_ngram_t *s, const int *tokens)
{
    if (!s || !s->entries || !tokens) return;
    size_t idx = (size_t)spec_ngram_hash(tokens, s->n_match, s->table_size);
    if (s->entries[idx] == SPEC_NGRAM_EMPTY) s->used++;
    s->entries[idx] = tokens[s->n_match];
}

int spec_ngram_get(spec_ngram_t *s, const int *tokens)
{
    if (!s || !s->entries || !tokens) return SPEC_NGRAM_EMPTY;
    return s->entries[(size_t)spec_ngram_hash(tokens, s->n_match, s->table_size)];
}

void spec_ngram_reset(spec_ngram_t *s)
{
    if (!s || !s->entries) return;
    for (size_t i = 0; i < s->table_size; i++)
        s->entries[i] = SPEC_NGRAM_EMPTY;
    s->used = 0;
}

void spec_ngram_begin(spec_ngram_t *s, const int *prompt, int n_prompt)
{
    if (!s || !s->entries || !prompt || n_prompt < s->n_match + 1) {
        if (s) s->i_last = 0;
        return;
    }
    for (int i = 0; i + s->n_match < n_prompt; i++)
        spec_ngram_add(s, prompt + i);
    s->i_last = (size_t)(n_prompt - s->n_match);
    if (s->used * 4 > s->table_size)
        spec_ngram_reset(s);
}

int spec_ngram_draft(spec_ngram_t *s, const int *ctx_tokens, int ctx_len,
                     int *draft_buf)
{
    int ret = 0;
    int *work = NULL;
    if (!s || !s->entries || !ctx_tokens || !draft_buf) return 0;
    if (ctx_len < s->n_match) return 0;

    /* Add new n-grams in chunks of 32, matching llama.cpp. */
    while ((int)s->i_last < ctx_len - s->n_match) {
        int batch_end = ctx_len - s->n_match;
        if (batch_end > (int)s->i_last + 32) batch_end = (int)s->i_last + 32;
        for (int p = (int)s->i_last; p < batch_end; p++)
            spec_ngram_add(s, ctx_tokens + p);
        s->i_last = (size_t)batch_end;
    }

    work = (int *)malloc((size_t)(s->n_match + s->n_max) * sizeof(int));
    if (!work) return 0;
    memcpy(work, ctx_tokens + ctx_len - s->n_match,
           (size_t)s->n_match * sizeof(int));

    int m = 0;
    for (int i = 0; i < s->n_max; i++) {
        int token = spec_ngram_get(s, work + i);
        if (token == SPEC_NGRAM_EMPTY) {
            if (i < s->n_min) { free(work); return 0; }
            m = i;
            break;
        }
        work[s->n_match + i] = token;
        m = i + 1;
        if (m >= s->n_max) break;
    }
    if (m < s->n_min) { free(work); return 0; }
    memcpy(draft_buf, work + s->n_match, (size_t)m * sizeof(int));
    ret = m;
    free(work);
    return ret;
}

void spec_ngram_accept(spec_ngram_t *s, int n_accepted, int n_drafted)
{
    if (!s) return;
    s->n_draft_last = (size_t)(n_drafted > 0 ? n_drafted : 0);
    if (n_drafted > 0) {
        double f_acc = (double)n_accepted / (double)n_drafted;
        if (f_acc < 0.25) {
            s->n_low++;
            if (s->n_low >= 5) {
                spec_ngram_reset(s);
                s->n_low = 0;
                s->i_last = 0;
            }
        } else {
            s->n_low = 0;
        }
    } else {
        s->n_low = 0;
    }
    if (s->entries && s->used * 4 > s->table_size) {
        spec_ngram_reset(s);
        s->i_last = 0;
    }
}

size_t spec_ngram_used(const spec_ngram_t *s)
{
    return s ? s->used : 0;
}

size_t spec_ngram_table_size(const spec_ngram_t *s)
{
    return s ? s->table_size : 0;
}