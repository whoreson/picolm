#include "sampler.h"
#include "tensor.h"  /* for softmax */
#include <math.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>

typedef struct { float prob; int index; } prob_index_t;
static int sample_sorted(sampler_t *s, prob_index_t *sorted, int k_limit);

/* ---- xorshift64 RNG ---- */

static uint64_t xorshift64(uint64_t *state) {
    uint64_t x = *state;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *state = x;
    return x;
}

static float rand_float(uint64_t *state) {
    return (float)(xorshift64(state) >> 11) / (float)(1ULL << 53);
}

/* ---- Comparison for sorting by probability (descending) ---- */

static int cmp_prob_desc(const void *a, const void *b) {
    float pa = ((const prob_index_t *)a)->prob;
    float pb = ((const prob_index_t *)b)->prob;
    if (pa > pb) return -1;
    if (pa < pb) return 1;
    return 0;
}

/* ---- Public API ---- */

/* Cap on how many entries a top-k DISABLED sample (top_k <= 0, i.e. llama.cpp's
 * "top-k off") selects. Verified against the retained probability mass below,
 * so this bounds the per-token cost without changing what gets sampled. */
#ifndef SAMPLER_TOPK_UNBOUNDED
#define SAMPLER_TOPK_UNBOUNDED 1024
#endif

/* Above this k the sorted-insertion selection loses to a plain qsort (the
 * in-place memmove grows with k), so fall back to the sort. */
#ifndef SAMPLER_SELECT_MAX_K
#define SAMPLER_SELECT_MAX_K 8192
#endif

void sampler_init(sampler_t *s, const sampling_params_t *p, uint64_t seed) {
    s->params        = p ? *p : sampling_params_default();
    s->rng_state     = seed ? seed : 42;
    s->history       = NULL;
    s->n_history     = 0;
    s->history_head  = 0;
    s->dry_ctx       = NULL;
    s->n_dry_ctx     = 0;
    s->cap_dry_ctx   = 0;
    s->dry_breaker   = NULL;
    s->dry_z         = NULL;
    s->dry_max       = NULL;
    s->dry_vocab     = 0;
}

void sampler_set_dry_breakers(sampler_t *s, const unsigned char *mask) {
    s->dry_breaker = mask;
}

static int dry_on(const sampler_t *s) {
    const sampling_params_t *p = &s->params;
    return p->dry_multiplier > 0.0f && p->dry_base > 1.0f && p->dry_penalty_last_n != 0;
}

/* Append to the uncapped DRY context (grows by doubling). */
static void dry_push(sampler_t *s, const int *tok, int n) {
    if (n <= 0) return;
    if (s->n_dry_ctx + n > s->cap_dry_ctx) {
        int cap = s->cap_dry_ctx ? s->cap_dry_ctx : 1024;
        while (cap < s->n_dry_ctx + n) cap *= 2;
        int *c = (int *)realloc(s->dry_ctx, (size_t)cap * sizeof(int));
        int *z = (int *)realloc(s->dry_z, (size_t)cap * sizeof(int));
        if (c) s->dry_ctx = c;
        if (z) s->dry_z = z;
        if (!c || !z) return;
        s->cap_dry_ctx = cap;
    }
    memcpy(s->dry_ctx + s->n_dry_ctx, tok, (size_t)n * sizeof(int));
    s->n_dry_ctx += n;
}

void sampler_free(sampler_t *s) {
    if (!s) return;
    free(s->history);
    s->history = NULL;
    s->n_history = 0;
    s->history_head = 0;
    free(s->dry_ctx); s->dry_ctx = NULL;
    free(s->dry_z);   s->dry_z = NULL;
    free(s->dry_max); s->dry_max = NULL;
    s->n_dry_ctx = s->cap_dry_ctx = s->dry_vocab = 0;
}

void sampler_init_simple(sampler_t *s, float temperature, float top_p, int top_k,
                         float min_p, uint64_t seed) {
    sampling_params_t p = sampling_params_default();
    p.temperature = temperature;
    p.top_p       = top_p;
    p.top_k       = top_k;
    p.min_p       = min_p;
    /* repeat_penalty/repeat_last_n keep their defaults (disabled), which is
     * what this signature always implied. */
    sampler_init(s, &p, seed);
}

void sampler_init_legacy(sampler_t *s, float temperature, float top_p, int top_k,
                         float min_p, uint64_t seed) {
    sampler_init_simple(s, temperature, top_p, top_k, min_p, seed);
}

void sampler_set_history(sampler_t *s, const int *tokens, int n_tokens) {
    s->n_history    = 0;
    s->history_head = 0;
    s->n_dry_ctx    = 0;
    if (!tokens || n_tokens <= 0) return;
    if (dry_on(s)) dry_push(s, tokens, n_tokens);
    if (!s->history) {
        s->history = (int *)malloc((size_t)SAMPLER_HISTORY_CAP * sizeof(int));
        if (!s->history) return;
    }
    if (n_tokens > SAMPLER_HISTORY_CAP) {
        tokens   += n_tokens - SAMPLER_HISTORY_CAP;   /* keep the tail */
        n_tokens  = SAMPLER_HISTORY_CAP;
    }
    memcpy(s->history, tokens, (size_t)n_tokens * sizeof(int));
    s->n_history    = n_tokens;
    s->history_head = n_tokens % SAMPLER_HISTORY_CAP;
}

/* Append a generated token to the history ring. */
static void history_push(sampler_t *s, int tok) {
    if (dry_on(s)) dry_push(s, &tok, 1);
    if (!s->history) {
        s->history = (int *)malloc((size_t)SAMPLER_HISTORY_CAP * sizeof(int));
        if (!s->history) return;
    }
    s->history[s->history_head] = tok;
    s->history_head = (s->history_head + 1) % SAMPLER_HISTORY_CAP;
    if (s->n_history < SAMPLER_HISTORY_CAP) s->n_history++;
}

sampling_params_t sampling_params_default(void) {
    sampling_params_t p = SAMPLING_DEFAULTS;
    return p;
}

int sampling_params_check(sampling_params_t *p) {
    if (!p) return -1;
    if (p->temperature != p->temperature || p->temperature < 0.0f) p->temperature = PICOLM_DEF_TEMPERATURE;
    if (p->top_p != p->top_p || p->top_p <= 0.0f)          p->top_p       = PICOLM_DEF_TOP_P;
    if (p->top_p > 1.0f)                                  p->top_p       = 1.0f;
    if (p->top_k < 0)                                     p->top_k       = 0;   /* 0 = disabled */
    if (p->min_p != p->min_p || p->min_p < 0.0f)           p->min_p       = 0.0f;
    if (p->min_p > 1.0f)                                  p->min_p       = 1.0f;
    if (p->repeat_penalty != p->repeat_penalty || p->repeat_penalty < 0.0f)
        p->repeat_penalty = PICOLM_DEF_REPEAT_PENALTY;
    if (p->repeat_last_n < 0)                             p->repeat_last_n = 0;
    if (p->dry_multiplier != p->dry_multiplier || p->dry_multiplier < 0.0f) p->dry_multiplier = 0.0f;
    if (p->dry_base != p->dry_base)                       p->dry_base = PICOLM_DEF_DRY_BASE;
    if (p->dry_allowed_length < 1)                        p->dry_allowed_length = 1;
    if (p->dry_penalty_last_n < -1)                       p->dry_penalty_last_n = -1;
    return 0;
}

/* Repetition penalty on RAW LOGITS, in llama.cpp's order and sign convention.
 * Runs BEFORE softmax so it composes with top_k/top_p/min_p exactly as users
 * expect from llama.cpp (and as the response's generation_settings claims).
 *
 * The academic version divides unconditionally; that makes tokens with
 * NEGATIVE logits MORE likely, so llama.cpp multiplies instead -- same fix
 * here. Frequency/presence terms are not exposed yet, but `count` is already
 * accumulated for both, so adding them is a two-line change. */
static void apply_repeat_penalty(sampler_t *s, float *logits, int vocab_size) {
    const sampling_params_t *p = &s->params;
    if (p->repeat_last_n <= 0 || s->n_history <= 0 || !s->history) return;
    if (p->repeat_penalty == 1.0f) return;        /* disabled */

    int n = p->repeat_last_n;
    if (n > s->n_history) n = s->n_history;
    if (n > SAMPLER_HISTORY_CAP) n = SAMPLER_HISTORY_CAP;

    /* Walk the newest n entries of the ring, oldest first. Each DISTINCT token
     * is penalised once (llama.cpp multiplies/divides by penalty_repeat and
     * keeps a per-token count only for the freq/presence terms, which are not
     * exposed yet). A small stack buffer of already-seen tokens avoids a
     * vocab-sized map; repeat_last_n is small (64 by default). */
    for (int i = 0; i < n; i++) {
        int idx   = (s->history_head - n + i + SAMPLER_HISTORY_CAP * 2) % SAMPLER_HISTORY_CAP;
        int tok   = s->history[idx];
        if (tok < 0 || tok >= vocab_size) continue;

        /* Already handled this token earlier in the window? */
        int seen = 0;
        for (int j = 0; j < i; j++) {
            int jdx = (s->history_head - n + j + SAMPLER_HISTORY_CAP * 2) % SAMPLER_HISTORY_CAP;
            if (s->history[jdx] == tok) { seen = 1; break; }
        }
        if (seen) continue;

        float *l = &logits[tok];
        if (*l <= 0.0f) *l *= p->repeat_penalty;
        else            *l /= p->repeat_penalty;
    }
}

/* DRY penalty on RAW LOGITS, after the repeat penalty (llama.cpp order).
 * Same algorithm as llama.cpp's llama_sampler_dry_apply:
 *  1. rep_limit = tokens at the end of the context before the most recent
 *     breaker; a repeat can never reach back past it (0 = last token is a
 *     breaker, so nothing is penalised).
 *  2. Z-algorithm over the reversed window: z[j] = how many tokens ending at
 *     position end-j match the context's own suffix. The token that FOLLOWED
 *     that earlier occurrence would continue the repeat, so it is recorded
 *     with the match length.
 *  3. Each recorded token (except breaker tokens themselves) loses
 *     multiplier * base^(len - allowed_length), exponent capped so the result
 *     stays finite. */
static void apply_dry(sampler_t *s, float *logits, int vocab_size) {
    const sampling_params_t *p = &s->params;
    if (!dry_on(s) || s->n_dry_ctx < 2 || !s->dry_ctx || !s->dry_z) return;
    if (!s->dry_max || s->dry_vocab != vocab_size) {
        free(s->dry_max);
        s->dry_max = (int *)calloc((size_t)vocab_size, sizeof(int));
        s->dry_vocab = s->dry_max ? vocab_size : 0;
        if (!s->dry_max) return;
    }
    int N = s->n_dry_ctx;
    if (p->dry_penalty_last_n > 0 && p->dry_penalty_last_n < N) N = p->dry_penalty_last_n;
    if (N < 2) return;
    const int *w = s->dry_ctx + (s->n_dry_ctx - N);   /* window, oldest first */
    const unsigned char *brk = s->dry_breaker;
    #define DRY_R(j) w[N - 1 - (j)]                   /* reversed view */

    int rep_limit = 0;
    for (int j = 0; j < N; j++) {
        int t = DRY_R(j);
        if (brk && t >= 0 && t < vocab_size && brk[t]) break;
        rep_limit++;
    }
    if (rep_limit < p->dry_allowed_length) return;

    /* Z-algorithm on the reversed window, lengths capped at rep_limit. */
    int *z = s->dry_z;
    z[0] = N;
    int l = 0, r = 0;
    for (int j = 1; j < N; j++) {
        int k = 0;
        if (j < r) { k = r - j; if (z[j - l] < k) k = z[j - l]; }
        while (j + k < N && DRY_R(k) == DRY_R(j + k)) k++;
        z[j] = k;
        if (j + k > r) { l = j; r = j + k; }
    }

    /* j = 1..N-1: the occurrence ending at position N-1-j is followed by
     * w[N-j] = DRY_R(j-1). */
    int n_touch = 0;
    for (int j = 1; j < N; j++) {
        int len = z[j] < rep_limit ? z[j] : rep_limit;
        if (len < p->dry_allowed_length) continue;
        int t = DRY_R(j - 1);
        if (t < 0 || t >= vocab_size) continue;
        if (s->dry_max[t] == 0) {
            /* Record t: z[0..j-2] are no longer needed, so the front of z
             * doubles as the list of touched tokens (n_touch <= j-1). */
            z[n_touch++] = t;
        }
        if (len > s->dry_max[t]) s->dry_max[t] = len;
    }

    int max_exp = 0;
    if (p->dry_base > 1.000001f) max_exp = (int)(88.7228391f / logf(p->dry_base));
    for (int i = 0; i < n_touch; i++) {
        int t = z[i];
        int len = s->dry_max[t];
        s->dry_max[t] = 0;
        if (brk && brk[t]) continue;              /* never penalise a breaker */
        int e = len - p->dry_allowed_length;
        if (max_exp > 0 && e > max_exp) e = max_exp;
        logits[t] -= p->dry_multiplier * powf(p->dry_base, (float)e);
    }
    #undef DRY_R
}

/* Steps 4-7 of sampler_sample on a list sorted by probability (descending),
 * already cut to top-k: top-p, min-p, temperature, draw. */
static int sample_sorted(sampler_t *s, prob_index_t *sorted, int k_limit) {
    const sampling_params_t *p = &s->params;
    /* 4. Apply top-p: find cutoff where cumulative >= top_p (within top-k) */
    float cum = 0.0f;
    int cutoff = 0;
    for (int i = 0; i < k_limit; i++) {
        cum += sorted[i].prob;
        cutoff = i + 1;
        if (cum >= p->top_p) break;
    }

    /* 5. Apply min_p: remove tokens with prob < min_p * max_prob */
    if (p->min_p > 0.0f && cutoff > 1) {
        float min_threshold = p->min_p * sorted[0].prob;
        int new_cutoff = 0;
        for (int i = 0; i < cutoff; i++) {
            if (sorted[i].prob >= min_threshold) {
                new_cutoff = i + 1;
            }
        }
        cutoff = new_cutoff;
        if (cutoff == 0) cutoff = 1; /* keep at least top token */
    }

    /* 6. Apply temperature: scale to p^(1/T), renormalize */
    float inv_temp = 1.0f / p->temperature;
    float sum_scaled = 0.0f;
    for (int i = 0; i < cutoff; i++) {
        sorted[i].prob = powf(sorted[i].prob, inv_temp);
        sum_scaled += sorted[i].prob;
    }
    if (sum_scaled > 0.0f) {
        float inv_sum = 1.0f / sum_scaled;
        for (int i = 0; i < cutoff; i++) {
            sorted[i].prob *= inv_sum;
        }
    }

    /* 7. Sample */
    float r = rand_float(&s->rng_state);
    float acc = 0.0f;
    int result = sorted[0].index;
    for (int i = 0; i < cutoff; i++) {
        acc += sorted[i].prob;
        if (acc > r) {
            result = sorted[i].index;
            break;
        }
    }

    return result;
}

/* llama.cpp order: penalties;dry;top_n_sigma;top_k;typ_p;top_p;min_p;xtc;temperature
   PicoLM implements: penalties -> top_k -> top_p -> min_p -> temperature -> sample */
int sampler_sample(sampler_t *s, float *logits, int vocab_size) {
    const sampling_params_t *p = &s->params;

    /* 0. Repetition penalty, on raw logits, before anything else. */
    apply_repeat_penalty(s, logits, vocab_size);
    apply_dry(s, logits, vocab_size);

    /* Greedy (temperature 0) */
    if (p->temperature <= 0.0f) {
        int best = 0;
        for (int i = 1; i < vocab_size; i++) {
            if (logits[i] > logits[best]) best = i;
        }
        history_push(s, best);
        return best;
    }

    /* 1. Softmax on raw logits */
    softmax(logits, vocab_size);

    /* 2. Top-k (if requested) by partial selection, else a full sort.
     *
     * This used to qsort the whole vocabulary every token: 154880 elements for
     * GLM-5, i.e. a malloc plus ~2.6M comparisons per token, and profiler showed
     * cmp_prob_desc + msort_with_tmp at 8.5% of the main thread during decode
     * (5.74% + 2.79%). Only the first `k_limit` entries are ever read, so a
     * partial selection is enough -- and it also lets the buffer be sized to
     * k_limit instead of the vocabulary.
     *
     * Selection: repeatedly take the max of the remaining range and swap it into
     * place. O(vocab * k) copies of a float compare, no function-pointer
     * indirection per comparison, no cache-hostile full sort. With the default
     * top_k = 40 that is 40 linear scans instead of a sort. Order among equal
     * probabilities can differ from qsort's, so outputs are only identical for
     * distinct probabilities; logits after softmax are effectively never tied.
     *
     * top_k <= 0 means "top-k DISABLED" (llama.cpp semantics -- and exactly
     * what a client sending `"top_k":0` asks for; llama.cpp's own default
     * request body does that). Keeping a CAP for that case is a large win:
     * the full sort costs ~35 ms/token on the 27B's 248,320-token vocabulary,
     * which was 42% of the token time and dropped the HTTP server from 19.7 to
     * 11.9 tok/s with the GPU 40% idle -- the server looked ~35% slower than
     * the CLI simply because the CLI's default top_k = 40 takes the cheap path.
     *
     * SAMPLER_TOPK_UNBOUNDED is only used when the retained mass still covers
     * top_p; otherwise the full sort below runs (correct, and cheap to detect).
     * Real LM logits are peaked enough that the cap holds in practice, but the
     * check makes that a measurement rather than an assumption. */
    /* 2a. min_p fast path. Nothing below min_p * p_max survives step 5 no
     * matter what top-k and top-p keep, so when min_p is set the candidates
     * are exactly {i : p_i >= min_p * p_max}: one pass to find p_max, one to
     * collect, then a sort of a few dozen entries. With top-k off (top_k 0,
     * what text-completion clients usually send) the general path below kept
     * a sorted 1024-entry list over the whole vocabulary: ~8 ms a token on a
     * 131K vocabulary, 20% of a 24B model's decode on a V100. Steps 3-7 then
     * run unchanged on the same sorted list, so the result is the same. */
    if (p->min_p > 0.0f) {
        float pmax = 0.0f;
        for (int i = 0; i < vocab_size; i++) if (logits[i] > pmax) pmax = logits[i];
        float thr = p->min_p * pmax;
        int nc = 0;
        for (int i = 0; i < vocab_size; i++) nc += logits[i] >= thr;
        if (nc > 0 && nc <= SAMPLER_SELECT_MAX_K) {
            prob_index_t *c = (prob_index_t *)malloc((size_t)nc * sizeof(prob_index_t));
            if (c) {
                int m = 0;
                for (int i = 0; i < vocab_size; i++)
                    if (logits[i] >= thr) { c[m].prob = logits[i]; c[m].index = i; m++; }
                qsort(c, (size_t)m, sizeof(prob_index_t), cmp_prob_desc);
                int kl = (p->top_k > 0 && p->top_k < m) ? p->top_k : m;
                int r = sample_sorted(s, c, kl);
                free(c);
                history_push(s, r);
                return r;
            }
        }
    }

    int want_k = (p->top_k > 0 && p->top_k < vocab_size) ? p->top_k : SAMPLER_TOPK_UNBOUNDED;
    if (want_k > vocab_size) want_k = vocab_size;
    /* The selection below keeps a sorted k-element list, so it must stay cheap:
     * with k near vocab_size the memmove inside the k-array dominates. Above
     * this bound the plain qsort is both faster and exactly equivalent. */
    int use_partial = want_k <= SAMPLER_SELECT_MAX_K;

    int k_limit = use_partial ? want_k : vocab_size;
    prob_index_t *sorted = (prob_index_t *)malloc((size_t)k_limit * sizeof(prob_index_t));
    if (!sorted) return 0;
    if (use_partial) {
        /* Single linear pass over the vocabulary, keeping the best `want_k` in
         * descending order: for each entry that beats the current k-th largest,
         * binary-search its slot and memmove once. O(vocab) in the common case,
         * O(vocab*log k) worst. NOT k repeated full scans of the vocabulary:
         * that is O(vocab*k) = 250M+ ops at k=1024 and measured 397 ms/token. */
        int n = 0;
        float vmin = -1e38f;            /* sorted[n-1].prob once n == want_k */
        for (int j = 0; j < vocab_size; j++) {
            float v = logits[j];
            if (n == want_k && v <= vmin) continue;
            int lo = 0, hi = n;
            while (lo < hi) {
                int mid = (lo + hi) >> 1;
                if (sorted[mid].prob >= v) lo = mid + 1; else hi = mid;
            }
            if (n < want_k) n++;
            if (lo < n - 1)
                memmove(&sorted[lo + 1], &sorted[lo], (size_t)(n - 1 - lo) * sizeof(prob_index_t));
            sorted[lo].prob  = v;
            sorted[lo].index = j;
            if (n == want_k) vmin = sorted[n - 1].prob;
        }
        k_limit = n;

        /* If top-k is disabled, top_p is applied over the FULL vocabulary, so
         * a cap is only safe when the retained entries cover it. Verify, and
         * fall back to the full sort otherwise (flat/untrained logits). */
        if (p->top_k <= 0 && k_limit < vocab_size) {
            double kept = 0.0;
            for (int i = 0; i < k_limit; i++) kept += (double)sorted[i].prob;
            if (kept + 1e-6 < (double)p->top_p) use_partial = 0;
        }
        if (!use_partial) { free(sorted); sorted = NULL; }
    }
    if (!use_partial) {
        k_limit = vocab_size;
        sorted = (prob_index_t *)malloc((size_t)k_limit * sizeof(prob_index_t));
        if (!sorted) return 0;
        /* Full sort: O(vocab * log vocab). */
        for (int i = 0; i < vocab_size; i++) {
            sorted[i].prob  = logits[i];
            sorted[i].index = i;

        }
        qsort(sorted, (size_t)vocab_size, sizeof(prob_index_t), cmp_prob_desc);
    }

    /* 3. Apply top-k: already restricted above (k_limit entries in sorted[]). */

    int result = sample_sorted(s, sorted, k_limit);
    free(sorted);
    history_push(s, result);
    return result;
}
