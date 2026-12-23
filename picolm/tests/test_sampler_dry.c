/* DRY sampler check: sampler_sample's logit changes vs a brute-force
 * reference of llama.cpp's DRY rule, on random contexts with many repeats.
 * Build: make test-sampler-dry */
#include "../sampler.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void softmax(float *x, int n) {   /* not reached: greedy path only */
    float m = x[0], s = 0;
    for (int i = 1; i < n; i++) if (x[i] > m) m = x[i];
    for (int i = 0; i < n; i++) { x[i] = expf(x[i] - m); s += x[i]; }
    for (int i = 0; i < n; i++) x[i] /= s;
}

/* Reference: for each earlier position e, the length of the longest run
 * ending at e equal to the context suffix, capped at the breaker-free tail;
 * the token after e takes the max such length. */
static void ref_dry(const int *ctx, int n, const unsigned char *brk, const sampling_params_t *p,
                    int V, float *delta) {
    memset(delta, 0, (size_t)V * sizeof(float));
    int N = n;
    if (p->dry_penalty_last_n > 0 && p->dry_penalty_last_n < N) N = p->dry_penalty_last_n;
    const int *w = ctx + (n - N);
    int lim = 0;
    while (lim < N && !(brk && brk[w[N - 1 - lim]])) lim++;
    if (lim < p->dry_allowed_length) return;
    int *best = calloc((size_t)V, sizeof(int));
    for (int e = 0; e < N - 1; e++) {
        int k = 0;
        while (k <= e && w[e - k] == w[N - 1 - k]) k++;
        if (k > lim) k = lim;
        if (k >= p->dry_allowed_length && k > best[w[e + 1]]) best[w[e + 1]] = k;
    }
    int max_exp = (int)(88.7228391f / logf(p->dry_base));
    for (int t = 0; t < V; t++) {
        if (!best[t] || (brk && brk[t])) continue;
        int x = best[t] - p->dry_allowed_length;
        if (x > max_exp) x = max_exp;
        delta[t] = -p->dry_multiplier * powf(p->dry_base, (float)x);
    }
    free(best);
}

static int check(const int *ctx, int n, const unsigned char *brk, sampling_params_t p, int V, const char *name) {
    float *lg = calloc((size_t)V, sizeof(float)), *ref = calloc((size_t)V, sizeof(float));
    for (int i = 0; i < V; i++) lg[i] = 0.001f * (float)i;   /* distinct, so greedy is defined */
    sampler_t s;
    sampler_init(&s, &p, 1);
    sampler_set_dry_breakers(&s, brk);
    sampler_set_history(&s, ctx, n);
    sampler_sample(&s, lg, V);
    ref_dry(ctx, n, brk, &p, V, ref);
    int bad = 0;
    for (int i = 0; i < V; i++) {
        float got = lg[i] - 0.001f * (float)i;
        if (fabsf(got - ref[i]) > 1e-4f * (1.0f + fabsf(ref[i]))) {
            if (bad < 3) fprintf(stderr, "%s: token %d got %g want %g\n", name, i, got, ref[i]);
            bad++;
        }
    }
    sampler_free(&s);
    free(lg); free(ref);
    return bad;
}

int main(void) {
    sampling_params_t p = sampling_params_default();
    p.temperature = 0.0f;
    p.dry_multiplier = 0.8f; p.dry_base = 1.75f; p.dry_allowed_length = 2; p.dry_penalty_last_n = -1;
    int fails = 0;

    /* Hand case: 1 2 3 4 1 2 3 -> next 4 continues a 3-token repeat:
     * penalty 0.8 * 1.75^(3-2) = 1.4. */
    { int c[] = {1, 2, 3, 4, 1, 2, 3};
      float lg[8] = {0};
      sampler_t s; sampler_init(&s, &p, 1); sampler_set_history(&s, c, 7); sampler_sample(&s, lg, 8);
      if (fabsf(lg[4] + 1.4f) > 1e-5f || lg[1] != 0.0f) { fprintf(stderr, "hand: lg[4]=%g lg[1]=%g\n", lg[4], lg[1]); fails++; }
      /* breaker 2 in the tail limits the repeat to "3" (1 token < 2): no penalty */
      unsigned char b[8] = {0}; b[2] = 1;
      float lg2[8] = {0};
      sampler_init(&s, &p, 1); sampler_set_dry_breakers(&s, b); sampler_set_history(&s, c, 7); sampler_sample(&s, lg2, 8);
      if (lg2[4] != 0.0f) { fprintf(stderr, "hand breaker: lg[4]=%g\n", lg2[4]); fails++; }
      sampler_free(&s); }

    /* DRY off: no change. */
    { sampling_params_t q = p; q.dry_multiplier = 0.0f;
      int c[] = {1, 2, 1, 2, 1, 2}; float lg[4] = {0};
      sampler_t s; sampler_init(&s, &q, 1); sampler_set_history(&s, c, 6); sampler_sample(&s, lg, 4);
      if (lg[1] != 0.0f) { fprintf(stderr, "off: lg[1]=%g\n", lg[1]); fails++; }
      sampler_free(&s); }

    srand(7);
    for (int trial = 0; trial < 400; trial++) {
        int V = 3 + rand() % 12, n = 2 + rand() % 400;
        int *ctx = malloc((size_t)n * sizeof(int));
        int period = 1 + rand() % 9;
        for (int i = 0; i < n; i++) ctx[i] = (rand() % 4) ? ctx[i >= period ? i - period : 0] * (i >= period) + (i < period ? rand() % V : 0) : rand() % V;
        unsigned char *brk = calloc((size_t)V, 1);
        int use_brk = trial % 3;
        if (use_brk) for (int t = 0; t < V; t++) brk[t] = (rand() % 6) == 0;
        sampling_params_t q = p;
        q.dry_allowed_length = 1 + rand() % 4;
        q.dry_penalty_last_n = (trial % 4 == 0) ? 1 + rand() % n : -1;
        q.dry_base = (trial % 5 == 0) ? 3.0f : 1.75f;   /* exercises the exponent cap on long repeats */
        char name[32]; snprintf(name, sizeof name, "trial %d", trial);
        fails += check(ctx, n, use_brk ? brk : NULL, q, V, name) ? 1 : 0;
        free(ctx); free(brk);
    }

    /* Generated tokens join the context: sample twice, second call sees the first. */
    { int c[] = {5, 6, 7, 5, 6};
      sampling_params_t q = p;
      float lg[9] = {0}; lg[8] = 10.0f;               /* greedy picks 8 */
      sampler_t s; sampler_init(&s, &q, 1); sampler_set_history(&s, c, 5);
      int t1 = sampler_sample(&s, lg, 9);              /* ctx now 5 6 7 5 6 8 */
      float lg2[9] = {0};
      sampler_sample(&s, lg2, 9);
      if (t1 != 8 || lg2[7] != 0.0f) { fprintf(stderr, "append: t1=%d lg2[7]=%g\n", t1, lg2[7]); fails++; }
      sampler_free(&s); }

    printf(fails ? "test_sampler_dry: %d FAILED\n" : "test_sampler_dry: all passed\n", fails);
    return fails != 0;
}
