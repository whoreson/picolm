/* ================================================================
 * Daughter (EIM1) forward pass
 *
 * A 640K-parameter character-level Chinese poetry transformer, extracted
 * from the HTML of OpenAI's public "daughter poetry sampler" page (the
 * model behind the "Surprising agent behavior in EIM1" report). The
 * reference implementation is daughter.py (PyTorch port of the page's
 * JavaScript); this file follows it operation-for-operation.
 *
 * Architecture (config.json: vocab 384, width 128, period 128, heads 2,
 * layers 2):
 *
 *   embed[t]   = (input.word   + input.meaning  @ descriptors)[:, t]
 *   unembed[v] = (output.word  + output.meaning @ descriptors)[:, v]
 *   x = embed[window]
 *   per layer (2x):
 *     h = rmsnorm(x)                      # gainless, eps 1e-6
 *     per head i (2x):
 *       q = h @ Wq.T;  k = h @ Wk.T
 *       # the FIRST HALF of a key comes from the PREVIOUS character:
 *       k[:, :half] = shift_right_by_one(k[:, :half])   (pad 0 at pos 0)
 *       scores = q @ k.T / sqrt(width) + position.i[:T,:T]
 *       attn   = softmax(causal(scores)) @ (h @ Wv.T) @ Wo.T
 *     x += attn
 *     x += relu(rmsnorm(x) @ Wfirst.T) @ Wsecond.T
 *   x = rmsnorm(x)
 *   logits = x @ unembed.T + bias[:T]     # bias is [period, vocab]:
 *                                         # a per-WINDOW-POSITION bias
 *   # copy mechanism: a joint softmax over [logits, pointer_scores] (2V),
 *   # split back, and the copy half scattered onto the context token ids:
 *   p = softmax(...)[0:V] + scatter(copy, window_ids)
 *   return log(p)                         # token 1 (unknown char) banned
 *
 * The pointer head (position.2) uses the SAME shifted-key trick.
 *
 * NO KV CACHE: the reference recomputes the whole window every step and
 * so do we. The window follows the sampler's _push(): once it reaches
 * `period` (128) tokens, it keeps the last period/2 (64) and continues,
 * so the window is always a suffix of the generation history. Positions
 * (and the position-bias rows) are WINDOW-relative. The per-call cost is
 * O(period^2) attention on a 128-wide model -- microseconds.
 *
 * Weights arrive as F32 safetensors, so every matmul runs the F32 path.
 * The [width, vocab] embedding matrices are transposed once at first use
 * into row-major [vocab, width] tables (embed/unembed in the state).
 *
 * See /data4/work/notes/picolm/daughter_eim1.md for the derivation.
 * ================================================================ */

#include "model.h"
#include "tensor.h"
#include "quant.h"
#include "model_internal.h"
#include <math.h>
#include <stdio.h>
#include <string.h>
#include <stdlib.h>

#define DAUGHTER_PERIOD 128   /* config "period": hard context window */
#define DAUGHTER_KEEP   64    /* when full, keep the last half */

/* Lazily built derived tables + scratch, allocated on first use. */
int daughter_state_ensure(model_t *m) {
    daughter_state_t *ds = &m->state.daughter;
    if (ds->ready) return 1;
    const model_config_t *c = &m->config;
    const daughter_weights_t *dw = &m->weights.daughter;
    const int W = c->n_embd;
    const int V = c->vocab_size;

    ds->embed   = (float *)malloc((size_t)V * W * sizeof(float));
    ds->unembed = (float *)malloc((size_t)V * W * sizeof(float));
    if (!ds->embed || !ds->unembed) return 0;

    /* Transpose + fold the "meaning" projection once:
     *   embed[t*W+i]   = input_word[i*V+t]   + sum_j input_meaning[i*W+j] * descriptors[j*V+t]
     *   unembed[t*W+i] = output_word[i*V+t]  + sum_j output_meaning[i*W+j] * descriptors[j*V+t]
     * (input_word is [W, V] row-major; the reference transposes the SUM,
     * so column t of the sum is row t of the table we build.) */
    const float *iw = (const float *)dw->input_word;
    const float *im = (const float *)dw->input_meaning;
    const float *ow = (const float *)dw->output_word;
    const float *om = (const float *)dw->output_meaning;
    const float *de = (const float *)dw->descriptors;
    if (!iw || !im || !ow || !om || !de) return 0;
    for (int t = 0; t < V; t++) {
        for (int i = 0; i < W; i++) {
            float e = iw[(size_t)i * V + t];
            float u = ow[(size_t)i * V + t];
            const float *imrow = im + (size_t)i * W;
            const float *omrow = om + (size_t)i * W;
            float se = 0.0f, su = 0.0f;
            for (int j = 0; j < W; j++) {
                float dj = de[(size_t)j * V + t];
                se += imrow[j] * dj;
                su += omrow[j] * dj;
            }
            ds->embed[t * W + i]   = e + se;
            ds->unembed[t * W + i] = u + su;
        }
    }

    memset(ds->win, 0, sizeof(ds->win));
    ds->win_len = 0;
    ds->ready = 1;
    return 1;
}

void daughter_state_free(model_t *m) {
    if (!m) return;
    daughter_state_t *ds = &m->state.daughter;
    free(ds->arena);   ds->arena = NULL;   /* scratch: allocated lazily on first forward */
    if (!ds->ready) return;
    free(ds->embed);   ds->embed = NULL;
    free(ds->unembed); ds->unembed = NULL;
    ds->win_len = 0;
    ds->ready = 0;
}

/* Gainless RMS norm over one [W] vector: x / sqrt(mean(x^2) + 1e-6) */
static void daughter_rmsnorm(float *out, const float *x, int W) {
    float ss = 0.0f;
    for (int i = 0; i < W; i++) ss += x[i] * x[i];
    float s = 1.0f / sqrtf(ss / (float)W + 1e-6f);
    for (int i = 0; i < W; i++) out[i] = x[i] * s;
}

/* One decode step. `pos` is advisory (the caller's position counter); the
 * window state inside ds is authoritative, matching the reference sampler
 * whose window is a suffix of the history with reference _push() semantics.
 * Returns log((p + copy)[window]) with token 1 (the unknown-character slot)
 * banned to -inf, i.e. exactly the distribution daughter.py generates from. */
float *model_forward_daughter(model_t *m, int token, int pos) {
    (void)pos;
    const model_config_t *c = &m->config;
    const daughter_weights_t *dw = &m->weights.daughter;
    daughter_state_t *ds = &m->state.daughter;
    run_state_t *s = &m->state;

    if (!daughter_state_ensure(m)) {
        fprintf(stderr, "ERROR: daughter_state_ensure failed\n");
        return NULL;
    }

    const int W = c->n_embd;        /* width (128) */
    const int V = c->vocab_size;    /* vocab (384) */
    const int H = c->n_heads;       /* heads per layer (2) */
    const int L = c->n_layers;      /* layers (2) */
    const int half = W / 2;
    const float attn_div = 1.0f / sqrtf((float)W);

    /* ---- window push (reference _push) ---- */
    if (ds->win_len == DAUGHTER_PERIOD) {
        memmove(ds->win, ds->win + DAUGHTER_KEEP,
                (size_t)DAUGHTER_KEEP * sizeof(int));
        ds->win_len = DAUGHTER_KEEP;
    }
    ds->win[ds->win_len++] = token;

    const int T = ds->win_len;
    const int *ids = ds->win;

    /* ---- scratch: a dedicated arena (9 [T][W] buffers + [T][T] scores +
     * V+T joint-softmax scratch; T*W = 128*128 = 16K floats each -- far too
     * big to borrow from the run-state single-token buffers). */
    float *arena = ds->arena;
    if (!arena) {
        size_t nfloats = (size_t)9 * DAUGHTER_PERIOD * W
                       + (size_t)DAUGHTER_PERIOD * DAUGHTER_PERIOD
                       + (size_t)V + DAUGHTER_PERIOD;
        arena = (float *)malloc(nfloats * sizeof(float));
        if (!arena) { fprintf(stderr, "ERROR: daughter arena\n"); return NULL; }
        ds->arena = arena;
    }
    float *x   = arena;
    float *h   = x   + (size_t)DAUGHTER_PERIOD * W;
    float *q   = h   + (size_t)DAUGHTER_PERIOD * W;
    float *k   = q   + (size_t)DAUGHTER_PERIOD * W;
    float *ks  = k   + (size_t)DAUGHTER_PERIOD * W;
    float *v   = ks  + (size_t)DAUGHTER_PERIOD * W;
    float *ao  = v   + (size_t)DAUGHTER_PERIOD * W;
    float *act = ao  + (size_t)DAUGHTER_PERIOD * W;
    float *x2  = act + (size_t)DAUGHTER_PERIOD * W;
    float *sc  = x2  + (size_t)DAUGHTER_PERIOD * W;
    float *scratch = sc + (size_t)DAUGHTER_PERIOD * DAUGHTER_PERIOD;

    /* ---- embedding lookup ---- */
    for (int t = 0; t < T; t++)
        memcpy(x + (size_t)t * W, ds->embed + (size_t)ids[t] * W, (size_t)W * sizeof(float));

    if (getenv("PICOLM_DAUGHTER_DBG")) {
        fprintf(stderr, "[DAUGHTER-emb] T=%d tok=%d x_last[0..3]=%.5f %.5f %.5f %.5f\n",
                T, token, x[(size_t)(T-1)*W+0], x[(size_t)(T-1)*W+1],
                x[(size_t)(T-1)*W+2], x[(size_t)(T-1)*W+3]);
    }

    /* ---- transformer blocks ---- */
    for (int l = 0; l < L; l++) {
        const daughter_layer_t *lw = &dw->layer[l];

        for (int t = 0; t < T; t++)
            daughter_rmsnorm(h + (size_t)t * W, x + (size_t)t * W, W);

        for (int hd = 0; hd < H; hd++) {
            memset(ao, 0, (size_t)T * W * sizeof(float));
            /* q, k, v: full-width projections of h for this head */
            matmul_batch(q, h, T, lw->q[hd], W, W, lw->type_q[hd]);
            matmul_batch(k, h, T, lw->k[hd], W, W, lw->type_k[hd]);
            matmul_batch(v, h, T, lw->v[hd], W, W, lw->type_v[hd]);

            /* key shift: ks[t] = [k[t-1][:half], k[t][half:]], ks[0][:half]=0 */
            for (int t = 0; t < T; t++) {
                for (int i = 0; i < half; i++)
                    ks[(size_t)t * W + i] = (t > 0) ? k[(size_t)(t-1) * W + i] : 0.0f;
                for (int i = half; i < W; i++)
                    ks[(size_t)t * W + i] = k[(size_t)t * W + i];
            }

            /* scores + softmax + weighted sum of v (causal, in-window) */
            const float *pbias = (const float *)dw->pos[hd];
            for (int t = 0; t < T; t++) {
                const float *qt = q + (size_t)t * W;
                float maxs = -1e30f;
                for (int u = 0; u <= t; u++) {
                    const float *ku = ks + (size_t)u * W;
                    float dot = 0.0f;
                    for (int i = 0; i < W; i++) dot += qt[i] * ku[i];
                    float scv = dot * attn_div + pbias[(size_t)t * DAUGHTER_PERIOD + u];
                    sc[(size_t)t * DAUGHTER_PERIOD + u] = scv;
                    if (scv > maxs) maxs = scv;
                }
                float sum = 0.0f;
                for (int u = 0; u <= t; u++) {
                    float e = expf(sc[(size_t)t * DAUGHTER_PERIOD + u] - maxs);
                    sc[(size_t)t * DAUGHTER_PERIOD + u] = e;
                    sum += e;
                }
                float inv = 1.0f / sum;
                /* ao[t] += sum_u a[t][u] * v[u] */
                float *out = ao + (size_t)t * W;
                for (int u = 0; u <= t; u++) {
                    float a = sc[(size_t)t * DAUGHTER_PERIOD + u] * inv;
                    if (a == 0.0f) continue;
                    const float *vu = v + (size_t)u * W;
                    for (int i = 0; i < W; i++) out[i] += a * vu[i];
                }
            }
            /* o-projection, accumulated into the attention addend */
            matmul_batch(x2, ao, T, lw->o[hd], W, W, lw->type_o[hd]);
            for (int t = 0; t < T; t++)
                for (int i = 0; i < W; i++)
                    x[(size_t)t * W + i] += x2[(size_t)t * W + i];
        }

        /* ---- MLP: relu(rmsnorm(x) @ f1.T) @ f2.T ---- */
        for (int t = 0; t < T; t++)
            daughter_rmsnorm(h + (size_t)t * W, x + (size_t)t * W, W);
        matmul_batch(act, h, T, lw->f1, W, W, lw->type_f1);
        for (size_t i = 0; i < (size_t)T * W; i++)
            if (act[i] < 0.0f) act[i] = 0.0f;
        matmul_batch(x2, act, T, lw->f2, W, W, lw->type_f2);
        for (size_t i = 0; i < (size_t)T * W; i++)
            x[i] += x2[i];
    }

    /* ---- final norm (ALL positions: the pointer head scores the normed
 * stream, exactly like the layer-internal attention) ---- */
    for (int t = 0; t < T; t++)
        daughter_rmsnorm(h + (size_t)t * W, x + (size_t)t * W, W);

    const float *bias_row = (const float *)dw->bias
                          + (size_t)(T - 1) * V;
    /* pointer head: q/k of the final normed x, with the same key shift.
     * The pointer weights live at layer[L] (one past the last block).
     * NOTE: pq aliases q[0] and pk aliases k[0] -- safe, because the
     * layer attention finished with those buffers and the pointer head
     * re-derives both from the final normed h. */
    float *pq = q;   /* reuse: [W] (query of the last position) */
    float *pk = k;   /* reuse: [T][W] raw pointer keys */
    const float *pp = (const float *)dw->pos[H];   /* position.{heads} */
    {
        const daughter_layer_t *pw = &dw->layer[L];
        matmul(pq, h + (size_t)(T - 1) * W, pw->q[0], W, W, pw->type_q[0]);
        matmul_batch(pk, h, T, pw->k[0], W, W, pw->type_k[0]);
        for (int t = 0; t < T; t++) {
            for (int i = 0; i < half; i++)
                ks[(size_t)t * W + i] = (t > 0) ? pk[(size_t)(t-1) * W + i] : 0.0f;
            for (int i = half; i < W; i++)
                ks[(size_t)t * W + i] = pk[(size_t)t * W + i];
        }
    }

    /* joint softmax over [logits ; pointer scores] -- the reference
 * concatenates logits[t] (V) with ptr[t] (T) PER POSITION, so the softmax
 * denominator at the last position is over V+T values. */
    float maxs = -1e30f;
    float *lg = scratch;              /* [V] raw logits */
    float *ps = scratch + V;          /* [T] raw pointer scores */
    float *h_last = h + (size_t)(T - 1) * W;  /* final normed x at the last position */
    for (int vv = 0; vv < V; vv++) {
        float acc = 0.0f;
        const float *ur = ds->unembed + (size_t)vv * W;
        for (int i = 0; i < W; i++) acc += ur[i] * h_last[i];
        lg[vv] = acc + bias_row[vv];
        if (lg[vv] > maxs) maxs = lg[vv];
    }
    for (int t = 0; t < T; t++) {
        const float *kt = ks + (size_t)t * W;
        float dot = 0.0f;
        for (int i = 0; i < W; i++) dot += pq[i] * kt[i];
        float scv = dot * attn_div + pp[(size_t)(T - 1) * DAUGHTER_PERIOD + t];
        ps[t] = scv;
        if (scv > maxs) maxs = scv;
    }
    float sum = 0.0f;
    for (int vv = 0; vv < V; vv++) { float e = expf(lg[vv] - maxs); lg[vv] = e; sum += e; }
    for (int t = 0; t < T; t++) { float e = expf(ps[t] - maxs); ps[t] = e; sum += e; }
    float inv = 1.0f / sum;

    /* p + copy-scatter, then log. copied[v] = sum of copy weights at window
     * positions whose token id == v. */
    float *logits = s->logits;
    for (int vv = 0; vv < V; vv++) logits[vv] = lg[vv] * inv;
    for (int t = 0; t < T; t++) {
        int id = ids[t];
        if (id < 0 || id >= V) continue;
        logits[id] += ps[t] * inv;
    }
    for (int vv = 0; vv < V; vv++) {
        float p = logits[vv];
        logits[vv] = (p > 0.0f) ? logf(p) : -1e30f;
    }
    /* The reference sampler bans the unknown-character slot (id 1):
     * lp[1] = -inf before sampling. */
    logits[1] = -1e30f;

    if (getenv("PICOLM_DAUGHTER_DBG")) {
        fprintf(stderr, "[DAUGHTER] T=%d win=[", T);
        for (int t = 0; t < T; t++) fprintf(stderr, "%s%d", t ? "," : "", ids[t]);
        fprintf(stderr, "] xlast[0..3]=%.4f %.4f %.4f %.4f",
                h_last[0], h_last[1], h_last[2], h_last[3]);
        fprintf(stderr, " logp[0..3]=%.4f %.4f %.4f %.4f\n",
                logits[0], logits[1], logits[2], logits[3]);
        int b1 = 0, b2 = 0, b3 = 0;
        for (int vv = 1; vv < V; vv++) {
            if (logits[vv] > logits[b1]) { b3 = b2; b2 = b1; b1 = vv; }
            else if (logits[vv] > logits[b2]) { b3 = b2; b2 = vv; }
            else if (logits[vv] > logits[b3]) b3 = vv;
        }
        fprintf(stderr, " top3=%d(%.4f) %d(%.4f) %d(%.4f)\n",
                b1, logits[b1], b2, logits[b2], b3, logits[b3]);
    }
    return logits;
}
