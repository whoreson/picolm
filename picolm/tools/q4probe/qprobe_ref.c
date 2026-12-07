/*
 * qprobe_ref.c -- dump llama.cpp's logits and per-layer inputs in qprobe format.
 *
 * This is the ORACLE side. Build it against a llama.cpp that actually supports
 * your architecture; if the prebuilt lib is stale you must rebuild the `llama`
 * target first (a stale lib silently produces wrong tokens and wasted days).
 *
 *   gcc -O2 qprobe_ref.c -o qprobe_ref \
 *       -I$LLAMA/include -I$LLAMA/ggml/include \
 *       $LLAMA/build/bin/libllama.so.1.1.1 -Wl,-rpath,$LLAMA/build/bin -lm
 *
 *   ./qprobe_ref model.gguf -p "prompt" [-n N] [-o out.qprobe] [-L] [-r]
 *
 *     -n N   decode N tokens greedily after the prompt (default 0 = logits only)
 *     -o F   output path (default: stdout)
 *     -L     also dump per-layer *inputs* (layer_input) -- the single most
 *            useful signal for localising a port bug; see NOTE below
 *     -r     use the RAW prompt text without the chat template
 *     -t N   threads (default 4)
 *
 * NOTE on per-layer inputs
 * ------------------------
 * llama_set_embeddings_layer_inp(ctx, il, true) makes the graph expose
 * t_layer_inp[il], which is the tensor at the START of layer il, i.e. the value
 * produced by layer il-1.  Two consequences that have burned people before:
 *
 *   1. It is captured BEFORE any per-layer preprocessing that happens inside
 *      the layer block (for Qwen4 that means before PLE). So a port must
 *      compare its "input to layer il" against the reference's t_layer_inp[il],
 *      not against its own post-PLE residual.
 *   2. Not every architecture populates it. If every entry comes back NULL the
 *      flag is unsupported for that arch -- the tool says so rather than
 *      emitting a dump full of zeros that looks like a real divergence.
 *
 * NOTE on the batch API
 * ---------------------
 * The old llama_decode() + llama_batch_get_one() combination SEGFAULTS on some
 * current builds when an explicit position is supplied. The working
 * combination is llama_batch_ext_init/add_token/process. This tool uses that
 * path only, so it stays usable as the API evolves.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "llama.h"
#include "ggml.h"
#include "qprobe.h"

static const char *base_name(const char *p)
{
    const char *s = strrchr(p, '/');
    return s ? s + 1 : p;
}

/* llama_log callback: keep the noise out of our own stderr diagnostics but do
 * not swallow real errors. */
static void log_cb(enum ggml_log_level level, const char *text, void *ud)
{
    (void)ud;
    if (level == GGML_LOG_LEVEL_ERROR) fprintf(stderr, "[llama] %s", text);
}

static void dump_tok_strings(const struct llama_vocab *vocab, const llama_token *ids,
                             int n, qprobe_writer_t *w)
{
    char buf[256];
    int i;
    for (i = 0; i < n; i++) {
        int m = llama_token_to_piece(vocab, ids[i], buf, (int)sizeof(buf) - 1,
                                     0, /*special=*/true);
        if (m < 0) m = 0;
        buf[m] = '\0';
        qprobe_token(w, i, (int)ids[i], buf);
    }
}

int main(int argc, char **argv)
{
    const char *model_path = NULL, *prompt = NULL, *out = NULL;
    int n_gen = 0, n_threads = 4, want_layers = 0, raw = 0;
    int i;

    for (i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "-p") && i + 1 < argc) prompt = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) n_gen  = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) out    = argv[++i];
        else if (!strcmp(argv[i], "-t") && i + 1 < argc) n_threads = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-L")) want_layers = 1;
        else if (!strcmp(argv[i], "-r")) raw = 1;
        else if (argv[i][0] != '-' && !model_path) model_path = argv[i];
    }
    if (!model_path || !prompt) {
        fprintf(stderr,
            "usage: %s model.gguf -p PROMPT [-n N] [-o out] [-L] [-r] [-t N]\n"
            "  -L  dump per-layer inputs (localises port bugs)\n"
            "  -r  raw prompt, no chat template\n", argv[0]);
        return 2;
    }

    llama_log_set(log_cb, NULL);

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "qprobe_ref: model load failed\n"); return 2; }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx   = 4096;
    cp.n_batch = 4096;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "qprobe_ref: ctx init failed\n"); return 2; }
    llama_set_n_threads(ctx, n_threads, n_threads);

    char archbuf[64] = {0};
    if (llama_model_meta_val_str(model, "general.architecture",
                                 archbuf, sizeof archbuf - 1) < 0 || !archbuf[0])
        snprintf(archbuf, sizeof archbuf, "?");
    const char *arch = archbuf;

    /* -- tokenize. add_special=false + our own template keeps this aligned with
     * PicoLM's -p/-pf paths; -r means "exactly these tokens". */
    llama_token ids[4096];
    int n;
    if (raw) {
        n = llama_tokenize(llama_model_get_vocab(model), prompt,
                           (int)strlen(prompt), ids, 4096, /*add_special=*/false,
                           /*parse_special=*/true);
    } else {
        n = llama_tokenize(llama_model_get_vocab(model), prompt,
                           (int)strlen(prompt), ids, 4096, false, true);
    }
    if (n < 0) { fprintf(stderr, "qprobe_ref: tokenize failed (%d)\n", n); return 2; }

    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));

    qprobe_writer_t w;
    char prompt_hash_src[4096];
    snprintf(prompt_hash_src, sizeof prompt_hash_src, "%s", prompt);
    if (!qprobe_open(&w, out ? out : "-", "llama.cpp", arch, base_name(model_path),
                     raw ? prompt_hash_src : prompt_hash_src, n_vocab)) return 2;
    if (!out) w.fp = stdout;

    qprobe_meta_i(&w, QPROBE_META_NTOK, n);
    qprobe_meta_i(&w, QPROBE_META_POS,  n - 1);   /* the position we capture */
    qprobe_meta_s(&w, QPROBE_META_BUILD, "qprobe_ref");
    qprobe_token_tail(&w, (int *)ids, n);
    dump_tok_strings(llama_model_get_vocab(model), ids, n, &w);

    const int n_layer = (int)llama_model_n_layer(model);
    if (want_layers) {
        int l;
        for (l = 0; l < n_layer; l++) llama_set_embeddings_layer_inp(ctx, (uint32_t)l, true);
    }

    /* -- build the batch with the modern API (see file header) -- */
    struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
    if (!batch) { fprintf(stderr, "qprobe_ref: batch alloc failed\n"); return 2; }
    for (i = 0; i < n; i++) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, ids[i]);
        llama_pos p = (llama_pos)i;
        if (idx < 0) { fprintf(stderr, "qprobe_ref: add_token failed\n"); return 2; }
        llama_batch_ext_set_pos(batch, idx, &p);
        if (i == n - 1) llama_batch_ext_set_output_logits(batch, idx, true);
    }

    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "qprobe_ref: llama_process failed\n"); return 2;
    }
    llama_batch_ext_free(batch);

    const int last = n - 1;

    /* -- per-layer inputs --
     *
     * llm_graph_input returns the WHOLE [n_tokens][n_embd] buffer, not one row.
     * Indexing it from 0 while labelling the tensor with `last` silently dumps
     * the FIRST prompt token under the last token's position -- a mismatch that
     * looks exactly like a broken embedding lookup (uncorrelated vectors, not a
     * scaled copy) and cost a full debugging session. Always offset by
     * (captured position * n_embd). */
    if (want_layers) {
        int l, got = 0;
        const int D = (int)llama_model_n_embd(model);
        const size_t row0 = (size_t)last * (size_t)D;
        for (l = 0; l < n_layer; l++) {
            const float *v = llama_get_embeddings_layer_inp(ctx, (uint32_t)l);
            if (!v) continue;
            got++;
            char nm[QPROBE_MAX_NAME];
            snprintf(nm, sizeof nm, QPROBE_T_RES_IN, l);
            qprobe_tensor(&w, nm, last, v + row0, D);
        }
        if (!got)
            fprintf(stderr,
                "qprobe_ref: WARNING: layer inputs unsupported for arch \"%s\" "
                "(all NULL); no %s tensors emitted\n", arch, "lNN_res_in");
        else
            fprintf(stderr, "qprobe_ref: dumped %d/%d layer inputs\n", got, n_layer);

        /* Self-check: with more than one prompt token the captured row must NOT
         * be byte-identical to row 0. If it is, the per-token offset is wrong
         * (or the graph collapsed the token axis) and the dump would silently
         * compare token 0 against the last token -- the exact bug this offset
         * exists to prevent. */
        if (got && n > 1) {
            const float *v0 = llama_get_embeddings_layer_inp(ctx, 0);
            if (v0) {
                size_t k, diff = 0;
                for (k = 0; k < (size_t)D; k++)
                    if (v0[row0 + k] != v0[k]) { diff = 1; break; }
                if (!diff)
                    fprintf(stderr,
                        "qprobe_ref: ERROR: l0_res_in for pos %d is identical to "
                        "pos 0 -- token offset not applied, dump is WRONG\n", last);
            }
        }
    }

    /* -- logits for the last prompt position -- */
    {
        const float *lg = llama_get_logits_ith(ctx, last);
        if (lg) qprobe_tensor(&w, QPROBE_T_LOGITS, last, lg, n_vocab);
        else fprintf(stderr, "qprobe_ref: no logits at pos %d\n", last);
    }

    /* -- optional greedy continuation, logging each step -- */
    if (n_gen > 0) {
        int step, pos = n;
        llama_token cur = 0;
        /* argmax of the last prompt logits */
        {
            const float *lg = llama_get_logits_ith(ctx, last);
            int j; float best = -1e30f;
            if (lg) for (j = 0; j < n_vocab; j++) if (lg[j] > best) { best = lg[j]; cur = j; }
        }
        for (step = 0; step < n_gen; step++) {
            char tbuf[256];
            int m = llama_token_to_piece(llama_model_get_vocab(model), cur, tbuf, (int)sizeof(tbuf) - 1, 0, true);
            if (m < 0) m = 0;
            tbuf[m] = '\0';
            fprintf(stderr, "gen[%d] tok=%d logit=%.4f '%s'\n", step, (int)cur,
                    0.0, tbuf);

            struct llama_batch_ext *b2 = llama_batch_ext_init(ctx);
            int32_t idx2; llama_pos p2 = (llama_pos)pos;
            if (!b2) break;
            idx2 = llama_batch_ext_add_token(b2, 0, cur);
            if (idx2 < 0) { llama_batch_ext_free(b2); break; }
            llama_batch_ext_set_pos(b2, idx2, &p2);
            llama_batch_ext_set_output_logits(b2, idx2, true);
            if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, b2) != 0) {
                llama_batch_ext_free(b2); break;
            }
            llama_batch_ext_free(b2);

            {
                const float *lg = llama_get_logits_ith(ctx, pos);
                int j; float best = -1e30f;
                if (lg) {
                    char nm[QPROBE_MAX_NAME];
                    snprintf(nm, sizeof nm, "%s", QPROBE_T_LOGITS);
                    qprobe_tensor(&w, nm, pos, lg, n_vocab);
                    for (j = 0; j < n_vocab; j++) if (lg[j] > best) { best = lg[j]; cur = (llama_token)j; }
                }
            }
            pos++;
            if (pos >= 4096) break;
        }
    }

    qprobe_close(&w);
    llama_free(ctx);
    llama_model_free(model);
    return 0;
}
