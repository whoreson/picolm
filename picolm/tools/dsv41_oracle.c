/* dsv41_oracle.c -- reference logits from llama.cpp for an EXPLICIT token id list.
 *
 *   dsv41_oracle MODEL.gguf -t id1,id2,... [-n topk] [-o out.txt] [-c ctx]
 *
 * Decodes the token ids one at a time (positions 0..n-1), and for the LAST
 * position prints the top-k (id, logit) and, with -o, dumps the whole vocab as
 * "<id> <logit>" lines. Logits are taken from llama_get_logits_ith(), so no
 * tokenizer or chat template can pollute the comparison.
 *
 * Deliberately decodes token-by-token rather than in one batch: PicoLM's
 * DSV4.1 path is still a per-token loop, and a single-token prefill keeps the
 * two runs on the same code path (including the KV/compressor state updates).
 *
 * Build:
 *   cc -O2 -o dsv41_oracle dsv41_oracle.c \
 *      -I$LLAMA/include -I$LLAMA/ggml/include \
 *      $LLAMA/build/bin/libllama.so -Wl,-rpath,$LLAMA/build/bin -lm -lstdc++
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "llama.h"

static void log_cb(enum ggml_log_level lvl, const char *txt, void *ud) {
    (void)ud;
    if (lvl == GGML_LOG_LEVEL_ERROR || lvl == GGML_LOG_LEVEL_WARN) fputs(txt, stderr);
}

static void topk(const float *logits, int n, int k, int *idx, float *val) {
    for (int i = 0; i < k; i++) { idx[i] = -1; val[i] = -1e30f; }
    for (int i = 0; i < n; i++) {
        if (logits[i] <= val[k-1]) continue;
        int j = k-1;
        while (j > 0 && val[j-1] < logits[i]) { val[j] = val[j-1]; idx[j] = idx[j-1]; j--; }
        val[j] = logits[i]; idx[j] = i;
    }
}

int main(int argc, char **argv) {
    const char *model_path = NULL, *tokspec = NULL, *outpath = NULL;
    int top = 10, ctx = 128, nthreads = 4;

    for (int i = 1; i < argc; i++) {
        if      (!strcmp(argv[i], "-t") && i+1 < argc) tokspec = argv[++i];
        else if (!strcmp(argv[i], "-o") && i+1 < argc) outpath = argv[++i];
        else if (!strcmp(argv[i], "-n") && i+1 < argc) top = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-c") && i+1 < argc) ctx = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-j") && i+1 < argc) nthreads = atoi(argv[++i]);
        else if (argv[i][0] != '-' && !model_path) model_path = argv[i];
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (!model_path || !tokspec) {
        fprintf(stderr, "usage: %s MODEL.gguf -t id1,id2,... [-n topk] [-o out] [-c ctx] [-j n]\n", argv[0]);
        return 2;
    }

    int ids[8192], n_ids = 0;
    for (const char *p = tokspec; *p && n_ids < 8192; ) {
        ids[n_ids++] = (int)strtol(p, (char **)&p, 10);
        if (*p == ',') p++;
    }
    if (!n_ids) { fprintf(stderr, "no token ids\n"); return 2; }

    llama_log_set(log_cb, NULL);
    ggml_backend_load_all();

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "load failed\n"); return 1; }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = (uint32_t)ctx;
    cp.n_batch = (uint32_t)ctx;
    cp.n_ubatch = (uint32_t)ctx;
    cp.n_threads = (uint32_t)nthreads;
    cp.n_threads_batch = (uint32_t)nthreads;
    cp.no_perf = true;
    struct llama_context *ctxp = llama_init_from_model(model, cp);
    if (!ctxp) { fprintf(stderr, "ctx failed\n"); return 1; }

    const struct llama_vocab *voc = llama_model_get_vocab(model);
    const int n_vocab = llama_vocab_n_tokens(voc);

    float *last = NULL;
    /* The returned pointer is owned by the context's output buffer and is
     * invalidated by the next decode, so keep our own copy. */
    float *last_copy = malloc(sizeof(float) * n_vocab);
    for (int i = 0; i < n_ids; i++) {
        struct llama_batch_ext *b = llama_batch_ext_init(ctxp);
        int32_t bi = llama_batch_ext_add_token(b, 0, ids[i]);
        if (bi < 0) { fprintf(stderr, "batch add %d failed (%d)\n", i, bi); return 1; }
        { llama_pos p = i; llama_batch_ext_set_pos(b, bi, &p); }
        llama_batch_ext_set_output_logits(b, bi, true);
        if (llama_process(ctxp, LLAMA_PROCESS_TYPE_DECODE, b) != 0) {
            fprintf(stderr, "decode failed at token %d (pos %d)\n", i, i);
            return 1;
        }
        last = llama_get_logits_ith(ctxp, bi);
        if (last) {
            memcpy(last_copy, last, sizeof(float) * n_vocab);
            last = last_copy;
        }
        llama_batch_ext_free(b);
        if (!last) { fprintf(stderr, "no logits at %d\n", i); return 1; }
    }

    int *idx = malloc(sizeof(int) * top);
    float *val = malloc(sizeof(float) * top);
    topk(last, n_vocab, top, idx, val);
    printf("n_vocab %d  last_pos %d  id %d\n", n_vocab, n_ids - 1, ids[n_ids-1]);
    for (int i = 0; i < top && idx[i] >= 0; i++)
        printf("  top%d  id=%-6d logit=%.6f\n", i, idx[i], val[i]);

    if (outpath) {
        FILE *f = fopen(outpath, "w");
        if (!f) { perror(outpath); return 1; }
        for (int i = 0; i < n_vocab; i++) fprintf(f, "%d %.9g\n", i, last[i]);
        fclose(f);
        fprintf(stderr, "wrote %s (%d logits)\n", outpath, n_vocab);
    }

    free(idx); free(val); free(last_copy);
    llama_free(ctxp);
    llama_model_free(model);
    return 0;
}
