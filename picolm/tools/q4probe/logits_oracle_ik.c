/* logits_oracle_ik.c -- reference logits from ik_llama.cpp for an EXPLICIT token
 * ID list, so no tokenizer or chat-template mismatch can pollute the comparison.
 *
 *   ./logits_oracle_ik MODEL.gguf -t id1,id2,...  [-n topk] [-o out.txt]
 *   ./logits_oracle_ik MODEL.gguf -f tokens.txt   [-n topk] [-o out.txt]
 *
 * Prints the top-k (id, logit) of the logits at the LAST prompt position,
 * and (with -o) a full vocab dump: one "<id> <logit>" per line ("%.9g").
 *
 * Build (ik_llama.cpp):
 *   cc -O2 -o logits_oracle_ik logits_oracle_ik.c -I$IK/include -I$IK/ggml/include \
 *      $IK/build/src/libllama.so -Wl,-rpath,$IK/build/src -lm -lstdc++
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>
#include "llama.h"

static int cmp_desc(const void *a, const void *b) {
    const float *x = (const float *)a, *y = (const float *)b;
    return (*x < *y) - (*x > *y);
}

int main(int argc, char **argv) {
    const char *model_path = NULL, *tokfile = NULL, *outpath = NULL, *tokspec = NULL;
    int nthreads = 8, topk = 10;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-t") && i + 1 < argc) tokspec = argv[++i];
        else if (!strcmp(argv[i], "-f") && i + 1 < argc) tokfile = argv[++i];
        else if (!strcmp(argv[i], "-o") && i + 1 < argc) outpath = argv[++i];
        else if (!strcmp(argv[i], "-n") && i + 1 < argc) topk = atoi(argv[++i]);
        else if (!strcmp(argv[i], "-j") && i + 1 < argc) nthreads = atoi(argv[++i]);
        else if (argv[i][0] != '-' && !model_path) model_path = argv[i];
        else { fprintf(stderr, "unknown arg: %s\n", argv[i]); return 2; }
    }
    if (!model_path || (!tokspec && !tokfile)) {
        fprintf(stderr, "usage: %s MODEL.gguf (-t ids | -f file) [-n topk] [-o out] [-j n]\n", argv[0]);
        return 2;
    }

    /* --- token ids --- */
    int *ids = NULL, n_ids = 0, cap = 0;
    if (tokfile) {
        FILE *f = fopen(tokfile, "r");
        if (!f) { perror(tokfile); return 2; }
        long v;
        while (fscanf(f, "%ld", &v) == 1) {
            if (n_ids == cap) { cap = cap ? cap * 2 : 4096; ids = realloc(ids, cap * sizeof(int)); }
            ids[n_ids++] = (int)v;
        }
        fclose(f);
    } else {
        const char *p = tokspec;
        while (*p) {
            char *end = NULL;
            long v = strtol(p, &end, 10);
            if (end == p) { p++; continue; }
            if (n_ids == cap) { cap = cap ? cap * 2 : 4096; ids = realloc(ids, cap * sizeof(int)); }
            ids[n_ids++] = (int)v;
            p = end;
        }
    }
    if (n_ids <= 0) { fprintf(stderr, "no token ids\n"); return 2; }

    llama_log_set(NULL, NULL);   /* quiet */

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 2; }

    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = n_ids + 8;
    cp.n_batch = n_ids + 8;
    cp.n_threads = nthreads;
    cp.logits_all = false;
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "context init failed\n"); return 2; }

    /* Feed one token at a time so the KV state evolves exactly as PicoLM's does. */
    const int n_vocab = llama_vocab_n_tokens(llama_model_get_vocab(model));
    const float *logits = NULL;
    for (int i = 0; i < n_ids; i++) {
        struct llama_batch b = llama_batch_get_one(&ids[i], 1, i, 0);
        if (llama_decode(ctx, b) != 0) { fprintf(stderr, "decode failed at %d\n", i); return 2; }
        if (i == n_ids - 1) logits = llama_get_logits_ith(ctx, 0);
    }
    if (!logits) { fprintf(stderr, "no logits\n"); return 2; }

    printf("REF n_ids=%d n_vocab=%d last_id=%d\n", n_ids, n_vocab, ids[n_ids - 1]);

    /* top-k */
    if (topk > 0) {
        int *idx = malloc((size_t)n_vocab * sizeof(int));
        float *cp2 = malloc((size_t)n_vocab * sizeof(float));
        for (int i = 0; i < n_vocab; i++) { idx[i] = i; cp2[i] = logits[i]; }
        for (int i = 0; i < topk && i < n_vocab; i++) {
            int best = i;
            for (int j = i + 1; j < n_vocab; j++) if (cp2[j] > cp2[best]) best = j;
            float tv = cp2[i]; cp2[i] = cp2[best]; cp2[best] = tv;
            int ti = idx[i]; idx[i] = idx[best]; idx[best] = ti;
        }
        printf("REF TOP%d:", topk);
        for (int i = 0; i < topk && i < n_vocab; i++) printf(" %d(%.4f)", idx[i], cp2[i]);
        printf("\n");
        free(idx); free(cp2);
    }

    if (outpath) {
        FILE *o = fopen(outpath, "w");
        if (!o) { perror(outpath); return 2; }
        for (int i = 0; i < n_vocab; i++) fprintf(o, "%d %.9g\n", i, logits[i]);
        fclose(o);
        printf("REF dump: %s (%d logits)\n", outpath, n_vocab);
    }

    llama_free(ctx);
    llama_free_model(model);
    free(ids);
    return 0;
}
