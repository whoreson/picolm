/* logits_ref.c -- dump logits for a fixed token sequence, batch and decode.
 *
 * Usage: logits_ref MODEL "tok,tok,..." [-K] [-o FILE]
 *   -K: use F32 KV cache (default: F16/F16, like PicoLM)
 * Dumps, for each position i, the logits after processing tokens[0..i]:
 *   first as one batch (prefill, file FILE.batch), then one token at a time
 *   (decode, files FILE.dec<i>).
 * Output format matches PicoLM's PICOLM_DUMP_LOGITS dump:
 *   pos=%d vocab=%d  then "%d %.6f" per token id.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include "llama.h"

static void dump_logits(const char *path, const char *mode, int pos, const float *logits, int nv) {
    FILE *f = fopen(path, mode);
    if (!f) { fprintf(stderr, "cannot open %s\n", path); exit(2); }
    fprintf(f, "pos=%d vocab=%d\n", pos, nv);
    for (int i = 0; i < nv; i++) fprintf(f, "%d %.6f\n", i, logits[i]);
    fclose(f);
}

static int run_batch(struct llama_context *ctx, const int *ids, int n, const char *out) {
    char path[512];
    struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
    for (int i = 0; i < n; i++) {
        int32_t idx = llama_batch_ext_add_token(batch, 0, ids[i]);
        llama_pos p = i;
        llama_batch_ext_set_pos(batch, idx, &p);
        if (i == n - 1) llama_batch_ext_set_output_logits(batch, idx, true);
    }
    if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
        fprintf(stderr, "batch decode failed\n"); return 2;
    }
    snprintf(path, sizeof path, "%s.batch", out);
    dump_logits(path, "w", n - 1, llama_get_logits(ctx),
                llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
    llama_batch_ext_free(batch);
    return 0;
}

static int run_decode(struct llama_context *ctx, const int *ids, int n, const char *out) {
    char path[512];
    for (int i = 0; i < n; i++) {
        struct llama_batch_ext *batch = llama_batch_ext_init(ctx);
        int32_t idx = llama_batch_ext_add_token(batch, 0, ids[i]);
        llama_pos p = i;
        llama_batch_ext_set_pos(batch, idx, &p);
        llama_batch_ext_set_output_logits(batch, idx, true);
        if (llama_process(ctx, LLAMA_PROCESS_TYPE_DECODE, batch) != 0) {
            fprintf(stderr, "decode failed at %d\n", i); return 2;
        }
        snprintf(path, sizeof path, "%s.dec%d", out, i);
        dump_logits(path, "w", i, llama_get_logits(ctx),
                    llama_vocab_n_tokens(llama_model_get_vocab(llama_get_model(ctx))));
        llama_batch_ext_free(batch);
    }
    return 0;
}

int main(int argc, char **argv) {
    const char *model_path = NULL, *tokstr = NULL, *out = "logits_ref";
    int use_f32 = 0;
    for (int i = 1; i < argc; i++) {
        if (!strcmp(argv[i], "-K")) use_f32 = 1;
        else if (!strcmp(argv[i], "-o")) out = argv[++i];
        else if (!model_path) model_path = argv[i];
        else if (!tokstr) tokstr = argv[i];
    }
    if (!model_path || !tokstr) {
        fprintf(stderr, "usage: %s MODEL \"tok,tok,...\" [-K] [-o FILE]\n", argv[0]);
        return 2;
    }
    int ids[8192], n = 0;
    char *copy = strdup(tokstr);
    for (char *p = strtok(copy, ", "); p; p = strtok(NULL, ", ")) ids[n++] = atoi(p);

    struct llama_model_params mp = llama_model_default_params();
    mp.n_gpu_layers = 0;
    struct llama_model *model = llama_model_load_from_file(model_path, mp);
    if (!model) { fprintf(stderr, "model load failed\n"); return 2; }
    struct llama_context_params cp = llama_context_default_params();
    cp.n_ctx = 4096;
    if (use_f32) { cp.type_k = GGML_TYPE_F32; cp.type_v = GGML_TYPE_F32; }
    struct llama_context *ctx = llama_init_from_model(model, cp);
    if (!ctx) { fprintf(stderr, "ctx init failed\n"); return 2; }
    llama_set_n_threads(ctx, 24, 24);

    if (run_batch(ctx, ids, n, out) != 0) return 2;
    llama_memory_clear(llama_get_memory(ctx), true);
    return run_decode(ctx, ids, n, out);
}