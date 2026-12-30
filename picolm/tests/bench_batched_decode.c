/* Batched-decode PoC probe (see /data4/work/notes/picolm/batched_decode_plan.md).
 *
 * For each batch size k: feed the SAME k tokens (i) one at a time via
 * model_forward() and (ii) in one model_forward_prefill() call, starting
 * at the same position right after prompt prefill. Re-feeding the same
 * tokens overwrites the same KV rows with the same values, so the state
 * is idempotent -- no cache reset is needed between trials. Compare
 * last-position logits and wall time.
 *
 * Usage: bench_batched_decode <model.gguf> [prompt-text] [reps]
 * Default prompt: the rhyme benchmark prompt. Default reps: 3.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include <math.h>
#include "model.h"
#include "tensor.h"
#include "tokenizer.h"
#include "qwen_tokenize.h"
#include "quant.h"

/* Defined in picolm.c; needed by model_core.c timing paths. */
double get_time_ms(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec * 1e-6;
}

static double now_sec(void)
{
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec + ts.tv_nsec * 1e-9;
}

int main(int argc, char **argv)
{
    if (argc < 2) {
        fprintf(stderr, "usage: %s <model.gguf> [prompt] [reps]\n", argv[0]);
        return 1;
    }
    const char *model_path = argv[1];
    const char *prompt = (argc > 2) ? argv[2]
        : "The cat sat on the mat. The cat sat on the mat. The cat sat on the mat. "
          "The cat sat on the mat. The cat sat on the mat. The cat sat on the mat.";
    int reps = (argc > 3) ? atoi(argv[3]) : 3;
    static const int ks[] = { 1, 2, 4, 8, 16, 32, 64 };
    const int n_ks = (int)(sizeof(ks) / sizeof(ks[0]));

    fp16_table_init();
    picolm_init_gelu_table();

    int num_threads = tensor_default_threads();
    model_t model;
    if (model_load(&model, model_path, 4096, KV_CACHE_F16, KV_CACHE_F16, 0, 0, num_threads) != 0) {
        fprintf(stderr, "model_load failed\n");
        return 1;
    }
    if (model.config.has_ssm) {
        fprintf(stderr, "WARNING: model has SSM layers; batched prefill runs the\n"
                       "recurrent core per token, so batched-decode gains will be muted.\n");
    }
    tensor_set_threads(num_threads);
    tensor_threadpool_init(num_threads);

    /* Tokenize prompt. */
    int prompt_tokens[4096];
    int n_prompt = 0;
    qwen_enc_t enc;
    int use_qwen = qwen_tokenize_should_use(&model);
    if (use_qwen) {
        if (qwen_tokenize_init(&enc, &model) != 0) { fprintf(stderr, "qwen init failed\n"); return 1; }
        n_prompt = qwen_tokenize_encode(&enc, prompt, prompt_tokens, 4096);
    } else {
        tokenizer_t tok;
        tokenizer_load(&tok, &model);
        n_prompt = tokenizer_encode(&tok, prompt, prompt_tokens, 4096, 1);
        tokenizer_free(&tok);
    }
    fprintf(stderr, "prompt: %d tokens, n_layers=%d n_embd=%d vocab=%d\n",
            n_prompt, model.config.n_layers, model.config.n_embd, model.config.vocab_size);

    /* Draft tokens: repeat the prompt's tokens cyclically (deterministic,
     * and hits the same KV rows every trial). */
    int draft[64];
    for (int i = 0; i < 64; i++) draft[i] = prompt_tokens[i % n_prompt];

    /* Prefill the prompt once so KV[0..n_prompt-1] is real, then measure.
     * Each trial re-feeds draft[0..k-1] at positions
     * n_prompt..n_prompt+k-1, overwriting the same KV rows. */
    if (!model_forward_prefill(&model, prompt_tokens, n_prompt, 0, NULL)) {
        fprintf(stderr, "prefill failed\n");
        return 1;
    }
    for (int ki = 0; ki < n_ks; ki++) {
        int k = ks[ki];
        /* Warmup + correctness: one sequential pass, one batched pass. */
        float *ref = NULL, *bat = NULL;
        for (int i = 0; i < k; i++)
            ref = model_forward(&model, draft[i], n_prompt + i);
        bat = model_forward_prefill(&model, draft, k, n_prompt, NULL);
        double maxdiff = 0.0;
        for (int v = 0; v < model.config.vocab_size; v++) {
            double d = fabs((double)ref[v] - (double)bat[v]);
            if (d > maxdiff) maxdiff = d;
        }
        int ref_arg = 0; for (int v = 1; v < model.config.vocab_size; v++) if (ref[v] > ref[ref_arg]) ref_arg = v;
        int bat_arg = 0; for (int v = 1; v < model.config.vocab_size; v++) if (bat[v] > bat[bat_arg]) bat_arg = v;

        double t_seq = 0, t_batch = 0;
        for (int r = 0; r < reps; r++) {
            double t0 = now_sec();
            for (int i = 0; i < k; i++) model_forward(&model, draft[i], n_prompt + i);
            t_seq += now_sec() - t0;
            t0 = now_sec();
            model_forward_prefill(&model, draft, k, n_prompt, NULL);
            t_batch += now_sec() - t0;
        }
        t_seq /= reps; t_batch /= reps;
        printf("k=%2d  seq: %7.2f ms (%6.1f tok/s)   batch: %7.2f ms (%6.1f tok/s)   "
               "speedup %4.2fx   max|logit diff| %.3e  argmax %d/%d%s\n",
               k, t_seq * 1000, k / t_seq, t_batch * 1000, k / t_batch,
               t_seq / t_batch, maxdiff, ref_arg, bat_arg,
               ref_arg == bat_arg ? "" : "  <-- ARGMAX DIFFERS");
        fflush(stdout);
    }
    return 0;
}