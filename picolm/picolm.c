#include "model.h"
#include "tensor.h"
#include "tokenizer.h"
#include "steer.h"
#include "sampler.h"
#include "grammar.h"
#include "gbnf.h"
#include "qwen_tokenize.h"
#include "spec_ngram.h"
#include "picolm_server.h"
#include "model_internal.h"
#include "tools/q4probe/qprobe.h"
#ifdef PICOLM_VIZ
#include "viz.h"
#endif
#ifdef PICOLM_GPU
#include "backend_gpu.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <signal.h>
#include <errno.h>
#include <math.h>
#ifdef PICOLM_DOS
#include <time.h>
#include <fcntl.h>
#include <dpmi.h>
#endif
#ifdef PICOLM_GPU
#ifdef PICOLM_CUDA
/* cuda_profiler_api.h is CUDA-only. */
#include <cuda_profiler_api.h>
#endif
#endif
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <windows.h>
#include <io.h>
#include <fcntl.h>
#include <sys/types.h>
#include <sys/stat.h>
#include <time.h>
#ifndef strdup
#define strdup _strdup
#endif
#ifndef ssize_t
typedef SSIZE_T ssize_t;
#endif
#define read _read
#define write _write
#define lseek _lseeki64
/* POSIX polyfills for Windows */
#include <stdlib.h>
#include <stdint.h>
#ifndef M_E
#define M_E 2.71828182845904523536
#endif
static int32_t _picolm_rand48_val = 0;
static void srand48_win(int32_t seed) { _picolm_rand48_val = seed ^ 0x330e; }
static double drand48_win(void) {
    _picolm_rand48_val = (_picolm_rand48_val * 0x5851FUL + 0x330eUL) & 0x7fffUL;
    return (double)_picolm_rand48_val / (double)0x8000UL;
}
#define srand48(s)     srand48_win((int32_t)(s))
#define drand48 drand48_win
#define setenv(k,v,o)     do { SetEnvironmentVariableA(k, v); } while(0)
#define unsetenv(k)       do { SetEnvironmentVariableA(k, NULL); } while(0)

double get_time_ms(void) {
    LARGE_INTEGER freq, count;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart / (double)freq.QuadPart * 1000.0;
}
#else
#ifndef PICOLM_DOS
#include <sys/time.h>
#include <time.h>
#include <sys/types.h>
#include <unistd.h>
#include <sys/wait.h>
#include <fcntl.h>
#endif
double get_time_ms(void) {
#ifdef _WIN32
    LARGE_INTEGER freq, count;
    QueryPerformanceFrequency(&freq);
    QueryPerformanceCounter(&count);
    return (double)count.QuadPart / (double)freq.QuadPart * 1000.0;
#elif defined(PICOLM_DOS)
    return (double)clock() / (double)CLOCKS_PER_SEC * 1000.0;
#else
    struct timeval tv;
    gettimeofday(&tv, NULL);
    return (double)tv.tv_sec * 1000.0 + (double)tv.tv_usec / 1000.0;
#endif
}
#endif

/* Unescape common C-style escape sequences in a prompt string.
 * Modifies the string in-place and returns it.
 * Handles: \n, \r, \t, \\, \", and \uXXXX (Unicode escapes via UTF-8). */
static char *unescape_prompt(char *s) {
    char *dst = s;
    const char *src = s;
    while (*src) {
        if (*src == '\\' && *(src + 1)) {
            src++;
            switch (*src) {
                case 'n':  *dst++ = '\n'; break;
                case 'r':  *dst++ = '\r'; break;
                case 't':  *dst++ = '\t'; break;
                case '\\': *dst++ = '\\'; break;
                case '"':  *dst++ = '"'; break;
                case '\'': *dst++ = '\''; break;
                case 'a':  *dst++ = '\a'; break;
                case 'b':  *dst++ = '\b'; break;
                case 'f':  *dst++ = '\f'; break;
                case 'v':  *dst++ = '\v'; break;
                case 'u': {
                    /* \uXXXX -> UTF-8 */
                    unsigned int cp = 0;
                    char hex[7];
                    strncpy(hex, src + 1, 4);
                    hex[4] = '\0';
                    sscanf(hex, "%4x", &cp);
                    src += 4;
                    if (cp < 0x80) {
                        *dst++ = (char)cp;
                    } else if (cp < 0x800) {
                        *dst++ = (char)(0xC0 | (cp >> 6));
                        *dst++ = (char)(0x80 | (cp & 0x3F));
                    } else {
                        *dst++ = (char)(0xE0 | (cp >> 12));
                        *dst++ = (char)(0x80 | ((cp >> 6) & 0x3F));
                        *dst++ = (char)(0x80 | (cp & 0x3F));
                    }
                    break;
                }
                default:
                    *dst++ = '\\';
                    *dst++ = *src;
                    break;
            }
        } else {
            *dst++ = *src;
        }
        src++;
    }
    *dst = '\0';
    return s;
}

/* Debug: dump top-N logits (env: PICOLM_LOGITS_DUMP) */
static void dump_top_logits(const float *logits, int vocab_size, int pos, int top_n) {
    /* Find top-N indices via partial selection */
    int *indices = (int*)malloc(vocab_size * sizeof(int));
    for (int i = 0; i < vocab_size; i++) indices[i] = i;
    /* Partial sort: bring top_n to the front */
    for (int i = 0; i < top_n; i++) {
        int max_idx = i;
        for (int j = i + 1; j < vocab_size; j++) {
            if (logits[indices[j]] > logits[indices[max_idx]]) max_idx = j;
        }
        int tmp = indices[i]; indices[i] = indices[max_idx]; indices[max_idx] = tmp;
    }
    fprintf(stderr, "[LOGITS pos=%d] ", pos);
    for (int i = 0; i < top_n; i++) {
        int idx = indices[i];
        fprintf(stderr, "%d(+%.4f) ", idx, logits[idx]);
    }
    fprintf(stderr, "\n");
    free(indices);
}

/* Debug: dump logits to file for external comparison (env: PICOLM_DUMP_LOGITS=/path) */
static FILE *g_logits_dump_fp = NULL;
static void dump_logits_to_file(const float *logits, int vocab_size, int pos) {
    if (!g_logits_dump_fp) {
        const char *path = getenv("PICOLM_DUMP_LOGITS");
        if (!path) return;
        g_logits_dump_fp = fopen(path, "w");
        if (!g_logits_dump_fp) return;
    }
    fprintf(g_logits_dump_fp, "pos=%d vocab=%d\n", pos, vocab_size);
    for (int i = 0; i < vocab_size; i++) {
        fprintf(g_logits_dump_fp, "%d %.6f\n", i, logits[i]);
    }
    fflush(g_logits_dump_fp);
}

/* Hardcoded chat templates, indexed by model type */
static const char *tmpl_gemma_prefix = "<start_of_turn>user\n";
static const char *tmpl_gemma_suffix = "<end_of_turn>\n<start_of_turn>model\n";

/* Gemma 4 (tokenizer.chat_template in the GGUF): a user turn is
 * <|turn>user\n{content}<turn|>\n and the assistant turn opens with
 * <|turn>model\n; thinking is disabled, so the generation prompt closes the
 * thought channel at once (<|channel>thought\n<channel|>) and the model
 * answers directly. The <|turn>, <turn|>, <|channel>, <channel|> markers are
 * special tokens in the gemma4 vocab; the template tokenizes to single ids.
 * (The gemma-3 template below is wrong for it: <start_of_turn> is not a
 * gemma4 marker.) */
static const char *tmpl_gemma4_prefix = "<|turn>user\n";
static const char *tmpl_gemma4_suffix = "<turn|>\n<|turn>model\n<|channel>thought\n<channel|>";

static const char *tmpl_chatml_prefix =
    "<|im_start|>system\n"
    "A chat between a curious user and an assistant.\n"
    "<|im_end|>\n"
    "<|im_start|>user\n";
/* ChatML is shared by Qwen and SmolLM2, but they need different suffixes.
 *
 * Qwen (3.5/3.6) has a reasoning mode and understands <think>: opening and
 * immediately closing it asks for a direct answer. Removing it makes Qwen
 * emit a literal "<think>" and stop, so it stays for Qwen.
 *
 * SmolLM2 has no such mode. The same suffix sends it into a degenerate loop
 * -- "controvers mischie controvers ..." with top logits climbing past 25 --
 * at EVERY quantisation level including Q8_0, so it is the prompt and not a
 * numeric problem. SmolLM2 therefore gets the suffix without the block.
 *
 * (GLM-5 and Spark keep their own </think> for the same reason as Qwen.) */
static const char *tmpl_chatml_suffix =
    "<|im_end|>\n"
    "<|im_start|>assistant\n"
    "<think>\n"
    "\n"
    "</think>\n"
    "\n";

/* Same, for models without a reasoning mode (SmolLM2-Instruct). */
static const char *tmpl_chatml_suffix_nothink =
    "<|im_end|>\n"
    "<|im_start|>assistant\n";

static const char *tmpl_tekken_prefix = "[INST]";
static const char *tmpl_tekken_suffix = "[/INST]";

/* GLM-4/GLM-5.3-Flash chat template.
 *
 * Renders a single-turn chat as:
 *
 *     [gMASK]<sop><|user|>\n<PROMPT><|assistant|>\n</think>\n
 *
 * <|user|> and <|assistant|> are GGUF special tokens. GLM-5.3 thinks by
 * default; emitting an immediately-closed </think> requests a direct answer.
 * NOTE: only EOS is implemented as a stop condition (no EOG set), so
 * generation stops solely on <|endoftext|>. */
static const char *tmpl_glm_prefix = "[gMASK]<sop><|user|>\n";
static const char *tmpl_glm_suffix = "<|assistant|>\n</think>\n";

/* DeepSeek V3 (deepseek2) chat template, single user turn.
 *
 * Rendered from the GGUF tokenizer.chat_template jinja (verified with
 * --list-kv): bos + <｜User｜> + content + <｜Assistant｜>; assistant turns
 * end with <｜end▁of▁sentence｜>. The template appends <｜Assistant｜> right
 * after the user content when the last message is a user turn (so the
 * trailing add_generation_prompt branch is skipped). Tool-call markup is
 * not rendered (PicoLM chat is plain text). The tokenizer must see these
 * markers as whole special tokens (type 3/4 in tokenizer.ggml.token_type).
 *
 * NOTE: bos is emitted by the template itself; do NOT let the CLI add
 * another BOS on top (see the is_deepseek2 exclusion in the encode path). */
static const char *tmpl_deepseek_prefix = "<｜begin▁of▁sentence｜><｜User｜>";
static const char *tmpl_deepseek_suffix = "<｜Assistant｜>";

static const char *tmpl_alpaca_prefix =
    "Below is an instruction that describes a task. Write a response that appropriately completes the request.\r\n\r\n"
    "### Instruction:\r\n";
static const char *tmpl_alpaca_suffix = "\r\n\r\n### Response:\r\n";

/* Spark-X2.5 chat template.
 *
 * Renders a single-turn chat as:
 *
 *     <|start of sentence|><|System|>\n
 *     you are a helpful assistant.\n
 *     <|end of sentence|>\n
 *     <|start of sentence|><|User|><PROMPT><|end of sentence|>\n
 *     <|start of sentence|><|Bot|></think>
 *
 * The model supports reasoning (<think>/</think>), but closing immediately
 * requests a direct answer.
 */

static const char *tmpl_spark_prefix =
    "<|start of sentence|><|System|>\n"
    "you are a helpful assistant.\n"
    "<|end of sentence|>\n"
    "<|start of sentence|><|User|>";
static const char *tmpl_spark_suffix =
    "<|end of sentence|>\n"
    "<|start of sentence|><|Bot|></think>";

/* Ergo chat template (from Jinja, no system instruction):
 *
 *     User<ctrl0><PROMPT><ctrl100>
 *     Assistant<ctrl0><ctrl1><ctrl2>
 *
 * The <ctrlN> tokens are special tokens in the Ergo vocab.
 */
static const char *tmpl_ergo_prefix = "User<ctrl0>";
static const char *tmpl_ergo_suffix = "<ctrl100>\nAssistant<ctrl0><ctrl1><ctrl2>";

/* Muse Glimmer 1.5 ("muse-glimmer") chat template, single user turn. */
static const char *tmpl_glimmer_prefix = "<|start|>user<|message|>";
static const char *tmpl_glimmer_suffix = "<|eot|><|start|>assistant to=user<|message|>";

/* Hieronymus-2.4M has no chat wrapper: the model is prompted with the cleaned
 * question followed by a single newline (NL_ID == token 1) and answers until
 * it emits a token <= 1. See hieronymus.py::_think. The _clean() transform
 * (printable-ASCII only, <=240 chars, rstrip, lowercase-if-all-caps) is applied
 * in the is_hieronymus branch of apply_chat_template(). */

/* Apply model-appropriate chat template to a prompt string.
 * Returns a newly malloc'd string on success, NULL on failure. */
static char *apply_chat_template(const char *model_path, const model_t *model, const char *raw_prompt) {
    const char *prefix, *suffix;

    /* Extract basename from model_path */
    const char *base = strrchr(model_path, '/');
    if (base) base++;
    else base = model_path;
    if (base == NULL) return NULL;

    /* Case-insensitive match */
    char lower[512];
    size_t blen = strlen(base);
    if (blen >= sizeof(lower)) blen = sizeof(lower) - 1;
    for (size_t i = 0; i < blen; i++) {
        lower[i] = (char)((base[i] >= 'A' && base[i] <= 'Z') ? base[i] + 32 : base[i]);
    }
    lower[blen] = '\0';

    if (model && model->config.is_hieronymus && model->config.hiero_v3) {
        /* Hieronymus-9.9M chat format (Rust chat_turn): <user> + question +
         * newline + <bot>. The tokenizer emits the special tokens. */
        char *result = (char *)malloc(strlen(raw_prompt) + 16);
        if (result) {
            strcpy(result, "<user>");
            strcat(result, raw_prompt);
            strcat(result, "\n<bot>");
        }
        return result;
    }
    if (model && model->config.is_hieronymus) {
        /* No wrapper: just the (cleaned) question + a trailing newline token.
         * Apply the reference _clean() transform here (printable ASCII only,
         * <=240 chars, rstrip, lowercase if all-caps), then suffix with NL. */
        char *cleaned = malloc(strlen(raw_prompt) + 1);
        if (cleaned) {
            size_t o = 0;
            for (const unsigned char *c = (const unsigned char *)raw_prompt; *c && o < 240; c++) {
                if (*c >= 32 && *c <= 126) cleaned[o++] = (char)*c;
            }
            while (o > 0 && cleaned[o-1] == ' ') o--;
            int has_up = 0, has_lo = 0;
            for (size_t i = 0; i < o; i++) {
                if (cleaned[i] >= 'A' && cleaned[i] <= 'Z') has_up = 1;
                else if (cleaned[i] >= 'a' && cleaned[i] <= 'z') has_lo = 1;
            }
            if (has_up && !has_lo)
                for (size_t i = 0; i < o; i++)
                    if (cleaned[i] >= 'A' && cleaned[i] <= 'Z') cleaned[i] += 32;
            cleaned[o] = '\0';
            size_t pflen = 0, sflen = 1;   /* prefix empty, suffix "\n" */
            char *result = malloc(o + sflen + 1);
            if (result) {
                memcpy(result, cleaned, o);
                result[o] = '\n';
                result[o + 1] = '\0';
            }
            free(cleaned);
            (void)pflen;
            return result;
        }
        prefix = "";
        suffix = "\n";
    } else if (model && model->config.is_daughter) {
        /* Daughter (EIM1) is a char-level poetry continuation model: the
         * prompt IS the seed text (the reference sampler's default is "~",
         * a poem start). No wrapper, no transform -- -pf passes through. */
        char *result = malloc(strlen(raw_prompt) + 1);
        if (result) {
            memcpy(result, raw_prompt, strlen(raw_prompt) + 1);
            return result;
        }
        prefix = "";
        suffix = "";
    } else if (model && model->config.is_falcon_h1) {
        /* Falcon-H1 uses ChatML template (from GGUF tokenizer.chat_template) */
        prefix = tmpl_chatml_prefix;
        suffix = tmpl_chatml_suffix;
    } else if (model && model->config.is_ergo) {
        prefix = tmpl_ergo_prefix;
        suffix = tmpl_ergo_suffix;
    } else if ((model && model->config.is_muse_glimmer) || strstr(lower, "glimmer")) {
        prefix = tmpl_glimmer_prefix;
        suffix = tmpl_glimmer_suffix;
    } else if (model && model->config.is_glm5) {
        prefix = tmpl_glm_prefix;
        suffix = tmpl_glm_suffix;
    } else if (model && model->config.is_deepseek2) {
        prefix = tmpl_deepseek_prefix;
        suffix = tmpl_deepseek_suffix;
    } else if (model && model->config.is_deepseek41) {
        prefix = tmpl_deepseek_prefix;
        suffix = tmpl_deepseek_suffix;
    } else if (model && model->config.is_spark25) {
        prefix = tmpl_spark_prefix;
        suffix = tmpl_spark_suffix;
    } else if (model && model->config.is_tekken) {
        prefix = tmpl_tekken_prefix;
        suffix = tmpl_tekken_suffix;
    } else if (model && model->config.is_gemma4) {
        prefix = tmpl_gemma4_prefix;
        suffix = tmpl_gemma4_suffix;
    } else if (strstr(lower, "gemma")) {
        prefix = tmpl_gemma_prefix;
        suffix = tmpl_gemma_suffix;
    } else if (strstr(lower, "qwen")) {
        prefix = tmpl_chatml_prefix;
        suffix = tmpl_chatml_suffix;
    } else if (strstr(lower, "smollm") && strstr(lower, "instruct")) {
        prefix = tmpl_chatml_prefix;
        suffix = tmpl_chatml_suffix_nothink;
    } else if (model && model->config.is_sensenova_loop) {
        prefix = tmpl_chatml_prefix;
        suffix = tmpl_chatml_suffix_nothink;
    } else {
        prefix = tmpl_alpaca_prefix;
        suffix = tmpl_alpaca_suffix;
    }

    size_t pflen = strlen(prefix);
    size_t p_len = strlen(raw_prompt);
    size_t sflen = strlen(suffix);
    char *result = malloc(pflen + p_len + sflen + 1);
    if (!result) return NULL;
    memcpy(result, prefix, pflen);
    memcpy(result + pflen, raw_prompt, p_len);
    memcpy(result + pflen + p_len, suffix, sflen);
    result[pflen + p_len + sflen] = '\0';
    return result;
}

static void usage(const char *prog) {
    fprintf(stderr, "PicoLLM - ultra-lightweight LLM inference engine\n\n");
    fprintf(stderr, "Usage: %s <model.gguf> [options]\n", prog);
    fprintf(stderr, "\nGeneration options:\n");
    fprintf(stderr, "  -p <prompt>    Input prompt (or pipe via stdin)\n");
    fprintf(stderr, "  -pf <prompt>   Like -p, but wraps prompt in model-appropriate chat template\n");
    fprintf(stderr, "  --prompt-file <path>  Read the prompt from a file (for prompts too long for argv)\n");
    fprintf(stderr, "  --ppl <N>      Perplexity of the --prompt-file text in chunks of N tokens,\n"
                    "                 scored like llama-perplexity (second half of each chunk), then exit\n");
    fprintf(stderr, "  --ppl-chunks <K>  Score at most K chunks\n");
    fprintf(stderr, "  -n <int>       Max tokens to generate (default: 256)\n");
    fprintf(stderr, "  -t <float>     Temperature (default: 0.8, 0=greedy)\n");
    fprintf(stderr, "  -k <float>     Top-p / nucleus sampling (default: 0.9)\n");
    fprintf(stderr, "  -s <int>       RNG seed (default: 42)\n");
    fprintf(stderr, "  -c <int>       Context length override\n");
    fprintf(stderr, "  -j <int>       Number of threads (default: auto-detect physical cores)\n");
    fprintf(stderr, "  --mem <MB>      Pin this many MB of layers in RAM (mlock)\n");
    fprintf(stderr, "  --prefault      Prefault all model pages into RAM at load time\n");
    fprintf(stderr, "\nRoPE scaling options (context extension, matches llama.cpp flags):\n");
    fprintf(stderr, "  --rope-scaling <type> RoPE type: none, linear, yarn (default: from model)\n");
    fprintf(stderr, "  --rope-freq-scale N   RoPE freq scale (0=auto; 0.5 = 2x context)\n");
    fprintf(stderr, "  --rope-freq-base N    RoPE base frequency (0=from model)\n");
    fprintf(stderr, "  --yarn-ext-factor N   YaRN extrapolation mix factor (default: from model)\n");
    fprintf(stderr, "  --yarn-attn-factor N  YaRN attention magnitude (default: from model)\n");
    fprintf(stderr, "  --yarn-beta-fast N    YaRN low correction dim (default: from model)\n");
    fprintf(stderr, "  --yarn-beta-slow N    YaRN high correction dim (default: from model)\n");
    fprintf(stderr, "  --yarn-orig-ctx N     YaRN original context size (default: from model)\n");
    fprintf(stderr, "\nServer options:\n");
    fprintf(stderr, "  --server <model> Start HTTP server (OpenAI-compatible)\n");
    fprintf(stderr, "  --port <int>     Server port (default: 8080)\n");
    fprintf(stderr, "  --host <addr>    Server bind address (default: 0.0.0.0)\n");
    fprintf(stderr, "  --slot-save-path <dir>  Directory for /slots save/restore files\n");
    fprintf(stderr, "\nAdvanced options:\n");
    fprintf(stderr, "  --spec <type>  Speculative decoding (only \"ngram-mod\" for now)\n");
    fprintf(stderr, "  --spec-ngram-size-n <N>  N-gram lookup length for ngram-mod (default: 24)\n");
    fprintf(stderr, "  --draft-min <N>  Min draft tokens, shorter drafts discarded (default: 48)\n");
    fprintf(stderr, "  --draft-max <N>  Max draft tokens per step (default: 64)\n");
    fprintf(stderr, "  --json         Grammar-constrained JSON output mode\n");
    fprintf(stderr, "  --grammar <f>  GBNF grammar file; output is constrained to it\n");
    fprintf(stderr, "  --grammar-root <rule>  Start rule for --grammar (default: root)\n");
    fprintf(stderr, "  --cache <file> KV cache file (saves/loads prompt state)\n");
    fprintf(stderr, "  -ctk <type>    Key cache type: f16, q8_0, q4_0, tq3, tq4 (default: f16)\n");
    fprintf(stderr, "  -ctv <type>    Val cache type: f16, q8_0, q4_0, tq3, tq4 (default: f16)\n");
    fprintf(stderr, "  -khad          Apply Walsh-Hadamard rotation to K cache before quantization\n");
    fprintf(stderr, "  -vhad          Apply Walsh-Hadamard rotation to V cache before quantization\n");
#ifdef PICOLM_GPU
    fprintf(stderr, "  -ngl <int>      Layers to offload to GPU: 0=none, N>0=first N, <0=all\n");
    fprintf(stderr, "                  GLM-5: 0 = prefill-only weight streaming (no resident weights),\n");
    fprintf(stderr, "                  N = layers [0,N) resident, the rest streamed at prefill\n");
#endif
    fprintf(stderr, "\nSSM checkpoint options (Qwen3.5/3.6 only, no-op for other models):\n");
    fprintf(stderr, "  --checkpoint-max <N>        Max checkpoints to keep (default: 3 in --server, 0 otherwise)\n");
    fprintf(stderr, "  --checkpoint-every-nt <N>   Checkpoint every N tokens during prefill (default: 256)\n");
    fprintf(stderr, "  --checkpoint-every-nt-gen <N> Checkpoint every N tokens during generation (default: 0=off)\n");
    fprintf(stderr, "  --checkpoint-tail-offset <N> Checkpoint N tokens before end of prompt (default: 5)\n");
    fprintf(stderr, "  --checkpoint-rolling-interval <ms> Rolling checkpoint interval during decode (default: 10000)\n");
    fprintf(stderr, "  --ssm-serial      Use serial per-token SSM prefill (default is batched)\n");
    fprintf(stderr, "  --prefill-ubatch <N>  Chunk CLI prefill into N-token ubatches (default: whole\n");
    fprintf(stderr, "                       prompt in one batch). Use this to measure per-layer cost at\n");
    fprintf(stderr, "                       deep context: a single-batch prefill only ever reports the\n");
    fprintf(stderr, "                       start_pos=0 case. Env: PICOLM_PREFILL_UBATCH.\n");
    fprintf(stderr, "  --ssm-chunk-size <N> SSM batch chunk size (default 8; 8 is the measured\n");
    fprintf(stderr, "                       optimum for the chunked recurrence -- larger values grow\n");
    fprintf(stderr, "                       an O(cs^2) intra-chunk term. Different sizes produce slightly\n");
    fprintf(stderr, "                       different outputs due to float rounding order)\n");
    fprintf(stderr, "\nInfo options:\n");
    fprintf(stderr, "  --list-tensors   List all tensors (name, shape, type) and exit\n");
    fprintf(stderr, "  --list-kv        List all KV metadata entries and exit\n");
    fprintf(stderr, "  --dump-tensor spec  Dequantize a tensor from the RAW file bytes and\n");
    fprintf(stderr, "                   print it, then exit. spec = name[:row[:nrows[:nelem]]].\n");
    fprintf(stderr, "                   No big-endian F16-scale swap is applied, so this shows\n");
    fprintf(stderr, "                   exactly what is on disk. Env: PICOLM_DUMP_TENSOR.\n");
    fprintf(stderr, "  --benchmark [N]  Benchmark loop (N times, omit for continuous)\n");
    fprintf(stderr, "  --benchmark-live Print --benchmark-style per-layer timing during ordinary\n");
    fprintf(stderr, "                   generation. Works with --server and --cache.\n");
    #if defined(__linux__) || defined(__APPLE__)
    fprintf(stderr, "  --benchmark-threads [LIST]\n");
    fprintf(stderr, "                  Prefill once per thread count and report prefill ms / tok/s.\n");
    fprintf(stderr, "                  LIST = comma separated thread counts (default: 1,2,4,8,12,16,24).\n");
    fprintf(stderr, "                  Each run also prints the per-region busy%% table (same data\n");
    fprintf(stderr, "                  as PICOLM_THREAD_PROF=1) to stderr, so use 2>&1 to see both.\n");
#endif
    fprintf(stderr, "  --benchmark-ctx  Benchmark prefill+gen speed at growing context sizes.\n");
    fprintf(stderr, "                  Works with -c to set max context. Starts from a base prompt,\n");
    fprintf(stderr, "                  appends generated tokens, and at each step inserts 2 new tokens\n");
    fprintf(stderr, "                  before the cached content to force a fresh prefill over the\n");
    fprintf(stderr, "                  growing cached context. Outputs CSV: ctx_size,prefill_tok/s,gen_tok/s\n");
#ifdef PICOLM_GPU
    fprintf(stderr, "\nGPU debug options:\n");
    fprintf(stderr, "  --gpu-q8diff <I>    Compare the GPU vs CPU Q8_0 activation quantiser\n");
    fprintf(stderr, "  --gpu-diff <S> I O  Diff GPU kernels (IMMA vs scalar) on random input\n");
    fprintf(stderr, "                  S=seq_len, I=input_dim, O=output_dim (must be multiples of 16/8/32)\n");
    fprintf(stderr, "                  Example: --gpu-diff 32 512 1024\n");
    fprintf(stderr, "  --gpu-attn-diff <n_tok> <n_heads> <n_kv_heads> <head_dim>  Diff attention (FA2 vs scalar)\n");
    fprintf(stderr, "                  Generates random Q/K/V, runs FA2 and scalar kernels, diffs output.\n");
    fprintf(stderr, "                  n_tok must be >= 64, head_dim must be multiple of 16.\n");
    fprintf(stderr, "  --gpu-attn-scalar-diff <n_tok> <n_heads> <n_kv_heads> <head_dim>\n");
    fprintf(stderr, "                  Diff attention (warpgrp vs slow scalar) for bit-exactness.\n");
    fprintf(stderr, "                  Example: --gpu-attn-scalar-diff 64 40 8 128\n");
#endif
#ifdef PICOLM_VIZ
    fprintf(stderr, "\nVisualization options:\n");
    fprintf(stderr, "  --viz             Start VNC visualization server (requires PICOLM_VIZ)\n");
    fprintf(stderr, "  --viz-port <int>  VNC port (default: 5900)\n");
    fprintf(stderr, "  --viz-res WxH     VNC resolution (default: 800x480)\n");
#endif
}

static char *read_stdin(void) {
    size_t cap = 4096, len = 0;
    char *buf = (char *)malloc(cap);
    if (!buf) return NULL;

    int ch;
    while ((ch = fgetc(stdin)) != EOF) {
        if (len + 1 >= cap) {
            cap *= 2;
            char *tmp = (char *)realloc(buf, cap);
            if (!tmp) { free(buf); return NULL; }
            buf = tmp;
        }
        buf[len++] = (char)ch;
    }
    buf[len] = '\0';
    return buf;
}

/* ---- Benchmark mode ---- */

/* Per-iteration stats */
typedef struct {
    /* Accumulators */
    double prefill_total_ms;       /* total prefill time */
    double gen_total_ms;           /* total generation time */
    int    prefill_layer_count;    /* total layers processed in prefill */
    int    gen_layer_count;        /* total layers processed in gen */
    /* Per-layer ring buffer (last N layers) for ETA */
#define BENCH_LAYER_HISTORY 32
    double layer_times[BENCH_LAYER_HISTORY];  /* recent layer times in ms */
    int    layer_hist_idx;
    int    layer_hist_count;
    /* Running stats */
    double layer_avg_ms;
    double layer_sum_ms;
    int    layer_total_count;
    /* Model info (set once) */
    int    n_layers;
    size_t layer_weight_sizes[128];  /* per-layer weight size in bytes */
    int    n_active_layers;
    /* Current phase */
    int    is_prefill;
    int    n_prompt_tokens;
    /* Page fault counts */
    long total_minflt;
    long total_majflt;
    /* Iteration counter */
    int iteration;
    /* Tokens generated in this iteration */
    int gen_tokens;
} bench_ctx_t;

static void bench_callback(int layer, int is_prefill, double elapsed_ms, long minflt, long majflt, void *user_data) {
    bench_ctx_t *bc = (bench_ctx_t *)user_data;
    bc->total_minflt += minflt;
    bc->total_majflt += majflt;

    /* Add to ring buffer */
    int idx = bc->layer_hist_idx % BENCH_LAYER_HISTORY;
    bc->layer_times[idx] = elapsed_ms;
    bc->layer_hist_idx++;
    if (bc->layer_hist_count < BENCH_LAYER_HISTORY) bc->layer_hist_count++;

    /* Running average */
    bc->layer_sum_ms += elapsed_ms;
    bc->layer_total_count++;
    bc->layer_avg_ms = bc->layer_sum_ms / bc->layer_total_count;

    if (is_prefill) {
        bc->prefill_total_ms += elapsed_ms;
        bc->prefill_layer_count++;
    } else {
        bc->gen_total_ms += elapsed_ms;
        bc->gen_layer_count++;
    }

    /* layers_done is the count *after* this layer, used for ETA */
    int layers_done = is_prefill ? bc->prefill_layer_count : bc->gen_layer_count;

    /* Compute ETA using recent average (ring buffer), not the all-time average.
     * The all-time average can be skewed by slow prefill layers from earlier
     * in the iteration. The ring buffer of the last 32 layers gives a more
     * accurate picture of current performance. */
    double recent_avg_ms = 0;
    {
        double ring_sum = 0;
        int ring_count = 0;
        for (int i = 0; i < bc->layer_hist_count; i++) {
            ring_sum += bc->layer_times[i];
            ring_count++;
        }
        recent_avg_ms = ring_count > 0 ? ring_sum / ring_count : bc->layer_avg_ms;
    }

    int layers_remaining;
    if (is_prefill) {
        /* Prefill: ETA to complete the prefill phase */
        layers_remaining = bc->n_active_layers - layers_done;
    } else {
        /* Generation: ETA to the NEXT token (end of current forward pass).
         * layers_done wraps every n_active_layers. When layers_done is a
         * multiple of n_active_layers, the current token just completed. */
        int layers_in_token = layers_done % bc->n_active_layers;
        layers_remaining = (layers_in_token == 0) ? 0 : (bc->n_active_layers - layers_in_token);
    }
    double eta_ms = layers_remaining * recent_avg_ms;
    double eta_sec = eta_ms / 1000.0;

    /* Effective weight throughput: weight_bytes / elapsed_ms.
     * This captures the combined I/O + compute bottleneck - how fast the layer
     * "consumes" its own weights end-to-end. */
    size_t wsize = 0;
    if (layer >= 0 && layer < bc->n_layers) {
        wsize = bc->layer_weight_sizes[layer];
    }
        double wt_mbs = 0; /* MB/s effective weight throughput */
    if (elapsed_ms > 0 && wsize > 0) {
        wt_mbs = (double)wsize / (elapsed_ms / 1000.0) / (1024.0 * 1024.0);
    }

    /* Format ETA */
    char eta_str[32];
    if (eta_sec < 1.0) snprintf(eta_str, sizeof(eta_str), "%.0fms", eta_sec * 1000.0);
    else if (eta_sec < 60.0) snprintf(eta_str, sizeof(eta_str), "%.1fs", eta_sec);
    else snprintf(eta_str, sizeof(eta_str), "%.0fm%.0fs", eta_sec / 60.0, fmod(eta_sec, 60.0));

    /* Format I/O column: weight throughput + I/O fraction */
    char bw_str[64];
    if (wsize > 0 && wt_mbs > 0) {
        /* Compute I/O fraction: what % of the effective throughput is actual I/O */
        double io_bytes = (double)majflt * 4096;
        double io_mbs = elapsed_ms > 0 ? io_bytes / (elapsed_ms / 1000.0) / (1024.0 * 1024.0) : 0;
        double io_pct = (wt_mbs > 0) ? (io_mbs / wt_mbs) * 100.0 : 0;
        /* Also compute "cache I/O" fraction from minor faults */
        double cache_bytes = (double)minflt * 4096;
        double cache_mbs = elapsed_ms > 0 ? cache_bytes / (elapsed_ms / 1000.0) / (1024.0 * 1024.0) : 0;
        double cache_pct = (wt_mbs > 0) ? (cache_mbs / wt_mbs) * 100.0 : 0;

        if (wt_mbs >= 100.0)
            snprintf(bw_str, sizeof(bw_str), "%.0fMB/s io=%.0f%% cache=%.0f%%", wt_mbs, io_pct, cache_pct);
        else if (wt_mbs >= 1.0)
            snprintf(bw_str, sizeof(bw_str), "%.1fMB/s io=%.0f%% cache=%.0f%%", wt_mbs, io_pct, cache_pct);
        else
            snprintf(bw_str, sizeof(bw_str), "%.0fKB/s io=%.0f%% cache=%.0f%%", wt_mbs*1024.0, io_pct, cache_pct);
    } else {
        snprintf(bw_str, sizeof(bw_str), "?MB/s");
    }

    /* Format page faults */
    /* Print per-layer line */
    const char *phase = is_prefill ? "Prefill" : "Gen";
    fprintf(stderr, "%s [layer %d/%d]: %6.1fms  %-8s  %-14s",
            phase, layer, bc->n_active_layers, elapsed_ms, eta_str, bw_str);
    if (minflt > 0 || majflt > 0) {
        fprintf(stderr, " [pf=%lu+%lu]", (unsigned long)minflt, (unsigned long)majflt);
    }
    fprintf(stderr, "\n");
}

/* ---- --benchmark-live ----------------------------------------------------
 *
 * Emits the same per-layer line format as --benchmark, but during ORDINARY
 * generation instead of replacing it. --benchmark is a separate mode that runs
 * its own prompt loop, so it cannot be combined with --cache / --checkpoint-max
 * / a real prompt file -- which is exactly the configuration needed to reproduce
 * the long-context hiccup (an ~80k-token cached KV plus a ~2k-token append).
 *
 * Deliberately does NOT reuse bench_ctx_t/bench_callback: that path computes an
 * ETA from a 32-layer ring buffer and resets it per iteration, all of which is
 * meaningless here and would print a misleading ETA column. This just reports
 * the raw per-layer cost and the numbers needed to interpret a spike.
 *
 * What actually finds the hiccup: a ~1 s stall on one layer among 64 otherwise
 * ~130 ms layers stands out immediately as an outlier in this stream, and the
 * pf=/io=/cache= columns say whether it was page faults, real I/O, or pure CPU.
 * The layer index also identifies WHICH layer -- the reported spikes were at or
 * just before the full-attention layers, which is a strong structural clue. */
static void live_bench_cb(int layer, int is_prefill, double elapsed_ms, long minflt, long majflt, void *ud) {
    const bench_ctx_t *bc = (const bench_ctx_t *)ud;
    int n_active = bc ? bc->n_active_layers : 0;

    size_t wsize = 0;
    if (bc && layer >= 0 && layer < 128) wsize = bc->layer_weight_sizes[layer];
    double wt_mbs = (elapsed_ms > 0 && wsize > 0)
                  ? (double)wsize / (elapsed_ms / 1000.0) / (1024.0 * 1024.0) : 0;

    char bw_str[96];
    if (wsize > 0 && wt_mbs > 0) {
        double io_pct = 0, cache_pct = 0;
        if (majflt > 0) io_pct = ((double)majflt * 4096 / (elapsed_ms / 1000.0) / (1024.0 * 1024.0)) / wt_mbs * 100.0;
        if (minflt > 0) cache_pct = ((double)minflt * 4096 / (elapsed_ms / 1000.0) / (1024.0 * 1024.0)) / wt_mbs * 100.0;
        if (wt_mbs >= 100.0)
            snprintf(bw_str, sizeof(bw_str), "%.0fMB/s io=%.0f%% cache=%.0f%%", wt_mbs, io_pct, cache_pct);
        else if (wt_mbs >= 1.0)
            snprintf(bw_str, sizeof(bw_str), "%.1fMB/s io=%.0f%% cache=%.0f%%", wt_mbs, io_pct, cache_pct);
        else
            snprintf(bw_str, sizeof(bw_str), "%.0fKB/s io=%.0f%% cache=%.0f%%", wt_mbs * 1024.0, io_pct, cache_pct);
    } else {
        snprintf(bw_str, sizeof(bw_str), "?MB/s");
    }

    fprintf(stderr, "%s [layer %d/%d]: %6.1fms  %-14s",
            is_prefill ? "Prefill" : "Gen", layer, n_active, elapsed_ms, bw_str);
    if (minflt > 0 || majflt > 0)
        fprintf(stderr, " [pf=%lu+%lu]", (unsigned long)minflt, (unsigned long)majflt);
    fprintf(stderr, "\n");
    fflush(stderr);
}

/* Print benchmark summary */
static void bench_summary(const bench_ctx_t *bc, int iteration, double wall_sec) {
    fprintf(stdout, "\n--- Iteration %d (%.2fs wall) ---\n", iteration, wall_sec);
    if (bc->prefill_layer_count > 0) {
        double prefill_tok_s = (bc->prefill_total_ms > 0) ?
            (double)bc->n_prompt_tokens / (bc->prefill_total_ms / 1000.0) : 0;
        fprintf(stdout, "  Prefill: %d tokens, %d layers, %.1fms (%.1f tok/s, %.1fms/layer)\n",
                bc->n_prompt_tokens, bc->prefill_layer_count,
                bc->prefill_total_ms, prefill_tok_s,
                bc->prefill_total_ms / bc->prefill_layer_count);
    }
    if (bc->gen_layer_count > 0) {
        double gen_tok_s = (bc->gen_total_ms > 0) ?
            (double)bc->gen_tokens / (bc->gen_total_ms / 1000.0) : 0;
        fprintf(stdout, "  Generation: %d tokens, %d layers, %.1fms (%.1f tok/s, %.1fms/token)\n",
                bc->gen_tokens, bc->gen_layer_count,
                bc->gen_total_ms, gen_tok_s,
                bc->gen_total_ms / bc->gen_tokens);
    }
    if (bc->total_minflt > 0 || bc->total_majflt > 0) {
        fprintf(stdout, "  Page faults: %lu minor, %lu major\n",
                (unsigned long)bc->total_minflt, (unsigned long)bc->total_majflt);
    }
    fprintf(stdout, "  Total wall time: %.2fs\n", wall_sec);
    fprintf(stdout, "----------------------------------\n\n");
}

#if defined(__linux__) || defined(__APPLE__)
/* Thread-scaling benchmark: --benchmark-threads [LIST]
 *
 * Reloads the model once per thread count (the pool is created once per process and
 * its physical size is fixed, so a sweep has to be separate runs) and prints, per
 * thread count: prefill tok/s, and for the heaviest parallel regions the wall time,
 * aggregate CPU time and busy% (= cpu / (wall * threads)).
 *
 * busy% is the number that separates the three ways a threaded prefill loses time:
 *   - ~100% and tok/s still flat:        the kernel itself is memory-bound
 *   - well below 100%:                   uneven work split, or tasks too small to
 *                                        amortise the dispatch (barrier-bound)
 *   - 100% but per-thread throughput
 *     drops as threads are added:        cache/bandwidth contention
 * Compare against `-j 1` in the same table: it is the per-thread baseline.
 *
 * The model is reloaded via a re-exec so the thread pool of the previous count does
 * not linger; PICOLM_BENCH_THREADS_CHILD marks the child to avoid an endless loop.
 */
static void benchmark_thread_scaling(const char *model_path, const char *prompt,
        int ctx_size_limit, const sampling_params_t *sparams, int max_tokens,
        uint64_t seed, int num_threads, int do_prefault, const char *list,
        int argc, char *argv[]) {
    (void)sparams; (void)seed;

    /* Child mode: this process runs exactly one thread count and reports. */
    const char *child = getenv("PICOLM_BENCH_THREADS_CHILD");
    if (child && *child) {
        num_threads = atoi(child);
        if (num_threads < 1) num_threads = 1;
        tensor_thread_profile_set(1);
        model_set_prefault(do_prefault);
        model_t model;
        if (model_load(&model, model_path, ctx_size_limit, KV_CACHE_F16, KV_CACHE_F16,
                       0, 0, num_threads) != 0) {
            fprintf(stderr, "ERROR: failed to load model (see above)\n");
            exit(1);
        }
        tensor_set_threads(num_threads);
        tensor_threadpool_init(num_threads);

        tokenizer_t tokenizer;
        int use_qwen = qwen_tokenize_should_use(&model);
        qwen_enc_t enc;
        if (use_qwen) {
            if (qwen_tokenize_init(&enc, &model) != 0) {
                fprintf(stderr, "ERROR: qwen tokenizer init failed\n");
                return;
            }
        } else {
            tokenizer_load(&tokenizer, &model);
        }

        /* default prompt: ~100 tokens of filler, which is what makes prefill GEMMs
         * big enough for the thread count to matter (a 5-token prompt is dominated
         * by weight streaming and measures nothing) */
        static const char fallback[] =
            "000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000: Write a quicksort in C";
        const char *p = (prompt && *prompt) ? prompt : fallback;
        int n = 0;
        int *toks;
        if (use_qwen) {
            /* first call with cap 0 returns the token count (negative if -n was given) */
            /* encode straight into a generously sized buffer: qwen_tokenize_encode()
             * returns the number of tokens WRITTEN, so asking with cap 0 returns 0
             * (it does not probe the length despite what some call sites assume). */
            toks = malloc(8192 * sizeof(int));
            n = qwen_tokenize_encode(&enc, p, toks, 8192);
            if (n < 1) { fprintf(stderr, "ERROR: tokenizer produced no tokens\n"); free(toks); return; }
        } else {
            toks = malloc(8192 * sizeof(int));
            n = tokenizer_encode(&tokenizer, p, toks, 8192, model.tok_add_bos);
            if (n < 1) { fprintf(stderr, "ERROR: tokenizer returned 0 tokens\n"); free(toks); return; }
        }
        if (ctx_size_limit > 0 && n > ctx_size_limit) n = ctx_size_limit;

        /* warm the weights (and the pool) so the timing is not a page-fault measurement */
        model_forward_prefill(&model, toks, n, 0, NULL);
        model_recurrent_state_reset(&model);
        if (model.state.kv_block) memset(model.state.kv_block, 0, model.state.kv_size);
        tensor_thread_profile_reset();   /* profile only the timed run */

        double t0 = get_time_ms();
        model_forward_prefill(&model, toks, n, 0, NULL);
        double dt = get_time_ms() - t0;

        /* one machine-readable summary line the parent parses */
        printf("RESULT %d %.3f %.3f\n", num_threads, dt, n > 0 ? n / (dt / 1000.0) : 0.0);
        fflush(stdout);
        /* tensor_thread_profile_print() runs from atexit and prints the region table */
        free(toks);
        return;
    }

    /* Parent: parse the list, re-exec once per thread count. */
    int counts[64], nc = 0;
    if (list && *list) {
        const char *q = list;
        while (*q && nc < 64) {
            char *e; long v = strtol(q, &e, 10);
            if (e == q) break;
            if (v >= 1) counts[nc++] = (int)v;
            q = e; while (*q == ',' || *q == ' ') q++;
        }
    }
    if (nc == 0) {
        int def[] = { 1, 2, 4, 8, 12, 16, 24 };
        for (int i = 0; i < 7; i++) counts[nc++] = def[i];
    }

    fprintf(stdout, "\n=== thread scaling (prefill) ===\n");
    fprintf(stdout, "  model: %s\n", model_path);
    fprintf(stdout, "  %4s %12s %10s\n", "-j", "prefill ms", "tok/s");
    for (int i = 0; i < nc; i++) {
        char jb[16]; snprintf(jb, sizeof jb, "%d", counts[i]);
        setenv("PICOLM_BENCH_THREADS_CHILD", jb, 1);
        /* rebuild argv from the original, dropping --benchmark-threads and its arg */
        char *argv2[64]; int ac = 0;
        argv2[ac++] = argv[0];
        for (int a = 1; a < argc && ac < 60; a++) {
            if (!strcmp(argv[a], "--benchmark-threads")) {
                /* skip the arg value too if it looks like a number list */
                if (a + 1 < argc && argv[a+1][0] != '-') a++;
                continue;
            }
            argv2[ac++] = argv[a];
        }
        argv2[ac] = NULL;
        /* append "-j <count>" (ac <= 60, so there is always room for two more) */
        char *jarg = malloc(8), *jval = malloc(16);
        snprintf(jarg, 8, "-j");
        snprintf(jval, 16, "%d", counts[i]);
        argv2[ac++] = jarg; argv2[ac++] = jval; argv2[ac] = NULL;

        fflush(stdout); fflush(stderr);
        /* capture the child's stdout so the RESULT line becomes a table row
         * (the child's region profile goes to stderr and stays visible) */
        int pipefd[2];
        if (pipe(pipefd) != 0) { fprintf(stderr, "pipe failed\n"); break; }
        pid_t pid = fork();
        if (pid == 0) {
            close(pipefd[0]);
            dup2(pipefd[1], STDOUT_FILENO);
            close(pipefd[1]);
            execv(argv2[0], argv2);
            fprintf(stderr, "execv failed: %s\n", strerror(errno));
            _exit(127);
        }
        close(pipefd[1]);
        FILE *rf = fdopen(pipefd[0], "r");
        char line[512];
        double ms = -1, tps = -1;
        while (rf && fgets(line, sizeof line, rf)) {
            if (!strncmp(line, "RESULT ", 7)) sscanf(line + 7, "%*d %lf %lf", &ms, &tps);
        }
        if (rf) fclose(rf);
        int status = 0;
        waitpid(pid, &status, 0);
        if (ms > 0) fprintf(stdout, "  %4d %12.0f %10.1f\n", counts[i], ms, tps);
        free(jarg); free(jval);
        if (status != 0) fprintf(stdout, "  %4d %12s %10s   (failed)\n", counts[i], "-", "-");
        fflush(stdout);
    }
    fprintf(stdout, "\n  Look at 'busy%%' in each region table above: it is per-thread CPU time\n"
                    "  divided by wall*threads, so 100%% means every thread worked the whole\n"
                    "  region. Rectangles well below 100%% are unevenly split or too small.\n");
}
#endif /* __linux__ || __APPLE__ */

/* Context scaling benchmark: --benchmark-ctx
 * Mirrors bench5.py: starts from a base prompt, generates tokens,
 * then at each step appends the base prompt again to force a prefill
 * over the growing cached context. Reports prefill and gen tok/s at
 * each context size.
 *
 * The key difference from the main generation loop:
 * - We ignore EOS tokens (force continue)
 * - We measure timing per step
 * - We output CSV: ctx_size,prefill_tok/s,gen_tok/s
 */
static void benchmark_context_scaling(const char *model_path, const char *base_prompt,
        int ctx_size_limit, const sampling_params_t *sparams, int max_tokens,
        uint64_t seed, int num_threads, int do_prefault,
        kv_cache_type_t kv_type_k, kv_cache_type_t kv_type_v, int prompt_flag_f) {

    fprintf(stderr, "Loading model '%s'...\n", model_path);

    /* Resolve thread count: if not specified, auto-detect physical cores */
    if (num_threads <= 0) {
        num_threads = tensor_default_threads();
    }

    /* Enable prefaulting before model load (affects mmap_file in model_load) */
    model_set_prefault(do_prefault);

    model_t model;
    if (model_load(&model, model_path, ctx_size_limit,
            kv_type_k, kv_type_v, 0, 0, num_threads) != 0) {
        fprintf(stderr, "ERROR: failed to load model '%s' (see error above)\n", model_path);
        exit(1);
    }

    /* Use the model's GGUF context length if -c was not specified */
    int ctx = ctx_size_limit > 0 ? ctx_size_limit : model.config.max_seq_len;

    /* Initialize threading infrastructure (was missing, causing 1-thread fallback) */
    tensor_set_threads(num_threads);
    tensor_threadpool_init(num_threads);
    fprintf(stderr, "Benchmark: using %d threads\n", num_threads);

    fprintf(stderr, "Loading tokenizer...\n");
    tokenizer_t tokenizer;
    int use_qwen_tok = qwen_tokenize_should_use(&model);
    qwen_enc_t qwen_enc;
    if (use_qwen_tok) {
        qwen_tokenize_init(&qwen_enc, &model);
        tokenizer.bos_id = qwen_enc.bos_id;
        tokenizer.eos_id = qwen_enc.eos_id;
        tokenizer.vocab_size = qwen_enc.vocab_size;
    } else {
        tokenizer_load(&tokenizer, &model);
    }

    /* Tokenize base prompt. `-pf` must be honoured HERE too: this function
     * has its own model_load() and returns before the main path reaches its
     * apply_chat_template() call, so a benchmark run with -pf would otherwise
     * measure the raw, untemplated prompt. */
    if (prompt_flag_f) {
        char *templated = apply_chat_template(model_path, &model, base_prompt);
        if (templated) {
            fprintf(stderr, "Applied chat template\n");
            base_prompt = templated;
        } else {
            fprintf(stderr, "WARN: failed to apply chat template, using raw prompt\n");
        }
    }

    int *base_tokens = NULL;
    int n_base = 0;
    if (use_qwen_tok) {
        /* qwen_tokenize_encode() returns the number of tokens WRITTEN, so it
         * cannot be probed with cap 0 -- that returns 0, not the length, and a
         * 0-token "base prompt" made every prefill in this benchmark a no-op
         * (0.0 prefill tok/s). Encode straight into a generously sized buffer. */
        int cap = (int)strlen(base_prompt) + 16;
        base_tokens = malloc((size_t)(cap + 1) * sizeof(int));
        n_base = qwen_tokenize_encode(&qwen_enc, base_prompt, base_tokens, cap);
        if (n_base < 0) n_base = 0;
    } else {
        base_tokens = malloc(1024 * sizeof(int));
        n_base = tokenizer_encode(&tokenizer, base_prompt, base_tokens, 1024, model.tok_add_bos);
        if (n_base < 0) n_base = 0;
    }

    fprintf(stderr, "Base prompt: %d tokens\n", n_base);

    if (n_base < 1) {
        fprintf(stderr, "ERROR: base prompt tokenized to 0 tokens, nothing to benchmark\n");
        exit(1);
    }

    /* Init sampler */
    sampler_t sampler;
    /* Was sampler_init(&sampler, temperature, 0.95f, top_k, 0.05f, seed):
     * a literal top_p AND min_p here meant --top-p / --min-p were silently
     * ignored by the benchmark, so it measured a different sampler than the
     * CLI's own generation loop. */
    sampler_init(&sampler, sparams, seed);

    /* Truncate base prompt if it exceeds context size */
    if (n_base > ctx) {
        fprintf(stderr, "Truncating base prompt from %d to %d tokens to fit context %d\n",
                n_base, ctx, ctx);
        n_base = ctx;
    }

    /* Allocate prompt buffer (grows as context grows) */
    int *prompt_tokens = malloc(ctx * sizeof(int));
    memcpy(prompt_tokens, base_tokens, n_base * sizeof(int));
    int total_tokens = n_base;

    /* Output CSV header to stdout for easy redirection */
    fprintf(stdout, "ctx_size,prefill_tok/s,gen_tok/s\n");
    fflush(stdout);

    /* Benchmark loop: grow context incrementally, measuring speed at each step.
     * Each step prepends the user's base prompt (-p) before the cached
     * content. Only the new tokens are prefilled, but attention scans
     * over the entire growing cached context.
     *
     * -p controls the prefill length per step (use ~70+ tokens to trigger FA2).
     * -n controls tokens generated per step (context growth rate).
     * -c controls max context size.
     *
     * The KV cache accumulates: start_pos tracks the cached position. */
    srand48(seed);
    int chunk_size = max_tokens;  /* tokens to generate per step */
    int start_pos = 0;  /* current KV cache position */

    /* The loop needs at least ONE step to fit, i.e. n_base + chunk_size <= ctx.
     * Otherwise a long -p / -pf prompt under a small -c prints nothing but the
     * CSV header, which reads as "the benchmark is broken". Shrink what we can
     * and say so. */
    if (n_base + chunk_size > ctx) {
        int new_chunk = ctx - n_base;
        if (new_chunk >= 1) {
            fprintf(stderr, "Capping -n from %d to %d so one benchmark step fits in -c %d\n",
                    chunk_size, new_chunk, ctx);
            chunk_size = new_chunk;
        } else {
            fprintf(stderr, "ERROR: base prompt (%d tokens) leaves no room for a step in -c %d.\n",
                    n_base, ctx);
            fprintf(stderr, "       Raise -c above %d, or shorten the prompt.\n", n_base + 1);
            exit(1);
        }
    }

    while (start_pos + n_base + chunk_size <= ctx) {
        /* Build the new prompt segment: just the base prompt */
        int *new_prompt = malloc(n_base * sizeof(int));
        memcpy(new_prompt, base_tokens, n_base * sizeof(int));

        /* Record context size BEFORE prefill (the cached part) */
        int ctx_at_step = start_pos;

        /* Prefill only the NEW tokens at start_pos */
#ifdef PICOLM_CUDA
        if (ctx_at_step > 800) { cudaProfilerStart(); }
#endif
        double t0 = get_time_ms();

        float *logits = NULL;
#ifdef PICOLM_GPU
        if (getenv("PICOLM_BENCH_DBG"))
            fprintf(stderr, "[PICOLM] prefill path: PICOLM_GPU=%s kv_active=%d\n",
                    getenv("PICOLM_GPU") ? getenv("PICOLM_GPU") : "(null)", model.gpu.kv_active);
        if (getenv("PICOLM_GPU") && model.gpu.kv_active) {
            /* KV cache comparison: run both CPU and GPU prefills, compare */
            if (getenv("PICOLM_KV_COMPARE")) {
                fprintf(stderr, "[PICOLM] KV_COMPARE triggered, calling _kv_compare_prefills\n");
                extern void _kv_compare_prefills(model_t *m, int *tokens, int n_tokens, int device);
                _kv_compare_prefills(&model, new_prompt, n_base, 0);
            }
            logits = model_forward_prefill_gpu(&model, new_prompt, n_base, start_pos, NULL);
            if (!logits)
#endif
                logits = model_forward_prefill(&model, new_prompt, n_base, start_pos, NULL);
#ifdef PICOLM_GPU
        } else
#endif
        {
            logits = model_forward_prefill(&model, new_prompt, n_base, start_pos, NULL);
        }

        if (!logits) {
            fprintf(stderr, "FATAL: prefill returned NULL, cannot generate\n");
            return;
        }

        double t_prefill = get_time_ms();
#ifdef PICOLM_CUDA
        if (ctx_at_step > 800) { cudaProfilerStop(); }
#endif
        float prefill_ms = (float)(t_prefill - t0);
        start_pos += n_base;  /* advance cached position past new tokens */

        /* Generate tokens (these are also cached incrementally) */
        int pos = start_pos - 1;
        int n_gen = 0;
        for (; n_gen < chunk_size; n_gen++) {
            if (!logits) break;
            if (getenv("PICOLM_LOGITS_DUMP"))
                dump_top_logits(logits, model.config.vocab_size, start_pos - 1 + n_gen, 5);
            int next = sampler_sample(&sampler, logits, model.config.vocab_size);

            total_tokens++;
            if (total_tokens <= ctx)
                prompt_tokens[total_tokens - 1] = next;

            #ifdef PICOLM_GPU
            logits = model_forward_gpu(&model, next, pos);
            if (!logits) logits = model_forward(&model, next, pos);
#else
            logits = model_forward(&model, next, pos);
#endif
            pos++;
            start_pos++;  /* advance past generated token */
        }

        double t_end = get_time_ms();
        float gen_ms = (float)(t_end - t_prefill);

        float prefill_tok_per_sec = (prefill_ms > 0) ? ((float)n_base * 1000.0f / prefill_ms) : 0;
        float gen_tok_per_sec = (gen_ms > 0) ? ((float)n_gen * 1000.0f / gen_ms) : 0;

        fprintf(stdout, "%d,%.1f,%.1f\n", ctx_at_step, prefill_tok_per_sec, gen_tok_per_sec);
        fflush(stdout);

        free(new_prompt);

        }

    free(prompt_tokens);
    if (use_qwen_tok) free(base_tokens);
    else free(base_tokens);
    {   /* dump the DeepSeek V4.1 decode phase profile, if enabled */
        dsv41_dec_prof_dump();
    }
}

#ifdef PICOLM_GPU
#ifdef PICOLM_CUDA
#include <cuda_runtime.h>
#else
/* HIP: no raw CUDA API needed in picolm.c; all GPU ops go through
 * picolm_gpu_* C bindings which handle HIP/CUDA abstraction internally.
 * The --gpu-diff test requires CUDA, so it's disabled for HIP. */
#endif

/* Full struct definition needed from C (forward decl in tensor.h is opaque) */
struct picolm_gpu_tensor {
    void *weights;
    int qtype;
    int I, O, device;
    size_t row_bytes;
    int block_size;
    int tracked;
    int zero_copy;
};

#ifdef PICOLM_CUDA
/* GPU kernel diff test: quantize random input to Q8_0, run IMMA and scalar
 * matmul on the same data, diff outputs. Used to validate kernel correctness. */
/* --gpu-q8diff <I>: does the GPU activation quantiser produce the SAME Q8_0
 * bytes as the CPU's quantize_row_q8_0 for the same input row?
 *
 * This exists because it decides the shape of the next large piece of work.
 * The GPU has only a Q8_0 activation quantiser (32-value blocks with an fp16
 * scale) while the CPU's K-quant matmuls use Q8_K (256-value super-blocks with
 * per-sub-block scales). That is a documented, accepted difference -- but at
 * 9848 tokens of context GPU and CPU prefill produce different argmaxes, and
 * the accumulated drift is the leading explanation.
 *
 *   if the int8 payloads and the d values agree EXACTLY -> the Q8_0 quantiser
 *      is not the divergence, a device Q8_K would NOT fix long context, and it
 *      is purely a performance item.
 *   if they differ -> one root cause behind both the correctness problem and
 *      the prefill cost, and the device Q8_K work is unambiguously worth it.
 */
static void gpu_q8_quant_diff(int I) {
    extern int picolm_gpu_q8_quant_diff(int I);
    int rc = picolm_gpu_q8_quant_diff(I);
    exit(rc == 0 ? 0 : 1);
}

static void gpu_matmul_diff(int S, int I, int O) {
    if (I % 32 != 0) { fprintf(stderr, "I must be multiple of 32\n"); exit(1); }
    if (S % 16 != 0) { fprintf(stderr, "S must be multiple of 16\n"); exit(1); }
    if (O % 8 != 0) { fprintf(stderr, "O must be multiple of 8\n"); exit(1); }

    size_t ib = (size_t)S * I * sizeof(float);
    size_t ob = (size_t)S * O * sizeof(float);

    float *x = (float *)malloc(ib);
    float *y_imma = (float *)malloc(ob);
    float *y_scalar = (float *)malloc(ob);
    if (!x || !y_imma || !y_scalar) { fprintf(stderr, "OOM\n"); exit(1); }

    /* Generate random weights as Q8_0 blocks on host */
    int n_blocks = I / 32;
    size_t w_bytes = (size_t)O * (2 + 32 * n_blocks);
    uint8_t *w = (uint8_t *)malloc(w_bytes);
    if (!w) { fprintf(stderr, "OOM\n"); exit(1); }

    srand48(42);
    for (int i = 0; i < S * I; i++) x[i] = (float)(drand48() * 2.0 - 1.0);

    for (int o = 0; o < O; o++) {
        for (int b = 0; b < n_blocks; b++) {
            uint8_t *blk = w + (size_t)o * (2 + 32 * n_blocks) + b * 34;
            float d = 0.01f + (float)drand48() * 0.1f;
            /* FP16 conversion: use simple bit hack matching CPU path */
            union { uint32_t u; float f; } u32;
            u32.f = d;
            uint16_t d16 = (uint16_t)(u32.u >> 16); /* crude but works for positive floats */
            blk[0] = d16 & 0xFF;
            blk[1] = (d16 >> 8) & 0xFF;
            for (int j = 0; j < 32; j++)
                blk[2 + j] = (uint8_t)((int)(drand48() * 256) - 128);
        }
    }

    void *d_x, *d_y_imma, *d_y_scalar, *d_w;
    cudaError_t e;
    if ((e = cudaMalloc(&d_x, ib)) != cudaSuccess) { fprintf(stderr, "cudaMalloc x: %s\n", cudaGetErrorString(e)); exit(1); }
    if ((e = cudaMalloc(&d_y_imma, ob)) != cudaSuccess) { fprintf(stderr, "cudaMalloc y: %s\n", cudaGetErrorString(e)); exit(1); }
    if ((e = cudaMalloc(&d_y_scalar, ob)) != cudaSuccess) { fprintf(stderr, "cudaMalloc y: %s\n", cudaGetErrorString(e)); exit(1); }
    if ((e = cudaMalloc(&d_w, w_bytes)) != cudaSuccess) { fprintf(stderr, "cudaMalloc w: %s\n", cudaGetErrorString(e)); exit(1); }
    cudaMemcpy(d_x, x, ib, cudaMemcpyHostToDevice);
    cudaMemcpy(d_w, w, w_bytes, cudaMemcpyHostToDevice);

    struct picolm_gpu_tensor tensor;
    memset(&tensor, 0, sizeof(tensor));
    tensor.I = I;
    tensor.O = O;
    tensor.qtype = 8; /* GGUF_TYPE_Q8_0 */
    tensor.row_bytes = 2 + 32 * n_blocks;
    tensor.weights = d_w;
    tensor.device = 0;

    if (!picolm_gpu_matmul(&tensor, y_imma, x, S, 0)) {
        fprintf(stderr, "IMMA matmul failed (I=%d O=%d S=%d, need I>=512 O>=256)\n", I, O, S); exit(1);
    }

    setenv("PICOLM_FORCE_F32_MATMUL", "1", 1);
    if (!picolm_gpu_matmul(&tensor, y_scalar, x, S, 0)) {
        fprintf(stderr, "Scalar matmul failed\n"); exit(1);
    }
    unsetenv("PICOLM_FORCE_F32_MATMUL");

    float max_abs_err = 0.0f, max_rel_err = 0.0f;
    int max_err_pos = 0;
    size_t n = (size_t)S * O;
    for (size_t i = 0; i < n; i++) {
        float diff = y_imma[i] - y_scalar[i];
        if (diff < 0) diff = -diff;
        float rel = (fabsf(y_scalar[i]) > 1e-8f) ? diff / fabsf(y_scalar[i]) : diff;
        if (diff > max_abs_err) {
            max_abs_err = diff; max_rel_err = rel; max_err_pos = (int)i;
        }
    }

    int sy = max_err_pos / O, oy = max_err_pos % O;
    fprintf(stderr, "GPU kernel diff: S=%d I=%d O=%d, %zu elements\n", S, I, O, n);
    fprintf(stderr, "  max_abs_err = %.6f (at s=%d, o=%d)\n", max_abs_err, sy, oy);
    fprintf(stderr, "  max_rel_err = %.6f\n", max_rel_err);
    fprintf(stderr, "  y_imma[%d][%d] = %f\n", sy, oy, y_imma[max_err_pos]);
    fprintf(stderr, "  y_scalar[%d][%d] = %f\n", sy, oy, y_scalar[max_err_pos]);

    if (max_rel_err > 0.01f) {
        fprintf(stderr, "  RESULT: FAIL (rel_err > 1%%)\n");
    } else {
        fprintf(stderr, "  RESULT: PASS (rel_err <= 1%%)\n");
    }

    cudaFree(d_x); cudaFree(d_y_imma); cudaFree(d_y_scalar); cudaFree(d_w);
    free(x); free(y_imma); free(y_scalar); free(w);
}
#endif /* PICOLM_CUDA */

/* GPU attention diff test: generate random Q/K/V, run FA2 and scalar
 * attention kernels, diff the output. No model needed. */
static void gpu_attn_diff_test(int n_tokens, int n_heads, int n_kv_heads, int head_dim) {
    if (n_tokens < 64) { fprintf(stderr, "n_tokens must be >= 64\n"); exit(1); }
    if (head_dim % 16 != 0) { fprintf(stderr, "head_dim must be multiple of 16\n"); exit(1); }
    if (n_heads % n_kv_heads != 0) { fprintf(stderr, "n_heads must be multiple of n_kv_heads\n"); exit(1); }

    /* Initialize GPU */
    int devs[1] = {0};
    if (!picolm_gpu_init(devs, 1)) { fprintf(stderr, "GPU init failed\n"); exit(1); }

    size_t q_bytes = (size_t)n_tokens * n_heads * head_dim * sizeof(float);
    size_t kv_bytes = (size_t)n_tokens * n_kv_heads * head_dim * sizeof(uint16_t);
    size_t out_bytes = q_bytes;

    /* Allocate host buffers */
    float *q_h = (float *)malloc(q_bytes);
    uint16_t *k_h = (uint16_t *)malloc(kv_bytes);
    uint16_t *v_h = (uint16_t *)malloc(kv_bytes);
    float *y_fa2 = (float *)malloc(out_bytes);
    float *y_scalar = (float *)malloc(out_bytes);
    if (!q_h || !k_h || !v_h || !y_fa2 || !y_scalar) { fprintf(stderr, "OOM\n"); exit(1); }

    /* Generate random Q (FP32), K (FP16), V (FP16) */
    srand48(12345);
    for (int i = 0; i < n_tokens * n_heads * head_dim; i++) {
        q_h[i] = (float)(drand48() * 2.0 - 1.0) * 0.5f;
    }
    for (int i = 0; i < n_tokens * n_kv_heads * head_dim; i++) {
        float vf = (float)(drand48() * 2.0 - 1.0) * 0.5f;
        union { uint32_t u; float f; } u32;
        u32.f = vf;
        k_h[i] = u32.u >> 16;
        vf = (float)(drand48() * 2.0 - 1.0) * 0.5f;
        u32.f = vf;
        v_h[i] = u32.u >> 16;
    }

    /* Set up KV cache (required by attention kernels) */
    size_t layer_kv_bytes = (size_t)n_tokens * n_kv_heads * head_dim * sizeof(uint16_t);
    int max_seq_len = n_tokens;
    if (!picolm_gpu_kv_alloc(layer_kv_bytes, layer_kv_bytes, 0)) { fprintf(stderr, "KV alloc failed\n"); exit(1); }

    /* Store K and V into KV cache using host API */
    size_t row_bytes = (size_t)n_kv_heads * head_dim * sizeof(uint16_t);
    /* k_h and v_h are flat [n_tokens][n_kv_heads][head_dim] uint16_t */
    for (int p = 0; p < n_tokens; p++) {
        uint16_t *row = k_h + (size_t)p * n_kv_heads * head_dim;
        picolm_gpu_kv_store_rows(1, 0, p, 1, row, row_bytes,
            n_kv_heads, head_dim, max_seq_len, 0);
    }
    for (int p = 0; p < n_tokens; p++) {
        uint16_t *row = v_h + (size_t)p * n_kv_heads * head_dim;
        picolm_gpu_kv_store_rows(0, 0, p, 1, row, row_bytes,
            n_kv_heads, head_dim, max_seq_len, 0);
    }

    /* Run FA2 and scalar kernels multiple times on the same stream to
     * stress-test for race conditions / stale shared memory / OOB writes */
    const int n_iters = 500;
    fprintf(stderr, "Running %d stress iterations...\n", n_iters);

    unsetenv("PICOLM_FORCE_SCALAR_ATTN");
    for (int iter = 0; iter < n_iters; iter++) {
        if (!picolm_gpu_attention_prefill(y_fa2, q_h, 0, 0, n_tokens,
                n_heads, n_kv_heads, head_dim, max_seq_len, 0, 0)) {
            fprintf(stderr, "FA2 attention failed iter %d\n", iter); exit(1);
        }
        setenv("PICOLM_FORCE_SCALAR_ATTN", "1", 1);
        if (!picolm_gpu_attention_prefill(y_scalar, q_h, 0, 0, n_tokens,
                n_heads, n_kv_heads, head_dim, max_seq_len, 0, 0)) {
            fprintf(stderr, "Scalar attention failed iter %d\n", iter); exit(1);
        }
        unsetenv("PICOLM_FORCE_SCALAR_ATTN");

        /* Check after each iteration */
        float max_abs = 0, max_rel = 0;
        int max_pos = 0;
        size_t n = (size_t)n_tokens * n_heads * head_dim;
        for (size_t i = 0; i < n; i++) {
            float diff = y_fa2[i] - y_scalar[i];
            if (diff < 0) diff = -diff;
            float rel = (fabsf(y_scalar[i]) > 1e-8f) ? diff / fabsf(y_scalar[i]) : diff;
            if (diff > max_abs) { max_abs = diff; max_rel = rel; max_pos = (int)i; }
        }
        if (max_rel > 0.01f) {
            int tk = max_pos / (n_heads * head_dim);
            int hh = (max_pos / head_dim) % n_heads;
            int dd = max_pos % head_dim;
            fprintf(stderr, "  max_abs_err = %.6f (tok=%d, head=%d, dim=%d) at iter %d\n",
                max_abs, tk, hh, dd, iter);
            fprintf(stderr, "  max_rel_err = %.6f\n", max_rel);
            fprintf(stderr, "  RESULT: DIFFER (rel_err > 1%%)\n");
            return;
        }
    }

    fprintf(stderr, "GPU attn diff: %d tok, %d heads, %d kv_heads, hd=%d, %d iters\n",
        n_tokens, n_heads, n_kv_heads, head_dim, n_iters);
    fprintf(stderr, "  RESULT: MATCH (all %d iterations)\n", n_iters);

    free(q_h); free(k_h); free(v_h); free(y_fa2); free(y_scalar);
}

/* GPU attention scalar diff test: compare warpgrp vs slow scalar kernels
 * for bit-exactness. Uses the same Q/K/V setup as gpu_attn_diff_test but
 * runs both scalar variants and expects zero difference. */
static void gpu_attn_scalar_diff_test(int n_tokens, int n_heads, int n_kv_heads, int head_dim) {
    if (n_tokens < 8) { fprintf(stderr, "n_tokens must be >= 8\n"); exit(1); }
    if (head_dim % 16 != 0) { fprintf(stderr, "head_dim must be multiple of 16\n"); exit(1); }
    if (n_heads % n_kv_heads != 0) { fprintf(stderr, "n_heads must be multiple of n_kv_heads\n"); exit(1); }

    int devs[1] = {0};
    if (!picolm_gpu_init(devs, 1)) { fprintf(stderr, "GPU init failed\n"); exit(1); }

    size_t q_bytes = (size_t)n_tokens * n_heads * head_dim * sizeof(float);
    size_t kv_bytes = (size_t)n_tokens * n_kv_heads * head_dim * sizeof(uint16_t);

    float *q_h = (float *)malloc(q_bytes);
    uint16_t *k_h = (uint16_t *)malloc(kv_bytes);
    uint16_t *v_h = (uint16_t *)malloc(kv_bytes);
    float *y_warpgrp = (float *)malloc(q_bytes);
    float *y_slow = (float *)malloc(q_bytes);
    if (!q_h || !k_h || !v_h || !y_warpgrp || !y_slow) { fprintf(stderr, "OOM\n"); exit(1); }

    srand48(12345);
    for (int i = 0; i < n_tokens * n_heads * head_dim; i++) {
        q_h[i] = (float)(drand48() * 2.0 - 1.0) * 0.5f;
    }
    for (int i = 0; i < n_tokens * n_kv_heads * head_dim; i++) {
        float vf = (float)(drand48() * 2.0 - 1.0) * 0.5f;
        union { uint32_t u; float f; } u32;
        u32.f = vf;
        k_h[i] = u32.u >> 16;
        vf = (float)(drand48() * 2.0 - 1.0) * 0.5f;
        u32.f = vf;
        v_h[i] = u32.u >> 16;
    }

    size_t layer_kv_bytes = (size_t)n_tokens * n_kv_heads * head_dim * sizeof(uint16_t);
    int max_seq_len = n_tokens;
    if (!picolm_gpu_kv_alloc(layer_kv_bytes, layer_kv_bytes, 0)) { fprintf(stderr, "KV alloc failed\n"); exit(1); }

    size_t row_bytes = (size_t)n_kv_heads * head_dim * sizeof(uint16_t);
    for (int p = 0; p < n_tokens; p++) {
        uint16_t *row = k_h + (size_t)p * n_kv_heads * head_dim;
        picolm_gpu_kv_store_rows(1, 0, p, 1, row, row_bytes, n_kv_heads, head_dim, max_seq_len, 0);
    }
    for (int p = 0; p < n_tokens; p++) {
        uint16_t *row = v_h + (size_t)p * n_kv_heads * head_dim;
        picolm_gpu_kv_store_rows(0, 0, p, 1, row, row_bytes, n_kv_heads, head_dim, max_seq_len, 0);
    }

    const int n_iters = 500;
    fprintf(stderr, "Running %d stress iterations (warpgrp vs slow scalar)...\n", n_iters);

    for (int iter = 0; iter < n_iters; iter++) {
        unsetenv("PICOLM_ATTN_SLOW_SCALAR");
        setenv("PICOLM_FORCE_SCALAR_ATTN", "1", 1);
        if (!picolm_gpu_attention_prefill(y_warpgrp, q_h, 0, 0, n_tokens,
                n_heads, n_kv_heads, head_dim, max_seq_len, 0, 0)) {
            fprintf(stderr, "Warpgrp attention failed iter %d\n", iter); exit(1);
        }
        setenv("PICOLM_ATTN_SLOW_SCALAR", "1", 1);
        if (!picolm_gpu_attention_prefill(y_slow, q_h, 0, 0, n_tokens,
                n_heads, n_kv_heads, head_dim, max_seq_len, 0, 0)) {
            fprintf(stderr, "Slow scalar attention failed iter %d\n", iter); exit(1);
        }
        unsetenv("PICOLM_FORCE_SCALAR_ATTN");
        unsetenv("PICOLM_ATTN_SLOW_SCALAR");

        float max_abs = 0, max_rel = 0;
        int max_pos = 0;
        size_t n = (size_t)n_tokens * n_heads * head_dim;
        for (size_t i = 0; i < n; i++) {
            float diff = y_warpgrp[i] - y_slow[i];
            if (diff < 0) diff = -diff;
            float rel = (fabsf(y_slow[i]) > 1e-8f) ? diff / fabsf(y_slow[i]) : diff;
            if (diff > max_abs) { max_abs = diff; max_rel = rel; max_pos = (int)i; }
        }
        if (max_abs > 0.0f) {
            int tk = max_pos / (n_heads * head_dim);
            int hh = (max_pos / head_dim) % n_heads;
            int dd = max_pos % head_dim;
            fprintf(stderr, "  max_abs_err = %.10f (tok=%d, head=%d, dim=%d) at iter %d\n",
                max_abs, tk, hh, dd, iter);
            fprintf(stderr, "  max_rel_err = %.10f\n", max_rel);
            fprintf(stderr, "  y_warpgrp = %f, y_slow = %f\n", y_warpgrp[max_pos], y_slow[max_pos]);
            fprintf(stderr, "  RESULT: DIFFER (expected bit-exact match)\n");
            goto done;
        }
    }

    fprintf(stderr, "GPU attn scalar diff: %d tok, %d heads, %d kv_heads, hd=%d, %d iters\n",
        n_tokens, n_heads, n_kv_heads, head_dim, n_iters);
    fprintf(stderr, "  RESULT: BIT-EXACT MATCH (all %d iterations)\n", n_iters);

done:
    free(q_h); free(k_h); free(v_h); free(y_warpgrp); free(y_slow);
}
#endif

/* SSM checkpoint support for CLI (used with --cache for hybrid models).
 * Lightweight linked-list of snapshots; appended to the cache file on save. */
typedef struct cli_checkpoint {
    int n_tokens;
    uint8_t *data;
    struct cli_checkpoint *next;
    int is_protected;         /* 1: exempt from eviction (tail checkpoint) */
} cli_checkpoint_t;
static cli_checkpoint_t *cli_checkpoints = NULL;
static size_t cli_checkpoint_snapshot_size = 0;
static uint8_t *cli_checkpoint_scratch = NULL;
/* Rolling checkpoint: independent of the linked list, updated in-place
 * every checkpoint_rolling_interval ms during decode. */
static uint8_t *cli_rolling_checkpoint_data = NULL;
static int cli_rolling_checkpoint_n_tokens = 0;
static double cli_rolling_checkpoint_last_ms = 0;
static int cli_rolling_checkpoint_active = 0;

/* Helper: save a CLI SSM checkpoint at position n_tokens.
 * Evicts oldest (smallest n_tokens) if at capacity.
 * Skips if a checkpoint at exactly this position already exists. */
static int cli_checkpoint_save(model_t *model, int checkpoint_max, int n_tokens) {
    if (checkpoint_max <= 0) return 0;
    if (cli_checkpoint_snapshot_size == 0) return 0;
    /* Skip duplicates */
    for (cli_checkpoint_t *c = cli_checkpoints; c; c = c->next) {
        if (c->n_tokens == n_tokens) return 0;
    }
    /* Evict oldest if at capacity, but skip protected checkpoints */
    { int n_cp = 0; for (cli_checkpoint_t *c = cli_checkpoints; c; c = c->next) n_cp++;
      while (n_cp >= checkpoint_max && cli_checkpoints) {
          cli_checkpoint_t *old = cli_checkpoints;
          if (old->is_protected) {
              /* Protected checkpoint blocks eviction; stop to avoid infinite loop */
              break;
          }
          cli_checkpoints = old->next;
          free(old->data); free(old); n_cp--; } }
    /* Hard guard: if eviction couldn't make room, drop this checkpoint */
    { int n_cp = 0; for (cli_checkpoint_t *c = cli_checkpoints; c; c = c->next) n_cp++;
      if (n_cp >= checkpoint_max) {
          fprintf(stderr, "  [ssm checkpoint] DROPPED: at capacity (%d/%d), eviction blocked\n",
                  n_cp, checkpoint_max);
          return 0; } }
    cli_checkpoint_t *cp = (cli_checkpoint_t *)calloc(1, sizeof(*cp));
    if (!cp) return 0;
    cp->n_tokens = n_tokens;
    cp->data = (uint8_t *)malloc(cli_checkpoint_snapshot_size);
    if (!cp->data) { free(cp); return 0; }
    size_t written = model_recurrent_state_save(model, cp->data, cli_checkpoint_snapshot_size);
    if (written == 0) { free(cp->data); free(cp); return 0; }
    /* Insert in sorted order */
    cli_checkpoint_t *prev = NULL, *cur = cli_checkpoints;
    while (cur && cur->n_tokens < cp->n_tokens) { prev = cur; cur = cur->next; }
    if (prev) prev->next = cp; else cli_checkpoints = cp;
    cp->next = cur;
    /* Count current checkpoints for logging */
    int n_now = 0; for (cli_checkpoint_t *c = cli_checkpoints; c; c = c->next) n_now++;
    fprintf(stderr, "  [ssm checkpoint] created checkpoint %d of %d (n_tokens=%d, size=%.3f MiB)\n",
            n_now, checkpoint_max, n_tokens,
            (double)cli_checkpoint_snapshot_size / (1024.0 * 1024.0));
    return 1;
}

/* Rolling checkpoint: update the in-place rolling snapshot during decode.
 * Independent of the linked list and max_checkpoints. */
static void cli_checkpoint_rolling_update(model_t *model, int n_tokens, int rolling_interval) {
    if (!cli_rolling_checkpoint_active) return;
    if (cli_rolling_checkpoint_data == NULL) return;
    if (cli_checkpoint_snapshot_size == 0) return;

    double now = get_time_ms();
    if (now - cli_rolling_checkpoint_last_ms < (double)rolling_interval) return;

    double t_create_start = get_time_ms();
    size_t written = model_recurrent_state_save(model, cli_rolling_checkpoint_data, cli_checkpoint_snapshot_size);
    if (written == 0) return;

    cli_rolling_checkpoint_n_tokens = n_tokens;
    cli_rolling_checkpoint_last_ms = now;
    double creation_ms = get_time_ms() - t_create_start;
    fprintf(stderr, "  [ssm rolling checkpoint] updated (n_tokens=%d, %.1f ms)\n", n_tokens, creation_ms);
}

/* Mark the latest checkpoint in the linked list as protected (tail checkpoint).
 * Called at the beginning of the decode phase to ensure the last prefill-tail
 * checkpoint is never evicted. */
static void cli_checkpoint_protect_tail(void) {
    if (!cli_checkpoints) return;
    cli_checkpoint_t *last = NULL;
    for (cli_checkpoint_t *cp = cli_checkpoints; cp; cp = cp->next) {
        last = cp;
    }
    if (last) {
        last->is_protected = 1;
        fprintf(stderr, "  [ssm checkpoint] protected tail checkpoint at n_tokens=%d\n", last->n_tokens);
    }
}

/* One decode step for speculative verification: GPU when the full-GPU
 * path is active, CPU (hybrid) otherwise, falling back to CPU on a GPU
 * miss -- the same dispatch as the plain generation loop. */
static float *spec_forward(model_t *m, int token, int pos, int gpu_path)
{
#ifdef PICOLM_GPU
    if (m->gpu.kv_active && gpu_path == 1) {
        float *l = model_forward_gpu(m, token, pos);
        if (l) return l;
    }
#endif
    return model_forward(m, token, pos);
}

/* --ppl N: perplexity of the --prompt-file text, scored like llama.cpp's
 * llama-perplexity so the numbers compare: the tokens are cut into chunks of N,
 * the first token of a chunk is replaced by BOS when the model adds one, and
 * the second half of each chunk is scored (-log p(t[j+1] | t[0..j]) for
 * j = N/2 .. N-2). The first half goes through the normal prefill, the scored
 * half token by token through the normal decode, so both paths are exercised
 * the way generation uses them. Reports PPL with a +- (1 sigma) estimate and
 * how often the argmax is the next token. */
static int run_ppl(model_t *m, const int *tok, int n_tok, int n_ctx, int max_chunks, int bos_id) {
    const int V = m->config.vocab_size;
    if (n_ctx < 16 || n_ctx > m->config.max_seq_len) {
        fprintf(stderr, "ERROR: --ppl %d must be in 16..%d (-c)\n", n_ctx, m->config.max_seq_len);
        return 1;
    }
    int n_chunks = n_tok / n_ctx;
    if (max_chunks > 0 && n_chunks > max_chunks) n_chunks = max_chunks;
    if (n_chunks < 1) { fprintf(stderr, "ERROR: --ppl needs at least %d tokens, the text has %d\n", n_ctx, n_tok); return 1; }
    int *ct = (int *)malloc((size_t)n_ctx * sizeof(int));
    if (!ct) return 1;
    const int first = n_ctx / 2;
    double nll = 0.0, nll2 = 0.0;
    long n_scored = 0, n_top1 = 0;
    const double t0 = get_time_ms();
    fprintf(stderr, "ppl: %d chunks of %d tokens, scoring %d per chunk\n", n_chunks, n_ctx, n_ctx - 1 - first);
    for (int c = 0; c < n_chunks; c++) {
        memcpy(ct, tok + (size_t)c * n_ctx, (size_t)n_ctx * sizeof(int));
        if (bos_id >= 0) ct[0] = bos_id;
        model_recurrent_state_reset(m);
#ifdef PICOLM_GPU
        if (m->gpu.kv_active) {
            model_ssm_state_reset_gpu(m);
            picolm_gpu_kv_cache_clear(m->gpu.device);
        }
#endif
        if (m->state.kv_block) memset(m->state.kv_block, 0, m->state.kv_size);
        /* The same calls as the generation loop: the GPU pipelines when the GPU
         * KV cache is active (model_forward_prefill alone takes the host path). */
        float *logits = NULL;
        int gpu_prefill_used = 0;
#ifdef PICOLM_GPU
        const char *gp = getenv("PICOLM_GPU_PATH");
        const int gpu = m->gpu.kv_active && (gp ? atoi(gp) : 1);
        if (gpu) {
            logits = model_forward_prefill_gpu(m, ct, first + 1, 0, NULL);
            if (logits) gpu_prefill_used = 1;
        }
#endif
        if (!logits) logits = model_forward_prefill(m, ct, first + 1, 0, NULL);
        if (!logits) { fprintf(stderr, "ERROR: prefill failed at chunk %d\n", c); free(ct); return 1; }
#ifdef PICOLM_GPU
        if (m->gpu.kv_active && m->config.has_ssm && !gpu_prefill_used)
            picolm_ssm_state_sync_to_device(m, m->gpu.device);
#endif
        for (int j = first; j < n_ctx - 1; j++) {
            if (j > first) {
                logits = NULL;
#ifdef PICOLM_GPU
                if (gpu) {
                    logits = model_forward_gpu(m, ct[j], j);
                    if (!logits) logits = model_forward(m, ct[j], j);
                } else
#endif
                {
                    logits = model_forward(m, ct[j], j);
                }
            }
            if (!logits) { fprintf(stderr, "ERROR: forward failed at chunk %d pos %d\n", c, j); free(ct); return 1; }
            double mx = logits[0]; int am = 0;
            for (int v = 1; v < V; v++) if (logits[v] > mx) { mx = logits[v]; am = v; }
            double se = 0.0;
            for (int v = 0; v < V; v++) se += exp((double)logits[v] - mx);
            const double lp = (double)logits[ct[j + 1]] - mx - log(se);
            nll -= lp; nll2 += lp * lp; n_scored++;
            n_top1 += (am == ct[j + 1]);
        }
        const double mean = nll / n_scored;
        fprintf(stderr, "[ppl] chunk %d/%d: ppl %.4f  top1 %.2f%%  (%.1f s)\n", c + 1, n_chunks, exp(mean),
                100.0 * n_top1 / n_scored, (get_time_ms() - t0) / 1000.0);
    }
    const double mean = nll / n_scored, var = nll2 / n_scored - mean * mean;
    const double err = (n_scored > 1 && var > 0) ? sqrt(var / (n_scored - 1)) : 0.0;
    printf("PPL: %.4f +/- %.4f  (top1 %.2f%%, %ld tokens scored, %d chunks of %d)\n",
           exp(mean), exp(mean) * err, 100.0 * n_top1 / n_scored, n_scored, n_chunks, n_ctx);
    free(ct);
    return 0;
}

/* Whether the newest generated token has been fed to the model. The
 * --cache save uses it to count only tokens the state actually holds:
 * a token sampled but not yet forwarded (EOS / stop-word break) is not
 * in the KV cache yet. */
static int cli_newest_fed;

int main(int argc, char **argv) {
    fp16_table_init();

    /* Cross-platform GEMM self-test */
    if (getenv("PICOLM_GEMM_TEST")) {
        extern void picolm_gemm_selftest(void);
        picolm_gemm_selftest();
        return 0;
    }
    picolm_init_gelu_table();
    if (argc < 2) {
        usage(argv[0]);
        return 1;
    }

    const char *model_path = NULL;
    char *prompt_buf = NULL;   /* malloc'd buffer for -p prompt (may be modified by unescape) */
    const char *prompt = NULL;
    /* Byte length of `prompt`. Negative means "not known; use strlen".
     * A prompt read from --prompt-file may contain NUL bytes (tool output in a
     * dumped agent session), so its length is NOT strlen(prompt). */
    int prompt_len = -1;
    char *raw_tokens_spec = NULL; /* --tokens: comma/space-separated raw IDs */
    int prompt_flag_f = 0;     /* -pf: apply chat template */
    int    max_tokens = 256;
    const char *spec_type = NULL;    /* --spec <type>: only "ngram-mod" */
    int    spec_ngram_n_match = SPEC_NGRAM_DEFAULT_MATCH;
    int    spec_draft_min = SPEC_NGRAM_DEFAULT_MIN;
    int    spec_draft_max = SPEC_NGRAM_DEFAULT_MAX;
    /* Sampling parameters live in ONE struct shared with the server and the
     * benchmarks (sampler.h). Loose locals are what let min_p be hardcoded at
     * the call sites while being advertised as settable. */
    sampling_params_t sparams = SAMPLING_DEFAULTS;
    uint64_t seed = 42;
    int    context_override = 0;
    int    num_threads = 0; /* 0 = auto-detect from physical cores */
    int    json_mode = 0;
    const char *grammar_file = NULL;   /* --grammar <file.gbnf> */
    const char *grammar_root = NULL;   /* --grammar-root <rule> */
    int    benchmark_mode = 0;
    int    benchmark_live = 0;  /* --benchmark-live: per-layer timing during normal generation */
    int    ppl_ctx = 0, ppl_chunks = 0;   /* --ppl, --ppl-chunks */
    const char *cache_file = NULL;
    kv_cache_type_t kv_type_k = KV_CACHE_F16;
    kv_cache_type_t kv_type_v = KV_CACHE_F16;
    int    k_cache_hadamard = 0;  /* -khad: Walsh-Hadamard rotation for K cache */
    int    v_cache_hadamard = 0;  /* -vhad: Walsh-Hadamard rotation for V cache */
    int    mem_mb = 0;      /* --mem budget in megabytes (0=disabled) */
    int    do_prefault = 0; /* --prefault (touch all mmap pages at load time) */
    rope_cli_overrides_t rope_ov;
    memset(&rope_ov, 0, sizeof(rope_ov));
    int    gpu_diff = 0;    /* --gpu-diff S I O */
    int    gpu_q8_diff = 0; /* --gpu-q8diff I */
#ifdef PICOLM_CUDA
    int    gpu_diff_S = 32, gpu_diff_I = 512, gpu_diff_O = 1024;
#endif
    int    do_attn_diff = 0;  /* --gpu-attn-diff n_tok n_heads n_kv_heads head_dim */
    int    do_attn_scalar_diff = 0;  /* --gpu-attn-scalar-diff */
    int    cli_ngl = -9999;    /* -ngl: GPU layer count (-9999=unset, 0=none, >0=n, <0=all) */
#ifdef PICOLM_GPU
    int    attn_n_tok = 64, attn_n_heads = 40, attn_n_kv = 8, attn_head_dim = 128;
#endif
    int    do_benchmark_ctx = 0;  /* --benchmark-ctx */
    const char *bench_threads_list = NULL;  /* --benchmark-threads [LIST] */
    int    benchmark_iters = 0;   /* 0=infinite, N=run N times */
    #if !defined(_WIN32) && !defined(PICOLM_DOS)
    int    server_daemon = 0;
#endif
    int    server_mode = 0;
    int    server_port = 8080;
    char   server_host[256] = "0.0.0.0";
    /* SSM options */
    int    ssm_batched_prefill = 1;     /* 1=batched (default), 0=per-token */
    int    ssm_chunk_size = 0;          /* 0=default(8 -> see ssm_chunked_recurrence), 1=serial-equivalent */
    /* SSM checkpoint options */
    int    checkpoint_max = 3;          /* default 3 in --server mode, overridden to 0 otherwise */
    int    checkpoint_interval = 256;
    int    checkpoint_interval_gen = 0;
    int    checkpoint_tail_offset = 1;  /* 1: ensures checkpoint at n_prompt-1 for stepback */
    int    checkpoint_rolling_interval = 10000; /* 10s rolling checkpoint during decode */
    int    prefill_ubatch = 0;          /* --prefill-ubatch N: chunk CLI prefill into N-token ubatches.
                                         * 0 = single batch (legacy behaviour). Needed to measure
                                         * per-layer cost at deep context: a one-shot prefill only
                                         * ever reports start_pos=0. */
    char  *slot_save_path = ".";    /* --slot-save-path (default: current dir) */
#ifdef PICOLM_VIZ
    /* Visualization options */
    int    viz_mode = 0;
    int    viz_port = 5900;
    int    viz_width = 800;
    int    viz_height = 480;
#endif

    /* Parse arguments */
    int list_tensors = 0;
    int list_kv = 0;
    char *dump_tensor_spec = NULL;
    for (int i = 1; i < argc; i++) {
        /* Positional model path: first non-dash arg */
        if (argv[i][0] != '-') {
            if (!model_path) model_path = argv[i];
            continue;
        }
        if (strcmp(argv[i], "-p") == 0 && i + 1 < argc) {
#ifdef PICOLM_DOS
            { size_t len = strlen(argv[i+1]) + 1;
              prompt_buf = malloc(len);
              if (!prompt_buf) { fprintf(stderr, "strdup failed\n"); return 1; }
              memcpy(prompt_buf, argv[++i], len); }
#else
            prompt_buf = strdup(argv[++i]);
            if (!prompt_buf) { fprintf(stderr, "strdup failed\n"); return 1; }
#endif
            unescape_prompt(prompt_buf);
            prompt = prompt_buf;
        } else if (strcmp(argv[i], "--tokens") == 0 && i + 1 < argc) {
            /* Raw prompt token IDs ("--tokens 1,3085,344,..."), bypassing the
             * tokenizer. Validation use: feed the exact token sequence a
             * reference implementation consumed, so tokenizer divergence
             * cannot contaminate a logits comparison. */
            raw_tokens_spec = strdup(argv[++i]);
        } else if (strcmp(argv[i], "--ppl") == 0 && i + 1 < argc) {
            ppl_ctx = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--ppl-chunks") == 0 && i + 1 < argc) {
            ppl_chunks = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--prompt-file") == 0 && i + 1 < argc) {
            /* Read the prompt from a file. Needed because a long-context
             * benchmark prompt (tens of KB) exceeds the Windows/MSYS argument
             * limit, which fails as "Argument list too long" from the shell
             * before PicoLM ever starts. */
            const char *pf_path = argv[++i];
            FILE *pf = fopen(pf_path, "rb");
            if (!pf) { fprintf(stderr, "ERROR: cannot open prompt file '%s'\n", pf_path); return 1; }
            size_t cap = 1 << 16, len = 0;
            char *buf = (char *)malloc(cap);
            if (!buf) { fclose(pf); fprintf(stderr, "OOM reading prompt file\n"); return 1; }
            for (;;) {
                if (len + 4096 + 1 > cap) {
                    size_t ncap = cap * 2;
                    char *nb = (char *)realloc(buf, ncap);
                    if (!nb) { free(buf); fclose(pf); fprintf(stderr, "OOM reading prompt file\n"); return 1; }
                    buf = nb; cap = ncap;
                }
                size_t got = fread(buf + len, 1, 4096, pf);
                len += got;
                if (got < 4096) break;
            }
            fclose(pf);
            buf[len] = '\0';
            prompt_buf = buf;
            prompt = prompt_buf;
            prompt_len = (int)len;   /* NOT strlen(): the file may contain NULs */
        } else if (strcmp(argv[i], "-pf") == 0 && i + 1 < argc) {
            prompt_flag_f = 1;
#ifdef PICOLM_DOS
            { size_t len = strlen(argv[i+1]) + 1;
              prompt_buf = malloc(len);
              if (!prompt_buf) { fprintf(stderr, "strdup failed\n"); return 1; }
              memcpy(prompt_buf, argv[++i], len); }
#else
            prompt_buf = strdup(argv[++i]);
            if (!prompt_buf) { fprintf(stderr, "strdup failed\n"); return 1; }
#endif
            unescape_prompt(prompt_buf);
            prompt = prompt_buf;
        } else if (strcmp(argv[i], "--spec") == 0 && i + 1 < argc) {
            spec_type = argv[++i];
        } else if (strcmp(argv[i], "--spec-ngram-size-n") == 0 && i + 1 < argc) {
            spec_ngram_n_match = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--draft-min") == 0 && i + 1 < argc) {
            spec_draft_min = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--draft-max") == 0 && i + 1 < argc) {
            spec_draft_max = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-n") == 0 && i + 1 < argc) {
            max_tokens = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-t") == 0 && i + 1 < argc) {
            sparams.temperature = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--top-p") == 0 && i + 1 < argc) {
            sparams.top_p = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "-k") == 0 && i + 1 < argc) {
            sparams.top_k = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--min-p") == 0 && i + 1 < argc) {
            sparams.min_p = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--repeat-penalty") == 0 && i + 1 < argc) {
            sparams.repeat_penalty = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--repeat-last-n") == 0 && i + 1 < argc) {
            sparams.repeat_last_n = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-s") == 0 && i + 1 < argc) {
            seed = (uint64_t)atoll(argv[++i]);
        } else if (strcmp(argv[i], "-c") == 0 && i + 1 < argc) {
            context_override = atoi(argv[++i]);
        } else if (strcmp(argv[i], "-j") == 0 && i + 1 < argc) {
            num_threads = atoi(argv[++i]);
        #if !defined(_WIN32) && !defined(PICOLM_DOS)
        } else if (strcmp(argv[i], "-d") == 0 || strcmp(argv[i], "--daemon") == 0) {
            server_daemon = 1;
#endif
        } else if (strcmp(argv[i], "--server") == 0 && i + 1 < argc) {
            server_mode = 1;
            model_path = argv[++i];
        } else if (strcmp(argv[i], "--port") == 0 && i + 1 < argc) {
            server_port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--host") == 0 && i + 1 < argc) {
            strncpy(server_host, argv[++i], sizeof(server_host) - 1);
            server_host[sizeof(server_host) - 1] = '\0';
        } else if (strcmp(argv[i], "--json") == 0) {
            json_mode = 1;
        } else if (strcmp(argv[i], "--grammar") == 0 && i + 1 < argc) {
            grammar_file = argv[++i];
        } else if (strcmp(argv[i], "--grammar-root") == 0 && i + 1 < argc) {
            grammar_root = argv[++i];
        } else if (strcmp(argv[i], "--steer") == 0 && i + 1 < argc) {
            if (steer_add(argv[++i])) { fprintf(stderr, "ERROR: bad --steer spec '%s' (want LAYER:NEURON:DOSE, e.g. 14:8949:+1)\n", argv[i]); return 1; }
        } else if (strcmp(argv[i], "--steer-norm") == 0 && i + 1 < argc) {
            if (steer_set_norm(argv[++i])) { fprintf(stderr, "ERROR: bad --steer-norm spec '%s' (want LAYER:NORM)\n", argv[i]); return 1; }
        } else if (strcmp(argv[i], "--cache") == 0 && i + 1 < argc) {
            cache_file = argv[++i];
        } else if (strcmp(argv[i], "--mem") == 0 && i + 1 < argc) {
            mem_mb = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--prefault") == 0) {
            do_prefault = 1;
        } else if (strcmp(argv[i], "--rope-scaling") == 0 && i + 1 < argc) {
            const char *t = argv[++i];
            rope_ov.set_type = 1;
            if (strcmp(t, "none") == 0) rope_ov.type = 0;
            else if (strcmp(t, "linear") == 0) rope_ov.type = 1;
            else if (strcmp(t, "yarn") == 0) rope_ov.type = 2;
            else { fprintf(stderr, "Unknown --rope-scaling: %s (use none, linear, yarn)\n", t); return 1; }
        } else if (strcmp(argv[i], "--rope-freq-scale") == 0 && i + 1 < argc) {
            rope_ov.set_scale = 1;
            rope_ov.scale = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--rope-freq-base") == 0 && i + 1 < argc) {
            rope_ov.set_base = 1;
            rope_ov.base = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--yarn-ext-factor") == 0 && i + 1 < argc) {
            rope_ov.set_ext_factor = 1;
            rope_ov.ext_factor = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--yarn-attn-factor") == 0 && i + 1 < argc) {
            rope_ov.set_attn_factor = 1;
            rope_ov.attn_factor = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--yarn-beta-fast") == 0 && i + 1 < argc) {
            rope_ov.set_beta_fast = 1;
            rope_ov.beta_fast = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--yarn-beta-slow") == 0 && i + 1 < argc) {
            rope_ov.set_beta_slow = 1;
            rope_ov.beta_slow = (float)atof(argv[++i]);
        } else if (strcmp(argv[i], "--yarn-orig-ctx") == 0 && i + 1 < argc) {
            rope_ov.set_orig_ctx = 1;
            rope_ov.orig_ctx = (uint32_t)atoi(argv[++i]);
        } else if ((strcmp(argv[i], "-ctk") == 0 || strcmp(argv[i], "-ctv") == 0) && i + 1 < argc) {
            const char *typestr = argv[++i];
            kv_cache_type_t *tgt = (strcmp(argv[i-1], "-ctk") == 0) ? &kv_type_k : &kv_type_v;
            if (strcmp(typestr, "q8_0") == 0) *tgt = KV_CACHE_Q8_0;
            else if (strcmp(typestr, "q4_0") == 0) *tgt = KV_CACHE_Q4_0;
            else if (strcmp(typestr, "tq3") == 0) *tgt = KV_CACHE_TQ3;
            else if (strcmp(typestr, "tq4") == 0) *tgt = KV_CACHE_TQ4;
            else if (strcmp(typestr, "f16") == 0) *tgt = KV_CACHE_F16;
            else { fprintf(stderr, "Unknown KV cache type: %s (use f16, q8_0, q4_0, tq3, tq4)\n", typestr); return 1; }
        } else if (strcmp(argv[i], "-khad") == 0) {
            k_cache_hadamard = 1;
        } else if (strcmp(argv[i], "-vhad") == 0) {
            v_cache_hadamard = 1;
        } else if (strcmp(argv[i], "-ngl") == 0 && i + 1 < argc) {
            cli_ngl = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--checkpoint-max") == 0 && i + 1 < argc) {
            checkpoint_max = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--checkpoint-every-nt") == 0 && i + 1 < argc) {
            checkpoint_interval = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--checkpoint-every-nt-gen") == 0 && i + 1 < argc) {
            checkpoint_interval_gen = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--checkpoint-tail-offset") == 0 && i + 1 < argc) {
            checkpoint_tail_offset = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--checkpoint-rolling-interval") == 0 && i + 1 < argc) {
            checkpoint_rolling_interval = atoi(argv[++i]);
            if (checkpoint_rolling_interval < 1000) checkpoint_rolling_interval = 1000; /* min 1s */
        } else if (strcmp(argv[i], "--prefill-ubatch") == 0 && i + 1 < argc) {
            prefill_ubatch = atoi(argv[++i]);
            if (prefill_ubatch < 0) prefill_ubatch = 0;
        } else if (strcmp(argv[i], "--slot-save-path") == 0 && i + 1 < argc) {
            slot_save_path = argv[++i];
#ifdef PICOLM_CUDA
        } else if (strcmp(argv[i], "--gpu-q8diff") == 0 && i + 1 < argc) {
            gpu_q8_diff = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--gpu-diff") == 0 && i + 3 < argc) {
            gpu_diff = 1;
            gpu_diff_S = atoi(argv[++i]);
            gpu_diff_I = atoi(argv[++i]);
            gpu_diff_O = atoi(argv[++i]);
        }
        else if (strcmp(argv[i], "--gpu-attn-diff") == 0 && i + 4 < argc) {
            do_attn_diff = 1;
            attn_n_tok = atoi(argv[++i]);
            attn_n_heads = atoi(argv[++i]);
            attn_n_kv = atoi(argv[++i]);
            attn_head_dim = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--gpu-attn-scalar-diff") == 0 && i + 4 < argc) {
            do_attn_scalar_diff = 1;
            attn_n_tok = atoi(argv[++i]);
            attn_n_heads = atoi(argv[++i]);
            attn_n_kv = atoi(argv[++i]);
            attn_head_dim = atoi(argv[++i]);
#endif
        } else if (strcmp(argv[i], "--benchmark-threads") == 0) {
#if defined(__linux__) || defined(__APPLE__)
            bench_threads_list = "";
            if (i + 1 < argc && argv[i+1][0] != '-') bench_threads_list = argv[++i];
#else
            fprintf(stderr, "WARN: --benchmark-threads is Linux-only, ignoring\n");
#endif
        } else if (strcmp(argv[i], "--benchmark-ctx") == 0) {
            do_benchmark_ctx = 1;
        } else if (strcmp(argv[i], "--ssm-batched") == 0) {
            /* no-op: batched is now the default */
        } else if (strcmp(argv[i], "--ssm-serial") == 0) {
            ssm_batched_prefill = 0;
        } else if (strcmp(argv[i], "--ssm-chunk-size") == 0 && i + 1 < argc) {
            ssm_chunk_size = atoi(argv[++i]);
            if (ssm_chunk_size < 1) {
                fprintf(stderr, "ERROR: --ssm-chunk-size must be >= 1\n");
                return 1;
            }
        } else if (strcmp(argv[i], "--benchmark-live") == 0) {
            benchmark_live = 1;
        } else if (strcmp(argv[i], "--benchmark") == 0) {
            benchmark_mode = 1;
            if (i + 1 < argc && argv[i+1][0] != '-') {
                benchmark_iters = atoi(argv[++i]);
            }
#ifdef PICOLM_VIZ
        } else if (strcmp(argv[i], "--viz") == 0) {
            viz_mode = 1;
        } else if (strcmp(argv[i], "--viz-port") == 0 && i + 1 < argc) {
            viz_port = atoi(argv[++i]);
        } else if (strcmp(argv[i], "--viz-res") == 0 && i + 1 < argc) {
            if (sscanf(argv[++i], "%dx%d", &viz_width, &viz_height) < 2) {
                fprintf(stderr, "Invalid resolution: %s (use WxH, e.g. 800x480)\n", argv[i]);
                return 1;
            }
#endif
        } else if (strcmp(argv[i], "--list-tensors") == 0) {
            list_tensors = 1;
        } else if (strcmp(argv[i], "--list-kv") == 0) {
            list_kv = 1;
        } else if (strcmp(argv[i], "--dump-tensor") == 0 && i + 1 < argc) {
            /* --dump-tensor name[:row[:nrows[:nelem]]] -- dequantize raw file
             * bytes and print. Big-endian debugging: shows the FILE contents
             * with no BE F16-scale swap applied. */
            dump_tensor_spec = argv[++i];
        } else {
            fprintf(stderr, "Unknown option: %s\n", argv[i]);
            return 1;
        }
    }

    /* Known-bad configuration notice: Q4_0 *V* cache.
     *
     * Q4_0 K is fine and is used everywhere. Q4_0 as the VALUE cache is not:
     * output quality degrades well beyond what 4 bits should cost, on CPU and
     * GPU alike. That is the reported symptom, and it is NOT explained by the
     * quantiser: quantize_row_q4_0() here matches llama.cpp's byte for byte,
     * the dequantisers and the scale_add/fma_scale paths agree with it, and
     * llama.cpp runs the same q4_0 V cache on the same models without the
     * problem. So there is a real bug somewhere in the V-side path that nobody
     * has isolated yet -- most likely in how V blocks are consumed during the
     * attention accumulate for particular shapes, not in the bytes on disk.
     *
     * Nothing is disabled here: the configuration still runs, because the
     * failure is gradual rather than a hard fault and refusing it outright
     * would break the one way to reproduce it. The point of this message is
     * that "q4_0 V looked bad" must not be mistaken for "4 bits is too
     * lossy" -- the expected quality is close to Q8_0, and a large gap is a
     * bug report, not a tuning result.
     *
     * Tracked as TODO(q4_0-v-cache). Prefer -ctv q8_0, or -ctk tq4 -ctv tq4
     * (TQ3 requires a matching K, see the guard below) which reaches the same
     * cache size and is numerically sound. */
    if (kv_type_v == KV_CACHE_Q4_0 && !getenv("PICOLM_ALLOW_BAD_Q4V")) {
        fprintf(stderr,
            "WARNING: -ctv q4_0 (Q4_0 value cache) is a KNOWN-BAD configuration.\n"
            "         Output quality degrades far more than 4 bits should cost, on CPU and\n"
            "         GPU. The quantiser matches llama.cpp byte for byte, so this is an\n"
            "         unfixed bug in our V path, not expected precision loss -- do not read\n"
            "         a bad result as \"q4_0 V is too lossy\". Use -ctv q8_0, or\n"
            "         -ctk tq4 -ctv tq4 (same cache size as q4_0, numerically sound).\n"
            "         PICOLM_ALLOW_BAD_Q4V=1 silences this notice.\n");
    }

    /* Register RoPE scaling CLI overrides (if any were given) before any
     * code path that calls model_load()/model_load_safetensors() below,
     * including --benchmark-ctx's own separate model_load() call. */
    model_set_rope_overrides(&rope_ov);
    if (cli_ngl != -9999) model_set_ngl(cli_ngl);

    /* --gpu-attn-diff: attention kernel diff test (FA2 vs scalar) */
#ifdef PICOLM_GPU
    if (do_attn_diff) {
        if (getenv("PICOLM_GPU") == NULL) {
            fprintf(stderr, "GPU not available (PICOLM_GPU not set)\n");
            return 1;
        }
        gpu_attn_diff_test(attn_n_tok, attn_n_heads, attn_n_kv, attn_head_dim);
        return 0;
    }
    /* --gpu-attn-scalar-diff: warpgrp vs slow scalar bit-exactness test */
    if (do_attn_scalar_diff) {
        if (getenv("PICOLM_GPU") == NULL) {
            fprintf(stderr, "GPU not available (PICOLM_GPU not set)\n");
            return 1;
        }
        gpu_attn_scalar_diff_test(attn_n_tok, attn_n_heads, attn_n_kv, attn_head_dim);
        return 0;
    }
#else
    if (do_attn_diff) {
        fprintf(stderr, "--gpu-attn-diff requires GPU build\n");
        return 1;
    }
    if (do_attn_scalar_diff) {
        fprintf(stderr, "--gpu-attn-scalar-diff requires GPU build\n");
        return 1;
    }
#endif

    /* --gpu-q8diff: standalone GPU-vs-CPU activation quantiser comparison. */
#ifdef PICOLM_CUDA
    if (gpu_q8_diff > 0) {
        gpu_q8_quant_diff(gpu_q8_diff);
        return 0;   /* gpu_q8_quant_diff() exits */
    }
#endif
    /* --gpu-diff: standalone GPU kernel diff test, no model needed */
#ifdef PICOLM_CUDA
    if (gpu_diff) {
        if (getenv("PICOLM_GPU") == NULL) {
            fprintf(stderr, "GPU not available (PICOLM_GPU not set)\n");
            return 1;
        }
        {
            int devs[1] = {0};
            if (!picolm_gpu_init(devs, 1)) {
                fprintf(stderr, "GPU init failed\n"); exit(1);
            }
        }
        gpu_matmul_diff(gpu_diff_S, gpu_diff_I, gpu_diff_O);
        return 0;
    }
#else
    if (gpu_diff) {
        fprintf(stderr, "--gpu-diff requires CUDA, not available in HIP build\n");
        return 1;
    }
#endif

    #if defined(__linux__) || defined(__APPLE__)
    /* --benchmark-threads: thread-scaling sweep for one prefill */
    if (bench_threads_list) {
        if (!model_path) { fprintf(stderr, "No model file specified\n"); usage(argv[0]); return 1; }
        benchmark_thread_scaling(model_path, prompt, context_override, &sparams,
                                 max_tokens, seed, num_threads, do_prefault, bench_threads_list,
                                 argc, argv);
        return 0;
    }
#endif

    /* --benchmark-ctx: context scaling benchmark */
    if (do_benchmark_ctx) {
        if (!model_path) { fprintf(stderr, "No model file specified\n"); usage(argv[0]); return 1; }
        benchmark_context_scaling(model_path, prompt ? prompt :
            "You are standing in a dungeon. The darkness surrounds you, making it impossible to see more than a few feet in front of you. The air is thick with the stench of rot and decay. A faint luminescent glow emanates from your right hand. You notice a heavy iron door to your left, covered in strange runes that seem to pulse with an otherworldly energy.",
            context_override, &sparams, max_tokens, seed, num_threads, do_prefault,
            kv_type_k, kv_type_v, prompt_flag_f);
        return 0;
    }

    /* --list-tensors / --list-kv: now that model_path is known regardless of arg order */
    if (list_tensors || list_kv || dump_tensor_spec) {
        if (!model_path) {
            fprintf(stderr, "No model file specified\n");
            usage(argv[0]);
            return 1;
        }
        if (list_tensors) model_list_tensors(model_path);
        else if (list_kv) model_list_kv(model_path);
        else model_dump_tensor(model_path, dump_tensor_spec);
        return 0;
    }

    #if defined(__linux__) || defined(__APPLE__)
    /* --benchmark-threads child: run one prefill at the given -j and report.
     * Handled here, before any normal-path side effects, because the parent
     * re-execs this binary with PICOLM_BENCH_THREADS_CHILD set. */
    {
        const char *child_j = getenv("PICOLM_BENCH_THREADS_CHILD");
        if (child_j && *child_j) {
            if (!model_path) { fprintf(stderr, "No model file specified\n"); return 1; }
            benchmark_thread_scaling(model_path, prompt, context_override, &sparams,
                                     max_tokens, seed, num_threads, do_prefault, "",
                                     argc, argv);
            return 0;
        }
    }
#endif

    /* Read prompt from stdin if not provided via -p */
    char *stdin_prompt = NULL;
    if (!prompt) {
#ifdef _WIN32
        HANDLE h = GetStdHandle(STD_INPUT_HANDLE);
        DWORD mode;
        if (!GetConsoleMode(h, &mode)) {
            stdin_prompt = read_stdin();
            prompt = stdin_prompt;
        }
#elif !defined(PICOLM_DOS)
        if (!isatty(fileno(stdin))) {
            stdin_prompt = read_stdin();
            prompt = stdin_prompt;
        }
#endif /* _WIN32 */
    }

    /* Resolve thread count: if not specified, auto-detect physical cores */
    if (num_threads <= 0) {
        num_threads = tensor_default_threads();
    }

    /* Default checkpoint_max is 3 for --server mode.  For CLI, enable when
     * --cache is used (SSM checkpoints are appended to the cache file). */
    if (!server_mode && !cache_file) checkpoint_max = 0;

    /* Server mode: start HTTP server (no prompt needed) */
    if (server_mode) {
        /* Daemonize if requested (Unix-only) */
#if !defined(_WIN32) && !defined(PICOLM_DOS)
        if (server_daemon) {
            pid_t pid = fork();
            if (pid < 0) { perror("fork"); return 1; }
            if (pid > 0) {
                fprintf(stderr, "[server] Daemonized with PID %d\n", (int)pid);
                return 0;
            }
            /* Child: redirect stdio to /dev/null */
            FILE *null = fopen("/dev/null", "r");
            if (null) { dup2(fileno(null), STDIN_FILENO); fclose(null); }
            null = fopen("/dev/null", "w");
            if (null) dup2(fileno(null), STDOUT_FILENO);
            null = fopen("/tmp/picolm_stderr.log", "a");
            if (null) dup2(fileno(null), STDERR_FILENO);
            setsid(); /* create new session */
            setsid(); /* create new session */
        }
#endif
        fp16_table_init();
        /* When --viz is specified in server mode, pass the viz parameters through.
         * When --viz is not specified, viz_port=0 so server_init skips viz. */
        int srv_viz_port = 0, srv_viz_width = 800, srv_viz_height = 480;
#ifdef PICOLM_VIZ
        srv_viz_port = viz_mode ? viz_port : 0;
        srv_viz_width = viz_width;
        srv_viz_height = viz_height;
#endif
        server_config_t sc = {0};
        sc.port = server_port;
        memcpy(sc.host, server_host, sizeof(server_host)); sc.host[sizeof(sc.host) - 1] = '\0';
        sc.model_path = model_path;
        sc.num_threads = num_threads;
        sc.do_prefault = do_prefault;
        sc.context_override = context_override;
        sc.mem_mb = mem_mb;
        sc.checkpoint_max = checkpoint_max;
        sc.checkpoint_interval = checkpoint_interval;
        sc.checkpoint_interval_gen = checkpoint_interval_gen;
        sc.checkpoint_tail_offset = checkpoint_tail_offset;
        sc.checkpoint_rolling_interval = checkpoint_rolling_interval;
        sc.slot_save_path = slot_save_path;
        sc.kv_type_k = kv_type_k;
        sc.kv_type_v = kv_type_v;
        sc.k_cache_hadamard = k_cache_hadamard;
        sc.v_cache_hadamard = v_cache_hadamard;
        sc.viz_port = srv_viz_port;
        sc.viz_width = srv_viz_width;
        sc.viz_height = srv_viz_height;
        sc.benchmark_live = benchmark_live;
        sc.grammar_file = grammar_file;
        sc.grammar_root = grammar_root;
        sc.ngl = cli_ngl;
        #ifdef PICOLM_SERVER
        return server_main(&sc);
#else
        fprintf(stderr, "Server support not compiled in.\n");
        return 1;
#endif
    }

    if (!prompt && !raw_tokens_spec) {
        fprintf(stderr, "No prompt provided. Use -p, --tokens, or pipe via stdin.\n");
        usage(argv[0]);
        return 1;
    }

    if (!model_path) {
        fprintf(stderr, "No model file specified\n");
        usage(argv[0]);
        return 1;
    }

    /* Load model */
    fprintf(stderr, "PicoLM v1.0-rc4 \"Yura Kana\"\n");
#ifdef PICOLM_DOS
    {
        /* DOS: print DPMI memory diagnostic */
        __dpmi_free_mem_info info;
        if (__dpmi_get_free_memory_information(&info) >= 0) {
            unsigned long total_mb = info.total_number_of_physical_pages * 4 / 1024;
            unsigned long free_mb  = info.total_number_of_free_pages * 4 / 1024;
            unsigned long usable   = free_mb > 5 ? free_mb - 5 : 0;
            fprintf(stderr, "DPMI memory: %lu MB total, %lu MB free, ~%lu MB usable for model\n",
                    total_mb, free_mb, usable);
        }
    }
#endif
    fprintf(stderr, "Loading model: %s\n", model_path);
    #if defined(PICOLM_AVX512)
    fprintf(stderr, "SIMD: AVX-512\n");
#elif defined(PICOLM_AVX2)
    fprintf(stderr, "SIMD: AVX2\n");
#elif defined(PICOLM_AVX)
    fprintf(stderr, "SIMD: AVX\n");
#elif defined(PICOLM_SSE3)
    fprintf(stderr, "SIMD: SSE3\n");
#elif defined(PICOLM_SSE2)
    fprintf(stderr, "SIMD: SSE2\n");
#elif defined(PICOLM_NEON)
#if defined(PICOLM_I8MM)
    fprintf(stderr, "SIMD: NEON +I8MM\n");
#else
    fprintf(stderr, "SIMD: NEON\n");
#endif
#elif defined(PICOLM_ALTIVEC)
    fprintf(stderr, "SIMD: Altivec\n");
#else
    fprintf(stderr, "SIMD: scalar\n");
#endif

    /* Runtime check: warn if CPU supports I8MM but compiler didn't enable it.
     * Linux-only: it reads the ELF auxiliary vector (getauxval/AT_HWCAP2),
     * which does not exist on macOS. Apple Silicon is __aarch64__ too, so it
     * must be excluded explicitly (this also broke the macOS/`make metal` and
     * `make native` builds with "sys/auxv.h not found"). */
#if defined(__aarch64__) && !defined(PICOLM_I8MM) && !defined(_WIN32) && !defined(__APPLE__)
    {
        #include <sys/auxv.h>
        #include <elf.h>
        unsigned long hwcap2 = getauxval(AT_HWCAP2);
        if (hwcap2 & (1UL << 13)) { /* HWCAP2_I8MM */
            fprintf(stderr, "NOTE: CPU supports I8MM integer dot product but it was not compiled in.\n");
            fprintf(stderr, "      Rebuild with GCC 15+ (-march=native) for ~2-3x faster Q4_K and Q8_0 inference.\n");
        }
    }
#endif

    model_t model;
    /* Initialize FP16->FP32 lookup table (64KB) for fast attention */
    fp16_table_init();

    /* Auto-detect: if path is a directory with safetensors files, use safetensors loader */
    /* Enable prefaulting before model load (affects mmap_file in model_load) */
    model_set_prefault(do_prefault);

    int is_safetensors = 0;
#if !defined(_WIN32) && !defined(PICOLM_DOS)
    {
        char idx_path[4096];
        snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_path);
        if (access(idx_path, F_OK) == 0) is_safetensors = 1;
        if (!is_safetensors) {
            snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors", model_path);
            if (access(idx_path, F_OK) == 0) is_safetensors = 1;
        }
    }
#elif defined(_WIN32)
    {
        char idx_path[4096];
        snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors.index.json", model_path);
        if (GetFileAttributesA(idx_path) != INVALID_FILE_ATTRIBUTES) is_safetensors = 1;
        if (!is_safetensors) {
            snprintf(idx_path, sizeof(idx_path), "%s/model.safetensors", model_path);
            if (GetFileAttributesA(idx_path) != INVALID_FILE_ATTRIBUTES) is_safetensors = 1;
        }
    }
#endif
    /* Steering hooks live in the CPU forward passes only: keep the residual on the host. */
    if (steer_active() && getenv("PICOLM_GPU")) {
        fprintf(stderr, "steer: --steer is CPU-only, ignoring PICOLM_GPU\n");
        unsetenv("PICOLM_GPU");
    }

    /* The TQ3/TQ3 pairing rule lives in allocate_run_state() (model_core.c),
     * not here: this point is CLI-only, and the server must enforce it too.
     * Duplicating it here is how the two paths drifted apart before. */
    int load_ok = 0;
    if (is_safetensors) {
        load_ok = (model_load_safetensors(&model, model_path, context_override, kv_type_k, kv_type_v, k_cache_hadamard, v_cache_hadamard, num_threads) == 0);
    } else {
        load_ok = (model_load(&model, model_path, context_override, kv_type_k, kv_type_v, k_cache_hadamard, v_cache_hadamard, num_threads) == 0);
    }
    if (!load_ok) {
        fprintf(stderr, "ERROR: failed to load model '%s' (see error above)\n", model_path);
        return 1;
    }

    /* Scan Q8_0 tensors for -128 bytes (PICOLM_SCAN_NEG128=1) */
    if (getenv("PICOLM_SCAN_NEG128")) {
        int cnt = model_scan_neg128(model_path);
        if (cnt >= 0)
            fprintf(stderr, "SCAN: found %d bytes of value -128 in Q8_0 tensors\n", cnt);
    }

    model.ssm_batched_prefill = ssm_batched_prefill;
    model.ssm_chunk_size = ssm_chunk_size;

#ifdef PICOLM_VIZ
    /* Start visualization server if requested */
    if (viz_mode) {
        /* Build a short model name for the VNC title */
        char model_short[256];
        const char *base = model_path;
        const char *slash = strrchr(model_path, '/');
        if (slash) base = slash + 1;
        /* Strip extension */
        strncpy(model_short, base, sizeof(model_short) - 1);
        model_short[sizeof(model_short) - 1] = '\0';
        char *dot = strrchr(model_short, '.');
        if (dot) *dot = '\0';

        if (viz_init(viz_width, viz_height, viz_port) != 0) {
            fprintf(stderr, "Failed to start visualization server\n");
            /* Non-fatal: continue without viz */
        } else {
            /* Report the effective number of layers that produce viz entries.
             * Standard models: n_layers - n_mtp_layers.
             * GLM-5: n_layer_kv_from_start (trunk only, NextN/MTP excluded). */
            int viz_layers = model.config.n_layers - model.config.n_mtp_layers;
            if (model.config.is_glm5 && model.config.n_layer_kv_from_start > 0
                    && model.config.n_layer_kv_from_start <= model.config.n_layers) {
                viz_layers = model.config.n_layer_kv_from_start;
            }
            if (viz_layers < 1) viz_layers = 1;
            viz_set_model_info(viz_layers, model.config.n_embd, model_short);
        }
    }
#endif

    /* Pin layers in RAM if --mem was specified */
    if (mem_mb > 0) {
        size_t budget = (size_t)mem_mb * 1024 * 1024;
        model_lock_layers(&model, budget);
    }

    tensor_set_threads(num_threads);
    tensor_threadpool_init(num_threads);
#ifdef _OPENMP
    omp_set_num_threads(num_threads); /* match OpenMP to custom pool */
#endif

    /* Load tokenizer */
    clock_t t_tok_start = clock();
    tokenizer_t tokenizer;
    int use_qwen_tok = qwen_tokenize_should_use(&model);
    qwen_enc_t qwen_enc = {0};

    if (use_qwen_tok) {
        if (qwen_tokenize_init(&qwen_enc, &model) != 0) {
            fprintf(stderr, "ERROR: failed to initialize Qwen tokenizer (run make clean!)\n");
            model_free(&model);
            return 1;
        }
        tokenizer.bos_id = qwen_enc.bos_id;
        tokenizer.eos_id = qwen_enc.eos_id;
        tokenizer.vocab_size = qwen_enc.vocab_size;
        fprintf(stderr, "Using native Qwen GPT-2 BPE tokenizer\n");
    } else {
        tokenizer_load(&tokenizer, &model);
    }
    fprintf(stderr, "%0.1fms: tokenizer loaded\n", (double)(clock() - t_tok_start) / CLOCKS_PER_SEC * 1000.0);

    /* Warn about unsupported tokenizer types */
    if (model.tok_unknown_model) {
        fprintf(stderr, "WARN: tokenizer model type not supported by PicoLM (using SPM fallback). Output may differ from reference.\n");
    }

    /* Init sampler */
    sampler_t sampler;
    sampler_init(&sampler, &sparams, seed);

    /* Buffer for generated text (printed at the end for easy grepping) */
    char *gen_buf = malloc(max_tokens * 16); /* avg 16 bytes per token */
    int gen_buf_len = 0;

    /* Init grammar constraint */
    grammar_state_t grammar;
    grammar_init(&grammar, (json_mode && !grammar_file) ? GRAMMAR_JSON : GRAMMAR_NONE, &tokenizer);
    if (json_mode && !grammar_file) {
        fprintf(stderr, "JSON grammar mode enabled\n");
    }

    /* GBNF grammar (--grammar). This is a real grammar engine, unlike the
     * brace-counting GRAMMAR_JSON above; when a file is supplied it takes
     * over entirely and --json is ignored. */
    static gbnf_t gbnf;
    int gbnf_active = 0;
    char **gbnf_vocab = NULL;
    if (grammar_file) {
        char *text = NULL;
        FILE *gf = fopen(grammar_file, "rb");
        if (!gf) {
            fprintf(stderr, "ERROR: cannot open grammar file '%s'\n", grammar_file);
            return 1;
        }
        fseek(gf, 0, SEEK_END);
        long glen = ftell(gf);
        fseek(gf, 0, SEEK_SET);
        if (glen > 0) {
            text = (char *)malloc((size_t)glen + 1);
            if (text && fread(text, 1, (size_t)glen, gf) != (size_t)glen) {
                free(text);
                text = NULL;
            }
            if (text) text[glen] = '\0';
        }
        fclose(gf);
        if (!text) {
            fprintf(stderr, "ERROR: cannot read grammar file '%s'\n", grammar_file);
            return 1;
        }

        int root_id = gbnf_parse(&gbnf, text, grammar_root);
        free(text);
        if (root_id < 0) {
            fprintf(stderr, "ERROR: failed to parse grammar '%s'\n", grammar_file);
            return 1;
        }

        /* Build the token-string table the grammar matches against.
         *
         * This MUST be the text the model actually emits, not the raw vocab
         * entry: a byte-level BPE vocab stores a leading space as U+0100
         * ("\xc4\xa0", Qwen/SmolLM) or U+2581 ("\xe2\x96\x81",
         * SentencePiece), and maps bytes through the GPT-2 byte<->code-point
         * table. Feeding the raw entries to the grammar made every
         * space-bearing token look like it started with U+0100, so a grammar
         * that allows " " rejected all of them: the model produced
         * "TheKeeperonceheld" with no spaces at all.
         *
         * The decode callbacks below are the same ones the print path uses,
         * so what the grammar sees is exactly what the user will read. */
        int vsz = model.config.vocab_size;
        gbnf_vocab = (char **)calloc((size_t)vsz, sizeof(char *));
        if (!gbnf_vocab) { fprintf(stderr, "ERROR: OOM for grammar vocab\n"); return 1; }
        char dbuf[512];
        for (int i = 0; i < vsz; i++) {
            dbuf[0] = '\0';
            if (use_qwen_tok) {
                qwen_tokenize_decode2(&qwen_enc, i, dbuf, (int)sizeof(dbuf), 0);
            } else if (tokenizer.vocab && i < tokenizer.vocab_size) {
                /* tokenizer_decode() returns a pointer to an internal buffer;
                 * copy it because the grammar keeps the strings. */
                const char *d = tokenizer_decode(&tokenizer, -1, i);
                if (d) snprintf(dbuf, sizeof(dbuf), "%s", d);
            }
            /* Special/control tokens decode to "" -- they are never emitted
             * as text, so leave them empty. The grammar engine REJECTS empty
             * tokens (like llama.cpp does); EOS alone is passed separately
             * via gbnf_set_vocab() and is allowed only once the grammar is
             * complete. */
            gbnf_vocab[i] = strdup(dbuf);
        }
        gbnf_set_vocab(&gbnf, gbnf_vocab, vsz, (int)tokenizer.eos_id);
        /* PICOLM_GBNF_PROF: time one refresh, so grammar cost is visible
         * instead of showing up as mysterious CPU time. */
        int nroots = gbnf_start(&gbnf);
        gbnf_active = 1;
        fprintf(stderr, "GBNF grammar loaded: %s (root '%s', %d rules, %d start states)\n",
                grammar_file, grammar_root ? grammar_root : "root", gbnf.n_rules, nroots);
        if (nroots == 0) {
            fprintf(stderr, "WARN: grammar start rule matches the empty string only; "
                            "every token will be masked. Check --grammar-root.\n");
        }
    }

    /* Neuron steering: extract W_down columns, calibrate median residual norms on a clean
     * CPU pass, build per-layer vectors. Must run before the KV cache is loaded (the
     * calibration pass overwrites KV/SSM state), and a cache made with steering on/off
     * would not be interchangeable anyway, so the cache is disabled while steering. */
    if (steer_active()) {
        if (cache_file) { fprintf(stderr, "steer: --cache disabled while steering\n"); cache_file = NULL; }
        const char *ct = steer_calib_text();
        int cmax = (int)strlen(ct) + 16;
        int *ctoks = (int *)malloc((size_t)cmax * sizeof(int));
        int cn = use_qwen_tok ? qwen_tokenize_encode(&qwen_enc, ct, ctoks, cmax)
                              : tokenizer_encode(&tokenizer, ct, ctoks, cmax, model.tok_add_bos);
        int sr = steer_init(&model) || steer_calibrate(&model, ctoks, cn);
        free(ctoks);
        if (sr) { fprintf(stderr, "ERROR: steering setup failed\n"); model_free(&model); return 1; }
    }

    /* Try to load KV cache (skip prefill for cached prompt) */
    int cache_pos = 0;
    int *cache_tokens = NULL;
    if (cache_file) {
        cache_pos = kvcache_load(&model, cache_file, &cache_tokens);
        /* Sync restored CPU state to GPU: KV cache + SSM state.
         * kvcache_load writes into the CPU key_cache/val_cache and SSM state
         * buffers, but the GPU side is unaware.  Without this upload the GPU
         * kernels would see whatever garbage was left from model init. */
#ifdef PICOLM_GPU
        if (cache_pos > 0 && model.gpu.kv_active && model.gpu.device >= 0) {
            /* No longer gated on F16. picolm_gpu_kv_upload_layer() derives the
             * row size from the cache's own layout, and the host cache that
             * kvcache_load() filled is already in that same format, so a q4_0
             * or q8_0 cache restores byte-for-byte too. The old F16-only gate
             * meant "--cache" silently did nothing for exactly the
             * q4_0-KV configuration that makes long context fit in VRAM. */
            {
                for (int l = 0; l < model.config.n_layers; l++) {
                    if (!model.weights.layers[l].is_attn_layer) continue;
                    int ao = model.state.kv_layer_ordinal[l];
                    const void *k_rows = (const void *)(model.state.key_cache +
                        (size_t)ao * model.config.max_seq_len * model.state.kv_row_size_k);
                    const void *v_rows = (const void *)(model.state.val_cache +
                        (size_t)ao * model.config.max_seq_len * model.state.kv_row_size_v);
                    picolm_gpu_kv_upload_layer(1, ao, cache_pos,
                        k_rows, model.config.n_kv_heads, model.config.head_dim,
                        model.config.max_seq_len, model.gpu.device);
                    picolm_gpu_kv_upload_layer(0, ao, cache_pos,
                        v_rows, model.config.n_kv_heads, model.config.head_dim,
                        model.config.max_seq_len, model.gpu.device);
                }
                picolm_gpu_sync(model.gpu.device);
            }
            if (model.config.has_ssm)
                picolm_ssm_state_sync_to_device(&model, model.gpu.device);
        }
#endif
        /* Initialize SSM checkpoint system for CLI */
        if (model_has_recurrent_state(&model) && checkpoint_max > 0) {
            cli_checkpoint_snapshot_size = model_recurrent_state_size(&model);
            if (cli_checkpoint_snapshot_size > 0) {
                cli_checkpoint_scratch = (uint8_t *)malloc(cli_checkpoint_snapshot_size);
                cli_rolling_checkpoint_data = (uint8_t *)malloc(cli_checkpoint_snapshot_size);
                cli_rolling_checkpoint_active = 0;
                cli_rolling_checkpoint_last_ms = 0;
                cli_rolling_checkpoint_n_tokens = 0;
                fprintf(stderr, "[cli] SSM checkpointing: max=%d, prefill_interval=%d, gen_interval=%d, rolling_interval=%dms, snapshot=%.1fMB\n",
                        checkpoint_max, checkpoint_interval, checkpoint_interval_gen, checkpoint_rolling_interval,
                        (double)cli_checkpoint_snapshot_size / (1024.0 * 1024.0));
                /* Load checkpoints appended to the cache file (after main KV+SSM data).
                 * Same format as the server's slot save: 0x43505350 magic + count + entries. */
                {
                    /* Calculate where KV data ends in the file by re-reading the header */
#ifdef _WIN32
                    int fd = _open(cache_file, _O_RDONLY | _O_BINARY);
#else
                    int fd = open(cache_file, O_RDONLY);
#endif
                    if (fd >= 0) {
                        uint32_t header[14] = {0};
                        /* v5 headers are 14 words: [13] is the GLM-5 blob size.
                         * Reading only 13 left header[13] uninitialised, so the
                         * seek below landed inside the GLM-5 blob and never
                         * found the checkpoint magic -- silently dropping every
                         * GLM-5 checkpoint. Accept 13-word (v4) files too. */
                        ssize_t hr = read(fd, header, sizeof(uint32_t) * 14);
                        if (hr == (ssize_t)sizeof(uint32_t) * 13 ||
                            hr == (ssize_t)sizeof(uint32_t) * 14) {
                            int ver = header[0] & 0xF;
                            int file_n_pos = (int)header[1];
                            int file_layers = (int)header[2];
                            int file_n_kv_heads = (int)header[3];
                            int file_head_dim = (int)header[4];
                            int kv_type_k = (int)header[5];
                            int kv_type_v = (int)header[6];
                            uint32_t ssm_sz = header[10];
                            off_t kv_end = (off_t)sizeof(uint32_t) * (ver >= 5 ? 14 : 13);
                            if (ver >= 4) {
                                kv_end += (off_t)file_n_pos * (off_t)sizeof(uint32_t); /* tokens */
                                /* Layer bitmap */
                                uint8_t *layer_map = (uint8_t *)alloca(file_layers);
                                lseek(fd, kv_end, SEEK_SET);
                                read(fd, layer_map, file_layers);
                                kv_end += file_layers;
                                int attn_layers = 0;
                                for (int l = 0; l < file_layers; l++) if (layer_map[l]) attn_layers++;
                                size_t ps_k;
                                if (kv_type_k == 0) ps_k = (size_t)file_n_kv_heads * file_head_dim * sizeof(uint16_t);
                                else if (kv_type_k == 1) ps_k = ((size_t)file_n_kv_heads * file_head_dim / 32) * sizeof(block_q8_0);
                                else if (kv_type_k == 2) ps_k = ((size_t)file_n_kv_heads * file_head_dim / 32) * sizeof(block_q4_0);
                                else if (kv_type_k == 3) ps_k = ((size_t)file_n_kv_heads * file_head_dim / 32) * sizeof(block_tq3);
                                else if (kv_type_k == 4) ps_k = ((size_t)file_n_kv_heads * file_head_dim / 32) * sizeof(block_tq4);
                                else ps_k = (size_t)file_n_kv_heads * file_head_dim * sizeof(float);
                                size_t ps_v;
                                if (kv_type_v == 0) ps_v = (size_t)file_n_kv_heads * file_head_dim * sizeof(uint16_t);
                                else if (kv_type_v == 1) ps_v = ((size_t)file_n_kv_heads * file_head_dim / 32) * sizeof(block_q8_0);
                                else if (kv_type_v == 2) ps_v = ((size_t)file_n_kv_heads * file_head_dim / 32) * sizeof(block_q4_0);
                                else if (kv_type_v == 3) ps_v = ((size_t)file_n_kv_heads * file_head_dim / 32) * sizeof(block_tq3);
                                else if (kv_type_v == 4) ps_v = ((size_t)file_n_kv_heads * file_head_dim / 32) * sizeof(block_tq4);
                                else ps_v = (size_t)file_n_kv_heads * file_head_dim * sizeof(float);
                                kv_end += (off_t)attn_layers * file_n_pos * (off_t)(ps_k + ps_v);
                            }
                            if (ver >= 4 && ssm_sz > 0) kv_end += (off_t)ssm_sz;
                            /* GLM-5 blob (v5) */
                            if (ver >= 5 && header[13] > 0) kv_end += (off_t)header[13];

                            lseek(fd, kv_end, SEEK_SET);
                            uint32_t cp_magic;
                            if (read(fd, &cp_magic, sizeof(cp_magic)) == sizeof(cp_magic) && cp_magic == 0x43505350) {
                                uint32_t cp_count;
                                if (read(fd, &cp_count, sizeof(cp_count)) == sizeof(cp_count) && cp_count > 0 && cp_count <= 128) {
                                    for (uint32_t i = 0; i < cp_count; i++) {
                                        uint32_t cp_n;
                                        if (read(fd, &cp_n, sizeof(cp_n)) != sizeof(cp_n)) break;
                                        cli_checkpoint_t *cp = (cli_checkpoint_t *)calloc(1, sizeof(*cp));
                                        if (cp) {
                                            cp->n_tokens = (int)cp_n;
                                            cp->data = (uint8_t *)malloc(cli_checkpoint_snapshot_size);
                                            if (cp->data) {
                                                if ((ssize_t)read(fd, cp->data, cli_checkpoint_snapshot_size) == (ssize_t)cli_checkpoint_snapshot_size) {
                                                    /* Insert in sorted order */
                                                    cli_checkpoint_t *prev = NULL, *cur = cli_checkpoints;
                                                    while (cur && cur->n_tokens < cp->n_tokens) { prev = cur; cur = cur->next; }
                                                    if (prev) prev->next = cp; else cli_checkpoints = cp;
                                                    cp->next = cur;
                                                } else { free(cp->data); free(cp); }
                                            } else free(cp);
                                        }
                                    }
                                    { int nc = 0; for (cli_checkpoint_t *c = cli_checkpoints; c; c = c->next) nc++;
                                      fprintf(stderr, "[cli] Loaded %d SSM checkpoints from cache file\n", nc);
                                      if (getenv("PICOLM_CP_DBG"))
                                          for (cli_checkpoint_t *c = cli_checkpoints; c; c = c->next)
                                              fprintf(stderr, "[cli]   cp n_tokens=%d\n", c->n_tokens); }
                                }
                            }
                        }
#ifdef _WIN32
                        _close(fd);
#else
                        close(fd);
#endif
                    }
                }
            }
        }
    }

    /* Apply chat template for -pf */
    if (prompt_flag_f) {
        char *templated = apply_chat_template(model_path, &model, prompt);
        if (templated) {
            fprintf(stderr, "Applied chat template\n");
            if (prompt_buf) free(prompt_buf);
            prompt_buf = templated;
            prompt = prompt_buf;
            prompt_len = (int)strlen(templated);   /* template output is NUL-free */
        } else {
            fprintf(stderr, "WARN: failed to apply chat template, using raw prompt\n");
        }
    }

    /* Encode prompt */
    clock_t t_start_token = clock();
    int max_prompt_tokens = (int)(prompt ? strlen(prompt) : 0) + 16;
    /* --tokens can carry far more IDs than a shell argument can hold chars
     * (a 256-token reference prompt is fine, but be safe anyway) */
    if (raw_tokens_spec) max_prompt_tokens += 4096;
    int *prompt_tokens = (int *)malloc((size_t)max_prompt_tokens * sizeof(int));
    int n_prompt;
    int prompt_bos_prepended = 0;   /* 1 if the encode path below added a BOS itself */
    if (raw_tokens_spec) {
        /* --tokens: bypass tokenizer entirely, parse raw IDs directly */
        n_prompt = 0;
        const char *p = raw_tokens_spec;
        while (*p && n_prompt < max_prompt_tokens) {
            char *endp = NULL;
            long v = strtol(p, &endp, 10);
            if (endp == p) { p++; continue; }
            prompt_tokens[n_prompt++] = (int)v;
            p = endp;
        }
        fprintf(stderr, "--tokens: %d raw token IDs loaded\n", n_prompt);
    } else if (use_qwen_tok) {
        /* Respect tok_add_bos from GGUF metadata. Qwen3.5 models typically have
           add_bos=false, Qwen3.6 GGUFs may set it to 0 or 1. The server path
           doesn't prepend BOS for Qwen models, so CLI should match. */
        /* GPT-2 models: don't add BOS (the  token is a separator, not BOS) */
        /* Granite: don't add BOS either (llama.cpp b12300 raw path emits
           the text as-is; no add_bos_token key in the GGUF) */
        if (model.tok_add_bos && tokenizer.bos_id != 11 && !model.config.is_gpt2
            && !model.config.is_granite && !model.config.is_deepseek2
            && !model.config.is_ergo && !model.config.is_hieronymus
            && !model.config.is_daughter) {
            int qlen = prompt_len >= 0 ? prompt_len : (int)strlen(prompt);
            n_prompt = qwen_tokenize_encode_n(&qwen_enc, prompt, qlen, prompt_tokens + 1, max_prompt_tokens - 1);
            prompt_tokens[0] = (int)tokenizer.bos_id;
            n_prompt++;
            prompt_bos_prepended = 1;
        } else {
            /* Use the KNOWN length when the prompt came from a file: it may hold
             * embedded NUL bytes, and strlen() would silently cut the prompt
             * there, dropping the trailing assistant turn. */
            int qlen = prompt_len >= 0 ? prompt_len : (int)strlen(prompt);
            n_prompt = qwen_tokenize_encode_n(&qwen_enc, prompt, qlen, prompt_tokens, max_prompt_tokens);
        }
    } else {
        n_prompt = tokenizer_encode(&tokenizer, prompt, prompt_tokens, max_prompt_tokens, model.tok_add_bos);
        prompt_bos_prepended = model.tok_add_bos ? 1 : 0;
    }
    fprintf(stderr, "%0.1fms: tokenized %d tokens\n", (double)(clock() - t_start_token) / CLOCKS_PER_SEC * 1000.0, n_prompt);
    if (ppl_ctx > 0) {
        /* BOS at each chunk start when the encode path above prepended one;
         * raw --tokens bypasses the tokenizer, so its IDs are scored as-is. */
        const int bos = (prompt_bos_prepended && n_prompt > 0) ? (int)tokenizer.bos_id : -1;
        int rc = run_ppl(&model, prompt_tokens + (bos >= 0 ? 1 : 0), n_prompt - (bos >= 0 ? 1 : 0), ppl_ctx, ppl_chunks, bos);
        model_free(&model);
        return rc;
    }

    /* Defensive: n_prompt == 0 with non-empty input usually means stale .o files
     * (e.g. after a clean was missed). Catch this early with a clear message. */
    if (n_prompt == 0 && prompt && strlen(prompt) > 0 && !raw_tokens_spec) {
        fprintf(stderr, "ERROR: tokenizer produced 0 tokens for non-empty prompt.\n");
        fprintf(stderr, "       This usually means some .o files are stale (e.g. after\n");
        fprintf(stderr, "       editing tokenizer.c, model_gguf.c, or quant.h without\n");
        fprintf(stderr, "       running 'make clean'). Fix: run 'make clean && make'.\n");
        model_free(&model); free(prompt_tokens); free(gen_buf);
        if (!use_qwen_tok) tokenizer_free(&tokenizer);
        qwen_tokenize_free(&qwen_enc);
        exit(1);
    }

    fprintf(stderr, "Prompt tokens (%d):", n_prompt);
    for (int i = 0; i < n_prompt; i++) fprintf(stderr, " %d", prompt_tokens[i]);
    fprintf(stderr, "\n");
    if (getenv("PICOLM_TOK_DBG")) {   /* decode each prompt token, to see how the template tokenized */
        for (int i = 0; i < n_prompt; i++) {
            char tb[64];
            if (use_qwen_tok) { qwen_tokenize_decode(&qwen_enc, prompt_tokens[i], tb, sizeof tb); }
            else { snprintf(tb, sizeof tb, "%s", tokenizer_decode(&tokenizer, -1, prompt_tokens[i])); }
            fprintf(stderr, "  [%d] %d = \"%s\"\n", i, prompt_tokens[i], tb);
        }
    }
    fflush(stderr);

    /* qprobe: hand the prompt ids to the dumper. This is what lets the
     * "-1 means the last prompt token" default resolve IN THIS PROCESS: the
     * reference implementation always reports its last prompt token, and a
     * separate subprocess guessing the position for us produced diffs of
     * pos-0 against pos-N. Also emits @meta tokens so the comparator can
     * refuse dumps whose tokenization differs. */
    qprobe_prompt_tokens(prompt_tokens, n_prompt);
    qprobe_set_last_pos(n_prompt - 1);

    /* Exit here for tokenization benchmarking */
    if (getenv("PICOLM_EXIT_AFTER_TOKENIZE")) {
        model_free(&model);
        free(prompt_tokens);
        free(gen_buf);
        if (!use_qwen_tok) tokenizer_free(&tokenizer);
        qwen_tokenize_free(&qwen_enc);
        exit(0);
    }

    /* Find how many prompt tokens match the cached prefix (same as server path).
     * cache_tokens holds the token sequence from the saved file; compare against
     * the new prompt to find the longest matching prefix. */
    int start_pos = 0;
    if (cache_tokens && cache_pos > 0) {
        int min_len = n_prompt < cache_pos ? n_prompt : cache_pos;
        for (start_pos = 0; start_pos < min_len; start_pos++) {
            if (prompt_tokens[start_pos] != cache_tokens[start_pos]) break;
        }
        if (getenv("PICOLM_TAIL_DBG")) {
            /* What does the CACHE think the end of the prompt is, and what does
             * the prompt actually tokenize to? If these differ, the cached
             * state belongs to a different prompt than the one being continued
             * -- and every later token will be a continuation of the wrong text.
             * "N/N tokens match" cannot detect that: it only compares the cache
             * against itself. */
            int cp_end = cache_pos < n_prompt ? cache_pos : n_prompt;
            fprintf(stderr, "[tail] cache_pos=%d n_prompt=%d\n", cache_pos, n_prompt);
            fprintf(stderr, "[tail] last 12 prompt tokens:");
            for (int i = n_prompt - 12; i < n_prompt; i++)
                if (i >= 0) fprintf(stderr, " %d", prompt_tokens[i]);
            fprintf(stderr, "\n[tail] last 12 cached tokens:");
            for (int i = cp_end - 12; i < cp_end; i++)
                if (i >= 0) fprintf(stderr, " %d", cache_tokens[i]);
            fprintf(stderr, "\n");
        }
        if (getenv("PICOLM_CP_DBG")) {
            fprintf(stderr, "[cli] prefix match stops at %d (min_len=%d)\n", start_pos, min_len);
            int lo = start_pos - 3; if (lo < 0) lo = 0;
            for (int i = lo; i < start_pos + 3 && i < min_len; i++)
                fprintf(stderr, "[cli]   tok[%d] prompt=%d cache=%d %s\n",
                        i, prompt_tokens[i], cache_tokens[i],
                        prompt_tokens[i] == cache_tokens[i] ? "" : "<-- MISMATCH");
        }
        /* The last prompt token is always evaluated again: generation needs
         * its logits. */
        if (n_prompt > 0 && start_pos >= n_prompt) start_pos = n_prompt - 1;
        /* For SSM models: the cached SSM state corresponds to position cache_pos.
         * If cache_pos > start_pos, the SSM state is from a point beyond where the
         * matching prefix ends, so we can't trust it.  Only use the cache when the
         * SSM state aligns (cache_pos == start_pos, i.e. the cache ends exactly at
         * the prompt boundary or matches the full prompt).  Otherwise reset SSM
         * and re-prefill; the attention KV cache is still valid. */
        /* The gate below used to be `config.has_ssm`, which is false for GLM-5
         * (its KDA state is a different format). GLM-5 therefore skipped the
         * rollback entirely and continued from recurrent state that belonged to
         * a LATER position -- producing plausible but wrong continuations after
         * a --cache reload. model_has_recurrent_state() covers both families. */
        if (model_has_recurrent_state(&model) && cache_pos > start_pos) {
            /* SSM state in the file is from position cache_pos, but we need it at start_pos.
             * Try to restore a checkpoint at or before start_pos. */
            int cp_found = 0;
            int start_pos_pre = start_pos;
            cli_checkpoint_t *best = NULL;
            int from_rolling = 0;
            for (cli_checkpoint_t *cp = cli_checkpoints; cp; cp = cp->next) {
                if (cp->n_tokens <= start_pos) best = cp;
                else break; /* sorted list */
            }
            /* Also consider the rolling checkpoint if it's more recent */
            if (cli_rolling_checkpoint_active && cli_rolling_checkpoint_data) {
                if (cli_rolling_checkpoint_n_tokens <= start_pos) {
                    if (!best || cli_rolling_checkpoint_n_tokens > best->n_tokens) {
                        best = NULL; /* sentinel: use rolling */
                        from_rolling = 1;
                    }
                }
            }
            if ((best && best->data) || from_rolling) {
                size_t rd;
                if (from_rolling) {
                    rd = model_recurrent_state_restore(&model, cli_rolling_checkpoint_data, cli_checkpoint_snapshot_size);
                    if (rd == cli_checkpoint_snapshot_size) {
                        start_pos = cli_rolling_checkpoint_n_tokens;
                        cp_found = 1;
                    }
                } else {
                    rd = model_recurrent_state_restore(&model, best->data, cli_checkpoint_snapshot_size);
                    if (rd == cli_checkpoint_snapshot_size) {
                        start_pos = best->n_tokens;
                        cp_found = 1;
                    }
                }
                if (cp_found) {
                    /* Report the REAL match count. This used to print
                     * n_prompt/n_prompt, so it could never say anything but
                     * "fully cached" -- a partial match (70784/79407 here)
                     * read as a complete one and the extra prefill that
                     * followed looked like the cache itself was corrupt.
                     * start_pos has already been moved back to the checkpoint
                     * at this point, hence start_pos_pre. */
                    fprintf(stderr, "KV cache: %d/%d tokens match, restored SSM checkpoint at pos %d (%d new to prefill)\n",
                            start_pos_pre, n_prompt, start_pos, n_prompt - start_pos);
                    if (start_pos_pre < n_prompt)
                        fprintf(stderr, "NOTE: prompt diverges from the cache at token %d; "
                                "everything after it is re-prefilled even though it may match\n",
                                start_pos_pre);
                }
            }
            if (!cp_found) {
                fprintf(stderr, "KV cache: %d/%d tokens match but SSM state is at pos %d (need %d), no checkpoint available, resetting SSM and re-prefilling\n",
                        n_prompt, n_prompt, cache_pos, n_prompt);
                model_recurrent_state_reset(&model);
#ifdef PICOLM_GPU
                if (model.gpu.kv_active && model.gpu.device >= 0 && model.config.has_ssm)
                    model_ssm_state_reset_gpu(&model);
#endif
                start_pos = 0;
            }
        } else {
            fprintf(stderr, "KV cache reuse: %d/%d prompt tokens match (%d new to prefill)\n",
                    start_pos, n_prompt, n_prompt - start_pos);
        }
    }

    fprintf(stderr, "Prompt: %d tokens, generating up to %d (temp=%.2f, top_p=%.2f, top_k=%d, "
                    "min_p=%.2f, repeat_penalty=%.2f/%d, threads=%d)\n",
            n_prompt, max_tokens, (double)sparams.temperature, (double)sparams.top_p,
            sparams.top_k, (double)sparams.min_p, (double)sparams.repeat_penalty,
            sparams.repeat_last_n, num_threads);

    /* ---- --benchmark-live ----
     * Install a per-layer timing callback for the ORDINARY generation path, so
     * the run can use --cache / --checkpoint-max / a real prompt file. That
     * combination is what reproduces the long-context hiccup; --benchmark is a
     * separate mode that replaces generation and cannot do it.
     *
     * n_active_layers and the per-layer weight sizes are needed only to compute
     * the MB/s column and the "layer k/N" label, so they are set up here, once,
     * after start_pos is known. */
    static bench_ctx_t live_bench;
    if (benchmark_live) {
        live_bench.n_layers = model.config.n_layers;
        live_bench.n_active_layers = model.config.n_layers - model.config.n_mtp_layers;
        live_bench.n_prompt_tokens = n_prompt;
        for (int l = 0; l < live_bench.n_layers && l < 128; l++)
            live_bench.layer_weight_sizes[l] = layer_weight_size(&model, l);
        model_set_bench_callback(live_bench_cb, &live_bench);
        fprintf(stderr, "=== live bench: start_pos=%d n_prompt=%d n_new=%d n_gen=%d ===\n",
                start_pos, n_prompt, n_prompt - start_pos, max_tokens);
    }
    fprintf(stderr, "---\n");

#ifdef PICOLM_GPU
    /* PICOLM_GPU_PATH: 0=model_forward (CPU-hybrid), 1=model_forward_gpu (full GPU).
     * Controls decode path for both benchmark and interactive modes.
     * static: initialized once, shared across benchmark iterations. */
    static int gpu_path = -1;
    if (gpu_path < 0) {
        const char *gp = getenv("PICOLM_GPU_PATH");
        gpu_path = gp ? atoi(gp) : 1;
        if (gpu_path != 0 && gpu_path != 1) {
            fprintf(stderr, "WARNING: PICOLM_GPU_PATH=%d invalid, using 1\n", gpu_path);
            gpu_path = 1;
        }
    }
#endif

    /* ---- Benchmark mode ---- */
    if (benchmark_mode) {
        fprintf(stdout, "\nBenchmark mode");
        if (benchmark_iters > 0) {
            fprintf(stdout, " (%d iterations)", benchmark_iters);
        }
        fprintf(stdout, "\n");
        fprintf(stdout, "  Model: %.1f GB | SIMD: ", (double)model.mmap_size / (1024.0*1024.0*1024.0));
#if defined(PICOLM_AVX512)
        fprintf(stdout, "AVX-512");
#elif defined(PICOLM_AVX2)
        fprintf(stdout, "AVX2");
#elif defined(PICOLM_AVX)
        fprintf(stdout, "AVX");
#elif defined(PICOLM_SSE3)
        fprintf(stdout, "SSE3");
#elif defined(PICOLM_SSE2)
        fprintf(stdout, "SSE2");
#elif defined(PICOLM_NEON)
        fprintf(stdout, "NEON");
#elif defined(PICOLM_ALTIVEC)
        fprintf(stdout, "Altivec");
#else
        fprintf(stdout, "scalar");
#endif
        fprintf(stdout, " | Threads: %d\n", num_threads);
        fprintf(stdout, "  Context: %d | KV cache: %.0f MB\n",
                model.config.max_seq_len, (double)model.state.kv_size / (1024.0*1024.0));
        fprintf(stdout, "  Prompt: %d tokens | Generate: %d tokens\n\n", n_prompt, max_tokens);

        /* Set up benchmark context */
        bench_ctx_t bench;
        memset(&bench, 0, sizeof(bench));
        bench.n_layers = model.config.n_layers;
        bench.n_active_layers = model.config.n_layers - model.config.n_mtp_layers;
        bench.n_prompt_tokens = n_prompt;

        /* Pre-compute per-layer weight sizes */
        for (int l = 0; l < bench.n_layers; l++) {
            bench.layer_weight_sizes[l] = layer_weight_size(&model, l);
        }

        model_set_bench_callback(bench_callback, &bench);

        /* Benchmark runs until SIGINT/SIGTERM terminates the process.
         * On Linux, 'timeout' sends SIGTERM. Ctrl-C sends SIGINT. */

        int iteration = 0;
        int do_prefill = (n_prompt > 0);
        int do_generate = (max_tokens > 0);
        if (!do_prefill && !do_generate) {
            /* No prompt and no -n: just do prefill with BOS token */
            do_prefill = 1;
            n_prompt = 1;
            prompt_tokens[0] = (int)tokenizer.bos_id;
        }

        while (1) {
            iteration++;
            if (benchmark_iters > 0 && iteration > benchmark_iters) break;
            bench.iteration = iteration;
            bench.prefill_total_ms = 0;
            bench.gen_total_ms = 0;
            bench.prefill_layer_count = 0;
            bench.gen_layer_count = 0;
            bench.gen_tokens = 0;
            bench.layer_sum_ms = 0;
            bench.layer_total_count = 0;
            bench.layer_avg_ms = 0;
            bench.layer_hist_idx = 0;
            bench.layer_hist_count = 0;
            bench.total_minflt = 0;
            bench.total_majflt = 0;

            double t_iter_start = get_time_ms();

            /* Reset model state for fresh iteration */
            model_recurrent_state_reset(&model);
#ifdef PICOLM_GPU
            if (model.gpu.kv_active) {
                model_ssm_state_reset_gpu(&model);
                picolm_gpu_kv_cache_clear(model.gpu.device);
            }
#endif
            /* Zero host KV cache (redundant when GPU active, but safe) */
            if (model.state.kv_block)
                memset(model.state.kv_block, 0, model.state.kv_size);

            int pos = 0;
            float *logits = NULL;

            /* Truncate prompt if it exceeds context size (benchmark mode) */
            int bench_n_prompt = n_prompt;
            if (bench_n_prompt > model.config.max_seq_len) {
                bench_n_prompt = model.config.max_seq_len;
            }
            /* Cap max_tokens so total context doesn't exceed model limit */
            int bench_max_tokens = max_tokens;
            if (bench_n_prompt + bench_max_tokens > model.config.max_seq_len) {
                bench_max_tokens = model.config.max_seq_len - bench_n_prompt;
                if (bench_max_tokens < 0) bench_max_tokens = 0;
            }

            /* Prefill phase */
            if (do_prefill) {
                bench.is_prefill = 1;
                /* Chunked prefill (--prefill-ubatch N / PICOLM_PREFILL_UBATCH).
                 * Without this the whole prompt goes through one
                 * model_forward_prefill() call at start_pos=0, so every
                 * --benchmark-live per-layer line describes the position-0
                 * case and says nothing about deep-context behaviour.
                 * Chunking keeps the KV/SSM state across calls, so layer N of
                 * ubatch k is measured at start_pos = k*N, which is what we
                 * actually want to compare against llama.cpp. */
                int ub = prefill_ubatch;
                if (ub <= 0) {
                    const char *ev = getenv("PICOLM_PREFILL_UBATCH");
                    if (ev) ub = atoi(ev);
                }
                if (ub > 0 && ub < bench_n_prompt) {
                    int off = 0;
                    logits = NULL;
                    while (off < bench_n_prompt) {
                        int n = bench_n_prompt - off;
                        if (n > ub) n = ub;
#ifdef PICOLM_GPU
                        if (model.gpu.kv_active) {
                            logits = model_forward_prefill_gpu(&model, prompt_tokens + off, n, off, NULL);
                        }
                        if (!logits)
#endif
                        {
                            logits = model_forward_prefill(&model, prompt_tokens + off, n, off, NULL);
                        }
                        if (!logits) break;
                        off += n;
                    }
                    fprintf(stderr, "[prefill] %d tokens in %d ubatches of %d (last %d)\n",
                            bench_n_prompt, (bench_n_prompt + ub - 1) / ub, ub,
                            bench_n_prompt - (bench_n_prompt / ub) * ub);
                } else {
#ifdef PICOLM_GPU
                    if (model.gpu.kv_active) {
                        logits = model_forward_prefill_gpu(&model, prompt_tokens, bench_n_prompt, 0, NULL);
                        if (!logits) logits = model_forward_prefill(&model, prompt_tokens, bench_n_prompt, 0, NULL);
                    } else
#endif
                    {
                        logits = model_forward_prefill(&model, prompt_tokens, bench_n_prompt, 0, NULL);
                    }
                }
                pos = bench_n_prompt - 1;
                /* Sync SSM state from host to device after CPU prefill */
#ifdef PICOLM_GPU
                if (model.gpu.kv_active && model.config.has_ssm) {
                    picolm_ssm_state_sync_to_device(&model, model.gpu.device);
                }
#endif
            } else {
                bench.is_prefill = 0;
                logits = model_forward(&model, tokenizer.bos_id, pos);
            }

            /* Generation phase */
            if (do_generate) {
                bench.is_prefill = 0;
                int token = 0, next = 0;
                for (int g = 0; g < bench_max_tokens; g++) {
                    if (gbnf_active) gbnf_apply(&gbnf, logits, model.config.vocab_size);
                    else            grammar_apply(&grammar, logits, model.config.vocab_size);
                    if (getenv("PICOLM_LOGITS_DUMP"))
                        dump_top_logits(logits, model.config.vocab_size, pos, 5);
                    next = sampler_sample(&sampler, logits, model.config.vocab_size);
                    if (gbnf_active) gbnf_accept_token(&gbnf, next);
                    else            grammar_advance(&grammar, &tokenizer, next);
                    token = next;
                    bench.gen_tokens++;
                    pos++;
#ifdef PICOLM_GPU
                    if (model.gpu.kv_active && gpu_path == 1) {
                        fflush(stderr);
                        logits = model_forward_gpu(&model, token, pos);
                        if (getenv("PICOLM_DBG")) fprintf(stderr, "[DECODE_GPU_RET] logits=%p\n", (void*)logits);
                        fflush(stderr);
                        if (!logits) logits = model_forward(&model, token, pos);

                        /* PICOLM_DBG_PIPELINE: compare GPU pipeline vs CPU per token */
                        {
                            static int dbg_pipeline_active = 0;
                            static int dbg_pipeline_init = 0;
                            if (!dbg_pipeline_init++) {
                                const char *dbg = getenv("PICOLM_DBG_PIPELINE");
                                if (dbg && atoi(dbg)) {
                                    dbg_pipeline_active = 1;
                                    fprintf(stderr, "INFO: PICOLM_DBG_PIPELINE active\n");
                                }
                            }
                            if (dbg_pipeline_active) {
                                float *logits_cpu = model_forward(&model, token, pos);
                                if (logits_cpu) {
                                    float max_diff = 0.0f;
                                    for (int v = 0; v < model.config.vocab_size; v++) {
                                        float d = logits[v] - logits_cpu[v];
                                        if (d < 0) d = -d;
                                        if (d > max_diff) max_diff = d;
                                    }
                                    if (max_diff > 1e-2f) {
                                        fprintf(stderr, "[DBG_PIPELINE] pos=%d max_logit_diff=%.6f\n",
                                                pos, max_diff);
                                    }
                                }
                            }
                        }
                    } else
#endif
                    {
                        logits = model_forward(&model, token, pos);
                    }
                }
            }

            double t_iter_end = get_time_ms();
            double wall_sec = (t_iter_end - t_iter_start) / 1000.0;
            bench_summary(&bench, iteration, wall_sec);
        }

        /* Unreachable, but for compiler */
        model_set_bench_callback(NULL, NULL);
        free(prompt_tokens);
        free(gen_buf);
        free(prompt_buf);
        free(stdin_prompt);
        if (use_qwen_tok) qwen_tokenize_free(&qwen_enc);
        else tokenizer_free(&tokenizer);
        model_free(&model);
        tensor_threadpool_free();
        return 0;
    }

    /* Generation loop */
    int total_gen = 0;
    double t_start = get_time_ms();
    double t_first_token = 0;
    double t_end = 0;

    int pos = 0;

    /* Truncate prompt if it exceeds context size */
    if (n_prompt > model.config.max_seq_len) {
        int orig_n_prompt = n_prompt;
        n_prompt = model.config.max_seq_len;
        fprintf(stderr, "Truncating prompt from %d to %d tokens to fit context %d\n",
                orig_n_prompt, n_prompt, model.config.max_seq_len);
    }

    /* Cap max_tokens so total context doesn't exceed model limit */
    if (n_prompt + max_tokens > model.config.max_seq_len) {
        int orig_max_tokens = max_tokens;
        max_tokens = model.config.max_seq_len - n_prompt;
        if (max_tokens < 0) max_tokens = 0;
        if (orig_max_tokens != max_tokens) {
            fprintf(stderr, "Capping max_tokens from %d to %d to fit context %d (prompt=%d)\n",
                    orig_max_tokens, max_tokens, model.config.max_seq_len, n_prompt);
        }
    }

    int total_steps = n_prompt + max_tokens;    if (total_steps > model.config.max_seq_len) {
        total_steps = model.config.max_seq_len;
    }

    /* Batch prefill: process only the NEW prompt tokens (the first start_pos are cached) */
    float *logits = NULL;
    if (n_prompt - start_pos > 0) {
        /* Only prefill the NEW tokens (the first start_pos are already cached). */
        int n_new = n_prompt - start_pos;
        const int *prefill_tokens = prompt_tokens + start_pos;
        #ifdef PICOLM_GPU
        int gpu_prefill_used = 0;
#endif
        /* SSM checkpoint-driven prefill chunking.
         * When checkpoint_max > 0 and the model has recurrent state, chunk
         * prefill at --checkpoint-every-nt boundaries so we can save a snapshot
         * before each chunk (server.c pattern).  Also saves a tail checkpoint
         * checkpoint_tail_offset tokens before the end of the prompt.
         * --prefill-ubatch still controls the non-checkpoint ubatch size;
         * checkpoint chunks may span multiple ubatches. */
        int ub = prefill_ubatch;
        if (ub <= 0) { const char *ev = getenv("PICOLM_PREFILL_UBATCH"); if (ev) ub = atoi(ev); }
        const int do_checkpoint_prefill = (checkpoint_max > 0 && model_has_recurrent_state(&model) && cli_checkpoint_snapshot_size > 0);
        int tail_pos = start_pos + n_new - checkpoint_tail_offset;

        if (do_checkpoint_prefill) {
            /* Mirror server.c checkpoint-driven prefill chunking.
             * Walk from start_pos to start_pos+n_new, saving a checkpoint
             * before each chunk at interval or tail boundaries.
             * Chunk is processed in one model_forward_prefill call (no ubatch split here). */
            if (tail_pos < start_pos) tail_pos = start_pos; /* clamp, like server.c */
            fprintf(stderr, "[prefill] checkpoint mode: interval=%d, tail_offset=%d, tail_pos=%d, n_new=%d, start_pos=%d\n",
                    checkpoint_interval, checkpoint_tail_offset, tail_pos, n_new, start_pos);
            /* Prune checkpoints past start_pos (abandoned trajectory from cache load) */
            { cli_checkpoint_t *prev = NULL, *cur = cli_checkpoints;
              while (cur && cur->n_tokens <= start_pos) { prev = cur; cur = cur->next; }
              if (cur) {
                  if (prev) prev->next = NULL; else cli_checkpoints = NULL;
                  while (cur) { cli_checkpoint_t *n = cur->next; free(cur->data); free(cur); cur = n; }
              } }
            int off = 0;
            while (off < n_new) {
                int cur_pos = start_pos + off;
                int remaining = n_new - off;
                int mod = cur_pos % checkpoint_interval;
                int interval_dist = (mod == 0) ? checkpoint_interval : (checkpoint_interval - mod);
                int tail_dist = tail_pos - cur_pos;
                int chunk_size = interval_dist;
                if (tail_dist > 0 && tail_dist < chunk_size) chunk_size = tail_dist;
                if (chunk_size > remaining) chunk_size = remaining;
                if (chunk_size <= 0) chunk_size = 1;
                /* Save checkpoint before processing this chunk (not at start_pos itself) */
                if (off > 0) {
                    cli_checkpoint_save(&model, checkpoint_max, cur_pos);
                }
#ifdef PICOLM_GPU
                if (model.gpu.kv_active) {
                    logits = model_forward_prefill_gpu(&model, prefill_tokens + off, chunk_size, cur_pos, NULL);
                    if (logits) gpu_prefill_used = 1;
                }
                if (!gpu_prefill_used)
#endif
                {
                    logits = model_forward_prefill(&model, prefill_tokens + off, chunk_size, cur_pos, NULL);
                }
                if (!logits) break;
                off += chunk_size;
            }
            if (off == n_new) {
                fprintf(stderr, "[prefill] %d tokens in checkpoint-driven chunks\n", n_new);
            }
        } else {
            /* Plain chunked prefill (no SSM checkpointing) */
            const int chunked = (ub > 0 && ub < n_new);
#ifdef PICOLM_GPU
            if (model.gpu.kv_active) {
                if (chunked) {
                    logits = NULL;
                    for (int off = 0; off < n_new; off += ub) {
                        int cn = n_new - off; if (cn > ub) cn = ub;
                        logits = model_forward_prefill_gpu(&model, prefill_tokens + off, cn, start_pos + off, NULL);
                        if (!logits) break;
                    }
                } else {
                    logits = model_forward_prefill_gpu(&model, prefill_tokens, n_new, start_pos, NULL);
                }
                if (logits) {
                    gpu_prefill_used = 1;
                }
            }
            if (!gpu_prefill_used)
#endif
            {
                if (chunked) {
                    logits = NULL;
                    for (int off = 0; off < n_new; off += ub) {
                        int cn = n_new - off; if (cn > ub) cn = ub;
                        logits = model_forward_prefill(&model, prefill_tokens + off, cn, start_pos + off, NULL);
                        if (!logits) break;
                    }
                    fprintf(stderr, "[prefill] %d tokens in %d ubatches of %d\n",
                            n_new, (n_new + ub - 1) / ub, ub);
                } else {
                    logits = model_forward_prefill(&model, prefill_tokens, n_new, start_pos, NULL);
                }
            }
        }
        if (!logits) {
            logits = model_forward_prefill(&model, prefill_tokens, n_new, start_pos, NULL);
        }
        if (!logits) {
            fprintf(stderr, "FATAL: prefill returned NULL, cannot generate\n");
            free(prompt_tokens); free(gen_buf); free(prompt_buf); free(stdin_prompt);
            if (use_qwen_tok) qwen_tokenize_free(&qwen_enc);
            else tokenizer_free(&tokenizer);
            model_free(&model);
            tensor_threadpool_free();
            return 1;
        }
        pos = start_pos + n_new - 1;  /* = n_prompt - 1 */
        /* Sync SSM state from host to device after CPU prefill only.
         * After GPU prefill, the device already has correct state and
         * syncing stale CPU state would overwrite it. */
#ifdef PICOLM_GPU
        if (model.gpu.kv_active && model.config.has_ssm && !gpu_prefill_used) {
            picolm_ssm_state_sync_to_device(&model, model.gpu.device);
        }
#endif
    } else if (n_prompt > 0) {
        /* Prompt fully cached: skip prefill, start generating from the last cached position */
        pos = n_prompt - 1;
        /* Need logits for the first decode step */
#ifdef PICOLM_GPU
        if (model.gpu.kv_active) {
            logits = model_forward_gpu(&model, prompt_tokens[n_prompt - 1], pos + 1);
            if (!logits) logits = model_forward(&model, prompt_tokens[n_prompt - 1], pos + 1);
        } else
#endif
        {
            logits = model_forward(&model, prompt_tokens[n_prompt - 1], pos + 1);
        }
    } else {
        /* No prompt: just generate from BOS */
        logits = model_forward(&model, tokenizer.bos_id, pos);
    }

    int token = 0;
    int next = 0;

    /* Generated token IDs, for the --cache save. */
    int *gen_ids = (int *)malloc((size_t)(total_steps + 1) * sizeof(int));
    if (!gen_ids) { fprintf(stderr, "FATAL: out of memory\n"); return 1; }
    cli_newest_fed = 0;

    /* Repetition-penalty history: the sampler appends every generated token
     * itself, so seed it with the prompt here (llama.cpp penalises against
     * prompt + generated history, not just what this process produced). */
    sampler_set_history(&sampler, prompt_tokens, n_prompt);

    /* Activate rolling checkpoint at the start of decode */
    if (cli_rolling_checkpoint_data && model_has_recurrent_state(&model)) {
        cli_checkpoint_protect_tail();
        cli_rolling_checkpoint_active = 1;
        cli_rolling_checkpoint_last_ms = get_time_ms(); /* first update after interval */
    }

    /* Batched speculative decode: one batched forward verifies all draft
     * positions at once (per-position logits), instead of one forward
     * per draft token. CPU uses model_forward_prefill_logits(); GPU-active
     * runs use model_forward_prefill_logits_gpu() (same ubatch loop,
     * GPU lm_head). PICOLM_SPEC_BATCHED=0 disables this path. */
    int spec_batched_ok = 1;
    if (getenv("PICOLM_SPEC_BATCHED") && !strcmp(getenv("PICOLM_SPEC_BATCHED"), "0"))
        spec_batched_ok = 0;
    /* Recurrent-state models (SSM/KDA/DSA) must not use the batched verify:
     * the batched forward folds ALL n_draft draft tokens into the recurrent
     * state in one call, and there is no rollback when a draft is rejected
     * part-way through -- the repair forward would continue from state
     * contaminated by the rejected tokens. The sequential path forwards one
     * token at a time, in order, so it is always safe. This also keeps
     * checkpoint saves honest: SPEC_EMIT checkpoints only run after a
     * single-token forward, never after a batched forward whose state has
     * already consumed unemitted draft tokens.
     * TODO(spec): restore batched spec for recurrent models by snapshotting
     * recurrent state (model_recurrent_state_save) before the batched
     * verify and restoring it on rejection, instead of gating them out. */
    if (model_has_recurrent_state(&model))
        spec_batched_ok = 0;
    if (spec_type && strcmp(spec_type, "ngram-mod") == 0 &&
        n_prompt > 0 && max_tokens > 0 &&
        spec_ngram_n_match > 0 && spec_draft_max > 0 && spec_batched_ok) {
        /* Emit one accepted token: grammar advance is done by the caller,
         * this does decode/print, gen_buf capture, and SSM checkpoints. */
#define SPEC_EMIT(sp_tok, sp_prev) do { \
            const char *ds; static char spec_qwen_buf[64]; \
            if (use_qwen_tok) { \
                qwen_tokenize_decode(&qwen_enc, sp_tok, spec_qwen_buf, sizeof(spec_qwen_buf)); \
                ds = spec_qwen_buf; \
            } else ds = tokenizer_decode(&tokenizer, sp_prev, sp_tok); \
            printf("%s", ds); fflush(stdout); \
            { int plen = (int)strlen(ds); \
              if (gen_buf_len + plen < max_tokens * 16 - 1) { \
                  memcpy(gen_buf + gen_buf_len, ds, (size_t)plen); \
                  gen_buf_len += plen; \
              } } \
            total_gen++; \
            if (checkpoint_max > 0 && checkpoint_interval_gen > 0 && \
                model_has_recurrent_state(&model) && cli_checkpoint_snapshot_size > 0 && \
                total_gen % checkpoint_interval_gen == 0) \
                cli_checkpoint_save(&model, checkpoint_max, start_pos + n_prompt + total_gen); \
            cli_checkpoint_rolling_update(&model, start_pos + n_prompt + total_gen - 1, \
                                          checkpoint_rolling_interval); \
        } while (0)
        spec_ngram_t spec;
        int *ctx_tokens = NULL, *draft_buf = NULL, *logits_buf = NULL;
        int ctx_len = n_prompt;
        int spec_steps = 0, spec_drafted = 0, spec_accepted = 0, spec_forwards = 0;
#ifdef PICOLM_GPU
        int spec_gpu_path = gpu_path;
#else
        int spec_gpu_path = 0;
#endif
        static int ignore_eos = -1;
        if (ignore_eos < 0) ignore_eos = getenv("PICOLM_IGNORE_EOS") ? 1 : 0;
        if (spec_ngram_init(&spec, spec_ngram_n_match, spec_draft_max,
                            spec_draft_min) == 0 &&
            (ctx_tokens = (int *)malloc((size_t)total_steps * sizeof(int))) &&
            (draft_buf = (int *)malloc((size_t)spec_draft_max * sizeof(int))) &&
            (logits_buf = (float *)malloc((size_t)spec_draft_max *
                                          (size_t)model.config.vocab_size * sizeof(float)))) {
            memcpy(ctx_tokens, prompt_tokens, (size_t)n_prompt * sizeof(int));
            spec_ngram_begin(&spec, prompt_tokens, n_prompt);
            while (ctx_len < total_steps) {
                int n_draft, stop = 0;
                if (t_first_token == 0) t_first_token = get_time_ms();
                n_draft = spec_ngram_draft(&spec, ctx_tokens, ctx_len, draft_buf);
                if (n_draft > 0 && ctx_len + n_draft >= total_steps) {
                    n_draft = total_steps - ctx_len - 1;
                    if (n_draft <= 0) n_draft = 0;
                }
                if (n_draft == 0) {
                    /* No draft: single-token generation from entry logits. */
                    int next_tok;
                    if (gbnf_active) gbnf_apply(&gbnf, logits, model.config.vocab_size);
                    else             grammar_apply(&grammar, logits, model.config.vocab_size);
                    if (gbnf_active && gbnf_is_complete(&gbnf)) break;
                    next_tok = sampler_sample(&sampler, logits, model.config.vocab_size);
                    ctx_tokens[ctx_len] = next_tok;
                    if (gbnf_active) gbnf_accept_token(&gbnf, next_tok);
                    else             grammar_advance(&grammar, &tokenizer, next_tok);
                    SPEC_EMIT(next_tok, ctx_tokens[ctx_len - 1]);
                    if (!ignore_eos && next_tok == (int)tokenizer.eos_id) break;
                    if (gbnf_active ? gbnf_is_complete(&gbnf) : grammar_is_complete(&grammar)) break;
                    logits = spec_forward(&model, next_tok, ctx_len, spec_gpu_path);
                    spec_forwards++;
                    ctx_len++;
                    if (!logits) break;
                    continue;
                }
                /* Position ctx_len is sampled from the entry logits;
                 * the batched forward is only needed if that token is
                 * accepted (it is the first draft token). */
                {
                    int sampled0;
                    if (gbnf_active) gbnf_apply(&gbnf, logits, model.config.vocab_size);
                    else             grammar_apply(&grammar, logits, model.config.vocab_size);
                    if (gbnf_active && gbnf_is_complete(&gbnf)) break;
                    sampled0 = sampler_sample(&sampler, logits, model.config.vocab_size);
                    ctx_tokens[ctx_len] = sampled0;
                    if (gbnf_active) gbnf_accept_token(&gbnf, sampled0);
                    else             grammar_advance(&grammar, &tokenizer, sampled0);
                    SPEC_EMIT(sampled0, ctx_tokens[ctx_len - 1]);
                    if (!ignore_eos && sampled0 == (int)tokenizer.eos_id) break;
                    if (sampled0 != draft_buf[0]) {
                        logits = spec_forward(&model, sampled0, ctx_len, spec_gpu_path);
                        spec_forwards++;
                        ctx_len++;
                        spec_ngram_accept(&spec, 1, n_draft);
                        spec_accepted += 1;
                        if (!logits) break;
                        continue;
                    }
                }
                /* All draft positions in one batched forward. */
                spec_steps++;
                spec_drafted += n_draft;
#ifdef PICOLM_GPU
                int batched_ok;
                if (model.gpu.kv_active && spec_gpu_path == 1)
                    batched_ok = model_forward_prefill_logits_gpu(&model, draft_buf, n_draft, ctx_len, logits_buf) == 0;
                else
                    batched_ok = model_forward_prefill_logits(&model, draft_buf, n_draft, ctx_len, logits_buf) == 0;
#else
                int batched_ok = model_forward_prefill_logits(&model, draft_buf, n_draft, ctx_len, logits_buf) == 0;
#endif
                if (!batched_ok) {
                    /* Fall back to a single forward for draft[0]. */
                    logits = spec_forward(&model, draft_buf[0], ctx_len, spec_gpu_path);
                    spec_forwards++;
                    ctx_len++;
                    if (!logits) break;
                    continue;
                }
                {
                    int n_accepted = 1; /* draft[0], accepted above */
                    int rejected = 0;
                    for (int i = 1; i < n_draft; i++) {
                        /* logits_buf[i-1] is the forward at position
                         * ctx_len + i - 1, predicting token ctx_len + i. */
                        float *cur = logits_buf + (size_t)(i - 1) * (size_t)model.config.vocab_size;
                        int sampled;
                        if (gbnf_active) gbnf_apply(&gbnf, cur, model.config.vocab_size);
                        else             grammar_apply(&grammar, cur, model.config.vocab_size);
                        if (gbnf_active && gbnf_is_complete(&gbnf)) { stop = 1; break; }
                        sampled = sampler_sample(&sampler, cur, model.config.vocab_size);
                        ctx_tokens[ctx_len + i] = sampled;
                        if (gbnf_active) gbnf_accept_token(&gbnf, sampled);
                        else             grammar_advance(&grammar, &tokenizer, sampled);
                        SPEC_EMIT(sampled, ctx_tokens[ctx_len + i - 1]);
                        if (!ignore_eos && sampled == (int)tokenizer.eos_id) { stop = 1; n_accepted = i + 1; break; }
                        if (sampled != draft_buf[i]) {
                            logits = spec_forward(&model, sampled, ctx_len + i, spec_gpu_path);
                            spec_forwards++;
                            n_accepted = i + 1;
                            rejected = 1;
                            break;
                        }
                        n_accepted = i + 1;
                    }
                    if (!stop && !rejected) {
                        /* Post-draft token from the last batched position. */
                        float *cur = logits_buf + (size_t)(n_draft - 1) * (size_t)model.config.vocab_size;
                        int post_draft;
                        if (gbnf_active) gbnf_apply(&gbnf, cur, model.config.vocab_size);
                        else             grammar_apply(&grammar, cur, model.config.vocab_size);
                        if (gbnf_active && gbnf_is_complete(&gbnf)) stop = 1;
                        else {
                            post_draft = sampler_sample(&sampler, cur, model.config.vocab_size);
                            ctx_tokens[ctx_len + n_draft] = post_draft;
                            if (gbnf_active) gbnf_accept_token(&gbnf, post_draft);
                            else             grammar_advance(&grammar, &tokenizer, post_draft);
                            SPEC_EMIT(post_draft, ctx_tokens[ctx_len + n_draft - 1]);
                            n_accepted++;
                            if (!ignore_eos && post_draft == (int)tokenizer.eos_id) stop = 1;
                            else {
                                logits = spec_forward(&model, post_draft, ctx_len + n_draft, spec_gpu_path);
                                spec_forwards++;
                                if (!logits) stop = 1;
                            }
                        }
                    }
                    ctx_len += n_accepted;
                    spec_ngram_accept(&spec, n_accepted, n_draft);
                    spec_accepted += n_accepted;
                    if (stop) break;
                    if (gbnf_active ? gbnf_is_complete(&gbnf) : grammar_is_complete(&grammar)) break;
                }
            }
            fprintf(stderr, "Speculative (batched): %d steps, %d drafted, %d accepted (%.1f%% accept rate)\n",
                    spec_steps, spec_drafted, spec_accepted,
                    spec_drafted > 0 ? 100.0 * (double)spec_accepted / (double)spec_drafted : 0.0);
            fprintf(stderr, "Effective: %d tokens in %d forward passes (%.2f passes/token)\n",
                    total_gen, spec_forwards,
                    total_gen > 0 ? (double)spec_forwards / (double)total_gen : 0.0);
        } else {
            fprintf(stderr, "WARNING: batched speculative setup failed (OOM); using plain loop\n");
        }
        spec_ngram_free(&spec);
        free(ctx_tokens);
        free(draft_buf);
        free(logits_buf);
#undef SPEC_EMIT
    } else if (spec_type && strcmp(spec_type, "ngram-mod") == 0 &&
        n_prompt > 0 && max_tokens > 0 &&
        spec_ngram_n_match > 0 && spec_draft_max > 0) {
        /* Speculative (ngram-mod) generation. How the KV cache was
         * populated -- fresh prefill, partial prefill, or restored from
         * a --cache file -- is irrelevant here: all three entry paths
         * leave KV[0..n_prompt-1] holding prompt_tokens and `logits`
         * from a forward that consumed the last prompt token, exactly
         * as the plain loop's first iteration expects. ctx_len starts
         * at n_prompt and every forward in this loop writes the next
         * position, so the invariant is re-established after the first
         * forward regardless of which entry path produced `logits`.
         * (start_pos only governs how much of the prompt still needed
         * prefill; it never gates generation.) */
        spec_ngram_t spec;
        int *ctx_tokens = NULL, *draft_buf = NULL;
        int ctx_len = n_prompt;
        int spec_steps = 0, spec_drafted = 0, spec_accepted = 0, spec_forwards = 0;
#ifdef PICOLM_GPU
        int spec_gpu_path = gpu_path;
#else
        int spec_gpu_path = 0;
#endif
        static int ignore_eos = -1;
        if (ignore_eos < 0) ignore_eos = getenv("PICOLM_IGNORE_EOS") ? 1 : 0;
        if (spec_ngram_init(&spec, spec_ngram_n_match, spec_draft_max,
                            spec_draft_min) == 0 &&
            (ctx_tokens = (int *)malloc((size_t)total_steps * sizeof(int))) &&
            (draft_buf = (int *)malloc((size_t)spec_draft_max * sizeof(int)))) {
            memcpy(ctx_tokens, prompt_tokens, (size_t)n_prompt * sizeof(int));
            spec_ngram_begin(&spec, prompt_tokens, n_prompt);
            while (ctx_len < total_steps) {
                int n_draft, stop = 0;
                if (t_first_token == 0) t_first_token = get_time_ms();
                n_draft = spec_ngram_draft(&spec, ctx_tokens, ctx_len, draft_buf);
                /* Cap the draft so the all-accepted round (draft + one
                 * post-draft token) cannot overshoot total_steps. */
                if (n_draft > 0 && ctx_len + n_draft >= total_steps) {
                    n_draft = total_steps - ctx_len - 1;
                    if (n_draft <= 0) n_draft = 0;
                }
                if (n_draft == 0) {
                    /* No draft: single-token generation, as in the plain loop. */
                    int next_tok;
                    if (gbnf_active) gbnf_apply(&gbnf, logits, model.config.vocab_size);
                    else             grammar_apply(&grammar, logits, model.config.vocab_size);
                    if (gbnf_active && gbnf_is_complete(&gbnf)) break;
                    next_tok = sampler_sample(&sampler, logits, model.config.vocab_size);
                    ctx_tokens[ctx_len] = next_tok;
                    /* Emit immediately: grammar advances per token, in order. */
                    if (gbnf_active) gbnf_accept_token(&gbnf, next_tok);
                    else             grammar_advance(&grammar, &tokenizer, next_tok);
                    { const char *ds;
                      static char spec_qwen_buf[64];
                      if (use_qwen_tok) {
                          qwen_tokenize_decode(&qwen_enc, next_tok, spec_qwen_buf, sizeof(spec_qwen_buf));
                          ds = spec_qwen_buf;
                      } else ds = tokenizer_decode(&tokenizer, ctx_tokens[ctx_len - 1], next_tok);
                      printf("%s", ds); fflush(stdout);
                      { int plen = (int)strlen(ds);
                        if (gen_buf_len + plen < max_tokens * 16 - 1) {
                            memcpy(gen_buf + gen_buf_len, ds, (size_t)plen);
                            gen_buf_len += plen;
                        }
                      }
                    }
                    total_gen++;
                    if (checkpoint_max > 0 && checkpoint_interval_gen > 0 &&
                        model_has_recurrent_state(&model) && cli_checkpoint_snapshot_size > 0 &&
                        total_gen % checkpoint_interval_gen == 0)
                        cli_checkpoint_save(&model, checkpoint_max, start_pos + n_prompt + total_gen);
                    cli_checkpoint_rolling_update(&model, start_pos + n_prompt + total_gen - 1,
                                                  checkpoint_rolling_interval);
                    if (!ignore_eos && next_tok == (int)tokenizer.eos_id) break;
                    if (gbnf_active ? gbnf_is_complete(&gbnf) : grammar_is_complete(&grammar)) break;
                    logits = spec_forward(&model, next_tok, ctx_len, spec_gpu_path);
                    spec_forwards++;
                    ctx_len++;
                    if (!logits) break;
                    continue;
                }
                /* Verify the draft one position at a time. */
                spec_steps++;
                spec_drafted += n_draft;
                {
                    int n_accepted = 0;
                    int last_token = ctx_tokens[ctx_len - 1];
                    int rejected = 0;
                    for (int i = 0; i < n_draft; i++) {
                        int sampled;
                        if (i > 0) {
                            logits = spec_forward(&model, last_token, ctx_len + i - 1, spec_gpu_path);
                            spec_forwards++;
                            if (!logits) { stop = 1; break; }
                        }
                        if (gbnf_active) gbnf_apply(&gbnf, logits, model.config.vocab_size);
                        else             grammar_apply(&grammar, logits, model.config.vocab_size);
                        if (gbnf_active && gbnf_is_complete(&gbnf)) { stop = 1; break; }
                        sampled = sampler_sample(&sampler, logits, model.config.vocab_size);
                        ctx_tokens[ctx_len + i] = sampled;
                        last_token = sampled;
                        if (gbnf_active) gbnf_accept_token(&gbnf, sampled);
                        else             grammar_advance(&grammar, &tokenizer, sampled);
                        { const char *ds;
                          static char spec_qwen_buf[64];
                          if (use_qwen_tok) {
                              qwen_tokenize_decode(&qwen_enc, sampled, spec_qwen_buf, sizeof(spec_qwen_buf));
                              ds = spec_qwen_buf;
                          } else ds = tokenizer_decode(&tokenizer, ctx_tokens[ctx_len + i - 1], sampled);
                          printf("%s", ds); fflush(stdout);
                          { int plen = (int)strlen(ds);
                            if (gen_buf_len + plen < max_tokens * 16 - 1) {
                                memcpy(gen_buf + gen_buf_len, ds, (size_t)plen);
                                gen_buf_len += plen;
                            }
                          }
                        }
                        total_gen++;
                        if (checkpoint_max > 0 && checkpoint_interval_gen > 0 &&
                            model_has_recurrent_state(&model) && cli_checkpoint_snapshot_size > 0 &&
                            total_gen % checkpoint_interval_gen == 0)
                            cli_checkpoint_save(&model, checkpoint_max, start_pos + n_prompt + total_gen);
                        cli_checkpoint_rolling_update(&model, start_pos + n_prompt + total_gen - 1,
                                                      checkpoint_rolling_interval);
                        if (!ignore_eos && sampled == (int)tokenizer.eos_id) { stop = 1; break; }
                        if (sampled != draft_buf[i]) {
                            /* Reject: the forward that produced these logits
                             * fed draft[i-1], not `sampled`, so KV[ctx_len+i]
                             * is still unwritten. Re-forward with the sampled
                             * token to fix KV and get consistent logits. */
                            logits = spec_forward(&model, sampled, ctx_len + i, spec_gpu_path);
                            spec_forwards++;
                            n_accepted = i + 1;
                            rejected = 1;
                            break;
                        }
                        n_accepted = i + 1;
                    }
                    if (!stop && !rejected && n_accepted == n_draft) {
                        /* All drafts accepted: one more forward to sample
                         * the post-draft token, then one more to leave
                         * `logits` predicting the new ctx_len. */
                        int post_draft;
                        logits = spec_forward(&model, last_token, ctx_len + n_draft - 1, spec_gpu_path);
                        spec_forwards++;
                        if (!logits) stop = 1;
                        else {
                            if (gbnf_active) gbnf_apply(&gbnf, logits, model.config.vocab_size);
                            else             grammar_apply(&grammar, logits, model.config.vocab_size);
                            if (gbnf_active && gbnf_is_complete(&gbnf)) stop = 1;
                            else {
                                post_draft = sampler_sample(&sampler, logits, model.config.vocab_size);
                                ctx_tokens[ctx_len + n_draft] = post_draft;
                                last_token = post_draft;
                                if (gbnf_active) gbnf_accept_token(&gbnf, post_draft);
                                else             grammar_advance(&grammar, &tokenizer, post_draft);
                                { const char *ds;
                                  static char spec_qwen_buf[64];
                                  if (use_qwen_tok) {
                                      qwen_tokenize_decode(&qwen_enc, post_draft, spec_qwen_buf, sizeof(spec_qwen_buf));
                                      ds = spec_qwen_buf;
                                  } else ds = tokenizer_decode(&tokenizer, ctx_tokens[ctx_len + n_draft - 1], post_draft);
                                  printf("%s", ds); fflush(stdout);
                                  { int plen = (int)strlen(ds);
                                    if (gen_buf_len + plen < max_tokens * 16 - 1) {
                                        memcpy(gen_buf + gen_buf_len, ds, (size_t)plen);
                                        gen_buf_len += plen;
                                    }
                                  }
                                }
                                total_gen++;
                                if (checkpoint_max > 0 && checkpoint_interval_gen > 0 &&
                                    model_has_recurrent_state(&model) && cli_checkpoint_snapshot_size > 0 &&
                                    total_gen % checkpoint_interval_gen == 0)
                                    cli_checkpoint_save(&model, checkpoint_max, start_pos + n_prompt + total_gen);
                                cli_checkpoint_rolling_update(&model, start_pos + n_prompt + total_gen - 1,
                                                             checkpoint_rolling_interval);
                                n_accepted++;
                                if (!ignore_eos && post_draft == (int)tokenizer.eos_id) stop = 1;
                                else {
                                    logits = spec_forward(&model, post_draft, ctx_len + n_draft, spec_gpu_path);
                                    spec_forwards++;
                                    if (!logits) stop = 1;
                                }
                            }
                        }
                    }
                    ctx_len += n_accepted;
                    if (getenv("PICOLM_SPEC_DBG"))
                        fprintf(stderr, "[SPEC] draft=%d accepted=%d rejected=%d ctx_len=%d total_gen=%d\n",
                                n_draft, n_accepted, rejected, ctx_len, total_gen);
                    spec_ngram_accept(&spec, n_accepted, n_draft);
                    spec_accepted += n_accepted;
                    if (stop) break;
                    if (gbnf_active ? gbnf_is_complete(&gbnf) : grammar_is_complete(&grammar)) break;
                }
            }
            fprintf(stderr, "Speculative: %d steps, %d drafted, %d accepted (%.1f%% accept rate)\n",
                    spec_steps, spec_drafted, spec_accepted,
                    spec_drafted > 0 ? 100.0 * (double)spec_accepted / (double)spec_drafted : 0.0);
            fprintf(stderr, "Effective: %d tokens in %d forward passes (%.2f passes/token)\n",
                    total_gen, spec_forwards,
                    total_gen > 0 ? (double)spec_forwards / (double)total_gen : 0.0);
        } else {
            fprintf(stderr, "WARNING: speculative decoding setup failed (OOM); using plain loop\n");
        }
        spec_ngram_free(&spec);
        free(ctx_tokens);
        free(draft_buf);
    } else
    /* Emit exactly max_tokens tokens: pos starts at n_prompt-1 (the last
     * prompt token is already fed), so the last iteration is
     * total_steps-1. With no prompt, pos starts at 0 after the BOS feed,
     * and the bound is total_steps itself. */
    for (; pos < total_steps - (n_prompt > 0 ? 1 : 0); pos++) {
        /* Generation: apply grammar constraints, then sample */
        if (t_first_token == 0) {
            t_first_token = get_time_ms();
        }

                if (gbnf_active) gbnf_apply(&gbnf, logits, model.config.vocab_size);
                else            grammar_apply(&grammar, logits, model.config.vocab_size);
        /* A grammar that has run out of legal continuations must STOP, not
         * sample. gbnf_apply() masks every token in that state, and feeding an
         * all -INFINITY array to softmax() gives max=-inf, so
         * expf(x - max) is expf(NaN) for every entry and the whole
         * distribution becomes NaN. Checking here means the caller never
         * samples from it. */
        if (gbnf_active && gbnf_is_complete(&gbnf)) {
            fprintf(stderr, "GBNF: no legal continuation (grammar state exhausted); stopping\n");
            break;
        }
        if (getenv("PICOLM_LOGITS_DUMP")) {
            dump_top_logits(logits, model.config.vocab_size, pos, 5);
            /* Also show what the top candidates decode to: a sane model should
             * prefer meaningful pieces, not raw byte tokens. */
            if (use_qwen_tok) {
                static char dbuf[8][64];
                int ids[8]; float vals[8];
                int n_top = 0;
                for (int k = 0; k < 5; k++) {
                    int bi = -1; float bv = -1e30f;
                    for (int i = 0; i < model.config.vocab_size; i++) {
                        int seen = 0;
                        for (int j = 0; j < k; j++) if (ids[j] == i) { seen = 1; break; }
                        if (!seen && logits[i] > bv) { bv = logits[i]; bi = i; }
                    }
                    if (bi < 0) break;
                    ids[k] = bi; vals[k] = bv;
                    qwen_tokenize_decode2(&qwen_enc, bi, dbuf[k], 64, 1);
                    n_top = k + 1;
                }
                fprintf(stderr, "[TOPDEC pos=%d]", pos);
                for (int k = 0; k < n_top; k++)
                    fprintf(stderr, " %d='%s'(%.3f)", ids[k], dbuf[k], vals[k]);
                fprintf(stderr, "\n");
            }
        }
        dump_logits_to_file(logits, model.config.vocab_size, pos);
        {
            const char *dp = getenv("PICOLM_DS2_DUMP_POS");
            if (dp && *dp) {
                int dump = 0;
                size_t dplen = strlen(dp);
                if (dplen && dp[dplen-1] == '-') dump = (pos >= atoi(dp));
                else { const char *p = dp;
                       while (*p) { if (*p==',') { p++; continue; }
                           char *e=NULL; long v=strtol(p,&e,10);
                           if (e==p) break;
                           if ((long)pos==v) { dump=1; break; } p=e; } }
                if (dump) {
                    const int V = model.config.vocab_size;
                    const char *path = getenv("PICOLM_DS2_DUMP_FILE");
                    if (path) {
                        FILE *f = fopen(path, "a");
                        if (f) { fprintf(f, "pos=%d vocab=%d\n", pos, V);
                                 for (int i = 0; i < V; i++) fprintf(f, "%d %.6f\n", i, logits[i]);
                                 fclose(f); }
                    }
                }
            }
        }
        next = sampler_sample(&sampler, logits, model.config.vocab_size);
        if (getenv("PICOLM_DBG"))
        if (getenv("PICOLM_DBG")) {
            fprintf(stderr, "[GEN] pos=%d next=%d eos=%d\n", pos, next, (int)tokenizer.eos_id);
        }
        /* Update grammar state with the generated token */
        if (gbnf_active) gbnf_accept_token(&gbnf, next);
        else            grammar_advance(&grammar, &tokenizer, next);

        /* Decode and print */
        static char qwen_decode_buf[64];
        const char *decode_str;
        if (use_qwen_tok) {
            qwen_tokenize_decode(&qwen_enc, next, qwen_decode_buf, sizeof(qwen_decode_buf));
            decode_str = qwen_decode_buf;
        } else {
            decode_str = tokenizer_decode(&tokenizer, token, next);
        }
        printf("%s", decode_str);
        fflush(stdout);
        /* Also capture in buffer */
        { int plen = (int)strlen(decode_str);
          if (gen_buf_len + plen < max_tokens * 16 - 1) {
              memcpy(gen_buf + gen_buf_len, decode_str, plen);
              gen_buf_len += plen;
          }
        }

        gen_ids[total_gen++] = next;
        cli_newest_fed = 0;

        /* Generation checkpoint: every checkpoint_interval_gen tokens.
         * The state has been fed the prompt plus total_gen-1 generated
         * tokens (this one is only fed at the bottom), so the checkpoint
         * position is n_prompt + total_gen - 1 -- start_pos must not be
         * added again: the prompt is already counted in n_prompt. */
        if (checkpoint_max > 0 && checkpoint_interval_gen > 0 && model_has_recurrent_state(&model) && cli_checkpoint_snapshot_size > 0
            && total_gen % checkpoint_interval_gen == 0) {
            cli_checkpoint_save(&model, checkpoint_max, n_prompt + total_gen - 1);
        }
        /* Rolling checkpoint: time-based, independent of token interval */
        cli_checkpoint_rolling_update(&model, n_prompt + total_gen - 1, checkpoint_rolling_interval);

        /* Stop on EOS or grammar completion.
         * PICOLM_IGNORE_EOS=1 keeps going past EOS, which the HTTP server
         * already allows per request (`ignore_eos`). Useful for benchmarking:
         * a short prompt on a chat-tuned model otherwise stops after a few
         * dozen tokens, which is far too few to characterise decode latency.
         * Like the server, grammar completion still stops generation. */
        static int ignore_eos = -1;
        if (ignore_eos < 0) ignore_eos = getenv("PICOLM_IGNORE_EOS") ? 1 : 0;
        if (!ignore_eos && next == (int)tokenizer.eos_id) break;
        if (gbnf_active ? gbnf_is_complete(&gbnf) : grammar_is_complete(&grammar)) break;

        token = next;
        /* PICOLM_SPLITTEST=<k>: run the layer range [0,k) then [k,N) via
         * model_forward_range() and compare the logits with a normal full
         * model_forward() run. Validates the hybrid split plumbing without
         * needing any GPU. */
        {
            static int splittest = -2;
            if (splittest == -2) {
                const char *ev = getenv("PICOLM_SPLITTEST");
                splittest = ev ? atoi(ev) : -1;
            }
            if (splittest > 0 && splittest < model.config.n_layers && total_gen == 1) {
                int k = splittest;
                extern float *model_forward_range(model_t *, int, int, int, int, int, int);
                /* Recurrent state (SSM layers) is MUTATED by every forward pass,
                 * so the three runs below must each start from the same state or
                 * the comparison is meaningless: on Qwen3.6-27B the diff was a
                 * constant 5.26 regardless of k, which is the signature of the
                 * test, not the split, being wrong. Snapshot and restore. */
                size_t rs_sz = model_recurrent_state_size(&model);
                uint8_t *rs = rs_sz ? (uint8_t *)malloc(rs_sz) : NULL;
                if (rs) model_recurrent_state_save(&model, rs, rs_sz);
                float *full = model_forward(&model, token, pos + 1);
                float ref[8] = {0};
                int nref = model.config.vocab_size < 8 ? model.config.vocab_size : 8;
                for (int i = 0; i < nref; i++) ref[i] = full[i];
                if (rs) model_recurrent_state_restore(&model, rs, rs_sz);
                /* head */
                model_forward_range(&model, token, pos + 1, 0, k, 1, 0);
                /* tail: residual already in s->x */
                float *split = model_forward_range(&model, token, pos + 1, k,
                                                   model.config.n_layers - model.config.n_mtp_layers, 0, 1);
                /* Restore the snapshot: head + tail have each fed the token
                 * once more; the loop below feeds it exactly once. */
                if (rs) model_recurrent_state_restore(&model, rs, rs_sz);
                int bad = 0;
                double mx = 0;
                for (int i = 0; i < nref; i++) {
                    double d = split[i] - ref[i];
                    if (d < 0) d = -d;
                    if (d > mx) mx = d;
                    if (d > 1e-5) bad++;
                }
                fprintf(stderr, "[SPLITTEST] k=%d/%d  max|diff| over first %d logits = %.6g  %s\n",
                        k, model.config.n_layers, nref, mx, bad ? "MISMATCH" : "OK");
                free(rs);
            }
        }
#ifdef PICOLM_GPU
        static int dbg_pipeline_active = 0, dbg_pipeline_init = 0;
        if (!dbg_pipeline_init++) {
            const char *dbg = getenv("PICOLM_DBG_PIPELINE");
            if (dbg && atoi(dbg)) {
                dbg_pipeline_active = 1;
                fprintf(stderr, "INFO: PICOLM_DBG_PIPELINE active (default loop)\n");
            }
        }
        if (model.gpu.kv_active && gpu_path == 1) {
            /* PICOLM_TOKPROF: per-token wall latency, to characterise
             * straggling (uneven decode timing). Prints one line per token so
             * the distribution can be inspected directly rather than inferred
             * from an average. */
            static int tokprof = -1;
            if (tokprof < 0) tokprof = getenv("PICOLM_TOKPROF") ? 1 : 0;
            double _tk0 = tokprof ? get_time_ms() : 0.0;
            logits = model_forward_gpu(&model, token, pos + 1);
            if (tokprof)
                fprintf(stderr, "[TOK] %6.2f ms\n", get_time_ms() - _tk0);
            if (!logits) logits = model_forward(&model, token, pos + 1);
            /* PICOLM_DBG_PIPELINE: compare GPU pipeline vs CPU at first token only
             * (running CPU path for all tokens corrupts the KV cache shared with GPU) */
            if (dbg_pipeline_active && logits && pos == n_prompt) {
                float *logits_cpu = model_forward(&model, token, pos + 1);
                if (logits_cpu) {
                    float max_diff = 0.0f;
                    for (int v = 0; v < model.config.vocab_size; v++) {
                        float d = logits[v] - logits_cpu[v];
                        if (d < 0) d = -d;
                        if (d > max_diff) max_diff = d;
                    }
                    fprintf(stderr, "[DBG_PIPELINE] pos=%d max_logit_diff=%.6f\n",
                            pos + 1, max_diff);
                }
            }
        } else
#endif
        {
            /* PICOLM_TOKPROF: per-token wall time for the CPU path. This exists
             * because "generation tok/s" is an average over the whole loop, and
             * the loop also does sampling, grammar and checkpoint work -- a slow
             * *forward pass* and a slow *surround* look identical from the
             * average alone. */
            static int tokprof_cpu = -1;
            if (tokprof_cpu < 0) tokprof_cpu = getenv("PICOLM_TOKPROF") ? 1 : 0;
            double _tk1 = tokprof_cpu ? get_time_ms() : 0.0;
            logits = model_forward(&model, token, pos + 1);
            if (tokprof_cpu)
                fprintf(stderr, "[TOK] pos=%d %6.2f ms\n", pos + 1,
                        get_time_ms() - _tk1);
        }
        cli_newest_fed = 1;
    }

    printf("\n");
    /* Deactivate rolling checkpoint after generation ends */
    cli_rolling_checkpoint_active = 0;
    t_end = get_time_ms();

    /* Save KV cache if requested: save the FULL conversation (prompt + generated tokens),
     * then append SSM checkpoints to the same file.  This way the next --cache load
     * restores the complete state and can continue generating from where we left off. */
    if (cache_file && n_prompt > 0) {
        /* Exactly what the model state holds: the prompt plus the generated
         * tokens that were actually fed (the last sampled token is not
         * fed when generation ends on EOS / a stop condition). */
        int total_tokens = n_prompt + total_gen - (total_gen > 0 && !cli_newest_fed);
        /* Build full token array: prompt + generated tokens, exactly as
         * evaluated -- do not re-tokenize the printed text to guess. */
        int *all_tokens = (int *)malloc((size_t)total_tokens * sizeof(int));
        memcpy(all_tokens, prompt_tokens, (size_t)n_prompt * sizeof(int));
        memcpy(all_tokens + n_prompt, gen_ids,
               (size_t)(total_tokens - n_prompt) * sizeof(int));

        /* kvcache_save() writes the HOST KV mirror, and GPU decode never updates it: download the
         * device cache first (any KV type; only the layers the device holds), or the file contains
         * zeros for everything generated on the GPU and restoring it destroys the session. */
#ifdef PICOLM_GPU
        if (model.gpu.kv_active && model.gpu.device >= 0 && total_tokens > 0) {
            int n_attn_ord = model.gpu.gpu_kv_layers;
            if (n_attn_ord <= 0) n_attn_ord = picolm_count_attn_layers(&model);
            if (!kv_mirror_ensure(&model))
                fprintf(stderr, "WARNING: cannot allocate the host KV mirror; the saved cache will be incomplete\n");
            else if (!picolm_gpu_kv_flush_to_cpu(model.state.key_cache, model.state.val_cache,
                                            n_attn_ord, model.config.max_seq_len, total_tokens,
                                            model.state.kv_row_size_k, model.state.kv_row_size_v,
                                            model.gpu.device))
                fprintf(stderr, "WARNING: could not download the GPU KV cache; the saved cache will be incomplete\n");
        }
#endif
        kvcache_save(&model, cache_file, total_tokens, all_tokens);

        /* Append checkpoints to the file (after main KV+SSM data).
         * Includes the rolling checkpoint if active. */
        { int n_cps = 0; for (cli_checkpoint_t *c = cli_checkpoints; c; c = c->next) n_cps++;
          int cli_has_rolling = (cli_rolling_checkpoint_active && cli_rolling_checkpoint_data != NULL);
          if ((n_cps > 0 || cli_has_rolling) && cli_checkpoint_snapshot_size > 0) {
#ifdef _WIN32
              int fd = _open(cache_file, _O_WRONLY | _O_APPEND | _O_BINARY);
#else
              int fd = open(cache_file, O_WRONLY | O_APPEND);
#endif
              if (fd >= 0) {
                  uint32_t cp_magic = 0x43505350; /* "CSPS" backwards */
                  /* Dedup: skip rolling if its position already exists in linked list */
                  int cli_rolling_dup = 0;
                  for (cli_checkpoint_t *dc = cli_checkpoints; dc && !cli_rolling_dup; dc = dc->next)
                      if (dc->n_tokens == cli_rolling_checkpoint_n_tokens) cli_rolling_dup = 1;
                  int cli_rolling_written = cli_has_rolling && !cli_rolling_dup;
                  uint32_t cp_count = (uint32_t)(n_cps + cli_rolling_written);
#ifdef _WIN32
                  _write(fd, (char *)&cp_magic, sizeof(cp_magic));
                  _write(fd, (char *)&cp_count, sizeof(cp_count));
#else
                  write(fd, &cp_magic, sizeof(cp_magic));
                  write(fd, &cp_count, sizeof(cp_count));
#endif
                  cli_checkpoint_t *cp = cli_checkpoints;
                  while (cp) {
                      uint32_t cp_n = (uint32_t)cp->n_tokens;
#ifdef _WIN32
                      _write(fd, (char *)&cp_n, sizeof(cp_n));
                      _write(fd, (char *)cp->data, (unsigned)cli_checkpoint_snapshot_size);
#else
                      write(fd, &cp_n, sizeof(cp_n));
                      write(fd, cp->data, (unsigned)cli_checkpoint_snapshot_size);
#endif
                      cp = cp->next;
                  }
                  /* Write rolling checkpoint after linked-list ones (deduped above) */
                  if (cli_rolling_written) {
                      uint32_t cp_n = (uint32_t)cli_rolling_checkpoint_n_tokens;
#ifdef _WIN32
                      _write(fd, (char *)&cp_n, sizeof(cp_n));
                      _write(fd, (char *)cli_rolling_checkpoint_data, (unsigned)cli_checkpoint_snapshot_size);
#else
                      write(fd, &cp_n, sizeof(cp_n));
                      write(fd, cli_rolling_checkpoint_data, (unsigned)cli_checkpoint_snapshot_size);
#endif
                  }
#ifdef _WIN32
                  _close(fd);
#else
                  close(fd);
#endif
                  fprintf(stderr, "\n[cli] Saved %d SSM checkpoints (%.1f MB total)\n",
                          n_cps + cli_rolling_written, (double)(n_cps + cli_rolling_written) * (double)cli_checkpoint_snapshot_size / (1024*1024));
              }
          } }
        free(all_tokens);
    }
    free(cache_tokens);
    free(gen_ids);
    /* Free checkpoints */
    { for (cli_checkpoint_t *c = cli_checkpoints; c; ) { cli_checkpoint_t *n = c->next; free(c->data); free(c); c = n; } cli_checkpoints = NULL; }
    free(cli_checkpoint_scratch); cli_checkpoint_scratch = NULL;
    free(cli_rolling_checkpoint_data); cli_rolling_checkpoint_data = NULL;

    double total_time = (t_end - t_start) / 1000.0;
    if (t_first_token == 0) t_first_token = t_end;
    double gen_time = (t_end - t_first_token) / 1000.0;
    double prefill_time = (t_first_token - t_start) / 1000.0;
    int actual_prefill = n_prompt - start_pos;
    if (actual_prefill < 0) actual_prefill = 0;

    fprintf(stderr, "---\n");
    fprintf(stderr, "Prefill: %d tokens in %.2fs (%.1f tok/s)%s\n",
            actual_prefill, prefill_time,
            prefill_time > 0 ? (double)actual_prefill / prefill_time : 0,
            start_pos > 0 ? " [partially cached]" : "");
    fprintf(stderr, "Generation: %d tokens in %.2fs (%.1f tok/s)\n",
            total_gen, gen_time,
            gen_time > 0 ? (double)total_gen / gen_time : 0);
    fprintf(stderr, "Total: %.2fs\n", total_time);
    /* DeepSeek V4.1 per-token phase table (PICOLM_DSV41_PROF=1). No-op for
     * every other architecture and when the env var is unset. */
    dsv41_dec_prof_dump();
    gen_buf[gen_buf_len] = '\0';
    fprintf(stderr, "OUTPUT: %s\n", gen_buf);
    free(gen_buf);
    {
        const char *kname = "f16";
        if (model.state.kv_type_k == KV_CACHE_Q8_0) kname = "q8_0";
        else if (model.state.kv_type_k == KV_CACHE_Q4_0) kname = "q4_0";
        else if (model.state.kv_type_k == KV_CACHE_TQ3) kname = "tq3";
        else if (model.state.kv_type_k == KV_CACHE_TQ4) kname = "tq4";
        const char *vname = "f16";
        if (model.state.kv_type_v == KV_CACHE_Q8_0) vname = "q8_0";
        else if (model.state.kv_type_v == KV_CACHE_Q4_0) vname = "q4_0";
        else if (model.state.kv_type_v == KV_CACHE_TQ3) vname = "tq3";
        else if (model.state.kv_type_v == KV_CACHE_TQ4) vname = "tq4";
        fprintf(stderr, "Memory: %.2f MB runtime state (%s/%s KV cache)\n",
                (double)model.state.mem_size / (1024.0 * 1024.0), kname, vname);
    }

    /* Cleanup */
    if (model.locked_layers > 0)
        model_unlock_layers(&model);
    grammar_free(&grammar);
    if (gbnf_active) {
        gbnf_free(&gbnf);
        if (gbnf_vocab) { for (int i = 0; i < model.config.vocab_size; i++) free(gbnf_vocab[i]); free(gbnf_vocab); }
    }
    if (g_logits_dump_fp) fclose(g_logits_dump_fp);
    free(prompt_tokens);
    free(prompt_buf);
    free(stdin_prompt);
    if (use_qwen_tok) qwen_tokenize_free(&qwen_enc);
    else tokenizer_free(&tokenizer);
#ifdef PICOLM_VIZ
    if (viz_mode) viz_free();
#endif
    model_free(&model);
    tensor_threadpool_free();

    return 0;
}
