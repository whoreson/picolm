/*
 * PicoLM OpenAI-Compatible HTTP Server
 *
 * Supports:
 *   POST /v1/chat/completions  - Chat completions (with streaming)
 *   POST /v1/completions        - Raw completions (with streaming)
 *   GET  /v1/models             - List available models
 *   GET  /health                - Health check (OAI-compatible)
 *
 * Build: compile with -DPICOLM_SERVER
 * Usage: ./picolm --server <model.gguf> [--port PORT] [--host HOST]
 */

#include "model.h"
#include "backend_gpu.h"
#include "tensor.h"
#include "tokenizer.h"
#include "sampler.h"
#include "gbnf.h"
#include "spec_ngram.h"
#include "cJSON.h"
#include "qwen_tokenize.h"
#ifdef PICOLM_VIZ
#include "viz.h"
#endif

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <errno.h>
#ifdef _OPENMP
#include <omp.h>
#endif

#ifdef _WIN32
#include <winsock2.h>
#include <ws2tcpip.h>
#include <errno.h>
#include <io.h>
#include <fcntl.h>
#ifdef _MSC_VER
#pragma comment(lib, "ws2_32.lib")
/* MSVC-specific polyfills: MinGW/MSYS2 provides these types natively */
#ifndef socklen_t
typedef int socklen_t;
#endif
#ifndef ssize_t
typedef SSIZE_T ssize_t;
#endif
#ifndef off_t
typedef long long off_t;
#endif
#endif /* _MSC_VER */
#define SHUT_RD SD_RECEIVE
#define SHUT_WR SD_SEND
#define SHUT_RDWR SD_BOTH
/* On Windows, INVALID_SOCKET is the standard way to check for error */
#define SOCKET_INVALID INVALID_SOCKET
#else
#include <sys/types.h>
#include <sys/socket.h>
#include <netinet/in.h>
#include <netinet/tcp.h>
#include <arpa/inet.h>
#include <unistd.h>
#include <signal.h>
/* Very old macOS 10.4 SDK (GCC 4.0.x, no _DARWIN_C_SOURCE) didn't declare
 * signal() with -std=c99. Newer SDKs and iOS SDKs declare it properly.
 * Only provide our own declaration when _DARWIN_C_SOURCE is NOT defined
 * AND the system header hasn't already declared it. */
#if defined(__APPLE__) && defined(__GNUC__) && __GNUC__ == 4 && __GNUC_MINOR__ <= 2 && !defined(_DARWIN_C_SOURCE) && !defined(_SIGNAL_H_)
extern void (*signal(int signum, void (*handler)(int)))(int);
#endif
#include <fcntl.h>
#include <poll.h>
#define closesocket close
typedef int SOCKET;
#define SOCKET_INVALID ((SOCKET)-1)
#endif

#include "picolm_server.h"
#include <time.h>

/* Declared in picolm.c */
extern double get_time_ms(void);

/* Declared in model_core.c / model_internal.h */
extern void bench_emit(int l, int is_prefill, double elapsed_ms, long minflt, long majflt);

/* ---- --benchmark-live callback for server --------------------------------- */
typedef struct {
    int n_layers;
    int n_active_layers;
    size_t layer_weight_sizes[128];
} server_bench_ctx_t;

static server_bench_ctx_t g_sbench;
static int g_sbench_active = 0;

static void server_bench_cb(int layer, int is_prefill, double elapsed_ms, long minflt, long majflt, void *ud) {
    (void)ud;
    if (!g_sbench_active) return;
    size_t wsize = 0;
    if (layer >= 0 && layer < 128) wsize = g_sbench.layer_weight_sizes[layer];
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
            is_prefill ? "Prefill" : "Gen", layer, g_sbench.n_active_layers, elapsed_ms, bw_str);
    if (minflt > 0 || majflt > 0)
        fprintf(stderr, " [pf=%lu+%lu]", (unsigned long)minflt, (unsigned long)majflt);
    fprintf(stderr, "\n");
    fflush(stderr);
}

/* GPU path selection: 0=model_forward (CPU-hybrid), 1=model_forward_gpu (full GPU).
 * Defaults to 0 for server (unchanged behavior), 1 for CLI. */
#ifndef PICOLM_SERVER_DEFAULT_GPU_PATH
#define PICOLM_SERVER_DEFAULT_GPU_PATH 1
#endif

#ifndef PICO_SERVER_BACKLOG
#define PICO_SERVER_BACKLOG 8
#endif

/* ---- HTTP Helpers ---- */

/* Check if the client is still connected.
 * Returns 1 if alive, 0 if the client has disconnected.
 * Uses a non-blocking poll + peek to avoid blocking. */
static int client_alive(SOCKET sock) {
#ifdef _WIN32
    /* On Windows, use select() to check readability */
    fd_set rfds;
    struct timeval tv = {0, 0};
    FD_ZERO(&rfds);
    FD_SET(sock, &rfds);
    if (select((int)sock + 1, &rfds, NULL, NULL, &tv) > 0) {
        /* Socket is readable - check if it's EOF or just data */
        char buf[1];
        int n = recv(sock, buf, 1, MSG_PEEK);
        if (n <= 0) return 0; /* EOF or error */
    }
    return 1;
#else
    struct pollfd pfd;
    pfd.fd = (int)sock;
    pfd.events = POLLIN;
    pfd.revents = 0;
    if (poll(&pfd, 1, 0) > 0 && (pfd.revents & (POLLIN | POLLHUP | POLLERR))) {
        /* Socket is readable - check if it's EOF */
        char buf[1];
        ssize_t n = recv(sock, buf, 1, MSG_PEEK);
        if (n <= 0) return 0; /* EOF or error */
    }
    return 1;
#endif
}

/* ---- Stop word matcher ----
 *
 * Consolidates stop-word parsing, matching, and streaming output gating
 * into one type. Replaces the previously duplicated logic across 4
 * generation call sites (streaming/non-streaming x OpenAI/llama).
 *
 * Streaming mode withholds partial matches: if the generated text ends
 * with a prefix of a stop word (e.g. "the st" when stop is "the stop"),
 * the ambiguous tail is not sent until more text disambiguates it.
 * Non-streaming mode skips withholding: partial matches pass through,
 * and the final text is truncated on full stop.
 *
 * Usage (streaming, per token):
 *     stop_action_t action;
 *     const char *send = stop_matcher_feed(&sm, piece, 1, &action);
 *     // send: piece, or withheld+piece, or "" on withhold/stop
 *     if (action == STOP_FULL) { sm.text is truncated, sm.match_idx set }
 *
 * Usage (non-streaming, per token):
 *     stop_action_t action;
 *     stop_matcher_feed(&sm, piece, 0, &action);
 *     if (action == STOP_FULL) { sm.text is truncated }
 *     // final output: sm.text
 */

#define STOP_MAX_WORDS 256

typedef enum {
    STOP_NONE = 0,     /* no match: send the piece */
    STOP_PARTIAL,      /* partial match: withhold (streaming only) */
    STOP_FULL,         /* full stop: truncate text, stop generation */
} stop_action_t;

typedef struct {
    /* word list (owned) */
    char *words[STOP_MAX_WORDS];
    int   n_words;
    int   max_word_len;
    /* accumulated text for matching and output */
    char *text;
    int   text_len;
    int   text_cap;
    /* streaming: withheld output pending flush */
    char *pending;         /* content withheld from client */
    int   pending_len;
    int   pending_cap;
    /* assembled send buffer (pending + piece on flush) */
    char *send_buf;
    int   send_cap;
    /* match state */
    int   match_idx;       /* stop word index on STOP_FULL, -1 otherwise */
    int   match_pos;       /* position in text where stop word starts */
} stop_matcher_t;

/* Parse the "stop" field from a cJSON request object.
 * Accepts array ["stop1","stop2"] or single string "stop". */
static void stop_matcher_init(stop_matcher_t *sm, cJSON *stop_item) {
    memset(sm, 0, sizeof(*sm));
    sm->match_idx = -1;
    if (stop_item && cJSON_IsArray(stop_item)) {
        int n = cJSON_GetArraySize(stop_item);
        if (n > STOP_MAX_WORDS) n = STOP_MAX_WORDS;
        for (int i = 0; i < n; i++) {
            cJSON *sw = cJSON_GetArrayItem(stop_item, i);
            if (cJSON_IsString(sw)) {
                const char *s = cJSON_GetStringValue(sw);
                if (s && strlen(s) > 0) {
                    sm->words[sm->n_words++] = strdup(s);
                }
            }
        }
    } else if (stop_item && cJSON_IsString(stop_item)) {
        const char *s = cJSON_GetStringValue(stop_item);
        if (s && strlen(s) > 0) {
            sm->words[sm->n_words++] = strdup(s);
        }
    }
    for (int i = 0; i < sm->n_words; i++) {
        int l = (int)strlen(sm->words[i]);
        if (l > sm->max_word_len) sm->max_word_len = l;
    }
}

/* Reset per-generation state (text, pending, match) while keeping the word
 * list. Call before starting a new generation loop. */
static void stop_matcher_reset(stop_matcher_t *sm) {
    sm->text_len = 0;
    if (sm->text) sm->text[0] = '\0';
    if (sm->pending) sm->pending[0] = '\0';
    if (sm->send_buf) sm->send_buf[0] = '\0';
    sm->pending_len = 0;
    sm->match_idx = -1;
    sm->match_pos = -1;
}

/* Ensure sm->text is valid (non-NULL, NUL-terminated). Call before using
 * sm->text as an output string if no tokens have been fed yet. */
static const char *stop_matcher_text(const stop_matcher_t *sm) {
    return sm->text ? sm->text : "";
}

static void stop_matcher_free(stop_matcher_t *sm) {
    for (int i = 0; i < sm->n_words; i++) free(sm->words[i]);
    free(sm->text);
    free(sm->pending);
    free(sm->send_buf);
    memset(sm, 0, sizeof(*sm));
}

/* Does the end of 'text' match a prefix of 'stop'?
 * Returns the position where the partial match begins, or -1.
 * Checks decreasing prefix lengths so the longest match wins. */
static int stop_partial_match(const char *text, int text_len, const char *stop) {
    int stop_len = (int)strlen(stop);
    if (text_len == 0 || stop_len == 0) return -1;
    int max_len = text_len < stop_len ? text_len : stop_len;
    char last_char = text[text_len - 1];
    for (int len = max_len; len > 0; len--) {
        if (stop[len - 1] == last_char) {
            if (strncmp(text + text_len - len, stop, (size_t)len) == 0) {
                return text_len - len;
            }
        }
    }
    return -1;
}

/* Ensure the text buffer can hold text_len + addition + 1 bytes. */
static void stop_matcher_reserve(stop_matcher_t *sm, int addition) {
    int needed = sm->text_len + addition + 1;
    if (needed > sm->text_cap) {
        sm->text_cap = needed * 2;
        sm->text = (char *)realloc(sm->text, (size_t)sm->text_cap);
    }
}

/* Ensure a buffer can hold len + addition + 1 bytes. */
static char *stop_buf_reserve(char *buf, int *cap, int len, int addition) {
    int needed = len + addition + 1;
    if (needed > *cap) {
        *cap = needed * 2;
        buf = (char *)realloc(buf, (size_t)*cap);
    }
    return buf;
}

/* Append piece to the internal text buffer. */
static void stop_matcher_append(stop_matcher_t *sm, const char *piece) {
    int p_len = piece ? (int)strlen(piece) : 0;
    stop_matcher_reserve(sm, p_len);
    if (piece) memcpy(sm->text + sm->text_len, piece, (size_t)(p_len + 1));
    sm->text_len += p_len;
}

/* Feed one piece of generated text.
 * Appends the piece to the internal text buffer, checks for stop word
 * matches, and returns the text that should be sent to the client.
 *
 * Returns a pointer valid until the next call to stop_matcher_feed().
 * For streaming (streaming != 0):
 *   STOP_NONE:    the piece (or previously withheld content + piece)
 *   STOP_PARTIAL: "" (content withheld; will be sent on a later flush)
 *   STOP_FULL:    "" (withheld content is discarded)
 * For non-streaming (streaming == 0):
 *   The return value is not meaningful; use sm->text for the final output.
 *   Partial matches pass through without withholding.
 *
 * On STOP_FULL, sm->text is truncated at the stop word position and
 * sm->match_idx / sm->match_pos are set. On other actions they are reset.
 */
static const char *stop_matcher_feed(stop_matcher_t *sm, const char *piece,
                                     int streaming, stop_action_t *action) {
    if (!piece) piece = "";
    *action = STOP_NONE;

    /* Append the piece to the accumulated text. */
    stop_matcher_append(sm, piece);

    if (sm->n_words <= 0 || sm->text_len == 0) {
        return piece;
    }

    /* Phase 1: full stop word match in the recent text region.
     * Search from the earliest position where the newly appended piece
     * could complete a stop word, clamped to 0. Across all stop words the
     * EARLIEST match position wins (not the first word in list order). */
    int piece_len0 = (int)strlen(piece);
    int search_from = sm->text_len - piece_len0 - sm->max_word_len;
    if (search_from < 0) search_from = 0;
    int best_idx = -1, best_pos = -1;
    for (int i = 0; i < sm->n_words; i++) {
        const char *sw = sm->words[i];
        int sw_len = (int)strlen(sw);
        for (int pos = search_from; pos <= sm->text_len - sw_len; pos++) {
            if (best_pos >= 0 && pos >= best_pos) break;
            if (strncmp(sm->text + pos, sw, (size_t)sw_len) == 0) {
                best_idx = i; best_pos = pos;
                break;
            }
        }
    }
    if (best_idx >= 0) {
        sm->match_idx = best_idx;
        sm->match_pos = best_pos;
        *action = STOP_FULL;
        /* Everything in [first_unsent, match_pos) precedes the stop word
         * and has not been sent yet: emit it with this final chunk.
         * Unsent text = withheld pending (a suffix of the pre-piece text)
         * plus the current piece. Both were already appended to sm->text,
         * so the unsent region is simply the tail of text starting at
         * text_len_before - pending_len. (The old code only salvaged
         * pending and dropped the current piece's text before the stop
         * word, e.g. piece "abcEND" lost "abc".) */
        int text_len_before = sm->text_len - piece_len0;
        int first_unsent = text_len_before - sm->pending_len;
        if (first_unsent < 0) first_unsent = 0;
        int keep = best_pos - first_unsent;
        const char *salvage = "";
        if (keep > 0) {
            sm->send_buf = stop_buf_reserve(sm->send_buf, &sm->send_cap, keep, 0);
            memcpy(sm->send_buf, sm->text + first_unsent, (size_t)keep);
            sm->send_buf[keep] = '\0';
            salvage = sm->send_buf;
        }
        /* Truncate the text at the stop word position. */
        sm->text[best_pos] = '\0';
        sm->text_len = best_pos;
        if (sm->pending) sm->pending[0] = '\0';
        sm->pending_len = 0;
        return salvage;
    }

    /* Phase 2: partial match -- does the text end with a prefix of any stop
     * word? If so, the ambiguous tail must not be sent to the client yet.
     * Find the longest partial match across all stop words. */
    int best_partial = -1;
    for (int i = 0; i < sm->n_words; i++) {
        int pos = stop_partial_match(sm->text, sm->text_len, sm->words[i]);
        if (pos >= 0 && (best_partial < 0 || pos > best_partial))
            best_partial = pos;
    }

    if (best_partial >= 0) {
        if (!streaming) {
            /* Non-streaming: no withholding, just pass through. */
            return piece;
        }
        /* Streaming: withhold the entire piece. Previously-sent content
         * cannot be unsent, so we can only hold back what hasn't been
         * sent yet. If a previous piece was also withheld, accumulate. */
        int p_len = (int)strlen(piece);
        sm->pending = stop_buf_reserve(sm->pending, &sm->pending_cap, sm->pending_len, p_len);
        memcpy(sm->pending + sm->pending_len, piece, (size_t)(p_len + 1));
        sm->pending_len += p_len;
        *action = STOP_PARTIAL;
        return "";
    }

    /* No match at all. */
    sm->match_idx = -1;
    sm->match_pos = -1;

    /* If there is withheld content, flush it together with the piece. */
    if (sm->pending_len > 0) {
        int p_len = sm->pending_len;
        int piece_len = (int)strlen(piece);
        sm->send_buf = stop_buf_reserve(sm->send_buf, &sm->send_cap, p_len + piece_len, 0);
        memcpy(sm->send_buf, sm->pending, (size_t)p_len);
        memcpy(sm->send_buf + p_len, piece, (size_t)(piece_len + 1));
        sm->send_buf[p_len + piece_len] = '\0';
        sm->pending[0] = '\0';
        sm->pending_len = 0;
        return sm->send_buf;
    }

    return piece;
}

/* Take any content still withheld (generation ended by EOS / length limit /
 * without a full stop match). Returns "" if nothing is pending. The returned
 * pointer is valid until the next feed/flush. Streaming callers MUST send this
 * after the loop, otherwise a trailing partial-match tail is silently lost. */
static const char *stop_matcher_flush(stop_matcher_t *sm) {
    if (sm->pending_len <= 0) return "";
    sm->send_buf = stop_buf_reserve(sm->send_buf, &sm->send_cap, sm->pending_len, 0);
    memcpy(sm->send_buf, sm->pending, (size_t)sm->pending_len);
    sm->send_buf[sm->pending_len] = '\0';
    sm->pending[0] = '\0';
    sm->pending_len = 0;
    return sm->send_buf;
}

/* True if no full stop match has been recorded (so withheld text may need flushing). */
static int stop_action_not_full(const stop_matcher_t *sm) { return sm->match_idx < 0; }

/* Accessor for the matched stop word (valid after STOP_FULL). */
static const char *stop_matcher_word(const stop_matcher_t *sm) {
    if (sm->match_idx >= 0 && sm->match_idx < sm->n_words)
        return sm->words[sm->match_idx];
    return NULL;
}

/* GPU decode path selector for server. */
/* Debug: dump top-5 logits per decode token. Use PICOLM_LOGITS_DUMP env var. */
static void dump_top_logits(const char *label, const float *logits, int vocab_size, int pos, int top_n) {
    int top_tok[10]; float top_val[10];
    for (int t = 0; t < top_n; t++) { top_tok[t] = -1; top_val[t] = -1e30f; }
    for (int v = 0; v < vocab_size; v++) {
        float val = logits[v];
        if (val <= top_val[top_n-1]) continue; /* not in top-n */
        /* Shift down to make room */
        int insert_pos = top_n - 1;
        while (insert_pos > 0 && val > top_val[insert_pos-1]) {
            top_val[insert_pos] = top_val[insert_pos-1];
            top_tok[insert_pos] = top_tok[insert_pos-1];
            insert_pos--;
        }
        top_val[insert_pos] = val;
        top_tok[insert_pos] = v;
    }
    fprintf(stderr, "[%s pos=%d] ", label, pos);
    for (int t = 0; t < top_n; t++) fprintf(stderr, "%d(%+.4f) ", top_tok[t], top_val[t]);
    fprintf(stderr, "\n");
    fflush(stderr);
}

/* Debug: PICOLM_SERVER_DUMP_LOGITS=/path appends every forward's logits, in the
 * "pos=N vocab=V / idx value" format tools/ngl_check.py reads. This is how
 * cross-request cache coherence (prefix reuse over decode-written rows) is
 * checked numerically instead of by comparing sampled tokens. */
static float *server_dump_logits(model_t *model, float *logits, int pos) {
    static FILE *fp = NULL; static int tried = 0;
    if (!logits) return logits;
    if (!tried) { tried = 1; const char *p = getenv("PICOLM_SERVER_DUMP_LOGITS"); if (p) fp = fopen(p, "a"); }
    if (!fp) return logits;
    int v = model->config.vocab_size;
    fprintf(fp, "pos=%d vocab=%d\n", pos, v);
    for (int i = 0; i < v; i++) fprintf(fp, "%d %.6f\n", i, logits[i]);
    fflush(fp);
    return logits;
}

static float *server_model_forward(model_t *model, int token, int pos) {
    static int gpu_path = -1;
    if (gpu_path < 0) {
        const char *gp = getenv("PICOLM_GPU_PATH");
        gpu_path = gp ? atoi(gp) : PICOLM_SERVER_DEFAULT_GPU_PATH;
        if (gpu_path != 0 && gpu_path != 1) {
            fprintf(stderr, "WARNING: PICOLM_GPU_PATH=%d invalid, using %d\n",
                    gpu_path, PICOLM_SERVER_DEFAULT_GPU_PATH);
            gpu_path = PICOLM_SERVER_DEFAULT_GPU_PATH;
        }
    }
#ifdef PICOLM_GPU
    if (gpu_path == 1 && model->gpu.kv_active) {
        float *logits = model_forward_gpu(model, token, pos);
        if (logits) return server_dump_logits(model, logits, pos);
    }
#endif
    return server_dump_logits(model, model_forward(model, token, pos), pos);
}

/* Send data with HTTP chunked transfer encoding framing.
 * Each call sends: chunk_length_hex\r\n data chunk\r\n
 * Returns 0 on success, -1 if the client has disconnected. */
static int send_chunked(SOCKET sock, const char *data, size_t len) {
    /* Send HTTP chunked encoding frame: hex-length + CRLF + data + CRLF */
    char hdr[32];
    int n = snprintf(hdr, sizeof(hdr), "%zx\r\n", (size_t)len);
    if (send(sock, hdr, (size_t)n, 0) < 0) return -1;
    if (len > 0) {
        if (send(sock, data, len, 0) < 0) return -1;
        if (send(sock, "\r\n", 2, 0) < 0) return -1;
    } else {
        /* Zero-length chunk: signals end of stream */
        if (send(sock, "\r\n", 2, 0) < 0) return -1;
    }
    return 0;
}

static void http_send(SOCKET sock, int status, const char *content_type, const char *body) {
    const char *status_text = "OK";
    switch (status) {
        case 200: status_text = "OK"; break;
        case 201: status_text = "Created"; break;
        case 400: status_text = "Bad Request"; break;
        case 404: status_text = "Not Found"; break;
        case 500: status_text = "Internal Server Error"; break;
    }

    char header[512];
    int n = snprintf(header, sizeof(header),
        "HTTP/1.1 %d %s\r\n"
        "Content-Type: %s\r\n"
        "Content-Length: %zu\r\n"
        "Connection: close\r\n"
        "Access-Control-Allow-Origin: *\r\n"
        "\r\n",
        status, status_text, content_type, strlen(body));

    send(sock, header, n, 0);
    if (body) send(sock, body, strlen(body), 0);
}

/* Send SSE data chunk. Returns 0 on success, -1 if client disconnected. */
static int sse_send(SOCKET sock, const char *data, const char *event) {
    /* Build SSE message: "data: {json}\r\n\r\n" and send as one chunk */
    /* data may contain newlines; each gets "data: " prefix */
    int total_len = 0;
    if (event) {
        total_len += (int)(7 + strlen(event) + 2); /* "event: {ev}\r\n" */
    }
    /* Count data lines */
    const char *p = data;
    while (*p) {
        const char *nl = strchr(p, '\n');
        total_len += 6; /* "data: " */
        if (nl) {
            total_len += (int)(nl - p) + 2; /* line + "\r\n" */
            p = nl + 1;
        } else {
            total_len += (int)strlen(p) + 2; /* line + "\r\n" */
            break;
        }
    }
    total_len += 2; /* final "\r\n" */
    total_len++;     /* extra safety byte to prevent snprintf truncation */

    char *buf = (char *)calloc((size_t)total_len + 1, 1);
    int off = 0;
    if (event) {
        off += snprintf(buf + off, (size_t)(total_len - off), "event: %s\r\n", event);
    }
    p = data;
    while (*p) {
        const char *nl = strchr(p, '\n');
        if (nl) {
            off += snprintf(buf + off, (size_t)(total_len - off), "data: %.*s\r\n", (int)(nl - p), p);
            p = nl + 1;
        } else {
            off += snprintf(buf + off, (size_t)(total_len - off), "data: %s\r\n", p);
            break;
        }
    }
    off += snprintf(buf + off, (size_t)(total_len - off), "\r\n");
    int rc = send_chunked(sock, buf, (size_t)off);
    free(buf);
    return rc;
}

/* SSM state checkpoint (for Qwen3.5/3.6 models) */
typedef struct picolm_checkpoint {
    int n_tokens;             /* total tokens processed at checkpoint time */
    uint8_t *data;            /* heap-allocated SSM state snapshot */
    struct picolm_checkpoint *next; /* linked list, ordered by n_tokens ascending */
    int is_protected;         /* 1: exempt from eviction (tail checkpoint) */
} picolm_checkpoint_t;

/* Shared completion parameters (parsed from either OpenAI or llama.cpp JSON) */
typedef struct {
    const char *prompt;
    int *ptokens;            /* encoded prompt tokens */
    int n_prompt;
    int max_tokens;
    sampling_params_t sparams;   /* the same struct the sampler consumes */
    int seed;
    int do_stream;
    int ignore_eos;
    int return_tokens;       /* llama.cpp: return token IDs in stream */
    char *model_name;
    int is_chat;             /* OpenAI chat mode */
    int llama_mode;          /* llama.cpp response format */
    char *chat_prompt;       /* freed by caller */
} completion_params_t;

/* Forward declaration of global server state */
static struct _server_state {
    SOCKET listen_sock;
    int port;
    char host[256];
    const char *model_path;
    int running;
    char *recv_buf;               /* heap-allocated, grown on demand */
    int recv_buf_cap;             /* allocated size of recv_buf */
    char recv_path[2048];         /* last request path, for query param parsing */
    SOCKET sock_in_buf;

    /* Persistent model state (loaded once, reused across requests) */
    int model_loaded;
    model_t model;
    tokenizer_t tokenizer;
    int use_qwen_tok;
    qwen_enc_t qwen_enc;
    int kv_pos;                /* current KV cache position for prompt caching */
    int *last_prompt_tokens;   /* cached prompt tokens for reuse */
    int last_prompt_len;       /* number of cached prompt tokens */
    int max_last_prompt;       /* allocated size of last_prompt_tokens */

    /* Slot state (PicoLM supports exactly 1 slot) */
    int is_processing;         /* 1 if currently handling a request */
    int slot_n_decoded;        /* total tokens decoded in current request */
    int slot_n_remain;         /* remaining tokens to generate (-1 = unlimited) */
    int slot_has_next_token;   /* 1 if there is a next token pending */
    int slot_has_new_line;     /* 1 if next token starts a new line */

    /* Slot save/restore path (--slot-save-path) */
    char slot_save_path[512];

    /* SSM checkpoint management */
    picolm_checkpoint_t *checkpoints;     /* linked list head (sorted by n_tokens) */
    int max_checkpoints;                  /* --checkpoint-max (default: 0=disabled) */
    int checkpoint_interval;              /* --checkpoint-every-nt (default: 256) */
    int checkpoint_interval_gen;          /* --checkpoint-every-nt-gen (default: 0=off) */
    int checkpoint_tail_offset;           /* --checkpoint-tail-offset (default: 1) */
    int checkpoint_rolling_interval;      /* --checkpoint-rolling-interval (default: 10000 ms) */
    size_t checkpoint_snapshot_size;      /* cached snapshot size from model */
    uint8_t *checkpoint_scratch;          /* pre-allocated buffer for save/restore */
    /* Rolling checkpoint: independent of the linked list, updated in-place
     * every checkpoint_rolling_interval ms during decode.  Saved to file
     * alongside others on explicit save, but not counted against max_checkpoints. */
    uint8_t *rolling_checkpoint_data;     /* pre-allocated rolling snapshot buffer */
    int rolling_checkpoint_n_tokens;      /* current position of rolling checkpoint */
    double rolling_checkpoint_last_ms;    /* wall-clock ms of last rolling update */
    int rolling_checkpoint_active;        /* 1 = updates enabled (set at decode start) */
    int rolling_checkpoint_valid;         /* 1 = buffer holds a real snapshot at rolling_checkpoint_n_tokens */

    /* Global grammar (from --grammar / --grammar-root). Parsed once at init,
     * the raw string is reused per-request so each request gets its own
     * gbnf_t with fresh stacks. */
    char *grammar_str;                    /* grammar file contents, owned by us */
    char *grammar_root;                   /* root rule name, owned by us */

#ifdef PICOLM_VIZ
    int viz_initialized;                  /* 1 if viz_init succeeded */
#endif
} srv;

/* Parse HTTP request line: "METHOD /path HTTP/1.1" */
/* Ensure recv_buf has at least 'need' bytes allocated. Returns 0 on success. */
static int recv_buf_ensure(int need) {
    if (srv.recv_buf && need <= srv.recv_buf_cap) return 0;
    int newcap = srv.recv_buf_cap ? srv.recv_buf_cap : 65536;
    while (newcap < need) newcap *= 2;
    char *nb = (char *)realloc(srv.recv_buf, newcap);
    if (!nb) return -1;
    srv.recv_buf = nb;
    srv.recv_buf_cap = newcap;
    return 0;
}

static int http_parse_request(char *method, int mlen, char *path, int plen) {
    method[0] = path[0] = '\0';
    if (recv_buf_ensure(65536) != 0) return -1;
    /* Read until \r\n\r\n (end of headers), growing buffer as needed */
    int have = 0;
    char *buf = srv.recv_buf;
    int len = srv.recv_buf_cap;
    while (1) {
        /* Check if headers are complete in what we have so far */
        buf[have] = '\0';
        if (have >= 4 && strstr(buf, "\r\n\r\n")) break;
        if (recv_buf_ensure(have + 2) != 0) return -1;
        buf = srv.recv_buf;
        len = srv.recv_buf_cap;
        if (have >= len - 1) return -1; /* buffer full without complete headers */
        int n = (int)recv(srv.sock_in_buf, buf + have, len - have - 1, 0);
        if (n <= 0) return -1;
        have += n;
    }
    buf[have] = '\0';
    /* Extract method and path */
    char *sp1 = strchr(buf, ' ');
    if (!sp1) return -1;
    int mlen_actual = (int)(sp1 - buf);
    if (mlen_actual >= mlen) mlen_actual = mlen - 1;
    memcpy(method, buf, mlen_actual);
    method[mlen_actual] = '\0';

    char *sp2 = strchr(sp1 + 1, ' ');
    if (!sp2) return -1;
    int plen_actual = (int)(sp2 - sp1 - 1);
    if (plen_actual >= plen) plen_actual = plen - 1;
    memcpy(path, sp1 + 1, plen_actual);
    path[plen_actual] = '\0';

    return have;
}

#define PICOLM_HTTP_MAX_BODY_LEN (64 * 1024 * 1024)

/* Parse Content-Length strictly within the header block [buf, hdr_end).
 * Header names are case-insensitive (RFC 9110), so "content-length:" from
 * fetch/undici and other lowercase clients must match. The request line is
 * skipped, and only header lines are scanned, so a body containing the
 * literal text "Content-Length:" cannot spoof the length.
 * Returns: 1 if found and valid (*out_len in [0, PICOLM_HTTP_MAX_BODY_LEN]),
 *          0 if absent (*out_len = -1),
 *         -1 if malformed, negative, oversized, or conflicting duplicates. */
static int parse_content_length(const char *buf, const char *hdr_end, int *out_len) {
    if (out_len) *out_len = -1;
    if (!buf || !hdr_end || hdr_end <= buf) return 0;

    /* Skip request line ("METHOD /path HTTP/1.1\r\n"). */
    const char *p = buf;
    while (p + 1 < hdr_end && !(p[0] == '\r' && p[1] == '\n')) p++;
    if (p + 2 > hdr_end) return 0;
    p += 2;

    int found = 0;
    int parsed_val = -1;

    while (p < hdr_end) {
        const char *line_end = p;
        while (line_end + 1 < hdr_end && !(line_end[0] == '\r' && line_end[1] == '\n'))
            line_end++;
        /* Last header line runs up to hdr_end (which points at "\r\n\r\n"). */
        if (line_end + 1 >= hdr_end) line_end = hdr_end;

        if (line_end - p >= 15) {
            const char *h = p;
            int ci = 1;
            for (int i = 0; i < 15; i++) {
                char a = h[i], b = "content-length:"[i];
                if (a >= 'A' && a <= 'Z') a = (char)(a - 'A' + 'a');
                if (b >= 'A' && b <= 'Z') b = (char)(b - 'A' + 'a');
                if (a != b) { ci = 0; break; }
            }
            if (ci) {
                const char *v = p + 15;
                while (v < line_end && (*v == ' ' || *v == '\t')) v++;
                if (v >= line_end || *v < '0' || *v > '9') return -1;
                long long acc = 0;
                while (v < line_end && *v >= '0' && *v <= '9') {
                    acc = acc * 10 + (*v - '0');
                    if (acc > PICOLM_HTTP_MAX_BODY_LEN) return -1;
                    v++;
                }
                while (v < line_end && (*v == ' ' || *v == '\t')) v++;
                if (v != line_end) return -1;
                if (found && parsed_val != (int)acc) return -1;
                found = 1;
                parsed_val = (int)acc;
            }
        }

        if (line_end >= hdr_end) break;
        p = line_end + 2;
    }

    if (found) {
        if (out_len) *out_len = parsed_val;
        return 1;
    }
    return 0;
}

/* Read the full request body after headers. The body starts right after \r\n\r\n
 * in srv.recv_buf. Grows the buffer as needed. Returns the body length,
 * -1 on I/O or OOM error, -2 on malformed/oversized Content-Length. */
static int http_read_body(int header_len) {
    char *buf = srv.recv_buf;
    if (!buf) return -1;

    /* Find end of headers (\r\n\r\n) */
    char *hdr_end = strstr(buf, "\r\n\r\n");
    if (!hdr_end) return 0;
    int body_off = (int)(hdr_end - buf) + 4; /* offset where body starts */
    int have = header_len - body_off;         /* body bytes already in buffer */

    int content_length = -1;
    if (parse_content_length(buf, hdr_end, &content_length) < 0) return -2;

    if (content_length > 0) {
        if (have >= content_length) {
            /* Body fully in buffer already - common case (curl, small POSTs) */
            return content_length;
        }
        /* Grow buffer to fit headers + full body + NUL terminator */
        if (recv_buf_ensure(body_off + content_length + 1) != 0) return -1;
        buf = srv.recv_buf;
        int remaining = content_length - have;
        while (remaining > 0) {
            int n = (int)recv(srv.sock_in_buf, buf + body_off + have, remaining, 0);
#ifndef _WIN32
            if (n < 0 && errno == EINTR) continue;
#endif
            if (n <= 0) return -1;
            have += n;
            remaining -= n;
        }
        buf[body_off + have] = '\0';
        return have;
    }
    /* No Content-Length: whatever is already in buffer */
    return have;
}

/* ---- Global server state ---- */

/* ---- SSM Checkpoint Management ---- */

/* Count checkpoints in linked list */
static int checkpoint_count(void) {
    int n = 0;
    for (picolm_checkpoint_t *cp = srv.checkpoints; cp; cp = cp->next) n++;
    return n;
}

/* Check if a checkpoint at position n_tokens already exists */
static int checkpoint_exists(int n_tokens) {
    for (picolm_checkpoint_t *cp = srv.checkpoints; cp; cp = cp->next) {
        if (cp->n_tokens == n_tokens) return 1;
    }
    return 0;
}

/* Print current checkpoint list to stderr */
static void checkpoint_print_list(const char *label) {
    /* Commented out: too verbose for production use */
    /*
    fprintf(stderr, "  [ssm checkpoint] %s checkpoints: ", label);
    int idx = 0;
    for (picolm_checkpoint_t *cp = srv.checkpoints; cp; cp = cp->next) {
        if (idx > 0) fprintf(stderr, ", ");
        fprintf(stderr, "%d", cp->n_tokens);
        idx++;
    }
    fprintf(stderr, "\n");
    */
    (void)label;
}

/* Variance-based eviction: remove the checkpoint whose removal produces
 * the lowest variance of gaps between remaining checkpoints.
 * Prints detailed information about each candidate and the removal.
 * Protected checkpoints (is_protected=1) are never evicted. */
/* Returns 1 if a checkpoint was removed, 0 if it declined. Callers must
 * treat 0 as "no progress possible" rather than retrying -- see the bounded
 * eviction loop in checkpoint_save(). */
static int checkpoint_evict_one(void) {
    int n = checkpoint_count();
    if (n <= 2) {
        fprintf(stderr, "  [ssm checkpoint] eviction declined: only %d checkpoint(s), need 3+\n", n);
        return 0;
    }

    /* Collect checkpoint positions and protection flags */
    int *tokens = alloca((size_t)n * sizeof(int));
    int *protected = alloca((size_t)n * sizeof(int));
    int i = 0;
    for (picolm_checkpoint_t *cp = srv.checkpoints; cp; cp = cp->next) {
        tokens[i] = cp->n_tokens;
        protected[i] = cp->is_protected;
        i++;
    }

    /* Log current state - commented out: too verbose */
    /*
    fprintf(stderr, "  [ssm checkpoint] at capacity (%d/%d), evaluating eviction candidates:\n",
            n, srv.max_checkpoints);
    fprintf(stderr, "  [ssm checkpoint]   positions: ");
    for (int k = 0; k < n; k++) {
        if (k > 0) fprintf(stderr, ", ");
        fprintf(stderr, "%d", tokens[k]);
    }
    fprintf(stderr, "\n");
    */

    /* Never remove first (index 0) or last (index n-1), nor protected checkpoints */
    double best_var = 1e30;
    int best_idx = -1;

    for (int remove = 1; remove < n - 1; remove++) {
        if (protected[remove]) continue; /* skip protected */
        double sum_sq = 0;
        int gap_count = 0;
        for (int j = 0; j < n - 1; j++) {
            int gap;
            if (j == remove - 1) {
                gap = tokens[remove + 1] - tokens[remove - 1]; /* merged gap */
            } else if (j == remove) {
                continue; /* skip - merged into previous */
            } else {
                gap = tokens[j + 1] - tokens[j];
            }
            sum_sq += (double)gap * gap;
            gap_count++;
        }
        double mean = (double)(tokens[n - 1] - tokens[0]) / gap_count;
        double var = sum_sq / gap_count - mean * mean;
        /* Commented out: candidate-level detail too verbose */
        /*
        fprintf(stderr, "  [ssm checkpoint]   candidate idx=%d (n_tokens=%d): variance=%.1f\n",
                remove, tokens[remove], var);
        */
        if (var < best_var) {
            best_var = var;
            best_idx = remove;
        }
    }

    if (best_idx < 0) {
        fprintf(stderr, "  [ssm checkpoint] eviction declined: n=%d, no evictable interior candidates (first=%d last=%d)\n",
                n, tokens[0], tokens[n - 1]);
        return 0;
    }

    fprintf(stderr, "  [ssm checkpoint] erasing checkpoint at index %d (n_tokens=%d), "
            "variance after removal = %.1f\n",
            best_idx, tokens[best_idx], best_var);

    /* Remove the checkpoint at best_idx */
    picolm_checkpoint_t *prev = NULL;
    picolm_checkpoint_t *cur = srv.checkpoints;
    for (int idx = 0; idx < best_idx; idx++) {
        prev = cur;
        cur = cur->next;
    }
    if (prev) prev->next = cur->next;
    else srv.checkpoints = cur->next;

    free(cur->data);
    free(cur);
    return 1;
}

/* Reconstruct KV row stride from kv_cache_type enum value */
/* Bytes of one GQA row (n_elements = n_kv_heads * head_dim) for a KV storage
 * type. MUST cover every type the server can save, because the result is used
 * to seek to the SSM/checkpoint section at the end of a slot file: get it
 * wrong and every checkpoint lookup lands somewhere else.
 *
 * The old version stopped at Q4_0 and fell through to "F32: 4 bytes/element"
 * for anything else. With -ctk tq4 -ctv tq4 that is 4096 bytes/row where the
 * writer used 576 (TQ4 stores 18 bytes per 32 values), so kv_end came out at
 * 13670173520 for a 4.7 GB file -- past EOF -- and the restore reported
 * "No SSM checkpoint section found at offset 13670173520 (magic=0x00064ADC)".
 * The comment above the seek even says kv_end "MUST be" right; it silently
 * was not.
 *
 * Keep in sync with kv_row_size_gqa() in model_core.c, kv_block_bytes() in
 * backend_gpu_dequant.cuh and fa3_block_bytes() in backend_gpu_attn_fa3.cuh.
 * The F32 case is now only reachable for an unknown type, and it is loud. */
static size_t kv_stride_from_type(int kv_type, int n_elements) {
    switch (kv_type) {
        case 0: return (size_t)n_elements * sizeof(uint16_t);                    /* F16    */
        case 1: return ((size_t)(n_elements / 32)) * 34;                         /* Q8_0   */
        case 2: return ((size_t)(n_elements / 32)) * 18;                         /* Q4_0   */
        case 3: return ((size_t)(n_elements / 32)) * 14;                         /* TQ3    */
        case 4: return ((size_t)(n_elements / 32)) * 18;                         /* TQ4    */
        default: break;
    }
    fprintf(stderr, "kv_stride_from_type: unknown kv_type %d, cannot compute the "
                    "row size -- slot checkpoint lookup will be wrong\n", kv_type);
    return (size_t)n_elements * sizeof(uint16_t);
}

/* Create a checkpoint at current SSM state position.
 * Auto-evicts old checkpoints if max_checkpoints exceeded. */
static void checkpoint_save(int n_tokens) {
    if (srv.max_checkpoints <= 0) return;
    if (srv.checkpoint_snapshot_size == 0) return;
    if (checkpoint_exists(n_tokens)) return; /* skip duplicates */

    /* Evict if at capacity.
     *
     * This loop MUST be bounded. checkpoint_evict_one() is allowed to decline
     * (fewer than 3 checkpoints, or every interior candidate protected -- the
     * tail is marked is_protected the moment prefill ends, and a restore +
     * re-prefill then finds the whole list protected). An unguarded
     * `while (count >= max)` then spins forever with no GPU work in flight:
     * the process is 100% CPU and 0% GPU, which is exactly the hang seen at
     * ~7.5-8k context with --checkpoint-max 16. Bound it by the initial count:
     * each successful eviction removes one, so that many attempts is enough,
     * and if we run out of candidates we drop the new checkpoint rather than
     * going over the limit. */
    {
        int evictable = checkpoint_count() - 1;   /* never spin on the same list forever */
        while (checkpoint_count() >= srv.max_checkpoints && evictable-- > 0) {
            int before = checkpoint_count();
            checkpoint_evict_one();
            if (checkpoint_count() >= before) break;   /* declined: stop, do not spin */
        }
    }

    /* Hard guard: if eviction couldn't make room, drop this checkpoint rather
     * than exceeding the limit. This can happen when every interior candidate
     * is protected, or when n<=2 and we're already at max. */
    if (checkpoint_count() >= srv.max_checkpoints) {
        fprintf(stderr, "  [ssm checkpoint] DROPPED: at capacity (%d/%d), eviction declined\n",
                checkpoint_count(), srv.max_checkpoints);
        return;
    }

    double t_create_start = get_time_ms();

    /* Allocate new checkpoint */
    picolm_checkpoint_t *cp = (picolm_checkpoint_t *)calloc(1, sizeof(*cp));
    if (!cp) return;
    cp->n_tokens = n_tokens;
    cp->data = (uint8_t *)malloc(srv.checkpoint_snapshot_size);
    if (!cp->data) { free(cp); return; }

    /* Save SSM state */
    size_t written = model_recurrent_state_save(&srv.model, cp->data, srv.checkpoint_snapshot_size);
    if (written == 0) {
        free(cp->data);
        free(cp);
        return;
    }

    /* Insert in sorted order by n_tokens */
    picolm_checkpoint_t *prev = NULL;
    picolm_checkpoint_t *cur = srv.checkpoints;
    while (cur && cur->n_tokens < n_tokens) {
        prev = cur;
        cur = cur->next;
    }
    if (prev) prev->next = cp;
    else srv.checkpoints = cp;
    cp->next = cur;

    /* Print creation info with timing */
    int n_now = checkpoint_count();
    float size_mb = (float)srv.checkpoint_snapshot_size / (1024.0f * 1024.0f);
    double creation_ms = get_time_ms() - t_create_start;
    fprintf(stderr, "  [ssm checkpoint] created checkpoint %d of %d (n_tokens=%d, size=%.3f MiB, %.1f ms)\n",
            n_now, srv.max_checkpoints, n_tokens, (double)size_mb, creation_ms);
    checkpoint_print_list("after creation");
}

/* Drop every checkpoint positioned strictly after 'pos' (the trailing part of
 * the list, which is sorted by n_tokens ascending).
 * Called right after rewinding to an earlier checkpoint: those snapshots
 * describe a state trajectory that no longer exists, and any new checkpoint
 * created while the context regrows past 'pos' supersedes them.
 * Returns the number of checkpoints freed. */
static int checkpoint_prune_after(int pos) {
    picolm_checkpoint_t *prev = NULL;
    picolm_checkpoint_t *cur = srv.checkpoints;
    while (cur && cur->n_tokens <= pos) {
        prev = cur;
        cur = cur->next;
    }
    if (!cur) return 0; /* nothing after 'pos' */

    if (prev) prev->next = NULL;
    else srv.checkpoints = NULL;

    int n_dropped = 0;
    while (cur) {
        picolm_checkpoint_t *next = cur->next;
        free(cur->data);
        free(cur);
        cur = next;
        n_dropped++;
    }

    fprintf(stderr, "  [ssm checkpoint] pruned %d stale checkpoint(s) after n_tokens=%d, %d remaining",
            n_dropped, pos, checkpoint_count());
    if (srv.checkpoints) {
        fprintf(stderr, " (");
        int idx = 0;
        for (picolm_checkpoint_t *cp = srv.checkpoints; cp; cp = cp->next) {
            if (idx++ > 0) fprintf(stderr, ", ");
            fprintf(stderr, "%d", cp->n_tokens);
        }
        fprintf(stderr, ")");
    }
    fprintf(stderr, "\n");
    return n_dropped;
}

/* Rolling checkpoint: update the in-place rolling snapshot during decode.
 * Called periodically (every checkpoint_rolling_interval ms) to keep a
 * recent checkpoint at hand, independent of the linked list and max_checkpoints.
 * The rolling checkpoint is NOT counted against max_checkpoints and is never
 * evicted during runtime. On save-to-file, it is written alongside others. */
static void checkpoint_rolling_update(int n_tokens) {
    if (!srv.rolling_checkpoint_active) return;
    if (srv.rolling_checkpoint_data == NULL) return;
    if (srv.checkpoint_snapshot_size == 0) return;

    double now = get_time_ms();
    if (now - srv.rolling_checkpoint_last_ms < (double)srv.checkpoint_rolling_interval) return;

    double t_create_start = get_time_ms();
    size_t written = model_recurrent_state_save(&srv.model, srv.rolling_checkpoint_data, srv.checkpoint_snapshot_size);
    if (written == 0) return;

    srv.rolling_checkpoint_n_tokens = n_tokens;
    srv.rolling_checkpoint_valid = 1;
    srv.rolling_checkpoint_last_ms = now;
    double creation_ms = get_time_ms() - t_create_start;
    fprintf(stderr, "  [ssm rolling checkpoint] updated (n_tokens=%d, %.1f ms)\n", n_tokens, creation_ms);
}

/* Clear protection flags on all checkpoints.
 * Protection is a per-request concept: the tail is protected during decode so
 * eviction doesn't discard it.  Between requests the flag must be cleared,
 * otherwise after many turns every interior slot becomes protected and eviction
 * can no longer make progress (the "no evictable interior candidates" dead end). */
static void checkpoint_clear_all_protection(void) {
    for (picolm_checkpoint_t *cp = srv.checkpoints; cp; cp = cp->next) {
        cp->is_protected = 0;
    }
}

/* Mark the latest checkpoint in the linked list as protected (tail checkpoint).
 * Called at the beginning of the decode phase to ensure the last prefill-tail
 * checkpoint is never evicted, even when decode checkpoints fill the list. */
static void checkpoint_protect_tail(void) {
    if (!srv.checkpoints) return;
    /* Find the checkpoint with the largest n_tokens (last in sorted list) */
    picolm_checkpoint_t *last = NULL;
    for (picolm_checkpoint_t *cp = srv.checkpoints; cp; cp = cp->next) {
        last = cp;
    }
    if (last) {
        last->is_protected = 1;
        fprintf(stderr, "  [ssm checkpoint] protected tail checkpoint at n_tokens=%d\n", last->n_tokens);
    }
}

/* Restore checkpoint at or before the given n_tokens.
 * Returns 0 on success (checkpoint restored), -1 if no suitable checkpoint found.
 * On success, *actual_n_tokens is set to the checkpoint's n_tokens.
 *
 * Position-wise "future" checkpoints (n_tokens > the restored one) are erased
 * immediately: they belong to a state trajectory that has just been abandoned,
 * and keeping them around until the context regrows past them would only waste
 * memory (and let checkpoint_save() evict a *live* checkpoint instead). */
static int checkpoint_restore(int n_tokens, int *actual_n_tokens) {
    /* Allow restore even when checkpoint-max=0, as long as checkpoints
     * were loaded from a slot save file. Saving is gated by max_checkpoints. */
    if (srv.checkpoint_snapshot_size == 0) return -1;
    if (!srv.checkpoints && !srv.rolling_checkpoint_valid) return -1;

    /* Find the latest checkpoint with n_tokens <= target.
     * Consider BOTH the linked list and the rolling checkpoint. */
    picolm_checkpoint_t *best = NULL;
    int from_rolling = 0;
    for (picolm_checkpoint_t *cp = srv.checkpoints; cp; cp = cp->next) {
        if (cp->n_tokens <= n_tokens) {
            best = cp;
        } else {
            break; /* list is sorted, no need to continue */
        }
    }
    /* Also consider the rolling checkpoint if it's more recent */
    if (srv.rolling_checkpoint_valid && srv.rolling_checkpoint_data) {
        if (srv.rolling_checkpoint_n_tokens <= n_tokens) {
            if (!best || srv.rolling_checkpoint_n_tokens > best->n_tokens) {
                best = NULL; /* sentinel: use rolling */
                from_rolling = 1;
            }
        }
    }

    if (!best && !from_rolling) return -1;

    /* Drop the now-useless checkpoints beyond the rewind point */
    int rewind_pos = from_rolling ? srv.rolling_checkpoint_n_tokens : best->n_tokens;
    checkpoint_prune_after(rewind_pos);

    /* Invalidate the rolling checkpoint if we're NOT restoring from it:
     * its data represents a position beyond the rewind point and is now stale.
     * The next decode loop will reactivate it from scratch. */
    if (!from_rolling && srv.rolling_checkpoint_n_tokens > rewind_pos) {
        srv.rolling_checkpoint_valid = 0;
    }

    /* Restore SSM state from checkpoint */
    size_t read;
    if (from_rolling) {
        read = model_recurrent_state_restore(&srv.model, srv.rolling_checkpoint_data, srv.checkpoint_snapshot_size);
    } else {
        read = model_recurrent_state_restore(&srv.model, best->data, srv.checkpoint_snapshot_size);
    }
    if (read == 0) return -1;

    *actual_n_tokens = rewind_pos;
    return 0;
}

/* Print checkpoint restore info (called from handle functions with context) */
static void checkpoint_restore_log(int target, int actual, int kv_match, int success) {
    float size_mb = (float)srv.checkpoint_snapshot_size / (1024.0f * 1024.0f);
    if (success) {
        fprintf(stderr, "  [ssm checkpoint] restored checkpoint (n_tokens=%d, size=%.3f MiB), kv_match=%d, reprocess from %d\n",
                actual, (double)size_mb, kv_match, actual);
    } else {
        fprintf(stderr, "  [ssm checkpoint] no checkpoint available for target=%d, resetting SSM state\n", target);
    }
}

/* When the prompt is fully cached, adjust start_pos so that at least one
 * token is re-evaluated. Prevents the n_prefill<=0 path from writing a
 * duplicate KV entry for the last prompt token at the wrong position.
 * Matches llama.cpp: if (n_past == task.n_tokens() && n_past > 0) n_past--;
 */
static void cache_adjust_stepback(model_t *model, int n_prompt, int *start_pos) {
    if (*start_pos < n_prompt || *start_pos <= 0) return;

    if (model_has_recurrent_state(model) && (srv.checkpoints || srv.rolling_checkpoint_valid)) {
        int target = n_prompt - 1;
        int actual = 0;
        if (checkpoint_restore(target, &actual) == 0) {
            *start_pos = actual;
            if (actual < srv.last_prompt_len) {
                srv.last_prompt_len = actual;
            }
            checkpoint_restore_log(target, actual, 0, 1);
        } else {
            *start_pos = 0;
            /* model_ssm_state_reset() is a silent no-op unless config.has_ssm,
             * which GLM-5 never sets; model_recurrent_state_reset() covers both
             * the Qwen SSM and the GLM-5 KDA families. Same for every reset below. */
            model_recurrent_state_reset(model);
#ifdef PICOLM_GPU
            if (model->gpu.kv_active) { model_ssm_state_reset_gpu(model); picolm_gpu_kv_cache_clear(model->gpu.device); }
#endif
            checkpoint_restore_log(target, 0, 0, 0);
        }
    } else {
        (*start_pos)--;
    }
}

/* Clear all checkpoints and free their memory */
static void checkpoint_clear(void) {
    int n = checkpoint_count();
    if (n == 0 && !srv.rolling_checkpoint_valid) return;
    /* Commented out: too verbose */
    /*
    fprintf(stderr, "  [ssm checkpoint] clearing %d checkpoints\n", n);
    checkpoint_print_list("before clear");
    */

    picolm_checkpoint_t *cp = srv.checkpoints;
    while (cp) {
        picolm_checkpoint_t *next = cp->next;
        free(cp->data);
        free(cp);
        cp = next;
    }
    srv.checkpoints = NULL;
    /* Invalidate the rolling checkpoint but KEEP its pre-allocated buffer.
     * It is allocated once in server init; freeing it here (as this used to)
     * left rolling_checkpoint_data == NULL for the rest of the process, so
     * every decode-start guard `if (srv.rolling_checkpoint_data && ...)`
     * failed and the rolling checkpoint was never created again. */
    srv.rolling_checkpoint_valid = 0;
    srv.rolling_checkpoint_last_ms = 0;
    srv.rolling_checkpoint_n_tokens = 0;
}

/* Checkpoint-aware prefill: processes tokens in chunks so that interval-based
 * and tail checkpoints can be created during SSM prefill.
 * For non-SSM models or when checkpointing is disabled, does a single batched call.
 *
 * Returns pointer to logits, or NULL on client disconnect.
 * Sets *out_n_processed to the number of tokens processed.
 *
 * sock: client socket (checked for disconnect in per-token paths)
 * model: model pointer
 * tokens: token array starting at start_pos
 * n_prefill: number of new tokens to process
 * start_pos: KV cache position of the first token in 'tokens'
 * out_n_processed: output: total tokens processed (including cached prefix)
 *
 * The 'client_check' parameter is 1 to check client_alive between tokens,
 * 0 to skip (e.g. non-streaming paths that don't need per-token checks).
 */

/* Unified prefill dispatch: GPU with CPU fallback, or CPU-only.
 * Wraps the PICOLM_GPU #ifdef so callers never have to deal with it.
 * This prevents double-call bugs from broken preprocessor nesting.
 *
 * PICOLM_PREFILL_CPU: force prefill to CPU, then sync SSM state + KV cache
 * to GPU so decode can still run on GPU. Used to isolate prefill vs decode bugs. */
static float *server_model_prefill(model_t *model, const int *tokens,
                                    int n_tokens, int start_pos,
                                    volatile int *interrupt) {
    /* Check if prefill-CPU override is active */
    int force_cpu_prefill = 0;
#ifdef PICOLM_GPU
    if (model->gpu.kv_active && getenv("PICOLM_PREFILL_CPU")) {
        force_cpu_prefill = 1;
    }
#endif

    if (force_cpu_prefill) {
#ifdef PICOLM_GPU
        /* Run prefill on CPU */
        float *r = model_forward_prefill(model, tokens, n_tokens, start_pos, interrupt);
        if (!r) return NULL;

        /* After CPU prefill, sync SSM state to GPU device buffers and
         * upload KV cache to GPU device cache, so GPU decode can proceed. */
        {
            gpu_weights_t *gw = &model->gpu;
            model_config_t *c = &model->config;
            run_state_t *s = &model->state;
            int gpu_dev = gw->device;

            /* TODO(GLM-5 GPU): untested. This block, the has_ssm test just below
             * and model_ssm_state_reset_gpu() only know the Qwen SSM layout. If
             * GLM-5 KDA/MLA state ever lives on the device it must be synced and
             * reset here too, otherwise the CPU-side fixes in this series do not
             * reach it. */
            /* 1. Sync SSM persistent state (conv + recurrence) from host -> device */
            if (c->has_ssm) {
                int conv_dim = 2 * c->ssm_d_state * c->ssm_n_group + c->ssm_d_inner;
                size_t ssm_st_bytes = (size_t)c->ssm_d_state *
                                      (size_t)c->ssm_d_state *
                                      (size_t)c->ssm_dt_rank * sizeof(float);
                size_t conv_st_bytes = (size_t)(c->ssm_d_conv - 1) *
                                       (size_t)conv_dim * sizeof(float);
                for (int l = 0; l < c->n_layers; l++) {
                    layer_weights_t *lw = &model->weights.layers[l];
                    if (lw->is_attn_layer) continue;
                    if (gw->ssm_state_dev[l] && s->ssm_state[l]) {
                        picolm_gpu_memcpy(gw->ssm_state_dev[l], s->ssm_state[l],
                                          ssm_st_bytes, 1, gpu_dev);
                    }
                    if (gw->ssm_conv_state_dev[l] && s->ssm_conv_state[l]) {
                        picolm_gpu_memcpy(gw->ssm_conv_state_dev[l],
                                          s->ssm_conv_state[l],
                                          conv_st_bytes, 1, gpu_dev);
                    }
                }
            }

            /* 2. Upload host KV cache -> device KV cache for attention layers.
             * Device KV cache always stores F16. Only upload when host KV
             * cache is also F16 (matching row_bytes). For quantized KV
             * caches the formats differ and cannot be memcpied directly. */
            if (s->kv_type_k == KV_CACHE_F16 && s->kv_type_v == KV_CACHE_F16) {
                int kv_ordinal = 0;
                int n_kv_heads = c->n_kv_heads;
                int head_dim = c->head_dim;
                int seq_len = c->max_seq_len;
                for (int l = 0; l < c->n_layers; l++) {
                    layer_weights_t *lw = &model->weights.layers[l];
                    if (!c->has_ssm || lw->is_attn_layer) {
                        uint8_t *kbase = s->key_cache + (size_t)kv_ordinal * seq_len * s->kv_row_size_k;
                        uint8_t *vbase = s->val_cache + (size_t)kv_ordinal * seq_len * s->kv_row_size_v;
                        picolm_gpu_kv_store_rows(1, kv_ordinal, 0, n_tokens,
                                                 kbase, s->kv_row_size_k,
                                                 n_kv_heads, head_dim, seq_len, gpu_dev);
                        picolm_gpu_kv_store_rows(0, kv_ordinal, 0, n_tokens,
                                                 vbase, s->kv_row_size_v,
                                                 n_kv_heads, head_dim, seq_len, gpu_dev);
                        if (getenv("PICOLM_ATTN_DBG") && kv_ordinal == 0) {
                            uint16_t *k_u16 = (uint16_t *)kbase;
                            fprintf(stderr, "[ATN_DBG_KV_CPU] first_attn_K_tok0[:16] raw_u16={");
                            for(int _i=0;_i<16;_i++) fprintf(stderr,"%04x ",k_u16[_i]);
                            fprintf(stderr, "}\n");fflush(stderr);
                        }
                        kv_ordinal++;
                    }
                }
                picolm_gpu_sync(gpu_dev);
            }
            fprintf(stderr, "[PICOLM_PREFILL_CPU] CPU prefill done, synced %d tokens to GPU\n", n_tokens);
        }
        return r;
#endif
    }

#ifdef PICOLM_GPU
    if (model->gpu.kv_active) {
        float *r = model_forward_prefill_gpu(model, tokens, n_tokens, start_pos, interrupt);
        if (r) return server_dump_logits(model, r, start_pos + n_tokens - 1);
        /* GPU failed, fall through to CPU */
    }
#endif
    return server_dump_logits(model, model_forward_prefill(model, tokens, n_tokens, start_pos, interrupt),
                              start_pos + n_tokens - 1);
}

/* Send a prefill progress SSE chunk (llama.cpp format).
 * Both OpenAI and llama.cpp endpoints embed prompt_progress at the top level. */
static void send_progress_chunk(SOCKET sock, int total, int cache, int processed, double time_ms) {
    cJSON *progress = cJSON_CreateObject();
    cJSON_AddNumberToObject(progress, "total", total);
    cJSON_AddNumberToObject(progress, "cache", cache);
    cJSON_AddNumberToObject(progress, "processed", processed);
    cJSON_AddNumberToObject(progress, "time_ms", time_ms);
    cJSON *chunk = cJSON_CreateObject();
    cJSON_AddItemToObject(chunk, "prompt_progress", progress);
    char *cj = cJSON_PrintUnformatted(chunk);
    sse_send(sock, cj, NULL);
    free(cj);
    cJSON_Delete(chunk);
}

static float *prefill_with_checkpoints(SOCKET sock, model_t *model,
                                       const int *tokens, int n_prefill, int start_pos,
                                       int *out_n_processed, int client_check,
                                       int return_progress, int total_prompt_tokens, int cache_start, double t_start_progress) {
    float *logits = NULL;
    int n_processed = start_pos;

    /* Interrupt flag: set by client_alive check, polled inside model_forward_prefill */
    volatile int interrupt = 0;

    /* Send initial progress chunk: tells client how many tokens are cached
     * before any new computation begins. Matches llama.cpp behavior. */
    if (return_progress && n_prefill > 0) {
        send_progress_chunk(sock, total_prompt_tokens, cache_start,
                            start_pos, 0.0);
    }

    /* Determine chunking strategy.
     * - SSM + checkpointing: use checkpoint intervals
     * - return_progress enabled: chunk at ~512 tokens (matches GPU ubatch)
     * - otherwise: single batched call */
    int do_chunking = 0;
    /* COSMETIC ONLY: used on the return_progress path, where this value does
     * match the GPU's internal ubatch (picolm_prefill_ubatch(), 512 default).
     * It does NOT apply on the SSM-checkpointing path below -- that cuts at
     * checkpoint_interval boundaries instead -- so do not read this as "the
     * chunk size".
     *
     * KNOWN COSMETIC MISMATCH (see also picolm_prefill_ubatch() in model.h and
     * the viz push in model_ssm.c): the progress packet is emitted once per
     * OUTER chunk (this function), while viz is fed once per INNER GPU ubatch
     * (512). With checkpointing enabled the outer chunk is
     * --checkpoint-every-nt (1024 in a typical run), so viz advances twice per
     * progress packet. On CPU the two always agree, because
     * model_forward_prefill() is called once per outer chunk and has no
     * internal ubatch loop (picolm.c: "no ubatch split here").
     *
     * This is a reporting cadence difference, never a wrong number: both
     * counters report correct token positions, a progress packet always names
     * an outer-chunk boundary (a valid token count), and viz only ever shows
     * real activations. Do NOT "fix" it by D2H-ing the residual here just to
     * emit more packets: a viz sync+D2H per layer per ubatch already happens
     * inside the GPU prefill, and a second copy path would double it for a
     * cosmetic gain. To make them tick together, pass
     * --checkpoint-every-nt 512 (or PICOLM_UBATCH=<checkpoint interval>). */
    int ubatch_size = 512;

    if (model_has_recurrent_state(model) && srv.max_checkpoints > 0) {
        do_chunking = 1;
    } else if (return_progress && n_prefill > 1) {
        do_chunking = 1;
    }

    if (!do_chunking) {
        /* Single batched call */
        if (n_prefill > 0) {
            logits = server_model_prefill(model, tokens, n_prefill, start_pos,
                                          client_check ? &interrupt : NULL);
            if (!logits) {
                *out_n_processed = n_processed;
                return NULL;
            }
            n_processed = start_pos + n_prefill;
            /* Send final progress chunk after the single batch completes */
            if (return_progress) {
                double elapsed = get_time_ms() - t_start_progress;
                send_progress_chunk(sock, total_prompt_tokens, cache_start,
                                    n_processed, elapsed);
            }
        }
        *out_n_processed = n_processed;
        return logits;
    }

    /* Chunked prefill loop */
    int tail_pos = start_pos + n_prefill - srv.checkpoint_tail_offset;
    if (tail_pos < start_pos) tail_pos = start_pos; /* clamp */

    /* If the KV cache was rewound to an earlier position without going through
     * checkpoint_restore() (e.g. stepback on a fully cached prompt), any
     * checkpoint past 'start_pos' describes an abandoned trajectory. Erase it
     * now instead of keeping it in memory until the context regrows past it. */
    if (model_has_recurrent_state(model) && srv.max_checkpoints > 0 && srv.checkpoints) {
        checkpoint_clear_all_protection();
        checkpoint_prune_after(start_pos);
    }

    int offset = 0;
    while (offset < n_prefill) {
        int cur_pos = start_pos + offset;
        int remaining = n_prefill - offset;
        int chunk_size;

        if (model_has_recurrent_state(model) && srv.max_checkpoints > 0) {
            /* SSM checkpoint-driven chunking.
             * NOTE: this OVERRIDES ubatch_size (512) from the block above, so on
             * a checkpointing server the progress cadence is
             * --checkpoint-every-nt, not 512. viz keeps ticking on the GPU's
             * internal 512 ubatches, so the two only look synchronised when
             * interval == ubatch. Cosmetic only -- see the long comment above. */
            const int ck_int = srv.checkpoint_interval > 0 ? srv.checkpoint_interval : 1;
            int mod = cur_pos % ck_int;
            int interval_dist = (mod == 0) ? ck_int : (ck_int - mod);
            int tail_dist = tail_pos - cur_pos;

            chunk_size = interval_dist;
            if (tail_dist > 0 && tail_dist < chunk_size) {
                chunk_size = tail_dist;
            }
            if (chunk_size > remaining) chunk_size = remaining;
            if (chunk_size <= 0) chunk_size = 1;

            /* Save checkpoint before processing this chunk */
            if (offset > 0) {
                /* Belt and braces: never let a stale future checkpoint survive */
                checkpoint_prune_after(cur_pos);
                checkpoint_save(cur_pos);
            }
        } else {
            /* Progress-driven chunking: use ubatch_size */
            chunk_size = (remaining < ubatch_size) ? remaining : ubatch_size;
        }

        {
            static int chunk_dbg = -1;
            if (chunk_dbg < 0) chunk_dbg = getenv("PICOLM_PREFILL_CHUNK_DBG") ? 1 : 0;
            double chunk_t0 = chunk_dbg ? get_time_ms() : 0.0;
            logits = server_model_prefill(model, tokens + offset, chunk_size, cur_pos,
                                          client_check ? &interrupt : NULL);
            /* PICOLM_PREFILL_CHUNK_DBG=1: one line per prefill chunk with its
             * wall time. Prefill cost is per-chunk, not per-token, so this is
             * the only way to notice that e.g. a 1-token tail chunk (created
             * by the checkpoint_tail_offset cut) costs as much as a chunk of
             * real work. */
            if (chunk_dbg) {
                fprintf(stderr, "[prefill chunk] pos=%d n=%d %.1fms\n",
                        cur_pos, chunk_size, get_time_ms() - chunk_t0);
            }
        }
        if (!logits) {
            *out_n_processed = n_processed;
            return NULL;
        }
        n_processed = cur_pos + chunk_size;
        offset += chunk_size;

        /* Send progress chunk if requested */
        if (return_progress) {
            double elapsed = get_time_ms() - t_start_progress;
            send_progress_chunk(sock, total_prompt_tokens, cache_start,
                                n_processed, elapsed);
        }

        if (client_check && !client_alive(sock)) {
            interrupt = 1;
            break;
        }
    }

    *out_n_processed = n_processed;
    return logits;
}

/* ---- Endpoint: GET /v1/models ---- */

/* ---- Server init / free (persistent model) ---- */

static int server_init(const char *model_path, int num_threads, int do_prefault, int context_override, int mem_mb,
                       int checkpoint_max, int checkpoint_interval, int checkpoint_interval_gen, int checkpoint_tail_offset,
                       int checkpoint_rolling_interval,
                       kv_cache_type_t kv_type_k, kv_cache_type_t kv_type_v,
                       int k_cache_hadamard, int v_cache_hadamard,
                       int viz_port, int viz_width, int viz_height,
                       const char *grammar_file, const char *grammar_root) {
#ifndef PICOLM_VIZ
    (void)viz_port; (void)viz_width; (void)viz_height;
#endif
    /* Set checkpoint parameters */
    srv.max_checkpoints = checkpoint_max;
    /* Both intervals are used as MODULUS operands: checkpoint_interval in the
     * prefill chunker, checkpoint_interval_gen at the four generation-checkpoint
     * sites. A zero operand is a hard crash -- STATUS_INTEGER_DIVIDE_BY_ZERO
     * (0xc0000094), which killed the process at a fixed address inside
     * handle_llama_completion with no other symptom.
     *
     * They need DIFFERENT handling, which is what the first attempt got wrong:
     *
     *   checkpoint_interval     0 is meaningless (a prefill chunk per token),
     *                           so clamp it up to 1.
     *   checkpoint_interval_gen 0 is MEANINGFUL: --checkpoint-every-nt-gen 0
     *                           is how a user disables generation checkpoints,
     *                           leaving prefill checkpoints at
     *                           checkpoint_interval. Clamping it to 1 turned
     *                           "off" into one 150 MB snapshot plus a full SSM
     *                           state copy per generated token. It stays 0, and
     *                           each modulo site tests `> 0` first. */
    if (checkpoint_interval <= 0) checkpoint_interval = 1;
    srv.checkpoint_interval = checkpoint_interval;
    srv.checkpoint_interval_gen = checkpoint_interval_gen;
    srv.checkpoint_tail_offset = checkpoint_tail_offset;
    srv.checkpoint_rolling_interval = checkpoint_rolling_interval;
    fprintf(stderr, "[server] Loading model: %s\n", model_path);
    fp16_table_init();

    if (model_load(&srv.model, model_path, context_override, kv_type_k, kv_type_v, k_cache_hadamard, v_cache_hadamard, num_threads) != 0) {
        fprintf(stderr, "[server] Failed to load model\n");
        return -1;
    }
    srv.model.ssm_batched_prefill = 1; /* batched SSM prefill is default */

    /* Print SIMD capability */
    fprintf(stderr, "[server] SIMD: %s\n",
#if defined(PICOLM_AVX512)
        "AVX-512"
#elif defined(PICOLM_AVX2)
        "AVX2"
#elif defined(PICOLM_AVX)
        "AVX"
#elif defined(PICOLM_SSE3)
        "SSE3"
#elif defined(PICOLM_SSE2)
        "SSE2"
#elif defined(PICOLM_NEON)
        "NEON"
#else
        "scalar"
#endif
    );

    /* Print weight types */
    fprintf(stderr, "[server] Weight type: %d, Emb type: %d, Output type: %d\n",
        srv.model.config.weight_type, srv.model.weights.type_token_embd, srv.model.weights.type_output);
    if (srv.model.config.n_layers > 0) {
        layer_weights_t *lw0 = &srv.model.weights.layers[0];
        fprintf(stderr, "[server] Layer0: attn_q=%d k=%d v=%d gate=%d up=%d down=%d\n",
            lw0->type_attn_q, lw0->type_attn_k, lw0->type_attn_v,
            lw0->type_ffn_gate, lw0->type_ffn_up, lw0->type_ffn_down);
    }

    /* Prefault if requested */
    if (do_prefault) {
        extern void model_prefault(model_t *m);
        model_prefault(&srv.model);
    }

    /* Pin layers in RAM if --mem was specified */
    if (mem_mb > 0) {
        size_t budget = (size_t)mem_mb * 1024 * 1024;
        extern int model_lock_layers(model_t *m, size_t budget);
        model_lock_layers(&srv.model, budget);
    }

    /* Resolve thread count: if not specified, auto-detect physical cores */
    if (num_threads <= 0) {
        num_threads = tensor_default_threads();
    }
    tensor_set_threads(num_threads);
    tensor_threadpool_init(num_threads);
#ifdef _OPENMP
    omp_set_num_threads(num_threads); /* match OpenMP to custom pool */
#endif

    srv.use_qwen_tok = qwen_tokenize_should_use(&srv.model);
    if (srv.use_qwen_tok) {
        if (qwen_tokenize_init(&srv.qwen_enc, &srv.model) != 0) {
            fprintf(stderr, "[server] Failed to init Qwen tokenizer\n");
            model_free(&srv.model);
            return -1;
        }
        srv.tokenizer.bos_id = srv.qwen_enc.bos_id;
        srv.tokenizer.eos_id = srv.qwen_enc.eos_id;
        srv.tokenizer.vocab_size = srv.qwen_enc.vocab_size;
        fprintf(stderr, "[server] Using native Qwen GPT-2 BPE tokenizer\n");
    } else {
        if (tokenizer_load(&srv.tokenizer, &srv.model) != 0) {
            fprintf(stderr, "[server] Failed to load tokenizer\n");
            model_free(&srv.model);
            return -1;
        }
    }

    srv.model_loaded = 1;

    /* Load grammar from --grammar file */
    if (grammar_file) {
        FILE *gf = fopen(grammar_file, "rb");
        if (!gf) {
            fprintf(stderr, "[server] ERROR: cannot open grammar file '%s'\n", grammar_file);
        } else {
            fseek(gf, 0, SEEK_END);
            long gs = ftell(gf);
            rewind(gf);
            srv.grammar_str = (char *)malloc((size_t)gs + 1);
            if (srv.grammar_str) {
                if ((long)fread(srv.grammar_str, 1, (size_t)gs, gf) != gs) {
                    fprintf(stderr, "[server] ERROR: failed to read grammar file '%s'\n", grammar_file);
                    free(srv.grammar_str); srv.grammar_str = NULL;
                } else {
                    srv.grammar_str[gs] = '\0';
                }
            }
            fclose(gf);
        }
        if (grammar_root) srv.grammar_root = strdup(grammar_root);
    }

#ifdef PICOLM_VIZ
    /* Start visualization server if requested */
    srv.viz_initialized = 0;
    if (viz_port > 0) {
        char model_short[256];
        const char *base = model_path;
        const char *slash = strrchr(model_path, '/');
        if (slash) base = slash + 1;
        strncpy(model_short, base, sizeof(model_short) - 1);
        model_short[sizeof(model_short) - 1] = '\0';
        char *dot = strrchr(model_short, '.');
        if (dot && dot != model_short) *dot = '\0';

        if (viz_init(viz_width, viz_height, viz_port) != 0) {
            fprintf(stderr, "[server] Failed to start visualization server on port %d\n", viz_port);
        } else {
            fprintf(stderr, "[server] Visualization server started on port %d (%dx%d)\n", viz_port, viz_width, viz_height);
            /* Report the effective number of layers that produce viz entries. */
            int viz_layers = srv.model.config.n_layers - srv.model.config.n_mtp_layers;
            if (srv.model.config.is_glm5 && srv.model.config.n_layer_kv_from_start > 0
                    && srv.model.config.n_layer_kv_from_start <= srv.model.config.n_layers) {
                viz_layers = srv.model.config.n_layer_kv_from_start;
            }
            if (viz_layers < 1) viz_layers = 1;
            viz_set_model_info(viz_layers, srv.model.config.n_embd, model_short);
            srv.viz_initialized = 1;
        }
    }
#endif

    srv.kv_pos = 0;
    srv.last_prompt_len = 0;
    srv.last_prompt_tokens = NULL;
    srv.max_last_prompt = 0;

    /* Initialize slot state */
    srv.is_processing = 0;
    srv.slot_n_decoded = 0;
    srv.slot_n_remain = -1;
    srv.slot_has_next_token = 0;
    srv.slot_has_new_line = 0;

    /* Initialize SSM checkpoint system */
    srv.checkpoint_snapshot_size = model_recurrent_state_size(&srv.model);
    srv.checkpoints = NULL;
    srv.checkpoint_scratch = NULL;
    srv.rolling_checkpoint_data = NULL;
    srv.rolling_checkpoint_active = 0;
    srv.rolling_checkpoint_valid = 0;
    srv.rolling_checkpoint_last_ms = 0;
    srv.rolling_checkpoint_n_tokens = 0;
    if (srv.max_checkpoints > 0 && srv.checkpoint_snapshot_size > 0) {
        srv.checkpoint_scratch = (uint8_t *)malloc(srv.checkpoint_snapshot_size);
        /* Rolling checkpoint buffer: always allocated when checkpointing is enabled */
        srv.rolling_checkpoint_data = (uint8_t *)malloc(srv.checkpoint_snapshot_size);
        {
            /* Print gen_interval as "off" when disabled: 0 is a valid setting,
             * and reading it as a number invited the clamp bug above. */
            char gen_desc[32];
            if (srv.checkpoint_interval_gen > 0)
                snprintf(gen_desc, sizeof(gen_desc), "%d", srv.checkpoint_interval_gen);
            else
                snprintf(gen_desc, sizeof(gen_desc), "off");
            fprintf(stderr, "[server] SSM checkpointing enabled: max=%d, interval=%d, gen_interval=%s, tail=%d, rolling_interval=%dms, snapshot_size=%.1fMB\n",
                    srv.max_checkpoints, srv.checkpoint_interval, gen_desc,
                    srv.checkpoint_tail_offset, srv.checkpoint_rolling_interval,
                    (double)srv.checkpoint_snapshot_size / (1024.0 * 1024.0));
        }
    } else if (srv.checkpoint_snapshot_size > 0) {
        fprintf(stderr, "[server] Model has SSM layers but checkpointing is disabled (checkpoint-max=0)\n");
    }

    return 0;
}

static void server_free(void) {
    checkpoint_clear();
    free(srv.rolling_checkpoint_data);
    srv.rolling_checkpoint_data = NULL;
    srv.rolling_checkpoint_active = 0;
    free(srv.checkpoint_scratch);
    srv.checkpoint_scratch = NULL;
    free(srv.grammar_str);  srv.grammar_str = NULL;
    free(srv.grammar_root); srv.grammar_root = NULL;

    if (srv.model_loaded) {
#ifdef PICOLM_VIZ
        if (srv.viz_initialized) viz_free();
#endif
        tokenizer_free(&srv.tokenizer);
        tensor_threadpool_free();
        model_free(&srv.model);
        srv.model_loaded = 0;
    }
    free(srv.last_prompt_tokens);
    srv.last_prompt_tokens = NULL;
    srv.max_last_prompt = 0;
    free(srv.recv_buf);
    srv.recv_buf = NULL;
    srv.recv_buf_cap = 0;
}

/* ---- Debug: print token ID + text (env var gated) ---- */

static void debug_print_token(int token_id) {
    const char *dbg = getenv("PICOLM_DBG_TOKEN");
    if (!dbg || dbg[0] == '0') return;

    static char dbg_buf[256];
    const char *text;
    if (srv.use_qwen_tok) {
        /* Show all special tokens in debug mode */
        qwen_tokenize_decode2(&srv.qwen_enc, token_id, dbg_buf, sizeof(dbg_buf), 1);
        text = dbg_buf[0] ? dbg_buf : "(control)";
    } else {
        /* For non-Qwen, use tokenizer_decode with no prev token */
        text = tokenizer_decode(&srv.tokenizer, -1, token_id);
        if (!text || text[0] == '\0') text = "(empty)";
    }
    fprintf(stderr, "[dbg-token] id=%d text=%s\n", token_id, text);
}

/* ---- Endpoints ---- */

static void handle_list_models(SOCKET sock, const char *model_path) {
    cJSON *root = cJSON_CreateObject();
    cJSON_AddStringToObject(root, "object", "list");

    cJSON *arr = cJSON_CreateArray();
    cJSON *m = cJSON_CreateObject();
    cJSON_AddStringToObject(m, "id", "pico");
    cJSON_AddStringToObject(m, "object", "model");
    cJSON_AddStringToObject(m, "owned_by", "pico");
    if (model_path)
        cJSON_AddStringToObject(m, "path", model_path);
    cJSON_AddItemToArray(arr, m);
    cJSON_AddItemToObject(root, "data", arr);

    char *json = cJSON_PrintUnformatted(root);
    http_send(sock, 200, "application/json", json);
    free(json);
    cJSON_Delete(root);
}

/* ---- Endpoint: GET /props ---- */

static void handle_props(SOCKET sock) {
    if (!srv.model_loaded) {
        http_send(sock, 503, "application/json", "{\"error\":\"Model not loaded\"}");
        return;
    }
    model_t *model = &srv.model;
    tokenizer_t *tokenizer = &srv.tokenizer;

    const char *fname = srv.model_path;
    const char *slash = strrchr(srv.model_path, '/');
    if (!slash) slash = strrchr(srv.model_path, '\\');
    if (slash) fname = slash + 1;

    cJSON *root = cJSON_CreateObject();

    cJSON *dgs = cJSON_CreateObject();
    cJSON *params = cJSON_CreateObject();
    /* /props and /slots report the sampler's REAL defaults (sampler.h) instead
     * of llama.cpp's example numbers: the old literals promised min_p and
     * repeat_penalty settings the sampler never received. */
    sampling_params_t sp = sampling_params_default();

    cJSON_AddNumberToObject(params, "seed", 4294967295);
    cJSON_AddNumberToObject(params, "temperature", (double)sp.temperature);
    cJSON_AddNumberToObject(params, "dynatemp_range", 0.0);
    cJSON_AddNumberToObject(params, "dynatemp_exponent", 1.0);
    cJSON_AddNumberToObject(params, "top_k", sp.top_k);
    cJSON_AddNumberToObject(params, "top_p", (double)sp.top_p);
    cJSON_AddNumberToObject(params, "min_p", (double)sp.min_p);
    cJSON_AddNumberToObject(params, "top_n_sigma", -1.0);
    cJSON_AddNumberToObject(params, "xtc_probability", 0.0);
    cJSON_AddNumberToObject(params, "xtc_threshold", 0.1);
    cJSON_AddNumberToObject(params, "typical_p", 1.0);
    cJSON_AddNumberToObject(params, "repeat_last_n", sp.repeat_last_n);
    cJSON_AddNumberToObject(params, "repeat_penalty", (double)sp.repeat_penalty);
    cJSON_AddNumberToObject(params, "presence_penalty", 0.0);
    cJSON_AddNumberToObject(params, "frequency_penalty", 0.0);
    cJSON_AddNumberToObject(params, "dry_multiplier", 0.0);
    cJSON_AddNumberToObject(params, "dry_base", 1.75);
    cJSON_AddNumberToObject(params, "dry_allowed_length", 2);
    cJSON_AddNumberToObject(params, "dry_penalty_last_n", -1);
    cJSON_AddNumberToObject(params, "mirostat", 0);
    cJSON_AddNumberToObject(params, "mirostat_tau", 5.0);
    cJSON_AddNumberToObject(params, "mirostat_eta", 0.1);
    cJSON_AddNumberToObject(params, "max_tokens", -1);
    cJSON_AddNumberToObject(params, "n_predict", -1);
    cJSON_AddNumberToObject(params, "n_keep", 0);
    cJSON_AddNumberToObject(params, "n_discard", 0);
    cJSON_AddBoolToObject(params, "ignore_eos", 0);
    cJSON_AddBoolToObject(params, "stream", 0);
    cJSON_AddNumberToObject(params, "n_probs", 0);
    cJSON_AddNumberToObject(params, "min_keep", 0);
    cJSON_AddStringToObject(params, "chat_format", "Content-only");
    cJSON_AddStringToObject(params, "reasoning_format", "none");
    cJSON_AddBoolToObject(params, "reasoning_in_content", 0);
    cJSON_AddStringToObject(params, "generation_prompt", "");
    cJSON_AddNumberToObject(params, "timings_per_token", 0);
    cJSON_AddNumberToObject(params, "post_sampling_probs", 0);
    cJSON_AddNumberToObject(params, "backend_sampling", 0);
    cJSON_AddNumberToObject(params, "lora", 0);
    cJSON_AddItemToObject(dgs, "params", params);

    /* n_ctx from model config */
    cJSON_AddNumberToObject(dgs, "n_ctx", model->config.max_seq_len);
    cJSON_AddItemToObject(root, "default_generation_settings", dgs);

    /* Model metadata */
    cJSON_AddNumberToObject(root, "total_slots", 1);
    cJSON_AddStringToObject(root, "model_alias", fname);
    cJSON_AddStringToObject(root, "model_path", srv.model_path);

    /* Modalities */
    cJSON *modalities = cJSON_CreateObject();
    cJSON_AddBoolToObject(modalities, "vision", 0);
    cJSON_AddBoolToObject(modalities, "audio", 0);
    cJSON_AddItemToObject(root, "modalities", modalities);

    /* Media marker (placeholder) */
    cJSON_AddStringToObject(root, "media_marker", "<__media__>");

    /* Endpoints */
    cJSON_AddBoolToObject(root, "endpoint_slots", 0);
    cJSON_AddBoolToObject(root, "endpoint_props", 1);
    cJSON_AddBoolToObject(root, "endpoint_metrics", 0);
    cJSON_AddBoolToObject(root, "webui", 0);
    cJSON_AddNumberToObject(root, "webui_settings", 0);

    /* Chat template - generic template based on model's tokenizer */
    /* We don't have a proper Jinja2 chat template, use a simple one */
    const char *chat_tpl = "{% if messages %}{% for message in messages %}{{ '### ' + message.role + '\\n' + message.content + '\\n\\n' }}{% endfor %}{% if add_generation_prompt %}### assistant\\n{% endif %}{% endif %}";
    cJSON_AddStringToObject(root, "chat_template", chat_tpl);

    /* chat_template_caps */
    cJSON *caps = cJSON_CreateObject();
    cJSON_AddBoolToObject(caps, "supports_object_arguments", 0);
    cJSON_AddBoolToObject(caps, "supports_parallel_tool_calls", 0);
    cJSON_AddBoolToObject(caps, "supports_preserve_reasoning", 0);
    cJSON_AddBoolToObject(caps, "supports_string_content", 1);
    cJSON_AddBoolToObject(caps, "supports_system_role", 1);
    cJSON_AddBoolToObject(caps, "supports_tool_calls", 0);
    cJSON_AddBoolToObject(caps, "supports_tools", 0);
    cJSON_AddBoolToObject(caps, "supports_typed_content", 0);
    cJSON_AddItemToObject(root, "chat_template_caps", caps);

    /* BOS/EOS tokens */
    {
        char bos_buf[32], eos_buf[32];
        snprintf(bos_buf, sizeof(bos_buf), "<bos_id=%d>", tokenizer->bos_id);
        cJSON_AddStringToObject(root, "bos_token", bos_buf);
        snprintf(eos_buf, sizeof(eos_buf), "<eos_id=%d>", tokenizer->eos_id);
        cJSON_AddStringToObject(root, "eos_token", eos_buf);
    }

    /* Build info */
    cJSON_AddStringToObject(root, "build_info", "picolm");
    cJSON_AddBoolToObject(root, "is_sleeping", 0);

    char *json = cJSON_PrintUnformatted(root);
    http_send(sock, 200, "application/json", json);
    free(json);
    cJSON_Delete(root);
}

/* ---- Helper: extract query parameter from path ---- */
static const char *query_param(const char *path, const char *key) {
    const char *qs = strstr(path, "?");
    if (!qs) return NULL;
    const char *kp = qs + 1;
    while (1) {
        const char *amp = strchr(kp, '&');
        const char *eq = memchr(kp, '=', amp ? (size_t)(amp - kp) : strlen(kp));
        if (eq) {
            size_t klen = (size_t)(eq - kp);
            if (klen == strlen(key) && memcmp(kp, key, klen) == 0) {
                return eq + 1;
            }
        }
        if (!amp) break;
        kp = amp + 1;
    }
    return NULL;
}

/* ---- Helper: build full path for slot file ----
 * `filename` comes straight from the JSON request body, so it must not be
 * allowed to escape the configured slot directory. Without this check a
 * request with filename "../../etc/x" (or an absolute "/etc/x") would make
 * /slots write or erase arbitrary files. Reject any path separator,
 * ".." component, drive letter, or empty name.
 * Returns 0 on success, -1 if the name is not a plain filename. */
static int build_slot_path(char *out, int out_len, const char *filename) {
    if (!filename || !filename[0]) return -1;
    if (strchr(filename, '/') || strchr(filename, '\\')) return -1;
    if (strstr(filename, "..")) return -1;
    if (filename[0] == '.' || filename[0] == '~') return -1;
    if (strchr(filename, ':')) return -1;              /* Windows drive/ADS */
    int n = snprintf(out, out_len, "%s/%s", srv.slot_save_path, filename);
    if (n < 0 || n >= out_len) return -1;              /* would truncate */
    return 0;
}

/* ---- Slot save/restore: one implementation, used by both /slots and
 * completion requests ----
 * handle_slots_post() and the completion handlers all go through
 * slot_save_file() / slot_restore_file() below, so a file written by a
 * completion request restores exactly as one written by /slots (and
 * vice versa): kvcache_save_ex() / kvcache_load() plus the appended SSM
 * checkpoint section. The server is single-threaded, so
 * restore-before-prefill + save-after-generation in one handler invocation
 * is atomic with respect to other requests. */

/* Parse "kv_cache_file" from a request body. Returns 1 and fills `out`
 * (full path inside --slot-save-path) if present, 0 if absent, -1 if present
 * but not a plain filename / no --slot-save-path configured. */
static int kv_cache_file_parse(cJSON *req, char *out, size_t out_sz) {
    cJSON *it = cJSON_GetObjectItem(req, "kv_cache_file");
    if (!it) return 0;
    if (!cJSON_IsString(it) || !it->valuestring[0] || !*srv.slot_save_path) return -1;
    return build_slot_path(out, out_sz, it->valuestring) == 0 ? 1 : -1;
}

static int slot_append_checkpoints(const char *full_path, int *out_errno);
static void slot_load_checkpoints(const char *full_path);

/* Restore the KV cache from `full_path`, exactly as /slots?action=restore
 * does: kvcache_load(), upload the host mirror to the GPU, clear
 * in-memory checkpoints, adopt the saved token list as
 * srv.last_prompt_tokens, then load the SSM checkpoints appended by
 * slot_save_file(). Returns the number of restored positions, or <= 0
 * on failure (srv state untouched on load failure). A missing file
 * returns -2: there is no cache to restore yet, so the caller proceeds
 * with a fresh prefill and the save at the end of the request creates
 * the file. *out_ms covers kvcache_load() only, as in HEAD. */
static int slot_restore_file(const char *full_path, double *out_ms) {
    {
        FILE *probe = fopen(full_path, "rb");
        if (!probe) {
            return (errno == ENOENT) ? -2 : -1;
        }
        fclose(probe);
    }
    int *restored_tokens = NULL;
    double t0 = get_time_ms();
    int n_restored = kvcache_load(&srv.model, full_path, &restored_tokens);
    if (out_ms) *out_ms = get_time_ms() - t0;
    if (n_restored <= 0) {
        free(restored_tokens);
        return n_restored;
    }
    srv.kv_pos = n_restored;
#ifdef PICOLM_GPU
    {
        model_t *model = &srv.model;
        int gpu_dev = model->gpu.device;
        if (model->gpu.kv_active && gpu_dev >= 0) {
            const model_config_t *c = &model->config;
            for (int l = 0; l < c->n_layers; l++) {
                if (!model->weights.layers[l].is_attn_layer) continue;
                int ao = model->state.kv_layer_ordinal[l];
                const void *k_rows = (const void *)(model->state.key_cache +
                    (size_t)ao * c->max_seq_len * model->state.kv_row_size_k);
                const void *v_rows = (const void *)(model->state.val_cache +
                    (size_t)ao * c->max_seq_len * model->state.kv_row_size_v);
                picolm_gpu_kv_upload_layer(1, ao, n_restored,
                    k_rows, c->n_kv_heads, c->head_dim, c->max_seq_len, gpu_dev);
                picolm_gpu_kv_upload_layer(0, ao, n_restored,
                    v_rows, c->n_kv_heads, c->head_dim, c->max_seq_len, gpu_dev);
            }
            picolm_gpu_sync(gpu_dev);
            picolm_ssm_state_sync_to_device(model, gpu_dev);
        }
    }
#endif
    checkpoint_clear();
    if (restored_tokens) {
        if (n_restored > srv.max_last_prompt) {
            srv.max_last_prompt = n_restored * 2;
            srv.last_prompt_tokens = (int *)realloc(srv.last_prompt_tokens,
                (size_t)srv.max_last_prompt * sizeof(int));
        }
        memcpy(srv.last_prompt_tokens, restored_tokens, (size_t)n_restored * sizeof(int));
        srv.last_prompt_len = n_restored;
        free(restored_tokens);
    } else {
        srv.last_prompt_len = 0;
    }
    slot_load_checkpoints(full_path);
    return n_restored;
}

/* Save the current KV cache to `full_path`, exactly as /slots?action=save
 * does: flush the GPU KV cache to the host mirror first, then
 * kvcache_save_ex() over srv.kv_pos / srv.last_prompt_tokens, then append
 * the SSM checkpoints (slot_append_checkpoints()). Returns 0 on success;
 * -1 = kvcache_save_ex failed (*out_errno = save errno), -2 = host mirror
 * alloc failed, -3 = GPU KV download failed, -4 = checkpoint append
 * failed (*out_errno = errno). *out_save_pos / *out_ms are set on success
 * (t_ms covers kvcache_save_ex only, as in HEAD). Failures are also
 * logged to stderr. */
static int slot_save_file(const char *full_path, int *out_save_pos, int *out_errno, double *out_ms) {
    double t0;
#ifdef PICOLM_GPU
    if (srv.model.gpu.kv_active && srv.model.gpu.device >= 0 && srv.kv_pos > 0) {
        model_t *model = &srv.model;
        const int gpu_dev = model->gpu.device;
        int n_attn_ord = model->gpu.gpu_kv_layers;
        if (n_attn_ord <= 0) n_attn_ord = picolm_count_attn_layers(model);
        if (!kv_mirror_ensure(model)) {
            fprintf(stderr, "[server] slot_save_file: cannot allocate the host KV mirror to save %s\n", full_path);
            return -2;
        }
        if (!picolm_gpu_kv_flush_to_cpu(model->state.key_cache, model->state.val_cache,
                                        n_attn_ord, model->config.max_seq_len, srv.kv_pos,
                                        model->state.kv_row_size_k, model->state.kv_row_size_v,
                                        gpu_dev)) {
            fprintf(stderr, "[server] slot_save_file: failed to download the GPU KV cache before saving %s\n", full_path);
            return -3;
        }
    }
#endif
    t0 = get_time_ms();
    int save_pos = srv.kv_pos;
    if (save_pos > srv.last_prompt_len) save_pos = srv.last_prompt_len;
    int save_errno = 0;
    if (kvcache_save_ex(&srv.model, full_path, save_pos, srv.last_prompt_tokens, &save_errno) != 0) {
        fprintf(stderr, "[server] slot_save_file: save to %s failed (errno=%d: %s)\n",
                full_path, save_errno, strerror(save_errno));
        if (out_errno) *out_errno = save_errno;
        return -1;
    }
    if (out_ms) *out_ms = get_time_ms() - t0;
    if (out_save_pos) *out_save_pos = save_pos;
    {
        int append_errno = 0;
        if (slot_append_checkpoints(full_path, &append_errno) != 0) {
            fprintf(stderr, "[server] slot_save_file: checkpoint append to %s failed (errno=%d: %s)\n",
                    full_path, append_errno, strerror(append_errno));
            if (out_errno) *out_errno = append_errno;
            return -4;
        }
    }
    return 0;
}

/* Append the in-memory SSM checkpoints to a slot file, after the main
 * KV/SSM data written by kvcache_save_ex(). Includes the rolling
 * checkpoint if active, written after the linked-list checkpoints
 * since it is typically the most recent. Returns 0 on success (or when
 * there is nothing to append), -1 on a failed write (*out_errno = errno).
 * This is the checkpoint half of /slots?action=save; slot_save_file()
 * below calls it, so files written by completion requests get the same
 * checkpoint section as files written by /slots. */
static int slot_append_checkpoints(const char *full_path, int *out_errno) {
    int n_cps = checkpoint_count();
    int has_rolling = (srv.rolling_checkpoint_valid && srv.rolling_checkpoint_data != NULL);
    if ((n_cps > 0 || has_rolling) && srv.checkpoint_snapshot_size > 0) {
        /* Open file for appending */
#ifdef _WIN32
        int fd = _open(full_path, _O_WRONLY | _O_APPEND | _O_BINARY);
#else
        int fd = open(full_path, O_WRONLY | O_APPEND);
#endif
        if (fd >= 0) {
            /* Checkpoint header: 2 uint32_t = [CHECKPOINT_MAGIC, count] */
            uint32_t cp_magic = 0x43505350; /* "CSPS" backwards */
            /* Dedup: skip rolling if its position already exists in the linked list */
            int rolling_written = has_rolling && !checkpoint_exists(srv.rolling_checkpoint_n_tokens);
            uint32_t cp_count = (uint32_t)(n_cps + rolling_written);
            /* Every write is checked. These used to ignore their return
             * values, so a slot file that ran out of space at this point
             * was reported as fully saved while being truncated: the
             * reader then loaded a half-written checkpoint set. */
            int cp_ok = 1;
#ifdef _WIN32
            if (_write(fd, (char *)&cp_magic, sizeof(cp_magic)) != (int)sizeof(cp_magic) ||
                _write(fd, (char *)&cp_count, sizeof(cp_count)) != (int)sizeof(cp_count)) cp_ok = 0;
#else
            if (write(fd, &cp_magic, sizeof(cp_magic)) != (ssize_t)sizeof(cp_magic) ||
                write(fd, &cp_count, sizeof(cp_count)) != (ssize_t)sizeof(cp_count)) cp_ok = 0;
#endif
            /* Write each linked-list checkpoint: [n_tokens (uint32_t), data (bytes)] */
            picolm_checkpoint_t *cp = srv.checkpoints;
            while (cp && cp_ok) {
                uint32_t cp_n = (uint32_t)cp->n_tokens;
#ifdef _WIN32
                if (_write(fd, (char *)&cp_n, sizeof(cp_n)) != (int)sizeof(cp_n)) cp_ok = 0;
                if (cp_ok && _write(fd, (char *)cp->data, (unsigned)srv.checkpoint_snapshot_size)
                             != (int)srv.checkpoint_snapshot_size) cp_ok = 0;
#else
                if (write(fd, &cp_n, sizeof(cp_n)) != (ssize_t)sizeof(cp_n)) cp_ok = 0;
                if (cp_ok && write(fd, cp->data, srv.checkpoint_snapshot_size)
                             != (ssize_t)srv.checkpoint_snapshot_size) cp_ok = 0;
#endif
                cp = cp->next;
            }
            /* Write rolling checkpoint after linked-list ones (already deduped above) */
            if (rolling_written && cp_ok) {
                uint32_t cp_n = (uint32_t)srv.rolling_checkpoint_n_tokens;
#ifdef _WIN32
                if (_write(fd, (char *)&cp_n, sizeof(cp_n)) != (int)sizeof(cp_n)) cp_ok = 0;
                if (cp_ok && _write(fd, (char *)srv.rolling_checkpoint_data, (unsigned)srv.checkpoint_snapshot_size)
                             != (int)srv.checkpoint_snapshot_size) cp_ok = 0;
#else
                if (write(fd, &cp_n, sizeof(cp_n)) != (ssize_t)sizeof(cp_n)) cp_ok = 0;
                if (cp_ok && write(fd, srv.rolling_checkpoint_data, srv.checkpoint_snapshot_size)
                             != (ssize_t)srv.checkpoint_snapshot_size) cp_ok = 0;
#endif
            }
            int cp_errno = cp_ok ? 0 : errno;
#ifdef _WIN32
            _close(fd);
#else
            close(fd);
#endif
            if (!cp_ok) {
                fprintf(stderr, "\n[server] WARNING: checkpoint append to %s failed "
                                "(errno=%d: %s); the slot file is incomplete\n",
                        full_path, cp_errno, strerror(cp_errno));
                if (out_errno) *out_errno = cp_errno;
                return -1;
            }
            fprintf(stderr, "\n[server] Saved %d SSM checkpoints (%.1f MB total)\n",
                    n_cps + rolling_written, (double)(n_cps + rolling_written) * (double)srv.checkpoint_snapshot_size / (1024*1024));
        } else {
            int e = errno;
            fprintf(stderr, "\n[server] WARNING: cannot open %s for checkpoint append "
                            "(errno=%d: %s); the slot file is incomplete\n",
                    full_path, e, strerror(e));
            if (out_errno) *out_errno = e;
            return -1;
        }
    }
    return 0;
}

/* Load the SSM checkpoints appended to a slot file by
 * slot_append_checkpoints(), after kvcache_load() has restored the
 * KV/SSM state. This is the checkpoint half of /slots?action=restore;
 * slot_restore_file() below calls it, so a file written by a completion
 * request restores its intermediate checkpoints exactly as one written
 * by /slots does. */
static void slot_load_checkpoints(const char *full_path) {
    if (srv.checkpoint_snapshot_size > 0) {
        /* Seek to end of file and look for checkpoint data */
#ifdef _WIN32
        int fd = _open(full_path, _O_RDONLY | _O_BINARY);
#else
        int fd = open(full_path, O_RDONLY);
#endif
        if (fd >= 0) {
            /* Read the main header to determine file size of KV data.
             *
             * v4 writes 13 words, v5 appends a 14th = GLM-5 state blob
             * size.  This used to read only 13 words unconditionally, so
             * for GLM-5 (v5) files the blob size was never seen and the
             * checkpoint section was located 240+ MB too early -- right
             * inside the MLA/KDA state blob.  The magic check then failed
             * ("No SSM checkpoint section found ... magic=0x3CA01E46"),
             * or, worse, could have matched by chance and restored a
             * snapshot taken from the middle of the state blob.  Read the
             * full 14 words and derive sizeof(header) from the version.
             */
            uint32_t header[16];
            memset(header, 0, sizeof(header));
#ifdef _WIN32
            ssize_t hdr_read = (ssize_t)_read(fd, (char *)header, 13 * sizeof(uint32_t));
#else
            ssize_t hdr_read = read(fd, header, 13 * sizeof(uint32_t));
#endif
            if (hdr_read == (ssize_t)(13 * sizeof(uint32_t)) &&
                (header[0] & 0xF) >= 5) {
                /* v5 has a 14th word: the GLM-5 state blob size (uint32_t,
                 * may be truncated). v6 has a 15th word: high 32 bits. */
#ifdef _WIN32
                ssize_t extra = (ssize_t)_read(fd, (char *)&header[13], sizeof(uint32_t));
#else
                ssize_t extra = read(fd, &header[13], sizeof(uint32_t));
#endif
                if (extra == (ssize_t)sizeof(uint32_t)) {
                    hdr_read = 14 * sizeof(uint32_t);
                    uint32_t ver = header[0] & 0xF;
                    if (ver >= 6) {
#ifdef _WIN32
                        ssize_t extra2 = (ssize_t)_read(fd, (char *)&header[14], sizeof(uint32_t));
#else
                        ssize_t extra2 = read(fd, &header[14], sizeof(uint32_t));
#endif
                        if (extra2 == (ssize_t)sizeof(uint32_t)) {
                            hdr_read = 15 * sizeof(uint32_t);
                        }
                    }
                    /* v7 adds a 16th word: the generic recurrent blob size
                     * (DeepSeek-V4.1's rings). Not reading it leaves
                     * header[15] at 0, so the blob is left out of kv_end
                     * and the checkpoint seek lands inside it. */
                    if (ver >= 7) {
#ifdef _WIN32
                        ssize_t extra3 = (ssize_t)_read(fd, (char *)&header[15], sizeof(uint32_t));
#else
                        ssize_t extra3 = read(fd, &header[15], sizeof(uint32_t));
#endif
                        if (extra3 == (ssize_t)sizeof(uint32_t)) {
                            hdr_read = 16 * sizeof(uint32_t);
                        }
                    }
                } else {
                    header[13] = 0;
                }
            }
            if (hdr_read >= (ssize_t)(13 * sizeof(uint32_t))) {
                uint32_t ver = header[0] & 0xF;
                /* Number of header words actually present on disk.
                 * v4: 13, v5: 14, v6: 15, v7: 16.
                 *
                 * This MUST track model_kv_cache.c's header_words, or every
                 * offset below is wrong by whole words and the checkpoint
                 * magic lands in the middle of the payload -- reported as
                 * "No SSM checkpoint section found ... magic=<garbage>",
                 * which reads like a corrupt file and is a reader bug. */
                off_t hdr_bytes = (off_t)((ver >= 7 ? 16 : (ver >= 6 ? 15 : (ver >= 5 ? 14 : 13)))
                                          * sizeof(uint32_t));
                int file_n_pos = (int)header[1];
                int file_layers = (int)header[2];
                int file_n_kv_heads = (int)header[3];
                int file_head_dim = (int)header[4];
                int kv_type_k = (int)header[5];
                int kv_type_v = (int)header[6];

                /* Calculate where KV data ends */
                off_t kv_end = hdr_bytes;
                if (ver >= 4) {
                    /* Token sequence */
                    if (file_n_pos > 0) {
                        kv_end += (off_t)file_n_pos * (off_t)sizeof(uint32_t);
                    }
                    /* Layer bitmap */
                    kv_end += (off_t)file_layers;
                }

                /* KV data. The FILE says how many layers carry a generic
                 * GQA K/V in header[11] (kv_layer_count), so use that
                 * rather than re-counting the bitmap: several
                 * architectures zero their row sizes (DeepSeek-V3 MLA,
                 * DeepSeek-V4.1 raw ring + CSA/HCA) while the generic
                 * layer map can still be populated, and a reader that
                 * re-derived the count from the bitmap would then skip
                 * bytes the writer never wrote and land the checkpoint
                 * seek in the middle of the payload. header[11] is written
                 * by kvcache_save_ex() from s->kv_layer_count, i.e. it
                 * describes exactly what follows, for every architecture. */
                int n_gqa_elements = file_n_kv_heads * file_head_dim;
                size_t pos_stride_k = kv_stride_from_type(kv_type_k, n_gqa_elements);
                size_t pos_stride_v = kv_stride_from_type(kv_type_v, n_gqa_elements);
                int attn_layers = file_layers;
                if (ver >= 4) {
                    attn_layers = (int)header[11];
                    if (attn_layers < 0 || attn_layers > file_layers) {
                        fprintf(stderr, "\n[server] slot file declares %d kv layers "
                                        "for %d layers; ignoring and using the bitmap\n",
                                attn_layers, file_layers);
                        attn_layers = -1;
                    }
                }
                if (attn_layers < 0) {
                    uint8_t *layer_map = (uint8_t *)alloca(file_layers);
#ifdef _WIN32
                    _lseeki64(fd, hdr_bytes + (file_n_pos > 0 ? (off_t)file_n_pos * (off_t)sizeof(uint32_t) : 0), SEEK_SET);
#else
                    lseek(fd, hdr_bytes + (file_n_pos > 0 ? (off_t)file_n_pos * (off_t)sizeof(uint32_t) : 0), SEEK_SET);
#endif
#ifdef _WIN32
                    _read(fd, (char *)layer_map, (unsigned)file_layers);
#else
                    read(fd, layer_map, file_layers);
#endif
                    attn_layers = 0;
                    for (int l = 0; l < file_layers; l++)
                        if (layer_map[l]) attn_layers++;
                }
                /* Reset file position to beginning (we lseek'd for bitmap read) */
#ifdef _WIN32
                _lseeki64(fd, 0, SEEK_SET);
#else
                lseek(fd, 0, SEEK_SET);
#endif
                kv_end += (off_t)attn_layers * file_n_pos * (off_t)(pos_stride_k + pos_stride_v);

                /* SSM state (v4 only) */
                if (ver >= 4) {
                    int has_ssm = (int)header[9];
                    uint32_t ssm_sz = header[10];
                    if (has_ssm && ssm_sz > 0) {
                        kv_end += (off_t)ssm_sz;
                    }
                }
                /* GLM-5 state blob (v5/v6): MLA latent caches + KDA states.
                 * kvcache_save() streams this after the SSM state and
                 * before the checkpoint section, so it MUST be included
                 * here or every checkpoint lookup seeks into the middle of
                 * the blob.  GLM-5 reports has_ssm=0, so the SSM branch
                 * above does not cover it.
                 * v5 stores a truncated uint32_t; v6 stores lo+hi. */
                if (ver >= 5) {
                    size_t glm5_sz;
                    if (ver >= 6) {
                        glm5_sz = (size_t)header[13] | ((size_t)header[14] << 32);
                    } else {
                        /* v5: the stored value may be truncated. Compute
                         * the expected size from n_pos and use it if the
                         * file value looks truncated (smaller than expected). */
                        glm5_sz = (size_t)header[13];
                        if (srv.model.config.is_glm5) {
                            size_t expect = model_latent_cache_size(&srv.model, file_n_pos);
                            if (glm5_sz < expect && expect > 0) {
                                glm5_sz = expect;
                            }
                        }
                    }
                    if (glm5_sz > 0) {
                        kv_end += (off_t)glm5_sz;
                    }
                }
                /* Recurrent state blob (v7): DeepSeek-V4.1's raw key ring,
                 * compressor rings and Engram ring. kvcache_save_ex()
                 * streams it after the GLM-5 section and before the
                 * checkpoint section, so leaving it out of kv_end seeks the
                 * checkpoint reader into the middle of the blob. A V4.1
                 * model reports has_ssm=0 and has no GLM-5 state, so
                 * neither branch above covers it. */
                if (ver >= 7) {
                    const uint32_t rec_sz = header[15];
                    if (rec_sz > 0) kv_end += (off_t)rec_sz;
                }

                /* Sanity-check the offset we are about to seek to. If it
                 * lands outside the file, the stride computation above is
                 * wrong for this format -- say so with the numbers instead
                 * of reporting a bogus magic value, which is what made the
                 * TQ4 case look like a corrupt file rather than a reader
                 * bug. */
                {
                    off_t fsz = 0;
#ifdef _WIN32
                    fsz = _lseeki64(fd, 0, SEEK_END);
#else
                    fsz = lseek(fd, 0, SEEK_END);
#endif
                    if (fsz > 0 && (kv_end < 0 || kv_end + 8 > fsz)) {
                        fprintf(stderr, "\n[server] checkpoint section offset %lld is "
                                        "outside the file (%lld bytes) -- the KV row stride "
                                        "for kv_type k=%d v=%d looks wrong\n",
                                (long long)kv_end, (long long)fsz,
                                (int)header[5], (int)header[6]);
                    }
                }

                /* Seek to end of KV data and try to read checkpoint magic */
#ifdef _WIN32
                _lseeki64(fd, kv_end, SEEK_SET);
#else
                lseek(fd, kv_end, SEEK_SET);
#endif
                uint32_t cp_magic;
#ifdef _WIN32
                ssize_t mr = (ssize_t)_read(fd, (char *)&cp_magic, sizeof(cp_magic));
#else
                ssize_t mr = read(fd, &cp_magic, sizeof(cp_magic));
#endif
                if (mr == (ssize_t)sizeof(cp_magic) && cp_magic == 0x43505350) {
                    uint32_t cp_count;
#ifdef _WIN32
                    _read(fd, (char *)&cp_count, sizeof(cp_count));
#else
                    read(fd, &cp_count, sizeof(cp_count));
#endif
                    if (cp_count > 0 && cp_count <= 1024) {
                        /* Load checkpoints into linked list */
                        for (uint32_t i = 0; i < cp_count; i++) {
                            uint32_t cp_n;
#ifdef _WIN32
                            _read(fd, (char *)&cp_n, sizeof(cp_n));
#else
                            read(fd, &cp_n, sizeof(cp_n));
#endif
                            if (cp_n > 0) {
                                picolm_checkpoint_t *cp = (picolm_checkpoint_t *)calloc(1, sizeof(*cp));
                                if (cp) {
                                    cp->n_tokens = (int)cp_n;
                                    cp->data = (uint8_t *)malloc(srv.checkpoint_snapshot_size);
                                    if (cp->data) {
#ifdef _WIN32
                                        _read(fd, (char *)cp->data, (unsigned)srv.checkpoint_snapshot_size);
#else
                                        read(fd, cp->data, srv.checkpoint_snapshot_size);
#endif
                                        /* Insert in sorted order */
                                        picolm_checkpoint_t *prev = NULL;
                                        picolm_checkpoint_t *cur = srv.checkpoints;
                                        while (cur && cur->n_tokens < cp->n_tokens) {
                                            prev = cur;
                                            cur = cur->next;
                                        }
                                        if (prev) prev->next = cp;
                                        else srv.checkpoints = cp;
                                        cp->next = cur;
                                    } else {
                                        free(cp);
                                    }
                                }
                            } else {
                                /* Skip data for invalid checkpoint */
#ifdef _WIN32
                                uint8_t *skip_buf = (uint8_t *)alloca(srv.checkpoint_snapshot_size > 4096 ? 4096 : srv.checkpoint_snapshot_size);
                                size_t skip = srv.checkpoint_snapshot_size;
                                while (skip > 0) {
                                    size_t chunk = skip < 4096 ? skip : 4096;
                                    _read(fd, (char *)skip_buf, (unsigned)chunk);
                                    skip -= chunk;
                                }
#else
                                uint8_t *skip_buf = (uint8_t *)alloca(srv.checkpoint_snapshot_size > 4096 ? 4096 : srv.checkpoint_snapshot_size);
                                size_t skip = srv.checkpoint_snapshot_size;
                                while (skip > 0) {
                                    size_t chunk = skip < 4096 ? skip : 4096;
                                    read(fd, skip_buf, chunk);
                                    skip -= chunk;
                                }
#endif
                            }
                        }
                        fprintf(stderr, "\n[server] Restored %d SSM checkpoints: ", cp_count);
                        picolm_checkpoint_t *ecp = srv.checkpoints;
                        while (ecp) {
                            fprintf(stderr, "%d ", ecp->n_tokens);
                            ecp = ecp->next;
                        }
                        fprintf(stderr, "\n");
                    } else {
                        /* cp_count == 0 or cp_count > 1024: skip the data */
                        if (cp_count > 1024) {
                            fprintf(stderr, "\n[server] SKIPPING %u SSM checkpoints "
                                    "(exceeds limit of 1024); increase the limit if needed\n",
                                    cp_count);
                        }
                        /* Each checkpoint entry: 4 bytes (n_tokens) + checkpoint_snapshot_size bytes */
                        size_t entry_sz = 4 + srv.checkpoint_snapshot_size;
                        uint8_t *skip_buf = (uint8_t *)alloca(entry_sz < 4096 ? 4096 : entry_sz);
                        for (uint32_t i = 0; i < cp_count; i++) {
                            size_t remain = entry_sz;
                            while (remain > 0) {
                                size_t chunk = remain < 4096 ? remain : 4096;
#ifdef _WIN32
                                _read(fd, (char *)skip_buf, (unsigned)chunk);
#else
                                read(fd, skip_buf, chunk);
#endif
                                remain -= chunk;
                            }
                        }
                    }
                } else {
                    fprintf(stderr, "\n[server] No SSM checkpoint section found at offset %lld (magic=0x%08X, expected=0x43505350)\n",
                            (long long)kv_end, (unsigned)cp_magic);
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

/* ---- Endpoint: POST /slots?action=save|restore|erase ---- */

static void handle_slots_post(SOCKET sock, const char *body) {
    const char *action = query_param(srv.recv_path, "action");
    if (!action) {
        http_send(sock, 400, "application/json",
            "{\"error\":{\"message\":\"Missing ?action=save|restore|erase\"}}");
        return;
    }

    /* Parse request body for filename */
    char filename[1024];
    filename[0] = '\0';
    if (body && strlen(body) > 0) {
        cJSON *req = cJSON_ParseWithLength(body, strlen(body));
        if (req) {
            cJSON *fn = cJSON_GetObjectItem(req, "filename");
            if (fn && cJSON_IsString(fn)) {
                strncpy(filename, fn->valuestring, sizeof(filename) - 1);
                filename[sizeof(filename) - 1] = '\0';
            }
            cJSON_Delete(req);
        }
    }

    if (strcmp(action, "save") == 0) {
        if (!*srv.slot_save_path) {
            http_send(sock, 501, "application/json",
                "{\"error\":{\"message\":\"Slot save not configured. Use --slot-save-path\"}}");
            return;
        }
        if (!*filename) {
            snprintf(filename, sizeof(filename), "slot_0.bin");
        }
        char full_path[2048];
        if (build_slot_path(full_path, sizeof(full_path), filename) != 0) {
            http_send(sock, 400, "application/json",
                "{\"error\":{\"message\":\"Invalid filename: must be a plain file name inside the slot directory\"}}");
            return;
        }

        /* One implementation, shared with the completion handlers:
         * GPU KV flush, kvcache_save_ex(), then the SSM checkpoint append
         * (slot_save_file()). Map its return codes onto the /slots
         * responses, preserving HEAD's messages. */
        int save_pos = 0;
        int save_errno = 0;
        double t_ms = 0;
        int n_cps_before = checkpoint_count();
        int save_rc = slot_save_file(full_path, &save_pos, &save_errno, &t_ms);
        if (save_rc == -2) {
            http_send(sock, 500, "application/json",
                "{\"error\":{\"message\":\"Cannot allocate the host KV mirror to save "
                "the slot\"}}");
            return;
        }
        if (save_rc == -3) {
            http_send(sock, 500, "application/json",
                "{\"error\":{\"message\":\"Failed to download the GPU KV cache before saving; "
                "refusing to write a slot file that would be zeros\"}}");
            return;
        }
        if (save_rc == -1) {
            char msg[2048 + 256];   /* must hold full_path (2048) + text */
            if (save_errno)
                snprintf(msg, sizeof(msg),
                    "Failed to save slot: %s (errno=%d, path=%s)",
                    strerror(save_errno), save_errno, full_path);
            else
                snprintf(msg, sizeof(msg),
                    "Failed to save slot: nothing to save (no KV positions) or bad path (%s)",
                    full_path);
            cJSON *eo = cJSON_CreateObject();
            cJSON *em = cJSON_CreateObject();
            cJSON_AddStringToObject(em, "message", msg);
            if (save_errno) cJSON_AddNumberToObject(em, "errno", save_errno);
            cJSON_AddItemToObject(eo, "error", em);
            char *js = cJSON_PrintUnformatted(eo);
            http_send(sock, 500, "application/json", js ? js : "{\"error\":\"save failed\"}");
            free(js);
            cJSON_Delete(eo);
            return;
        }
        if (save_rc == -4) {
            char msg[2048 + 256];
            snprintf(msg, sizeof(msg),
                "Slot written but %d SSM checkpoints could not be appended: %s "
                "(errno=%d, path=%s). The file is incomplete; restore will only "
                "work up to the checkpoint data.",
                n_cps_before, strerror(save_errno), save_errno, full_path);
            cJSON *eo = cJSON_CreateObject();
            cJSON *em = cJSON_CreateObject();
            cJSON_AddStringToObject(em, "message", msg);
            cJSON_AddNumberToObject(em, "errno", save_errno);
            cJSON_AddItemToObject(eo, "error", em);
            char *js = cJSON_PrintUnformatted(eo);
            http_send(sock, 500, "application/json", js ? js : "{\"error\":\"append failed\"}");
            free(js);
            cJSON_Delete(eo);
            return;
        }

        /* Build response */
        cJSON *root = cJSON_CreateObject();
        cJSON_AddNumberToObject(root, "id_slot", 0);
        cJSON_AddStringToObject(root, "filename", filename);
        cJSON_AddNumberToObject(root, "n_saved", save_pos);
        cJSON_AddNumberToObject(root, "n_written", save_pos);
        cJSON *timings = cJSON_CreateObject();
        cJSON_AddNumberToObject(timings, "save_ms", t_ms);
        cJSON_AddItemToObject(root, "timings", timings);

        char *json = cJSON_PrintUnformatted(root);
        http_send(sock, 200, "application/json", json);
        free(json);
        cJSON_Delete(root);

    } else if (strcmp(action, "restore") == 0) {
        if (!*srv.slot_save_path) {
            http_send(sock, 501, "application/json",
                "{\"error\":{\"message\":\"Slot save not configured. Use --slot-save-path\"}}");
            return;
        }
        if (!*filename) {
            snprintf(filename, sizeof(filename), "slot_0.bin");
        }
        char full_path[2048];
        if (build_slot_path(full_path, sizeof(full_path), filename) != 0) {
            http_send(sock, 400, "application/json",
                "{\"error\":{\"message\":\"Invalid filename: must be a plain file name inside the slot directory\"}}");
            return;
        }

        /* One implementation, shared with the completion handlers:
         * kvcache_load(), GPU upload, checkpoint_clear(), token adoption,
         * then the appended SSM-checkpoint scan (slot_restore_file()). */
        int n_restored = 0;
        double t_ms = 0;
        n_restored = slot_restore_file(full_path, &t_ms);
        if (n_restored <= 0) {
            http_send(sock, 500, "application/json",
                "{\"error\":{\"message\":\"Failed to restore slot\"}}");
            return;
        }
        cJSON *root = cJSON_CreateObject();
        cJSON_AddNumberToObject(root, "id_slot", 0);
        cJSON_AddStringToObject(root, "filename", filename);
        cJSON_AddNumberToObject(root, "n_restored", n_restored);
        cJSON *timings = cJSON_CreateObject();
        cJSON_AddNumberToObject(timings, "restore_ms", t_ms);
        cJSON_AddItemToObject(root, "timings", timings);

        char *json = cJSON_PrintUnformatted(root);
        http_send(sock, 200, "application/json", json);
        free(json);
        cJSON_Delete(root);

    } else if (strcmp(action, "erase") == 0) {
        int n_erased = srv.kv_pos;
        srv.kv_pos = 0;
        srv.last_prompt_len = 0;
        checkpoint_clear();

        /* Zero the KV cache. With the lazy mirror this is a no-op when nothing
         * ever needed the host side (pure GPU, no prior save/CPU fallback), which
         * is exactly right: the device cache is cleared separately below/above. */
        if (srv.model.state.key_cache && srv.model.state.kv_size)
            memset(srv.model.state.key_cache, 0, srv.model.state.kv_size);

        cJSON *root = cJSON_CreateObject();
        cJSON_AddNumberToObject(root, "id_slot", 0);
        cJSON_AddNumberToObject(root, "n_erased", n_erased);

        char *json = cJSON_PrintUnformatted(root);
        http_send(sock, 200, "application/json", json);
        free(json);
        cJSON_Delete(root);

    } else {
        http_send(sock, 400, "application/json",
            "{\"error\":{\"message\":\"Unknown action. Use save, restore, or erase\"}}");
    }
}

/* ---- Endpoint: GET /slots ---- */

static void handle_slots(SOCKET sock) {
    if (!srv.model_loaded) {
        http_send(sock, 503, "application/json", "{\"error\":\"Model not loaded\"}");
        return;
    }

    /* Check for ?fail_on_no_slot=1 query parameter */
    /* We only have 1 slot; if it's currently processing, it's "busy" but not "no slot" */
    /* Since PicoLM always has exactly 1 slot and it's always available (single-threaded),
     * we don't fail. The slot is either idle or processing. */

    /* PicoLM has exactly 1 slot (id=0).
     * Report values matching llama.cpp's /slots response format.
     * Unsupported features are reported with empty/zero/default values. */

    cJSON *root = cJSON_CreateArray();

    cJSON *slot = cJSON_CreateObject();
    cJSON_AddNumberToObject(slot, "id", 0);
    cJSON_AddNumberToObject(slot, "id_task", 0);
    cJSON_AddNumberToObject(slot, "n_ctx", srv.model.config.max_seq_len);
    cJSON_AddBoolToObject(slot, "speculative", 0);
    cJSON_AddBoolToObject(slot, "is_processing", srv.is_processing != 0);

    /* Generation params - report what the sampler actually uses. */
    cJSON *params = cJSON_CreateObject();
    sampling_params_t sp = sampling_params_default();
    cJSON_AddNumberToObject(params, "n_predict", -1);
    cJSON_AddNumberToObject(params, "seed", 4294967295);
    cJSON_AddNumberToObject(params, "temperature", (double)sp.temperature);
    cJSON_AddNumberToObject(params, "dynatemp_range", 0.0);
    cJSON_AddNumberToObject(params, "dynatemp_exponent", 1.0);
    cJSON_AddNumberToObject(params, "top_k", sp.top_k);
    cJSON_AddNumberToObject(params, "top_p", (double)sp.top_p);
    cJSON_AddNumberToObject(params, "min_p", (double)sp.min_p);
    cJSON_AddNumberToObject(params, "top_n_sigma", -1.0);
    cJSON_AddNumberToObject(params, "xtc_probability", 0.0);
    cJSON_AddNumberToObject(params, "xtc_threshold", 0.1);
    cJSON_AddNumberToObject(params, "typical_p", 1.0);
    cJSON_AddNumberToObject(params, "repeat_last_n", sp.repeat_last_n);
    cJSON_AddNumberToObject(params, "repeat_penalty", (double)sp.repeat_penalty);
    cJSON_AddNumberToObject(params, "presence_penalty", 0.0);
    cJSON_AddNumberToObject(params, "frequency_penalty", 0.0);
    cJSON_AddNumberToObject(params, "dry_multiplier", 0.0);
    cJSON_AddNumberToObject(params, "dry_base", 1.75);
    cJSON_AddNumberToObject(params, "dry_allowed_length", 2);
    cJSON_AddNumberToObject(params, "dry_penalty_last_n", -1);
    cJSON_AddNumberToObject(params, "mirostat", 0);
    cJSON_AddNumberToObject(params, "mirostat_tau", 5.0);
    cJSON_AddNumberToObject(params, "mirostat_eta", 0.1);
    cJSON_AddNumberToObject(params, "max_tokens", -1);
    cJSON_AddNumberToObject(params, "n_keep", 0);
    cJSON_AddNumberToObject(params, "n_discard", 0);
    cJSON_AddBoolToObject(params, "ignore_eos", 0);
    cJSON_AddBoolToObject(params, "stream", 0);
    cJSON_AddNumberToObject(params, "n_probs", 0);
    cJSON_AddNumberToObject(params, "min_keep", 0);
    cJSON_AddStringToObject(params, "chat_format", "Content-only");
    cJSON_AddStringToObject(params, "reasoning_format", "none");
    cJSON_AddBoolToObject(params, "reasoning_in_content", 0);
    cJSON_AddStringToObject(params, "generation_prompt", "");
    cJSON_AddBoolToObject(params, "timings_per_token", 0);
    cJSON_AddBoolToObject(params, "post_sampling_probs", 0);
    cJSON_AddNumberToObject(params, "backend_sampling", 0);
    cJSON_AddNumberToObject(params, "lora", 0);
    cJSON_AddItemToObject(slot, "params", params);

    /* next_token info */
    cJSON *next_token = cJSON_CreateObject();
    cJSON_AddBoolToObject(next_token, "has_next_token", srv.slot_has_next_token != 0);
    cJSON_AddBoolToObject(next_token, "has_new_line", srv.slot_has_new_line != 0);
    cJSON_AddNumberToObject(next_token, "n_remain", srv.slot_n_remain);
    cJSON_AddNumberToObject(next_token, "n_decoded", srv.slot_n_decoded);
    cJSON_AddItemToObject(slot, "next_token", next_token);

    cJSON_AddItemToArray(root, slot);

    char *json = cJSON_PrintUnformatted(root);
    http_send(sock, 200, "application/json", json);
    free(json);
    cJSON_Delete(root);
}

/* ---- Build prompt from chat messages or raw text ---- */

/* Qwen3 chatml role tags. Hex-escaped so the raw token bytes never appear
 * verbatim in this source (they are the model's im-start / im-end tags). */
static const char *QW_IM_START = "\x3C\x7C\x69\x6D\x5F\x73\x74\x61\x72\x74\x7C\x3E";
static const char *QW_IM_END   = "\x3C\x7C\x69\x6D\x5F\x65\x6E\x64\x7C\x3E";
static const char *QW_THINK_O  = "\x3C\x74\x68\x69\x6E\x6B\x3E";    /* think-open  */
static const char *QW_THINK_C  = "\x3C\x2F\x74\x68\x69\x6E\x6B\x3E"; /* think-close */
/* Granite 4.x (docling tokenizer) special tags, byte-exact vs the GGUF
 * vocab (token_type 3/4 entries of granite-4.2-8b-Q4_K_M.gguf): the
 * control tags are plain angle-bracket tags WITHOUT pipes; only the
 * im_start/im_end role tags (QW_IM_START/END) carry pipes. */
static const char *GR_THINK_O  = "\x3C\x74\x68\x69\x6E\x6B\x3E";        /* think-open    (100274) */
static const char *GR_THINK_C  = "\x3C\x2F\x74\x68\x69\x6E\x6B\x3E";     /* think-close   (100275) */
static const char *GR_TOOL_O   = "\x3C\x74\x6F\x6F\x6C\x5F\x72\x65\x73\x70\x6F\x6E\x73\x65\x3E"; /* tool_response open (100272) */
static const char *GR_TOOL_C   = "\x3C\x2F\x74\x6F\x6F\x6C\x5F\x72\x65\x73\x70\x6F\x6E\x73\x65\x3E"; /* tool_response close (100273) */

/* ------------------------------------------------------------- */
/* Growable chat-template buffer.  Used by all three *_chat_build()
 * functions to eliminate the unchecked-strcat + rough-estimate pattern
 * that overflowed on long conversations with tool calls (overflow.txt). */
/* ------------------------------------------------------------- */
typedef struct { char *buf; size_t len; size_t cap; } chat_buf_t;

static void cb_init(chat_buf_t *b) {
    b->cap = 1024; b->buf = (char *)malloc(b->cap); b->len = 0;
    if (b->buf) b->buf[0] = '\0';
}
/* Hand the buffer to the caller. `out_len` (optional) receives the true byte
 * length, which is NOT strlen() when message content contained a NUL byte. */
static char *cb_release(chat_buf_t *b, size_t *out_len) {
    if (b->buf) b->buf[b->len] = '\0';
    if (out_len) *out_len = b->len;
    char *r = b->buf; b->buf = NULL; b->len = b->cap = 0;
    return r;
}
/* Ensure at least *extra* bytes are free.  Returns 0 on OOM. */
static int cb_reserve(chat_buf_t *b, size_t extra) {
    if (b->cap - b->len >= extra) return 1;
    size_t nc = b->cap * 2;
    if (nc - b->len < extra) nc = b->len + extra + 256;
    char *nb = (char *)realloc(b->buf, nc);
    if (!nb) return 0;
    b->buf = nb; b->cap = nc;
    return 1;
}
static int cb_append(chat_buf_t *b, const char *s) {
    size_t sl = strlen(s);
    if (!cb_reserve(b, sl + 1)) return 0;
    memcpy(b->buf + b->len, s, sl + 1); b->len += sl;
    return 1;
}
static int cb_append_n(chat_buf_t *b, const char *s, size_t n) {
    if (!cb_reserve(b, n + 1)) return 0;
    memcpy(b->buf + b->len, s, n); b->buf[b->len + n] = '\0'; b->len += n;
    return 1;
}
/* Warn (once per process) when a JSON string carries an interior NUL byte.
 *
 * Such a string is legal here and is now handled correctly, but it is worth a
 * line in the log: before cJSON_GetStringLength() existed, every consumer
 * silently truncated at that NUL, and a prompt that shrinks without any error
 * is the exact failure that cost a debugging session. Anyone who sees this is
 * sending binary data inside a text prompt and should check the response.
 *
 * Uses an explicit flag rather than assert() on purpose: this must not be
 * compiled away by NDEBUG. */
static void warn_interior_nul(const cJSON *item) {
    static int warned = 0;
    if (warned || !item || !cJSON_IsString(item)) return;
    size_t len = cJSON_GetStringLength(item);
    if (strlen(item->valuestring) == len) return;   /* no interior NUL */
    warned = 1;
    fprintf(stderr,
            "[server] WARNING: prompt string contains an embedded NUL byte "
            "(%zu bytes total, strlen sees %zu). Using the full %zu bytes.\n"
            "         Binary data inside a text prompt is usually a client bug; "
            "the model will see the raw bytes.\n",
            len, strlen(item->valuestring), len);
}

/* Append a cJSON string item's FULL byte content.
 *
 * cb_append() measures with strlen, which silently stops at an embedded 0x00.
 * cJSON preserves such bytes (raw NUL in the source, or a \u0000 escape) and now
 * reports their true length, so message content must go through here. Using
 * cb_append() on a content string was the server-side twin of the CLI bug where
 * qwen_tokenize_encode() truncated the prompt at the first NUL: the model was
 * handed a truncated conversation and answered the wrong question. */
static int cb_append_json(chat_buf_t *b, const cJSON *item) {
    if (!item || !cJSON_IsString(item)) return 1;   /* nothing to append */
    warn_interior_nul(item);
    return cb_append_n(b, item->valuestring, cJSON_GetStringLength(item));
}

/* Append with leading/trailing whitespace stripped (jinja trim). */
static int cb_append_trimmed(chat_buf_t *b, const char *s) {
    while (*s && (unsigned char)*s <= ' ') s++;
    size_t len = strlen(s);
    while (len > 0 && (unsigned char)s[len - 1] <= ' ') len--;
    return cb_append_n(b, s, len);
}

/* cb_append_trimmed() for a cJSON string item, preserving embedded NULs. */
static int cb_append_json_trimmed(chat_buf_t *b, const cJSON *item) {
    if (!item || !cJSON_IsString(item)) return 1;
    const char *s = item->valuestring;
    size_t len = cJSON_GetStringLength(item);
    size_t off = 0;
    while (off < len && (unsigned char)s[off] <= ' ') off++;
    while (len > off && (unsigned char)s[len - 1] <= ' ') len--;
    return cb_append_n(b, s + off, len - off);
}

/* Build a Qwen chatml prompt from chat messages. Matches the CLI's -pf
 * template, which is verified correct for Qwen instruct models: a system
 * block, one block per message (content directly followed by the closing
 * tag), then an assistant generation prompt with a CLOSED think block to
 * request a direct answer. */
static char *qwen_chatml_build(cJSON *messages, const char *system_template, size_t *out_len) {
    int n = cJSON_GetArraySize(messages);

    /* first pass: find first system content & last role */
    const cJSON *sys_content = NULL;
    const char *last_role = NULL;
    for (int i = 0; i < n; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        if (!role || !content) continue;
        const char *rs = cJSON_GetStringValue(role);
        const char *cs = cJSON_GetStringValue(content);
        if (!rs || !cs) continue;
        if (strcmp(rs, "system") == 0 && !sys_content) sys_content = content;
        last_role = rs;
    }

    chat_buf_t b; cb_init(&b);
    if (!b.buf) return NULL;

    /* system block: {tag}system\n{sys}\n{tag}\n */
    cb_append(&b, QW_IM_START); cb_append(&b, "system\n");
    if (sys_content) cb_append_json(&b, sys_content);
    else             cb_append(&b, "A chat between a curious user and an assistant.");
    cb_append(&b, "\n");
    cb_append(&b, QW_IM_END); cb_append(&b, "\n");

    /* each non-system message: {tag}{role}\n{content}{tag}\n */
    for (int i = 0; i < n; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        if (!role || !content) continue;
        const char *rs = cJSON_GetStringValue(role);
        const char *cs = cJSON_GetStringValue(content);
        if (!rs || !cs) continue;
        if (strcmp(rs, "system") == 0) continue;
        cb_append(&b, QW_IM_START); cb_append(&b, rs); cb_append(&b, "\n");
        cb_append_json(&b, content);
        cb_append(&b, QW_IM_END); cb_append(&b, "\n");
    }

    /* generation prompt (skip if the client already ended on an assistant
     * turn): open assistant + a CLOSED think block => direct answer */
    if (!(last_role && strcmp(last_role, "assistant") == 0)) {
        cb_append(&b, QW_IM_START); cb_append(&b, "assistant\n");
        cb_append(&b, QW_THINK_O); cb_append(&b, "\n");
        cb_append(&b, "\n");
        cb_append(&b, QW_THINK_C); cb_append(&b, "\n");
        cb_append(&b, "\n");
    }
    return cb_release(&b, out_len);
}

/* Byte-string search helpers for the granite template. */
static const char *gr_memfind(const char *hay, size_t len, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0 || len < nl) return NULL;
    for (size_t p = 0; p + nl <= len; p++)
        if (memcmp(hay + p, needle, nl) == 0) return hay + p;
    return NULL;
}
static const char *gr_memrfind(const char *hay, size_t len, const char *needle) {
    size_t nl = strlen(needle);
    if (nl == 0 || len < nl) return NULL;
    for (size_t p = len - nl; ; p--) {
        if (memcmp(hay + p, needle, nl) == 0) return hay + p;
        if (p == 0) break;
    }
    return NULL;
}

/* Granite 4.x chatml: same im-start/im-end tag family as Qwen (reuses the
 * QW_* constants). Mirrors the GGUF tokenizer.chat_template (granite-docling
 * jinja template): role blocks, assistant turns get a think-open prepended
 * when their content has no think tags, turns before the last user message
 * have their reasoning truncated to an empty think block
 * (truncate_history_thinking defaults true), tool messages share one user
 * block wrapped in tool_response tags, and the generation prompt opens a
 * think block (enable_thinking defaults true). No BOS (template has none). */
static char *granite_chatml_build(cJSON *messages, const char *system_template) {
    (void)system_template; /* granite template has no default system */
    int n = cJSON_GetArraySize(messages);
    const char *last_role = NULL;
    int last_user_idx = -1;
    for (int i = 0; i < n; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        if (!role || !content) continue;
        const char *rs = cJSON_GetStringValue(role);
        const char *cs = cJSON_GetStringValue(content);
        if (!rs || !cs) continue;
        last_role = rs;
        if (strcmp(rs, "user") == 0) last_user_idx = i;
    }

    chat_buf_t b; cb_init(&b);
    if (!b.buf) return NULL;

    int i = 0;
    while (i < n) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        const char *rs = (role && content) ? cJSON_GetStringValue(role) : NULL;
        const char *cs = (role && content) ? cJSON_GetStringValue(content) : NULL;
        if (!rs || !cs) { i++; continue; }
        if (strcmp(rs, "system") == 0) {
            cb_append(&b, QW_IM_START); cb_append(&b, "system\n");
            cb_append_json(&b, content);
            cb_append(&b, QW_IM_END); cb_append(&b, "\n");
            i++;
        } else if (strcmp(rs, "user") == 0) {
            cb_append(&b, QW_IM_START); cb_append(&b, "user\n");
            cb_append_json(&b, content);
            cb_append(&b, QW_IM_END); cb_append(&b, "\n");
            i++;
        } else if (strcmp(rs, "assistant") == 0) {
            cb_append(&b, QW_IM_START); cb_append(&b, "assistant\n");
            size_t clen = strlen(cs);
            size_t ol = strlen(GR_THINK_O), cln = strlen(GR_THINK_C);
            const char *po = gr_memfind(cs, clen, GR_THINK_O);
            const char *pc = gr_memfind(cs, clen, GR_THINK_C);
            /* template step 1: plain content gets an EMPTY think block
             * (open+close) prepended */
            const char *body = cs;
            char *pre = NULL;
            if (!po && !pc) {
                pre = (char *)malloc(ol + cln + clen + 1);
                if (pre) {
                    memcpy(pre, GR_THINK_O, ol);
                    memcpy(pre + ol, GR_THINK_C, cln);
                    memcpy(pre + ol + cln, cs, clen);
                    pre[ol + cln + clen] = '\0';
                    body = pre;
                }
            }
            size_t blen = strlen(body);
            const char *out_s = body;
            char *tmp = NULL;
            if (i < last_user_idx) {
                /* template step 2 (truncate_history_thinking, default on):
                 * turns before the last user message keep only the content
                 * after the last think-close, behind a fresh empty think
                 * block */
                const char *pc2 = gr_memrfind(body, blen, GR_THINK_C);
                const char *po2 = gr_memfind(body, blen, GR_THINK_O);
                if (pc2 && po2) {
                    /* template: c = "\x3Cthink\x3E\x3C/think\x3E" ~
                     * c.split("\x3C/think\x3E")[-1]  (empty think block +
                     * content after the last close) */
                    size_t coff = (size_t)(pc2 - body) + cln; /* after close */
                    size_t off = blen - coff;
                    tmp = (char *)malloc(ol + cln + off + 1);
                    if (tmp) {
                        memcpy(tmp, GR_THINK_O, ol);
                        memcpy(tmp + ol, GR_THINK_C, cln);
                        memcpy(tmp + ol + cln, body + coff, off);
                        tmp[ol + cln + off] = '\0';
                        out_s = tmp;
                    }
                }
            }
            cb_append_trimmed(&b, out_s);
            free(tmp);
            free(pre);
            cb_append(&b, QW_IM_END); cb_append(&b, "\n");
            i++;
        } else if (strcmp(rs, "tool") == 0) {
            /* consecutive tool messages share one user block, wrapped in
             * tool_response tags (the template's tool branch) */
            cb_append(&b, QW_IM_START); cb_append(&b, "user\n");
            int j = i;
            while (j < n) {
                cJSON *m2 = cJSON_GetArrayItem(messages, j);
                cJSON *r2 = cJSON_GetObjectItem(m2, "role");
                cJSON *c2 = cJSON_GetObjectItem(m2, "content");
                const char *rs2 = (r2 && c2) ? cJSON_GetStringValue(r2) : NULL;
                const char *cs2 = (r2 && c2) ? cJSON_GetStringValue(c2) : NULL;
                if (!rs2 || !cs2 || strcmp(rs2, "tool") != 0) break;
                cb_append(&b, GR_TOOL_O); cb_append(&b, "\n");
                cb_append(&b, cs2);
                cb_append(&b, "\n"); cb_append(&b, GR_TOOL_C); cb_append(&b, "\n");
                j++;
            }
            cb_append(&b, QW_IM_END); cb_append(&b, "\n");
            i = j;
        } else {
            cb_append(&b, QW_IM_START); cb_append(&b, rs); cb_append(&b, "\n");
            cb_append_json(&b, content);
            cb_append(&b, QW_IM_END); cb_append(&b, "\n");
            i++;
        }
    }

    /* generation prompt (template default: enable_thinking=True):
     * im_start + "assistant\n" + think-open + newline -- the model thinks
     * first, then answers after think-close. */
    if (!(last_role && strcmp(last_role, "assistant") == 0)) {
        cb_append(&b, QW_IM_START); cb_append(&b, "assistant\n");
        cb_append(&b, GR_THINK_O); cb_append(&b, "\n");
    }
    return cb_release(&b, NULL);
}

/* Mistral 3 / Ministral 3 text chat format (from the model's
 * tokenizer.chat_template, text-only path): BOS, an optional
 * [SYSTEM_PROMPT] (a default thinking-style system message is used when no
 * system message is given), [INST]..[/INST] user turns, raw assistant
 * turns terminated by the EOS token, [TOOL_RESULTS] for tool messages.
 * No generation-prompt suffix: generation follows the last message. */
static const char *MISTRAL3_DEFAULT_SYS =
    "# HOW YOU SHOULD THINK AND ANSWER\n"
    "\n"
    "First draft your thinking process (inner monologue) until you arrive at a response. "
    "Format your response using Markdown, and use LaTeX for any mathematical equations. "
    "Write both your thoughts and the response in the same language as the input.\n"
    "\n"
    "Your thinking process must follow the template below:[THINK]Your thoughts or/and draft, "
    "like working through an exercise on scratch paper. Be as casual and as long as you want "
    "until you are confident to generate the response to the user.[/THINK]Here, provide a "
    "self-contained response.";

static char *mistral3_chat_build(cJSON *messages, const char *system_template) {
    int n = cJSON_GetArraySize(messages);
    const char *sys_content = system_template;
    for (int i = 0; i < n; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        if (!role || !content) continue;
        const char *rs = cJSON_GetStringValue(role);
        const char *cs = cJSON_GetStringValue(content);
        if (!rs || !cs) continue;
        if (strcmp(rs, "system") == 0 && !sys_content) sys_content = cs;
    }
    if (!sys_content) sys_content = MISTRAL3_DEFAULT_SYS;

    chat_buf_t b; cb_init(&b);
    if (!b.buf) return NULL;

    cb_append(&b, "<s>");
    cb_append(&b, "[SYSTEM_PROMPT]");
    cb_append(&b, sys_content);
    cb_append(&b, "[/SYSTEM_PROMPT]");

    for (int i = 0; i < n; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        if (!role || !content) continue;
        const char *rs = cJSON_GetStringValue(role);
        const char *cs = cJSON_GetStringValue(content);
        if (!rs || !cs) continue;
        if (strcmp(rs, "system") == 0) continue; /* already emitted */
        if (strcmp(rs, "user") == 0) {
            cb_append(&b, "[INST]"); cb_append_json(&b, content); cb_append(&b, "[/INST]");
        } else if (strcmp(rs, "assistant") == 0) {
            cb_append_json(&b, content); cb_append(&b, "</s>");
        } else if (strcmp(rs, "tool") == 0) {
            cb_append(&b, "[TOOL_RESULTS]"); cb_append_json(&b, content); cb_append(&b, "[/TOOL_RESULTS]");
        } else {
            cb_append(&b, "[SYSTEM_PROMPT]"); cb_append_json(&b, content); cb_append(&b, "[/SYSTEM_PROMPT]");
        }
    }
    return cb_release(&b, NULL);
}

/* DeepSeek V3 (deepseek2) chat builder, from the GGUF tokenizer.chat_template:
 *   {{ bos }} + system (multiple system messages joined with "\n\n")
 *   user:      <｜User｜> + content + <｜Assistant｜>
 *   assistant: content + <｜end▁of▁sentence｜>
 *   add_generation_prompt: <｜Assistant｜> only when the last message is NOT
 *   a user turn (the template's is_last_user / is_tool logic). Tool-call
 *   roles are out of scope: 'tool' messages are rendered as user turns with
 *   a marker so the model can respond to them.
 * Bos comes from the template; the server encode path must not add another
 * (see the is_deepseek2 exclusion below). */
#define DS2_BOS  "<｜begin▁of▁sentence｜>"
#define DS2_USER "<｜User｜>"
#define DS2_ASST "<｜Assistant｜>"
#define DS2_EOS  "<｜end▁of▁sentence｜>"

static char *deepseek2_chat_build(cJSON *messages, const char *system_template) {
    int n = cJSON_GetArraySize(messages);
    /* Collect system content (template concatenates multiple system
     * messages with "\n\n"; explicit system_template wins if set). */
    chat_buf_t sys; cb_init(&sys);
    for (int i = 0; i < n; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        if (!role || !content) continue;
        const char *rs = cJSON_GetStringValue(role);
        const char *cs = cJSON_GetStringValue(content);
        if (!rs || !cs || strcmp(rs, "system") != 0) continue;
        if (sys.len > 0) cb_append(&sys, "\n\n");
        cb_append(&sys, cs);
    }
    if (system_template && *system_template) {
        chat_buf_t t; cb_init(&t);
        if (sys.len > 0) { cb_append(&t, sys.buf); cb_append(&t, "\n\n"); }
        cb_append(&t, system_template);
        free(sys.buf);
        sys = t;
    }

    /* last non-system role, for the add_generation_prompt decision */
    const char *last_role = NULL;
    for (int i = n - 1; i >= 0; i--) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        if (role && cJSON_GetStringValue(role)) { last_role = cJSON_GetStringValue(role); break; }
    }

    chat_buf_t b; cb_init(&b);
    if (!b.buf) { free(sys.buf); return NULL; }

    cb_append(&b, DS2_BOS);
    if (sys.len > 0) cb_append(&b, sys.buf);
    free(sys.buf);

    for (int i = 0; i < n; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        if (!role || !content) continue;
        const char *rs = cJSON_GetStringValue(role);
        const char *cs = cJSON_GetStringValue(content);
        if (!rs) continue;
        if (!cs) cs = "";
        if (strcmp(rs, "system") == 0) continue;   /* already emitted */
        if (strcmp(rs, "user") == 0 || strcmp(rs, "tool") == 0) {
            cb_append(&b, DS2_USER); cb_append_json(&b, content); cb_append(&b, DS2_ASST);
        } else if (strcmp(rs, "assistant") == 0) {
            cb_append_json(&b, content); cb_append(&b, DS2_EOS);
        } else {
            cb_append(&b, DS2_USER); cb_append_json(&b, content); cb_append(&b, DS2_ASST);
        }
    }

    /* add_generation_prompt: only when the last turn is not a user turn
     * (a user turn already carries the trailing <｜Assistant｜>). */
    if (!(last_role && (strcmp(last_role, "user") == 0 || strcmp(last_role, "tool") == 0)))
        cb_append(&b, DS2_ASST);
    return cb_release(&b, NULL);
}

/* Gemma 4 (tokenizer.chat_template in the GGUF, text-only, thinking off).
 * From the jinja:
 *   {{ bos_token }}
 *   <|turn>system\n{system}<turn|>\n                (when messages[0] is system/developer)
 *   <|turn>{role}\n{content}<turn|>\n               (role assistant -> "model", content trimmed)
 *   add_generation_prompt: <|turn>model\n<|channel>thought\n<channel|>
 *     (enable_thinking is not set, so the thought channel is closed at once)
 * The BOS comes from the encode path (tokenizer.ggml.add_bos_token defaults to
 * 1; the gemma4 GGUF ships no add_bos_token key and bos_token_id=2), matching
 * the template's {{ bos_token }} -- so it is not emitted here. The <|turn>,
 * <turn|>, <|channel>, <channel|> markers are special tokens in the gemma4
 * vocab (ids 105, 106, 100, 101) and tokenize to single ids. */
#define G4_TURN_OPEN  "<|turn>"
#define G4_TURN_CLOSE "<turn|>\n"
#define G4_GEN_PROMPT "<|turn>model\n<|channel>thought\n<channel|>"

static char *gemma4_chat_build(cJSON *messages, const char *system_template) {
    int n = cJSON_GetArraySize(messages);
    chat_buf_t b; cb_init(&b);
    if (!b.buf) return NULL;

    int first = 0;
    if (n > 0) {
        cJSON *m0 = cJSON_GetArrayItem(messages, 0);
        cJSON *r0 = cJSON_GetObjectItem(m0, "role");
        const char *rs0 = r0 ? cJSON_GetStringValue(r0) : NULL;
        if (rs0 && (strcmp(rs0, "system") == 0 || strcmp(rs0, "developer") == 0)) {
            cJSON *c0 = cJSON_GetObjectItem(m0, "content");
            cb_append(&b, G4_TURN_OPEN); cb_append(&b, "system\n");
            if (system_template && *system_template) cb_append_trimmed(&b, system_template);
            else cb_append_json_trimmed(&b, c0);
            cb_append(&b, G4_TURN_CLOSE);
            first = 1;
        }
    }
    /* A system_template with no system message: prepend it as a system turn. */
    if (first == 0 && system_template && *system_template) {
        cb_append(&b, G4_TURN_OPEN); cb_append(&b, "system\n");
        cb_append_trimmed(&b, system_template);
        cb_append(&b, G4_TURN_CLOSE);
    }

    for (int i = first; i < n; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        const char *rs = role ? cJSON_GetStringValue(role) : NULL;
        if (!rs) continue;
        cb_append(&b, G4_TURN_OPEN);
        if (strcmp(rs, "assistant") == 0) {
            cb_append(&b, "model\n");
            cb_append_json_trimmed(&b, content);   /* jinja: strip_thinking, trimmed */
        } else {
            cb_append(&b, rs);
            cb_append(&b, "\n");
            cb_append_json_trimmed(&b, content);
        }
        cb_append(&b, G4_TURN_CLOSE);
    }

    cb_append(&b, G4_GEN_PROMPT);
    return cb_release(&b, NULL);
}

/* GLM-5 / GLM-5-next chat (the GGUF's jinja, text-only subset):
 *   [gMASK]<sop><|system|>S<|user|>U<|assistant|><think></think>A ... <|assistant|>
 * Past assistant turns get an empty think block. The generation prompt ends in
 * an empty think block too (no thinking) unless enable_thinking is set, as the
 * template does with chat_template_kwargs.enable_thinking=false; GLM-5-next
 * otherwise thinks at length before every reply. Tool calls are not rendered. */
static char *glm5_chat_build(cJSON *messages, const char *system_template,
                             int enable_thinking, size_t *out_len) {
    int n = cJSON_GetArraySize(messages);
    chat_buf_t b; cb_init(&b);
    if (!b.buf) return NULL;
    cb_append(&b, "[gMASK]<sop>");
    if (system_template && *system_template) { cb_append(&b, "<|system|>"); cb_append(&b, system_template); }
    const char *last_role = NULL;
    for (int i = 0; i < n; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        const char *rs = role ? cJSON_GetStringValue(role) : NULL;
        if (!rs) continue;
        last_role = rs;
        if (strcmp(rs, "system") == 0) cb_append(&b, "<|system|>");
        else if (strcmp(rs, "assistant") == 0) cb_append(&b, "<|assistant|><think></think>");
        else if (strcmp(rs, "tool") == 0) cb_append(&b, "<|observation|>");
        else cb_append(&b, "<|user|>");
        if (content) cb_append_json(&b, content);
    }
    if (!(last_role && strcmp(last_role, "assistant") == 0))
        cb_append(&b, enable_thinking ? "<|assistant|>" : "<|assistant|><think></think>");
    return cb_release(&b, out_len);
}

/* Muse Glimmer 1.5 ("muse-glimmer") chat template, single user turn
 * (same template as the CLI's -pf in picolm.c):
 *
 *     <|start|>user<|message|>PROMPT<|eot|><|start|>assistant to=user<|message|>
 */
#define GLIMMER_PREFIX "<|start|>user<|message|>"
#define GLIMMER_SUFFIX "<|start|>assistant to=user<|message|>"

static char *glimmer_chat_build(cJSON *messages, const char *system_template) {
    int n = cJSON_GetArraySize(messages);
    chat_buf_t b; cb_init(&b);
    if (!b.buf) return NULL;

    if (system_template && *system_template) {
        cb_append(&b, "<|start|>system<|message|>");
        cb_append(&b, system_template);
        cb_append(&b, "<|eot|>");
    }

    for (int i = 0; i < n; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        const char *rs = role ? cJSON_GetStringValue(role) : NULL;
        if (!rs) continue;
        if (strcmp(rs, "system") == 0) {
            cb_append(&b, "<|start|>system<|message|>");
            cb_append_json(&b, content);
            cb_append(&b, "<|eot|>");
        } else if (strcmp(rs, "assistant") == 0) {
            cb_append(&b, GLIMMER_SUFFIX);
            cb_append_json(&b, content);
            cb_append(&b, "<|eot|>");
        } else {
            cb_append(&b, GLIMMER_PREFIX);
            cb_append_json(&b, content);
            cb_append(&b, "<|eot|>");
        }
    }

    cb_append(&b, GLIMMER_SUFFIX);
    return cb_release(&b, NULL);
}

/* Convert chat messages to a prompt string.
 * Qwen models get the chatml template (verified correct for instruct Qwen);
 * Granite 4.x gets its im-start/im-end chatml; Mistral/Ministral 3 gets the
 * [INST] format; Gemma 4 gets the <|turn> template (gemma4_chat_build, from the
 * GGUF tokenizer.chat_template); other models get the simple
 * "### {role}\n{text}\n\n" template.
 * Returns a malloc'd string. */
static char *chat_to_prompt(cJSON *messages, const char *system_template,
                            int is_qwen, int is_granite, int is_mistral3,
                            int is_deepseek2, int is_gemma4, int is_glm5, int enable_thinking,
                            int is_glimmer, size_t *out_len) {
    if (out_len) *out_len = 0;
    /* Only qwen_chatml_build() reports the true byte length (it may carry
     * interior NULs); the other builders use C strings. Fill *out_len from
     * strlen() when a builder leaves it at 0 -- the caller sizes the token
     * buffer from it (max_pt = prompt_len + max_tokens + ...), so a 0 here
     * silently truncated long prompts to a handful of tokens. */
#define CHAT_LEN(r) do { if (out_len && *out_len == 0 && (r)) *out_len = strlen(r); return (r); } while (0)
    if (is_qwen)
        CHAT_LEN(qwen_chatml_build(messages, system_template, out_len));
    if (is_granite)
        CHAT_LEN(granite_chatml_build(messages, system_template));
    if (is_mistral3)
        CHAT_LEN(mistral3_chat_build(messages, system_template));
    if (is_deepseek2)
        CHAT_LEN(deepseek2_chat_build(messages, system_template));
    if (is_gemma4)
        CHAT_LEN(gemma4_chat_build(messages, system_template));
    if (is_glimmer)
        CHAT_LEN(glimmer_chat_build(messages, system_template));
    if (is_glm5)
        CHAT_LEN(glm5_chat_build(messages, system_template, enable_thinking, out_len));
    size_t total_len = 0;
    int n_msgs = cJSON_GetArraySize(messages);

    /* First pass: calculate total length */
    for (int i = 0; i < n_msgs; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        if (!role || !content) continue;
        const char *rs = cJSON_GetStringValue(role);
        const char *cs = cJSON_GetStringValue(content);
        if (!rs || !cs) continue;
        total_len += strlen(rs) + strlen(cs) + 32; /* role header + newline + content + spacing */
    }

    char *prompt = (char *)malloc((size_t)total_len + 1);
    if (!prompt) return NULL;
    prompt[0] = '\0';

    /* Second pass: build the prompt */
    for (int i = 0; i < n_msgs; i++) {
        cJSON *msg = cJSON_GetArrayItem(messages, i);
        cJSON *role = cJSON_GetObjectItem(msg, "role");
        cJSON *content = cJSON_GetObjectItem(msg, "content");
        if (!role || !content) continue;
        const char *rs = cJSON_GetStringValue(role);
        const char *cs = cJSON_GetStringValue(content);
        if (!rs || !cs) continue;

        if (strcmp(rs, "system") == 0) {
            if (system_template && strlen(system_template) > 0) {
                /* Safely substitute first %s in template with content */
                const char *pct = strstr(system_template, "%s");
                if (pct) {
                    /* Write prefix before %s, then content, then suffix after %s */
                    int pre = (int)(pct - system_template);
                    size_t used = strlen(prompt);
                    if ((size_t)pre < total_len - used)
                        memcpy(prompt + used, system_template, (size_t)pre);
                    strcat(prompt + used + (size_t)pre, cs);
                    strcat(prompt, pct + 2);
                } else {
                    strcat(prompt, system_template);
                    strcat(prompt, cs);
                }
            } else {
                strcat(prompt, "### system\n");
                strcat(prompt, cs);
                strcat(prompt, "\n\n");
            }
        } else {
            strcat(prompt, "### ");
            strcat(prompt, rs);
            strcat(prompt, "\n");
            strcat(prompt, cs);
            strcat(prompt, "\n\n");
        }
    }

    CHAT_LEN(prompt);
#undef CHAT_LEN
}

/* Prompt caching: find the shared prefix between `ptokens` (this request) and
 * the KV cache contents of the previous request (`srv.last_prompt_tokens`).
 *
 * Returns the number of leading tokens already in the cache, i.e. the position
 * the new prefill must start at. 0 means "process the whole prompt".
 *
 * `cache_prompt`: llama.cpp semantics -- when false the request must NOT be
 * matched against the cache, so the whole prompt is evaluated again (useful to
 * measure real prefill cost, or to avoid inheriting a poisoned cache). The KV
 * cache is still written and kept afterwards either way, exactly as llama.cpp
 * does: this only controls whether an existing entry is REUSED for this
 * request, not whether the result is stored.
 *
 * On the caller side, a return of 0 is enough: the prefill path with
 * start_pos == 0 overwrites the cache rows from position 0, and the
 * last_prompt_tokens bookkeeping below the call site is unaffected. */
static int kv_cache_match(const int *ptokens, int n_prompt, int cache_prompt) {
    if (!cache_prompt) {
        fprintf(stderr, "[server] cache_prompt=false: ignoring the %d cached tokens, "
                        "re-evaluating the whole prompt\n", srv.last_prompt_len);
        return 0;
    }
    int cache_start = 0;
    int min_len = n_prompt < srv.last_prompt_len ? n_prompt : srv.last_prompt_len;
    if (srv.last_prompt_tokens && min_len > 0) {
        for (cache_start = 0; cache_start < min_len; cache_start++) {
            if (ptokens[cache_start] != srv.last_prompt_tokens[cache_start]) break;
        }
    }
    /* A cache hit that covers the ENTIRE prompt cannot produce logits for the
     * next token without a stepback, and callers handle that separately (see
     * cache_adjust_stepback). Leaving the value here keeps behaviour identical
     * to the six hand-written copies this replaced. */
    return cache_start;
}

/* Debug: print KV cache mismatch context around the first differing token */
static void kv_cache_mismatch_debug(const int *ptokens, int cache_start, int min_len, tokenizer_t *tokenizer) {
    fprintf(stderr, "[server] KV CACHE MISMATCH at token %d: ", cache_start);
    int wstart = cache_start > 4 ? cache_start - 4 : 0;
    int wend = cache_start + 8;
    if (wend > cache_start + 4) wend = cache_start + 4;
    if (wend > min_len) wend = min_len;
    fprintf(stderr, "OLD:");
    for (int i = wstart; i < wend; i++) {
        fprintf(stderr, " %d", srv.last_prompt_tokens[i]);
    }
    fprintf(stderr, "\n[server]");
    for (int i = wstart; i < wend; i++) {
        fprintf(stderr, " NEW: %d", ptokens[i]);
    }
    fprintf(stderr, "[server] KV cache: last_prompt_len=%d, n_prompt=%d\n", srv.last_prompt_len, min_len < srv.last_prompt_len ? min_len : srv.last_prompt_len);
    if (srv.use_qwen_tok) {
        fprintf(stderr, "\n[server] KV CACHE MISMATCH decoded context (tokens %d..%d):\n", wstart, wend);
        char obuf[256], nbuf[256];
        for (int i = wstart; i < wend; i++) {
            qwen_tokenize_decode(&srv.qwen_enc, srv.last_prompt_tokens[i], obuf, sizeof(obuf));
            qwen_tokenize_decode(&srv.qwen_enc, ptokens[i], nbuf, sizeof(nbuf));
            fprintf(stderr, "[server]   pos %4d: old_tok=%6d \"%s\"  new_tok=%6d \"%s\"\n",
                    i, srv.last_prompt_tokens[i], obuf, ptokens[i], nbuf);
        }
    } else {
        fprintf(stderr, "\n[server] KV CACHE MISMATCH decoded context (tokens %d..%d):\n", wstart, wend);
        for (int i = wstart; i < wend; i++) {
            /* tokenizer_decode() returns a pointer into a static buffer
             * (space_buf / byte_buf) for tokens needing unescaping, so the
             * second call overwrites the first result. Copy the old text
             * out before decoding the new one -- otherwise every old_tok
             * after the first prints the NEW token's text (see the
             * Fimbulvetr log: old_tok 7345/4231/2515 all printed as the
             * new prompt's " is"/" now"/" Sunday"). */
            char obuf[256], nbuf[256];
            const char *old_txt = tokenizer_decode(tokenizer, i > 0 ? srv.last_prompt_tokens[i-1] : -1, srv.last_prompt_tokens[i]);
            snprintf(obuf, sizeof(obuf), "%s", old_txt ? old_txt : "");
            const char *new_txt = tokenizer_decode(tokenizer, i > 0 ? ptokens[i-1] : -1, ptokens[i]);
            snprintf(nbuf, sizeof(nbuf), "%s", new_txt ? new_txt : "");
            fprintf(stderr, "[server]   pos %4d: old_tok=%6d \"%s\"  new_tok=%6d \"%s\"\n",
                    i, srv.last_prompt_tokens[i], obuf, ptokens[i], nbuf);
        }
    }
}

/* ------------------------------------------------------------- */
/* Per-request GBNF grammar context                                   */
/* ------------------------------------------------------------- */

typedef struct {
    gbnf_t   g;
    char   **vocab;   /* per-token decoded strings, owned by us */
    int      vocab_size;
    int      active;
} server_gbnf_t;

static void server_gbnf_init(server_gbnf_t *sg, const char *grammar_str,
                              const char *grammar_root) {
    memset(sg, 0, sizeof(*sg));
    if (!grammar_str || grammar_str[0] == '\0') return;

    int root_id = gbnf_parse(&sg->g, grammar_str, grammar_root);
    if (root_id < 0) return;

    int vsz = srv.model.config.vocab_size;
    sg->vocab = (char **)calloc((size_t)vsz, sizeof(char *));
    if (!sg->vocab) return;
    sg->vocab_size = vsz;

    char dbuf[512];
    for (int i = 0; i < vsz; i++) {
        dbuf[0] = '\0';
        if (srv.use_qwen_tok) {
            qwen_tokenize_decode2(&srv.qwen_enc, i, dbuf, (int)sizeof(dbuf), 0);
        } else if (srv.tokenizer.vocab && i < srv.tokenizer.vocab_size) {
            const char *d = tokenizer_decode(&srv.tokenizer, -1, i);
            if (d) snprintf(dbuf, sizeof(dbuf), "%s", d);
        }
        sg->vocab[i] = strdup(dbuf);
    }
    gbnf_set_vocab(&sg->g, sg->vocab, vsz, (int)srv.tokenizer.eos_id);
    (void)gbnf_start(&sg->g);
    sg->active = 1;
}

static void server_gbnf_apply(server_gbnf_t *sg, float *logits) {
    if (sg->active) gbnf_apply(&sg->g, logits, sg->vocab_size);
}

static void server_gbnf_accept(server_gbnf_t *sg, int token) {
    if (sg->active) gbnf_accept_token(&sg->g, token);
}

static int server_gbnf_done(server_gbnf_t *sg) {
    return sg->active && gbnf_is_complete(&sg->g);
}

static void server_gbnf_free(server_gbnf_t *sg) {
    if (sg->active) {
        gbnf_free(&sg->g);
        if (sg->vocab) {
            for (int i = 0; i < sg->vocab_size; i++) free(sg->vocab[i]);
            free(sg->vocab);
        }
    }
    memset(sg, 0, sizeof(*sg));
}

/* ---- DRY request fields (llama.cpp names) ---- */

/* llama.cpp's default sequence breakers. */
static const char *const dry_default_breakers[] = { "\n", ":", "\"", "*" };

/* One cached breaker mask: requests from one client repeat the same list, and
 * building it walks the whole vocabulary. Server requests run one at a time. */
static unsigned char *dry_mask_cache;
static char          *dry_mask_key;

static void parse_dry_params(const cJSON *req, sampling_params_t *sp) {
    const cJSON *it;
    if ((it = cJSON_GetObjectItem(req, "dry_multiplier")) && cJSON_IsNumber(it))
        sp->dry_multiplier = (float)cJSON_GetNumberValue(it);
    if ((it = cJSON_GetObjectItem(req, "dry_base")) && cJSON_IsNumber(it))
        sp->dry_base = (float)cJSON_GetNumberValue(it);
    if ((it = cJSON_GetObjectItem(req, "dry_allowed_length")) && cJSON_IsNumber(it))
        sp->dry_allowed_length = (int)cJSON_GetNumberValue(it);
    if ((it = cJSON_GetObjectItem(req, "dry_penalty_last_n")) && cJSON_IsNumber(it))
        sp->dry_penalty_last_n = (int)cJSON_GetNumberValue(it);
}

/* Breaker mask for this request's dry_sequence_breakers (array of strings,
 * or absent for the defaults): mask[t] = 1 when token t's text contains one
 * of them. NULL when DRY is off for this request. */
static const unsigned char *dry_breaker_mask(const cJSON *req, const sampling_params_t *sp) {
    if (!(sp->dry_multiplier > 0.0f)) return NULL;
    const char *list[64];
    int n = 0;
    const cJSON *arr = cJSON_GetObjectItem(req, "dry_sequence_breakers");
    if (arr && cJSON_IsArray(arr)) {
        const cJSON *e;
        cJSON_ArrayForEach(e, arr)
            if (cJSON_IsString(e) && e->valuestring[0] && n < 64) list[n++] = e->valuestring;
    } else {
        for (int i = 0; i < 4; i++) list[n++] = dry_default_breakers[i];
    }
    size_t klen = 1;
    for (int i = 0; i < n; i++) klen += strlen(list[i]) + 1;
    char *key = (char *)malloc(klen);
    if (!key) return NULL;
    key[0] = '\0';
    for (int i = 0; i < n; i++) { strcat(key, list[i]); strcat(key, "\x1f"); }
    if (dry_mask_cache && dry_mask_key && strcmp(key, dry_mask_key) == 0) {
        free(key);
        return dry_mask_cache;
    }
    /* Sized for the logits (the sampler indexes it by any sampled id), and
     * decoded the way the GBNF vocabulary is: GPT-2 BPE models have no
     * srv.tokenizer.vocab. */
    int nv = srv.model.config.vocab_size;
    if (srv.tokenizer.vocab_size > nv) nv = srv.tokenizer.vocab_size;
    unsigned char *mask = (unsigned char *)calloc((size_t)nv, 1);
    if (!mask) { free(key); return NULL; }
    char dbuf[512];
    for (int t = 0; t < nv; t++) {
        dbuf[0] = '\0';
        if (srv.use_qwen_tok) {
            if (t < srv.qwen_enc.vocab_size)
                qwen_tokenize_decode2(&srv.qwen_enc, t, dbuf, (int)sizeof(dbuf), 0);
        } else if (srv.tokenizer.vocab && t < srv.tokenizer.vocab_size) {
            const char *d = tokenizer_decode(&srv.tokenizer, -1, t);
            if (d) snprintf(dbuf, sizeof(dbuf), "%s", d);
        }
        if (!dbuf[0]) continue;
        for (int i = 0; i < n; i++)
            if (strstr(dbuf, list[i])) { mask[t] = 1; break; }
    }
    free(dry_mask_cache);
    free(dry_mask_key);
    dry_mask_cache = mask;
    dry_mask_key = key;
    return mask;
}

/* ---- Endpoint: POST /v1/completions and /v1/chat/completions ---- */

static void handle_completion(SOCKET sock, const char *request_body, int is_chat) {
    model_t *model = &srv.model;
    tokenizer_t *tokenizer = &srv.tokenizer;

    double t0 = get_time_ms();
    fprintf(stderr, "\n[server] === request start (%s) ===\n", is_chat ? "chat" : "completion");

    /* Activate benchmark callback for this request */
    if (g_sbench.n_layers > 0) g_sbench_active = 1;

    cJSON *req = cJSON_ParseWithLength(request_body, strlen(request_body));
    if (!req) {
        http_send(sock, 400, "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
        return;
    }

    const char *prompt = NULL;
    char *chat_prompt = NULL;
    char *raw_prompt_copy = NULL;
    /* True byte length of `prompt`. NOT strlen(): prompt text may contain
     * embedded NUL bytes (cJSON preserves raw 0x00 and \u0000 escapes), and any
     * strlen() would silently truncate the prompt at the first one. */
    size_t prompt_len = 0;
    int max_tokens = 256;
    /* One struct for every sampling parameter (sampler.h). Loose locals are
     * what let min_p be unsettable while /props advertised it, and let this
     * handler and /v1/completions disagree on the top_p default. */
    sampling_params_t sparams = SAMPLING_DEFAULTS;
    uint64_t seed = 42;
    int n_choices = 1;
    int do_stream = 0;
    int timings_per_token = 0;
    /* cache_prompt: llama.cpp semantics, default true. false = do NOT reuse the
     * existing KV cache for this request (re-evaluate the prompt from position
     * 0) while still writing the resulting cache. */
    int cache_prompt = 1;
    char *model_name = NULL;

    if (is_chat) {
        cJSON *messages = cJSON_GetObjectItem(req, "messages");
        if (!messages || !cJSON_IsArray(messages) || cJSON_GetArraySize(messages) == 0) {
            http_send(sock, 400, "application/json", "{\"error\":{\"message\":\"'messages' required\"}}");
            cJSON_Delete(req);
            return;
        }
        const char *sys_template = NULL;
        cJSON *sti = cJSON_GetObjectItem(req, "system_template");
        if (sti) sys_template = cJSON_GetStringValue(sti);

        /* chat_template_kwargs.enable_thinking (llama.cpp/vLLM style); GLM-5 only */
        int enable_thinking = 0;
        cJSON *ctk = cJSON_GetObjectItem(req, "chat_template_kwargs");
        cJSON *et = ctk ? cJSON_GetObjectItem(ctk, "enable_thinking") : NULL;
        if (et && cJSON_IsBool(et)) enable_thinking = cJSON_IsTrue(et);
        chat_prompt = chat_to_prompt(messages, sys_template,
                                     model->config.is_qwen, model->config.is_granite,
                                     model->config.is_mistral3,
                                     model->config.is_deepseek2,
                                     model->config.is_gemma4,
                                     model->config.is_glm5, enable_thinking,
                                     model->config.is_muse_glimmer, &prompt_len);
        if (!chat_prompt) {
            http_send(sock, 400, "application/json", "{\"error\":{\"message\":\"Failed to build prompt\"}}");
            cJSON_Delete(req);
            return;
        }
        /* prompt_len comes from the builder: NOT strlen() when a message
         * contained an embedded NUL byte. */
        fprintf(stderr, "[server] %.1fms: chat template built (%d chars)\n", get_time_ms() - t0, (int)prompt_len);
        prompt = chat_prompt;
    } else {
        cJSON *p = cJSON_GetObjectItem(req, "prompt");
        if (!p || !cJSON_IsString(p)) {
            http_send(sock, 400, "application/json", "{\"error\":{\"message\":\"'prompt' required\"}}");
            cJSON_Delete(req);
            return;
        }
        raw_prompt_copy = (char *)malloc(cJSON_GetStringLength(p) + 1);
        if (!raw_prompt_copy) {
            http_send(sock, 500, "application/json", "{\"error\":{\"message\":\"OOM\"}}");
            cJSON_Delete(req);
            return;
        }
        /* Copy the FULL byte content: cJSON reports the real length, strlen()
         * would stop at the first embedded NUL and drop the rest of the prompt. */
        prompt_len = cJSON_GetStringLength(p);
        warn_interior_nul(p);
        memcpy(raw_prompt_copy, cJSON_GetStringValue(p), prompt_len);
        raw_prompt_copy[prompt_len] = '\0';
        prompt = raw_prompt_copy;
    }

    cJSON *item;
    if ((item = cJSON_GetObjectItem(req, "max_tokens"))) max_tokens = (int)cJSON_GetNumberValue(item);
    int prompt_only = (max_tokens == 0);
    if (max_tokens <= 0 && !prompt_only) max_tokens = 256;
    if ((item = cJSON_GetObjectItem(req, "temperature"))) sparams.temperature = (float)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "top_p"))) sparams.top_p = (float)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "top_k"))) sparams.top_k = (int)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "min_p"))) sparams.min_p = (float)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "repeat_penalty"))) sparams.repeat_penalty = (float)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "repeat_last_n"))) sparams.repeat_last_n = (int)cJSON_GetNumberValue(item);
    parse_dry_params(req, &sparams);
    sampling_params_check(&sparams);
    const unsigned char *dry_mask = dry_breaker_mask(req, &sparams);
    if ((item = cJSON_GetObjectItem(req, "seed"))) seed = (uint64_t)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "stream")) && cJSON_IsTrue(item)) do_stream = 1;
    if ((item = cJSON_GetObjectItem(req, "timings_per_token")) && cJSON_IsTrue(item)) timings_per_token = 1;
    if ((item = cJSON_GetObjectItem(req, "n"))) n_choices = (int)cJSON_GetNumberValue(item);
    if (n_choices < 1) n_choices = 1;
    if (n_choices > 4) n_choices = 4;
    if ((item = cJSON_GetObjectItem(req, "cache_prompt")) && cJSON_IsBool(item))
        cache_prompt = cJSON_IsTrue(item) ? 1 : 0;
    /* Parse stop words - MUST copy before cJSON_Delete.
     * Accept both array ["stop1","stop2"] and single string "stop". */
    stop_matcher_t sm;
    cJSON *stop_item = cJSON_GetObjectItem(req, "stop");
    stop_matcher_init(&sm, stop_item);
    /* Granite 4.x: the docling pretokenizer emits role tags as fragment
     * tokens, so the eos token ID never appears in the output stream --
     * stop on the decoded tag text by default. */
    if (sm.n_words == 0 && model->config.is_granite) {
        sm.words[sm.n_words++] = strdup(QW_IM_END);
        if (strlen(QW_IM_END) > sm.max_word_len) sm.max_word_len = (int)strlen(QW_IM_END);
    }

    /* llama.cpp: return_progress - report prefill progress via SSE */
    int return_progress = 0;
    if ((item = cJSON_GetObjectItem(req, "return_progress")) && cJSON_IsTrue(item))
        return_progress = 1;

    if ((item = cJSON_GetObjectItem(req, "model")) && cJSON_IsString(item))
        model_name = strdup(item->valuestring);

    /* Grammar constraint: request-level override, or fall back to --grammar */
    char *grammar_str = NULL;
    char *grammar_root = NULL;
    if ((item = cJSON_GetObjectItem(req, "grammar")) && cJSON_IsString(item))
        grammar_str = strdup(item->valuestring);
    if ((item = cJSON_GetObjectItem(req, "grammar_root")) && cJSON_IsString(item))
        grammar_root = strdup(item->valuestring);
    /* If no request-level grammar but server has --grammar, use it */
    const char *eff_grammar = grammar_str ? grammar_str : srv.grammar_str;
    const char *eff_root = grammar_root ? grammar_root : srv.grammar_root;
    server_gbnf_t sg = {0};

    /* kv_cache_file: restore before prefill, save after generation (see
     * slot_restore_file / slot_save_file). */
    char kv_cache_path[2048];
    kv_cache_path[0] = '\0';
    if (kv_cache_file_parse(req, kv_cache_path, sizeof(kv_cache_path)) < 0) {
        http_send(sock, *srv.slot_save_path ? 400 : 501, "application/json",
            "{\"error\":{\"message\":\"'kv_cache_file' must be a plain file name inside --slot-save-path\"}}");
        free(chat_prompt); free(raw_prompt_copy); free(model_name);
        stop_matcher_free(&sm);
        cJSON_Delete(req);
        return;
    }

    cJSON_Delete(req);
    fprintf(stderr, "[server] %.1fms: params parsed (stream=%d, max_tok=%d, n=%d)\n", get_time_ms() - t0, do_stream, max_tokens, n_choices);

    /* Encode prompt + reserve space for generated tokens.
     * Size the buffer from prompt_len, not strlen(prompt): with an embedded NUL
     * a strlen-sized buffer would be far too small for the full text. */
    int max_pt = (int)prompt_len + 3 + max_tokens + 1;
    int *ptokens = (int *)malloc((size_t)max_pt * sizeof(int));
    int n_prompt;
    double t_tok = get_time_ms();
    if (srv.use_qwen_tok) {
        /* granite: no BOS on any path (llama.cpp b12300 emits the jinja /
         * raw text as-is -- verified: /completion tokens_evaluated equals
         * the exact /tokenize count, and the jinja template has no BOS). */
        if (srv.model.tok_add_bos && srv.qwen_enc.bos_id != 11 &&
            !model->config.is_granite && !model->config.is_deepseek2) {
            n_prompt = qwen_tokenize_encode_n(&srv.qwen_enc, prompt, (int)prompt_len, ptokens + 1, max_pt - 1);
            ptokens[0] = srv.qwen_enc.bos_id;
            n_prompt++;
        } else {
            n_prompt = qwen_tokenize_encode_n(&srv.qwen_enc, prompt, (int)prompt_len, ptokens, max_pt);
        }
    } else {
        n_prompt = tokenizer_encode(tokenizer, prompt, ptokens, max_pt, srv.model.tok_add_bos);
    }
    fprintf(stderr, "[server] %.1fms: tokenized %d tokens (%.1fms)\n", get_time_ms() - t0, n_prompt, get_time_ms() - t_tok);
    /* If the encoder produced 0 tokens (empty prompt), insert BOS */
    if (n_prompt == 0) {
        ptokens[0] = (srv.use_qwen_tok) ? srv.qwen_enc.bos_id : (int)tokenizer->bos_id;
        n_prompt = 1;
    }

    /* Init grammar after tokenization (need vocab + eos_id) */
    if (eff_grammar) {
        server_gbnf_init(&sg, eff_grammar, eff_root);
        if (sg.active)
            fprintf(stderr, "[server] %.1fms: GBNF grammar loaded (%d rules, %d start states)\n",
                    get_time_ms() - t0, sg.g.n_rules, sg.g.stacks.n);
    }

    /* Client gone during tokenizing? Abandon before touching the KV
     * cache or prefill -- tokenizing used to take ~7 s on a 277k-token
     * prompt, long enough for clients to time out and retry while the
     * server was still working on the dead request. */
    if (!client_alive(sock)) {
        fprintf(stderr, "[server] client disconnected during tokenize, abandoning request\n");
        free(ptokens); free(model_name); free((void *)(uintptr_t)prompt);
        stop_matcher_free(&sm);
        server_gbnf_free(&sg);
        return;
    }

    /* Reject if prompt exceeds context size */
    if (n_prompt > model->config.max_seq_len) {
        fprintf(stderr, "[server] ERROR: prompt too large: %d tokens exceeds context size %d, rejecting\n",
                n_prompt, model->config.max_seq_len);
        char errmsg[512];
        snprintf(errmsg, sizeof(errmsg),
            "{\"error\":{\"message\":\"Prompt too large: %d tokens exceeds model context size %d\"}}",
            n_prompt, model->config.max_seq_len);
        http_send(sock, 413, "application/json", errmsg);
        free(ptokens); free(model_name); free((void *)(uintptr_t)prompt);
        stop_matcher_free(&sm);
        server_gbnf_free(&sg);
        return;
    }

    /* Cap max_tokens so total context doesn't exceed model limit */
    if (n_prompt + max_tokens > model->config.max_seq_len) {
        max_tokens = model->config.max_seq_len - n_prompt;
    }

    /* kv_cache_file: restore before any prefill, as /slots?action=restore. */
    {
        int n_restored = *kv_cache_path ? slot_restore_file(kv_cache_path, NULL) : 1;
        if (n_restored != -2 && n_restored <= 0) {
            http_send(sock, 500, "application/json",
                "{\"error\":{\"message\":\"Failed to restore kv_cache_file\"}}");
            free(ptokens); free(model_name); free((void *)(uintptr_t)prompt);
            stop_matcher_free(&sm);
            server_gbnf_free(&sg);
            return;
        }
    }

    /* Prompt caching: find shared prefix with last request (honours
     * cache_prompt; see kv_cache_match). */
    int cache_start = kv_cache_match(ptokens, n_prompt, cache_prompt);
    int min_len = n_prompt < srv.last_prompt_len ? n_prompt : srv.last_prompt_len;
    int start_pos = cache_start;
    fprintf(stderr, "[server] %.1fms: KV cache match %d/%d tokens (%d new)\n", get_time_ms() - t0, start_pos, n_prompt, n_prompt - start_pos);

    /* DEBUG: when there's a mismatch, show context around the first differing token */
    if (cache_start < min_len) {
        kv_cache_mismatch_debug(ptokens, cache_start, min_len, tokenizer);
    }

    /* SSM checkpoint restore: if we have SSM layers and cache_start > 0,
     * try to find and restore a checkpoint at or before cache_start. */
    /* NOTE: gate on model_has_recurrent_state(), NOT config.has_ssm.
     * GLM-5 (KDA) deliberately reports has_ssm=0, so the old test skipped
     * this whole block for it: the MLA latent cache was rewound to
     * cache_start but the KDA state kept the tokens it had already
     * consumed past that point (old tail + previous generation), and the
     * re-prefill ran on top of that contaminated state. */
    if (model_has_recurrent_state(model) && cache_start > 0) {
        int actual = 0;
        if (checkpoint_restore(cache_start, &actual) == 0) {
            /* Restored SSM state to checkpoint at position 'actual'.
             * Reprocess tokens from 'actual' to 'n_prompt' (not from cache_start). */
            start_pos = actual;
            /* Truncate last_prompt_tokens to checkpoint position */
            if (actual < srv.last_prompt_len) {
                srv.last_prompt_len = actual;
            }
            checkpoint_restore_log(cache_start, actual, cache_start, 1);
        } else {
            /* No suitable checkpoint found. Must reprocess everything from scratch. */
            start_pos = 0;
            model_recurrent_state_reset(model);
#ifdef PICOLM_GPU
            if (model->gpu.kv_active) { model_ssm_state_reset_gpu(model); picolm_gpu_kv_cache_clear(model->gpu.device); }
#endif
            checkpoint_restore_log(cache_start, 0, cache_start, 0);
        }
    }

    /* Step back when fully cached to avoid duplicate KV entry (see cache_adjust_stepback) */
    cache_adjust_stepback(model, n_prompt, &start_pos);

#ifdef PICOLM_VIZ
    viz_new_request();   /* fresh picture per request; column 0 = first token processed below */
#endif
    if (start_pos == 0) {
        srv.kv_pos = 0;
        /* Clear checkpoints and reset SSM state on full reprocess */
        checkpoint_clear();
        model_recurrent_state_reset(model);
#ifdef PICOLM_GPU
        if (model->gpu.kv_active) { model_ssm_state_reset_gpu(model); picolm_gpu_kv_cache_clear(model->gpu.device); }
#endif
    }

    /* Do NOT save last_prompt_tokens here. It must only ever describe KV
     * rows the forward pass has actually written; saving the full prompt
     * before prefill left last_prompt_len claiming n_prompt tokens while
     * only start_pos..n_processed rows existed if prefill was cancelled
     * (client disconnect) or the request bailed out in between. The
     * post-prefill saves below (n_processed) and the generation-end saves
     * (total_ctx) are the only places that commit the cache bookkeeping. */

    int total_prompt_tokens = n_prompt;
    int total_generation_tokens = 0;

    if (do_stream) {
        fprintf(stderr, "[server] %.1fms: sending HTTP headers (streaming)\n", get_time_ms() - t0);
        char hdr[256];
        snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Transfer-Encoding: chunked\r\n"
            
            "Access-Control-Allow-Origin: *\r\n"
            "\r\n");
        send(sock, hdr, strlen(hdr), 0);

        sampler_t sampler;
        sampler_init(&sampler, &sparams, seed);
        sampler_set_dry_breakers(&sampler, dry_mask);
        sampler_set_history(&sampler, ptokens, n_prompt);

        double t_start = get_time_ms();

        /* ---- Prefill phase ---- */
        float *logits = NULL;
        int n_prefill = n_prompt - start_pos;
        fprintf(stderr, "[server] %.1fms: starting prefill (%d tokens, %s, %d threads)\n", get_time_ms() - t0, n_prefill, model->config.has_ssm ? (model->ssm_batched_prefill ? "SSM batched" : "SSM per-token") : "batched", tensor_get_threads());

        /* Track how many prompt tokens were actually processed */
        int n_processed = start_pos;
        if (n_prefill > 0) {
            /* Checkpoint-aware prefill: creates interval + tail checkpoints for SSM models */
            logits = prefill_with_checkpoints(sock, model, ptokens + start_pos, n_prefill, start_pos, &n_processed, 1,
                                              return_progress, n_prompt, start_pos, t_start);
        }
        /* else: fully cached (n_prefill <= 0), no prefill needed */

        /* Save cache: only the tokens actually processed */
        if (n_processed > srv.max_last_prompt) {
            srv.max_last_prompt = n_processed * 2;
            srv.last_prompt_tokens = (int *)realloc(srv.last_prompt_tokens, (size_t)srv.max_last_prompt * sizeof(int));
        }
        memcpy(srv.last_prompt_tokens, ptokens, (size_t)n_processed * sizeof(int));
        srv.last_prompt_len = n_processed;
        srv.kv_pos = n_processed;

        if (n_processed < n_prompt) {
            /* Client disconnected during prefill */
            fprintf(stderr, "[server] prefill cancelled at token %d/%d\n", n_processed, n_prompt);
            stop_matcher_free(&sm);
            server_gbnf_free(&sg);
            free(chat_prompt); free(raw_prompt_copy); free(model_name); free(ptokens);
            sampler_free(&sampler);
            return;
        }

        double t_prefill_end = get_time_ms();
        fprintf(stderr, "[server] %.1fms: prefill done (%.1fms)\n", get_time_ms() - t0, t_prefill_end - t_start);
        fprintf(stderr, "[server] %.1fms: starting generation (%d threads)\n", get_time_ms() - t0, tensor_get_threads());

        /* ---- Generation phase ---- */
        int gen_count = 0;
        /* Activate rolling checkpoint and protect the tail checkpoint */
        if (srv.rolling_checkpoint_data && model_has_recurrent_state(model)) {
            checkpoint_protect_tail();
            srv.rolling_checkpoint_active = 1;
            srv.rolling_checkpoint_last_ms = get_time_ms(); /* first update after interval */
        }
        /* KV_WRITTEN: number of generated tokens actually EVALUATED this
         * request, i.e. the number of KV rows written past the prompt. The
         * last sampled token is only forwarded at the BOTTOM of the loop body,
         * so every `break` (stop word, EOS, client gone) leaves it unforwarded:
         * the cache then ends at n_prompt + gen_written - 1, NOT at
         * n_prompt + gen_count. Reporting the larger number made the next
         * request believe a KV row was valid that never existed; because the
         * prompt-cache prefix match includes the client's echoed stop string
         * (e.g. "</tool_call>"), cache_start could land exactly on that phantom
         * row, the re-prefill started after it, and every later token attended
         * over a stale/zero column -- fluent but wrong output, most visibly a
         * mangled tool call. Same bookkeeping as the GEN_CKPT_POS fix: a cache
         * position must never claim more tokens than the state consumed.
         * Model-independent: it never depended on recurrent state. */
        int gen_written = 0;
        stop_matcher_reset(&sm);

        if (n_prefill <= 0) {
            /* Fully cached: need logits for first gen token */
            int token = ptokens[n_prompt - 1];
            logits = server_model_forward(model, token, n_prompt);
        }
        /* else: logits already computed by prefill for last prompt token */

        double t_last_token = t_prefill_end;
        int token = ptokens[n_prompt - 1];
        for (int pos = n_prompt; pos < n_prompt + max_tokens && logits; pos++) {
            if (!client_alive(sock)) break;

            server_gbnf_apply(&sg, logits);
            int next = sampler_sample(&sampler, logits, model->config.vocab_size);
            server_gbnf_accept(&sg, next);
            debug_print_token(next);
            static char qwen_buf[64];
            const char *piece;
            if (srv.use_qwen_tok) {
                qwen_tokenize_decode(&srv.qwen_enc, next, qwen_buf, sizeof(qwen_buf));
                piece = qwen_buf;
            } else {
                piece = tokenizer_decode(tokenizer, token, next);
            }
            if (!piece) piece = "";

            /* Check stop words and get the text to send */
            stop_action_t action;
            const char *send_piece = stop_matcher_feed(&sm, piece, 1, &action);
            int stopped = (action == STOP_FULL);

            /* Build chunk with optional timing */
            cJSON *chunk = cJSON_CreateObject();
            cJSON *choice = cJSON_CreateObject();
            cJSON *delta = cJSON_CreateObject();
            if (gen_count == 0) cJSON_AddStringToObject(delta, "role", is_chat ? "assistant" : "");
            if (stopped) {
                /* Normally "" -- may contain salvaged withheld text that
                 * preceded the stop word (see stop_matcher_feed STOP_FULL). */
                cJSON_AddStringToObject(delta, "content", send_piece);
                cJSON_AddStringToObject(choice, "finish_reason", "stop");
            } else {
                /* partial: send_piece is "", normal: send_piece is piece or withheld+piece */
                cJSON_AddStringToObject(delta, "content", send_piece);
                cJSON_AddStringToObject(choice, "finish_reason", "");
                if (!is_chat) cJSON_AddStringToObject(choice, "text", send_piece);
            }
            cJSON *choices = cJSON_CreateArray();
            cJSON_AddItemToArray(choices, choice);
            cJSON_AddItemToObject(chunk, "choices", choices);
            cJSON_AddStringToObject(chunk, "id", is_chat ? "chatcmpl-pico" : "cmpl-pico");
            cJSON_AddStringToObject(chunk, "object", is_chat ? "chat.completion.chunk" : "text_completion");
            cJSON_AddNumberToObject(chunk, "created", (double)(time(NULL)));
            if (model_name) cJSON_AddStringToObject(chunk, "model", model_name);

            /* Per-token timing: interval since the previous token
             * (first token: since prefill ended). */
            if (timings_per_token && gen_count > 0) {
                double t_now = get_time_ms();
                cJSON *tt = cJSON_CreateObject();
                cJSON_AddNumberToObject(tt, "token_ms", t_now - t_last_token);
                cJSON_AddItemToObject(chunk, "timings", tt);
                t_last_token = t_now;
            }

            /* Store generated token for KV cache persistence */
            if (total_generation_tokens + 1 < max_pt) ptokens[n_prompt + total_generation_tokens] = next;

            char *cj = cJSON_PrintUnformatted(chunk);
            if (sse_send(sock, cj, NULL) < 0) {
                free(cj); cJSON_Delete(chunk); break;
            }
            free(cj);
            cJSON_Delete(chunk);
            total_generation_tokens++;
            gen_count++;

            /* Generation checkpoint: every checkpoint_interval_gen tokens */
            /* GEN_CKPT_POS: a checkpoint's n_tokens must equal the number of
             * tokens the recurrent state has CONSUMED. At this point the sampled
             * token 'next' has not been forwarded yet (that happens right below),
             * so only the prompt plus gen_count-1 generated tokens are in the
             * state. Labelling it n_prompt+gen_count made a later restore resume
             * one token too late and silently skip a token. Same at the 3 other
             * gen-checkpoint sites. */
            if (srv.max_checkpoints > 0 && model_has_recurrent_state(model) &&
                srv.checkpoint_interval_gen > 0 && gen_count % srv.checkpoint_interval_gen == 0) {
                checkpoint_save(n_prompt + gen_count - 1); /* see GEN_CKPT_POS note */
            }
            /* Rolling checkpoint: time-based, independent of token interval */
            checkpoint_rolling_update(n_prompt + gen_count - 1);

            if (stopped || next == (int)tokenizer->eos_id || server_gbnf_done(&sg)) break;
            token = next;
            logits = server_model_forward(model, token, pos);
            gen_written++;                      /* see KV_WRITTEN above */
        }

        /* Rolling checkpoint stays VALID across the request boundary.
         *
         * It used to be cleared here, and that made the feature useless in
         * exactly the case it exists for: the next request's
         * checkpoint_restore() consults the rolling snapshot only while
         * rolling_checkpoint_active is set, so clearing it at generation end
         * meant the restore fell back to the newest *linked-list* checkpoint.
         * Observed on GLM-5 at 172k: the rolling snapshot was at 172575, the
         * KV matched 172581, and the restore still resumed from 172392 -- 183
         * tokens of prefill thrown away, ~65 s of work at that depth.
         *
         * The snapshot is a full copy of the recurrent state at a fixed
         * position, so it remains usable until something rewinds past it or
         * overwrites that position. Those are the only places that may clear
         * it: checkpoint_rolling_invalidate() on stepback/restore-to-earlier,
         * and the model reload paths. */

        double t_end = get_time_ms();
        double t_prefill_ms = t_prefill_end > 0 ? t_prefill_end - t_start : t_end - t_start;
        double t_gen_ms = t_prefill_end > 0 ? t_end - t_prefill_end : 0;
        int prompt_evaluated = n_prompt - start_pos;

        /* Release withheld partial-match tail if no full stop matched. */
        if (stop_action_not_full(&sm) && client_alive(sock)) {
            const char *tail = stop_matcher_flush(&sm);
            if (tail[0]) {
                cJSON *tc = cJSON_CreateObject();
                cJSON *tch = cJSON_CreateObject();
                cJSON *td = cJSON_CreateObject();
                cJSON_AddStringToObject(td, "content", tail);
                cJSON_AddItemToObject(tch, "delta", td);
                cJSON_AddNumberToObject(tch, "index", 0);
                cJSON_AddStringToObject(tch, "finish_reason", "");
                if (!is_chat) cJSON_AddStringToObject(tch, "text", tail);
                cJSON *tcs = cJSON_CreateArray();
                cJSON_AddItemToArray(tcs, tch);
                cJSON_AddItemToObject(tc, "choices", tcs);
                cJSON_AddStringToObject(tc, "id", is_chat ? "chatcmpl-pico" : "cmpl-pico");
                cJSON_AddStringToObject(tc, "object", is_chat ? "chat.completion.chunk" : "text_completion");
                cJSON_AddNumberToObject(tc, "created", (double)(time(NULL)));
                char *tj = cJSON_PrintUnformatted(tc);
                sse_send(sock, tj, NULL);
                free(tj);
                cJSON_Delete(tc);
            }
        }

        /* Send final chunk with timings */
        cJSON *done_chunk = cJSON_CreateObject();
        cJSON *done_choice = cJSON_CreateObject();
        cJSON *done_delta = cJSON_CreateObject();
        cJSON_AddStringToObject(done_delta, "content", "");
        cJSON_AddItemToObject(done_choice, "delta", done_delta);
        cJSON_AddNumberToObject(done_choice, "index", 0);
        cJSON_AddStringToObject(done_choice, "finish_reason", "stop");
        {
            const char *sw_word = stop_matcher_word(&sm);
            cJSON_AddStringToObject(done_choice, "stopping_word", sw_word ? sw_word : "");
        }
        cJSON *done_choices = cJSON_CreateArray();
        cJSON_AddItemToArray(done_choices, done_choice);
        cJSON_AddItemToObject(done_chunk, "choices", done_choices);
        cJSON_AddStringToObject(done_chunk, "id", is_chat ? "chatcmpl-pico" : "cmpl-pico");
        cJSON_AddStringToObject(done_chunk, "object", is_chat ? "chat.completion.chunk" : "text_completion");
        cJSON_AddNumberToObject(done_chunk, "created", (double)(time(NULL)));

        /* Timings object */
        cJSON *timings = cJSON_CreateObject();
        cJSON_AddNumberToObject(timings, "cache_n", start_pos);
        cJSON_AddNumberToObject(timings, "prompt_n", prompt_evaluated);
        cJSON_AddNumberToObject(timings, "prompt_ms", t_prefill_ms);
        cJSON_AddNumberToObject(timings, "prompt_per_token_ms", prompt_evaluated > 0 ? t_prefill_ms / prompt_evaluated : 0);
        cJSON_AddNumberToObject(timings, "prompt_per_second", prompt_evaluated > 0 ? prompt_evaluated / (t_prefill_ms / 1000.0) : 0);
        cJSON_AddNumberToObject(timings, "predicted_n", total_generation_tokens);
        cJSON_AddNumberToObject(timings, "predicted_ms", t_gen_ms);
        cJSON_AddNumberToObject(timings, "predicted_per_token_ms", total_generation_tokens > 0 ? t_gen_ms / total_generation_tokens : 0);
        cJSON_AddNumberToObject(timings, "predicted_per_second", total_generation_tokens > 0 ? total_generation_tokens / (t_gen_ms / 1000.0) : 0);
        cJSON_AddItemToObject(done_chunk, "timings", timings);

        if (client_alive(sock)) {
            char *dcj = cJSON_PrintUnformatted(done_chunk);
            sse_send(sock, dcj, NULL);
            free(dcj);
            send_chunked(sock, "data: [DONE]\r\n\r\n", 16);
            send_chunked(sock, "", 0);
        }
        cJSON_Delete(done_chunk);

        /* Save prompt + generated tokens for next request.
         * Only the tokens the forward pass actually consumed (see KV_WRITTEN):
         * `total_generation_tokens` counts what was SENT, which is one higher
         * whenever generation ended on a stop word or EOS. */
        int total_ctx = n_prompt + gen_written;
        if (total_ctx > srv.max_last_prompt) {
            srv.max_last_prompt = total_ctx * 2;
            srv.last_prompt_tokens = (int *)realloc(srv.last_prompt_tokens, (size_t)srv.max_last_prompt * sizeof(int));
        }
        memcpy(srv.last_prompt_tokens, ptokens, (size_t)total_ctx * sizeof(int));
        srv.last_prompt_len = total_ctx;
        srv.kv_pos = total_ctx;

        if (*kv_cache_path) slot_save_file(kv_cache_path, NULL, NULL, NULL);

        fprintf(stderr, "\n[server] OAI stream: prompt %d new+%d cached in %.0fms (%.1f tok/s), gen %d in %.0fms (%.1f tok/s)\n",
                prompt_evaluated, start_pos, t_prefill_ms,
                prompt_evaluated > 0 ? prompt_evaluated / (t_prefill_ms / 1000.0) : 0,
                total_generation_tokens, t_gen_ms,
                total_generation_tokens > 0 ? total_generation_tokens / (t_gen_ms / 1000.0) : 0);

        sampler_free(&sampler);
    } else {
        /* Non-streaming */
        fprintf(stderr, "[server] %.1fms: sending HTTP headers (non-streaming, n=%d)\n", get_time_ms() - t0, n_choices);
        cJSON *root = cJSON_CreateObject();
        cJSON *choices = cJSON_CreateArray();
        double t_start_ns = get_time_ms();
        double t_prefill_end_ns = 0;
        int gen_count_ns = 0;
        /* See KV_WRITTEN in the streaming path: generated tokens actually
         * evaluated, across all choices (the cache holds the last choice's
         * state, and this file already stores the last choice's token list). */
        int gen_written_ns = 0;

        /* Every choice starts from the same recurrent state: the state as
         * reset/restored for this request (start_pos). Without this, choice
         * c>0 re-prefills on top of choice c-1's generated tokens. */
        const size_t state_size = n_choices > 1 ? model_recurrent_state_size(model) : 0;
        uint8_t *state0 = state_size ? (uint8_t *)malloc(state_size) : NULL;
        if (state0) model_recurrent_state_save(model, state0, state_size);
        else if (state_size) n_choices = 1;

        for (int c = 0; c < n_choices; c++) {
            if (c > 0 && state0) model_recurrent_state_restore(model, state0, state_size);
            sampler_t sampler;
            sampler_init(&sampler, &sparams, seed + (uint64_t)c);
            sampler_set_dry_breakers(&sampler, dry_mask);
            sampler_set_history(&sampler, ptokens, n_prompt);

            int gen_count = 0;
            int gen_written_cs = 0;             /* see KV_WRITTEN (per choice) */
            stop_matcher_reset(&sm);
            const char *finish_reason = "length";

            /* Prefill phase */
            float *logits_ns = NULL;
            int n_prefill_ns = n_prompt - start_pos;
            fprintf(stderr, "[server] %.1fms: starting prefill (choice %d/%d, %d tokens)\n", get_time_ms() - t0, c, n_choices, n_prefill_ns);

            /* Track how many prompt tokens were actually processed */
            int n_processed_ns = start_pos;
            if (n_prefill_ns > 0) {
                /* Checkpoint-aware prefill */
                logits_ns = prefill_with_checkpoints(sock, model, ptokens + start_pos, n_prefill_ns, start_pos, &n_processed_ns, 1,
                                                     0, n_prompt, cache_start, t_start_ns);
            }

            /* Save cache: only the tokens actually processed */
            if (n_processed_ns > srv.max_last_prompt) {
                srv.max_last_prompt = n_processed_ns * 2;
                srv.last_prompt_tokens = (int *)realloc(srv.last_prompt_tokens, (size_t)srv.max_last_prompt * sizeof(int));
            }
            memcpy(srv.last_prompt_tokens, ptokens, (size_t)n_processed_ns * sizeof(int));
            srv.last_prompt_len = n_processed_ns;
            srv.kv_pos = n_processed_ns;

            if (n_processed_ns < n_prompt) {
                fprintf(stderr, "[server] prefill cancelled at token %d/%d\n", n_processed_ns, n_prompt);
                free(chat_prompt); free(raw_prompt_copy); free(model_name); free(ptokens);
                stop_matcher_free(&sm);
                server_gbnf_free(&sg);
                sampler_free(&sampler);
                free(state0);
                return;
            }

            if (gen_count_ns == 0) t_prefill_end_ns = get_time_ms();
            if (gen_count_ns == 0) {
                fprintf(stderr, "[server] %.1fms: prefill done (%.1fms)\n", get_time_ms() - t0, t_prefill_end_ns - t_start_ns);
                fprintf(stderr, "[server] %.1fms: starting generation (%d threads)\n", get_time_ms() - t0, tensor_get_threads());
            }

            /* Generation phase */
            if (srv.rolling_checkpoint_data && model_has_recurrent_state(model)) {
                checkpoint_protect_tail();
                srv.rolling_checkpoint_active = 1;
                srv.rolling_checkpoint_last_ms = get_time_ms(); /* first update after interval */
            }
            if (n_prefill_ns <= 0) {
                int token = ptokens[n_prompt - 1];
                logits_ns = server_model_forward(model, token, n_prompt);
            }

            int token = ptokens[n_prompt - 1];
            for (int pos = n_prompt; pos < n_prompt + max_tokens && logits_ns; pos++) {
                if (!client_alive(sock)) {
                    break;
                }

                server_gbnf_apply(&sg, logits_ns);
                int next = sampler_sample(&sampler, logits_ns, model->config.vocab_size);
                server_gbnf_accept(&sg, next);
                debug_print_token(next);
                if (gen_count < max_pt - n_prompt) ptokens[n_prompt + gen_count] = next;
                static char qwen_buf2[64];
                const char *piece;
                if (srv.use_qwen_tok) {
                    qwen_tokenize_decode(&srv.qwen_enc, next, qwen_buf2, sizeof(qwen_buf2));
                    piece = qwen_buf2;
                } else {
                    piece = tokenizer_decode(tokenizer, token, next);
                }
                if (!piece) piece = "";
                gen_count++;

                /* Generation checkpoint */
                if (srv.max_checkpoints > 0 && model_has_recurrent_state(model) &&
                    srv.checkpoint_interval_gen > 0 && gen_count % srv.checkpoint_interval_gen == 0) {
                    checkpoint_save(n_prompt + gen_count - 1); /* see GEN_CKPT_POS note */
                }
                /* Rolling checkpoint: time-based, independent of token interval */
                checkpoint_rolling_update(n_prompt + gen_count - 1);

                /* Check stop words (full match only, no withholding) */
                {
                    stop_action_t action;
                    stop_matcher_feed(&sm, piece, 0, &action);
                    if (action == STOP_FULL) {
                        finish_reason = "stop";
                        gen_count--;
                    }
                }
                if (strcmp(finish_reason, "stop") == 0) break;

                if (next == (int)tokenizer->eos_id) { finish_reason = "stop"; break; }
                if (server_gbnf_done(&sg)) { finish_reason = "stop"; break; }
                if (gen_count >= max_tokens) { finish_reason = "length"; break; }
                token = next;
                gen_count_ns++;
                logits_ns = server_model_forward(model, token, pos);
                gen_written_cs++;               /* see KV_WRITTEN */
            }
            /* Rolling checkpoint deliberately NOT cleared here; see the note
             * at the first generation loop in handle_completion(). */
            total_generation_tokens += gen_count;
            /* The KV cache holds the LAST choice's state, and ptokens[] above is
             * overwritten per choice, so the cache length must come from this
             * choice alone -- not from a sum over choices (which is what
             * total_generation_tokens is). */
            gen_written_ns = gen_written_cs;

            cJSON *choice = cJSON_CreateObject();
            cJSON_AddNumberToObject(choice, "index", c);
            if (is_chat) {
                cJSON *msg = cJSON_CreateObject();
                cJSON_AddStringToObject(msg, "role", "assistant");
                cJSON_AddStringToObject(msg, "content", stop_matcher_text(&sm));
                cJSON_AddItemToObject(choice, "message", msg);
            } else {
                cJSON_AddStringToObject(choice, "text", stop_matcher_text(&sm));
            }
            cJSON_AddStringToObject(choice, "finish_reason", finish_reason);
            {
                const char *sw_word = stop_matcher_word(&sm);
                cJSON_AddStringToObject(choice, "stopping_word", sw_word ? sw_word : "");
            }
            cJSON_AddItemToArray(choices, choice);
            sampler_free(&sampler);
        }
        free(state0);

        cJSON_AddItemToObject(root, "choices", choices);
        cJSON_AddStringToObject(root, "id", is_chat ? "chatcmpl-pico" : "cmpl-pico");
        cJSON_AddStringToObject(root, "object", is_chat ? "chat.completion" : "text_completion");
        cJSON_AddNumberToObject(root, "created", (double)(time(NULL)));
        if (model_name) cJSON_AddStringToObject(root, "model", model_name);
        else cJSON_AddStringToObject(root, "model", "pico");

        cJSON *usage = cJSON_CreateObject();
        cJSON_AddNumberToObject(usage, "prompt_tokens", total_prompt_tokens);
        cJSON_AddNumberToObject(usage, "completion_tokens", total_generation_tokens);
        cJSON_AddNumberToObject(usage, "total_tokens", total_prompt_tokens + total_generation_tokens);
        cJSON_AddItemToObject(root, "usage", usage);

        /* Timings */
        double t_end_ns = get_time_ms();
        double t_prefill_ms_ns = t_prefill_end_ns > 0 ? t_prefill_end_ns - t_start_ns : t_end_ns - t_start_ns;
        double t_gen_ms_ns = t_prefill_end_ns > 0 ? t_end_ns - t_prefill_end_ns : 0;
        int prompt_evaluated_ns = n_prompt - start_pos;
        cJSON *timings_ns = cJSON_CreateObject();
        cJSON_AddNumberToObject(timings_ns, "cache_n", start_pos);
        cJSON_AddNumberToObject(timings_ns, "prompt_n", prompt_evaluated_ns);
        cJSON_AddNumberToObject(timings_ns, "prompt_ms", t_prefill_ms_ns);
        cJSON_AddNumberToObject(timings_ns, "prompt_per_token_ms", prompt_evaluated_ns > 0 ? t_prefill_ms_ns / prompt_evaluated_ns : 0);
        cJSON_AddNumberToObject(timings_ns, "prompt_per_second", prompt_evaluated_ns > 0 ? prompt_evaluated_ns / (t_prefill_ms_ns / 1000.0) : 0);
        cJSON_AddNumberToObject(timings_ns, "predicted_n", total_generation_tokens);
        cJSON_AddNumberToObject(timings_ns, "predicted_ms", t_gen_ms_ns);
        cJSON_AddNumberToObject(timings_ns, "predicted_per_token_ms", total_generation_tokens > 0 ? t_gen_ms_ns / total_generation_tokens : 0);
        cJSON_AddNumberToObject(timings_ns, "predicted_per_second", total_generation_tokens > 0 ? total_generation_tokens / (t_gen_ms_ns / 1000.0) : 0);
        cJSON_AddItemToObject(root, "timings", timings_ns);

        char *json = cJSON_PrintUnformatted(root);
        http_send(sock, 200, "application/json", json);
        free(json);
        cJSON_Delete(root);

        /* Save prompt + generated tokens for next request.
         * gen_written_ns, not total_generation_tokens: the last sampled token
         * was never forwarded when generation ended on a stop word/EOS. */
        int total_ctx_ns = n_prompt + gen_written_ns;
        if (total_ctx_ns > srv.max_last_prompt) {
            srv.max_last_prompt = total_ctx_ns * 2;
            srv.last_prompt_tokens = (int *)realloc(srv.last_prompt_tokens, (size_t)srv.max_last_prompt * sizeof(int));
        }
        memcpy(srv.last_prompt_tokens, ptokens, (size_t)total_ctx_ns * sizeof(int));
        srv.last_prompt_len = total_ctx_ns;
        srv.kv_pos = total_ctx_ns;

        if (*kv_cache_path) slot_save_file(kv_cache_path, NULL, NULL, NULL);

        fprintf(stderr, "\n[server] OAI: prompt %d new+%d cached in %.0fms (%.1f tok/s), gen %d in %.0fms (%.1f tok/s)\n",
                prompt_evaluated_ns, start_pos, t_prefill_ms_ns,
                prompt_evaluated_ns > 0 ? prompt_evaluated_ns / (t_prefill_ms_ns / 1000.0) : 0,
                total_generation_tokens, t_gen_ms_ns,
                total_generation_tokens > 0 ? total_generation_tokens / (t_gen_ms_ns / 1000.0) : 0);

    }

    free(raw_prompt_copy);
    free(chat_prompt);
    free(model_name);
    free(ptokens);
    stop_matcher_free(&sm);
    server_gbnf_free(&sg);
    free(grammar_str);
    free(grammar_root);

    /* Deactivate benchmark callback */
    g_sbench_active = 0;
}

/* ---- Endpoint: POST /completion (llama.cpp-style) ---- */

/* Handle the non-OAI /completion endpoint.
 * This matches the llama.cpp server format with content, tokens, stop,
 * stop_type, generation_settings, model, timings, etc. */
/* Batched spec is CPU-only: the GPU decode path is single-token only.
 * Recurrent-state models (SSM/KDA/DSA) are also excluded: the batched verify
 * folds all draft tokens into the recurrent state in one call with no
 * rollback on rejection, and checkpoint saves inside the emit callbacks
 * would snapshot state already advanced past the emitted prefix. The
 * sequential path forwards one token at a time, in order, and is safe.
 * TODO(spec): restore batched spec for recurrent models by snapshotting
 * recurrent state (model_recurrent_state_save) before the batched verify
 * and restoring it on rejection, instead of gating them out. */
static int server_spec_batched_ok(model_t *model)
{
    if (model_has_recurrent_state(model)) return 0;
    const char *gp = getenv("PICOLM_GPU_PATH");
    int gpu_path = gp ? atoi(gp) : 1;
#ifdef PICOLM_GPU
    if (model->gpu.kv_active && gpu_path == 1) return 0;
#endif
    (void)gpu_path;
    return 1;
}

/* ---- Batched speculative generation (ngram-mod, /completion only) ----
 * One batched forward verifies all draft positions at once via
 * model_forward_prefill_logits(); sampling then proceeds per position
 * from the stored logits. The emit callback does output (SSE chunk or
 * accumulation) and stop-word handling and returns 1 to stop.
 * `valid_upto` tracks the exclusive upper bound of KV positions known
 * correct; on exit *gen_written = valid_upto - n_prompt, matching the
 * KV_WRITTEN contract of the sequential loops. */
typedef struct {
    SOCKET sock;
    model_t *model;
    tokenizer_t *tokenizer;
    sampler_t *sampler;
    server_gbnf_t *sg;
    int *ptokens;
    int n_prompt;
    int max_tokens;
    int ignore_eos;
    int gen_count;
    void *emit_ctx;
    int (*emit)(void *ctx, int token, int prev_token, int gen_count);
} server_spec_ctx_t;

static void server_generate_spec_batched(server_spec_ctx_t *c, float *entry_logits,
                                         int n_match, int draft_min, int draft_max,
                                         int *gen_written_out)
{
    model_t *model = c->model;
    int vocab = model->config.vocab_size;
    int total_steps = c->n_prompt + c->max_tokens;
    int *ctx_tokens = (int *)malloc((size_t)total_steps * sizeof(int));
    int *draft_buf = (int *)malloc((size_t)draft_max * sizeof(int));
    float *logits_buf = (float *)malloc((size_t)draft_max * (size_t)vocab * sizeof(float));
    spec_ngram_t spec;
    if (!ctx_tokens || !draft_buf || !logits_buf ||
        spec_ngram_init(&spec, n_match, draft_max, draft_min) != 0) {
        free(ctx_tokens); free(draft_buf); free(logits_buf);
        *gen_written_out = 0;
        return;
    }
    memcpy(ctx_tokens, c->ptokens, (size_t)c->n_prompt * sizeof(int));
    spec_ngram_begin(&spec, c->ptokens, c->n_prompt);
    int pos = c->n_prompt;              /* next position to forward */
    int valid_upto = c->n_prompt;        /* exclusive bound of valid KV */
    float *logits = entry_logits;
    int stop_all = 0;
    while (pos < total_steps && !stop_all) {
        int n_draft;
        if (!client_alive(c->sock)) break;
        n_draft = spec_ngram_draft(&spec, ctx_tokens, pos, draft_buf);
        if (n_draft > 0 && pos + n_draft >= total_steps) {
            n_draft = total_steps - pos - 1;
            if (n_draft <= 0) n_draft = 0;
        }
        if (n_draft == 0) {
            int sampled;
            if (!logits) break;
            server_gbnf_apply(c->sg, logits);
            if (server_gbnf_done(c->sg)) break;
            sampled = sampler_sample(c->sampler, logits, vocab);
            server_gbnf_accept(c->sg, sampled);
            ctx_tokens[pos] = sampled;
            c->gen_count++;
            if (c->emit(c->emit_ctx, sampled, pos > 0 ? ctx_tokens[pos - 1] : 0, c->gen_count)) break;
            logits = server_model_forward(model, sampled, pos);
            pos++;
            valid_upto = pos;
            continue;
        }
        /* Position pos is sampled from entry logits; the batched forward
         * is only needed if that token is accepted. */
        {
            int sampled0;
            server_gbnf_apply(c->sg, logits);
            if (server_gbnf_done(c->sg)) break;
            sampled0 = sampler_sample(c->sampler, logits, vocab);
            server_gbnf_accept(c->sg, sampled0);
            ctx_tokens[pos] = sampled0;
            c->gen_count++;
            if (c->emit(c->emit_ctx, sampled0, pos > 0 ? ctx_tokens[pos - 1] : 0, c->gen_count)) break;
            if (sampled0 != draft_buf[0]) {
                logits = server_model_forward(model, sampled0, pos);
                pos++;
                valid_upto = pos;
                continue;
            }
        }
        if (model_forward_prefill_logits(model, draft_buf, n_draft, pos, logits_buf) != 0) {
            logits = server_model_forward(model, draft_buf[0], pos);
            pos++;
            valid_upto = pos;
            continue;
        }
        {
            int n_accepted = 1; /* draft[0], accepted above */
            int rejected = 0;
            for (int i = 1; i < n_draft; i++) {
                float *cur = logits_buf + (size_t)(i - 1) * (size_t)vocab;
                int sampled;
                server_gbnf_apply(c->sg, cur);
                if (server_gbnf_done(c->sg)) { stop_all = 1; break; }
                sampled = sampler_sample(c->sampler, cur, vocab);
                server_gbnf_accept(c->sg, sampled);
                ctx_tokens[pos + i] = sampled;
                c->gen_count++;
                if (c->emit(c->emit_ctx, sampled, ctx_tokens[pos + i - 1], c->gen_count)) {
                    /* Batched forward wrote pos+i with the draft prefix:
                     * valid iff sampled == draft[i]. */
                    valid_upto = pos + i + (sampled == draft_buf[i] ? 1 : 0);
                    stop_all = 1;
                    break;
                }
                if (sampled != draft_buf[i]) {
                    logits = server_model_forward(model, sampled, pos + i);
                    valid_upto = pos + i + 1;
                    n_accepted = i + 1;
                    rejected = 1;
                    break;
                }
                n_accepted = i + 1;
            }
            if (stop_all) break;
            if (!rejected) {
                float *cur = logits_buf + (size_t)(n_draft - 1) * (size_t)vocab;
                int post_draft;
                server_gbnf_apply(c->sg, cur);
                if (server_gbnf_done(c->sg)) { valid_upto = pos + n_draft; break; }
                post_draft = sampler_sample(c->sampler, cur, vocab);
                server_gbnf_accept(c->sg, post_draft);
                ctx_tokens[pos + n_draft] = post_draft;
                c->gen_count++;
                if (c->emit(c->emit_ctx, post_draft, ctx_tokens[pos + n_draft - 1], c->gen_count)) {
                    valid_upto = pos + n_draft;
                    break;
                }
                logits = server_model_forward(model, post_draft, pos + n_draft);
                valid_upto = pos + n_draft + 1;
                pos = pos + n_draft + 1;
            }
            (void)n_accepted;
        }
    }
    *gen_written_out = valid_upto - c->n_prompt;
    spec_ngram_free(&spec);
    free(ctx_tokens);
    free(draft_buf);
    free(logits_buf);
}

typedef struct {
    SOCKET sock; stop_matcher_t *sm; tokenizer_t *tokenizer;
    int n_prompt, n_predict, return_tokens, ignore_eos;
    const char **stop_type; const char **stopping_word;
    int *gen_tok_buf; int *gen_tok_count;
} spec_stream_ctx_t;

static int spec_stream_emit(void *vctx, int tok, int prev, int gen_count) {
    spec_stream_ctx_t *ctx = (spec_stream_ctx_t *)vctx;
    stop_matcher_t *sm = ctx->sm;
    const char *piece;
    static char qwen_buf3[64];
    if (srv.use_qwen_tok) {
        qwen_tokenize_decode(&srv.qwen_enc, tok, qwen_buf3, sizeof(qwen_buf3));
        piece = qwen_buf3;
    } else {
        piece = tokenizer_decode(ctx->tokenizer, prev, tok);
    }
    if (!piece) piece = "";
    if (ctx->gen_tok_buf && ctx->gen_tok_count && *ctx->gen_tok_count < ctx->n_predict + 1)
        ctx->gen_tok_buf[*ctx->gen_tok_count] = tok;
    if (ctx->gen_tok_count) (*ctx->gen_tok_count)++;
    stop_action_t action;
    const char *send_piece = stop_matcher_feed(sm, piece, 1, &action);
    int stopped = (action == STOP_FULL);
    if (stopped) {
        *ctx->stop_type = "word";
        *ctx->stopping_word = stop_matcher_word(sm);
        if (!*ctx->stopping_word) *ctx->stopping_word = "";
    }
    if (!stopped && tok == (int)ctx->tokenizer->eos_id) {
        const char *tail = stop_matcher_flush(sm);
        if (tail[0]) send_piece = tail;
    }
    cJSON *resp = cJSON_CreateObject();
    cJSON_AddStringToObject(resp, "content", send_piece);
    if (ctx->return_tokens || ctx->n_predict > 0) {
        cJSON *tok_arr = cJSON_CreateArray();
        cJSON_AddNumberToObject(tok_arr, "", tok);
        cJSON_AddItemToObject(resp, "tokens", tok_arr);
    }
    int is_stop = stopped || tok == (int)ctx->tokenizer->eos_id;
    if (is_stop) {
        if (!stopped) *ctx->stop_type = "eos";
        cJSON_AddBoolToObject(resp, "stop", 1);
        char *rj = cJSON_PrintUnformatted(resp);
        sse_send(ctx->sock, rj, NULL);
        free(rj); cJSON_Delete(resp);
        return 1;
    }
    cJSON_AddBoolToObject(resp, "stop", 0);
    char *rj2 = cJSON_PrintUnformatted(resp);
    int rc = sse_send(ctx->sock, rj2, NULL);
    free(rj2); cJSON_Delete(resp);
    if (rc < 0) return 1;
    if (srv.max_checkpoints > 0 && model_has_recurrent_state(&srv.model) &&
        srv.checkpoint_interval_gen > 0 && gen_count % srv.checkpoint_interval_gen == 0)
        checkpoint_save(ctx->n_prompt + gen_count - 1);
    checkpoint_rolling_update(ctx->n_prompt + gen_count - 1);
    if (!ctx->ignore_eos && tok == (int)ctx->tokenizer->eos_id) {
        *ctx->stop_type = "eos";
        return 1;
    }
    return 0;
}

typedef struct {
    SOCKET sock; stop_matcher_t *sm; tokenizer_t *tokenizer;
    int n_prompt, n_predict, ignore_eos;
    const char **stop_type; const char **stopping_word;
    int *gen_token_ids;
} spec_ns_ctx_t;
static int spec_ns_emit(void *vctx, int tok, int prev, int gen_count) {
    spec_ns_ctx_t *ctx = (spec_ns_ctx_t *)vctx;
    static char qwen_buf4[64];
    const char *piece;
    if (srv.use_qwen_tok) {
        qwen_tokenize_decode(&srv.qwen_enc, tok, qwen_buf4, sizeof(qwen_buf4));
        piece = qwen_buf4;
    } else {
        piece = tokenizer_decode(ctx->tokenizer, prev, tok);
    }
    if (!piece) piece = "";
    if (gen_count < ctx->n_predict) ctx->gen_token_ids[gen_count] = tok;
    if (srv.max_checkpoints > 0 && model_has_recurrent_state(&srv.model) &&
        srv.checkpoint_interval_gen > 0 && gen_count % srv.checkpoint_interval_gen == 0)
        checkpoint_save(ctx->n_prompt + gen_count - 1);
    checkpoint_rolling_update(ctx->n_prompt + gen_count - 1);
    {
        stop_action_t action;
        stop_matcher_feed(ctx->sm, piece, 0, &action);
        if (action == STOP_FULL) {
            *ctx->stop_type = "word";
            *ctx->stopping_word = stop_matcher_word(ctx->sm);
            if (!*ctx->stopping_word) *ctx->stopping_word = "";
            return 1;
        }
    }
    if (!ctx->ignore_eos && tok == (int)ctx->tokenizer->eos_id) {
        *ctx->stop_type = "eos";
        return 1;
    }
    return 0;
}

static void handle_llama_completion(SOCKET sock, const char *request_body) {
    double t0 = get_time_ms();
    fprintf(stderr, "\n[server] === /completion request start ===\n");

    /* Activate benchmark callback for this request */
    if (g_sbench.n_layers > 0) g_sbench_active = 1;

    cJSON *req = cJSON_ParseWithLength(request_body, strlen(request_body));
    if (!req) {
        http_send(sock, 400, "application/json", "{\"error\":\"Invalid JSON\"}");
        return;
    }

    /* Extract prompt - supports string or array of tokens */
    const char *prompt = NULL;
    /* True byte length of `prompt`; NOT strlen(), which stops at an embedded NUL. */
    size_t prompt_len = 0;
    int *token_prompt = NULL;
    int n_token_prompt = 0;
    int prompt_is_tokens = 0;

    cJSON *p = cJSON_GetObjectItem(req, "prompt");
    if (!p) {
        cJSON_Delete(req);
        http_send(sock, 400, "application/json", "{\"error\":\"'prompt' is required\"}");
        return;
    }

    if (cJSON_IsString(p)) {
        prompt = cJSON_GetStringValue(p);
        /* Real byte length: the prompt may contain embedded NUL bytes, and
         * strlen() would silently truncate it there. */
        prompt_len = cJSON_GetStringLength(p);
        warn_interior_nul(p);
    } else if (cJSON_IsArray(p)) {
        /* Token array prompt */
        n_token_prompt = cJSON_GetArraySize(p);
        token_prompt = (int *)malloc((size_t)n_token_prompt * sizeof(int));
        for (int i = 0; i < n_token_prompt; i++) {
            cJSON *item = cJSON_GetArrayItem(p, i);
            if (cJSON_IsNumber(item))
                token_prompt[i] = (int)cJSON_GetNumberValue(item);
            else if (cJSON_IsString(item)) {
                /* Mixed array with strings - skip for now, require pure tokens */
            }
        }
        prompt_is_tokens = 1;
    } else {
        cJSON_Delete(req);
        http_send(sock, 400, "application/json", "{\"error\":\"'prompt' must be a string or token array\"}");
        return;
    }

    /* Parameters (llama.cpp naming) */
    int n_predict = -1; /* -1 = unlimited (use max_seq_len) */
    /* Same struct, same defaults as /completion and the CLI. This handler used
     * to default top_p to 0.95 while /completion used 0.90. */
    sampling_params_t sparams = SAMPLING_DEFAULTS;
    int seed = -1; /* -1 = random */
    int do_stream = 0;
    int return_tokens = 0;
    int ignore_eos = 0;
    /* cache_prompt: llama.cpp semantics, default true. false = do NOT try to
     * reuse the existing KV cache for this request (re-evaluate the prompt from
     * position 0) while still writing the resulting cache. */
    int cache_prompt = 1;
    char *model_name = NULL;

    cJSON *item;
    if ((item = cJSON_GetObjectItem(req, "n_predict")))
        n_predict = (int)cJSON_GetNumberValue(item);
    /* Also accept OpenAI-style 'max_tokens' as alias for n_predict */
    if ((item = cJSON_GetObjectItem(req, "max_tokens")) && n_predict < 0)
        n_predict = (int)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "temperature")))
        sparams.temperature = (float)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "top_p")))
        sparams.top_p = (float)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "top_k")))
        sparams.top_k = (int)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "min_p")))
        sparams.min_p = (float)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "repeat_penalty")))
        sparams.repeat_penalty = (float)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "repeat_last_n")))
        sparams.repeat_last_n = (int)cJSON_GetNumberValue(item);
    parse_dry_params(req, &sparams);
    sampling_params_check(&sparams);
    const unsigned char *dry_mask = dry_breaker_mask(req, &sparams);
    if ((item = cJSON_GetObjectItem(req, "seed"))) {
        seed = (int)cJSON_GetNumberValue(item);
    }
    if ((item = cJSON_GetObjectItem(req, "stream")) && cJSON_IsTrue(item))
        do_stream = 1;
    if ((item = cJSON_GetObjectItem(req, "return_tokens")) && cJSON_IsTrue(item))
        return_tokens = 1;
    if ((item = cJSON_GetObjectItem(req, "ignore_eos")) && cJSON_IsTrue(item))
        ignore_eos = 1;
    /* Batched speculative decoding (ngram-mod): "speculative": "ngram-mod",
     * with optional "spec_ngram_size_n" (24), "draft_min" (48),
     * "draft_max" (64). Falls back to the sequential loops when disabled
     * or on GPU-active builds (batched forward is CPU-only). */
    int spec_enabled = 0;
    int spec_n_match = SPEC_NGRAM_DEFAULT_MATCH;
    int spec_draft_min = SPEC_NGRAM_DEFAULT_MIN;
    int spec_draft_max = SPEC_NGRAM_DEFAULT_MAX;
    if ((item = cJSON_GetObjectItem(req, "speculative")) && cJSON_IsString(item) &&
        !strcmp(cJSON_GetStringValue(item), "ngram-mod"))
        spec_enabled = 1;
    if ((item = cJSON_GetObjectItem(req, "spec_ngram_size_n")) && cJSON_IsNumber(item))
        spec_n_match = (int)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "draft_min")) && cJSON_IsNumber(item))
        spec_draft_min = (int)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "draft_max")) && cJSON_IsNumber(item))
        spec_draft_max = (int)cJSON_GetNumberValue(item);
    if ((item = cJSON_GetObjectItem(req, "cache_prompt")) && cJSON_IsBool(item))
        cache_prompt = cJSON_IsTrue(item) ? 1 : 0;
    if ((item = cJSON_GetObjectItem(req, "model")) && cJSON_IsString(item))
        model_name = strdup(item->valuestring);

    /* Grammar constraint: request-level override, or fall back to --grammar */
    char *llama_grammar_str = NULL;
    char *llama_grammar_root = NULL;
    if ((item = cJSON_GetObjectItem(req, "grammar")) && cJSON_IsString(item))
        llama_grammar_str = strdup(item->valuestring);
    if ((item = cJSON_GetObjectItem(req, "grammar_root")) && cJSON_IsString(item))
        llama_grammar_root = strdup(item->valuestring);
    const char *llama_eff_grammar = llama_grammar_str ? llama_grammar_str : srv.grammar_str;
    const char *llama_eff_root = llama_grammar_root ? llama_grammar_root : srv.grammar_root;

    stop_matcher_t sm;
    cJSON *stop_item = cJSON_GetObjectItem(req, "stop");
    stop_matcher_init(&sm, stop_item);

    /* return_progress - report prefill progress via SSE */
    int return_progress_llama = 0;
    if ((item = cJSON_GetObjectItem(req, "return_progress")) && cJSON_IsTrue(item))
        return_progress_llama = 1;

    char *prompt_copy = NULL;
    if (prompt) {
        prompt_copy = (char *)malloc(strlen(prompt) + 1);
        strcpy(prompt_copy, prompt);
        prompt = prompt_copy;
    }

    /* kv_cache_file: restore before prefill, save after generation (see
     * slot_restore_file / slot_save_file). */
    char kv_cache_path[2048];
    kv_cache_path[0] = '\0';
    if (kv_cache_file_parse(req, kv_cache_path, sizeof(kv_cache_path)) < 0) {
        http_send(sock, *srv.slot_save_path ? 400 : 501, "application/json",
            "{\"error\":{\"message\":\"'kv_cache_file' must be a plain file name inside --slot-save-path\"}}");
        free(model_name); free((void *)(uintptr_t)prompt);
        stop_matcher_free(&sm);
        cJSON_Delete(req);
        return;
    }

    cJSON_Delete(req);
    fprintf(stderr, "[server] %.1fms: params parsed (stream=%d, n_predict=%d)\n", get_time_ms() - t0, do_stream, n_predict);

    model_t *model = &srv.model;
    tokenizer_t *tokenizer = &srv.tokenizer;

    /* Granite 4.x: default stop on the decoded |im_end| tag (the docling
     * pretokenizer emits role tags as fragments, so the eos ID never
     * appears in the stream) */
    if (sm.n_words == 0 && model->config.is_granite) {
        sm.words[sm.n_words++] = strdup(QW_IM_END);
        if (strlen(QW_IM_END) > sm.max_word_len) sm.max_word_len = (int)strlen(QW_IM_END);
    }

    /* Encode prompt */
    int *ptokens = NULL;
    int n_prompt = 0;
    double t_tok = get_time_ms();
    if (prompt_is_tokens) {
        ptokens = token_prompt;
        n_prompt = n_token_prompt;
        token_prompt = NULL; /* transferred ownership */
    } else {
        int max_pt = (int)prompt_len + 3 + 1;
        ptokens = (int *)malloc((size_t)max_pt * sizeof(int));
        if (srv.use_qwen_tok) {
            /* raw llama-style completion: no BOS for granite (see
             * handle_completion), type-4 tags BPE-split as in llama.cpp */
            if (srv.model.tok_add_bos && srv.qwen_enc.bos_id != 11 &&
                !srv.model.config.is_granite) {
                n_prompt = qwen_tokenize_encode_n(&srv.qwen_enc, prompt, (int)prompt_len, ptokens + 1, max_pt - 1);
                ptokens[0] = srv.qwen_enc.bos_id;
                n_prompt++;
            } else {
                n_prompt = qwen_tokenize_encode_n(&srv.qwen_enc, prompt, (int)prompt_len, ptokens, max_pt);
            }
        } else {
            n_prompt = tokenizer_encode(tokenizer, prompt, ptokens, max_pt, srv.model.tok_add_bos);
        }
        /* If the encoder produced 0 tokens (empty prompt), insert BOS */
        if (n_prompt == 0) {
            ptokens[0] = (srv.use_qwen_tok) ? srv.qwen_enc.bos_id : (int)tokenizer->bos_id;
            n_prompt = 1;
        }
    }
    fprintf(stderr, "[server] %.1fms: tokenized %d tokens (%.1fms)\n", get_time_ms() - t0, n_prompt, get_time_ms() - t_tok);

    /* Init grammar after tokenization */
    server_gbnf_t sg_llama = {0};
    if (llama_eff_grammar) {
        server_gbnf_init(&sg_llama, llama_eff_grammar, llama_eff_root);
        if (sg_llama.active)
            fprintf(stderr, "[server] %.1fms: GBNF grammar loaded (%d rules, %d start states)\n",
                    get_time_ms() - t0, sg_llama.g.n_rules, sg_llama.g.stacks.n);
    }

    /* Client gone during tokenizing? Abandon before touching the KV
     * cache or prefill -- see handle_completion(). */
    if (!client_alive(sock)) {
        fprintf(stderr, "[server] client disconnected during tokenize, abandoning request\n");
        free(ptokens); free(model_name); free((void *)(uintptr_t)prompt);
        stop_matcher_free(&sm);
        server_gbnf_free(&sg_llama);
        return;
    }

    /* Reject if prompt exceeds context size */
    if (n_prompt > model->config.max_seq_len) {
        fprintf(stderr, "[server] ERROR: prompt too large: %d tokens exceeds context size %d, rejecting\n",
                n_prompt, model->config.max_seq_len);
        char errmsg[512];
        snprintf(errmsg, sizeof(errmsg),
            "{\"error\":{\"message\":\"Prompt too large: %d tokens exceeds model context size %d\"}}",
            n_prompt, model->config.max_seq_len);
        http_send(sock, 413, "application/json", errmsg);
        free(ptokens); free(model_name); free((void *)(uintptr_t)prompt);
        stop_matcher_free(&sm);
        server_gbnf_free(&sg_llama);
        return;
    }

    /* kv_cache_file: restore before any prefill, as /slots?action=restore. */
    {
        int n_restored = *kv_cache_path ? slot_restore_file(kv_cache_path, NULL) : 1;
        if (n_restored != -2 && n_restored <= 0) {
            http_send(sock, 500, "application/json",
                "{\"error\":{\"message\":\"Failed to restore kv_cache_file\"}}");
            free(ptokens); free(model_name); free((void *)(uintptr_t)prompt);
            stop_matcher_free(&sm);
            server_gbnf_free(&sg_llama);
            return;
        }
    }

    /* Prompt caching: find shared prefix (honours cache_prompt). */
    int cache_start = kv_cache_match(ptokens, n_prompt, cache_prompt);
    int min_len = n_prompt < srv.last_prompt_len ? n_prompt : srv.last_prompt_len;
    /* Use shared prefix from KV cache. Stale KV data at positions beyond
     * the prompt is harmless during generation (it gets overwritten).
     * When the prompt is fully cached, we step back 1 token below so that
     * at least one token is re-evaluated, preventing a duplicate KV entry. */
    int start_pos = cache_start;
    fprintf(stderr, "[server] %.1fms: KV cache match %d/%d tokens (%d new)\n", get_time_ms() - t0, start_pos, n_prompt, n_prompt - start_pos);

    /* DEBUG: when there's a mismatch, show context around the first differing token */
    if (cache_start < min_len) {
        kv_cache_mismatch_debug(ptokens, cache_start, min_len, tokenizer);
    }

    /* SSM checkpoint restore */
    /* NOTE: gate on model_has_recurrent_state(), NOT config.has_ssm.
     * GLM-5 (KDA) deliberately reports has_ssm=0, so the old test skipped
     * this whole block for it: the MLA latent cache was rewound to
     * cache_start but the KDA state kept the tokens it had already
     * consumed past that point (old tail + previous generation), and the
     * re-prefill ran on top of that contaminated state. */
    if (model_has_recurrent_state(model) && cache_start > 0) {
        int actual = 0;
        if (checkpoint_restore(cache_start, &actual) == 0) {
            start_pos = actual;
            if (actual < srv.last_prompt_len) {
                srv.last_prompt_len = actual;
            }
            checkpoint_restore_log(cache_start, actual, cache_start, 1);
        } else {
            start_pos = 0;
            model_recurrent_state_reset(model);
#ifdef PICOLM_GPU
            if (model->gpu.kv_active) { model_ssm_state_reset_gpu(model); picolm_gpu_kv_cache_clear(model->gpu.device); }
#endif
            checkpoint_restore_log(cache_start, 0, cache_start, 0);
        }
    }

    /* Step back when fully cached to avoid duplicate KV entry (see cache_adjust_stepback) */
    cache_adjust_stepback(model, n_prompt, &start_pos);

#ifdef PICOLM_VIZ
    viz_new_request();   /* fresh picture per request; column 0 = first token processed below */
#endif
    if (start_pos == 0) {
        srv.kv_pos = 0;
        /* Clear checkpoints and reset SSM state on full reprocess */
        checkpoint_clear();
        model_recurrent_state_reset(model);
#ifdef PICOLM_GPU
        if (model->gpu.kv_active) { model_ssm_state_reset_gpu(model); picolm_gpu_kv_cache_clear(model->gpu.device); }
#endif
    }

    /* Do NOT save last_prompt_tokens here -- see the identical note in
     * handle_completion(). Only the post-prefill (n_processed) and
     * generation-end saves may commit cache bookkeeping, and only for
     * rows the forward pass actually wrote. */

    int prompt_only = (n_predict == 0);
    /* Cap n_predict so total context doesn't exceed model limit */
    if (n_predict < 0 || n_prompt + n_predict > model->config.max_seq_len) {
        n_predict = model->config.max_seq_len - n_prompt;
    }
    if (n_prompt == 0) n_prompt = 1; /* force at least 1 token for empty prompt (BOS) */
    if (n_predict <= 0 && !prompt_only) n_predict = 32;

    /* Random seed */
    if (seed < 0) seed = (int)((unsigned int)time(NULL) ^ (unsigned int)(uintptr_t)&seed);

    sampler_t sampler;
    sampler_init(&sampler, &sparams, (uint64_t)seed);
    sampler_set_dry_breakers(&sampler, dry_mask);
    sampler_set_history(&sampler, ptokens, n_prompt);

    /* Build generation_settings JSON */
    cJSON *gen_settings = cJSON_CreateObject();
    cJSON_AddNumberToObject(gen_settings, "n_predict", n_predict);
    cJSON_AddNumberToObject(gen_settings, "temperature", (double)sparams.temperature);
    cJSON_AddNumberToObject(gen_settings, "top_p", (double)sparams.top_p);
    cJSON_AddNumberToObject(gen_settings, "top_k", sparams.top_k);
    cJSON_AddNumberToObject(gen_settings, "min_p", (double)sparams.min_p);
    cJSON_AddNumberToObject(gen_settings, "repeat_penalty", (double)sparams.repeat_penalty);
    cJSON_AddNumberToObject(gen_settings, "repeat_last_n", sparams.repeat_last_n);
    cJSON_AddNumberToObject(gen_settings, "dry_multiplier", (double)sparams.dry_multiplier);
    cJSON_AddNumberToObject(gen_settings, "dry_base", (double)sparams.dry_base);
    cJSON_AddNumberToObject(gen_settings, "dry_allowed_length", sparams.dry_allowed_length);
    cJSON_AddNumberToObject(gen_settings, "dry_penalty_last_n", sparams.dry_penalty_last_n);
    cJSON_AddNumberToObject(gen_settings, "seed", seed);

    double t_start = get_time_ms();
    double t_prefill_end = 0;

    if (do_stream) {
        /* Buffer for generated tokens (for KV cache persistence) */
        int *gen_tok_buf = (int *)malloc((size_t)(n_predict + 1) * sizeof(int));
        int gen_tok_count = 0;

        /* Streaming: SSE per token, HTTP chunked transfer encoding */
        char hdr[256];
        snprintf(hdr, sizeof(hdr),
            "HTTP/1.1 200 OK\r\n"
            "Content-Type: text/event-stream\r\n"
            "Cache-Control: no-cache\r\n"
            "Transfer-Encoding: chunked\r\n"
            
            "Access-Control-Allow-Origin: *\r\n"
            "\r\n");
        send(sock, hdr, strlen(hdr), 0);
        fprintf(stderr, "[server] %.1fms: HTTP headers sent (streaming)\n", get_time_ms() - t0);

        /* gen_count declared below after prefill section */
        const char *stop_type = "none";
        const char *stopping_word = "";
        stop_matcher_reset(&sm);

        /* If the entire prompt is cached (start_pos >= n_prompt), step back
         * to position n_prompt - 1 so model_forward produces correct logits
         * for sampling the first generated token. The KV cache at that
         * position is already valid from the previous request. */
        int gen_start = start_pos;
        if (gen_start >= n_prompt) {
            gen_start = n_prompt - 1;
        }
        /* The token for position gen_start is ptokens[gen_start] (the token
         * stored at that position), not ptokens[gen_start-1]. For the normal
         * case (gen_start < n_prompt), the loop condition pos < n_prompt - 1
         * will advance token to ptokens[pos+1]. For the step-back case,
         * gen_start == n_prompt - 1, so we need token = ptokens[n_prompt-1]. */
        int token = ptokens[gen_start];

        /* ---- Prefill phase ---- */
        float *logits = NULL;
        int n_prefill = n_prompt - start_pos;
        fprintf(stderr, "[server] %.1fms: starting prefill (%d tokens, %s, %d threads)\n", get_time_ms() - t0, n_prefill, model->config.has_ssm ? (model->ssm_batched_prefill ? "SSM batched" : "SSM per-token") : "batched", tensor_get_threads());

        /* Track how many prompt tokens were actually processed */
        int n_processed = start_pos;
        if (n_prefill > 0) {
            /* Checkpoint-aware prefill */
            logits = prefill_with_checkpoints(sock, model, ptokens + start_pos, n_prefill, start_pos, &n_processed, 1,
                                              return_progress_llama, n_prompt, start_pos, t_start);
        }
        /* else: fully cached */

        t_prefill_end = get_time_ms();
        fprintf(stderr, "[server] %.1fms: prefill done (%.1fms, %d/%d tokens)\n", get_time_ms() - t0, t_prefill_end - t_start, n_processed, n_prompt);

        /* Save cache: only the tokens actually processed */
        if (n_processed > srv.max_last_prompt) {
            srv.max_last_prompt = n_processed * 2;
            srv.last_prompt_tokens = (int *)realloc(srv.last_prompt_tokens, (size_t)srv.max_last_prompt * sizeof(int));
        }
        memcpy(srv.last_prompt_tokens, ptokens, (size_t)n_processed * sizeof(int));
        srv.last_prompt_len = n_processed;
        srv.kv_pos = n_processed;

        if (n_processed < n_prompt) {
            /* Client disconnected during prefill */
            fprintf(stderr, "[server] prefill cancelled at token %d/%d\n", n_processed, n_prompt);
            free(model_name); free((void *)(uintptr_t)prompt); free(ptokens);
            stop_matcher_free(&sm);
            server_gbnf_free(&sg_llama);
            sampler_free(&sampler);
            return;
        }

        fprintf(stderr, "[server] %.1fms: starting generation (%d threads)\n", get_time_ms() - t0, tensor_get_threads());

        /* ---- Generation phase ---- */
        if (srv.rolling_checkpoint_data && model_has_recurrent_state(model)) {
            checkpoint_protect_tail();
            srv.rolling_checkpoint_active = 1;
            srv.rolling_checkpoint_last_ms = get_time_ms(); /* first update after interval */
        }
        if (n_prefill <= 0) {
            token = ptokens[n_prompt - 1];
            logits = server_model_forward(model, token, n_prompt);
        }

        int gen_count = 0;
        /* See KV_WRITTEN in handle_completion(): generated tokens actually
         * evaluated. gen_count is not it -- the stop/EOS paths increment it and
         * break WITHOUT forwarding the sampled token, so the KV cache ends one
         * row earlier than gen_count claims. */
        int gen_written = 0;
        token = ptokens[n_prompt - 1];
        /* Batched speculative path (ngram-mod), CPU only. */
        if (spec_enabled && logits && spec_n_match > 0 && spec_draft_max > 0) {
            extern int server_spec_batched_ok(model_t *);
            if (server_spec_batched_ok(model)) {
                spec_stream_ctx_t sc;
                memset(&sc, 0, sizeof(sc));
                sc.sock = sock; sc.sm = &sm; sc.tokenizer = tokenizer;
                sc.n_prompt = n_prompt; sc.n_predict = n_predict;
                sc.return_tokens = return_tokens; sc.ignore_eos = ignore_eos;
                sc.stop_type = &stop_type; sc.stopping_word = &stopping_word;
                sc.gen_tok_buf = gen_tok_buf; sc.gen_tok_count = &gen_tok_count;
                server_spec_ctx_t sctx;
                memset(&sctx, 0, sizeof(sctx));
                sctx.sock = sock; sctx.model = model; sctx.tokenizer = tokenizer;
                sctx.sampler = &sampler; sctx.sg = &sg_llama;
                sctx.ptokens = ptokens; sctx.n_prompt = n_prompt;
                sctx.max_tokens = n_predict; sctx.ignore_eos = ignore_eos;
                sctx.emit_ctx = &sc; sctx.emit = spec_stream_emit;
                server_generate_spec_batched(&sctx, logits, spec_n_match, spec_draft_min,
                                            spec_draft_max, &gen_written);
                gen_count = sctx.gen_count;
                if (strcmp(stop_type, "none") == 0 && gen_count >= n_predict)
                    stop_type = "limit";
            }
        }
        if (!spec_enabled || !logits || gen_count == 0) {
            /* Sequential fallback (also runs when spec was disabled, or when
             * the batched path produced no tokens because entry logits were
             * missing -- in which case the loop below is a no-op). */
            for (int pos = n_prompt; pos < n_prompt + n_predict && logits; pos++) {
                if (!client_alive(sock)) break;
                server_gbnf_apply(&sg_llama, logits);
                int next = sampler_sample(&sampler, logits, model->config.vocab_size);
                server_gbnf_accept(&sg_llama, next);
                debug_print_token(next);
                if (gen_tok_count < n_predict + 1) gen_tok_buf[gen_tok_count++] = next;
                static char qwen_buf3[64];
                const char *piece;
                if (srv.use_qwen_tok) {
                    qwen_tokenize_decode(&srv.qwen_enc, next, qwen_buf3, sizeof(qwen_buf3));
                    piece = qwen_buf3;
                } else {
                    piece = tokenizer_decode(tokenizer, token, next);
                }
                if (!piece) piece = "";
                stop_action_t action;
                const char *send_piece = stop_matcher_feed(&sm, piece, 1, &action);
                int stopped = (action == STOP_FULL);
                if (stopped) {
                    stop_type = "word";
                    stopping_word = stop_matcher_word(&sm);
                    if (!stopping_word) stopping_word = "";
                }
                if (!stopped && !ignore_eos && next == (int)tokenizer->eos_id) {
                    const char *tail = stop_matcher_flush(&sm);
                    if (tail[0]) send_piece = tail;
                }
                cJSON *resp = cJSON_CreateObject();
                cJSON_AddStringToObject(resp, "content", send_piece);
                if (return_tokens || do_stream) {
                    cJSON *tok_arr = cJSON_CreateArray();
                    cJSON_AddNumberToObject(tok_arr, "", next);
                    cJSON_AddItemToObject(resp, "tokens", tok_arr);
                }
                if (stopped || (!ignore_eos && next == (int)tokenizer->eos_id) || server_gbnf_done(&sg_llama)) {
                    if (!stopped) stop_type = "eos";
                    cJSON_AddBoolToObject(resp, "stop", 1);
                    { char *rj = cJSON_PrintUnformatted(resp); sse_send(sock, rj, NULL); free(rj); }
                    cJSON_Delete(resp);
                    gen_count++;
                    break;
                }
                cJSON_AddBoolToObject(resp, "stop", 0);
                char *rj2 = cJSON_PrintUnformatted(resp);
                int send_rc = sse_send(sock, rj2, NULL);
                free(rj2);
                cJSON_Delete(resp);
                if (send_rc < 0) break;
                gen_count++;
                if (srv.max_checkpoints > 0 && model_has_recurrent_state(model) &&
                    srv.checkpoint_interval_gen > 0 && gen_count % srv.checkpoint_interval_gen == 0)
                    checkpoint_save(n_prompt + gen_count - 1);
                checkpoint_rolling_update(n_prompt + gen_count - 1);
                if (!ignore_eos && next == (int)tokenizer->eos_id) {
                    stop_type = "eos";
                    break;
                }
                token = next;
                logits = server_model_forward(model, token, pos);
                gen_written++;
            }
        }

        if (strcmp(stop_type, "none") == 0 && gen_count >= n_predict)
            stop_type = "limit";

        /* Rolling checkpoint deliberately NOT cleared here; see the note
         * at the first generation loop in handle_completion(). */

        double t_end = get_time_ms();
        double t_prefill_ms = t_prefill_end > 0 ? t_prefill_end - t_start : t_end - t_start;
        double gen_ms = t_prefill_end > 0 ? t_end - t_prefill_end : t_end - t_start;

        /* Generation ended without a full stop match (EOS / n_predict / etc):
         * release any withheld partial-match tail so it is not lost. */
        if (stop_action_not_full(&sm) && client_alive(sock)) {
            const char *tail = stop_matcher_flush(&sm);
            if (tail[0]) {
                cJSON *tr = cJSON_CreateObject();
                cJSON_AddStringToObject(tr, "content", tail);
                cJSON_AddBoolToObject(tr, "stop", 0);
                char *tj = cJSON_PrintUnformatted(tr);
                sse_send(sock, tj, NULL);
                free(tj);
                cJSON_Delete(tr);
            }
        }

        /* Final timing SSE */
        cJSON *final = cJSON_CreateObject();
        cJSON_AddStringToObject(final, "content", "");
        cJSON_AddBoolToObject(final, "stop", 1);
        cJSON_AddStringToObject(final, "stop_type", stop_type);
        cJSON_AddStringToObject(final, "stopping_word", stopping_word);
        cJSON_AddNumberToObject(final, "tokens_evaluated", n_prompt);
        /* tokens_cached = what the KV cache actually holds (see KV_WRITTEN);
         * gen_count includes the never-forwarded last sample. */
        cJSON_AddNumberToObject(final, "tokens_cached", n_prompt + gen_written);
        cJSON *timings_c = cJSON_CreateObject();
        cJSON_AddNumberToObject(timings_c, "cache_n", start_pos);
        cJSON_AddNumberToObject(timings_c, "prompt_n", n_prompt - start_pos);
        cJSON_AddNumberToObject(timings_c, "prompt_ms", t_prefill_ms);
        cJSON_AddNumberToObject(timings_c, "prompt_per_token_ms", (n_prompt - start_pos) > 0 ? t_prefill_ms / (n_prompt - start_pos) : 0);
        cJSON_AddNumberToObject(timings_c, "prompt_per_second", (n_prompt - start_pos) > 0 ? (n_prompt - start_pos) / (t_prefill_ms / 1000.0) : 0);
        cJSON_AddNumberToObject(timings_c, "predicted_n", gen_count);
        cJSON_AddNumberToObject(timings_c, "predicted_ms", gen_ms);
        cJSON_AddNumberToObject(timings_c, "predicted_per_token_ms", gen_count > 0 ? gen_ms / gen_count : 0);
        cJSON_AddNumberToObject(timings_c, "predicted_per_second", gen_count > 0 ? gen_count / (gen_ms / 1000.0) : 0);
        cJSON_AddItemToObject(final, "timings", timings_c);
        if (client_alive(sock)) {
            char *fj = cJSON_PrintUnformatted(final);
            sse_send(sock, fj, NULL);
            free(fj);
            send_chunked(sock, "", 0);
        } else {
            /* Client disconnected during generation, don't try to send final chunk */
        }
        cJSON_Delete(final);

        /* Save prompt + generated tokens for next request.
         * gen_written, not gen_count: only the forwarded tokens have KV rows
         * (see KV_WRITTEN), and a cached position must never claim a token the
         * model never evaluated -- that is what let the prompt-cache prefix
         * match land on a stale row and corrupt the next request. */
        int total_ctx_c = n_prompt + gen_written;
        if (total_ctx_c > srv.max_last_prompt) {
            srv.max_last_prompt = total_ctx_c * 2;
            srv.last_prompt_tokens = (int *)realloc(srv.last_prompt_tokens, (size_t)srv.max_last_prompt * sizeof(int));
        }
        memcpy(srv.last_prompt_tokens, ptokens, (size_t)n_prompt * sizeof(int));
        memcpy(srv.last_prompt_tokens + n_prompt, gen_tok_buf, (size_t)gen_written * sizeof(int));
        srv.last_prompt_len = total_ctx_c;
        srv.kv_pos = total_ctx_c;
        free(gen_tok_buf);

        if (*kv_cache_path) slot_save_file(kv_cache_path, NULL, NULL, NULL);

        fprintf(stderr, "\n[server] /completion: prompt %d new+%d cached in %.0fms (%.1f tok/s), gen %d in %.0fms (%.1f tok/s)\n",
                n_prompt - start_pos, start_pos, t_prefill_ms,
                (n_prompt - start_pos) > 0 ? (n_prompt - start_pos) / (t_prefill_ms / 1000.0) : 0,
                gen_count, gen_ms, gen_count > 0 ? gen_count / (gen_ms / 1000.0) : 0);
    } else {
        /* Non-streaming: collect all tokens, build one big response */
        fprintf(stderr, "[server] %.1fms: non-streaming path\n", get_time_ms() - t0);
        double t_prefill_end_ns = 0;
        int gen_start_ns = start_pos;
        if (gen_start_ns >= n_prompt) {
            gen_start_ns = n_prompt - 1;
        }
        int token = ptokens[gen_start_ns];
        int gen_count = 0;
        int gen_written_cn = 0;                 /* see KV_WRITTEN */
        const char *stop_type = "none";
        const char *stopping_word = "";
        stop_matcher_reset(&sm);
        int *gen_token_ids = (int *)malloc((size_t)n_predict * sizeof(int));

        /* ---- Prefill phase ---- */
        float *logits_ns2 = NULL;
        int n_prefill_ns2 = n_prompt - start_pos;
        fprintf(stderr, "[server] %.1fms: starting prefill (%d tokens, %s, %d threads)\n", get_time_ms() - t0, n_prefill_ns2, model->config.has_ssm ? (model->ssm_batched_prefill ? "SSM batched" : "SSM per-token") : "batched", tensor_get_threads());

        /* Track how many prompt tokens were actually processed */
        int n_processed_ns2 = start_pos;
        if (n_prefill_ns2 > 0) {
            /* Checkpoint-aware prefill */
            logits_ns2 = prefill_with_checkpoints(sock, model, ptokens + start_pos, n_prefill_ns2, start_pos, &n_processed_ns2, 1,
                                                  0, n_prompt, cache_start, t_start);
        }

        t_prefill_end_ns = get_time_ms();
        fprintf(stderr, "[server] %.1fms: prefill done (%.1fms, %d/%d tokens)\n", get_time_ms() - t0, t_prefill_end_ns - t_start, n_processed_ns2, n_prompt);

        /* Save cache: only the tokens actually processed */
        if (n_processed_ns2 > srv.max_last_prompt) {
            srv.max_last_prompt = n_processed_ns2 * 2;
            srv.last_prompt_tokens = (int *)realloc(srv.last_prompt_tokens, (size_t)srv.max_last_prompt * sizeof(int));
        }
        memcpy(srv.last_prompt_tokens, ptokens, (size_t)n_processed_ns2 * sizeof(int));
        srv.last_prompt_len = n_processed_ns2;
        srv.kv_pos = n_processed_ns2;

        if (n_processed_ns2 < n_prompt) {
            /* Client disconnected during prefill */
            fprintf(stderr, "[server] prefill cancelled at token %d/%d\n", n_processed_ns2, n_prompt);
            free(gen_token_ids);
            free(model_name); free((void *)(uintptr_t)prompt); free(token_prompt); free(ptokens);
            stop_matcher_free(&sm);
            server_gbnf_free(&sg_llama);
            sampler_free(&sampler);
            return;
        }

        fprintf(stderr, "[server] %.1fms: starting generation (%d threads)\n", get_time_ms() - t0, tensor_get_threads());
        fprintf(stderr, "[DBG] env: LOGITS_DUMP=%s SSM_PREFILL_CPU=%s PREFILL_CPU=%s GPU_PATH=%s\n",
            getenv("PICOLM_LOGITS_DUMP")?getenv("PICOLM_LOGITS_DUMP"):"(null)",
            getenv("PICOLM_SSM_PREFILL_CPU")?getenv("PICOLM_SSM_PREFILL_CPU"):"(null)",
            getenv("PICOLM_PREFILL_CPU")?getenv("PICOLM_PREFILL_CPU"):"(null)",
            getenv("PICOLM_GPU_PATH")?getenv("PICOLM_GPU_PATH"):"(null)");
        fflush(stderr);

        /* ---- Generation phase ---- */
        if (srv.rolling_checkpoint_data && model_has_recurrent_state(model)) {
            checkpoint_protect_tail();
            srv.rolling_checkpoint_active = 1;
            srv.rolling_checkpoint_last_ms = get_time_ms(); /* first update after interval */
        }
        if (n_prefill_ns2 <= 0) {
            token = ptokens[n_prompt - 1];
            logits_ns2 = server_model_forward(model, token, n_prompt);
        }

        token = ptokens[n_prompt - 1];
        /* Batched speculative path (ngram-mod), CPU only. */
        int spec_used = 0;
        if (spec_enabled && logits_ns2 && spec_n_match > 0 && spec_draft_max > 0 &&
            server_spec_batched_ok(model)) {
            spec_ns_ctx_t nctx;
            memset(&nctx, 0, sizeof(nctx));
            nctx.sock = sock; nctx.sm = &sm; nctx.tokenizer = tokenizer;
            nctx.n_prompt = n_prompt; nctx.n_predict = n_predict;
            nctx.ignore_eos = ignore_eos;
            nctx.stop_type = &stop_type; nctx.stopping_word = &stopping_word;
            nctx.gen_token_ids = gen_token_ids;
            server_spec_ctx_t sctx;
            memset(&sctx, 0, sizeof(sctx));
            sctx.sock = sock; sctx.model = model; sctx.tokenizer = tokenizer;
            sctx.sampler = &sampler; sctx.sg = &sg_llama;
            sctx.ptokens = ptokens; sctx.n_prompt = n_prompt;
            sctx.max_tokens = n_predict; sctx.ignore_eos = ignore_eos;
            sctx.emit_ctx = &nctx; sctx.emit = spec_ns_emit;
            server_generate_spec_batched(&sctx, logits_ns2, spec_n_match, spec_draft_min,
                                         spec_draft_max, &gen_written_cn);
            gen_count = sctx.gen_count;
            spec_used = 1;
            if (strcmp(stop_type, "none") == 0 && gen_count >= n_predict)
                stop_type = "limit";
            /* gen_token_ids beyond gen_count may hold stale entries from a
             * previous choice; the response only reads gen_count entries. */
        }
        if (!spec_used) {
            for (int pos = n_prompt; pos < n_prompt + n_predict && logits_ns2; pos++) {
                if (!client_alive(sock)) {
                    fprintf(stderr, "\n[server] /completion non-stream: client disconnected at pos %d\n", pos);
                    break;
                }
                server_gbnf_apply(&sg_llama, logits_ns2);
                int next = sampler_sample(&sampler, logits_ns2, model->config.vocab_size);
                server_gbnf_accept(&sg_llama, next);
                debug_print_token(next);
                static char qwen_buf4[64];
                const char *piece;
                if (srv.use_qwen_tok) {
                    qwen_tokenize_decode(&srv.qwen_enc, next, qwen_buf4, sizeof(qwen_buf4));
                    piece = qwen_buf4;
                } else {
                    piece = tokenizer_decode(tokenizer, token, next);
                }
                if (!piece) piece = "";
                gen_token_ids[gen_count] = next;
                gen_count++;
                if (srv.max_checkpoints > 0 && model_has_recurrent_state(model) &&
                    srv.checkpoint_interval_gen > 0 && gen_count % srv.checkpoint_interval_gen == 0)
                    checkpoint_save(n_prompt + gen_count - 1);
                checkpoint_rolling_update(n_prompt + gen_count - 1);
                {
                    stop_action_t action;
                    stop_matcher_feed(&sm, piece, 0, &action);
                    if (action == STOP_FULL) {
                        stop_type = "word";
                        stopping_word = stop_matcher_word(&sm);
                        if (!stopping_word) stopping_word = "";
                        gen_count--;
                    }
                }
                if (strcmp(stop_type, "word") == 0) break;
                if (!ignore_eos && next == (int)tokenizer->eos_id) {
                    stop_type = "eos";
                    break;
                }
                if (server_gbnf_done(&sg_llama)) { stop_type = "stop"; break; }
                if (gen_count >= n_predict) { stop_type = "limit"; break; }
                token = next;
                logits_ns2 = server_model_forward(model, token, pos);
                gen_written_cn++;                   /* see KV_WRITTEN */
                if (getenv("PICOLM_LOGITS_DUMP"))
                    dump_top_logits("LOGITS", logits_ns2, model->config.vocab_size, pos, 5);
            }
        }

        /* Rolling checkpoint deliberately NOT cleared here; see the note
         * at the first generation loop in handle_completion(). */

        double t_end = get_time_ms();
        double t_prefill_ms_ns = t_prefill_end_ns > 0 ? t_prefill_end_ns - t_start : t_end - t_start;
        double gen_ms = t_prefill_end_ns > 0 ? t_end - t_prefill_end_ns : t_end - t_start;

        /* Build response */
        cJSON *resp = cJSON_CreateObject();
        cJSON_AddStringToObject(resp, "content", stop_matcher_text(&sm));

        if (return_tokens) {
            cJSON *tok_arr = cJSON_CreateArray();
            for (int i = 0; i < gen_count; i++)
                cJSON_AddNumberToObject(tok_arr, "", gen_token_ids[i]);
            cJSON_AddItemToObject(resp, "tokens", tok_arr);
        }

        cJSON_AddStringToObject(resp, "stop_type", stop_type);
        cJSON_AddStringToObject(resp, "stopping_word", stopping_word);
        cJSON_AddNumberToObject(resp, "tokens_evaluated", n_prompt);
        cJSON_AddNumberToObject(resp, "tokens_cached", n_prompt + gen_written_cn);
        cJSON_AddNumberToObject(resp, "tokens_predicted", gen_count);

        if (model_name) cJSON_AddStringToObject(resp, "model", model_name);
        else cJSON_AddStringToObject(resp, "model", "pico");

        cJSON_AddItemToObject(resp, "generation_settings", gen_settings);

        /* Timings */
        cJSON *timings = cJSON_CreateObject();
        cJSON_AddNumberToObject(timings, "cache_n", start_pos);
        cJSON_AddNumberToObject(timings, "prompt_n", n_prompt - start_pos);
        cJSON_AddNumberToObject(timings, "prompt_ms", t_prefill_ms_ns);
        cJSON_AddNumberToObject(timings, "prompt_per_token_ms", (n_prompt - start_pos) > 0 ? t_prefill_ms_ns / (n_prompt - start_pos) : 0);
        cJSON_AddNumberToObject(timings, "prompt_per_second", (n_prompt - start_pos) > 0 ? (n_prompt - start_pos) / (t_prefill_ms_ns / 1000.0) : 0);
        cJSON_AddNumberToObject(timings, "predicted_n", gen_count);
        cJSON_AddNumberToObject(timings, "predicted_ms", gen_ms);
        cJSON_AddNumberToObject(timings, "predicted_per_token_ms", gen_count > 0 ? gen_ms / gen_count : 0);
        cJSON_AddNumberToObject(timings, "predicted_per_second", gen_count > 0 ? gen_count / (gen_ms / 1000.0) : 0);
        cJSON_AddItemToObject(resp, "timings", timings);

        char *json = cJSON_PrintUnformatted(resp);
        http_send(sock, 200, "application/json", json);
        free(json);
        cJSON_Delete(resp);

        srv.kv_pos = n_prompt;

        /* Save prompt + generated tokens for next request.
         * gen_written_cn, not gen_count: the last sampled token was never
         * forwarded when generation ended on a stop word / EOS / limit, so the
         * cache holds one row fewer than gen_count tokens (see KV_WRITTEN). */
        int total_ctx_cn = n_prompt + gen_written_cn;
        if (total_ctx_cn > srv.max_last_prompt) {
            srv.max_last_prompt = total_ctx_cn * 2;
            srv.last_prompt_tokens = (int *)realloc(srv.last_prompt_tokens, (size_t)srv.max_last_prompt * sizeof(int));
        }
        memcpy(srv.last_prompt_tokens, ptokens, (size_t)n_prompt * sizeof(int));
        memcpy(srv.last_prompt_tokens + n_prompt, gen_token_ids, (size_t)gen_written_cn * sizeof(int));
        srv.last_prompt_len = total_ctx_cn;
        srv.kv_pos = total_ctx_cn;

        if (*kv_cache_path) slot_save_file(kv_cache_path, NULL, NULL, NULL);

        fprintf(stderr, "\n[server] /completion: prompt %d new+%d cached in %.0fms (%.1f tok/s), gen %d in %.0fms (%.1f tok/s)\n",
                n_prompt - start_pos, start_pos, t_prefill_ms_ns,
                (n_prompt - start_pos) > 0 ? (n_prompt - start_pos) / (t_prefill_ms_ns / 1000.0) : 0,
                gen_count, gen_ms, gen_count > 0 ? gen_count / (gen_ms / 1000.0) : 0);

        free(gen_token_ids);
    }

    free(prompt_copy);
    free(token_prompt);
    free(model_name);
    free(ptokens);
    stop_matcher_free(&sm);
    server_gbnf_free(&sg_llama);
    free(llama_grammar_str);
    free(llama_grammar_root);
    sampler_free(&sampler);

    /* Deactivate benchmark callback */
    g_sbench_active = 0;
}

/* ---- Endpoint: POST /tokenize ---- */
static void handle_tokenize(SOCKET sock, const char *request_body) {
    cJSON *root = cJSON_Parse(request_body);
    if (!root) {
        http_send(sock, 400, "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
        return;
    }

    cJSON *content_obj = cJSON_GetObjectItem(root, "content");
    if (!content_obj || !cJSON_IsString(content_obj)) {
        cJSON_Delete(root);
        http_send(sock, 400, "application/json", "{\"error\":{\"message\":\"'content' required (string)\"}}");
        return;
    }
    const char *content = content_obj->valuestring;
    /* Real byte length: content may contain embedded NUL bytes (cJSON preserves
     * a raw 0x00 and \u0000 escapes). strlen() would truncate there, and a
     * strlen-sized buffer would also be too small for the full text. */
    size_t content_len = cJSON_GetStringLength(content_obj);
    warn_interior_nul(content_obj);

    int add_special = 0;
    cJSON *add_special_obj = cJSON_GetObjectItem(root, "add_special");
    if (add_special_obj && cJSON_IsBool(add_special_obj))
        add_special = cJSON_IsTrue(add_special_obj);

    int parse_special = 1;
    cJSON *parse_special_obj = cJSON_GetObjectItem(root, "parse_special");
    if (parse_special_obj && cJSON_IsBool(parse_special_obj))
        parse_special = cJSON_IsTrue(parse_special_obj);

    int with_pieces = 0;
    cJSON *with_pieces_obj = cJSON_GetObjectItem(root, "with_pieces");
    if (with_pieces_obj && cJSON_IsBool(with_pieces_obj))
        with_pieces = cJSON_IsTrue(with_pieces_obj);

    (void)parse_special; /* BPE tokenizer doesn't need special token parsing */

    int max_tokens = (int)(content_len + 2); /* 1 byte >= 1 token, +1 for BOS */
    int *tokens = (int *)malloc((size_t)max_tokens * sizeof(int));
    int n_tokens = 0;

    if (srv.use_qwen_tok) {
        n_tokens = qwen_tokenize_encode_n(&srv.qwen_enc, content, (int)content_len, tokens, max_tokens);
        if (add_special && n_tokens < max_tokens) {
            /* Shift tokens right and prepend BOS */
            for (int i = n_tokens; i > 0; i--) tokens[i] = tokens[i - 1];
            tokens[0] = (int) srv.qwen_enc.bos_id;
            n_tokens++;
        }
    } else {
        n_tokens = tokenizer_encode(&srv.tokenizer, content, tokens, max_tokens, add_special);
    }

    cJSON *result = cJSON_CreateObject();
    cJSON *tokens_arr = cJSON_CreateArray();

    if (with_pieces) {
        for (int i = 0; i < n_tokens; i++) {
            cJSON *tok_obj = cJSON_CreateObject();
            cJSON_AddNumberToObject(tok_obj, "id", tokens[i]);

            const char *piece = NULL;
            char piece_buf[64] = {0};
            if (srv.use_qwen_tok) {
                qwen_tokenize_decode(&srv.qwen_enc, tokens[i], piece_buf, sizeof(piece_buf));
                piece = piece_buf;
            } else {
                piece = tokenizer_decode(&srv.tokenizer, i > 0 ? tokens[i - 1] : -1, tokens[i]);
            }
            if (piece && piece[0]) {
                cJSON_AddStringToObject(tok_obj, "piece", piece);
            } else {
                cJSON_AddStringToObject(tok_obj, "piece", "");
            }
            cJSON_AddItemToArray(tokens_arr, tok_obj);
        }
    } else {
        for (int i = 0; i < n_tokens; i++) {
            cJSON_AddItemToArray(tokens_arr, cJSON_CreateNumber(tokens[i]));
        }
    }
    cJSON_AddItemToObject(result, "tokens", tokens_arr);

    char *json = cJSON_PrintUnformatted(result);
    cJSON_Delete(result);
    cJSON_Delete(root);
    free(tokens);

    http_send(sock, 200, "application/json", json);
    free(json);
}

/* ---- Endpoint: POST /detokenize ---- */
static void handle_detokenize(SOCKET sock, const char *request_body) {
    cJSON *root = cJSON_Parse(request_body);
    if (!root) {
        http_send(sock, 400, "application/json", "{\"error\":{\"message\":\"Invalid JSON\"}}");
        return;
    }

    cJSON *tokens_obj = cJSON_GetObjectItem(root, "tokens");
    if (!tokens_obj || !cJSON_IsArray(tokens_obj)) {
        cJSON_Delete(root);
        http_send(sock, 400, "application/json", "{\"error\":{\"message\":\"'tokens' required (array of ints)\"}}");
        return;
    }

    int n = cJSON_GetArraySize(tokens_obj);
    size_t text_cap = (size_t)n * 16 + 1;
    char *text = (char *)malloc(text_cap);
    text[0] = '\0';
    int text_len = 0;

    for (int i = 0; i < n; i++) {
        cJSON *tok = cJSON_GetArrayItem(tokens_obj, i);
        if (!cJSON_IsNumber(tok)) continue;
        int tid = (int)tok->valueint;

        const char *piece = NULL;
        char piece_buf[64] = {0};
        if (srv.use_qwen_tok) {
            qwen_tokenize_decode(&srv.qwen_enc, tid, piece_buf, sizeof(piece_buf));
            piece = piece_buf;
        } else {
            piece = tokenizer_decode(&srv.tokenizer, i > 0 ? (int)cJSON_GetArrayItem(tokens_obj, i - 1)->valueint : -1, tid);
        }
        if (piece && piece[0]) {
            int plen = (int)strlen(piece);
            if ((size_t)(text_len + plen + 1) <= text_cap) {
                memcpy(text + text_len, piece, (size_t)plen);
                text_len += plen;
                text[text_len] = '\0';
            }
        }
    }

    cJSON *result = cJSON_CreateObject();
    cJSON *content = cJSON_CreateString(text);
    cJSON_AddItemToObject(result, "content", content);

    char *json = cJSON_PrintUnformatted(result);
    cJSON_Delete(result);
    cJSON_Delete(root);
    free(text);

    http_send(sock, 200, "application/json", json);
    free(json);
}

/* ---- Request Router ---- */

static void handle_slots(SOCKET sock);  /* fwd decl */

/* Match /slots, /v1/slots, /slots/0, /v1/slots/0 (llama.cpp compat) */
static int is_slots_path(const char *path) {
    if (strcmp(path, "/slots") == 0) return 1;
    if (strcmp(path, "/v1/slots") == 0) return 1;
    if (strcmp(path, "/slots/0") == 0) return 1;
    if (strcmp(path, "/v1/slots/0") == 0) return 1;
    return 0;
}

static void handle_request(SOCKET sock) {
    char method[16], path[512];
    srv.sock_in_buf = sock;
    int header_len = http_parse_request(method, sizeof(method), path, sizeof(path));
    if (header_len >= 0) {
        strncpy(srv.recv_path, path, sizeof(srv.recv_path) - 1);
        srv.recv_path[sizeof(srv.recv_path) - 1] = '\0';
    }
    if (header_len < 0) {
        return;
    }

    /* Strip query string from path for routing */
    char *qmark = strchr(path, '?');
    if (qmark) *qmark = '\0';

    /* Read body if this is a POST */
    if (strcmp(method, "POST") == 0) {
        int body_rc = http_read_body(header_len);
        if (body_rc == -2) {
            http_send(sock, 400, "application/json",
                      "{\"error\":{\"message\":\"Invalid Content-Length\"}}");
            return;
        }
        if (body_rc < 0) return;
    }

    char *body_start = strstr(srv.recv_buf, "\r\n\r\n");
    if (!body_start) body_start = srv.recv_buf + header_len;
    else body_start += 4;
    
    if (strcmp(method, "GET") == 0) {
        if (strcmp(path, "/v1/models") == 0) {
            handle_list_models(sock, srv.model_path);
        } else if (strcmp(path, "/props") == 0 || strcmp(path, "/v1/props") == 0) {
            handle_props(sock);
        } else if (is_slots_path(path)) {
            handle_slots(sock);
        } else if (strcmp(path, "/") == 0) {
            http_send(sock, 200, "text/plain", "PicoLM server running\n");
        } else if (strcmp(path, "/health") == 0 || strcmp(path, "/v1/health") == 0) {
            if (!srv.model_loaded) {
                http_send(sock, 503, "application/json",
                    "{\"error\":{\"code\":503,\"message\":\"Loading model\",\"type\":\"unavailable_error\"}}");
            } else {
                http_send(sock, 200, "application/json", "{\"status\":\"ok\"}");
            }
        } else {
            http_send(sock, 404, "application/json", "{\"error\":{\"message\":\"Not found\"}}");
        }
    } else if (strcmp(method, "POST") == 0) {
        if (!srv.model_loaded) {
            http_send(sock, 503, "application/json", "{\"error\":{\"message\":\"Model not loaded\"}}");
            return;
        }
        srv.is_processing = 1;
        if (strcmp(path, "/v1/chat/completions") == 0) {
            handle_completion(sock, body_start, 1);
        } else if (strcmp(path, "/v1/completions") == 0) {
            handle_completion(sock, body_start, 0);
        } else if (strcmp(path, "/completion") == 0) {
            handle_llama_completion(sock, body_start);
        } else if (strcmp(path, "/tokenize") == 0) {
            handle_tokenize(sock, body_start);
        } else if (strcmp(path, "/detokenize") == 0) {
            handle_detokenize(sock, body_start);
        } else if (is_slots_path(path)) {
            handle_slots_post(sock, body_start);
        } else {
            http_send(sock, 404, "application/json", "{\"error\":{\"message\":\"Not found\"}}");
        }
        srv.is_processing = 0;
    } else {
        http_send(sock, 405, "application/json", "{\"error\":{\"message\":\"Method not allowed\"}}");
    }
}

/* ---- Server Main Loop ---- */

int server_main(server_config_t *sc) {
    srv.port = sc->port;
    strncpy(srv.host, sc->host, sizeof(srv.host) - 1); srv.host[sizeof(srv.host) - 1] = '\0';
    srv.model_path = sc->model_path;
    srv.running = 1;

    /* Slot save path */
    if (sc->slot_save_path && strlen(sc->slot_save_path) > 0) {
        strncpy(srv.slot_save_path, sc->slot_save_path, sizeof(srv.slot_save_path) - 1);
    } else {
        srv.slot_save_path[0] = '\0';
    }

    /* Load model once at startup */
    if (sc->ngl != -9999) model_set_ngl(sc->ngl);

    if (server_init(sc->model_path, sc->num_threads, sc->do_prefault, sc->context_override, sc->mem_mb,
                    sc->checkpoint_max, sc->checkpoint_interval, sc->checkpoint_interval_gen, sc->checkpoint_tail_offset,
                    sc->checkpoint_rolling_interval,
                    sc->kv_type_k, sc->kv_type_v, sc->k_cache_hadamard, sc->v_cache_hadamard,
                    sc->viz_port, sc->viz_width, sc->viz_height,
                    sc->grammar_file, sc->grammar_root) != 0) {
        return -1;
    }

    /* Install benchmark callback if --benchmark-live was specified */
    if (sc->benchmark_live) {
        g_sbench.n_layers = srv.model.config.n_layers;
        g_sbench.n_active_layers = srv.model.config.n_layers - srv.model.config.n_mtp_layers;
        for (int l = 0; l < g_sbench.n_layers && l < 128; l++)
            g_sbench.layer_weight_sizes[l] = layer_weight_size(&srv.model, l);
        model_set_bench_callback(server_bench_cb, &g_sbench);
        fprintf(stderr, "[server] --benchmark-live enabled\n");
    }

#ifdef _WIN32
    WSADATA wsa;
    WSAStartup(MAKEWORD(2, 2), &wsa);
#endif

    /* Create listening socket */
    srv.listen_sock = socket(AF_INET, SOCK_STREAM, 0);
    if (srv.listen_sock == SOCKET_INVALID) {
        fprintf(stderr, "[server] Failed to create socket: %s\n",
#ifdef _WIN32
                "WSAGetLastError()"
#else
                strerror(errno)
#endif
        );
        return -1;
    }

    /* Set socket options */
    int opt = 1;
#ifdef _WIN32
    setsockopt(srv.listen_sock, SOL_SOCKET, SO_REUSEADDR, (const char *)&opt, sizeof(opt));
#else
    setsockopt(srv.listen_sock, SOL_SOCKET, SO_REUSEADDR, &opt, sizeof(opt));
#endif

    /* Bind */
    struct sockaddr_in addr;
    memset(&addr, 0, sizeof(addr));
    addr.sin_family = AF_INET;
    addr.sin_port = htons((uint16_t)sc->port);
    if (strcmp(sc->host, "0.0.0.0") == 0 || strcmp(sc->host, "::") == 0)
        addr.sin_addr.s_addr = INADDR_ANY;
    else
        addr.sin_addr.s_addr = inet_addr(sc->host);

    if (bind(srv.listen_sock, (struct sockaddr *)&addr, sizeof(addr)) < 0) {
        fprintf(stderr, "[server] Failed to bind to %s:%d: %s\n",
                sc->host, sc->port,
#ifdef _WIN32
                "WSAGetLastError()"
#else
                strerror(errno)
#endif
        );
        closesocket(srv.listen_sock);
        return -1;
    }

    if (listen(srv.listen_sock, PICO_SERVER_BACKLOG) < 0) {
        fprintf(stderr, "[server] Failed to listen");
#ifdef _WIN32
        fprintf(stderr, " (WSA error %lu)\n", (unsigned long)WSAGetLastError());
#else
        fprintf(stderr, ": %s\n", strerror(errno));
#endif
        closesocket(srv.listen_sock);
        return -1;
    }

    fprintf(stderr, "[server] Listening on %s:%d (model: %s)\n", sc->host, sc->port, sc->model_path);
    fprintf(stderr, "[server] Endpoints:\n");
    fprintf(stderr, "  POST /v1/chat/completions\n");
    fprintf(stderr, "  POST /v1/completions\n");
    fprintf(stderr, "  POST /completion       (llama.cpp-style)\n");
    fprintf(stderr, "  POST /tokenize         (llama.cpp-style)\n");
    fprintf(stderr, "  POST /detokenize       (llama.cpp-style)\n");
    fprintf(stderr, "  GET  /v1/models\n");
    fprintf(stderr, "  GET  /health           (health check)\n");
    fprintf(stderr, "  GET  /props            (server properties)\n");
    fprintf(stderr, "  GET  /slots            (slot state)\n");
    fprintf(stderr, "[server] Press Ctrl+C to stop\n");

    /* Signal handler for graceful shutdown */
#ifndef _WIN32
    signal(SIGPIPE, SIG_IGN); /* ignore broken pipe from closed clients */
#endif

    /* Main accept loop - single-threaded, one connection at a time */
    while (srv.running) {
        struct sockaddr_in client_addr;
        socklen_t client_len = sizeof(client_addr);
        SOCKET client = accept(srv.listen_sock, (struct sockaddr *)&client_addr, &client_len);
        if (client == SOCKET_INVALID) {
            if (srv.running) {
#ifdef _WIN32
                fprintf(stderr, "[server] accept failed (WSA error %lu)\n", (unsigned long)WSAGetLastError());
#else
                fprintf(stderr, "[server] accept failed: %s\n", strerror(errno));
#endif
            }
            continue;
        }

        fprintf(stderr, "[server] Connection from %s:%d\n",
                inet_ntoa(client_addr.sin_addr),
                ntohs(client_addr.sin_port));

        /* Disable Nagle's algorithm for lower latency streaming */
#ifdef _WIN32
        setsockopt(client, IPPROTO_TCP, TCP_NODELAY, (const char *)&opt, (int)sizeof(opt));
#else
        setsockopt(client, IPPROTO_TCP, TCP_NODELAY, &opt, sizeof(opt));
#endif

        handle_request(client);
        closesocket(client);
    }

    closesocket(srv.listen_sock);
#ifdef _WIN32
    WSACleanup();
#endif
    server_free();
    return 0;
}
