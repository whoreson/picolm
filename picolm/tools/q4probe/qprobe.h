/*
 * qprobe.h -- shared dump format for the PicoLM <-> llama.cpp comparison tools.
 *
 * WHY THIS FILE EXISTS
 * --------------------
 * Every model-implementation effort in this repo has lost time in the same way:
 * there was no cheap, unambiguous way to ask "does *this intermediate* match the
 * reference?".  People then fell back to eyeballing generated text (which cannot
 * localise a bug), or to hand-written reimplementations of the math in Python
 * (which introduced their own bugs and cost days of chasing phantoms).
 *
 * So: one on-disk format, written by both engines, read by one comparator.
 *
 * FORMAT (text, line oriented, deliberately trivial to parse in shell or C)
 * ------------------------------------------------------------------------
 *   # qprobe 1                       magic + version, first line
 *   @meta k=v                        zero or more; see QPROBE_META_* below
 *   @tok  <pos> <id> "<escaped>"     one line per prompt token (ids + text)
 *   @tensor <pos> <name> <n> <...>   one line per captured tensor:
 *                                      <n> values follow, space separated,
 *                                      %.9g (float32 round-trip)
 *
 * Names are the contract.  Both engines must emit the SAME name for the same
 * quantity, or the comparator reports "present in one dump only" -- which is
 * itself a useful failure mode (it means the ports disagree about structure).
 *
 * Escape rule for @tok: '"' -> \" , '\\' -> \\\\ , control/utf8 passthrough.
 * The text is advisory (for human reading); ids are authoritative.
 *
 * The point of %.9g is that it round-trips float32 exactly, so a diff of two
 * dumps is meaningful without any tolerance arithmetic on the writer side.
 */
#ifndef QPROBE_H
#define QPROBE_H

#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <stdint.h>

#define QPROBE_VERSION 1
#define QPROBE_MAX_NAME 96

/* ---- metadata keys.  The comparator REQUIRES the first five to agree. ---- */
#define QPROBE_META_ENGINE   "engine"    /* "picolm" | "llama.cpp"            */
#define QPROBE_META_ARCH     "arch"      /* general.architecture              */
#define QPROBE_META_PROMPT   "prompt"    /* the raw prompt string (hashed)    */
#define QPROBE_META_NVOCAB   "n_vocab"   /* vocab size; mismatch = invalid    */
#define QPROBE_META_NTOK     "n_prompt"  /* prompt token count                */
/* The captured position. MUST match, and must be in the comparability gate:
 * the single most common way to get a bogus diff is to capture picolm at an
 * earlier position than the reference, which looks exactly like a broken
 * embedding lookup (uncorrelated vectors, not a scaled copy). */
#define QPROBE_META_POS      "pos"
/* informative only, never compared as equality */
#define QPROBE_META_MODEL    "model"     /* basename of the gguf              */
#define QPROBE_META_TOKENS   "tokens"    /* space separated prompt token ids  */
#define QPROBE_META_BUILD    "build"     /* free text: flags/commit           */
#define QPROBE_META_DTYPE    "dtype"     /* "f32" | "q4_k_m" ...              */

/* ---- canonical tensor names -------------------------------------------------
 * These are the checkpoints a port should emit.  Not all models have all of
 * them; emit what exists.  Keeping the list here stops each port inventing its
 * own spelling, which is how the "present in one dump only" confusion starts. */
#define QPROBE_T_EMBD        "embd"        /* [n_embd]   after embedding lookup  */
/* l%d_res_in : the RESIDUAL entering layer l, BEFORE any per-layer
 *              preprocessing.  For transformer models this is the layer output
 *              of l-1.  For hyper-connection models (Qwen4/GLM-5/SenseNova) it
 *              is the STREAM MEAN of the hc residual, and it is captured
 *              BEFORE PLE and before hc_mix -- this is what llama.cpp's
 *              llama_get_embeddings_layer_inp() returns (see
 *              qwen4exp.cpp:509 hc_stream_mean, emitted before build_ple).
 *
 * l%d_mix    : the vector the token mixer actually consumes (post-norm, or
 *              post-hc_mix).  PicoLM can emit this; llama.cpp does NOT expose
 *              it, so it will show up as "only in test".  That is expected and
 *              the comparator downgrades it to a warning.
 *
 * Keeping these distinct matters: conflating them produced a 111x "divergence"
 * on Qwen4 that was purely a capture-point mismatch. */
#define QPROBE_T_RES_IN      "l%d_res_in"  /* [n_embd] residual into layer l     */
#define QPROBE_T_MIX         "l%d_mix"     /* [n_embd] token-mixer input         */
#define QPROBE_T_LAYER_IN    QPROBE_T_RES_IN   /* legacy alias */
#define QPROBE_T_ATTN_OUT    "l%d_attn"    /* [n_embd]   token-mixer output      */
#define QPROBE_T_FFN_OUT     "l%d_ffn"     /* [n_embd]   FFN/MoE output          */
#define QPROBE_T_RESIDUAL    "l%d_res"     /* [n_embd]   layer output residual   */
#define QPROBE_T_FINAL       "final"       /* [n_embd]   pre-LM-head hidden      */
#define QPROBE_T_LOGITS      "logits"      /* [n_vocab]  only at the last pos    */

/* ---- writer --------------------------------------------------------------- */

typedef struct {
    FILE *fp;
    int   n_written;
} qprobe_writer_t;

static int qprobe_open(qprobe_writer_t *w, const char *path, const char *engine,
                       const char *arch, const char *model, const char *prompt,
                       int n_vocab)
{
    char h = 0;
    w->fp = NULL; w->n_written = 0;
    if (!path) return 0;
    w->fp = fopen(path, "w");
    if (!w->fp) { fprintf(stderr, "qprobe: cannot open %s\n", path); return 0; }
    fprintf(w->fp, "# qprobe %d\n", QPROBE_VERSION);
    fprintf(w->fp, "@meta %s=%s\n",  QPROBE_META_ENGINE, engine);
    fprintf(w->fp, "@meta %s=%s\n",  QPROBE_META_ARCH,   arch   ? arch   : "?");
    fprintf(w->fp, "@meta %s=%s\n",  QPROBE_META_MODEL,  model  ? model  : "?");
    fprintf(w->fp, "@meta %s=%d\n",  QPROBE_META_NVOCAB, n_vocab);
    /* hash the prompt so a mismatch is caught without quoting it */
    if (prompt) { const char *p; for (p = prompt; *p; p++) h = (char)(h * 31 + *p); }
    fprintf(w->fp, "@meta %s=%d\n", QPROBE_META_PROMPT, (int)(unsigned char)h);
    return 1;
}

static void qprobe_meta_i(qprobe_writer_t *w, const char *k, long v)
{ if (w->fp) fprintf(w->fp, "@meta %s=%ld\n", k, v); }

static void qprobe_meta_s(qprobe_writer_t *w, const char *k, const char *v)
{ if (w->fp && v) fprintf(w->fp, "@meta %s=%s\n", k, v); }

/* prompt tokens: ids authoritative, text advisory */
static void qprobe_token_tail(qprobe_writer_t *w, int *ids, int n)
{
    int i;
    if (!w->fp) return;
    fprintf(w->fp, "@meta %s=", QPROBE_META_TOKENS);
    for (i = 0; i < n; i++) fprintf(w->fp, "%s%d", i ? " " : "", ids[i]);
    fprintf(w->fp, "\n");
}

static void qprobe_token(qprobe_writer_t *w, int pos, int id, const char *text)
{
    const char *p;
    if (!w->fp) return;
    fprintf(w->fp, "@tok %d %d \"", pos, id);
    if (text) for (p = text; *p; p++) {
        if (*p == '"' || *p == '\\') fputc('\\', w->fp);
        if ((unsigned char)*p >= 0x20) fputc(*p, w->fp);
    }
    fprintf(w->fp, "\"\n");
}

/* the workhorse: one named vector.  NULL or n<=0 is a silent no-op, so call
 * sites can stay unconditional and be enabled purely by the env var. */
static void qprobe_tensor(qprobe_writer_t *w, const char *name, int pos,
                          const float *v, int n)
{
    int i;
    if (!w->fp || !v || n <= 0) return;
    fprintf(w->fp, "@tensor %d %s %d\n", pos, name, n);
    for (i = 0; i < n; i++) {
        if (i) fputc(' ', w->fp);
        fprintf(w->fp, "%.9g", (double)v[i]);
    }
    fputc('\n', w->fp);
    w->n_written++;
}

static void qprobe_close(qprobe_writer_t *w)
{ if (w->fp) { fclose(w->fp); w->fp = NULL; } }

/* ---- engine-side API (implemented by qprobe_picolm.c / model code) ---------
 * Declared here rather than in the engine so that a port cannot drift from
 * these signatures: qprobe.h is the single contract both engines include.
 *
 * qprobe_set_last_pos() is what makes the "capture the last prompt token"
 * default work.  The reference implementation can only ever report its last
 * prompt token, so an engine that guesses the position out-of-band (e.g. a
 * wrapper script parsing "Prompt tokens (N)" out of stderr and passing the
 * answer back in) silently compares pos 0 against pos N-1 and reports a
 * 40-layer divergence that is nothing but a position mismatch.  Hand the
 * engine the ids and let it resolve its own position. */
void qprobe_set_last_pos(int pos);
void qprobe_prompt_tokens(const int *ids, int n);
void qprobe_begin(const char*, const char*, const char*, int, int);
void qprobe_layer(int, const char*, const float*, int, int);
void qprobe_named(const char *name, const float *v, int n, int pos);
void qprobe_final(const float*, int, int);
void qprobe_logits(const float*, int, int);
void qprobe_end(void);
int  qprobe_enabled(void);
int  qprobe_target_pos(void);

#endif /* QPROBE_H */
