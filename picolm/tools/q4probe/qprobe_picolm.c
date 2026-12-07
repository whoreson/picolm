/*
 * qprobe_picolm.c -- emit qprobe dumps from PicoLM.
 *
 * Enabled purely by PICOLM_QPROBE=/path/to/out.qprobe.  Zero cost when unset
 * (one getenv cached in a static).
 *
 * WHY A CALLBACK INSTEAD OF ASSUMING s->x
 * ---------------------------------------
 * Every layer implementation keeps "the residual" somewhere different:
 *   - generic path:      s->x
 *   - Qwen4:             state.q4.res[] (hc streams) + state.q4.mixed
 *   - GLM-5 / SenseNova: their own mhc buffers
 *   - Qwen4-like PLE:    residual changes BEFORE the mixer runs
 *
 * A dumper that hard-codes s->x silently reports the wrong buffer for exactly
 * the architectures that need debugging most -- which is how a "the port is
 * wrong" conclusion gets built on top of a bad comparison. So the model code
 * calls qprobe_emit() explicitly with the buffer it actually used, and this
 * file owns only the plumbing.
 *
 * Contract: call qprobe_begin() once per forward pass (idempotent), then
 * qprobe_layer() after each layer's token mixer and after its FFN, and
 * qprobe_final() before the LM head.  Names come from qprobe.h so both sides
 * cannot drift.
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "qprobe.h"

static qprobe_writer_t g_qp;
static int g_qp_state = -1;       /* -1 unknown, 0 off, 1 on */
static int g_qp_pos   = -1;       /* which position we are capturing */
static int g_qp_emit_pos = 0;     /* capture only this position (PICOLM_QPROBE_POS) */

static int qp_on(void)
{
    if (g_qp_state < 0) {
        const char *p = getenv("PICOLM_QPROBE");
        const char *pp = getenv("PICOLM_QPROBE_POS");
        /* -1 = "the last prompt token", resolved by the model once it knows how
         * many prompt tokens there are. 0 is NOT a safe default: comparing
         * picolm's pos 0 against the reference's pos N silently produces a
         * 40-layer "divergence" that is purely a position mismatch.
         *
         * An EMPTY value must count as unset, not as 0: callers that forward an
         * optional override (`PICOLM_QPROBE_POS="${QPROBE_POS:-}"`) hand us ""
         * when nothing was requested, and atoi("") == 0 would pin the capture
         * to position 0 -- exactly the mismatch described above. */
        g_qp_emit_pos = (pp && *pp) ? atoi(pp) : -1;
        g_qp_state = (p && *p) ? 1 : 0;
        if (g_qp_state) {
            qprobe_open(&g_qp, p, "picolm", "?", "?", NULL, 0);
            if (!g_qp.fp) g_qp_state = 0;
        }
    }
    return g_qp_state;
}

/* Called by the model once it knows the prompt/arch/vocab, and once per token.
 * Safe to call repeatedly: only the FIRST call for a given position writes the
 * header, and only for g_qp_emit_pos. */
void qprobe_begin(const char *arch, const char *model, const char *prompt,
                  int n_vocab, int pos)
{
    if (!qp_on()) return;
    if (g_qp_emit_pos < 0) g_qp_emit_pos = pos;   /* resolve "last prompt token" */
    if (pos != g_qp_emit_pos) return;
    if (g_qp_pos == pos) return;              /* header already written */
    g_qp_pos = pos;
    qprobe_meta_s(&g_qp, QPROBE_META_ARCH,   arch  ? arch  : "?");
    qprobe_meta_s(&g_qp, QPROBE_META_MODEL,  model ? model : "?");
    qprobe_meta_i(&g_qp, QPROBE_META_NVOCAB, n_vocab);
    qprobe_meta_i(&g_qp, QPROBE_META_POS,    pos);
    {
        /* same cheap hash as the reference writer */
        char h = 0; const char *p;
        if (prompt) for (p = prompt; *p; p++) h = (char)(h * 31 + *p);
        qprobe_meta_i(&g_qp, QPROBE_META_PROMPT, (int)(unsigned char)h);
    }
    qprobe_meta_s(&g_qp, QPROBE_META_BUILD, "picolm");
}

void qprobe_prompt_tokens(const int *ids, int n)
{
    if (!qp_on() || !ids) return;
    qprobe_token_tail(&g_qp, (int *)ids, n);
}

/* name_suffix is "in", "attn", "ffn", "res" -- formatted as QPROBE_T_*. */
void qprobe_layer(int layer, const char *suffix, const float *v, int n, int pos)
{
    char nm[QPROBE_MAX_NAME];
    if (!qp_on() || pos != g_qp_emit_pos) return;
    if      (!strcmp(suffix, "in"))   snprintf(nm, sizeof nm, QPROBE_T_RES_IN, layer);
    else if (!strcmp(suffix, "mix"))  snprintf(nm, sizeof nm, QPROBE_T_MIX,    layer);
    else if (!strcmp(suffix, "attn")) snprintf(nm, sizeof nm, QPROBE_T_ATTN_OUT, layer);
    else if (!strcmp(suffix, "ffn"))  snprintf(nm, sizeof nm, QPROBE_T_FFN_OUT,  layer);
    else if (!strcmp(suffix, "res"))  snprintf(nm, sizeof nm, QPROBE_T_RESIDUAL, layer);
    else { snprintf(nm, sizeof nm, "l%d_%s", layer, suffix); }
    qprobe_tensor(&g_qp, nm, pos, v, n);
}

void qprobe_named(const char *name, const float *v, int n, int pos)
{
    if (!qp_on() || pos != g_qp_emit_pos) return;
    qprobe_tensor(&g_qp, name, pos, v, n);
}

void qprobe_final(const float *v, int n, int pos)
{
    if (!qp_on() || pos != g_qp_emit_pos) return;
    qprobe_tensor(&g_qp, QPROBE_T_FINAL, pos, v, n);
}

void qprobe_logits(const float *v, int n, int pos)
{
    if (!qp_on() || pos != g_qp_emit_pos) return;
    qprobe_tensor(&g_qp, QPROBE_T_LOGITS, pos, v, n);
}

void qprobe_end(void)
{
    if (g_qp_state == 1) qprobe_close(&g_qp);
    g_qp_state = 0;
}

int qprobe_enabled(void) { return qp_on(); }
int qprobe_target_pos(void) { return qp_on() ? g_qp_emit_pos : -1; }

/* Called by the model on the last prompt token with its index, so the -1
 * default ("last prompt token") resolves. Idempotent. */
void qprobe_set_last_pos(int pos)
{
    if (!qp_on()) return;
    if (g_qp_emit_pos < 0) g_qp_emit_pos = pos;
}
