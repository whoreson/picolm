/* Gemma 4 (GGUF arch "gemma4"): dense (e.g. 31B) and MoE (e.g. 26B-A4B).
 *
 * Self-contained load and forward path. The generic loader only detects the
 * architecture; this file reads the gemma4.* metadata and the tensors itself,
 * owns its KV cache and scratch buffers, and runs the layers.
 *
 * Per layer (llama.cpp src/models/gemma4.cpp is the reference):
 *   h    = rmsnorm(x) * attn_norm
 *   q    = rope(rmsnorm_head(Wq h) * q_norm)
 *   k    = rope(rmsnorm_head(Wk h) * k_norm)
 *   v    = rmsnorm_head(Wv h)            (no weight; global layers have no
 *                                          Wv and use Wk h instead)
 *   a    = softmax(q k^T) v                (scale 1.0, causal; sliding-window
 *                                          layers see the last n_swa keys)
 *   x    = x + rmsnorm(Wo a) * post_attention_norm
 *   dense: f = ffn(rmsnorm(x) * ffn_norm)                       GELU(tanh) gate * up
 *   MoE:   f = rmsnorm(ffn(rmsnorm(x)*ffn_norm)) * post_ffw_norm_1
 *            + rmsnorm(experts(rmsnorm(x)*pre_ffw_norm_2)) * post_ffw_norm_2
 *          router logits = W_r (rmsnorm(x) / sqrt(n_embd) * gate_inp.scale),
 *          softmax over all experts, top-k, renormalised, times the
 *          per-expert ffn_down_exps.scale
 *   x    = (x + rmsnorm(f) * post_ffw_norm) * layer_output_scale
 * Embedding scaled by sqrt(n_embd); final logits soft-capped (tanh, 30).
 * Sliding-window layers: head_dim 256, NEOX RoPE base 10000 over all dims.
 * Global layers: head_dim 512, base 1e6, rope_freqs marks the unrotated
 * ("proportional" partial RoPE) dimensions with a huge divisor.
 * Norm weights are used as stored (the converter does not add 1).
 */
#include "model.h"
#include "tensor.h"
#include "tools/q4probe/qprobe.h"
#include "quant.h"
#include "model_internal.h"
#include "model_gemma4.h"
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#if defined(__F16C__) && defined(__AVX2__)
#include <immintrin.h>
#define G4_F16C 1
#endif

/* ---------------------------------------------------------------- GGUF walk */

typedef struct { const uint8_t *p, *end; } g4r_t;

static uint64_t g4r_u64(g4r_t *r) { uint64_t v; memcpy(&v, r->p, 8); r->p += 8; return GGUF_LE64(v); }
static uint32_t g4r_u32(g4r_t *r) { uint32_t v; memcpy(&v, r->p, 4); r->p += 4; return GGUF_LE32(v); }

static size_t g4_type_size(uint32_t t) {
    switch (t) {
    case 0: case 1: case 7: return 1;
    case 2: case 3: return 2;
    case 4: case 5: case 6: return 4;
    case 10: case 11: case 12: return 8;
    default: return 0;
    }
}

static double g4r_num(g4r_t *r, uint32_t t) {
    double v = 0;
    switch (t) {
    case 0: v = r->p[0]; break;
    case 1: v = (int8_t)r->p[0]; break;
    case 7: v = r->p[0] ? 1 : 0; break;
    case 2: { uint16_t x; memcpy(&x, r->p, 2); v = x; } break;
    case 3: { int16_t x; memcpy(&x, r->p, 2); v = x; } break;
    case 4: { uint32_t x; memcpy(&x, r->p, 4); v = x; } break;
    case 5: { int32_t x; memcpy(&x, r->p, 4); v = x; } break;
    case 6: { float x; memcpy(&x, r->p, 4); v = x; } break;
    case 10: { uint64_t x; memcpy(&x, r->p, 8); v = (double)x; } break;
    case 11: { int64_t x; memcpy(&x, r->p, 8); v = (double)x; } break;
    case 12: { double x; memcpy(&x, r->p, 8); v = x; } break;
    }
    r->p += g4_type_size(t);
    return v;
}

static void g4r_skip(g4r_t *r, uint32_t t) {
    if (t == 8) { uint64_t n = g4r_u64(r); r->p += n; return; }
    if (t == 9) {
        uint32_t et = g4r_u32(r); uint64_t n = g4r_u64(r);
        if (et == 8 || et == 9) { for (uint64_t i = 0; i < n; i++) g4r_skip(r, et); }
        else r->p += n * g4_type_size(et);
        return;
    }
    r->p += g4_type_size(t);
}

/* Read a scalar or a numeric array into vals[] (at most max). Returns the count. */
static int g4r_nums(g4r_t *r, uint32_t t, double *vals, int max) {
    if (t == 9) {
        uint32_t et = g4r_u32(r); uint64_t n = g4r_u64(r);
        if (et == 8 || et == 9 || g4_type_size(et) == 0) {
            for (uint64_t i = 0; i < n; i++) g4r_skip(r, et);
            return 0;
        }
        for (uint64_t i = 0; i < n; i++) {
            double v = g4r_num(r, et);
            if ((int)i < max) vals[i] = v;
        }
        return (int)(n < (uint64_t)max ? n : (uint64_t)max);
    }
    if (t == 8 || g4_type_size(t) == 0) { g4r_skip(r, t); return 0; }
    vals[0] = g4r_num(r, t);
    return 1;
}

static int key_is(const char *k, size_t klen, const char *suffix) {
    size_t n = strlen(suffix);
    return klen == 7 + n && memcmp(k, "gemma4.", 7) == 0 && memcmp(k + 7, suffix, n) == 0;
}

int gemma4_parse_meta(model_t *m) {
    model_config_t *c = &m->config;
    gemma4_t *g = (gemma4_t *)calloc(1, sizeof(gemma4_t));
    if (!g) return -1;
    m->gemma4 = g;
    g->eps = 1e-6f;
    g->base_full = 1e6f; g->base_swa = 1e4f;
    g->alignment = 32;

    g4r_t r = { (const uint8_t *)m->splits[0].mmap_addr,
                (const uint8_t *)m->splits[0].mmap_addr + m->splits[0].mmap_size };
    r.p += 4 + 4;
    g->n_tensors = (int64_t)g4r_u64(&r);
    uint64_t n_kv = g4r_u64(&r);
    double v[MAX_LAYERS];
    for (uint64_t i = 0; i < n_kv; i++) {
        uint64_t kl = g4r_u64(&r);
        const char *k = (const char *)r.p; r.p += kl;
        uint32_t t = g4r_u32(&r);
        if (kl == 17 && memcmp(k, "general.alignment", 17) == 0) {
            int n = g4r_nums(&r, t, v, 1); if (n) g->alignment = (int)v[0];
            continue;
        }
        if (kl < 7 || memcmp(k, "gemma4.", 7) != 0) { g4r_skip(&r, t); continue; }
        int n = g4r_nums(&r, t, v, MAX_LAYERS);
        if (n == 0) continue;
        if      (key_is(k, kl, "block_count"))              g->n_layer = (int)v[0];
        else if (key_is(k, kl, "context_length"))           g->n_ctx_train = (int)v[0];
        else if (key_is(k, kl, "embedding_length"))         g->n_embd = (int)v[0];
        else if (key_is(k, kl, "feed_forward_length"))      { for (int j = 0; j < n; j++) g->n_ff_l[j] = (int)v[j]; g->n_ff_len = n; }
        else if (key_is(k, kl, "attention.head_count"))     g->n_head = (int)v[0];
        else if (key_is(k, kl, "attention.head_count_kv"))  { for (int j = 0; j < n; j++) g->n_kv_l[j] = (int)v[j]; g->n_kv_len = n; }
        else if (key_is(k, kl, "rope.freq_base"))           g->base_full = (float)v[0];
        else if (key_is(k, kl, "rope.freq_base_swa"))       g->base_swa = (float)v[0];
        else if (key_is(k, kl, "attention.layer_norm_rms_epsilon")) g->eps = (float)v[0];
        else if (key_is(k, kl, "attention.key_length"))     g->hd_full = (int)v[0];
        else if (key_is(k, kl, "attention.value_length"))   { if ((int)v[0] != g->hd_full && g->hd_full) g->bad_shape = 1; }
        else if (key_is(k, kl, "attention.key_length_swa")) g->hd_swa = (int)v[0];
        else if (key_is(k, kl, "attention.value_length_swa")) { if ((int)v[0] != g->hd_swa && g->hd_swa) g->bad_shape = 1; }
        else if (key_is(k, kl, "rope.dimension_count"))     g->n_rot_full = (int)v[0];
        else if (key_is(k, kl, "rope.dimension_count_swa")) g->n_rot_swa = (int)v[0];
        else if (key_is(k, kl, "final_logit_softcapping"))  g->softcap = (float)v[0];
        else if (key_is(k, kl, "attention.sliding_window")) g->n_swa = (int)v[0];
        else if (key_is(k, kl, "attention.sliding_window_pattern")) { for (int j = 0; j < n; j++) g->swa_l[j] = v[j] != 0; g->swa_len = n; }
        else if (key_is(k, kl, "attention.shared_kv_layers")) g->n_kv_shared = (int)v[0];
        else if (key_is(k, kl, "embedding_length_per_layer_input")) g->n_embd_per_layer = (int)v[0];
        else if (key_is(k, kl, "expert_count"))             g->n_expert = (int)v[0];
        else if (key_is(k, kl, "expert_used_count"))        g->n_expert_used = (int)v[0];
        else if (key_is(k, kl, "expert_feed_forward_length")) g->n_ff_exp = (int)v[0];
    }
    g->kv_end = (size_t)(r.p - (const uint8_t *)m->splits[0].mmap_addr);

    if (g->n_layer <= 0 || g->n_layer > MAX_LAYERS || g->n_embd <= 0 || g->n_head <= 0 ||
        g->hd_full <= 0) {
        fprintf(stderr, "gemma4: incomplete metadata (layers %d embd %d heads %d head_dim %d)\n",
                g->n_layer, g->n_embd, g->n_head, g->hd_full);
        return -1;
    }
    if (g->hd_swa <= 0) g->hd_swa = g->hd_full;
    if (g->n_rot_full <= 0) g->n_rot_full = g->hd_full;
    if (g->n_rot_swa <= 0) g->n_rot_swa = g->hd_swa;
    if (g->n_kv_len == 1) for (int l = 1; l < g->n_layer; l++) g->n_kv_l[l] = g->n_kv_l[0];
    if (g->n_ff_len == 1) for (int l = 1; l < g->n_layer; l++) g->n_ff_l[l] = g->n_ff_l[0];
    if (g->bad_shape) { fprintf(stderr, "gemma4: key and value head sizes differ\n"); return -1; }
    if (g->n_kv_shared && (g->n_kv_shared < 2 || g->n_kv_shared >= g->n_layer)) {
        fprintf(stderr, "gemma4: shared-KV layer count %d out of range\n", g->n_kv_shared);
        return -1;
    }
    if (g->n_embd_per_layer > 0 && g->n_embd_per_layer * g->n_layer > 1 << 20) {
        fprintf(stderr, "gemma4: per-layer embedding dim %d x %d layers is out of range\n",
                g->n_embd_per_layer, g->n_layer);
        return -1;
    }

    /* Generic config, for the code outside this file (CLI, sampler, PPL). */
    int max_kv = 0, max_ff = 0;
    for (int l = 0; l < g->n_layer; l++) {
        if (g->n_kv_l[l] > max_kv) max_kv = g->n_kv_l[l];
        if (g->n_ff_l[l] > max_ff) max_ff = g->n_ff_l[l];
    }
    c->n_embd = g->n_embd;
    c->n_layers = g->n_layer;
    c->n_heads = g->n_head;
    c->n_kv_heads = max_kv;
    c->n_ffn = max_ff;
    c->head_dim = g->hd_full;
    c->max_seq_len = g->n_ctx_train > 0 ? g->n_ctx_train : 8192;
    c->rms_norm_eps = g->eps;
    c->rope_freq_base = g->base_full;
    c->rope_freq_base_swa = g->base_swa;
    c->rope_type = 1;
    c->f_final_logit_softcapping = g->softcap;
    c->f_attention_scale = 1.0f;
    c->n_swa = g->n_swa;
    if (g->swa_len > 0) {
        c->has_swa_pattern = 1;
        c->n_swa_pattern_len = g->swa_len;
        for (int l = 0; l < g->swa_len; l++) c->swa_layer_bool[l] = g->swa_l[l];
    }
    if (g->n_expert > 0) {
        c->has_moe = 1; c->n_expert = g->n_expert; c->n_expert_used = g->n_expert_used;
        c->n_ff_exp = g->n_ff_exp;
    }
    if (m->tok_n_tokens > 0) c->vocab_size = (int)m->tok_n_tokens;
    m->tok_add_bos = 1;   /* llama.cpp forces BOS for Gemma 4 */
    /* Chat turns end with <turn|>, not <eos>; picolm has one stop token, so use
     * the end-of-turn token when the vocabulary has it. */
    if (m->tok_tokens_data) {
        const uint8_t *p = (const uint8_t *)m->tok_tokens_data;
        for (uint64_t i = 0; i < m->tok_n_tokens; i++) {
            uint64_t sl; memcpy(&sl, p, 8); sl = GGUF_LE64(sl); p += 8;
            if (sl == 7 && memcmp(p, "<turn|>", 7) == 0) { m->tok_eos_id = (uint32_t)i; break; }
            p += sl;
        }
    }
    return 0;
}

/* ------------------------------------------------------------ tensor table */

static int g4_layer_of(const char *name, size_t len, const char **suffix) {
    if (len < 5 || memcmp(name, "blk.", 4) != 0) return -1;
    const char *p = name + 4, *end = name + len;
    int l = 0;
    if (p >= end || *p < '0' || *p > '9') return -1;
    while (p < end && *p >= '0' && *p <= '9') l = l * 10 + (*p++ - '0');
    if (p >= end || *p != '.') return -1;
    *suffix = p + 1;
    return l;
}

static int sfx_is(const char *sfx, const char *end, const char *lit) {
    size_t n = strlen(lit);
    return (size_t)(end - sfx) == n && memcmp(sfx, lit, n) == 0;
}

static int g4_read_tensors(model_t *m) {
    gemma4_t *g = m->gemma4;
    if (m->n_splits > 1) { fprintf(stderr, "gemma4: split GGUF files are not supported yet\n"); return -1; }
    const uint8_t *base = (const uint8_t *)m->splits[0].mmap_addr;
    g4r_t r = { base + g->kv_end, base + m->splits[0].mmap_size };
    typedef struct { const char *name; size_t len; uint32_t nd; uint64_t dims[4]; uint32_t type; uint64_t off; } ti_t;
    ti_t *ti = (ti_t *)calloc((size_t)g->n_tensors, sizeof(ti_t));
    if (!ti) return -1;
    for (int64_t i = 0; i < g->n_tensors; i++) {
        ti[i].len = g4r_u64(&r); ti[i].name = (const char *)r.p; r.p += ti[i].len;
        ti[i].nd = g4r_u32(&r);
        for (uint32_t d = 0; d < ti[i].nd; d++) { uint64_t x = g4r_u64(&r); if (d < 4) ti[i].dims[d] = x; }
        ti[i].type = g4r_u32(&r);
        ti[i].off = g4r_u64(&r);
    }
    size_t data = (size_t)(r.p - base);
    data = (data + (size_t)g->alignment - 1) / (size_t)g->alignment * (size_t)g->alignment;

    for (int64_t i = 0; i < g->n_tensors; i++) {
        const void *p = base + data + ti[i].off;
        gguf_type_t t = (gguf_type_t)ti[i].type;
        const char *nm = ti[i].name; size_t nl = ti[i].len; const char *ne = nm + nl;
        if (nl == 17 && memcmp(nm, "token_embd.weight", 17) == 0) { g->tok.p = p; g->tok.t = t; continue; }
        if (nl == 13 && memcmp(nm, "output.weight", 13) == 0)     { g->out.p = p; g->out.t = t; continue; }
        if (nl == 18 && memcmp(nm, "output_norm.weight", 18) == 0) { g->out_norm = (const float *)p; continue; }
        if (nl == 17 && memcmp(nm, "rope_freqs.weight", 17) == 0) {
            g->rope_freqs = (const float *)p; g->n_rope_freqs = (int)ti[i].dims[0]; continue;
        }
        if (nl == 27 && memcmp(nm, "per_layer_token_embd.weight", 27) == 0) {
            g->ple_tok.p = p; g->ple_tok.t = t; continue;
        }
        if (nl == 27 && memcmp(nm, "per_layer_model_proj.weight", 27) == 0) {
            g->ple_proj.p = p; g->ple_proj.t = t; continue;
        }
        if (nl == 26 && memcmp(nm, "per_layer_proj_norm.weight", 26) == 0) {
            if (t != GGUF_TYPE_F32) goto badnorm;
            g->ple_proj_norm = (const float *)p; continue;
        }
        const char *s;
        int l = g4_layer_of(nm, nl, &s);
        if (l < 0 || l >= g->n_layer) continue;
        g4_layer_t *L = &g->L[l];
#define W(lit, field) if (sfx_is(s, ne, lit)) { L->field.p = p; L->field.t = t; continue; }
#define N(lit, field) if (sfx_is(s, ne, lit)) { if (t != GGUF_TYPE_F32) goto badnorm; L->field = (const float *)p; continue; }
        W("attn_q.weight", wq) W("attn_k.weight", wk) W("attn_v.weight", wv) W("attn_output.weight", wo)
        W("ffn_gate.weight", ffn_gate) W("ffn_up.weight", ffn_up) W("ffn_down.weight", ffn_down)
        W("ffn_gate_inp.weight", router)
        W("ffn_gate_exps.weight", gate_exps) W("ffn_up_exps.weight", up_exps)
        W("ffn_gate_up_exps.weight", gate_up_exps) W("ffn_down_exps.weight", down_exps)
        N("attn_norm.weight", attn_norm) N("attn_q_norm.weight", q_norm) N("attn_k_norm.weight", k_norm)
        N("post_attention_norm.weight", post_attn_norm) N("ffn_norm.weight", ffn_norm)
        N("post_ffw_norm.weight", post_ffw_norm) N("pre_ffw_norm_2.weight", pre_norm_2)
        N("post_ffw_norm_1.weight", post_norm_1) N("post_ffw_norm_2.weight", post_norm_2)
        N("ffn_gate_inp.scale", router_scale) N("ffn_down_exps.scale", down_exps_scale)
        W("inp_gate.weight", ple_gate) W("proj.weight", ple_proj)
        N("post_norm.weight", ple_post_norm)
        if (sfx_is(s, ne, "layer_output_scale.weight")) {
            if (t != GGUF_TYPE_F32) goto badnorm;
            L->out_scale = *(const float *)p; L->has_out_scale = 1; continue;
        }
#undef W
#undef N
        continue;
badnorm:
        fprintf(stderr, "gemma4: tensor %.*s has type %d, expected F32\n", (int)nl, nm, (int)t);
        free(ti);
        return -1;
    }
    free(ti);
    if (!g->tok.p || !g->out_norm) { fprintf(stderr, "gemma4: token_embd or output_norm missing\n"); return -1; }
    if (!g->out.p) g->out = g->tok;   /* tied output */
    for (int l = 0; l < g->n_layer; l++) {
        g4_layer_t *L = &g->L[l];
        if (!L->wq.p || !L->wo.p || !L->attn_norm || !L->q_norm ||
            !L->post_attn_norm || !L->ffn_norm || !L->post_ffw_norm ||
            !L->ffn_gate.p || !L->ffn_up.p || !L->ffn_down.p) {
            fprintf(stderr, "gemma4: layer %d is missing a required tensor\n", l);
            return -1;
        }
        /* KV-sharing layers don't need their own k/v (the reference marks them
         * optional; E4B ships duplicates that are never read) */
        if (L->kv_src < 0 && (!L->wk.p || !L->k_norm)) {
            fprintf(stderr, "gemma4: layer %d is missing attn_k/attn_k_norm\n", l);
            return -1;
        }
        L->moe = L->router.p != NULL;
        if (L->moe && (!L->router_scale || !L->pre_norm_2 || !L->post_norm_1 || !L->post_norm_2 ||
                       !L->down_exps.p || !(L->gate_up_exps.p || (L->gate_exps.p && L->up_exps.p)))) {
            fprintf(stderr, "gemma4: MoE layer %d is missing a required tensor\n", l);
            return -1;
        }
        if (!L->has_out_scale) L->out_scale = 1.0f;
        L->has_ple = (g->n_embd_per_layer > 0);
        if (L->has_ple && (!L->ple_gate.p || !L->ple_proj.p || !L->ple_post_norm)) {
            fprintf(stderr, "gemma4: layer %d is missing per-layer embedding tensors\n", l);
            return -1;
        }
    }
    if (g->n_embd_per_layer > 0) {
        if (!g->ple_tok.p || !g->ple_proj.p || !g->ple_proj_norm) {
            fprintf(stderr, "gemma4: per-layer embedding metadata but the global tensors are missing\n");
            return -1;
        }
    }
    return 0;
}

/* ----------------------------------------------------------- state / rope */

static void g4_build_rope(float **cs, float **sn, int n_pos, int n_rot, float base, const float *ff, int n_ff) {
    int half = n_rot / 2;
    *cs = (float *)malloc((size_t)n_pos * half * sizeof(float));
    *sn = (float *)malloc((size_t)n_pos * half * sizeof(float));
    if (!*cs || !*sn) return;
    for (int i = 0; i < half; i++) {
        double inv = pow((double)base, -2.0 * i / (double)n_rot);
        if (ff && i < n_ff) inv /= (double)ff[i];
        for (int p = 0; p < n_pos; p++) {
            double th = (double)p * inv;
            (*cs)[(size_t)p * half + i] = (float)cos(th);
            (*sn)[(size_t)p * half + i] = (float)sin(th);
        }
    }
}

/* 64-byte aligned scratch, portable over the platforms the tree supports
 * (same convention as model_moe.c's picolm_aligned_alloc): _aligned_malloc on
 * Windows, plain malloc on DOS, valloc on old Darwin / Tru64, posix_memalign
 * elsewhere. g4_free matches it: _aligned_free on Windows, free elsewhere
 * (valloc memory is free()-able too). */
static void *g4_alloc(size_t n) {
    size_t sz = n ? n : 64;
#ifdef _WIN32
    return _aligned_malloc(sz, 64);
#elif defined(PICOLM_DOS)
    return malloc(sz);
#elif (defined(__APPLE__) && defined(__GNUC__) && __GNUC__ < 4) || defined(__osf__)
    return valloc(sz + 63);
#else
    void *p = NULL;
    if (posix_memalign(&p, 64, sz) != 0) return NULL;
    return p;
#endif
}

static void g4_free(void *p) {
    if (!p) return;
#ifdef _WIN32
    _aligned_free(p);
#else
    free(p);
#endif
}

int gemma4_load(model_t *m) {
    gemma4_t *g = m->gemma4;
    model_config_t *c = &m->config;
    if (!g) return -1;
    if (g4_read_tensors(m) != 0) return -1;

    g->n_pos = c->max_seq_len;
    g->vocab = c->vocab_size;
    {
        const char *e = getenv("PICOLM_G4_UB");
        g->ub = e ? atoi(e) : 512;
        if (g->ub < 1) g->ub = 1;
        const char *ea = getenv("PICOLM_G4_UA");
        g->ua = ea ? atoi(ea) : 512;
        if (g->ua < 32) g->ua = 32;
        g->ua &= ~31;
        if (g->ub > g->ua) g->ub = g->ua;   /* the CPU stores a whole batch before attending */
    }
    int max_q = 0, max_kv = 0, max_ff = 0;
    for (int l = 0; l < g->n_layer; l++) {
        g4_layer_t *L = &g->L[l];
        L->swa = (l < g->swa_len) ? g->swa_l[l] : 0;
        L->hd = L->swa ? g->hd_swa : g->hd_full;
        L->n_rot = L->swa ? g->n_rot_swa : g->n_rot_full;
        L->nkv = g->n_kv_l[l];
        L->n_ff = g->n_ff_l[l];
        if (g->n_head * L->hd > max_q) max_q = g->n_head * L->hd;
        if (L->nkv * L->hd > max_kv) max_kv = L->nkv * L->hd;
        if (L->n_ff > max_ff) max_ff = L->n_ff;
        /* KV slots: a ring of n_swa + one ubatch for sliding-window layers */
        int slots = (g->n_pos + 31) & ~31;
        if (L->swa && g->n_swa > 0 && g->n_swa + g->ua < slots) slots = g->n_swa + g->ua;
        L->slots = slots;
        /* KV-sharing layers read an earlier same-SWA-class layer's cache
         * (llama.cpp: kv_source = start - (swa ? 2 : 1); a backward scan
         * finds the same source for the 5+1 pattern). */
        L->kv_src = -1;
        static int kvshare_env = -1;
        if (kvshare_env < 0) { const char *e = getenv("PICOLM_G4_KVSHARE"); kvshare_env = e ? atoi(e) : 1; }
        if (g->n_kv_shared > 0 && kvshare_env && l >= g->n_layer - g->n_kv_shared) {
            for (int j = l - 1; j >= 0; j--)
                if (g->L[j].swa == L->swa) { L->kv_src = j; break; }
            if (L->kv_src < 0) {
                fprintf(stderr, "gemma4: layer %d has no same-class KV source\n", l);
                return -1;
            }
        }
    }
    g->max_q = max_q; g->max_kv = max_kv; g->max_ff = max_ff;

    /* KV cache, F16, per layer [slots][nkv*hd]; shared layers reuse the source */
    size_t kv_bytes = 0;
    for (int l = 0; l < g->n_layer; l++)
        if (g->L[l].kv_src < 0) kv_bytes += (size_t)g->L[l].slots * g->L[l].nkv * g->L[l].hd * 2 * 2;
    g->kv_bytes = kv_bytes;

    /* RoPE tables */
    g4_build_rope(&g->rc_swa, &g->rs_swa, g->n_pos, g->n_rot_swa, g->base_swa, NULL, 0);
    g4_build_rope(&g->rc_full, &g->rs_full, g->n_pos, g->n_rot_full, g->base_full,
                  g->rope_freqs, g->n_rope_freqs);
    if (!g->rc_swa || !g->rs_swa || !g->rc_full || !g->rs_full) { fprintf(stderr, "gemma4: OOM (rope)\n"); return -1; }

    m->state.logits = (float *)g4_alloc((size_t)g->vocab * sizeof(float));
    if (!m->state.logits) return -1;
#ifdef PICOLM_GPU
    {
        const char *ge = getenv("PICOLM_GPU");
        if (ge && atoi(ge)) (void)gemma4_gpu_init(m);   /* on failure the CPU path runs */
    }
#endif

    int nmoe = 0;
    for (int l = 0; l < g->n_layer; l++) nmoe += g->L[l].moe;
    int nswa = 0;
    for (int l = 0; l < g->n_layer; l++) nswa += g->L[l].swa;
    fprintf(stderr, "gemma4: %d layers (%d sliding-window %d, %d global), embd %d, heads %d, head_dim %d/%d, "
            "ffn %d, %s, softcap %.1f, ctx %d, KV %.1f MiB\n",
            g->n_layer, nswa, g->n_swa, g->n_layer - nswa, g->n_embd, g->n_head,
            g->hd_swa, g->hd_full, g->max_ff, nmoe ? "MoE" : "dense", g->softcap, g->n_pos, kv_bytes / 1048576.0);
    if (nmoe) fprintf(stderr, "gemma4: %d MoE layers, %d experts, top %d, expert ffn %d\n",
                      nmoe, g->n_expert, g->n_expert_used, g->n_ff_exp);
    return 0;
}

int gemma4_cpu_kv_alloc(model_t *m) {
    gemma4_t *g = m->gemma4;
    if (g->cpu_kv_ready) return 0;
    for (int l = 0; l < g->n_layer; l++) {
        g4_layer_t *L = &g->L[l];
        if (L->kv_src >= 0) {   /* shared KV: alias the source layer's cache */
            g4_layer_t *S = &g->L[L->kv_src];
            L->kc = S->kc; L->vc = S->vc;
            continue;
        }
        size_t n = (size_t)L->slots * L->nkv * L->hd;
        L->kc = (uint16_t *)g4_alloc(n * 2);
        L->vc = (uint16_t *)g4_alloc(n * 2);
        if (!L->kc || !L->vc) { fprintf(stderr, "gemma4: OOM allocating the KV cache\n"); return -1; }
    }
    /* scratch for one ubatch */
    size_t ub = (size_t)g->ub, D = (size_t)g->n_embd;
    size_t ffw = (size_t)g->max_ff;
    if (g->n_expert > 0 && (size_t)2 * g->n_ff_exp > ffw) ffw = (size_t)2 * g->n_ff_exp;
    g->x   = (float *)g4_alloc(ub * D * 4);
    g->xn  = (float *)g4_alloc(ub * D * 4);
    g->ao  = (float *)g4_alloc(ub * D * 4);
    g->mo  = (float *)g4_alloc(ub * D * 4);
    g->xn2 = (float *)g4_alloc(ub * D * 4);
    g->q   = (float *)g4_alloc(ub * g->max_q * 4);
    g->att = (float *)g4_alloc(ub * g->max_q * 4);
    g->k   = (float *)g4_alloc(ub * g->max_kv * 4);
    g->v   = (float *)g4_alloc(ub * g->max_kv * 4);
    g->ga  = (float *)g4_alloc(ub * ffw * 4);
    g->up  = (float *)g4_alloc(ub * ffw * 4);
    if (g->n_expert > 0) {
        g->rl   = (float *)g4_alloc(ub * g->n_expert * 4);
        g->sel  = (int *)g4_alloc(ub * g->n_expert_used * sizeof(int));
        g->selw = (float *)g4_alloc(ub * g->n_expert_used * 4);
        g->ein  = (float *)g4_alloc(ub * D * 4);
        g->eout = (float *)g4_alloc(ub * D * 4);
        g->etok = (int *)g4_alloc(ub * sizeof(int));
        g->ew   = (float *)g4_alloc(ub * 4);
        if (!g->rl || !g->sel || !g->selw || !g->ein || !g->eout || !g->etok || !g->ew) return -1;
    }
    if (!g->x || !g->xn || !g->ao || !g->mo || !g->xn2 || !g->q || !g->att || !g->k || !g->v || !g->ga || !g->up) {
        fprintf(stderr, "gemma4: OOM allocating scratch\n");
        return -1;
    }
    if (g->n_embd_per_layer > 0) {
        /* PLE: the projection of the whole batch (one matmul [D -> n_layer*P]),
         * then per-(token, layer) slices of P floats */
        size_t P = (size_t)g->n_embd_per_layer, nl = (size_t)g->n_layer;
        g->ple   = (float *)g4_alloc(ub * nl * P * 4);
        g->ple_x = (float *)g4_alloc(ub * P * 4);
        g->ple_g = (float *)g4_alloc(ub * P * 4);
        g->ple_p = (float *)g4_alloc(ub * D * 4);
        g->ple_row = (float *)g4_alloc(nl * P * 4);
        if (!g->ple || !g->ple_x || !g->ple_g || !g->ple_p || !g->ple_row) {
            fprintf(stderr, "gemma4: OOM allocating the per-layer embedding scratch\n");
            return -1;
        }
    }
    g->cpu_kv_ready = 1;
    return 0;
}

void gemma4_free(model_t *m) {
    gemma4_t *g = m->gemma4;
    if (!g) return;
#ifdef PICOLM_GPU
    gemma4_gpu_free(m);
#endif
    for (int l = 0; l < g->n_layer; l++)
        if (g->L[l].kv_src < 0) { g4_free(g->L[l].kc); g4_free(g->L[l].vc); }
    free(g->rc_swa); free(g->rs_swa); free(g->rc_full); free(g->rs_full);
    g4_free(g->x); g4_free(g->xn); g4_free(g->ao); g4_free(g->mo); g4_free(g->xn2); g4_free(g->q); g4_free(g->att);
    g4_free(g->k); g4_free(g->v); g4_free(g->ga); g4_free(g->up);
    g4_free(g->rl); g4_free(g->sel); g4_free(g->selw); g4_free(g->ein); g4_free(g->eout); g4_free(g->etok); g4_free(g->ew);
    g4_free(g->ple); g4_free(g->ple_x); g4_free(g->ple_g); g4_free(g->ple_p);
    g4_free(m->state.logits); m->state.logits = NULL;
    free(g);
    m->gemma4 = NULL;
}

/* ------------------------------------------------------------- CPU kernels */

static inline void g4_rms(float *out, const float *x, const float *w, int n, float eps) {
    /* Arithmetic must mirror ggml's ggml_compute_forward_rms_norm_f32 term for
     * term: the squares are formed in FLOAT and widened to a double sum; the
     * mean is a float; and the scale is 1.0f/sqrtf(mean + eps) -- NOT the double
     * 1/sqrt(ss/n+eps) this used to compute. The two differ by ~1e-7 relative,
     * which is enough to flip a Q8_0 activation quantisation boundary in a
     * downstream projection: one int8 unit in one block moves the whole output
     * vector by ~0.1%, and a stiff model (Gemma-4 12B) amplifies that over its
     * 48 layers until the logits diverge. Measured: matching ggml's float
     * scale brings attn_norm-0 from 6.1e-05 to 1.4e-06 of the reference. */
    double ss = 0;
    for (int i = 0; i < n; i++) ss += (double)(x[i] * x[i]);
    float mean = (float)(ss / n);
    float sc = 1.0f / sqrtf(mean + eps);
    if (w) for (int i = 0; i < n; i++) out[i] = x[i] * sc * w[i];
    else   for (int i = 0; i < n; i++) out[i] = x[i] * sc;
}

static inline float g4_gelu(float x) {
    /* Must mirror llama.cpp's CPU gelu, which is what the q4probe oracle computes:
     * ggml_vec_gelu_f32 with GGML_GELU_FP16 (vec.h defines it unconditionally) is a
     * 65536-entry fp16 lookup table (picolm_gelu_table in quant.c is the same
     * table) applied as
     *   x <= -10 -> 0 ;  x >= 10 -> x ;  else f16(gelu_f32(f16(x)))
     * i.e. the input is first rounded to fp16, the tanh gelu evaluated on that,
     * and the result rounded to fp16 again.
     *
     * This is NOT the shared gelu() in tensor.c: that one is the f32 tanh formula
     * since 5f0b676 (chosen so the CPU agrees with PicoLM's GPU gelu kernels, and
     * llama.cpp's CUDA op_gelu is f32 too), but llama.cpp's CPU - the reference -
     * uses the fp16 table.  The two differ by up to ~5e-4 relative: qprobe shows
     * ffn_out-0 max 0.034 / rms 18 on the 12B before, 0 after.  On the 31B the
     * same f32-vs-table difference is ~2e-4 relative of ffn_out as well, and only
     * looks harmless because its per-layer error gain is 1.068 vs the 12B's 1.120
     * (qprobe: rel err 3.6e-2 at l59 vs 0.49 at l47).  Do not "simplify" this to
     * gelu() without also deciding to diverge from llama.cpp's CPU numerics.
     *
     * g4_gelu is not taken from the picolm_gelu_table array: that is initialised
     * only by picolm.c's main(), not by the server.  The device g4_gelu in
     * backend_gpu_gemma4.cu does the same fp16 round-trip, so both PicoLM paths
     * agree with each other. */
    if (x <= -10.0f) return 0.0f;
    if (x >=  10.0f) return x;
    float xf = fp16_to_fp32(fp32_to_fp16(x));
    const float c = 0.7978845608028654f; /* sqrt(2/pi) */
    float g = 0.5f * xf * (1.0f + tanhf(c * (xf + 0.044715f * xf * xf * xf)));
    return fp16_to_fp32(fp32_to_fp16(g));
}

static inline void g4_rope_neox(float *v, int n_rot, const float *cs, const float *sn) {
    int half = n_rot / 2;
    for (int i = 0; i < half; i++) {
        float x0 = v[i], x1 = v[i + half];
        v[i]        = x0 * cs[i] - x1 * sn[i];
        v[i + half] = x0 * sn[i] + x1 * cs[i];
    }
}

static inline float g4_dot_f16(const float *q, const uint16_t *k, int n) {
#ifdef G4_F16C
    __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m256 k0 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i)));
        __m256 k1 = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(k + i + 8)));
        acc0 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i), k0, acc0);
        acc1 = _mm256_fmadd_ps(_mm256_loadu_ps(q + i + 8), k1, acc1);
    }
    acc0 = _mm256_add_ps(acc0, acc1);
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(acc0), _mm256_extractf128_ps(acc0, 1));
    s = _mm_hadd_ps(s, s); s = _mm_hadd_ps(s, s);
    float r = _mm_cvtss_f32(s);
    for (; i < n; i++) r += q[i] * fp16_to_fp32(k[i]);
    return r;
#else
    float r = 0;
    for (int i = 0; i < n; i++) r += q[i] * fp16_to_fp32(k[i]);
    return r;
#endif
}

/* acc = acc * a + w * v */
static inline void g4_axpy_f16(float *acc, float a, float w, const uint16_t *v, int n) {
#ifdef G4_F16C
    __m256 va = _mm256_set1_ps(a), vw = _mm256_set1_ps(w);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 x = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(v + i)));
        __m256 o = _mm256_mul_ps(_mm256_loadu_ps(acc + i), va);
        _mm256_storeu_ps(acc + i, _mm256_fmadd_ps(vw, x, o));
    }
    for (; i < n; i++) acc[i] = acc[i] * a + w * fp16_to_fp32(v[i]);
#else
    for (int i = 0; i < n; i++) acc[i] = acc[i] * a + w * fp16_to_fp32(v[i]);
#endif
}

static inline void g4_store_f16(uint16_t *dst, const float *src, int n) {
#ifdef G4_F16C
    int i = 0;
    for (; i + 7 < n; i += 8)
        _mm_storeu_si128((__m128i *)(dst + i), _mm256_cvtps_ph(_mm256_loadu_ps(src + i), _MM_FROUND_TO_NEAREST_INT));
    for (; i < n; i++) dst[i] = fp32_to_fp16(src[i]);
#else
    for (int i = 0; i < n; i++) dst[i] = fp32_to_fp16(src[i]);
#endif
}

static void g4_mm(float *out, const float *x, int n, const g4w_t *w, int in, int outd) {
    if (n == 1) { matmul(out, x, w->p, in, outd, w->t); return; }
    matmul_batch(out, x, n, w->p, in, outd, w->t);
    static int chk = -1;
    if (chk < 0) chk = getenv("PICOLM_G4_CHECKMM") ? 1 : 0;
    if (chk) {
        float *tmp = (float *)malloc((size_t)outd * sizeof(float));
        double worst = 0; int wt = -1;
        for (int t = 0; t < n; t++) {
            matmul(tmp, x + (size_t)t * in, w->p, in, outd, w->t);
            double mx = 0, d = 0;
            for (int i = 0; i < outd; i++) {
                double a = fabs(tmp[i]); if (a > mx) mx = a;
                double e = fabs(tmp[i] - out[(size_t)t * outd + i]); if (e > d) d = e;
            }
            if (mx > 0 && d / mx > worst) { worst = d / mx; wt = t; }
        }
        fprintf(stderr, "[g4 mm] type %d in %d out %d n %d: worst rel %.3e (row %d)\n", (int)w->t, in, outd, n, worst, wt);
        free(tmp);
    }
}

static const void *g4_slice(const g4w_t *w, int e, int rows, int cols) {
    return (const uint8_t *)w->p + (size_t)e * rows * gguf_type_row_size(w->t, cols);
}

/* ---- attention task: one (token, head) ---- */
typedef struct {
    gemma4_t *g; g4_layer_t *L; int n, p0;
} g4_attn_ctx_t;

static void g4_attn_task(int idx, void *vp) {
    g4_attn_ctx_t *a = (g4_attn_ctx_t *)vp;
    gemma4_t *g = a->g; g4_layer_t *L = a->L;
    int H = g->n_head, hd = L->hd;
    int t = idx / H, h = idx % H;
    int p = a->p0 + t;
    int kvh = h / (H / L->nkv);
    const float *q = g->q + (size_t)t * H * hd + (size_t)h * hd;
    float *o = g->att + (size_t)t * H * hd + (size_t)h * hd;
    int lo = 0;
    if (L->swa && g->n_swa > 0) { lo = p - g->n_swa + 1; if (lo < 0) lo = 0; }
    size_t row = (size_t)L->nkv * hd;
    float mx = -INFINITY, sum = 0.0f;
    for (int d = 0; d < hd; d++) o[d] = 0.0f;
    for (int j = lo; j <= p; j++) {
        size_t slot = (size_t)(j % L->slots);
        float s = g4_dot_f16(q, L->kc + slot * row + (size_t)kvh * hd, hd);
        const uint16_t *v = L->vc + slot * row + (size_t)kvh * hd;
        if (s > mx) {
            float corr = expf(mx - s);   /* exp(-inf) = 0 on the first key */
            sum = sum * corr + 1.0f;
            g4_axpy_f16(o, corr, 1.0f, v, hd);
            mx = s;
        } else {
            float w = expf(s - mx);
            sum += w;
            g4_axpy_f16(o, 1.0f, w, v, hd);
        }
    }
    float inv = 1.0f / sum;
    for (int d = 0; d < hd; d++) o[d] *= inv;
}

/* ---- per-row q/k/v prep: norms, RoPE, KV store ---- */
typedef struct { gemma4_t *g; g4_layer_t *L; int p0; } g4_qkv_ctx_t;

static void g4_qkv_task(int t, void *vp) {
    g4_qkv_ctx_t *a = (g4_qkv_ctx_t *)vp;
    gemma4_t *g = a->g; g4_layer_t *L = a->L;
    int H = g->n_head, hd = L->hd, nkv = L->nkv, p = a->p0 + t;
    float eps = g->eps;
    int half = L->n_rot / 2;
    const float *cs = (L->swa ? g->rc_swa : g->rc_full) + (size_t)p * half;
    const float *sn = (L->swa ? g->rs_swa : g->rs_full) + (size_t)p * half;
    float *q = g->q + (size_t)t * H * hd;
    for (int h = 0; h < H; h++) {
        g4_rms(q + h * hd, q + h * hd, L->q_norm, hd, eps);
        g4_rope_neox(q + h * hd, L->n_rot, cs, sn);
    }
    if (L->kv_src < 0) {   /* KV-sharing layers: only Q is computed here */
        float *k = g->k + (size_t)t * nkv * hd;
        float *v = g->v + (size_t)t * nkv * hd;
        if (!L->wv.p) memcpy(v, k, (size_t)nkv * hd * sizeof(float));
        size_t slot = (size_t)(p % L->slots), row = (size_t)nkv * hd;
        for (int h = 0; h < nkv; h++) {
            g4_rms(k + h * hd, k + h * hd, L->k_norm, hd, eps);
            g4_rope_neox(k + h * hd, L->n_rot, cs, sn);
            g4_rms(v + h * hd, v + h * hd, NULL, hd, eps);
        }
        g4_store_f16(L->kc + slot * row, k, (int)row);
        g4_store_f16(L->vc + slot * row, v, (int)row);
    }
}

/* ---- generic row ops ---- */
typedef struct { float *out; const float *x; const float *w; int dim; float eps; } g4_rows_ctx_t;
static void g4_rms_task(int t, void *vp) {
    g4_rows_ctx_t *a = (g4_rows_ctx_t *)vp;
    g4_rms(a->out + (size_t)t * a->dim, a->x + (size_t)t * a->dim, a->w, a->dim, a->eps);
}
static void g4_rms_rows(float *out, const float *x, const float *w, int n, int dim, float eps) {
    g4_rows_ctx_t a = { out, x, w, dim, eps };
    if (n == 1) g4_rms_task(0, &a); else tensor_parallel_for(n, g4_rms_task, &a);
}

typedef struct { float *ga; const float *up; int n_ff; int stride_g, stride_u; } g4_gelu_ctx_t;
static void g4_gelu_task(int t, void *vp) {
    g4_gelu_ctx_t *a = (g4_gelu_ctx_t *)vp;
    float *g = a->ga + (size_t)t * a->stride_g;
    const float *u = a->up + (size_t)t * a->stride_u;
    for (int i = 0; i < a->n_ff; i++) g[i] = g4_gelu(g[i]) * u[i];
}

/* ---- MoE (CPU) ---- */
static void g4_route(gemma4_t *g, g4_layer_t *L, int n, int l) {
    int D = g->n_embd, E = g->n_expert, K = g->n_expert_used;
    /* router input: rmsnorm(attn_out) / sqrt(D) * scale (attn_out = g->x) */
    float isq = 1.0f / sqrtf((float)D);
    for (int t = 0; t < n; t++) {
        float *xr = g->xn2 + (size_t)t * D;
        g4_rms(xr, g->x + (size_t)t * D, NULL, D, g->eps);
        for (int i = 0; i < D; i++) xr[i] *= isq * L->router_scale[i];
    }
    g4_mm(g->rl, g->xn2, n, &L->router, D, E);
    {
        int qp_pos = qprobe_target_pos();
        int qp_tok = (qp_pos >= 0) ? qp_pos : -1;
        if (qp_tok >= 0 && qp_tok < n) {
            char nm[64];
            snprintf(nm, sizeof nm, "moe_rawlogits_pico-%d", l);
            qprobe_named(nm, g->rl + (size_t)qp_tok * E, E, qp_pos);
            snprintf(nm, sizeof nm, "moe_routerin_pico-%d", l);
            qprobe_named(nm, g->xn2 + (size_t)qp_tok * D, D, qp_pos);
        }
    }
    for (int t = 0; t < n; t++) {
        float *lg = g->rl + (size_t)t * E;
        float mx = lg[0];
        for (int e = 1; e < E; e++) if (lg[e] > mx) mx = lg[e];
        double s = 0;
        for (int e = 0; e < E; e++) { lg[e] = expf(lg[e] - mx); s += lg[e]; }
        for (int e = 0; e < E; e++) lg[e] = (float)(lg[e] / s);
        int *sel = g->sel + (size_t)t * K; float *sw = g->selw + (size_t)t * K;
        float tot = 0;
        for (int k = 0; k < K; k++) {
            int best = -1; float bv = -1.0f;
            for (int e = 0; e < E; e++) {
                int used = 0;
                for (int j = 0; j < k; j++) if (sel[j] == e) { used = 1; break; }
                if (!used && lg[e] > bv) { bv = lg[e]; best = e; }
            }
            sel[k] = best; sw[k] = bv; tot += bv;
        }
        if (tot < 6.103515625e-5f) tot = 6.103515625e-5f;
        for (int k = 0; k < K; k++) sw[k] /= tot;
    }
    {
        int qp_pos = qprobe_target_pos();
        int qp_tok = (qp_pos >= 0) ? qp_pos : -1;
        if (qp_tok >= 0 && qp_tok < n) {
            char nm[64];
            int kk = K < 64 ? K : 64;
            float tmpw[64];
            for (int k = 0; k < kk; k++) tmpw[k] = (float)g->sel[qp_tok * K + k];
            snprintf(nm, sizeof nm, "moe_topk_pico-%d", l);
            qprobe_named(nm, tmpw, kk, qp_pos);
            for (int k = 0; k < kk; k++) tmpw[k] = g->selw[qp_tok * K + k];
            snprintf(nm, sizeof nm, "moe_weights_pico-%d", l);
            qprobe_named(nm, tmpw, kk, qp_pos);
        }
    }
}

static void g4_moe_cpu(gemma4_t *g, g4_layer_t *L, int n, int l) {
    int D = g->n_embd, E = g->n_expert, K = g->n_expert_used, F = g->n_ff_exp;
    g4_route(g, L, n, l);
    /* expert input: rmsnorm(attn_out) * pre_ffw_norm_2 */
    g4_rms_rows(g->xn2, g->x, L->pre_norm_2, n, D, g->eps);
    memset(g->mo, 0, (size_t)n * D * sizeof(float));
    for (int e = 0; e < E; e++) {
        int cnt = 0;
        for (int t = 0; t < n; t++)
            for (int k = 0; k < K; k++)
                if (g->sel[t * K + k] == e) { g->etok[cnt] = t; g->ew[cnt] = g->selw[t * K + k]; cnt++; }
        if (!cnt) continue;
        for (int i = 0; i < cnt; i++) memcpy(g->ein + (size_t)i * D, g->xn2 + (size_t)g->etok[i] * D, D * sizeof(float));
        if (L->gate_up_exps.p) {
            g4w_t w = { g4_slice(&L->gate_up_exps, e, 2 * F, D), L->gate_up_exps.t };
            g4_mm(g->ga, g->ein, cnt, &w, D, 2 * F);
            g4_gelu_ctx_t a = { g->ga, g->ga + F, F, 2 * F, 2 * F };
            for (int i = 0; i < cnt; i++) g4_gelu_task(i, &a);
            /* compact gate*up rows to [cnt][F] */
            for (int i = 1; i < cnt; i++) memmove(g->ga + (size_t)i * F, g->ga + (size_t)i * 2 * F, F * sizeof(float));
        } else {
            g4w_t wg = { g4_slice(&L->gate_exps, e, F, D), L->gate_exps.t };
            g4w_t wu = { g4_slice(&L->up_exps, e, F, D), L->up_exps.t };
            g4_mm(g->ga, g->ein, cnt, &wg, D, F);
            g4_mm(g->up, g->ein, cnt, &wu, D, F);
            g4_gelu_ctx_t a = { g->ga, g->up, F, F, F };
            for (int i = 0; i < cnt; i++) g4_gelu_task(i, &a);
        }
        g4w_t wd = { g4_slice(&L->down_exps, e, D, F), L->down_exps.t };
        g4_mm(g->eout, g->ga, cnt, &wd, F, D);
        float es = L->down_exps_scale ? L->down_exps_scale[e] : 1.0f;
        for (int i = 0; i < cnt; i++) {
            float w = g->ew[i] * es;
            float *dst = g->mo + (size_t)g->etok[i] * D;
            const float *src = g->eout + (size_t)i * D;
            for (int d = 0; d < D; d++) dst[d] += w * src[d];
        }
    }
}

/* ------------------------------------------------------------ CPU forward */

static void g4_embed(gemma4_t *g, const int *tok, int n) {
    int D = g->n_embd;
    float sc = sqrtf((float)D);
    size_t rb = gguf_type_row_size(g->tok.t, D);
    for (int t = 0; t < n; t++) {
        float *x = g->x + (size_t)t * D;
        dequantize_row((const uint8_t *)g->tok.p + (size_t)tok[t] * rb, x, D, g->tok.t);
        for (int i = 0; i < D; i++) x[i] *= sc;
    }
}

/* Per-layer embeddings (Gemma 4 E4B): one [P*n_layer] row per token in
 * per_layer_token_embd; the hidden state is projected to [n_layer][P] and a
 * per-(token, layer) slice gates every layer's residual stream.
 * Reference: project_per_layer_inputs() - the projection rms uses eps*n_embd
 * (the 1/sqrt(n_embd) projection scale folded in) and the proj_norm weight
 * carries the 1/sqrt(2) per-layer-input scale.
 * g->ple holds [token][layer][P]; the token embedding row is dequantized one
 * layer-slice at a time into g->ple_row (non-interleaved row addressing, like
 * g4_embed). */
static void g4_ple_project(gemma4_t *g, const int *tok, int n) {
    int D = g->n_embd, P = g->n_embd_per_layer, nl = g->n_layer;
    float is2 = 1.0f / sqrtf(2.0f);
    float proj_eps = g->eps * (float)D;
    /* tok_embd_scale = sqrt(P)/sqrt(2), folded into the embedding branch */
    float emb_scale = sqrtf((float)P) * is2;
    size_t rb_all = gguf_type_row_size(g->ple_tok.t, P * nl);
    size_t rb_one = gguf_type_row_size(g->ple_tok.t, P);
    /* one matmul for the whole batch: [n][D] -> [n][nl*P].
     The output stays t-major ([token][layer][P]) and the norm+add below runs
     IN PLACE on the same buffer: the rms/add for (l,t) only touches the
     chunk it also reads. The old [layer][token][P] re-layout aliased the
     not-yet-read projection rows for every t>0 in a batch (write (l*n+t)*P
     vs read t*nl*P + l*P coincide only when n==1), corrupting every PLE
     slice beyond the first token of the ubatch. */
    g4_mm(g->ple, g->x, n, &g->ple_proj, D, nl * P);
    for (int t = 0; t < n; t++) {
        const uint8_t *emb = (const uint8_t *)g->ple_tok.p + (size_t)tok[t] * rb_all;
        float *row = g->ple + (size_t)t * nl * P;
        for (int l = 0; l < nl; l++) {
            float *dst = row + (size_t)l * P;   /* [token][layer][P] */
            g4_rms(dst, dst, NULL, P, proj_eps);
            for (int i = 0; i < P; i++) dst[i] = dst[i] * g->ple_proj_norm[i] * is2;
            dequantize_row(emb + (size_t)l * rb_one, g->ple_row, P, g->ple_tok.t);
            for (int i = 0; i < P; i++) dst[i] += g->ple_row[i] * emb_scale;
        }
    }
}

static void g4_logits(gemma4_t *g, const float *xrow, float *logits) {
    int D = g->n_embd;
    g4_rms(g->xn, xrow, g->out_norm, D, g->eps);
    matmul(logits, g->xn, g->out.p, D, g->vocab, g->out.t);
    if (g->softcap > 0) {
        float cap = g->softcap, inv = 1.0f / cap;
        for (int i = 0; i < g->vocab; i++) logits[i] = tanhf(logits[i] * inv) * cap;
    }
}

static int g4_dbg = -2;   /* PICOLM_G4_DBG=<pos>: per-layer state of that position */

/* Per-layer embedding block (E4B): gate the layer's PLE slice with
 * gelu(inp_gate @ x), project back to D, weightless-rms + post_norm, add.
 * Runs after the FFN residual, before layer_output_scale. */
static void g4_ple_layer(gemma4_t *g, g4_layer_t *L, int l, int n, int p0) {
    int D = g->n_embd, P = g->n_embd_per_layer;
    /* gate = gelu(inp_gate @ x) * ple[l] */
    g4_mm(g->ple_g, g->x, n, &L->ple_gate, D, P);
    {   /* qprobe: gate pre-gelu + the PLE slice (reference has no matching taps,
         * but the dumps let a Python recomputation localise the op) */
        int qp_pos = qprobe_target_pos();
        int qp_tok = (qp_pos >= p0 && qp_pos < p0 + n) ? qp_pos - p0 : -1;
        if (qp_tok >= 0 && l == 0) {
            char nm[64];
            snprintf(nm, sizeof nm, "ple_gate_pre-0");
            qprobe_named(nm, g->ple_g + (size_t)qp_tok * P, P, qp_pos);
            snprintf(nm, sizeof nm, "ple_slice-0");
            qprobe_named(nm, g->ple + ((size_t)qp_tok * g->n_layer + l) * P, P, qp_pos);
            snprintf(nm, sizeof nm, "ple_proj_row-0");
            qprobe_named(nm, g->ple + (size_t)qp_tok * g->n_layer * P, P, qp_pos);
        }
    }
    int nl = g->n_layer;
    for (int t = 0; t < n; t++) {
        float *gt = g->ple_g + (size_t)t * P;
        const float *pe = g->ple + ((size_t)t * nl + l) * P;
        for (int i = 0; i < P; i++) gt[i] = g4_gelu(gt[i]) * pe[i];
    }
    g4_mm(g->ple_p, g->ple_g, n, &L->ple_proj, P, D);
    g4_rms_rows(g->ple_p, g->ple_p, L->ple_post_norm, n, D, g->eps);
    {   /* qprobe taps for the PLE block (reference names: pe_in / per_layer_embd_out) */
        int qp_pos = qprobe_target_pos();
        int qp_tok = (qp_pos >= p0 && qp_pos < p0 + n) ? qp_pos - p0 : -1;
        if (qp_tok >= 0) {
            char nm[64];
            snprintf(nm, sizeof nm, "pe_in-%d", l);
            qprobe_named(nm, g->x + (size_t)qp_tok * D, D, qp_pos);
            snprintf(nm, sizeof nm, "per_layer_embd_out-%d", l);
            qprobe_named(nm, g->ple_p + (size_t)qp_tok * D, D, qp_pos);
        }
    }
    for (size_t i = 0; i < (size_t)n * D; i++) g->x[i] += g->ple_p[i];
}

/* Run n (<= ub) tokens at positions p0..p0+n-1 through every layer. */
static void g4_run(model_t *m, const int *tok, int n, int p0, int want_logits) {
    gemma4_t *g = m->gemma4;
    int D = g->n_embd, H = g->n_head;
    if (g4_dbg == -2) { const char *e = getenv("PICOLM_G4_DBG"); g4_dbg = e ? atoi(e) : -1; }
    /* qprobe (tools/q4probe): capture the LAST row only; the reference exposes
     * per-layer residual inputs (t_layer_inp) and the final logits for one pos. */
    int qp_pos = qprobe_target_pos();
    int qp_tok = (qp_pos >= p0 && qp_pos < p0 + n) ? qp_pos - p0 : -1;
    char qp_nm[64];
    if (qp_tok >= 0) {
        qprobe_begin("gemma4", "?", getenv("PICOLM_QPROBE_PROMPT"), g->vocab, qp_pos);
        qprobe_named("inp_scaled", g->x + (size_t)qp_tok * D, D, qp_pos);
    }
    #ifdef PICOLM_GPU
    tensor_set_gpu_tensor(NULL, 0);
#endif
    tensor_set_repacked(NULL);
    g4_embed(g, tok, n);
    static int ple_off = -1;
    if (ple_off < 0) { const char *e = getenv("PICOLM_G4_PLE"); ple_off = e && atoi(e) == 0; }
    if (g->n_embd_per_layer > 0 && !ple_off) g4_ple_project(g, tok, n);
    for (int l = 0; l < g->n_layer; l++) {
        g4_layer_t *L = &g->L[l];
        int hd = L->hd, kvd = L->nkv * hd;
        if (qp_tok >= 0) qprobe_layer(l, "in", g->x + (size_t)qp_tok * D, D, qp_pos);
        g4_rms_rows(g->xn, g->x, L->attn_norm, n, D, g->eps);
        if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "attn_norm-%d", l);
            qprobe_named(qp_nm, g->xn + (size_t)qp_tok * D, D, qp_pos); }
        /* qprobe: whole-batch taps (all n rows, not just the captured position).
         * They are only emitted when PICOLM_QPROBE is set; the "*_all_pico-<l>"
         * names are picoside-only (the reference has no equivalent cb() node)
         * and exist to localise which TOKEN diverges first. */
        if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "x_in_all_pico-%d", l);
            qprobe_named(qp_nm, g->x, n * D, qp_pos); }
        g4_mm(g->q, g->xn, n, &L->wq, D, H * hd);
        if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "Qcur_pico-%d", l);
            qprobe_named(qp_nm, g->q + (size_t)qp_tok * H * hd, H * hd, qp_pos);
            snprintf(qp_nm, sizeof qp_nm, "Qcur_pre_all_pico-%d", l);
            qprobe_named(qp_nm, g->q, n * H * hd, qp_pos); }
        if (L->kv_src < 0) {   /* KV-sharing layers only project Q */
            g4_mm(g->k, g->xn, n, &L->wk, D, kvd);
            if (L->wv.p) g4_mm(g->v, g->xn, n, &L->wv, D, kvd);
            if (qp_tok >= 0) {
                snprintf(qp_nm, sizeof qp_nm, "Kcur_pico-%d", l);
                qprobe_named(qp_nm, g->k + (size_t)qp_tok * kvd, kvd, qp_pos);
                if (L->wv.p) { snprintf(qp_nm, sizeof qp_nm, "Vcur_pico-%d", l);
                    qprobe_named(qp_nm, g->v + (size_t)qp_tok * kvd, kvd, qp_pos); }
                snprintf(qp_nm, sizeof qp_nm, "Kcur_pre_all_pico-%d", l);
                qprobe_named(qp_nm, g->k, n * kvd, qp_pos);
                if (L->wv.p) { snprintf(qp_nm, sizeof qp_nm, "Vcur_pre_all_pico-%d", l);
                    qprobe_named(qp_nm, g->v, n * kvd, qp_pos); }
            }
        }
        g4_qkv_ctx_t qc = { g, L, p0 };
        if (n == 1) g4_qkv_task(0, &qc); else tensor_parallel_for(n, g4_qkv_task, &qc);
        if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "Qcur_pos-%d", l);
            qprobe_named(qp_nm, g->q + (size_t)qp_tok * H * hd, H * hd, qp_pos);
            snprintf(qp_nm, sizeof qp_nm, "Kcur_pos-%d", l);
            qprobe_named(qp_nm, g->k + (size_t)qp_tok * kvd, kvd, qp_pos);
            snprintf(qp_nm, sizeof qp_nm, "Kcur_pos_all_pico-%d", l);
            qprobe_named(qp_nm, g->k, n * kvd, qp_pos);
            snprintf(qp_nm, sizeof qp_nm, "Vcur_all_pico-%d", l);
            qprobe_named(qp_nm, g->v, n * kvd, qp_pos);
        }
        g4_attn_ctx_t ac = { g, L, n, p0 };
        tensor_parallel_for_strided(n * H, g4_attn_task, &ac);
        if (qp_tok >= 0) {   /* ref: cb(cur, "kqv_out") pre-wo attention */
            snprintf(qp_nm, sizeof qp_nm, "kqv_out_pico-%d", l);
            qprobe_named(qp_nm, g->att + (size_t)qp_tok * H * hd, H * hd, qp_pos);
            snprintf(qp_nm, sizeof qp_nm, "kqv_out_all_pico-%d", l);
            qprobe_named(qp_nm, g->att, n * H * hd, qp_pos);
            /* the F16 KV cache rows for the batch, dequantised back to f32:
             * checks the store/load round-trip (a 1-ulp f16 flip in one key
             * shifts the attention output by ~1e-3) */
            int kvd0 = L->nkv * hd;
            float *tmp = (float *)malloc((size_t)n * kvd0 * sizeof(float));
            if (tmp) {
                for (int tt = 0; tt < n; tt++) {
                    size_t slot = (size_t)((p0 + tt) % L->slots);
                    for (int d = 0; d < kvd0; d++)
                        tmp[(size_t)tt * kvd0 + d] = fp16_to_fp32(L->kc[slot * kvd0 + d]);
                }
                snprintf(qp_nm, sizeof qp_nm, "Kcache_f16-%d", l);
                qprobe_named(qp_nm, tmp, n * kvd0, qp_pos);
                for (int tt = 0; tt < n; tt++) {
                    size_t slot = (size_t)((p0 + tt) % L->slots);
                    for (int d = 0; d < kvd0; d++)
                        tmp[(size_t)tt * kvd0 + d] = fp16_to_fp32(L->vc[slot * kvd0 + d]);
                }
                snprintf(qp_nm, sizeof qp_nm, "Vcache_f16-%d", l);
                qprobe_named(qp_nm, tmp, n * kvd0, qp_pos);
                free(tmp);
            }
        }
        g4_mm(g->ao, g->att, n, &L->wo, H * hd, D);
        if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "attn_out-%d", l);
            qprobe_named(qp_nm, g->ao + (size_t)qp_tok * D, D, qp_pos); }
        g4_rms_rows(g->ao, g->ao, L->post_attn_norm, n, D, g->eps);
        for (size_t i = 0; i < (size_t)n * D; i++) g->x[i] += g->ao[i];   /* x = attn_out */

        /* FFN (dense, or the shared MLP of an MoE layer) */
        int F = L->n_ff;
        g4_rms_rows(g->xn, g->x, L->ffn_norm, n, D, g->eps);
        if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "ffn_norm-%d", l);
            qprobe_named(qp_nm, g->xn + (size_t)qp_tok * D, D, qp_pos);
            snprintf(qp_nm, sizeof qp_nm, "ffn_norm_all_pico-%d", l);
            qprobe_named(qp_nm, g->xn, n * D, qp_pos); }
        g4_mm(g->ga, g->xn, n, &L->ffn_gate, D, F);
        g4_mm(g->up, g->xn, n, &L->ffn_up, D, F);
        if (qp_tok >= 0) {
            snprintf(qp_nm, sizeof qp_nm, "ffn_gate_pre_pico-%d", l);
            qprobe_named(qp_nm, g->ga + (size_t)qp_tok * F, F, qp_pos);
            snprintf(qp_nm, sizeof qp_nm, "ffn_up_pico-%d", l);
            qprobe_named(qp_nm, g->up + (size_t)qp_tok * F, F, qp_pos);
        }
        {
            g4_gelu_ctx_t a = { g->ga, g->up, F, F, F };
            if (n == 1) g4_gelu_task(0, &a); else tensor_parallel_for(n, g4_gelu_task, &a);
        }
        if (qp_tok >= 0) {
            snprintf(qp_nm, sizeof qp_nm, "ffn_ga_pico-%d", l);
            qprobe_named(qp_nm, g->ga + (size_t)qp_tok * F, F, qp_pos);
        }
        g4_mm(g->ao, g->ga, n, &L->ffn_down, F, D);
        if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "ffn_out-%d", l);
            qprobe_named(qp_nm, g->ao + (size_t)qp_tok * D, D, qp_pos);
            snprintf(qp_nm, sizeof qp_nm, "ffn_out_all_pico-%d", l);
            qprobe_named(qp_nm, g->ao, n * D, qp_pos); }
        if (L->moe) {
            g4_rms_rows(g->ao, g->ao, L->post_norm_1, n, D, g->eps);
            if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "moe_mlp_pico-%d", l);
                qprobe_named(qp_nm, g->ao + (size_t)qp_tok * D, D, qp_pos); }
            g4_moe_cpu(g, L, n, l);
            g4_rms_rows(g->mo, g->mo, L->post_norm_2, n, D, g->eps);
            if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "moe_experts_pico-%d", l);
                qprobe_named(qp_nm, g->mo + (size_t)qp_tok * D, D, qp_pos); }
            for (size_t i = 0; i < (size_t)n * D; i++) g->ao[i] += g->mo[i];
            if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "moe_combined_pico-%d", l);
                qprobe_named(qp_nm, g->ao + (size_t)qp_tok * D, D, qp_pos); }
        }
        g4_rms_rows(g->ao, g->ao, L->post_ffw_norm, n, D, g->eps);
        if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "ffn_post_norm-%d", l);
            qprobe_named(qp_nm, g->ao + (size_t)qp_tok * D, D, qp_pos); }
        float os = L->out_scale;
        for (size_t i = 0; i < (size_t)n * D; i++) g->x[i] = g->x[i] + g->ao[i];
        if (g->n_embd_per_layer > 0 && !ple_off) g4_ple_layer(g, L, l, n, p0);
        for (size_t i = 0; i < (size_t)n * D; i++) g->x[i] *= os;
        if (qp_tok >= 0) { snprintf(qp_nm, sizeof qp_nm, "l_out-%d", l);
            qprobe_named(qp_nm, g->x + (size_t)qp_tok * D, D, qp_pos); }
        {
            static FILE *lf = NULL; static int li = 0;
            if (!li) { const char *e = getenv("PICOLM_G4_LDUMP"); li = 1; if (e) lf = fopen(e, "wb"); }
            if (lf && want_logits) { fwrite(g->x + (size_t)(n - 1) * D, sizeof(float), (size_t)D, lf); fflush(lf); }
        }
        if (g4_dbg >= p0 && g4_dbg < p0 + n) {
            const float *xr = g->x + (size_t)(g4_dbg - p0) * D;
            double ss = 0; for (int i = 0; i < D; i++) ss += (double)xr[i] * xr[i];
            fprintf(stderr, "[g4] l=%d rms %.5f x[0:4]= %.5f %.5f %.5f %.5f\n",
                    l, sqrt(ss / D), xr[0], xr[1], xr[2], xr[3]);
        }
    }
    if (want_logits) g4_logits(g, g->x + (size_t)(n - 1) * D, m->state.logits);
    if (qp_tok >= 0) {
        /* final normed hidden state, mirroring the reference's t_embd/"final" */
        g4_rms(g->xn, g->x + (size_t)qp_tok * D, g->out_norm, D, g->eps);
        qprobe_final(g->xn, D, qp_pos);
        qprobe_logits(m->state.logits, g->vocab, qp_pos);
        qprobe_end();
    }
    /* PICOLM_G4_DUMP_ALL=<file>: append the logits of every prefill row (f32) */
    {
        static FILE *fa = NULL; static int fa_init = 0;
        if (!fa_init) { const char *e = getenv("PICOLM_G4_DUMP_ALL"); fa_init = 1; if (e) fa = fopen(e, "wb"); }
        if (fa) {
            float *lg = (float *)malloc((size_t)g->vocab * sizeof(float));
            for (int t = 0; t < n; t++) {
                g4_logits(g, g->x + (size_t)t * D, lg);
                fwrite(lg, sizeof(float), (size_t)g->vocab, fa);
            }
            fflush(fa);
            free(lg);
            if (want_logits) g4_logits(g, g->x + (size_t)(n - 1) * D, m->state.logits);
        }
    }
}

float *gemma4_forward(model_t *m, int token, int pos) {
    gemma4_t *g = m->gemma4;
    if (pos >= g->n_pos) { fprintf(stderr, "gemma4: pos %d >= context %d\n", pos, g->n_pos); return NULL; }
    if (gemma4_cpu_kv_alloc(m) != 0) return NULL;
    g4_run(m, &token, 1, pos, 1);
    return m->state.logits;
}

float *gemma4_forward_prefill(model_t *m, const int *tokens, int n_tokens, int start_pos) {
    gemma4_t *g = m->gemma4;
    if (start_pos + n_tokens > g->n_pos) { fprintf(stderr, "gemma4: prompt exceeds the context (%d)\n", g->n_pos); return NULL; }
    if (gemma4_cpu_kv_alloc(m) != 0) return NULL;
    for (int off = 0; off < n_tokens; off += g->ub) {
        int cnt = n_tokens - off; if (cnt > g->ub) cnt = g->ub;
        g4_run(m, tokens + off, cnt, start_pos + off, off + cnt == n_tokens);
    }
    return m->state.logits;
}

#if !defined(PICOLM_GPU) || !defined(PICOLM_CUDA)
#ifdef PICOLM_GPU
void gemma4_gpu_free(model_t *m) { (void)m; }
int gemma4_gpu_init(model_t *m) { (void)m; return -1; }
#endif
float *gemma4_forward_gpu(model_t *m, int token, int pos) { (void)m; (void)token; (void)pos; return NULL; }
float *gemma4_forward_prefill_gpu(model_t *m, const int *tokens, int n_tokens, int start_pos) {
    (void)m; (void)tokens; (void)n_tokens; (void)start_pos; return NULL;
}
#else
/* ================================================================ GPU path
 * Every weight, the KV cache and the scratch live in VRAM; one stream, one
 * sync per forward call (the logits read-back), plus one per MoE layer in
 * prefill (the routing is grouped by expert on the host). */
#include "backend_gpu.h"

typedef struct {
    void *wq, *wk, *wv, *wo, *gate, *up, *down;
    float *attn_norm, *q_norm, *k_norm, *post_attn_norm, *ffn_norm, *post_ffw_norm;
    float *pre2, *post1, *post2, *rscale, *dscale, *router;
    void *gu_exps, *down_exps, **gu_view, **down_view;
    void *kc, *vc;
} g4g_layer_t;

typedef struct {
    int dev, rows, ub;
    g4g_layer_t L[MAX_LAYERS];
    void *out;
    float *out_norm, *rc_full, *rs_full, *rc_swa, *rs_swa;
    float *x, *xn, *xn2, *q, *k, *v, *att, *ao, *mo, *ga, *up, *logits;
    void *qh;
    float *dscr; size_t dscr_n;
    void *ascr; size_t ascr_n;          /* attention S/P scratch */
    /* MoE */
    float *rl, *wts, *xg, *gu, *hh, *dn; int *ids, *src, *pidx;
    int *h_ids; float *h_wts; int *h_src, *h_pidx, *h_cnt;
    size_t bytes;
} g4gpu_t;

static void *g4g_alloc(g4gpu_t *G, size_t bytes) {
    void *p = picolm_gpu_alloc_device(bytes ? bytes : 64, G->dev);
    if (p) G->bytes += bytes;
    return p;
}

static float *g4g_up_f32(g4gpu_t *G, const float *h, size_t n) {
    if (!h) return NULL;
    float *d = picolm_gpu_upload_f32(h, n, G->dev);
    if (d) G->bytes += n * 4;
    return d;
}

static int g4g_up_w(g4gpu_t *G, void **dst, const g4w_t *w, int I, int O) {
    if (!w->p) { *dst = NULL; return 1; }
    if (!picolm_gpu_tensor_upload(dst, w->p, w->t, I, O, G->dev) || !*dst) {
        fprintf(stderr, "gemma4: GPU upload failed (type %d, %d x %d)\n", (int)w->t, O, I);
        return 0;
    }
    G->bytes += (size_t)O * gguf_type_row_size(w->t, I);
    return 1;
}

void gemma4_gpu_free(model_t *m) {
    gemma4_t *g = m->gemma4;
    g4gpu_t *G = g ? (g4gpu_t *)g->gpu : NULL;
    if (!G) return;
    /* Device buffers are released with the process (the backend has no
     * per-buffer free for picolm_gpu_alloc_device); free host-side handles. */
    for (int l = 0; l < g->n_layer; l++) {
        g4g_layer_t *L = &G->L[l];
        if (L->gu_view) { for (int e = 0; e < g->n_expert; e++) free(L->gu_view[e]); free(L->gu_view); }
        if (L->down_view) { for (int e = 0; e < g->n_expert; e++) free(L->down_view[e]); free(L->down_view); }
    }
    free(G->h_ids); free(G->h_wts); free(G->h_src); free(G->h_pidx); free(G->h_cnt);
    free(G);
    g->gpu = NULL;
}

int gemma4_gpu_init(model_t *m) {
    gemma4_t *g = m->gemma4;
    if (g->n_embd_per_layer > 0) {
        fprintf(stderr, "gemma4: per-layer embeddings run on the CPU only\n");
        return -1;
    }
    if (picolm_gpu_device_count() <= 0) {
        const char *dev_env = getenv("PICOLM_GPU_DEVICE");
        int device = dev_env ? atoi(dev_env) : 0;
        if (!picolm_gpu_init(&device, 1)) { fprintf(stderr, "gemma4: GPU init failed, running on the CPU\n"); return -1; }
    }
    g4gpu_t *G = (g4gpu_t *)calloc(1, sizeof(g4gpu_t));
    if (!G) return -1;
    g->gpu = G;
    G->dev = picolm_gpu_device_at(0);
    const int D = g->n_embd, H = g->n_head;
    int ok = 1;
    /* weights */
    for (int l = 0; l < g->n_layer && ok; l++) {
        g4_layer_t *L = &g->L[l]; g4g_layer_t *GL = &G->L[l];
        int qd = H * L->hd, kvd = L->nkv * L->hd;
        int kv_own = L->kv_src < 0;   /* KV-sharing layers only project Q */
        ok = ok && g4g_up_w(G, &GL->wq, &L->wq, D, qd) && g4g_up_w(G, &GL->wo, &L->wo, qd, D)
                && g4g_up_w(G, &GL->gate, &L->ffn_gate, D, L->n_ff) && g4g_up_w(G, &GL->up, &L->ffn_up, D, L->n_ff)
                && g4g_up_w(G, &GL->down, &L->ffn_down, L->n_ff, D);
        if (ok && kv_own)
            ok = g4g_up_w(G, &GL->wk, &L->wk, D, kvd) && g4g_up_w(G, &GL->wv, &L->wv, D, kvd);
        if (!ok) break;
        GL->attn_norm = g4g_up_f32(G, L->attn_norm, D);
        GL->q_norm = g4g_up_f32(G, L->q_norm, L->hd);
        GL->k_norm = kv_own ? g4g_up_f32(G, L->k_norm, L->hd) : NULL;
        GL->post_attn_norm = g4g_up_f32(G, L->post_attn_norm, D);
        GL->ffn_norm = g4g_up_f32(G, L->ffn_norm, D);
        GL->post_ffw_norm = g4g_up_f32(G, L->post_ffw_norm, D);
        ok = GL->attn_norm && GL->q_norm && GL->post_attn_norm && GL->ffn_norm && GL->post_ffw_norm &&
             (GL->k_norm || !kv_own);
        if (ok && L->moe) {
            int E = g->n_expert, F = g->n_ff_exp;
            if (!L->gate_up_exps.p || L->gate_up_exps.t != GGUF_TYPE_Q8_0 || L->down_exps.t != GGUF_TYPE_Q8_0 ||
                L->router.t != GGUF_TYPE_F32) {
                fprintf(stderr, "gemma4: GPU MoE needs merged Q8_0 gate_up/down experts and an F32 router\n");
                ok = 0; break;
            }
            float *rs = (float *)malloc((size_t)D * sizeof(float));
            float isq = 1.0f / sqrtf((float)D);
            for (int i = 0; i < D; i++) rs[i] = L->router_scale[i] * isq;
            GL->rscale = g4g_up_f32(G, rs, D);
            free(rs);
            GL->dscale = g4g_up_f32(G, L->down_exps_scale, E);
            GL->pre2 = g4g_up_f32(G, L->pre_norm_2, D);
            GL->post1 = g4g_up_f32(G, L->post_norm_1, D);
            GL->post2 = g4g_up_f32(G, L->post_norm_2, D);
            GL->router = g4g_up_f32(G, (const float *)L->router.p, (size_t)E * D);
            ok = GL->rscale && GL->pre2 && GL->post1 && GL->post2 && GL->router &&
                 g4g_up_w(G, &GL->gu_exps, &L->gate_up_exps, D, E * 2 * F) &&
                 g4g_up_w(G, &GL->down_exps, &L->down_exps, F, E * D);
            if (!ok) break;
            GL->gu_view = (void **)calloc((size_t)E, sizeof(void *));
            GL->down_view = (void **)calloc((size_t)E, sizeof(void *));
            for (int e = 0; e < E; e++) {
                GL->gu_view[e] = g4gpu_tensor_view(GL->gu_exps, (size_t)e * 2 * F, 2 * F);
                GL->down_view[e] = g4gpu_tensor_view(GL->down_exps, (size_t)e * D, D);
            }
        }
    }
    ok = ok && g4g_up_w(G, &G->out, &g->out, D, g->vocab);
    if (ok) {
        G->out_norm = g4g_up_f32(G, g->out_norm, D);
        size_t hf = (size_t)g->n_pos * (g->n_rot_full / 2), hs = (size_t)g->n_pos * (g->n_rot_swa / 2);
        G->rc_full = g4g_up_f32(G, g->rc_full, hf); G->rs_full = g4g_up_f32(G, g->rs_full, hf);
        G->rc_swa = g4g_up_f32(G, g->rc_swa, hs);   G->rs_swa = g4g_up_f32(G, g->rs_swa, hs);
        ok = G->out_norm && G->rc_full && G->rs_full && G->rc_swa && G->rs_swa;
    }
    /* KV cache; KV-sharing layers alias the source layer's device buffers */
    for (int l = 0; l < g->n_layer && ok; l++) {
        g4_layer_t *L = &g->L[l];
        if (L->kv_src >= 0) { G->L[l].kc = G->L[L->kv_src].kc; G->L[l].vc = G->L[L->kv_src].vc; continue; }
        size_t n = (size_t)L->slots * L->nkv * L->hd * 2;
        G->L[l].kc = g4g_alloc(G, n); G->L[l].vc = g4g_alloc(G, n);
        ok = G->L[l].kc && G->L[l].vc &&
             picolm_gpu_device_memset(G->L[l].kc, 0, n, G->dev) && picolm_gpu_device_memset(G->L[l].vc, 0, n, G->dev);
    }
    /* scratch */
    if (ok) {
        /* batch size: PICOLM_G4_GPU_UB, else the largest of 2048/1024/512 whose
         * scratch fits next to the weights (plus ~0.9 GB for the GEMM's fp16
         * weight copy and activation buffers) */
        size_t per_row = (size_t)4 * (4 * D + 2 * g->max_q + 2 * g->max_kv + 2 * g->max_ff) + (size_t)2 * g->max_q;
        if (g->n_expert > 0)
            per_row += (size_t)4 * (g->n_expert + (size_t)g->n_expert_used * (3 + 2 * (size_t)D + 3 * (size_t)g->n_ff_exp));
        const char *eu = getenv("PICOLM_G4_GPU_UB");
        int ub = eu ? atoi(eu) : 0;
        if (ub <= 0) {
            size_t fr = 0, tot = 0;
            picolm_gpu_mem_info(G->dev, &fr, &tot);
            size_t margin = (size_t)900 << 20;
            ub = 512;
            for (int c = 2048; c > 512; c /= 2)
                if (fr > margin && (size_t)c * per_row < fr - margin) { ub = c; break; }
        }
        if (ub < 1) ub = 1;
        G->ub = ub;
        int R = (ub + 31) & ~31;
        G->rows = R;
        /* attention S (f32) + P (f16) for a few heads of one ua-row chunk */
        G->ascr_n = (size_t)256 << 20;
        {
            size_t one = (size_t)g->ua * (size_t)g->n_pos * 6 + ((size_t)32 << 20);
            if (one > G->ascr_n) G->ascr_n = one;
        }
        G->ascr = g4g_alloc(G, G->ascr_n);
        size_t ffw = (size_t)g->max_ff;
        G->x = g4g_alloc(G, (size_t)R * D * 4);   G->xn = g4g_alloc(G, (size_t)R * D * 4);
        G->ao = g4g_alloc(G, (size_t)R * D * 4);  G->mo = g4g_alloc(G, (size_t)R * D * 4);
        if (g->n_expert > 0) G->xn2 = g4g_alloc(G, (size_t)R * D * 4);
        G->q = g4g_alloc(G, (size_t)R * g->max_q * 4); G->att = g4g_alloc(G, (size_t)R * g->max_q * 4);
        G->qh = g4g_alloc(G, (size_t)R * g->max_q * 2);
        G->k = g4g_alloc(G, (size_t)R * g->max_kv * 4); G->v = g4g_alloc(G, (size_t)R * g->max_kv * 4);
        G->ga = g4g_alloc(G, (size_t)R * ffw * 4); G->up = g4g_alloc(G, (size_t)R * ffw * 4);
        G->logits = g4g_alloc(G, (size_t)g->vocab * 4);
        size_t dn = 0;
        for (int l = 0; l < g->n_layer; l++) {
            g4_layer_t *L = &g->L[l];
            size_t ns = (size_t)((g->n_pos + 31) / 32);   /* worst case: PICOLM_G4_DEC_MINKEYS >= 32 */
            size_t need = (size_t)H * ns * (2 + L->hd);
            if (need > dn) dn = need;
        }
        G->dscr_n = dn; G->dscr = g4g_alloc(G, dn * 4);
        ok = (g->n_expert == 0 || G->xn2) && G->x && G->xn && G->ao && G->mo && G->q && G->att && G->qh && G->k && G->v && G->ga && G->up &&
             G->logits && G->dscr && G->ascr;
        if (ok && g->n_expert > 0) {
            int E = g->n_expert, K = g->n_expert_used, F = g->n_ff_exp;
            size_t P = (size_t)R * K;
            G->rl = g4g_alloc(G, (size_t)R * E * 4); G->wts = g4g_alloc(G, P * 4);
            G->ids = g4g_alloc(G, P * 4); G->src = g4g_alloc(G, P * 4); G->pidx = g4g_alloc(G, P * 4);
            G->xg = g4g_alloc(G, P * D * 4); G->gu = g4g_alloc(G, P * 2 * F * 4);
            G->hh = g4g_alloc(G, P * F * 4); G->dn = g4g_alloc(G, P * D * 4);
            G->h_ids = (int *)malloc(P * sizeof(int)); G->h_wts = (float *)malloc(P * sizeof(float));
            G->h_src = (int *)malloc(P * sizeof(int)); G->h_pidx = (int *)malloc(P * sizeof(int));
            G->h_cnt = (int *)malloc((size_t)(E + 1) * sizeof(int));
            ok = G->rl && G->wts && G->ids && G->src && G->pidx && G->xg && G->gu && G->hh && G->dn &&
                 G->h_ids && G->h_wts && G->h_src && G->h_pidx && G->h_cnt;
        }
    }
    if (!ok) {
        fprintf(stderr, "gemma4: GPU setup failed after %.1f MiB, running on the CPU\n", G->bytes / 1048576.0);
        gemma4_gpu_free(m);
        return -1;
    }
    m->gpu.device = G->dev;
    m->gpu.active = 1;
    m->gpu.kv_active = 1;
    fprintf(stderr, "gemma4: on GPU %d, %.1f MiB (weights, KV cache, scratch for %d-token batches)\n",
            G->dev, G->bytes / 1048576.0, G->ub);
    return 0;
}

#define G4CK(x) do { if (!(x)) { fprintf(stderr, "gemma4: GPU step failed: %s (layer %d)\n", #x, l); return 0; } } while (0)

/* Routed experts of one layer for S tokens: input G->xn (already
 * rmsnorm(x) * pre_ffw_norm_2), output G->mo. */
static int g4g_moe(gemma4_t *g, g4gpu_t *G, g4_layer_t *Lc, g4g_layer_t *L, int S, int l) {
    const int D = g->n_embd, E = g->n_expert, K = g->n_expert_used, F = g->n_ff_exp, dev = G->dev;
    (void)Lc;
    /* router: W_r (rmsnorm(x) / sqrt(D) * scale) [in G->mo], softmax, top-k (scale
     * folded into the weights); expert input rmsnorm(x) * pre_ffw_norm_2 in G->xn2 */
    G4CK(g4gpu_router(G->rl, G->mo, L->router, S, D, E, dev));
    G4CK(g4gpu_topk(G->ids, G->wts, G->rl, L->dscale, S, E, K, dev));
    const void *wgu = picolm_gpu_tensor_weights((picolm_gpu_tensor_t *)L->gu_exps);
    const void *wd = picolm_gpu_tensor_weights((picolm_gpu_tensor_t *)L->down_exps);
    if (S == 1)
        return g4gpu_moe_decode(G->mo, G->xn2, wgu, g4gpu_tensor_row_bytes(L->gu_exps), wd,
                                g4gpu_tensor_row_bytes(L->down_exps), G->ids, G->wts, K, D, F, G->gu, G->hh, dev);
    /* prefill: group the (token, slot) pairs by expert on the host */
    const int P = S * K;
    G4CK(picolm_gpu_memcpy_async(G->h_ids, G->ids, (size_t)P * sizeof(int), -1, dev));
    G4CK(picolm_gpu_sync(dev));
    int *cnt = G->h_cnt;
    memset(cnt, 0, (size_t)(E + 1) * sizeof(int));
    for (int i = 0; i < P; i++) cnt[G->h_ids[i] + 1]++;
    for (int e = 0; e < E; e++) cnt[e + 1] += cnt[e];          /* cnt[e] = start of expert e */
    {
        int *cur = (int *)malloc((size_t)E * sizeof(int));
        if (!cur) return 0;
        memcpy(cur, cnt, (size_t)E * sizeof(int));
        for (int i = 0; i < P; i++) {
            int pos = cur[G->h_ids[i]]++;
            G->h_src[pos] = i / K;
            G->h_pidx[i] = pos;
        }
        free(cur);
    }
    G4CK(picolm_gpu_memcpy_async(G->src, G->h_src, (size_t)P * sizeof(int), 1, dev));
    G4CK(picolm_gpu_memcpy_async(G->pidx, G->h_pidx, (size_t)P * sizeof(int), 1, dev));
    G4CK(g4gpu_gather(G->xg, G->xn2, G->src, P, D, dev));
    for (int e = 0; e < E; e++) {
        int n = cnt[e + 1] - cnt[e];
        if (!n) continue;
        G4CK(picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)L->gu_view[e], G->gu + (size_t)cnt[e] * 2 * F,
                                   G->xg + (size_t)cnt[e] * D, n, dev, 0, 0));
    }
    G4CK(g4gpu_gelu_mul_merged(G->hh, G->gu, P, F, dev));
    for (int e = 0; e < E; e++) {
        int n = cnt[e + 1] - cnt[e];
        if (!n) continue;
        G4CK(picolm_gpu_matmul_dev((picolm_gpu_tensor_t *)L->down_view[e], G->dn + (size_t)cnt[e] * D,
                                   G->hh + (size_t)cnt[e] * F, n, dev, 0, 0));
    }
    G4CK(g4gpu_moe_combine(G->mo, G->dn, G->pidx, G->wts, S, K, D, dev));
    return 1;
}

/* Run S (<= ub) tokens at p0..p0+S-1. Returns 1 on success. */
static int g4_run_gpu(model_t *m, const int *tok, int S, int p0, int want_logits) {
    gemma4_t *g = m->gemma4; g4gpu_t *G = (g4gpu_t *)g->gpu;
    const int D = g->n_embd, H = g->n_head, dev = G->dev;
    const float eps = g->eps;
    int l = -1;
    /* embedding rows, dequantised on the host */
    {
        float *hx = picolm_gpu_staging_host(dev, (size_t)S * D * sizeof(float));
        if (!hx) return 0;
        float sc = sqrtf((float)D);
        size_t rb = gguf_type_row_size(g->tok.t, D);
        for (int t = 0; t < S; t++) {
            float *x = hx + (size_t)t * D;
            dequantize_row((const uint8_t *)g->tok.p + (size_t)tok[t] * rb, x, D, g->tok.t);
            for (int i = 0; i < D; i++) x[i] *= sc;
        }
        G4CK(picolm_gpu_memcpy_async(G->x, hx, (size_t)S * D * sizeof(float), 1, dev));
    }
    static int fuse = -1;
    if (fuse < 0) { const char *e = getenv("PICOLM_G4_FUSE"); fuse = e ? atoi(e) : 1; }
    if (fuse) G4CK(g4gpu_rmsnorm_rows(G->xn, G->x, G->L[0].attn_norm, S, D, eps, 0, 0, dev));
    for (l = 0; l < g->n_layer; l++) {
        g4_layer_t *Lc = &g->L[l]; g4g_layer_t *L = &G->L[l];
        const int hd = Lc->hd, F = Lc->n_ff;
        if (!fuse) G4CK(g4gpu_rmsnorm_rows(G->xn, G->x, L->attn_norm, S, D, eps, 0, 0, dev));
        int qkv_done = 0;
        int kv_own = Lc->kv_src < 0;
        if (S == 1 && fuse && kv_own) {
            if (L->wv) qkv_done = picolm_gpu_matmul_dev_qkv(L->wq, L->wk, L->wv, G->q, G->k, G->v, G->xn, 1, dev, 0, 0, 0);
            else qkv_done = picolm_gpu_matmul_dev_gu(L->wq, L->wk, G->q, G->k, G->xn, 1, dev, 0, 0);
        }
        if (!qkv_done) {
            G4CK(picolm_gpu_matmul_dev(L->wq, G->q, G->xn, S, dev, 0, 0));
            if (kv_own) {
                G4CK(picolm_gpu_matmul_dev(L->wk, G->k, G->xn, S, dev, 0, 0));
                if (L->wv) G4CK(picolm_gpu_matmul_dev(L->wv, G->v, G->xn, S, dev, 0, 0));
            }
        }
        int nswa = Lc->swa ? g->n_swa : 0;
        /* norms + RoPE + KV store, then attention, in chunks of ua rows: the
         * sliding-window ring only has ua slots of headroom */
        for (int c = 0; c < S; c += g->ua) {
            int Sc = S - c; if (Sc > g->ua) Sc = g->ua;
            size_t qo = (size_t)c * H * hd, ko = (size_t)c * Lc->nkv * hd;
            G4CK(g4gpu_qkv(G->q + qo, (uint16_t *)G->qh + qo, G->k + ko, kv_own ? (L->wv ? G->v + ko : NULL) : NULL,
                           L->kc, L->vc, L->q_norm, kv_own ? L->k_norm : NULL,
                           Lc->swa ? G->rc_swa : G->rc_full, Lc->swa ? G->rs_swa : G->rs_full,
                           Sc, p0 + c, H, Lc->nkv, hd, Lc->n_rot, Lc->slots, eps, dev, kv_own));
            if (S == 1) break;
            static int attn_mode = -1;
            if (attn_mode < 0) { const char *e = getenv("PICOLM_G4_ATTN"); attn_mode = e ? atoi(e) : 1; }
            if (attn_mode == 0 || !g4gpu_attn_gemm(G->att + qo, (uint16_t *)G->qh + qo, L->kc, L->vc, Sc, p0 + c, H,
                                                   Lc->nkv, hd, Lc->slots, nswa, G->ascr, G->ascr_n, dev))
                G4CK(g4gpu_attn_prefill(G->att + qo, (uint16_t *)G->qh + qo, L->kc, L->vc, Sc, p0 + c, H, Lc->nkv, hd,
                                        Lc->slots, nswa, dev));
        }
        static int dec_pf = -1;
        if (dec_pf < 0) dec_pf = getenv("PICOLM_G4_DEC_PREFILL") ? 1 : 0;
        if (S == 1 && !dec_pf)
            G4CK(g4gpu_attn_decode(G->att, G->q, L->kc, L->vc, p0, H, Lc->nkv, hd, Lc->slots, nswa,
                                   G->dscr, G->dscr_n, dev));
        else if (S == 1)
            G4CK(g4gpu_attn_prefill(G->att, G->qh, L->kc, L->vc, 1, p0, H, Lc->nkv, hd, Lc->slots, nswa, dev));
        G4CK(picolm_gpu_matmul_dev(L->wo, G->ao, G->att, S, dev, 0, 0));
        /* FFN (dense, or the shared MLP of an MoE layer) */
        if (fuse) {
            G4CK(g4gpu_post_attn(G->x, G->ao, L->post_attn_norm, G->xn, L->ffn_norm,
                                 Lc->moe ? G->mo : NULL, L->rscale, Lc->moe ? G->xn2 : NULL, L->pre2, S, D, eps, dev));
        } else {
            G4CK(g4gpu_norm_add(G->x, G->ao, L->post_attn_norm, S, D, eps, 1.0f, dev));
            G4CK(g4gpu_rmsnorm_rows(G->xn, G->x, L->ffn_norm, S, D, eps, 0, 0, dev));
            if (Lc->moe) {
                G4CK(g4gpu_rmsnorm_rows(G->mo, G->x, L->rscale, S, D, eps, 0, 0, dev));
                G4CK(g4gpu_rmsnorm_rows(G->xn2, G->x, L->pre2, S, D, eps, 0, 0, dev));
            }
        }
        if (!(S == 1 && fuse && picolm_gpu_matmul_dev_gu(L->gate, L->up, G->ga, G->up, G->xn, 1, dev, 0, 0))) {
            G4CK(picolm_gpu_matmul_dev(L->gate, G->ga, G->xn, S, dev, 0, 0));
            G4CK(picolm_gpu_matmul_dev(L->up, G->up, G->xn, S, dev, 0, 0));
        }
        G4CK(g4gpu_gelu_mul(G->ga, G->up, S, F, F, F, dev));
        G4CK(picolm_gpu_matmul_dev(L->down, G->ao, G->ga, S, dev, 0, 0));
        if (Lc->moe) G4CK(g4g_moe(g, G, Lc, L, S, l));
        if (fuse) {
            const int last = l + 1 == g->n_layer;
            G4CK(g4gpu_post_ffn(G->x, G->ao, Lc->moe ? G->mo : NULL, L->post1, L->post2, L->post_ffw_norm,
                                Lc->out_scale, last ? NULL : G->xn, last ? NULL : G->L[l + 1].attn_norm, S, D, eps, dev));
        } else {
            if (Lc->moe) G4CK(g4gpu_norm2_sum(G->ao, G->mo, L->post1, L->post2, S, D, eps, dev));
            G4CK(g4gpu_norm_add(G->x, G->ao, L->post_ffw_norm, S, D, eps, Lc->out_scale, dev));
        }
        {   /* PICOLM_G4_LDUMP=<file>: residual of the last row after every layer (debug) */
            static FILE *lf = NULL; static int li = 0;
            if (!li) { const char *e = getenv("PICOLM_G4_LDUMP"); li = 1; if (e) lf = fopen(e, "wb"); }
            if (lf && want_logits) {
                float *row = (float *)malloc((size_t)D * sizeof(float));
                G4CK(picolm_gpu_memcpy_async(row, G->x + (size_t)(S - 1) * D, (size_t)D * sizeof(float), -1, dev));
                G4CK(picolm_gpu_sync(dev));
                fwrite(row, sizeof(float), (size_t)D, lf); fflush(lf);
                free(row);
            }
        }
    }
    {   /* PICOLM_G4_DUMP_ALL=<file>: logits of every row (f32), debug only */
        static FILE *fa = NULL; static int fa_init = 0;
        if (!fa_init) { const char *e = getenv("PICOLM_G4_DUMP_ALL"); fa_init = 1; if (e) fa = fopen(e, "wb"); }
        if (fa) {
            float *lg = (float *)malloc((size_t)g->vocab * sizeof(float));
            static int from = -2;
            if (from == -2) { const char *e = getenv("PICOLM_G4_DUMP_FROM"); from = e ? atoi(e) : 0; }
            for (int t = 0; lg && t < S; t++) {
                if (p0 + t < from) continue;
                G4CK(g4gpu_rmsnorm_rows(G->xn, G->x + (size_t)t * D, G->out_norm, 1, D, eps, 0, 0, dev));
                G4CK(picolm_gpu_matmul_dev(G->out, G->logits, G->xn, 1, dev, 0, 0));
                if (g->softcap > 0) G4CK(g4gpu_softcap(G->logits, g->vocab, g->softcap, dev));
                G4CK(picolm_gpu_memcpy_async(lg, G->logits, (size_t)g->vocab * sizeof(float), -1, dev));
                G4CK(picolm_gpu_sync(dev));
                fwrite(lg, sizeof(float), (size_t)g->vocab, fa);
            }
            fflush(fa);
            free(lg);
        }
    }
    if (want_logits) {
        G4CK(g4gpu_rmsnorm_rows(G->xn, G->x + (size_t)(S - 1) * D, G->out_norm, 1, D, eps, 0, 0, dev));
        G4CK(picolm_gpu_matmul_dev(G->out, G->logits, G->xn, 1, dev, 0, 0));
        if (g->softcap > 0) G4CK(g4gpu_softcap(G->logits, g->vocab, g->softcap, dev));
        G4CK(picolm_gpu_memcpy_async(m->state.logits, G->logits, (size_t)g->vocab * sizeof(float), -1, dev));
    }
    G4CK(picolm_gpu_sync(dev));
    return 1;
}

float *gemma4_forward_gpu(model_t *m, int token, int pos) {
    gemma4_t *g = m->gemma4;
    if (!g || !g->gpu) return NULL;
    if (pos >= g->n_pos) { fprintf(stderr, "gemma4: pos %d >= context %d\n", pos, g->n_pos); return NULL; }
    return g4_run_gpu(m, &token, 1, pos, 1) ? m->state.logits : NULL;
}

float *gemma4_forward_prefill_gpu(model_t *m, const int *tokens, int n_tokens, int start_pos) {
    gemma4_t *g = m->gemma4;
    if (!g || !g->gpu) return NULL;
    if (start_pos + n_tokens > g->n_pos) { fprintf(stderr, "gemma4: prompt exceeds the context (%d)\n", g->n_pos); return NULL; }
    g4gpu_t *G = (g4gpu_t *)g->gpu;
    for (int off = 0; off < n_tokens; off += G->ub) {
        int cnt = n_tokens - off; if (cnt > G->ub) cnt = G->ub;
        if (!g4_run_gpu(m, tokens + off, cnt, start_pos + off, off + cnt == n_tokens)) return NULL;
    }
    return m->state.logits;
}
#endif
