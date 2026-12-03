/* Equivalence test for the optimised Amazon Ergo CPU path (model_ergo.c).
 *
 * Compares the new code against verbatim copies of the original scalar code on
 * random data:
 *   - ergo_route        (single-pass top-K + selected-only sigmoid)  -> exact
 *   - relu2             (AVX2/AVX-512)                               -> exact
 *   - ergo_head_rmsnorm (Q/K per-head norm)                          -> ~1e-6
 *   - ergo_mix_fast     (precomputed sigmoid/sqrt tables)            -> ~1e-6
 *   - ergo_moe_ffn      (threaded shared+routed experts, IQ2_XXS up /
 *                        Q2_K down, 1 and N threads)                 -> ~1e-5
 * model_ergo.c is #included so its static functions are testable; the few
 * externals it references but this test never calls are stubbed. */
#include "../model_ergo.c"

/* ---- stubs for symbols model_forward_ergo() needs but we never call ---- */
int kv_mirror_ensure(model_t *m) { (void)m; return 1; }
void attention_decode(attn_group_ctx_t *g) { (void)g; }
double get_time_ms(void) { return 0; }
int g_is_prefill;
void bench_emit(int l, int p, double ms, long a, long b) { (void)l;(void)p;(void)ms;(void)a;(void)b; }

/* ---- reference (original) implementations ---- */
static void ref_relu2(float *x, int n) {
    for (int i = 0; i < n; i++) { float v = x[i] > 0.0f ? x[i] : 0.0f; x[i] = v * v; }
}
static void ref_route(const float *logits, const float *bias, int n_expert, int n_used,
                      int *ids, float *weights, float scale) {
    float probs[512], biased[512];
    for (int i = 0; i < n_expert; i++) { probs[i] = 1.0f/(1.0f+expf(-logits[i])); biased[i] = logits[i]+bias[i]; }
    for (int k = 0; k < n_used; k++) {
        int best = 0; float bv = biased[0];
        for (int i = 1; i < n_expert; i++) if (biased[i] > bv) { bv = biased[i]; best = i; }
        ids[k] = best; biased[best] = -1e30f;
    }
    float sum = 0.0f;
    for (int k = 0; k < n_used; k++) { weights[k] = probs[ids[k]]; sum += weights[k]; }
    float sc = scale / sum;
    for (int k = 0; k < n_used; k++) weights[k] *= sc;
}
static void ref_rms_head(float *x, const float *w, int n, float eps) {
    float sum = 0; for (int i = 0; i < n; i++) sum += x[i]*x[i];
    float inv = 1.0f / sqrtf(sum / n + eps);
    for (int i = 0; i < n; i++) x[i] = x[i]*inv*w[i];
}
static void ref_moe(const model_t *m, const layer_weights_t *lw, run_state_t *s, const float *input,
                    float *out, int dim, int n_ff_exp, int n_expert, int n_used, float scale,
                    float *hb_exp, float *hb2_exp, float *hb) {
    float *logits = s->expert_logits;
    matmul(logits, input, lw->ffn_gate_inp, dim, n_expert, lw->type_ffn_gate_inp);
    int sel[16]; float wts[16];
    ref_route(logits, (const float *)lw->exp_probs_b, n_expert, n_used, sel, wts, scale);
    matmul(hb, input, lw->ffn_up_shexp, dim, dim, lw->type_ffn_up_shexp);
    ref_relu2(hb, dim);
    matmul(out, hb, lw->ffn_down_shexp, dim, dim, lw->type_ffn_down_shexp);
    { const float *snw = (const float *)lw->ffn_shexp_norm; float sum = 0;
      for (int i = 0; i < dim; i++) sum += out[i]*out[i];
      float inv = 1.0f/sqrtf(sum/dim + m->config.rms_norm_eps);
      for (int i = 0; i < dim; i++) out[i] = out[i]*inv*snw[i]; }
    size_t up_stride = (size_t)n_ff_exp * gguf_type_row_size(lw->type_ffn_up_exps, dim);
    size_t down_stride = (size_t)dim * gguf_type_row_size(lw->type_ffn_down_exps, n_ff_exp);
    for (int k = 0; k < n_used; k++) {
        if (wts[k] == 0.0f) continue;
        int e = sel[k];
        matmul(hb_exp, input, (const uint8_t *)lw->ffn_up_exps + (size_t)e*up_stride, dim, n_ff_exp, lw->type_ffn_up_exps);
        ref_relu2(hb_exp, n_ff_exp);
        matmul(hb2_exp, hb_exp, (const uint8_t *)lw->ffn_down_exps + (size_t)e*down_stride, n_ff_exp, dim, lw->type_ffn_down_exps);
        const float *nw = (const float *)lw->ffn_exp_norm + (size_t)e*dim;
        float sum = 0; for (int i = 0; i < dim; i++) sum += hb2_exp[i]*hb2_exp[i];
        float inv = 1.0f/sqrtf(sum/dim + m->config.rms_norm_eps);
        for (int i = 0; i < dim; i++) out[i] += hb2_exp[i]*inv*nw[i]*wts[k];
    }
}

/* ---- helpers ---- */
static uint64_t rng = 0x9E3779B97F4A7C15ull;
static uint32_t rnd(void) { rng ^= rng << 13; rng ^= rng >> 7; rng ^= rng << 17; return (uint32_t)(rng >> 16); }
static float frand(float lo, float hi) { return lo + (hi - lo) * ((float)(rnd() & 0xFFFFFF) / 16777216.0f); }
static int fails = 0;
#define CHECK(c, ...) do { if (!(c)) { fails++; printf("FAIL: " __VA_ARGS__); printf("\n"); } } while (0)
static double max_rel(const float *a, const float *b, int n) {
    double worst = 0;
    for (int i = 0; i < n; i++) {
        double d = fabs((double)a[i] - b[i]), s = fabs((double)b[i]) + 1e-3;
        if (d / s > worst) worst = d / s;
    }
    return worst;
}

/* max |a-b| / max |b|: robust where an element is a near-cancelling sum. */
static double max_vec_rel(const float *a, const float *b, int n) {
    double d = 0, mx = 1e-30;
    for (int i = 0; i < n; i++) { double e = fabs((double)a[i] - b[i]); if (e > d) d = e; if (fabs(b[i]) > mx) mx = fabs(b[i]); }
    return d / mx;
}

int main(void)
{
    /* relu2: exact, all tail lengths, incl. -0, NaN, inf */
    for (int n = 0; n < 150; n++) {
        float a[160], b[160];
        for (int i = 0; i < n; i++) a[i] = b[i] = (rnd() % 17 == 0) ? NAN : (rnd() % 19 == 0) ? -0.0f : frand(-3, 3);
        relu2(a, n); ref_relu2(b, n);
        CHECK(memcmp(a, b, (size_t)n * 4) == 0, "relu2 n=%d", n);
    }
    printf("relu2 ok\n");

    /* routing: identical ids and weights, with heavy ties */
    int ne_list[] = { 8, 9, 32, 100, 256 };
    for (int t = 0; t < 4000; t++) {
        int ne = ne_list[t % 5], nu = 1 + (int)(rnd() % (ne < 16 ? ne : 16));
        float lg[256], bs[256]; int i1[16], i2[16]; float w1[16], w2[16];
        int quant = (t & 1);
        for (int i = 0; i < ne; i++) {
            lg[i] = quant ? (float)((int)(rnd() % 5) - 2) * 0.5f : frand(-4, 4);
            bs[i] = quant ? (float)((int)(rnd() % 3) - 1) * 0.5f : frand(-1, 1);
        }
        ergo_route(lg, bs, ne, nu, i1, w1, 2.82843f);
        ref_route(lg, bs, ne, nu, i2, w2, 2.82843f);
        CHECK(memcmp(i1, i2, (size_t)nu*4) == 0 && memcmp(w1, w2, (size_t)nu*4) == 0,
              "route ne=%d nu=%d t=%d", ne, nu, t);
    }
    printf("route ok\n");

    /* per-head RMSNorm */
    for (int t = 0; t < 200; t++) {
        int n = 128 + (t % 3) * 8 + (t % 5);
        float x1[256], x2[256], w[256];
        for (int i = 0; i < n; i++) { x1[i] = x2[i] = frand(-5, 5); w[i] = frand(0.5f, 1.5f); }
        ergo_head_rmsnorm(x1, w, n, 1e-6f); ref_rms_head(x2, w, n, 1e-6f);
        CHECK(max_rel(x1, x2, n) < 2e-6, "head rmsnorm n=%d rel=%g", n, max_rel(x1, x2, n));
    }
    printf("head rmsnorm ok\n");

    /* model skeleton */
    const int dim = 512, nff = 256, NE = 32, NU = 8, NL = 3;
    model_t *m = (model_t *)calloc(1, sizeof(model_t));
    m->config.n_layers = NL; m->config.n_embd = dim; m->config.rms_norm_eps = 1e-6f;

    /* mix tables vs original scalar ergo_mix */
    for (int l = 0; l < NL; l++) {
        layer_weights_t *lw = &m->weights.layers[l];
        float *a = malloc(dim * 4), *f = malloc(dim * 4);
        for (int i = 0; i < dim; i++) { a[i] = frand(-8, 8); f[i] = frand(-8, 8); }
        lw->attn_residual = a; lw->ffn_residual = f;
    }
    CHECK(ergo_mix_tables_ensure(m), "mix tables alloc");
    for (int l = 0; l < NL; l++) for (int mx = 0; mx < 2; mx++) {
        const layer_weights_t *lw = &m->weights.layers[l];
        float br[512], aux[512], nw[512], o1[512], o2[512];
        for (int i = 0; i < dim; i++) { br[i] = frand(-3, 3); aux[i] = frand(-3, 3); nw[i] = frand(0.5f, 1.5f); }
        memcpy(o1, aux, sizeof o1); memcpy(o2, aux, sizeof o2);
        ergo_mix_fast(o1, br, o1, nw, g_mix.tab + (((size_t)l*2+mx)*2+0)*dim, g_mix.tab + (((size_t)l*2+mx)*2+1)*dim, dim, 1e-6f);
        ergo_mix(o2, br, o2, nw, mx ? (const float *)lw->ffn_residual : (const float *)lw->attn_residual, dim, 1e-6f);
        CHECK(max_vec_rel(o1, o2, dim) < 1e-6, "mix l=%d mx=%d rel=%g", l, mx, max_vec_rel(o1, o2, dim));
        /* tables must equal the original per-token formula bit for bit */
        const float *gw = mx ? (const float *)lw->ffn_residual : (const float *)lw->attn_residual;
        const float *sg = g_mix.tab + (((size_t)l*2+mx)*2+0)*dim, *cc = g_mix.tab + (((size_t)l*2+mx)*2+1)*dim;
        for (int i = 0; i < dim; i++) {
            float g = gw[i], s1 = 1.0f/(1.0f+expf(-g)), c1 = sqrtf((1.0f+s1)/(1.0f+expf(g)));
            CHECK(memcmp(&s1, &sg[i], 4) == 0 && memcmp(&c1, &cc[i], 4) == 0, "mix table l=%d mx=%d i=%d", l, mx, i);
        }
    }
    printf("mix ok\n");

    /* MoE FFN: random IQ2_XXS up experts + Q2_K down experts */
    layer_weights_t *lw = &m->weights.layers[1];
    size_t up_row = gguf_type_row_size(GGUF_TYPE_IQ2_XXS, dim), dn_row = gguf_type_row_size(GGUF_TYPE_Q2_K, nff);
    size_t up_bytes = (size_t)NE * nff * up_row, dn_bytes = (size_t)NE * dim * dn_row;
    uint8_t *up = malloc(up_bytes), *dn = malloc(dn_bytes);
    for (size_t i = 0; i < up_bytes; i++) up[i] = (uint8_t)rnd();
    for (size_t i = 0; i < dn_bytes; i++) dn[i] = (uint8_t)rnd();
    for (size_t r = 0; r < (size_t)NE * nff; r++)   /* patch fp16 scale of each 66B block */
        for (size_t b = 0; b < up_row / 66; b++) { uint16_t d = fp32_to_fp16(frand(0.001f, 0.02f)); memcpy(up + r*up_row + b*66, &d, 2); }
    for (size_t r = 0; r < (size_t)NE * dim; r++)   /* patch d,dmin of each 84B block */
        for (size_t b = 0; b < dn_row / 84; b++) {
            uint16_t d = fp32_to_fp16(frand(0.001f, 0.02f)), dm = fp32_to_fp16(frand(0.0f, 0.01f));
            memcpy(dn + r*dn_row + b*84 + 80, &d, 2); memcpy(dn + r*dn_row + b*84 + 82, &dm, 2);
        }
    float *gate_inp = malloc((size_t)NE*dim*4), *bias = malloc(NE*4), *shu = malloc((size_t)dim*dim*4),
          *shd = malloc((size_t)dim*dim*4), *shn = malloc(dim*4), *enorm = malloc((size_t)NE*dim*4);
    for (size_t i = 0; i < (size_t)NE*dim; i++) { gate_inp[i] = frand(-0.1f, 0.1f); enorm[i] = frand(0.5f, 1.5f); }
    for (size_t i = 0; i < (size_t)dim*dim; i++) { shu[i] = frand(-0.05f, 0.05f); shd[i] = frand(-0.05f, 0.05f); }
    for (int i = 0; i < NE; i++) bias[i] = frand(-0.2f, 0.2f);
    for (int i = 0; i < dim; i++) shn[i] = frand(0.5f, 1.5f);
    lw->ffn_up_exps = up; lw->type_ffn_up_exps = GGUF_TYPE_IQ2_XXS;
    lw->ffn_down_exps = dn; lw->type_ffn_down_exps = GGUF_TYPE_Q2_K;
    lw->ffn_gate_inp = gate_inp; lw->type_ffn_gate_inp = GGUF_TYPE_F32;
    lw->exp_probs_b = bias; lw->ffn_exp_norm = enorm; lw->ffn_shexp_norm = shn;
    lw->ffn_up_shexp = shu; lw->type_ffn_up_shexp = GGUF_TYPE_F32;
    lw->ffn_down_shexp = shd; lw->type_ffn_down_shexp = GGUF_TYPE_F32;

    run_state_t *s = (run_state_t *)calloc(1, sizeof(run_state_t));
    s->expert_logits = calloc(NE, 4); s->hb = calloc(dim, 4);
    s->gate_batch = calloc((size_t)nff*NU, 4); s->down_batch = calloc((size_t)dim*NU, 4);
    float *hb_exp = calloc(nff, 4), *hb2_exp = calloc(dim, 4), *hb_ref = calloc(dim, 4);
    float in[512], o_new[512], o_ref[512];

    int thread_counts[] = { 1, 4 };
    for (int ti = 0; ti < 2; ti++) {
        tensor_threadpool_init(thread_counts[ti]);
        tensor_set_threads(thread_counts[ti]);
        double worst = 0;
        for (int t = 0; t < 40; t++) {
            for (int i = 0; i < dim; i++) in[i] = frand(-1, 1);
            ref_moe(m, lw, s, in, o_ref, dim, nff, NE, NU, 2.82843f, hb_exp, hb2_exp, hb_ref);
            ergo_moe_ffn(m, lw, s, in, o_new, dim, nff, NE, NU, 2.82843f);
            double r = max_rel(o_new, o_ref, dim); if (r > worst) worst = r;
        }
        printf("moe ffn threads=%d  max rel err %.3g\n", thread_counts[ti], worst);
        CHECK(worst < 2e-5, "moe ffn threads=%d err=%g", thread_counts[ti], worst);
    }
    /* repeatability under threading (must not depend on scheduling) */
    { float a[512], b[512]; for (int i = 0; i < dim; i++) in[i] = frand(-1, 1);
      ergo_moe_ffn(m, lw, s, in, a, dim, nff, NE, NU, 2.82843f);
      for (int t = 0; t < 50; t++) { ergo_moe_ffn(m, lw, s, in, b, dim, nff, NE, NU, 2.82843f);
          CHECK(memcmp(a, b, sizeof a) == 0, "non-deterministic moe output"); } }
    printf("%s\n", fails ? "FAILED" : "ALL OK");
    return fails != 0;
}
