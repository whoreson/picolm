/* cpuattn_bench: can the CPU attend over the COLD part of the KV cache instead of shipping it over PCIe?
 *
 * Idea: for a decode step, per attention layer, the GPU already has the query q (n_heads x head_dim floats, ~24 KB).
 * Today the cold KV rows of that layer (tens of MB) cross PCIe to the GPU. Instead the CPU can read the host KV mirror
 * once (DRAM speed) and return, per query head, an online-softmax PARTIAL over the cold tokens:
 *        m   = max score,   l = sum exp(score - m),   acc[head_dim] = sum exp(score - m) * v
 * i.e. n_heads * (head_dim + 2) floats (~25 KB) - exactly the (max, sum, acc) triple the GPU's split-K merge kernel
 * already consumes. The CPU partial is merged as one extra "split"; nothing else about the GPU attention changes.
 *
 * This file is the kernel + a correctness check + a throughput benchmark, so the idea can be judged on a real machine
 * before it is wired into the server:
 *     make msvc-bench-gpu            (Windows/MSVC: builds and runs everything; `make msvc-bench` = CPU part only)
 *     g++ -O3 -march=native -std=c++14 -pthread tests/cpuattn_bench.cpp -o cpuattn_bench     (Linux/MinGW)
 *     ./cpuattn_bench --check                         correctness vs a double-precision reference
 *     ./cpuattn_bench --n 40000 --threads 16          decode-step cost at 40k cold tokens (Qwen3.6-27B shape)
 *     ./cpuattn_bench --n 100000 --distinct 4 --threads 16 --gpu-base-ms 73
 *
 * Format: KV rows are picolm's Q8_0 layout, [position][kv_head][head_dim/32 blocks of {fp16 scale, int8 x32}] = 34 B per
 * block, 1088 B per (position, 4 heads x 256) row - byte-identical to the host mirror. The query stays float (no
 * quantisation of q), K/V are dequantised on the fly. */
#include <immintrin.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <thread>
#include <atomic>
#include <chrono>
#include <algorithm>
#include <string>

static const int HD = 256, NBLK = HD / 32, MAXG = 8;                 /* head_dim, Q8_0 blocks per head, max GQA group */
static const size_t BLK_BYTES = 34, HEAD_BYTES = NBLK * BLK_BYTES;   /* 272 */

struct Partial { float m, l; float acc[HD]; };                         /* one per query head */

static inline float h2f(uint16_t h)
{
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    const uint32_t s = (uint32_t)(h & 0x8000) << 16; uint32_t e = (h >> 10) & 31, m = h & 1023, u;
    if (!e) { if (!m) u = s; else { e = 1; while (!(m & 1024)) { m <<= 1; e--; } m &= 1023; u = s | ((e + 112) << 23) | (m << 13); } }
    else if (e == 31) u = s | 0x7f800000 | (m << 13); else u = s | ((e + 112) << 23) | (m << 13);
    float f; memcpy(&f, &u, 4); return f;
#endif
}
static inline uint16_t f2h(float f)
{
#if defined(__F16C__)
    return _cvtss_sh(f, 0);
#else
    uint32_t u; memcpy(&u, &f, 4); const uint32_t s = (u >> 16) & 0x8000; int e = (int)((u >> 23) & 255) - 112; uint32_t m = (u >> 13) & 1023;
    if (e <= 0) return (uint16_t)s; if (e >= 31) return (uint16_t)(s | 0x7c00); return (uint16_t)(s | (e << 10) | m);
#endif
}

#if defined(__AVX512F__) && defined(__AVX512BW__)
#define HAVE_AVX512 1
/* exp(x) for x <= 0 (softmax weights): 2^(x*log2e), degree-6 polynomial on the fraction, scalef for the integer part */
static inline __m512 exp512(__m512 x)
{
    x = _mm512_max_ps(x, _mm512_set1_ps(-87.0f));
    const __m512 fx = _mm512_mul_ps(x, _mm512_set1_ps(1.44269504089f));
    const __m512 fi = _mm512_roundscale_ps(fx, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    const __m512 f = _mm512_sub_ps(fx, fi);
    __m512 p = _mm512_set1_ps(1.5403530e-4f);                                   /* ln2^6/720 */
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.3333558e-3f));                   /* ln2^5/120 */
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(9.6181291e-3f));                   /* ln2^4/24  */
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(5.5504109e-2f));                   /* ln2^3/6   */
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(2.4022651e-1f));                   /* ln2^2/2   */
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(6.9314718e-1f));                   /* ln2       */
    p = _mm512_fmadd_ps(p, f, _mm512_set1_ps(1.0f));
    return _mm512_scalef_ps(p, fi);
}
static inline void load_q8_f32(const uint8_t *qs, __m512 &lo, __m512 &hi)
{
    lo = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)qs)));
    hi = _mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i *)(qs + 16))));
}
#endif

/* Online-softmax partial over positions [0,n) of one layer for all query heads.
 *   K, V : n rows of [kv_head][NBLK x Q8_0 block]  (row stride = nkv*HEAD_BYTES)
 *   q    : [nh][HD] float, already multiplied by NOTHING (the 1/sqrt(hd) scale is applied here)
 * Result: out[h] = {max score, sum exp, acc}. n may be 0 (m=-inf, l=0). */
template <int G>
static void attn_partial_g(const uint8_t *K, const uint8_t *V, int n, const float *q, int nh, int nkv, float scale, Partial *out)
{
    const size_t row = (size_t)nkv * HEAD_BYTES;
    for (int h = 0; h < nh; h++) { out[h].m = -INFINITY; out[h].l = 0.f; memset(out[h].acc, 0, sizeof out[h].acc); }
    const int C = 128;                                                  /* positions per chunk: K+V chunk rows stay in L2 */
    alignas(64) float sc[MAXG][C], w[MAXG][C];
    for (int t0 = 0; t0 < n; t0 += C) {
        const int cn = std::min(C, n - t0);
        /* Prefetch the NEXT chunk's rows (K and V) into L2 while this one is computed. Without it the per-kv-head slices
         * (272 B at a 1088 B stride) defeat the hardware prefetcher and every position pays a full DRAM latency. */
        if (t0 + C < n) {
            const int nn = std::min(C, n - t0 - C);
            const uint8_t *kn = K + (size_t)(t0 + C) * row, *vn = V + (size_t)(t0 + C) * row;
            for (size_t o = 0; o < (size_t)nn * row; o += 64) { _mm_prefetch((const char *)(kn + o), _MM_HINT_T1); _mm_prefetch((const char *)(vn + o), _MM_HINT_T1); }
        }
        for (int kh = 0; kh < nkv; kh++) {
            const uint8_t *kb = K + (size_t)t0 * row + (size_t)kh * HEAD_BYTES, *vb = V + (size_t)t0 * row + (size_t)kh * HEAD_BYTES;
            const float *qg = q + (size_t)kh * G * HD;
            Partial *og = out + (size_t)kh * G;
#ifdef HAVE_AVX512
            /* ---- scores: K block dequantised once, dotted with all G query heads ---- */
#ifndef SKIP_K
            for (int i = 0; i < cn; i++) {
                const uint8_t *kr = kb + (size_t)i * row;
                __m512 a0[G], a1[G];
#pragma GCC unroll 8
                for (int g = 0; g < G; g++) { a0[g] = _mm512_setzero_ps(); a1[g] = _mm512_setzero_ps(); }
#pragma GCC unroll 8
                for (int b = 0; b < NBLK; b++) {
                    uint16_t dh; memcpy(&dh, kr + b * BLK_BYTES, 2);
                    const __m512 d = _mm512_set1_ps(h2f(dh)); __m512 lo, hi; load_q8_f32(kr + b * BLK_BYTES + 2, lo, hi);
                    lo = _mm512_mul_ps(lo, d); hi = _mm512_mul_ps(hi, d);
#pragma GCC unroll 8
                    for (int g = 0; g < G; g++) {
                        a0[g] = _mm512_fmadd_ps(lo, _mm512_loadu_ps(qg + (size_t)g * HD + b * 32), a0[g]);
                        a1[g] = _mm512_fmadd_ps(hi, _mm512_loadu_ps(qg + (size_t)g * HD + b * 32 + 16), a1[g]);
                    }
                }
#pragma GCC unroll 8
                for (int g = 0; g < G; g++) sc[g][i] = _mm512_reduce_add_ps(_mm512_add_ps(a0[g], a1[g])) * scale;
            }
#else
            for (int g = 0; g < G; g++) for (int i = 0; i < cn; i++) sc[g][i] = (float)((i * 7 + g) % 13) * 0.1f;
#endif
            /* ---- online softmax over the chunk, vectorised exp ---- */
            for (int g = 0; g < G; g++) {
                float cm = -INFINITY; for (int i = 0; i < cn; i++) cm = std::max(cm, sc[g][i]);
                const float mn = std::max(og[g].m, cm), r = og[g].m == -INFINITY ? 0.f : expf(og[g].m - mn);
                og[g].l *= r; for (int d = 0; d < HD; d += 16) _mm512_storeu_ps(og[g].acc + d, _mm512_mul_ps(_mm512_loadu_ps(og[g].acc + d), _mm512_set1_ps(r)));
                const __m512 vm = _mm512_set1_ps(mn); __m512 vs = _mm512_setzero_ps(); int i = 0;
                for (; i + 16 <= cn; i += 16) { const __m512 e = exp512(_mm512_sub_ps(_mm512_loadu_ps(&sc[g][i]), vm)); _mm512_storeu_ps(&w[g][i], e); vs = _mm512_add_ps(vs, e); }
                float ls = _mm512_reduce_add_ps(vs);
                for (; i < cn; i++) { w[g][i] = expf(sc[g][i] - mn); ls += w[g][i]; }
                og[g].l += ls; og[g].m = mn;
            }
            /* ---- V: for each 32-dim block, G heads x 2 accumulators live in registers across the chunk ---- */
#ifndef SKIP_V
#pragma GCC unroll 8
            for (int b = 0; b < NBLK; b++) {
                __m512 acc0[G], acc1[G];
#pragma GCC unroll 8
                for (int g = 0; g < G; g++) { acc0[g] = _mm512_loadu_ps(og[g].acc + b * 32); acc1[g] = _mm512_loadu_ps(og[g].acc + b * 32 + 16); }
                for (int i = 0; i < cn; i++) {
                    const uint8_t *vr = vb + (size_t)i * row + b * BLK_BYTES;
                    uint16_t dh; memcpy(&dh, vr, 2); const float d = h2f(dh); __m512 lo, hi; load_q8_f32(vr + 2, lo, hi);
#pragma GCC unroll 8
                    for (int g = 0; g < G; g++) {
                        const __m512 wd = _mm512_set1_ps(w[g][i] * d);
                        acc0[g] = _mm512_fmadd_ps(lo, wd, acc0[g]); acc1[g] = _mm512_fmadd_ps(hi, wd, acc1[g]);
                    }
                }
#pragma GCC unroll 8
                for (int g = 0; g < G; g++) { _mm512_storeu_ps(og[g].acc + b * 32, acc0[g]); _mm512_storeu_ps(og[g].acc + b * 32 + 16, acc1[g]); }
            }
#endif
#else
            for (int i = 0; i < cn; i++) {
                const uint8_t *kr = kb + (size_t)i * row;
                for (int g = 0; g < G; g++) {
                    float s = 0; for (int b = 0; b < NBLK; b++) { uint16_t dh; memcpy(&dh, kr + b * BLK_BYTES, 2); const float d = h2f(dh); const int8_t *qs = (const int8_t *)(kr + b * BLK_BYTES + 2);
                        float bs = 0; for (int j = 0; j < 32; j++) bs += (float)qs[j] * qg[(size_t)g * HD + b * 32 + j]; s += bs * d; }
                    sc[g][i] = s * scale;
                }
            }
            for (int g = 0; g < G; g++) {
                float cm = -INFINITY; for (int i = 0; i < cn; i++) cm = std::max(cm, sc[g][i]);
                const float mn = std::max(og[g].m, cm), r = og[g].m == -INFINITY ? 0.f : expf(og[g].m - mn);
                og[g].l *= r; for (int d = 0; d < HD; d++) og[g].acc[d] *= r;
                float ls = 0; for (int i = 0; i < cn; i++) { w[g][i] = expf(sc[g][i] - mn); ls += w[g][i]; }
                og[g].l += ls; og[g].m = mn;
            }
            for (int i = 0; i < cn; i++) for (int b = 0; b < NBLK; b++) { const uint8_t *vr = vb + (size_t)i * row + b * BLK_BYTES; uint16_t dh; memcpy(&dh, vr, 2); const float d = h2f(dh);
                for (int g = 0; g < G; g++) for (int j = 0; j < 32; j++) og[g].acc[b * 32 + j] += w[g][i] * d * (float)(int8_t)vr[2 + j]; }
#endif
        }
    }
}

static void attn_partial(const uint8_t *K, const uint8_t *V, int n, const float *q, int nh, int nkv, float scale, Partial *out)
{
    switch (nh / nkv) {
        case 1: attn_partial_g<1>(K, V, n, q, nh, nkv, scale, out); break;
        case 2: attn_partial_g<2>(K, V, n, q, nh, nkv, scale, out); break;
        case 4: attn_partial_g<4>(K, V, n, q, nh, nkv, scale, out); break;
        case 6: attn_partial_g<6>(K, V, n, q, nh, nkv, scale, out); break;
        case 8: attn_partial_g<8>(K, V, n, q, nh, nkv, scale, out); break;
        default: fprintf(stderr, "unsupported GQA group %d\n", nh / nkv); exit(2);
    }
}

/* merge b into a (same head): the exact rule of the GPU merge kernel */
static void merge_partial(Partial &a, const Partial &b)
{
    if (b.l == 0.f && b.m == -INFINITY) return;
    if (a.l == 0.f && a.m == -INFINITY) { a = b; return; }
    const float m = std::max(a.m, b.m), ra = expf(a.m - m), rb = expf(b.m - m);
    a.l = a.l * ra + b.l * rb; for (int d = 0; d < HD; d++) a.acc[d] = a.acc[d] * ra + b.acc[d] * rb; a.m = m;
}

/* ---------------------------------------------------------------- multithreaded driver (one fork-join per layer) */
struct Spin {
    std::atomic<int> cnt{0}, gen{0}; int n;
    void wait() { const int g = gen.load(); if (cnt.fetch_add(1) + 1 == n) { cnt = 0; gen++; } else { int spins = 0; while (gen.load() == g) { if (++spins > 4000) std::this_thread::yield(); } } }
};
struct Job { const uint8_t *K, *V; int n; const float *q; int nh, nkv; float scale; std::vector<Partial> *res; Partial *final_out; };

static void run_layer_mt(int T, const Job &j, std::vector<std::vector<Partial>> &tp, Spin &sp, int tid)
{
    const int per = ((j.n + T - 1) / T + 127) / 128 * 128;
    const int a = std::min(j.n, tid * per), b = std::min(j.n, a + per);
    const size_t row = (size_t)j.nkv * HEAD_BYTES;
    attn_partial(j.K + (size_t)a * row, j.V + (size_t)a * row, b - a, j.q, j.nh, j.nkv, j.scale, tp[tid].data());
    sp.wait();
    if (tid == 0) { for (int h = 0; h < j.nh; h++) { j.final_out[h] = tp[0][h]; for (int t = 1; t < T; t++) merge_partial(j.final_out[h], tp[t][h]); } }
}

static uint64_t rng_s = 88172645463325252ULL;
static inline uint32_t rnd() { rng_s ^= rng_s << 13; rng_s ^= rng_s >> 7; rng_s ^= rng_s << 17; return (uint32_t)(rng_s >> 16); }
static void fill_q8(uint8_t *p, size_t rows, int nkv)
{
    for (size_t r = 0; r < rows; r++) for (int h = 0; h < nkv; h++) for (int b = 0; b < NBLK; b++) {
        uint8_t *blk = p + r * nkv * HEAD_BYTES + h * HEAD_BYTES + b * BLK_BYTES;
        const uint16_t d = f2h(0.004f + 0.02f * (rnd() & 1023) / 1024.f); memcpy(blk, &d, 2);
        for (int j = 0; j < 32; j++) blk[2 + j] = (uint8_t)(int8_t)((int)(rnd() % 255) - 127);
    }
}

static double now_ms() { return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now().time_since_epoch()).count(); }

static int check()
{
    const int nh = 24, nkv = 4; const float scale = 1.0f / sqrtf((float)HD); int fails = 0;
    for (int n : {1, 37, 128, 129, 1000, 4099}) {
        std::vector<uint8_t> K((size_t)n * nkv * HEAD_BYTES), V(K.size()); fill_q8(K.data(), n, nkv); fill_q8(V.data(), n, nkv);
        std::vector<float> q((size_t)nh * HD); for (auto &x : q) x = ((int)(rnd() % 2001) - 1000) / 500.f;
        for (int T : {1, 3, 7}) {
            std::vector<Partial> res(nh), ref_unused; std::vector<std::vector<Partial>> tp((size_t)T, std::vector<Partial>(nh)); Spin sp; sp.n = T;
            Job j{K.data(), V.data(), n, q.data(), nh, nkv, scale, nullptr, res.data()};
            std::vector<std::thread> th; for (int t = 1; t < T; t++) th.emplace_back([&, t] { run_layer_mt(T, j, tp, sp, t); });
            run_layer_mt(T, j, tp, sp, 0); for (auto &t : th) t.join();
            /* double reference on the dequantised rows */
            double worst = 0;
            for (int h = 0; h < nh; h++) {
                const int kh = h / (nh / nkv); std::vector<double> sc((size_t)n), acc(HD, 0.0); double m = -1e300;
                for (int t = 0; t < n; t++) { double s = 0; for (int b = 0; b < NBLK; b++) { const uint8_t *blk = K.data() + (size_t)t * nkv * HEAD_BYTES + kh * HEAD_BYTES + b * BLK_BYTES; uint16_t dh; memcpy(&dh, blk, 2);
                        for (int jx = 0; jx < 32; jx++) s += (double)h2f(dh) * (int8_t)blk[2 + jx] * q[(size_t)h * HD + b * 32 + jx]; } sc[(size_t)t] = s * scale; m = std::max(m, sc[(size_t)t]); }
                double l = 0; for (int t = 0; t < n; t++) { const double wgt = exp(sc[(size_t)t] - m); l += wgt;
                    for (int b = 0; b < NBLK; b++) { const uint8_t *blk = V.data() + (size_t)t * nkv * HEAD_BYTES + kh * HEAD_BYTES + b * BLK_BYTES; uint16_t dh; memcpy(&dh, blk, 2);
                        for (int jx = 0; jx < 32; jx++) acc[(size_t)(b * 32 + jx)] += wgt * h2f(dh) * (int8_t)blk[2 + jx]; } }
                /* compare the FINAL attention output (acc/l) and the partial's max */
                double mx = 0, ref = 0; for (int d = 0; d < HD; d++) { const double got = res[(size_t)h].acc[d] / res[(size_t)h].l, want = acc[(size_t)d] / l; mx = std::max(mx, fabs(got - want)); ref = std::max(ref, fabs(want)); }
                worst = std::max(worst, mx / (ref > 1e-9 ? ref : 1.0)); if (fabs(res[(size_t)h].m - m) > 1e-3 * (1 + fabs(m))) worst = 1;
            }
            const bool bad = !(worst < 2e-5); fails += bad;
            printf("check n=%-5d threads=%d  rel err vs double reference %.2e  %s\n", n, T, worst, bad ? "FAIL" : "ok");
        }
    }
    /* partial of an empty range must merge as identity */
    { std::vector<Partial> p(24); attn_partial(nullptr, nullptr, 0, nullptr, 24, 4, 1.f, p.data()); Partial a = p[0]; Partial b; b.m = 1.f; b.l = 2.f; for (int d = 0; d < HD; d++) b.acc[d] = (float)d; merge_partial(a, b);
      const bool ok = a.m == 1.f && a.l == 2.f && a.acc[7] == 7.f; fails += !ok; printf("check empty partial is the merge identity: %s\n", ok ? "ok" : "FAIL"); }
    printf(fails ? "FAILED\n" : "all ok\n");
    return fails;
}

int main(int argc, char **argv)
{
    int n = 40000, layers = 16, distinct = 0, T = (int)std::max(1u, std::thread::hardware_concurrency()), iters = 5, nh = 24, nkv = 4; double gpu_base = 73.0, sync_ms = 0.3, pcie = 13.3; bool do_check = false;
    for (int i = 1; i < argc; i++) {
        std::string a = argv[i];
        auto next = [&]() { return i + 1 < argc ? argv[++i] : (char *)"0"; };
        if (a == "--check") do_check = true; else if (a == "--n") n = atoi(next()); else if (a == "--layers") layers = atoi(next()); else if (a == "--distinct") distinct = atoi(next());
        else if (a == "--threads") T = atoi(next()); else if (a == "--iters") iters = atoi(next()); else if (a == "--gpu-base-ms") gpu_base = atof(next());
        else if (a == "--sync-ms") sync_ms = atof(next()); else if (a == "--pcie-gbs") pcie = atof(next()); else { fprintf(stderr, "unknown arg %s\n", a.c_str()); return 2; }
    }
#ifdef HAVE_AVX512
    printf("kernel: AVX-512 (F+BW)\n");
#else
    printf("kernel: scalar fallback (no AVX-512 at compile time; use -march=native on the target CPU)\n");
#endif
    if (do_check) return check() ? 1 : 0;
    if (distinct <= 0 || distinct > layers) distinct = layers;
    const size_t layer_bytes = (size_t)n * nkv * HEAD_BYTES;
    printf("shape: %d q heads / %d kv heads, head_dim %d, Q8_0 K+V; %d cold tokens x %d layers; %zu MiB of KV read per token%s; %d threads\n", nh, nkv, HD, n, layers,
           (size_t)2 * layer_bytes * layers >> 20, distinct < layers ? " (distinct layer buffers recycled)" : "", T);
    std::vector<std::vector<uint8_t>> K((size_t)distinct), V((size_t)distinct);
    for (int d = 0; d < distinct; d++) { K[(size_t)d].resize(layer_bytes); V[(size_t)d].resize(layer_bytes); fill_q8(K[(size_t)d].data(), n, nkv); fill_q8(V[(size_t)d].data(), n, nkv); }
    std::vector<float> q((size_t)nh * HD); for (auto &x : q) x = ((int)(rnd() % 2001) - 1000) / 500.f;
    std::vector<std::vector<Partial>> tp((size_t)T, std::vector<Partial>((size_t)nh)); std::vector<Partial> res((size_t)nh);
    Spin sp; sp.n = T; std::atomic<int> go{0}, stop{0}; Spin start; start.n = T;
    std::vector<Job> jobs((size_t)layers);
    for (int l = 0; l < layers; l++) jobs[(size_t)l] = Job{K[(size_t)(l % distinct)].data(), V[(size_t)(l % distinct)].data(), n, q.data(), nh, nkv, 1.0f / sqrtf((float)HD), nullptr, res.data()};
    std::vector<double> times; std::atomic<int> iter_ready{0};
    auto worker = [&](int tid) {
        for (int it = 0; it < iters + 1; it++) {
            start.wait();
            const double t0 = tid == 0 ? now_ms() : 0;
            for (int l = 0; l < layers; l++) { run_layer_mt(T, jobs[(size_t)l], tp, sp, tid); sp.wait(); }
            if (tid == 0 && it > 0) times.push_back(now_ms() - t0);                 /* it 0 = warm-up */
        }
    };
    std::vector<std::thread> th; for (int t = 1; t < T; t++) th.emplace_back(worker, t); worker(0); for (auto &t : th) t.join();
    std::sort(times.begin(), times.end()); const double med = times[times.size() / 2], best = times[0];
    const double mib = (double)2 * layer_bytes * layers / 1048576.0;
    printf("\nCPU cold attention per decode token: median %.1f ms, best %.1f ms   (%.1f GB/s of KV, %.0f ns per position-layer per thread)\n", med, best, mib * 1.048576 / med,
           med * 1e6 * T / ((double)n * layers));
    const double cpu_tok = 1000.0 / (gpu_base + med + layers * sync_ms);
    const double pcie_ms = mib * 1048576.0 / (pcie * 1e9) * 1e3, pcie_tok = 1000.0 / std::max(gpu_base, pcie_ms);
    printf("\nprojection (assumptions: GPU does everything else in %.0f ms/token, %.1f ms CPU<->GPU hand-off per layer):\n", gpu_base, sync_ms);
    printf("  CPU attention for the cold part : %.1f ms + %.0f ms GPU + %.1f ms hand-offs = %.0f ms/token -> %.1f tok/s\n", med, gpu_base, layers * sync_ms, gpu_base + med + layers * sync_ms, cpu_tok);
    printf("  PCIe streaming at %.1f GB/s (perfect overlap, best case): max(%.0f, %.0f) ms -> %.1f tok/s   [measured today: much worse, see KV_STREAMING.md]\n", pcie, gpu_base, pcie_ms, pcie_tok);
    return 0;
}
