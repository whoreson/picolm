/* decode_tile_emu: runs the REAL tile decode kernel (backend_gpu_attn_decode_tile.cuh) on the CPU - one OS thread per CUDA
 * thread, real barriers, real shared memory - against the REAL dequant code (backend_gpu_dequant.cuh) and checks the merged
 * attention output against a double-precision reference whose K/V rows come from the existing loader kv_row_load_f16 (so a
 * block decoder that differs from the established dequant by even one fp16 ulp shows up as an error).
 *
 *     make test-attn-decode-tile-emu        (g++, no GPU)
 *
 * Covers KV types f16/q8_0/q4_0/tq3/tq4 (mixed K/V too), head_dim 64/128/256, GQA groups 1..8, ragged tails, empty splits,
 * span mode (t_lo/t_hi/split_off/n_splits_total as used by KV streaming) and sliding windows. */
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <thread>
#include <mutex>
#include <condition_variable>
#include <algorithm>
#include <immintrin.h>

/* ---- CUDA shims ---- */
#define __device__
#define __host__
#define __global__
#define __forceinline__ inline
#define __constant__ static const
#define __restrict__
#define __launch_bounds__(x)
#define BACKEND_GPU_COMMON_CUH
struct float2 { float x, y; };
struct Dim3 { unsigned x, y, z; };
static thread_local Dim3 threadIdx, blockIdx;
struct Bar { std::mutex m; std::condition_variable cv; int n, cnt = 0, gen = 0; void wait() { std::unique_lock<std::mutex> l(m); const int g = gen; if (++cnt == n) { cnt = 0; gen++; cv.notify_all(); } else cv.wait(l, [&] { return gen != g; }); } };
static Bar *g_bar; static uint8_t *g_smem;
#define __syncthreads() g_bar->wait()
static uint8_t *adt_emu_smem() { return g_smem; }
static inline uint16_t gpu_fp32_to_fp16(float f) { return (uint16_t)_cvtss_sh(f, 0); }
static inline float gpu_fp16_to_fp32(uint16_t h) { return _cvtsh_ss(h); }
static float picolm_gpu_d_attn_scale = 0.f;
using std::min; using std::max;

#include "backend_gpu_dequant.cuh"
#define PICOLM_ADT_EMU 1
#include "backend_gpu_attn_decode_tile.cuh"

static uint64_t rs = 88172645463325252ULL;
static unsigned rnd() { rs ^= rs << 13; rs ^= rs >> 7; rs ^= rs << 17; return (unsigned)(rs >> 16); }
static float frnd() { return ((int)(rnd() % 20001) - 10000) / 10000.f; }

static int bbytes(int t) { return t == 0 ? 64 : kv_block_bytes(t); }
static void fill_rows(std::vector<uint8_t> &buf, size_t nblocks, int type)
{
    const int bb = bbytes(type);
    for (size_t b = 0; b < nblocks; b++) {
        uint8_t *p = &buf[b * bb];
        if (type == 0) { for (int j = 0; j < 32; j++) { const uint16_t h = gpu_fp32_to_fp16(frnd() * 3.f); memcpy(p + 2 * j, &h, 2); } continue; }
        const uint16_t sc = gpu_fp32_to_fp16(0.004f + 0.02f * (rnd() % 1000) / 1000.f); memcpy(p, &sc, 2);   /* valid scale, random payload */
        for (int j = 2; j < bb; j++) p[j] = (uint8_t)rnd();
    }
}

template <int HD, int G>
static void launch(int n_kv, int n_splits, std::vector<float> &pm, std::vector<float> &ps, std::vector<float> &pa, const float *q,
                   const uint8_t *K, const uint8_t *V, int ord, int pos, int max_seq, size_t kps, size_t khs, size_t vps, size_t vhs,
                   int chunk, int n_swa, int kt, int t_lo, int t_hi, int total, int off, int vt)
{
    const size_t smem = adt_smem_bytes(HD, G);
    for (int by = 0; by < n_splits; by++) for (int bx = 0; bx < n_kv; bx++) {
        std::vector<uint8_t> sm(smem + 64); g_smem = sm.data(); Bar bar; bar.n = ADT_THREADS; g_bar = &bar;
        std::vector<std::thread> th;
        for (int t = 0; t < ADT_THREADS; t++)
            th.emplace_back([&, t] {
                threadIdx = {(unsigned)t, 0, 0}; blockIdx = {(unsigned)bx, (unsigned)by, 0};
                picolm_gpu_attention_decode_tile_kernel<HD, G>(pm.data(), ps.data(), pa.data(), q, (const uint16_t *)K, (const uint16_t *)V, ord, pos,
                    n_kv * G, n_kv, max_seq, kps, khs, vhs, n_splits, chunk, n_swa, kt, t_lo, t_hi, total, off, vps, vt);
            });
        for (auto &x : th) x.join();
    }
}

template <int HD, int G>
static int run_case(int kt, int vt, int n_kv, int rows, int splits, int t_lo_c, int t_hi_c, int n_swa, int extra_total_splits, int split_off_c)
{
    const int max_seq = rows + 8, ord = 1;                      /* layer_ordinal=1 exercises the layer offset */
    const size_t khs = (size_t)(HD / 32) * bbytes(kt), vhs = (size_t)(HD / 32) * bbytes(vt), kps = n_kv * khs, vps = n_kv * vhs;
    std::vector<uint8_t> K((size_t)2 * max_seq * kps), V((size_t)2 * max_seq * vps);
    fill_rows(K, K.size() / bbytes(kt), kt); fill_rows(V, V.size() / bbytes(vt), vt);
    std::vector<float> q((size_t)n_kv * G * HD); for (auto &x : q) x = frnd() * 1.5f;
    const int t_lo = t_lo_c, t_hi = t_hi_c < 0 ? rows : t_hi_c, pos = t_hi - 1;
    const int len = t_hi - t_lo, chunk = (len + splits - 1) / splits;
    const int total = splits + extra_total_splits, off = split_off_c;
    std::vector<float> pm((size_t)n_kv * total * G, -7e30f), ps((size_t)n_kv * total * G, -7.f), pa((size_t)n_kv * total * G * HD, -7.f);
    launch<HD, G>(n_kv, splits, pm, ps, pa, q.data(), K.data(), V.data(), ord, pos, max_seq, kps, khs, vps, vhs, chunk, n_swa, kt, t_lo, t_hi, total, off, vt);
    /* merge ONLY the splits this launch owns (as the real merge does over the whole partial buffer, others are neutral) */
    double worst = 0;
    for (int kh = 0; kh < n_kv; kh++) for (int g = 0; g < G; g++) {
        double gm = -1e300; for (int s = 0; s < splits; s++) gm = std::max(gm, (double)pm[((size_t)kh * total + off + s) * G + g]);
        double den = 0; std::vector<double> num(HD, 0.0);
        for (int s = 0; s < splits; s++) { const size_t i = ((size_t)kh * total + off + s) * G + g; const double w = exp((double)pm[i] - gm); den += w * ps[i]; for (int d = 0; d < HD; d++) num[d] += w * pa[i * HD + d]; }
        /* reference from the established loader */
        const int lo = n_swa > 0 ? std::max(t_lo, pos - n_swa + 1) : t_lo;
        std::vector<double> sc; std::vector<std::vector<float>> vr;
        double mx = -1e300; const float scale = 1.0f / sqrtf((float)HD);
        for (int t = lo; t < t_hi; t++) {
            std::vector<uint16_t> kd(HD), vd(HD);
            kv_row_load_f16(K.data(), (size_t)ord * max_seq * kps + (size_t)t * kps + (size_t)kh * khs, kt, HD, 0, 1, kd.data());
            kv_row_load_f16(V.data(), (size_t)ord * max_seq * vps + (size_t)t * vps + (size_t)kh * vhs, vt, HD, 0, 1, vd.data());
            double s = 0; for (int d = 0; d < HD; d++) s += (double)gpu_fp16_to_fp32(kd[d]) * q[(size_t)(kh * G + g) * HD + d];
            sc.push_back(s * scale); mx = std::max(mx, s * scale);
            std::vector<float> vf(HD); for (int d = 0; d < HD; d++) vf[d] = gpu_fp16_to_fp32(vd[d]); vr.push_back(vf);
        }
        double l = 0; std::vector<double> ref(HD, 0.0);
        for (size_t i = 0; i < sc.size(); i++) { const double w = exp(sc[i] - mx); l += w; for (int d = 0; d < HD; d++) ref[d] += w * vr[i][d]; }
        double e = 0, rmax = 0;
        for (int d = 0; d < HD; d++) { const double got = den > 0 ? num[d] / den : 0.0, want = l > 0 ? ref[d] / l : 0.0; e = std::max(e, fabs(got - want)); rmax = std::max(rmax, fabs(want)); }
        worst = std::max(worst, e / (rmax > 1e-6 ? rmax : 1.0));
    }
    const bool bad = !(worst < 5e-5);
    printf("%s HD=%-3d G=%d kv=%d/%d n_kv=%d keys=[%d,%d) splits=%-2d swa=%-3d off=%d/%d  rel err %.2e\n", bad ? "FAIL" : "ok  ", HD, G, kt, vt, n_kv, t_lo, t_hi, splits, n_swa, off, total, worst);
    return bad;
}

int main()
{
    int f = 0;
    /* production shape: hd256, 6:1 GQA, every KV type incl. mixed K/V (q8 K + q4 V is the common asymmetric choice) */
    const int T[][2] = {{0, 0}, {1, 1}, {2, 2}, {3, 3}, {4, 4}, {1, 2}, {4, 1}, {0, 3}, {2, 4}};
    for (auto &t : T) f |= run_case<256, 6>(t[0], t[1], 2, 300, 3, 0, -1, 0, 0, 0);
    /* ragged lengths: n not a multiple of the tile, single key, fewer keys than splits (empty splits -> sentinel) */
    for (int n : {1, 15, 16, 17, 33, 100}) f |= run_case<256, 6>(1, 2, 2, n, 4, 0, -1, 0, 0, 0);
    /* other head dims / GQA groups */
    f |= run_case<128, 4>(1, 1, 2, 200, 3, 0, -1, 0, 0, 0);  f |= run_case<128, 4>(4, 4, 2, 200, 3, 0, -1, 0, 0, 0);
    f |= run_case<64, 8>(2, 2, 2, 150, 2, 0, -1, 0, 0, 0);   f |= run_case<64, 8>(3, 3, 1, 150, 2, 0, -1, 0, 0, 0);
    f |= run_case<256, 1>(0, 0, 3, 90, 2, 0, -1, 0, 0, 0);   f |= run_case<128, 2>(1, 4, 2, 90, 2, 0, -1, 0, 0, 0);
    f |= run_case<128, 3>(2, 2, 2, 90, 2, 0, -1, 0, 0, 0);
    /* G=16 (Muse-Glimmer-1.5-30B: n_heads=32, n_kv_heads=2, head_dim=128, tq4/tq4): score phase strided over TK*G=256 pairs */
    f |= run_case<128, 16>(4, 4, 2, 300, 3, 0, -1, 0, 0, 0);
    f |= run_case<128, 16>(3, 3, 2, 300, 3, 0, -1, 0, 0, 0);
    f |= run_case<128, 16>(1, 2, 2, 300, 3, 0, -1, 0, 0, 0);
    f |= run_case<64, 16>(2, 2, 2, 150, 2, 0, -1, 0, 0, 0);
    f |= run_case<256, 16>(1, 2, 2, 200, 3, 0, -1, 0, 0, 0);
    f |= run_case<128, 16>(4, 4, 2, 700, 2, 512, 700, 0, 6, 4);
    f |= run_case<128, 16>(4, 4, 2, 300, 2, 0, -1, 20, 0, 0);
    /* span mode as used by KV streaming: a window of keys [t_lo,t_hi), splits landing at split_off of a wider partial buffer */
    f |= run_case<256, 6>(1, 1, 2, 600, 3, 256, 600, 0, 5, 2);
    f |= run_case<256, 6>(4, 4, 2, 700, 2, 512, 700, 0, 6, 4);
    f |= run_case<128, 4>(2, 2, 2, 400, 2, 64, 300, 0, 3, 1);
    /* sliding window */
    f |= run_case<256, 6>(1, 1, 2, 300, 3, 0, -1, 70, 0, 0);
    f |= run_case<128, 4>(3, 3, 2, 300, 2, 0, -1, 20, 0, 0);
    printf(f ? "FAILED\n" : "all ok\n");
    return f;
}
