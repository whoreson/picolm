/* Gemma 4 kernels: per-head Q/K norms + RoPE + KV store, attention over a
 * per-layer F16 KV cache (sliding-window layers use a ring of slots), GELU
 * gating, fused norm-residual, logit soft-capping, and the MoE router,
 * top-k and expert GEMVs. Host orchestration lives in model_gemma4.c.
 *
 * Attention prefill runs on Volta tensor cores (WMMA m16n16k16, fp16 in,
 * fp32 accumulate) with a two-pass softmax: pass 1 finds each row's max,
 * pass 2 accumulates exp(s - max) V. That costs one extra Q K^T but needs no
 * knowledge of the accumulator fragment layout. Head sizes 256 and 512. */
#include "backend_gpu_kernels.cuh"
#include <mma.h>
#include <float.h>

using namespace nvcuda;

#define G4_WARP 32

static gpu_device_ctx_t *g4_ctx(int device) {
    gpu_device_ctx_t *ctx = find_ctx(device);
    if (!ctx || !select_ctx(ctx)) return NULL;
    return ctx;
}

__device__ static inline float g4_warp_sum(float v) {
    for (int o = 16; o > 0; o >>= 1) v += __shfl_xor_sync(0xffffffffu, v, o);
    return v;
}
__device__ static inline float g4_warp_max(float v) {
    for (int o = 16; o > 0; o >>= 1) v = fmaxf(v, __shfl_xor_sync(0xffffffffu, v, o));
    return v;
}

/* block-wide sum, blockDim.x multiple of 32, <= 1024 */
__device__ static inline float g4_block_sum(float v, float *red) {
    int lane = threadIdx.x & 31, w = threadIdx.x >> 5, nw = blockDim.x >> 5;
    v = g4_warp_sum(v);
    __syncthreads();
    if (lane == 0) red[w] = v;
    __syncthreads();
    float s = 0.0f;
    for (int i = 0; i < nw; i++) s += red[i];
    return s;
}

/* ---------------------------------------------------------------- rows */

/* out[t] = x[t] * rsqrt(mean(x[t]^2) + eps) * w   (w NULL: no weight) */
__global__ void g4k_rmsnorm_rows(float *out, const float *x, const float *w, int D, float eps,
                                 int xs, int os) {
    __shared__ float red[32];
    const float *xr = x + (size_t)blockIdx.x * xs;
    float *orow = out + (size_t)blockIdx.x * os;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += xr[i] * xr[i];
    ss = g4_block_sum(ss, red);
    float sc = rsqrtf(ss / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) orow[i] = xr[i] * sc * (w ? w[i] : 1.0f);
}

/* x[t] = (x[t] + rmsnorm(a[t]) * w) * scale */
__global__ void g4k_norm_add(float *x, const float *a, const float *w, int D, float eps, float scale) {
    __shared__ float red[32];
    const float *ar = a + (size_t)blockIdx.x * D;
    float *xr = x + (size_t)blockIdx.x * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) ss += ar[i] * ar[i];
    ss = g4_block_sum(ss, red);
    float sc = rsqrtf(ss / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) xr[i] = (xr[i] + ar[i] * sc * w[i]) * scale;
}

/* a[t] = rmsnorm(a[t]) * wa + rmsnorm(b[t]) * wb   (MoE: shared MLP + experts) */
__global__ void g4k_norm2_sum(float *a, const float *b, const float *wa, const float *wb, int D, float eps) {
    __shared__ float red[32];
    float *ar = a + (size_t)blockIdx.x * D;
    const float *br = b + (size_t)blockIdx.x * D;
    float sa = 0.0f, sb = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { sa += ar[i] * ar[i]; sb += br[i] * br[i]; }
    sa = g4_block_sum(sa, red);
    sb = g4_block_sum(sb, red);
    float ca = rsqrtf(sa / D + eps), cb = rsqrtf(sb / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) ar[i] = ar[i] * ca * wa[i] + br[i] * cb * wb[i];
}

/* After attention: x += rmsnorm(ao) * w_pa; then with s = rsqrt(mean(x^2)+eps):
 * xn = x s w_ffn, and when given xr = x s w_r, xn2 = x s w_2. grid S, block 512,
 * dynamic smem D floats. */
__global__ void __launch_bounds__(512)
g4k_post_attn(float *x, const float *ao, const float *w_pa, float *xn, const float *w_ffn,
              float *xr, const float *w_r, float *xn2, const float *w_2, int D, float eps) {
    extern __shared__ float xs[];
    __shared__ float red[32];
    const size_t o = (size_t)blockIdx.x * D;
    float ss = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) { float a = ao[o + i]; ss += a * a; }
    ss = g4_block_sum(ss, red);
    float sa = rsqrtf(ss / D + eps), sx = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = x[o + i] + ao[o + i] * sa * w_pa[i];
        xs[i] = v; x[o + i] = v; sx += v * v;
    }
    sx = g4_block_sum(sx, red);
    float s = rsqrtf(sx / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = xs[i] * s;
        xn[o + i] = v * w_ffn[i];
        if (xr) xr[o + i] = v * w_r[i];
        if (xn2) xn2[o + i] = v * w_2[i];
    }
}

/* After the FFN: c = b ? rmsnorm(a) w1 + rmsnorm(b) w2 : a;
 * x = (x + rmsnorm(c) w_p) * scale; xn = rmsnorm(x) w_n (when xn). grid S, block 512,
 * dynamic smem D floats. */
__global__ void __launch_bounds__(512)
g4k_post_ffn(float *x, const float *a, const float *b, const float *w1, const float *w2, const float *w_p,
             float scale, float *xn, const float *w_n, int D, float eps) {
    extern __shared__ float cs[];
    __shared__ float red[32];
    const size_t o = (size_t)blockIdx.x * D;
    if (b) {
        float sa = 0.0f, sb = 0.0f;
        for (int i = threadIdx.x; i < D; i += blockDim.x) { float u = a[o + i], v = b[o + i]; sa += u * u; sb += v * v; }
        sa = g4_block_sum(sa, red);
        sb = g4_block_sum(sb, red);
        float ca = rsqrtf(sa / D + eps), cb = rsqrtf(sb / D + eps);
        for (int i = threadIdx.x; i < D; i += blockDim.x) cs[i] = a[o + i] * ca * w1[i] + b[o + i] * cb * w2[i];
    } else {
        for (int i = threadIdx.x; i < D; i += blockDim.x) cs[i] = a[o + i];
    }
    __syncthreads();
    float sc = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) sc += cs[i] * cs[i];
    sc = g4_block_sum(sc, red);
    float c = rsqrtf(sc / D + eps), sx = 0.0f;
    for (int i = threadIdx.x; i < D; i += blockDim.x) {
        float v = (x[o + i] + cs[i] * c * w_p[i]) * scale;
        x[o + i] = v; cs[i] = v; sx += v * v;
    }
    if (!xn) return;
    sx = g4_block_sum(sx, red);
    float s = rsqrtf(sx / D + eps);
    for (int i = threadIdx.x; i < D; i += blockDim.x) xn[o + i] = cs[i] * s * w_n[i];
}

__device__ static inline float g4_gelu(float x) {
    /* Same arithmetic as the CPU g4_gelu() in model_gemma4.c (and as llama.cpp's
     * CPU gelu, ggml_vec_gelu_f32 with GGML_GELU_FP16): fp16 round-trip of the
     * input, tanh-form gelu, fp16 round-trip of the result, with the -10/10
     * thresholds.  The two PicoLM paths must agree with each other, and the CPU
     * path is the one the q4probe oracle compares against.  (llama.cpp's own
     * CUDA op_gelu is the f32 tanh formula - its CPU and CUDA gelu differ too.) */
    if (x <= -10.0f) return 0.0f;
    if (x >=  10.0f) return x;
    const float xf = __half2float(__float2half_rn(x));
    const float c = 0.7978845608028654f;
    const float g = 0.5f * xf * (1.0f + tanhf(c * (xf + 0.044715f * xf * xf * xf)));
    return __half2float(__float2half_rn(g));
}

/* g[t][i] = gelu(g[t][i]) * u[t][i], i < F */
__global__ void g4k_gelu_mul(float *g, const float *u, int F, int gs, int us, int S) {
    size_t n = (size_t)S * F;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        int t = (int)(idx / F), i = (int)(idx % F);
        float *gp = g + (size_t)t * gs + i;
        *gp = g4_gelu(*gp) * u[(size_t)t * us + i];
    }
}

/* h[t][i] = gelu(gu[t][i]) * gu[t][F + i]  (merged gate|up rows -> packed h) */
__global__ void g4k_gelu_mul_merged(float *h, const float *gu, int F, int S) {
    size_t n = (size_t)S * F;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        int t = (int)(idx / F), i = (int)(idx % F);
        const float *r = gu + (size_t)t * 2 * F;
        h[idx] = g4_gelu(r[i]) * r[F + i];
    }
}

__global__ void g4k_softcap(float *x, int n, float cap) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = tanhf(x[i] / cap) * cap;
}

/* ---------------------------------------------------- Q/K/V prep + store */

/* grid (S, H + nkv), block 128. q: [S][H*HD] f32 (normed+roped in place, also
 * written to qh as f16), k/v: [S][nkv*HD] raw projections (v NULL: use raw k).
 * K/V (normed, K roped) go to the cache ring slot (p0+t) % slots. */
__global__ void g4k_qkv(float *q, __half *qh, const float *k, const float *v,
                        __half *kc, __half *vc, const float *qn, const float *kn,
                        const float *cos_t, const float *sin_t,
                        int p0, int H, int nkv, int HD, int n_rot, int slots, float eps,
                        int with_kv) {
    extern __shared__ float sm[];
    __shared__ float red[32];
    const int t = blockIdx.x, j = blockIdx.y, p = p0 + t;
    const int half = n_rot / 2;
    const float *cs = cos_t + (size_t)p * half, *sn = sin_t + (size_t)p * half;
    if (j < H) {
        float *qr = q + ((size_t)t * H + j) * HD;
        float ss = 0.0f;
        for (int i = threadIdx.x; i < HD; i += blockDim.x) { float a = qr[i]; sm[i] = a; ss += a * a; }
        ss = g4_block_sum(ss, red);
        float sc = rsqrtf(ss / HD + eps);
        for (int i = threadIdx.x; i < HD; i += blockDim.x) sm[i] = sm[i] * sc * qn[i];
        __syncthreads();
        __half *qo = qh + ((size_t)t * H + j) * HD;
        for (int i = threadIdx.x; i < HD; i += blockDim.x) {
            float o;
            if (i < half)        o = sm[i] * cs[i] - sm[i + half] * sn[i];
            else if (i < n_rot)  o = sm[i - half] * sn[i - half] + sm[i] * cs[i - half];
            else                 o = sm[i];
            qr[i] = o; qo[i] = __float2half_rn(o);
        }
        return;
    }
    const int h = j - H;
    if (!with_kv) return;   /* KV-sharing layers: only Q is projected here */
    const float *kr = k + ((size_t)t * nkv + h) * HD;
    const float *vr = v ? v + ((size_t)t * nkv + h) * HD : kr;
    size_t row = (size_t)((p % slots) * nkv + h) * HD;
    /* V: rmsnorm without weight */
    float sv = 0.0f, sk = 0.0f;
    for (int i = threadIdx.x; i < HD; i += blockDim.x) { float a = vr[i], b = kr[i]; sv += a * a; sk += b * b; sm[i] = b; }
    sv = g4_block_sum(sv, red);
    sk = g4_block_sum(sk, red);
    float cv = rsqrtf(sv / HD + eps), ck = rsqrtf(sk / HD + eps);
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        vc[row + i] = __float2half_rn(vr[i] * cv);
        sm[i] = sm[i] * ck * kn[i];
    }
    __syncthreads();
    for (int i = threadIdx.x; i < HD; i += blockDim.x) {
        float o;
        if (i < half)        o = sm[i] * cs[i] - sm[i + half] * sn[i];
        else if (i < n_rot)  o = sm[i - half] * sn[i - half] + sm[i] * cs[i - half];
        else                 o = sm[i];
        kc[row + i] = __float2half_rn(o);
    }
}

/* ---------------------------------------------------- attention: prefill */

#define G4A_BM 32
#define G4A_BN 32

template <int HD>
struct g4a_layout {
    static const int LDQ = HD + 8;           /* halfs, keeps rows 16-byte aligned, breaks bank aliasing */
    static const int LDP = G4A_BN + 8;
    static const size_t q_off  = 0;
    static const size_t kv_off = q_off + (size_t)G4A_BM * LDQ * 2;
    static const size_t s_off  = kv_off + (size_t)G4A_BN * LDQ * 2;
    static const size_t p_off  = s_off + (size_t)2 * G4A_BM * G4A_BN * 4;
    static const size_t m_off  = p_off + (size_t)G4A_BM * LDP * 2;
    static const size_t total  = m_off + (size_t)2 * G4A_BM * 4;
};

/* Copy a tile of 32 key rows (positions j0..j0+31, ring slots) of kv head kvh into smem. */
template <int HD>
__device__ static inline void g4a_load_kv(__half *dst, const __half *src, int j0, int jmax, int nkv, int kvh, int slots) {
    const int LDQ = g4a_layout<HD>::LDQ;
    const int chunks = HD / 8;               /* uint4 = 8 halfs */
    for (int c = threadIdx.x; c < G4A_BN * chunks; c += blockDim.x) {
        int r = c / chunks, cc = c % chunks;
        int j = j0 + r;
        uint4 val = make_uint4(0, 0, 0, 0);
        if (j >= 0 && j <= jmax) {
            const __half *s = src + ((size_t)(j % slots) * nkv + kvh) * HD + cc * 8;
            val = *(const uint4 *)s;
        }
        *(uint4 *)(dst + (size_t)r * LDQ + cc * 8) = val;
    }
}

/* S tile = Q K^T over HD, written to Sp (2 partial halves of the k-dim summed). 8 warps. */
template <int HD>
__device__ static inline void g4a_qk(const __half *Qs, const __half *Ks, float *Sp) {
    const int LDQ = g4a_layout<HD>::LDQ;
    const int w = threadIdx.x >> 5;
    const int f = w & 3, kh = w >> 2;        /* fragment (rb,cb) and k half */
    const int rb = f >> 1, cb = f & 1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
    for (int k = kh * (HD / 2); k < (kh + 1) * (HD / 2); k += 16) {
        wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a;
        wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::col_major> b;
        wmma::load_matrix_sync(a, Qs + (size_t)rb * 16 * LDQ + k, LDQ);
        wmma::load_matrix_sync(b, Ks + (size_t)cb * 16 * LDQ + k, LDQ);
        wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(Sp + (size_t)kh * G4A_BM * G4A_BN + rb * 16 * G4A_BN + cb * 16, acc, G4A_BN, wmma::mem_row_major);
}

/* grid (ceil(S/32), H), block 256. out [S][H*HD] f32 (rows padded to a multiple of 32). */
template <int HD>
__global__ void __launch_bounds__(256, 1)
g4k_attn_prefill(float *out, const __half *qh, const __half *kc, const __half *vc,
                 int S, int p0, int H, int nkv, int slots, int n_swa) {
    typedef g4a_layout<HD> L;
    extern __shared__ __align__(16) unsigned char smem[];
    __half *Qs = (__half *)(smem + L::q_off);
    __half *KVs = (__half *)(smem + L::kv_off);
    float *Sp = (float *)(smem + L::s_off);
    __half *Ps = (__half *)(smem + L::p_off);
    float *rm = (float *)(smem + L::m_off), *rl = rm + G4A_BM;
    const int h = blockIdx.y, kvh = h / (H / nkv);
    const int t0 = blockIdx.x * G4A_BM;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int nrows = min(G4A_BM, S - t0);
    /* load Q */
    {
        const int chunks = HD / 8;
        for (int c = threadIdx.x; c < G4A_BM * chunks; c += blockDim.x) {
            int r = c / chunks, cc = c % chunks;
            uint4 val = make_uint4(0, 0, 0, 0);
            if (r < nrows) val = *(const uint4 *)(qh + ((size_t)(t0 + r) * H + h) * HD + cc * 8);
            *(uint4 *)(Qs + (size_t)r * L::LDQ + cc * 8) = val;
        }
    }
    if (threadIdx.x < G4A_BM) { rm[threadIdx.x] = -FLT_MAX; rl[threadIdx.x] = 0.0f; }
    const int pmin = p0 + t0, pmax = p0 + t0 + nrows - 1;
    int jlo = (n_swa > 0) ? max(0, pmin - n_swa + 1) : 0;
    jlo &= ~(G4A_BN - 1);
    __syncthreads();

    /* pass 1: row maxima */
    for (int j0 = jlo; j0 <= pmax; j0 += G4A_BN) {
        g4a_load_kv<HD>(KVs, kc, j0, pmax, nkv, kvh, slots);
        __syncthreads();
        g4a_qk<HD>(Qs, KVs, Sp);
        __syncthreads();
        for (int rr = 0; rr < 4; rr++) {
            int r = w * 4 + rr;
            int p = p0 + t0 + r, j = j0 + lane;
            float s = Sp[r * G4A_BN + lane] + Sp[G4A_BM * G4A_BN + r * G4A_BN + lane];
            bool ok = r < nrows && j <= p && (n_swa <= 0 || j > p - n_swa);
            float mx = g4_warp_max(ok ? s : -FLT_MAX);
            if (lane == 0) rm[r] = fmaxf(rm[r], mx);
        }
        __syncthreads();
    }

    /* pass 2: P = exp(S - max), O += P V */
    const int NCB = HD / 8 / 16;             /* column blocks per warp */
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> o[2][NCB];
    for (int a = 0; a < 2; a++) for (int b = 0; b < NCB; b++) wmma::fill_fragment(o[a][b], 0.0f);
    for (int j0 = jlo; j0 <= pmax; j0 += G4A_BN) {
        g4a_load_kv<HD>(KVs, kc, j0, pmax, nkv, kvh, slots);
        __syncthreads();
        g4a_qk<HD>(Qs, KVs, Sp);
        __syncthreads();
        for (int rr = 0; rr < 4; rr++) {
            int r = w * 4 + rr;
            int p = p0 + t0 + r, j = j0 + lane;
            float s = Sp[r * G4A_BN + lane] + Sp[G4A_BM * G4A_BN + r * G4A_BN + lane];
            bool ok = r < nrows && j <= p && (n_swa <= 0 || j > p - n_swa);
            float e = ok ? __expf(s - rm[r]) : 0.0f;
            float sum = g4_warp_sum(e);
            if (lane == 0) rl[r] += sum;
            Ps[r * L::LDP + lane] = __float2half_rn(e);
        }
        __syncthreads();                     /* Ps done, K tile no longer needed */
        g4a_load_kv<HD>(KVs, vc, j0, pmax, nkv, kvh, slots);
        __syncthreads();
        for (int kk = 0; kk < G4A_BN; kk += 16) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, __half, wmma::row_major> a0, a1;
            wmma::load_matrix_sync(a0, Ps + kk, L::LDP);
            wmma::load_matrix_sync(a1, Ps + 16 * L::LDP + kk, L::LDP);
            for (int b = 0; b < NCB; b++) {
                wmma::fragment<wmma::matrix_b, 16, 16, 16, __half, wmma::row_major> vb;
                int n0 = w * (HD / 8) + b * 16;
                wmma::load_matrix_sync(vb, KVs + (size_t)kk * L::LDQ + n0, L::LDQ);
                wmma::mma_sync(o[0][b], a0, vb, o[0][b]);
                wmma::mma_sync(o[1][b], a1, vb, o[1][b]);
            }
        }
        __syncthreads();
    }
    /* store un-normalised O, then divide each row by its sum */
    const size_t ld = (size_t)H * HD;
    for (int a = 0; a < 2; a++)
        for (int b = 0; b < NCB; b++) {
            int n0 = w * (HD / 8) + b * 16;
            wmma::store_matrix_sync(out + (size_t)(t0 + a * 16) * ld + (size_t)h * HD + n0, o[a][b], (unsigned)ld,
                                    wmma::mem_row_major);
        }
    __syncthreads();
    for (int c = threadIdx.x; c < nrows * HD; c += blockDim.x) {
        int r = c / HD, d = c % HD;
        float *po = out + (size_t)(t0 + r) * ld + (size_t)h * HD + d;
        *po = *po / rl[r];
    }
}

/* ---------------------------------------------------- attention: decode */

/* grid (nkv, nsplit), block 128 (4 warps). One query per head; the G heads
 * sharing a KV head are done together so each K/V row is read once. Writes
 * per-split partials (max, sum, unnormalised acc). */
template <int HD, int G>
__global__ void __launch_bounds__(128)
g4k_attn_decode(float *pm, float *pl, float *pacc, const float *q, const __half *kc, const __half *vc,
                int pos, int nkv, int slots, int n_swa, int nsplit) {
    const int E = HD / 32;
    __shared__ float qs[G * HD];
    __shared__ float mm[G], ll[G];
    __shared__ float accs[G * HD];
    const int kvh = blockIdx.x, sp = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int H = nkv * G;
    for (int i = threadIdx.x; i < G * HD; i += blockDim.x) qs[i] = q[(size_t)kvh * G * HD + i];
    __syncthreads();
    int lo = (n_swa > 0) ? max(0, pos - n_swa + 1) : 0;
    int n = pos - lo + 1;
    int per = (n + nsplit - 1) / nsplit;
    int ka = lo + sp * per, kb = min(pos + 1, ka + per);
    float m[G], l[G], acc[G][E];
    for (int g = 0; g < G; g++) { m[g] = -FLT_MAX; l[g] = 0.0f; for (int e = 0; e < E; e++) acc[g][e] = 0.0f; }
    for (int j = ka + w; j < kb; j += 4) {
        const size_t row = ((size_t)(j % slots) * nkv + kvh) * HD + lane * E;
        float kf[E], vf[E];
        for (int c = 0; c < E; c += 8) {
            uint4 kk = *(const uint4 *)(kc + row + c), vv = *(const uint4 *)(vc + row + c);
            const __half *kh = (const __half *)&kk, *vh = (const __half *)&vv;
            for (int e = 0; e < 8; e++) { kf[c + e] = __half2float(kh[e]); vf[c + e] = __half2float(vh[e]); }
        }
        for (int g = 0; g < G; g++) {
            float d = 0.0f;
            const float *qq = qs + g * HD + lane * E;
            for (int e = 0; e < E; e++) d += qq[e] * kf[e];
            d = g4_warp_sum(d);
            if (d > m[g]) {
                float c = __expf(m[g] - d);
                l[g] = l[g] * c + 1.0f;
                for (int e = 0; e < E; e++) acc[g][e] = acc[g][e] * c + vf[e];
                m[g] = d;
            } else {
                float p = __expf(d - m[g]);
                l[g] += p;
                for (int e = 0; e < E; e++) acc[g][e] += p * vf[e];
            }
        }
    }
    /* merge the 4 warps */
    for (int ww = 0; ww < 4; ww++) {
        if (w == ww) {
            for (int g = 0; g < G; g++) {
                if (ww == 0) {
                    if (lane == 0) { mm[g] = m[g]; ll[g] = l[g]; }
                    for (int e = 0; e < E; e++) accs[g * HD + lane * E + e] = acc[g][e];
                } else {
                    float M = fmaxf(mm[g], m[g]);
                    float ca = (mm[g] == -FLT_MAX) ? 0.0f : __expf(mm[g] - M);
                    float cb = (m[g] == -FLT_MAX) ? 0.0f : __expf(m[g] - M);
                    for (int e = 0; e < E; e++) {
                        float *pa = &accs[g * HD + lane * E + e];
                        *pa = *pa * ca + acc[g][e] * cb;
                    }
                    __syncwarp();
                    if (lane == 0) { ll[g] = ll[g] * ca + l[g] * cb; mm[g] = M; }
                }
            }
        }
        __syncthreads();
    }
    for (int g = 0; g < G; g++) {
        int hh = kvh * G + g;
        size_t pi = (size_t)hh * nsplit + sp;
        if (threadIdx.x == 0) { pm[pi] = mm[g]; pl[pi] = ll[g]; }
        for (int d = threadIdx.x; d < HD; d += blockDim.x) pacc[pi * HD + d] = accs[g * HD + d];
    }
    (void)H;
}

/* Decode attention, version 2: grid (nkv, nsplit), block 128. A split holds
 * at most G4D_C keys. Phase 1: scores of all G heads (warp per key), phase 2:
 * per-head max / exp / sum over the split, phase 3: P V with a thread per
 * HD/128 dims (coalesced V rows). Writes the same partials as v1. */
#define G4D_C 256
#define G4D_NT 256
template <int HD, int G>
__global__ void __launch_bounds__(G4D_NT)
g4k_attn_decode2(float *pm, float *pl, float *pacc, const float *q, const __half *kc, const __half *vc,
                 int pos, int nkv, int slots, int n_swa, int nsplit) {
    const int E = HD / 32, DT = HD / G4D_NT, NW = G4D_NT / 32;
    __shared__ float qs[G * HD];
    __shared__ float ps[G][G4D_C];
    __shared__ float mg[G], lg[G];
    const int kvh = blockIdx.x, sp = blockIdx.y;
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < G * HD; i += blockDim.x) qs[i] = q[(size_t)kvh * G * HD + i];
    int lo = (n_swa > 0) ? max(0, pos - n_swa + 1) : 0;
    int n = pos - lo + 1;
    int per = (n + nsplit - 1) / nsplit;
    int ka = lo + sp * per, kb = min(pos + 1, ka + per);
    int cnt = kb - ka; if (cnt < 0) cnt = 0;
    __syncthreads();
    /* phase 1: lane l takes dims l + 64 i, l + 32 + 64 i as half2 pairs (2l, 2l+1)
     * -> conflict-free q reads, 128-byte K transactions */
    const int kbase = ka % slots;
    for (int jj = w; jj < cnt; jj += NW) {
        int sl = kbase + jj; if (sl >= slots) sl -= slots;
        const __half2 *kr = (const __half2 *)(kc + ((size_t)sl * nkv + kvh) * HD);
        float2 kf[E / 2];
        for (int i = 0; i < E / 2; i++) kf[i] = __half22float2(kr[lane + 32 * i]);
        for (int g = 0; g < G; g++) {
            const float2 *qq = (const float2 *)(qs + g * HD);
            float d = 0.0f;
            for (int i = 0; i < E / 2; i++) { float2 a = qq[lane + 32 * i]; d += a.x * kf[i].x + a.y * kf[i].y; }
            d = g4_warp_sum(d);
            if (lane == 0) ps[g][jj] = d;
        }
    }
    __syncthreads();
    /* phase 2: warp w handles heads g = w, w+NW, ... */
    for (int g = w; g < G; g += NW) {
        float mx = -FLT_MAX;
        for (int j = lane; j < cnt; j += 32) mx = fmaxf(mx, ps[g][j]);
        mx = g4_warp_max(mx);
        float sum = 0.0f;
        for (int j = lane; j < cnt; j += 32) { float e = __expf(ps[g][j] - mx); ps[g][j] = e; sum += e; }
        sum = g4_warp_sum(sum);
        if (lane == 0) { mg[g] = cnt ? mx : -FLT_MAX; lg[g] = sum; }
    }
    __syncthreads();
    /* phase 3 */
    float acc[G][DT];
    for (int g = 0; g < G; g++) for (int e = 0; e < DT; e++) acc[g][e] = 0.0f;
    const int d0 = threadIdx.x * DT;
#pragma unroll 4
    for (int j = 0; j < cnt; j++) {
        int sl = kbase + j; if (sl >= slots) sl -= slots;
        const __half *vr = vc + ((size_t)sl * nkv + kvh) * HD + d0;
        float vf[DT];
        if (DT == 2) {
            float2 v2 = __half22float2(*(const __half2 *)vr);
            vf[0] = v2.x; vf[DT - 1] = v2.y;
        } else {
            for (int e = 0; e < DT; e++) vf[e] = __half2float(vr[e]);
        }
        for (int g = 0; g < G; g++) {
            float p = ps[g][j];
            for (int e = 0; e < DT; e++) acc[g][e] += p * vf[e];
        }
    }
    for (int g = 0; g < G; g++) {
        size_t pi = (size_t)(kvh * G + g) * nsplit + sp;
        if (threadIdx.x == 0) { pm[pi] = mg[g]; pl[pi] = lg[g]; }
        for (int e = 0; e < DT; e++) pacc[pi * HD + d0 + e] = acc[g][e];
    }
    (void)E;
}

/* grid (H, HD/64), block 64: combine the split partials of one head. */
__global__ void g4k_attn_combine(float *out, const float *pm, const float *pl, const float *pacc, int HD, int nsplit) {
    const int h = blockIdx.x, d = blockIdx.y * 64 + threadIdx.x;
    const float *m = pm + (size_t)h * nsplit, *lv = pl + (size_t)h * nsplit;
    float M = -FLT_MAX;
    for (int s = 0; s < nsplit; s++) M = fmaxf(M, m[s]);
    float L = 0.0f, o = 0.0f;
    for (int s = 0; s < nsplit; s++) {
        if (m[s] == -FLT_MAX) continue;
        float c = __expf(m[s] - M);
        L += c * lv[s];
        o += c * pacc[((size_t)h * nsplit + s) * HD + d];
    }
    out[(size_t)h * HD + d] = o / L;
}

/* ---------------------------------------------------------------- MoE */

/* logits[t][e] = Wr[e] . xr[t]  (Wr F32 [E][D]); grid (ceil(E/8), S), block 256 */
__global__ void g4k_router(float *logits, const float *xr, const float *Wr, int D, int E) {
    extern __shared__ float xs[];
    const int t = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    for (int i = threadIdx.x; i < D; i += blockDim.x) xs[i] = xr[(size_t)t * D + i];
    __syncthreads();
    { int e = blockIdx.x * 8 + w; if (e < E) {
        const float *wr = Wr + (size_t)e * D;
        float s = 0.0f;
        for (int i = lane; i < D; i += 32) s += wr[i] * xs[i];
        s = g4_warp_sum(s);
        if (lane == 0) logits[(size_t)t * E + e] = s;
    } }
}

/* softmax over E, top-K, renormalise, times the per-expert scale. grid S, block 32. */
__global__ void g4k_topk(int *ids, float *wts, const float *logits, const float *escale, int E, int K) {
    const int t = blockIdx.x, lane = threadIdx.x;
    const float *lg = logits + (size_t)t * E;
    float mx = -FLT_MAX;
    for (int e = lane; e < E; e += 32) mx = fmaxf(mx, lg[e]);
    mx = g4_warp_max(mx);
    float s = 0.0f;
    for (int e = lane; e < E; e += 32) s += __expf(lg[e] - mx);
    s = g4_warp_sum(s);
    __shared__ int chosen[64];
    __shared__ float cw[64];
    float tot = 0.0f;
    for (int k = 0; k < K; k++) {
        float bv = -FLT_MAX; int bi = 0x7fffffff;
        for (int e = lane; e < E; e += 32) {
            bool used = false;
            for (int j = 0; j < k; j++) if (chosen[j] == e) used = true;
            float v = lg[e];
            if (!used && (v > bv || (v == bv && e < bi))) { bv = v; bi = e; }
        }
        for (int o = 16; o > 0; o >>= 1) {
            float ov = __shfl_xor_sync(0xffffffffu, bv, o);
            int oi = __shfl_xor_sync(0xffffffffu, bi, o);
            if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
        }
        if (lane == 0) { chosen[k] = bi; cw[k] = __expf(bv - mx) / s; }
        __syncwarp();
        tot += cw[k];
    }
    if (tot < 6.103515625e-5f) tot = 6.103515625e-5f;
    if (lane < K) {
        int e = chosen[lane];
        ids[(size_t)t * K + lane] = e;
        wts[(size_t)t * K + lane] = cw[lane] / tot * (escale ? escale[e] : 1.0f);
    }
}

/* dot of one Q8_0 row (n values) with f32 x, one warp */
__device__ static inline float g4_dot_q8_0(const uint8_t *row, const float *x, int n, int lane) {
    float s = 0.0f;
    const int nb = n / 32;
    for (int b = lane; b < nb; b += 32) {
        const uint8_t *blk = row + (size_t)b * 34;
        float d = __half2float(*(const __half *)blk);
        const int8_t *qs = (const int8_t *)(blk + 2);
        const float *xx = x + b * 32;
        float a = 0.0f;
        for (int i = 0; i < 32; i++) a += (float)qs[i] * xx[i];
        s += d * a;
    }
    return g4_warp_sum(s);
}

/* decode: gu[k][r] = Wgu[ids[k]][r] . x for r < R; grid (ceil(R/8), K), block 256 */
__global__ void g4k_moe_gemv_gu(float *gu, const float *x, const uint8_t *W, size_t row_bytes, int D, int R,
                                const int *ids) {
    extern __shared__ float xs[];
    for (int i = threadIdx.x; i < D; i += blockDim.x) xs[i] = x[i];
    __syncthreads();
    const int k = blockIdx.y, w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + w;
    if (r >= R) return;
    const uint8_t *row = W + ((size_t)ids[k] * R + r) * row_bytes;
    float s = g4_dot_q8_0(row, xs, D, lane);
    if (lane == 0) gu[(size_t)k * R + r] = s;
}

/* decode: y[r] = sum_k wts[k] * Wd[ids[k]][r] . h[k]; grid ceil(D/8), block 256 */
__global__ void g4k_moe_gemv_down(float *y, const float *h, const uint8_t *W, size_t row_bytes, int F, int D,
                                  const int *ids, const float *wts, int K) {
    const int w = threadIdx.x >> 5, lane = threadIdx.x & 31;
    const int r = blockIdx.x * 8 + w;
    if (r >= D) return;
    float acc = 0.0f;
    for (int k = 0; k < K; k++) {
        const uint8_t *row = W + ((size_t)ids[k] * D + r) * row_bytes;
        acc += wts[k] * g4_dot_q8_0(row, h + (size_t)k * F, F, lane);
    }
    if (lane == 0) y[r] = acc;
}

/* prefill: xg[i] = x[src[i]] */
__global__ void g4k_gather(float *xg, const float *x, const int *src, int D) {
    const int i = blockIdx.x;
    const float *s = x + (size_t)src[i] * D;
    float *d = xg + (size_t)i * D;
    for (int c = threadIdx.x; c < D; c += blockDim.x) d[c] = s[c];
}

/* prefill: y[t] = sum_k wts[t][k] * dn[pidx[t][k]] */
__global__ void g4k_moe_combine(float *y, const float *dn, const int *pidx, const float *wts, int K, int D) {
    const int t = blockIdx.x;
    for (int c = threadIdx.x; c < D; c += blockDim.x) {
        float a = 0.0f;
        for (int k = 0; k < K; k++) a += wts[(size_t)t * K + k] * dn[(size_t)pidx[(size_t)t * K + k] * D + c];
        y[(size_t)t * D + c] = a;
    }
}

/* ------------------------------------- attention prefill as two GEMMs
 *
 * S = Q K^T (f32), P = masked softmax(S) (f16, normalised), O = P V, per
 * query head. The GEMM is picolm's Volta fp16 tile (128 x 128, 8 warps,
 * mma.m8n8k4, K steps of 32 double-buffered through registers), extended
 * with strides, a batch index (blockIdx.z = head) and a transposed-W loader
 * for V, which is stored [key][dim]. Keys are cache slots: for the sliding-
 * window ring a slot's position is recovered from the newest position. */
#define G4G_BM 128
#define G4G_BN 128
#define G4G_BK 32
#define G4G_LD (G4G_BK + 4)

__device__ static inline void g4_mma(float *c, uint2 a, uint2 b) {
    asm volatile("mma.sync.aligned.m8n8k4.row.col.f32.f16.f16.f32 "
        "{%0,%1,%2,%3,%4,%5,%6,%7}, {%8,%9}, {%10,%11}, {%0,%1,%2,%3,%4,%5,%6,%7};"
        : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3]), "+f"(c[4]), "+f"(c[5]), "+f"(c[6]), "+f"(c[7])
        : "r"(a.x), "r"(a.y), "r"(b.x), "r"(b.y));
}

/* y[s][o] = sum_i X[s][i] W(o, i); W(o,i) = W[o*ldw + i] (WT: W[i*ldw + o]).
 * Per z: W += ((z0+z)/gqa)*w_zs, X += z*x_zs, y += z*y_zs. I % 32 == 0. */
template <bool WT>
__global__ void __launch_bounds__(256)
g4k_gemm(float *y, const __half *W, const __half *X, int S, int I, int O, int ldw, int ldx, int ys,
         size_t w_zs, size_t x_zs, size_t y_zs, int gqa, int z0) {
    __shared__ __align__(16) __half As[2][G4G_BM][G4G_LD];
    __shared__ __align__(16) __half Bs[2][G4G_BN][G4G_LD];
    const int z = blockIdx.z;
    W += (size_t)((z0 + z) / gqa) * w_zs; X += (size_t)z * x_zs; y += (size_t)z * y_zs;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const int wm = warp & 1, wn = warp >> 1;
    const int o0 = blockIdx.x * G4G_BM, s0 = blockIdx.y * G4G_BN;
    const int lr = tid >> 2, lc = (tid & 3) * 8;
    const int ti = tid >> 3, to = (tid & 7) * 16;      /* WT loader: key row ti, 16 dims at to */
    const int qp = (lane >> 2) & 3;
    const int r = (lane & 3) + 4 * (lane >> 4);
    const int arow = 8 * (qp & 1) + r;
    int drow[2], dcol[4];
    for (int u = 0; u < 2; u++) drow[u] = 8 * (qp & 1) + (lane & 1) + 2 * u + 4 * (lane >> 4);
    for (int u = 0; u < 4; u++) dcol[u] = 8 * (qp >> 1) + (u & 1) + 2 * ((lane >> 1) & 1) + 4 * (u >> 1);
    uint4 ra[2], rb[2];
    const uint4 z4 = make_uint4(0, 0, 0, 0);
#define G4G_GLOAD(k0) do { \
        if (WT) { for (int h_ = 0; h_ < 2; h_++) { const int oo_ = o0 + to + 8 * h_; \
            ra[h_] = oo_ < O ? *(const uint4 *)(W + (size_t)((k0) + ti) * ldw + oo_) : z4; } } \
        else { for (int h_ = 0; h_ < 2; h_++) { const int rr_ = lr + 64 * h_; \
            ra[h_] = o0 + rr_ < O ? *(const uint4 *)(W + (size_t)(o0 + rr_) * ldw + (k0) + lc) : z4; } } \
        for (int h_ = 0; h_ < 2; h_++) { const int rr_ = lr + 64 * h_; \
            rb[h_] = s0 + rr_ < S ? *(const uint4 *)(X + (size_t)(s0 + rr_) * ldx + (k0) + lc) : z4; } } while (0)
#define G4G_SSTORE(bf) do { \
        if (WT) { for (int h_ = 0; h_ < 2; h_++) { const __half *v_ = (const __half *)&ra[h_]; \
            for (int e_ = 0; e_ < 8; e_++) As[bf][to + 8 * h_ + e_][ti] = v_[e_]; } } \
        else { for (int h_ = 0; h_ < 2; h_++) { const int rr_ = lr + 64 * h_; \
            *(uint2 *)&As[bf][rr_][lc] = make_uint2(ra[h_].x, ra[h_].y); *(uint2 *)&As[bf][rr_][lc + 4] = make_uint2(ra[h_].z, ra[h_].w); } } \
        for (int h_ = 0; h_ < 2; h_++) { const int rr_ = lr + 64 * h_; \
            *(uint2 *)&Bs[bf][rr_][lc] = make_uint2(rb[h_].x, rb[h_].y); *(uint2 *)&Bs[bf][rr_][lc + 4] = make_uint2(rb[h_].z, rb[h_].w); } } while (0)
    float acc[4][2][8];
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int n = 0; n < 2; n++)
#pragma unroll
            for (int j = 0; j < 8; j++) acc[i][n][j] = 0.0f;
    const int nk = I / G4G_BK;
    G4G_GLOAD(0);
    G4G_SSTORE(0);
    __syncthreads();
    for (int kt = 0; kt < nk; kt++) {
        const int bf = kt & 1;
        if (kt + 1 < nk) G4G_GLOAD((kt + 1) * G4G_BK);
#pragma unroll
        for (int k = 0; k < G4G_BK; k += 4) {
            uint2 a[4], b[2];
#pragma unroll
            for (int i = 0; i < 4; i++) a[i] = *(const uint2 *)&As[bf][wm * 64 + 16 * i + arow][k];
#pragma unroll
            for (int n = 0; n < 2; n++) b[n] = *(const uint2 *)&Bs[bf][wn * 32 + 16 * n + 8 * (qp >> 1) + r][k];
#pragma unroll
            for (int i = 0; i < 4; i++)
#pragma unroll
                for (int n = 0; n < 2; n++) g4_mma(acc[i][n], a[i], b[n]);
        }
        if (kt + 1 < nk) G4G_SSTORE(bf ^ 1);
        __syncthreads();
    }
#undef G4G_GLOAD
#undef G4G_SSTORE
#pragma unroll
    for (int i = 0; i < 4; i++)
#pragma unroll
        for (int n = 0; n < 2; n++)
#pragma unroll
            for (int j = 0; j < 8; j++) {
                const int o = o0 + wm * 64 + 16 * i + drow[(j >> 1) & 1];
                const int s = s0 + wn * 32 + 16 * n + dcol[(j & 1) | ((j >> 2) << 1)];
                if (o < O && s < S) y[(size_t)s * ys + o] = acc[i][n][j];
            }
}

/* P[z][t][j] = softmax over valid keys of S[z][t][j] (f16, normalised; masked 0).
 * grid (Sc, hg), block 256 */
__global__ void g4k_attn_softmax(__half *P, const float *Sb, int Sc, int ncols, int p0, int slots, int n_swa) {
    __shared__ float red[32];
    const int t = blockIdx.x, z = blockIdx.y;
    const float *row = Sb + ((size_t)z * Sc + t) * ncols;
    __half *prow = P + ((size_t)z * Sc + t) * ncols;
    const int last = p0 + Sc - 1, p = p0 + t;
    float mx = -FLT_MAX;
    for (int j = threadIdx.x; j < ncols; j += blockDim.x) {
        int dj = (last - j) % slots; if (dj < 0) dj += slots;
        int pj = last - dj;
        bool ok = pj >= 0 && pj <= p && (n_swa <= 0 || pj > p - n_swa);
        if (ok) mx = fmaxf(mx, row[j]);
    }
    mx = g4_warp_max(mx);
    __syncthreads();
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = mx;
    __syncthreads();
    mx = red[0];
    for (int i = 1; i < (int)(blockDim.x >> 5); i++) mx = fmaxf(mx, red[i]);
    float sum = 0.0f;
    for (int j = threadIdx.x; j < ncols; j += blockDim.x) {
        int dj = (last - j) % slots; if (dj < 0) dj += slots;
        int pj = last - dj;
        bool ok = pj >= 0 && pj <= p && (n_swa <= 0 || pj > p - n_swa);
        if (ok) sum += __expf(row[j] - mx);
    }
    __syncthreads();
    sum = g4_block_sum(sum, red);
    const float inv = 1.0f / sum;
    for (int j = threadIdx.x; j < ncols; j += blockDim.x) {
        int dj = (last - j) % slots; if (dj < 0) dj += slots;
        int pj = last - dj;
        bool ok = pj >= 0 && pj <= p && (n_swa <= 0 || pj > p - n_swa);
        prow[j] = __float2half_rn(ok ? __expf(row[j] - mx) * inv : 0.0f);
    }
}

/* ---------------------------------------------- MoE decode, int8 dp4a */

/* Q8_0 activations: xq [S][n] int8, xd [S][n/32]. grid (n/32, S), block 32 */
__global__ void g4k_quant_q8(int8_t *xq, float *xd, const float *x, int n) {
    const int b = blockIdx.x, s = blockIdx.y, lane = threadIdx.x;
    float v = x[(size_t)s * n + b * 32 + lane];
    float amax = g4_warp_max(fabsf(v));
    float d = amax / 127.0f, id = amax > 0.0f ? 127.0f / amax : 0.0f;
    int q = __float2int_rn(v * id);
    q = max(-127, min(127, q));
    xq[(size_t)s * n + b * 32 + lane] = (int8_t)q;
    if (lane == 0) xd[(size_t)s * (n / 32) + b] = d;
}

__device__ static inline int g4_ld_i32_a2(const int8_t *p) {   /* 2-byte aligned */
    const uint16_t *h = (const uint16_t *)p;
    return (int)((uint32_t)h[0] | ((uint32_t)h[1] << 16));
}

/* sum over Q8_0 blocks [b0, nb) step 32 (4 threads per block, 8 bytes each) */
__device__ static inline float g4_q8_dot_part(const uint8_t *wrow, const int8_t *xq, const float *xd, int nb, int t) {
    const int sub = t & 3;
    float s = 0.0f;
    for (int b = t >> 2; b < nb; b += 32) {
        const uint8_t *blk = wrow + (size_t)b * 34;
        const float d = __half2float(*(const __half *)blk) * xd[b];
        const int8_t *wq = (const int8_t *)(blk + 2) + sub * 8;
        const int *xi = (const int *)(xq + b * 32 + sub * 8);
        int acc = __dp4a(g4_ld_i32_a2(wq), xi[0], 0);
        acc = __dp4a(g4_ld_i32_a2(wq + 4), xi[1], acc);
        s += d * (float)acc;
    }
    return s;
}

/* gu[k][r] = Wgu[ids[k]] row r . x; grid (R, K), block 128 */
__global__ void __launch_bounds__(128)
g4k_moe_gu_dp4a(float *gu, const int8_t *xq, const float *xd, const uint8_t *W, size_t row_bytes, int D, int R,
                const int *ids) {
    __shared__ float red[4];
    const int r = blockIdx.x, k = blockIdx.y;
    const uint8_t *row = W + ((size_t)ids[k] * R + r) * row_bytes;
    float s = g4_q8_dot_part(row, xq, xd, D / 32, threadIdx.x);
    s = g4_warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) gu[(size_t)k * R + r] = red[0] + red[1] + red[2] + red[3];
}

/* y[r] = sum_k wts[k] * Wd[ids[k]] row r . h[k]  (h quantised [K][F]); grid D, block 128 */
__global__ void __launch_bounds__(128)
g4k_moe_down_dp4a(float *y, const int8_t *hq, const float *hd, const uint8_t *W, size_t row_bytes, int F, int D,
                  const int *ids, const float *wts, int K) {
    __shared__ float red[4];
    const int r = blockIdx.x, nb = F / 32;
    const int sub = threadIdx.x & 3;
    float s = 0.0f;
    for (int p = threadIdx.x >> 2; p < K * nb; p += 32) {
        const int k = p / nb, b = p % nb;
        const uint8_t *blk = W + ((size_t)ids[k] * D + r) * row_bytes + (size_t)b * 34;
        const float d = __half2float(*(const __half *)blk) * hd[k * nb + b] * wts[k];
        const int8_t *wq = (const int8_t *)(blk + 2) + sub * 8;
        const int *xi = (const int *)(hq + (size_t)k * F + b * 32 + sub * 8);
        int acc = __dp4a(g4_ld_i32_a2(wq), xi[0], 0);
        acc = __dp4a(g4_ld_i32_a2(wq + 4), xi[1], acc);
        s += d * (float)acc;
    }
    s = g4_warp_sum(s);
    if ((threadIdx.x & 31) == 0) red[threadIdx.x >> 5] = s;
    __syncthreads();
    if (threadIdx.x == 0) y[r] = red[0] + red[1] + red[2] + red[3];
}

/* ================================================================ host */

template <int HD>
static int g4_attn_prefill_launch(gpu_device_ctx_t *ctx, float *out, const void *qh, const void *kc, const void *vc,
                                  int S, int p0, int H, int nkv, int slots, int n_swa) {
    static int cfg[PICOLM_GPU_MAX_DEVICES];
    const size_t sm = g4a_layout<HD>::total;
    int d = ctx->device >= 0 && ctx->device < PICOLM_GPU_MAX_DEVICES ? ctx->device : 0;
    if (!cfg[d]) {
        if (gpuFuncSetAttribute((const void *)g4k_attn_prefill<HD>, gpuFuncAttributeMaxDynamicSharedMemorySize,
                                (int)sm) != gpuSuccess) { (void)gpuGetLastError(); return 0; }
        cfg[d] = 1;
    }
    dim3 grid((unsigned)((S + G4A_BM - 1) / G4A_BM), (unsigned)H);
    g4k_attn_prefill<HD><<<grid, 256, sm, ctx->stream>>>(out, (const __half *)qh, (const __half *)kc, (const __half *)vc,
                                                         S, p0, H, nkv, slots, n_swa);
    return gpu_ok(gpuGetLastError(), "g4 attn prefill");
}

extern "C" {

int g4gpu_rmsnorm_rows(float *out, const float *x, const float *w, int S, int D, float eps, int xs, int os, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_rmsnorm_rows<<<S, 256, 0, ctx->stream>>>(out, x, w, D, eps, xs > 0 ? xs : D, os > 0 ? os : D);
    return gpu_ok(gpuGetLastError(), "g4 rmsnorm");
}

int g4gpu_post_attn(float *x, const float *ao, const float *w_pa, float *xn, const float *w_ffn,
                    float *xr, const float *w_r, float *xn2, const float *w_2, int S, int D, float eps, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    if ((size_t)D * 4 > 48 * 1024) return 0;
    g4k_post_attn<<<S, 512, (size_t)D * sizeof(float), ctx->stream>>>(x, ao, w_pa, xn, w_ffn, xr, w_r, xn2, w_2, D, eps);
    return gpu_ok(gpuGetLastError(), "g4 post_attn");
}

int g4gpu_post_ffn(float *x, const float *a, const float *b, const float *w1, const float *w2, const float *w_p,
                   float scale, float *xn, const float *w_n, int S, int D, float eps, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    if ((size_t)D * 4 > 48 * 1024) return 0;
    g4k_post_ffn<<<S, 512, (size_t)D * sizeof(float), ctx->stream>>>(x, a, b, w1, w2, w_p, scale, xn, w_n, D, eps);
    return gpu_ok(gpuGetLastError(), "g4 post_ffn");
}

int g4gpu_norm_add(float *x, const float *a, const float *w, int S, int D, float eps, float scale, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_norm_add<<<S, 256, 0, ctx->stream>>>(x, a, w, D, eps, scale);
    return gpu_ok(gpuGetLastError(), "g4 norm_add");
}

int g4gpu_norm2_sum(float *a, const float *b, const float *wa, const float *wb, int S, int D, float eps, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_norm2_sum<<<S, 256, 0, ctx->stream>>>(a, b, wa, wb, D, eps);
    return gpu_ok(gpuGetLastError(), "g4 norm2_sum");
}

int g4gpu_gelu_mul(float *g, const float *u, int S, int F, int gs, int us, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    size_t n = (size_t)S * F;
    unsigned blocks = (unsigned)((n + 255) / 256); if (blocks > 65535u * 4) blocks = 65535u * 4;
    g4k_gelu_mul<<<blocks, 256, 0, ctx->stream>>>(g, u, F, gs, us, S);
    return gpu_ok(gpuGetLastError(), "g4 gelu_mul");
}

int g4gpu_gelu_mul_merged(float *h, const float *gu, int S, int F, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    size_t n = (size_t)S * F;
    unsigned blocks = (unsigned)((n + 255) / 256); if (blocks > 65535u * 4) blocks = 65535u * 4;
    g4k_gelu_mul_merged<<<blocks, 256, 0, ctx->stream>>>(h, gu, F, S);
    return gpu_ok(gpuGetLastError(), "g4 gelu_mul_merged");
}

int g4gpu_softcap(float *x, int n, float cap, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_softcap<<<(n + 255) / 256, 256, 0, ctx->stream>>>(x, n, cap);
    return gpu_ok(gpuGetLastError(), "g4 softcap");
}

int g4gpu_qkv(float *q, void *qh, const float *k, const float *v, void *kc, void *vc,
              const float *qn, const float *kn, const float *cos_t, const float *sin_t,
              int S, int p0, int H, int nkv, int HD, int n_rot, int slots, float eps, int device,
              int with_kv) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    dim3 grid((unsigned)S, (unsigned)(with_kv ? H + nkv : H));
    g4k_qkv<<<grid, 128, (size_t)HD * sizeof(float), ctx->stream>>>(q, (__half *)qh, k, v, (__half *)kc, (__half *)vc,
        qn, kn, cos_t, sin_t, p0, H, nkv, HD, n_rot, slots, eps, with_kv);
    return gpu_ok(gpuGetLastError(), "g4 qkv");
}

int g4gpu_attn_prefill(float *out, const void *qh, const void *kc, const void *vc,
                       int S, int p0, int H, int nkv, int HD, int slots, int n_swa, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    if (HD == 256) return g4_attn_prefill_launch<256>(ctx, out, qh, kc, vc, S, p0, H, nkv, slots, n_swa);
    if (HD == 512) return g4_attn_prefill_launch<512>(ctx, out, qh, kc, vc, S, p0, H, nkv, slots, n_swa);
    return 0;
}

/* Attention for Sc queries (positions p0..) via GEMMs. scratch: f32 S + f16 P. */
int g4gpu_attn_gemm(float *out, const void *qh, const void *kc, const void *vc, int Sc, int p0, int H, int nkv,
                    int HD, int slots, int n_swa, void *scratch, size_t scratch_bytes, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    if (HD % 128 || slots % 32) return 0;
    int ncols = ((p0 + Sc + 31) / 32) * 32;
    if (ncols > slots) ncols = slots;
    size_t per_head = (size_t)Sc * ncols * 6;
    int hg = (int)(scratch_bytes / per_head);
    if (hg < 1) return 0;
    if (hg > H) hg = H;
    float *Sb = (float *)scratch;
    __half *Pb = (__half *)((char *)scratch + (size_t)hg * Sc * ncols * 4);
    const int gqa = H / nkv;
    for (int h0 = 0; h0 < H; h0 += hg) {
        int n = H - h0 < hg ? H - h0 : hg;
        dim3 g1((unsigned)((ncols + G4G_BM - 1) / G4G_BM), (unsigned)((Sc + G4G_BN - 1) / G4G_BN), (unsigned)n);
        g4k_gemm<false><<<g1, 256, 0, ctx->stream>>>(Sb, (const __half *)kc, (const __half *)qh + (size_t)h0 * HD,
            Sc, HD, ncols, nkv * HD, H * HD, ncols, (size_t)HD, (size_t)HD, (size_t)Sc * ncols, gqa, h0);
        g4k_attn_softmax<<<dim3((unsigned)Sc, (unsigned)n), 256, 0, ctx->stream>>>(Pb, Sb, Sc, ncols, p0, slots, n_swa);
        dim3 g2((unsigned)((HD + G4G_BM - 1) / G4G_BM), (unsigned)((Sc + G4G_BN - 1) / G4G_BN), (unsigned)n);
        g4k_gemm<true><<<g2, 256, 0, ctx->stream>>>(out + (size_t)h0 * HD, (const __half *)vc, Pb,
            Sc, ncols, HD, nkv * HD, ncols, H * HD, (size_t)HD, (size_t)Sc * ncols, (size_t)HD, gqa, h0);
    }
    return gpu_ok(gpuGetLastError(), "g4 attn gemm");
}

/* scratch for the decode partials: [H][nsplit] m, l and [H][nsplit][HD] acc */
int g4gpu_attn_decode(float *out, const float *q, const void *kc, const void *vc, int pos,
                      int H, int nkv, int HD, int slots, int n_swa, float *scratch, size_t scratch_floats,
                      int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    const int G = H / nkv;
    int lo = n_swa > 0 ? (pos - n_swa + 1 > 0 ? pos - n_swa + 1 : 0) : 0;
    int n = pos - lo + 1;
    static int ver = -1;
    if (ver < 0) { const char *e = getenv("PICOLM_G4_DEC"); ver = e ? atoi(e) : 2; }
    static int target = -1, minkeys = -1;
    if (target < 0) {
        const char *e = getenv("PICOLM_G4_DEC_BLOCKS"); target = e ? atoi(e) : 640;
        const char *m = getenv("PICOLM_G4_DEC_MINKEYS"); minkeys = m ? atoi(m) : 32;
        if (target < 1) target = 1;
        if (minkeys < 1) minkeys = 1;
    }
    int nsplit = (target + nkv - 1) / nkv;
    if (nsplit > (n + minkeys - 1) / minkeys) nsplit = (n + minkeys - 1) / minkeys;
    if (ver == 2 && (n + nsplit - 1) / nsplit > G4D_C) nsplit = (n + G4D_C - 1) / G4D_C;
    if (nsplit < 1) nsplit = 1;
    size_t need = (size_t)H * nsplit * (2 + HD);
    if (need > scratch_floats) return 0;
    float *pm = scratch, *pl = pm + (size_t)H * nsplit, *pacc = pl + (size_t)H * nsplit;
    dim3 grid((unsigned)nkv, (unsigned)nsplit);
#define G4D(HDV, GV) if (HD == HDV && G == GV) { \
        if (ver == 2) g4k_attn_decode2<HDV, GV><<<grid, G4D_NT, 0, ctx->stream>>>(pm, pl, pacc, q, (const __half *)kc, \
                                                               (const __half *)vc, pos, nkv, slots, n_swa, nsplit); \
        else g4k_attn_decode<HDV, GV><<<grid, 128, 0, ctx->stream>>>(pm, pl, pacc, q, (const __half *)kc, (const __half *)vc, \
                                                               pos, nkv, slots, n_swa, nsplit); } else
    G4D(256, 1) G4D(256, 2) G4D(256, 4) G4D(256, 8) G4D(512, 1) G4D(512, 2) G4D(512, 4) G4D(512, 8)
    { return 0; }
#undef G4D
    if (!gpu_ok(gpuGetLastError(), "g4 attn decode")) return 0;
    g4k_attn_combine<<<dim3((unsigned)H, (unsigned)(HD / 64)), 64, 0, ctx->stream>>>(out, pm, pl, pacc, HD, nsplit);
    return gpu_ok(gpuGetLastError(), "g4 attn combine");
}

int g4gpu_router(float *logits, const float *xr, const float *Wr, int S, int D, int E, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_router<<<dim3((unsigned)((E + 7) / 8), (unsigned)S), 256, (size_t)D * sizeof(float), ctx->stream>>>(logits, xr, Wr, D, E);
    (void)0;
    return gpu_ok(gpuGetLastError(), "g4 router");
}

int g4gpu_topk(int *ids, float *wts, const float *logits, const float *escale, int S, int E, int K, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    if (K > 32) return 0;
    g4k_topk<<<S, 32, 0, ctx->stream>>>(ids, wts, logits, escale, E, K);
    return gpu_ok(gpuGetLastError(), "g4 topk");
}

int g4gpu_moe_decode(float *y, const float *x, const void *Wgu, size_t gu_row_bytes, const void *Wd, size_t d_row_bytes,
                     const int *ids, const float *wts, int K, int D, int F, float *gu, float *h, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    if (D % 32 || F % 32) return 0;
    /* h (K*F floats) holds: hf [K][F] f32 | xq [D] | xd [D/32] | hq [K][F] | hd [K][F/32] -- caller sizes it */
    float *hf = h;
    int8_t *xq = (int8_t *)(hf + (size_t)K * F);
    float *xd = (float *)(xq + D);
    int8_t *hq = (int8_t *)(xd + D / 32);
    float *hdd = (float *)(hq + (size_t)K * F);
    g4k_quant_q8<<<dim3((unsigned)(D / 32), 1), 32, 0, ctx->stream>>>(xq, xd, x, D);
    g4k_moe_gu_dp4a<<<dim3((unsigned)(2 * F), (unsigned)K), 128, 0, ctx->stream>>>(gu, xq, xd, (const uint8_t *)Wgu,
                                                                                gu_row_bytes, D, 2 * F, ids);
    if (!gpu_ok(gpuGetLastError(), "g4 moe gu")) return 0;
    if (!g4gpu_gelu_mul_merged(hf, gu, K, F, device)) return 0;
    g4k_quant_q8<<<dim3((unsigned)(F / 32), (unsigned)K), 32, 0, ctx->stream>>>(hq, hdd, hf, F);
    g4k_moe_down_dp4a<<<D, 128, 0, ctx->stream>>>(y, hq, hdd, (const uint8_t *)Wd, d_row_bytes, F, D, ids, wts, K);
    return gpu_ok(gpuGetLastError(), "g4 moe down");
}

int g4gpu_gather(float *xg, const float *x, const int *src, int n, int D, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    if (n < 1) return 1;
    g4k_gather<<<n, 256, 0, ctx->stream>>>(xg, x, src, D);
    return gpu_ok(gpuGetLastError(), "g4 gather");
}

int g4gpu_moe_combine(float *y, const float *dn, const int *pidx, const float *wts, int S, int K, int D, int device) {
    gpu_device_ctx_t *ctx = g4_ctx(device); if (!ctx) return 0;
    g4k_moe_combine<<<S, 256, 0, ctx->stream>>>(y, dn, pidx, wts, K, D);
    return gpu_ok(gpuGetLastError(), "g4 moe combine");
}

/* A tensor handle viewing rows [r0, r0+rows) of a resident tensor (no copy).
 * Free with plain free(). */
void *g4gpu_tensor_view(void *base, size_t r0, int rows) {
    picolm_gpu_tensor_t *b = (picolm_gpu_tensor_t *)base;
    if (!b) return NULL;
    picolm_gpu_tensor_t *v = (picolm_gpu_tensor_t *)malloc(sizeof(picolm_gpu_tensor_t));
    if (!v) return NULL;
    *v = *b;
    v->weights = (uint8_t *)b->weights + r0 * b->row_bytes;
    v->O = rows;
    v->tracked = 0;
    return v;
}

size_t g4gpu_tensor_row_bytes(void *t) { return t ? ((picolm_gpu_tensor_t *)t)->row_bytes : 0; }

} /* extern "C" */
