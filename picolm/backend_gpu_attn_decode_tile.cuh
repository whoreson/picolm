/* backend_gpu_attn_decode_tile.cuh - tile-based decode attention (one query token) for every KV storage type.
 *
 * Why: the generic split kernel does ~15 __syncthreads and a single-thread softmax step PER KEY, and the warp kernel runs a
 * serial online-softmax chain per key with per-element dequant (it cannot do TQ at all). Both sit at ~18 ns/key/layer, ~7x
 * off the memory-bandwidth floor, and that cost is linear in context. This kernel processes ADT_TK = 16 keys per TILE with
 * 4 barriers per tile:
 *   1. every thread decodes ONE 32-value block of K and one of V into shared memory as fp16 (block-wise decoders,
 *      bit-identical to kv_row_load_f16 / dequant_*: same fp32 product, one rounding to fp16),
 *   2. (key, q-head) pairs compute their scores from shared memory (all G heads of the GQA group share the K tile),
 *   3. one thread per head does the online-softmax update for the tile (16 exps, not 16 dependent steps per key),
 *   4. every thread owns HD/128 output dims and accumulates the tile's V rows for all G heads in registers.
 * No cross-warp merge is needed: the whole block works on the same tile.
 *
 * Output is the same (max, sum, acc) partial triple as the other decode kernels, so the existing merge kernel is unchanged,
 * and the same span parameters (t_lo, t_hi, n_splits_total, split_off) and separate V stride/type apply (KV streaming).
 * Supported: KV types 0..4 (f16, q8_0, q4_0, tq3, tq4), head_dim 64/128/256, GQA group 1/2/3/4/6/8/16.
 * Pure C++ device code (no PTX): compiles for CUDA and HIP, and on the CPU emulator (tests/decode_tile_emu.cpp). */
#ifndef BACKEND_GPU_ATTN_DECODE_TILE_CUH
#define BACKEND_GPU_ATTN_DECODE_TILE_CUH

#define ADT_TK 16
#define ADT_THREADS 128

#ifdef PICOLM_ADT_EMU
#define ADT_SMEM(name) uint8_t *name = adt_emu_smem()
#else
#define ADT_SMEM(name) extern __shared__ __align__(16) uint8_t adt_smem_raw[]; uint8_t *name = adt_smem_raw
#endif

/* bytes of dynamic shared memory for a (head_dim, group) instantiation */
static inline size_t adt_smem_bytes(int hd, int g)
{
    const int ks = hd + 2, qs = hd + 4;
    return (size_t)g * qs * 4 + (size_t)2 * ADT_TK * ks * 2 + (size_t)ADT_TK * g * 4 + (size_t)3 * g * 4 + 16;
}

/* Decode one 32-value KV block (any type 0..4) into 32 fp16 values. */
__device__ static inline void adt_decode_block(const uint8_t *blk, int kv_type, uint16_t *dst)
{
    if (kv_type == 0) {                                       /* f16: raw halves */
        for (int j = 0; j < 32; j++) dst[j] = (uint16_t)(blk[2 * j] | ((uint16_t)blk[2 * j + 1] << 8));
    } else if (kv_type == 1) {                                /* q8_0: d * q, one rounding to fp16 */
        const float d = gpu_fp16_to_fp32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
        for (int j = 0; j < 32; j++) dst[j] = gpu_fp32_to_fp16((float)(int8_t)blk[2 + j] * d);
    } else if (kv_type == 2) {                                /* q4_0: d * (nibble - 8); lows are 0..15, highs 16..31 */
        const float d = gpu_fp16_to_fp32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
        for (int j = 0; j < 16; j++) {
            const int b = blk[2 + j];
            dst[j]      = gpu_fp32_to_fp16((float)((b & 15) - 8) * d);
            dst[j + 16] = gpu_fp32_to_fp16((float)((b >> 4) - 8) * d);
        }
    } else {                                                  /* tq3 / tq4: the shared block decoder, head_dim = 32 -> exactly one block */
        kv_row_load_tq_block(blk, 0, kv_type, 32, 0, 1, dst);
    }
}

template <int HD, int G>
__global__ void __launch_bounds__(ADT_THREADS)
picolm_gpu_attention_decode_tile_kernel(
        float *partial_max, float *partial_sum, float *partial_acc,
        const float *q_dev,
        const uint16_t *kv_k, const uint16_t *kv_v,
        int layer_ordinal, int pos,
        int n_heads, int n_kv_heads, int max_seq_len,
        size_t kv_pos_stride_bytes, size_t kv_head_stride_bytes, size_t kv_head_stride_v_bytes,
        int n_splits, int chunk_size, int n_swa, int kv_type,
        int t_lo, int t_hi, int n_splits_total, int split_off,
        size_t kv_pos_stride_v_bytes, int kv_type_v)
{
    constexpr int TK = ADT_TK, NT = ADT_THREADS;
    constexpr int KS = HD + 2;                  /* halves per tile row: odd word stride -> conflict-free across keys */
    constexpr int QS = HD + 4;                  /* floats per q row: 8-byte aligned, rows land on different banks */
    constexpr int NBLK = HD / 32;
    constexpr int NDIM = (HD + NT - 1) / NT;    /* output dims per thread in the V phase */
    (void)n_heads;

    const int kv_h = (int)blockIdx.x, split = (int)blockIdx.y;
    if (kv_h >= n_kv_heads || split >= n_splits) return;          /* uniform per block: no thread is left behind at a barrier */
    const int tid = (int)threadIdx.x, first_qh = kv_h * G;
    const int idx_base = (kv_h * n_splits_total + split_off + split) * G;

    int t0 = t_lo + split * chunk_size;
    const int t1 = min(t0 + chunk_size, t_hi);
    if (n_swa > 0) t0 = max(t0, pos - n_swa + 1);
    if (t0 >= t1) {                                               /* empty split: neutral partial, same as the other kernels */
        for (int g = tid; g < G; g += NT) { partial_max[idx_base + g] = -1e30f; partial_sum[idx_base + g] = 0.f; }
        for (int e = tid; e < G * HD; e += NT) partial_acc[(size_t)idx_base * HD + e] = 0.f;
        return;
    }

    ADT_SMEM(sm);
    float *sq = (float *)sm;                                      /* [G][QS] */
    uint16_t *sk = (uint16_t *)(sq + G * QS);                     /* [TK][KS] */
    uint16_t *sv = sk + TK * KS;                                  /* [TK][KS] */
    float *sw = (float *)(sv + TK * KS);                          /* [TK][G]: scores, then softmax weights */
    float *sst = sw + TK * G;                                     /* [3][G]: running max, running sum, rescale factor of this tile */

    for (int e = tid; e < G * HD; e += NT) sq[(e / HD) * QS + (e % HD)] = q_dev[(size_t)(first_qh + e / HD) * HD + (e % HD)];
    if (tid < G) { sst[tid] = -INFINITY; sst[G + tid] = 0.f; sst[2 * G + tid] = 0.f; }

    float acc[G][NDIM];
    for (int g = 0; g < G; g++) for (int j = 0; j < NDIM; j++) acc[g][j] = 0.f;

    const float attn_scale = (picolm_gpu_d_attn_scale > 0.0f) ? picolm_gpu_d_attn_scale : 1.0f / sqrtf((float)HD);
    const size_t layer_base = (size_t)layer_ordinal * max_seq_len * kv_pos_stride_bytes;
    const size_t layer_base_v = (size_t)layer_ordinal * max_seq_len * kv_pos_stride_v_bytes;
    const int bk = kv_type == 0 ? 64 : kv_block_bytes(kv_type);
    const int bv = kv_type_v == 0 ? 64 : kv_block_bytes(kv_type_v);
    __syncthreads();

    for (int tb = t0; tb < t1; tb += TK) {
        const int nk = min(TK, t1 - tb);

        /* 1. decode: thread -> (row, 32-value block); K and V */
        if (tid < nk * NBLK) {
            const int row = tid / NBLK, b = tid % NBLK;
            const uint8_t *kb = (const uint8_t *)kv_k + layer_base + (size_t)(tb + row) * kv_pos_stride_bytes
                              + (size_t)kv_h * kv_head_stride_bytes + (size_t)b * bk;
            const uint8_t *vb = (const uint8_t *)kv_v + layer_base_v + (size_t)(tb + row) * kv_pos_stride_v_bytes
                              + (size_t)kv_h * kv_head_stride_v_bytes + (size_t)b * bv;
            adt_decode_block(kb, kv_type, sk + row * KS + b * 32);
            adt_decode_block(vb, kv_type_v, sv + row * KS + b * 32);
        }
        __syncthreads();

        /* 2. scores: (key, head) = (base % TK, base / TK), strided over the
         * TK*G pairs. With NT=128 this is one pass for G<=8 and two passes
         * for G=16 (TK*G=256 pairs); each pass is independent, so the
         * barrier below still separates score computation from the
         * softmax update. */
        for (int base = tid; base < TK * G; base += NT) {
            const int key = base % TK, head = base / TK;
            float s = -INFINITY;
            if (key < nk) {
                const uint32_t *kr = (const uint32_t *)(sk + key * KS);
                const float2 *qr = (const float2 *)(sq + head * QS);
                float a0 = 0.f, a1 = 0.f, a2 = 0.f, a3 = 0.f;
                for (int d = 0; d < HD / 2; d += 2) {
                    const uint32_t w0 = kr[d], w1 = kr[d + 1];
                    const float2 q0 = qr[d], q1 = qr[d + 1];
                    a0 += gpu_fp16_to_fp32((uint16_t)(w0 & 0xFFFFu)) * q0.x;
                    a1 += gpu_fp16_to_fp32((uint16_t)(w0 >> 16)) * q0.y;
                    a2 += gpu_fp16_to_fp32((uint16_t)(w1 & 0xFFFFu)) * q1.x;
                    a3 += gpu_fp16_to_fp32((uint16_t)(w1 >> 16)) * q1.y;
                }
                s = ((a0 + a1) + (a2 + a3)) * attn_scale;
            }
            sw[key * G + head] = s;
        }
        __syncthreads();

        /* 3. online-softmax update for the tile, one thread per head */
        if (tid < G) {
            const float m_old = sst[tid];
            float tm = -INFINITY;
            for (int k = 0; k < nk; k++) tm = fmaxf(tm, sw[k * G + tid]);
            const float m_new = fmaxf(m_old, tm);
            const float r = (m_old == -INFINITY) ? 0.f : expf(m_old - m_new);
            float l = sst[G + tid] * r;
            for (int k = 0; k < nk; k++) { const float w = expf(sw[k * G + tid] - m_new); sw[k * G + tid] = w; l += w; }
            sst[tid] = m_new; sst[G + tid] = l; sst[2 * G + tid] = r;
        }
        __syncthreads();

        /* 4. V accumulation: thread owns dims d = tid + j*NT for all G heads */
        for (int j = 0; j < NDIM; j++) {
            const int d = tid + j * NT;
            if (d < HD) {
                for (int g = 0; g < G; g++) acc[g][j] *= sst[2 * G + g];
                for (int k = 0; k < nk; k++) {
                    const float v = gpu_fp16_to_fp32(sv[k * KS + d]);
                    for (int g = 0; g < G; g++) acc[g][j] += sw[k * G + g] * v;
                }
            }
        }
        __syncthreads();                                          /* the next tile's decode overwrites sk/sv/sw */
    }

    if (tid < G) { partial_max[idx_base + tid] = sst[tid]; partial_sum[idx_base + tid] = sst[G + tid]; }
    for (int j = 0; j < NDIM; j++) {
        const int d = tid + j * NT;
        if (d < HD) for (int g = 0; g < G; g++) partial_acc[(size_t)(idx_base + g) * HD + d] = acc[g][j];
    }
}

#endif /* BACKEND_GPU_ATTN_DECODE_TILE_CUH */
