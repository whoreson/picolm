#include "model.h"
#include "tensor.h"
#include "quant.h"
#include "sgemm.h"
#include "model_internal.h"
#if defined(_WIN32)
#include <windows.h>
#elif !defined(PICOLM_DOS)
#include <sys/mman.h>
#include <unistd.h>
#endif
#include <time.h>

#include <string.h>
#include <math.h>
#include <stdlib.h>
#include <stdio.h>
#include <assert.h>

#ifdef _OPENMP
#include <omp.h>
#include <assert.h>
#endif

#ifdef PICOLM_GPU
#include "backend_gpu.h"
#endif

#ifdef PICOLM_VIZ
#include "viz.h"
#endif


/* ================================================================
 * Forward pass with:
 *   - FP16 KV cache (halves memory bandwidth in attention)
 *   - Flash attention / online softmax (single pass, no score buffer)
 *   - Pre-computed RoPE tables (table lookup instead of trig)
 * ================================================================ */


/* Threaded attention: per-head online softmax K.dot.Q + weighted V.
 * Each head is fully independent -> parallelized via tensor_parallel_for.
 *
 * attn_core() is the shared math: given one query vector, one KV head,
 * and a causal limit `pos`, it scans t=0..pos in the KV cache and writes
 * the attention output for that (token, head) into xbh. Both the decode
 * path (model_forward, one token at a time) and the prefill path
 * (model_forward_prefill, many tokens at once) call this same core, so
 * there is exactly one implementation of the quant-aware SIMD attention
 * math to maintain and both paths get the same optimizations for free. */
void attn_core(
        float *xbh, const float *qh, int kv_h, int pos,
        const uint8_t *kcache, const uint8_t *vcache,
        int kv_type_k, int kv_type_v,
        size_t kv_row_size_k, size_t kv_row_size_v,
        size_t kv_head_stride_k, size_t kv_head_stride_v,
        int head_dim, float attn_scale, int n_swa) {
    float max_score = -1e30f, sum_exp = 0.0f;
    float acc[256];
    memset(acc, 0, (size_t)head_dim * sizeof(float));

    /* Sliding window: restrict the causal scan [0..pos] down to
     * [max(0, pos - n_swa + 1) .. pos] when this layer is SWA (n_swa > 0).
     * n_swa == 0 means full attention -- start stays at 0, identical to
     * the pre-SWA behavior, so this is a strict no-op for every other
     * model family. */
    int t_start = (n_swa > 0) ? (pos - n_swa + 1) : 0;
    if (t_start < 0) t_start = 0;

    for (int t = t_start; t <= pos; t++) {
        /* GQA layout: [pos] * kv_row_size + head * kv_head_stride */
        const uint8_t *kt = kcache + (size_t)t * kv_row_size_k + kv_h * kv_head_stride_k;
        float score;
        if (kv_type_k == KV_CACHE_Q8_0) score = vec_dot_q8_0_f32(kt, qh, head_dim);
        else if (kv_type_k == KV_CACHE_Q4_0) score = vec_dot_q4_0_f32(kt, qh, head_dim);
        else if (kv_type_k == KV_CACHE_TQ3) {
            /* TQ3 K: dequant to F32 then dot. The vec_dot_tq3_f32 codebook
             * approach loses too much accuracy for attention scoring when
             * used alone (TQ3 K + non-TQ3 V). Full dequant is needed. */
            float k_f32_local[256];
            memset(k_f32_local, 0, (size_t)head_dim * sizeof(float));
            scale_add_tq3_f32(k_f32_local, 1.0f, kt, head_dim);
            score = 0;
            for (int d = 0; d < head_dim; d++) score += qh[d] * k_f32_local[d];
        }
        else if (kv_type_k == KV_CACHE_TQ4) {
            /* TQ4 K: codebook-lookup dot product. Q must be pre-rotated
             * with WHT forward (block=32). The 16-entry codebook provides
             * sufficient accuracy (~2% dot product error) for attention. */
            score = vec_dot_tq4_f32(kt, qh, head_dim);
        }
        else score = vec_dot_f16_f32(kt, qh, head_dim);
        score *= attn_scale;
        const uint8_t *vt = vcache + (size_t)t * kv_row_size_v + kv_h * kv_head_stride_v;
        if (score > max_score) {
            float correction = expf(max_score - score);
            sum_exp = sum_exp * correction + 1.0f;
            if (kv_type_v == KV_CACHE_Q8_0) fma_scale_q8_0_f32(acc, correction, vt, head_dim);
            else if (kv_type_v == KV_CACHE_Q4_0) fma_scale_q4_0_f32(acc, correction, vt, head_dim);
            else if (kv_type_v == KV_CACHE_TQ3) fma_scale_tq3_f32(acc, correction, vt, head_dim);
            else if (kv_type_v == KV_CACHE_TQ4) fma_scale_tq4_f32(acc, correction, vt, head_dim);
            else {
                const uint16_t *vt16 = (const uint16_t *)vt;
#ifdef PICOLM_AVX512
                { __m512 cv = _mm512_set1_ps(correction); int d = 0;
                  for (; d + 15 < head_dim; d += 16) { __m512 vf = fp16x16_to_fp32_inline(vt16 + d); __m512 af = _mm512_loadu_ps(acc + d); _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(af, cv, vf)); }
                  for (; d < head_dim; d++) acc[d] = fmaf(acc[d], correction, fp16_to_fp32(vt16[d])); }
#elif defined(PICOLM_AVX)
                { __m256 cv = _mm256_set1_ps(correction); int d = 0;
                  for (; d + 7 < head_dim; d += 8) { __m256 vf = fp16x8_to_fp32_inline(vt16 + d); __m256 af = _mm256_loadu_ps(acc + d); _mm256_storeu_ps(acc + d, _mm256_add_ps(_mm256_mul_ps(af, cv), vf)); }
                  for (; d < head_dim; d++) acc[d] = fmaf(acc[d], correction, fp16_to_fp32(vt16[d])); }
#elif defined(PICOLM_NEON_AARCH64)
                { int d = 0;
                  float32x4_t cv = vdupq_n_f32(correction);
                  for (; d + 3 < head_dim; d += 4) {
                      float16x4_t hf = vld1_f16((const float16_t *)(vt16 + d));
                      float32x4_t vf = vcvt_f32_f16(hf);
                      float32x4_t af = vld1q_f32(acc + d);
                      vst1q_f32(acc + d, vaddq_f32(vmulq_f32(af, cv), vf));
                  }
                  for (; d < head_dim; d++) acc[d] = fmaf(acc[d], correction, fp16_to_fp32(vt16[d]));
                }
#elif defined(PICOLM_NEON)
                { int d = 0;
                  float32x4_t cv = vdupq_n_f32(correction);
                  for (; d + 3 < head_dim; d += 4) {
                      float32x4_t vf = fp16x4_to_fp32_inline(vt16 + d);
                      float32x4_t af = vld1q_f32(acc + d);
                      vst1q_f32(acc + d, vaddq_f32(vmulq_f32(af, cv), vf));
                  }
                  for (; d < head_dim; d++) acc[d] = fmaf(acc[d], correction, fp16_to_fp32(vt16[d]));
                }
#else
                for (int d = 0; d < head_dim; d++) acc[d] = fmaf(acc[d], correction, fp16_to_fp32(vt16[d]));
#endif
            }
            max_score = score;
        } else {
            float w = expf(score - max_score);
            sum_exp += w;
            if (kv_type_v == KV_CACHE_Q8_0) scale_add_q8_0_f32(acc, w, vt, head_dim);
            else if (kv_type_v == KV_CACHE_Q4_0) scale_add_q4_0_f32(acc, w, vt, head_dim);
            else if (kv_type_v == KV_CACHE_TQ3) scale_add_tq3_f32(acc, w, vt, head_dim);
            else if (kv_type_v == KV_CACHE_TQ4) scale_add_tq4_f32(acc, w, vt, head_dim);
            else {
                const uint16_t *vt16 = (const uint16_t *)vt;
#ifdef PICOLM_AVX512
                { __m512 wv = _mm512_set1_ps(w); int d = 0;
                  for (; d + 15 < head_dim; d += 16) { __m512 vf = fp16x16_to_fp32_inline(vt16 + d); __m512 af = _mm512_loadu_ps(acc + d); _mm512_storeu_ps(acc + d, _mm512_fmadd_ps(vf, wv, af)); }
                  for (; d < head_dim; d++) acc[d] = fmaf(w, fp16_to_fp32(vt16[d]), acc[d]); }
#elif defined(PICOLM_AVX)
                { __m256 wv = _mm256_set1_ps(w); int d = 0;
                  for (; d + 7 < head_dim; d += 8) { __m256 vf = fp16x8_to_fp32_inline(vt16 + d); __m256 af = _mm256_loadu_ps(acc + d); _mm256_storeu_ps(acc + d, _mm256_add_ps(_mm256_mul_ps(vf, wv), af)); }
                  for (; d < head_dim; d++) acc[d] = fmaf(w, fp16_to_fp32(vt16[d]), acc[d]); }
#elif defined(PICOLM_NEON_AARCH64)
                { int d = 0;
                  float32x4_t wv = vdupq_n_f32(w);
                  for (; d + 3 < head_dim; d += 4) {
                      float16x4_t hf = vld1_f16((const float16_t *)(vt16 + d));
                      float32x4_t vf = vcvt_f32_f16(hf);
                      float32x4_t af = vld1q_f32(acc + d);
                      vst1q_f32(acc + d, vaddq_f32(af, vmulq_f32(vf, wv)));
                  }
                  for (; d < head_dim; d++) acc[d] = fmaf(w, fp16_to_fp32(vt16[d]), acc[d]);
                }
#elif defined(PICOLM_NEON)
                { int d = 0;
                  float32x4_t wv = vdupq_n_f32(w);
                  for (; d + 3 < head_dim; d += 4) {
                      float32x4_t vf = fp16x4_to_fp32_inline(vt16 + d);
                      float32x4_t af = vld1q_f32(acc + d);
                      vst1q_f32(acc + d, vaddq_f32(af, vmulq_f32(vf, wv)));
                  }
                  for (; d < head_dim; d++) acc[d] = fmaf(w, fp16_to_fp32(vt16[d]), acc[d]);
                }
#else
                for (int d = 0; d < head_dim; d++) acc[d] = fmaf(w, fp16_to_fp32(vt16[d]), acc[d]);
#endif
            }
        }
    }
    float inv_sum = 1.0f / sum_exp;
#ifdef PICOLM_AVX512
    { __m512 inv = _mm512_set1_ps(inv_sum); int d = 0;
      for (; d + 15 < head_dim; d += 16) { __m512 af = _mm512_loadu_ps(acc + d); _mm512_storeu_ps(xbh + d, _mm512_mul_ps(af, inv)); }
      for (; d < head_dim; d++) xbh[d] = acc[d] * inv_sum; }
#elif defined(PICOLM_AVX)
    { __m256 inv = _mm256_set1_ps(inv_sum); int d = 0;
      for (; d + 7 < head_dim; d += 8) { __m256 af = _mm256_loadu_ps(acc + d); _mm256_storeu_ps(xbh + d, _mm256_mul_ps(af, inv)); }
      for (; d < head_dim; d++) xbh[d] = acc[d] * inv_sum; }
#elif defined(PICOLM_NEON)
    { float32x4_t inv = vdupq_n_f32(inv_sum); int d = 0;
      for (; d + 3 < head_dim; d += 4) { float32x4_t af = vld1q_f32(acc + d); vst1q_f32(xbh + d, vmulq_f32(af, inv)); }
      for (; d < head_dim; d++) xbh[d] = acc[d] * inv_sum; }
#elif defined(PICOLM_SSE2)
    { __m128 inv = _mm_set1_ps(inv_sum); int d = 0;
      for (; d + 3 < head_dim; d += 4) { __m128 af = _mm_loadu_ps(acc + d); _mm_storeu_ps(xbh + d, _mm_mul_ps(af, inv)); }
      for (; d < head_dim; d++) xbh[d] = acc[d] * inv_sum; }
#else
    for (int d = 0; d < head_dim; d++) xbh[d] = acc[d] * inv_sum;
#endif
}

/* ================================================================
 * GQA-grouped attention: process all kv_mul Q heads sharing a KV
 * head in a single pass over the KV cache. This reduces KV cache
 * memory bandwidth by kv_mul x (4x for Fimbulvetr2-11B).
 *
 * For each position t in the KV cache, we load K[t] once and compute
 * kv_mul dot products against the kv_mul Q heads. Similarly V[t] is
 * loaded once and accumulated into kv_mul output vectors.
 * ================================================================ */

void attention_group_ref(int kv_head_idx, void *ctx_ptr) {
    attn_group_ctx_t *ctx = (attn_group_ctx_t *)ctx_ptr;
    int kv_h = kv_head_idx;
    int kv_mul = ctx->kv_mul;
    int head_dim = ctx->head_dim;
    int pos = ctx->pos;
    int first_qh = kv_h * kv_mul;
    size_t kv_head_stride_k = ctx->kv_head_stride_k;
    size_t kv_head_stride_v = ctx->kv_head_stride_v;
    
    /* Per-Q-head softmax state (kv_mul up to 16: GLM-4.5-Air has 96 q / 8 kv heads) */
    assert(kv_mul <= 16 && head_dim <= 256 && "attention_group: stack arrays too small for this model");
    float max_score[16], sum_exp[16];
    for (int g = 0; g < kv_mul; g++) {
        max_score[g] = -1e30f;
        sum_exp[g] = 0.0f;
    }
    float acc[16][256];
    for (int g = 0; g < kv_mul; g++)
        for (int d = 0; d < head_dim; d++) acc[g][d] = 0.0f;

    /* Sliding window: see attn_core() above for the identical rationale. */
    int t_start = (ctx->n_swa > 0) ? (pos - ctx->n_swa + 1) : 0;
    if (t_start < 0) t_start = 0;

    for (int t = t_start; t <= pos; t++) {
        /* GQA layout: [pos] * kv_row_size_k + head * kv_head_stride_k */
        const uint8_t *kt = ctx->kcache + (size_t)t * ctx->kv_row_size_k + kv_h * kv_head_stride_k;
        const uint8_t *vt = ctx->vcache + (size_t)t * ctx->kv_row_size_v + kv_h * kv_head_stride_v;

#ifdef PICOLM_AVX512
        /* AVX-512 fast path: dequantize K and V to F32 vectors,
         * then use FMA-based attention math. Supports FP16, Q8_0, Q4_0.
         * FP16 uses SIMD fp16x16_to_fp32_inline for speed;
         * Q8_0/Q4_0 use scalar dequant (head_dim is small, overhead is OK). */
        float k_f32[256], v_f32[256];
        if (ctx->kv_type_k == KV_CACHE_Q8_0) {
            dequantize_row_q8_0(kt, k_f32, head_dim);
        } else if (ctx->kv_type_k == KV_CACHE_Q4_0) {
            dequantize_row_q4_0(kt, k_f32, head_dim);
        } else if (ctx->kv_type_k == KV_CACHE_TQ3) {
            /* TQ3 K: use vec_dot_tq3_f32 directly (Q is pre-rotated) */
            /* For AVX512 path, dequant to f32 for uniform dot product */
            float k_f32_tq3[256];
            for (int hkv_block = 0; hkv_block < head_dim; hkv_block += TQ3_BLOCK_SIZE) {
                const block_tq3 *tb = (const block_tq3 *)kt;
                /* Inline TQ3 dequant per block */
                const block_tq3 *blk = &tb[hkv_block / TQ3_BLOCK_SIZE];
                float sc = fp16_to_fp32(blk->d);
                float rot[32];
                for (int gg = 0; gg < 4; gg++) {
                    uint8_t idx8[8];
                    tq3_unpack_3bit_8(idx8, blk->qs + gg * 3);
                    for (int kk = 0; kk < 8; kk++)
                        rot[gg * 8 + kk] = tq3_codebook[idx8[kk]];
                }
                /* WHT inverse */
                {
                    float tmp2[32]; memcpy(tmp2, rot, sizeof(tmp2));
                    for (int step = 1; step < 32; step <<= 1)
                        for (int ii = 0; ii < 32; ii += step << 1)
                            for (int jj = ii; jj < ii + step; jj++) {
                                float aa = tmp2[jj], bb = tmp2[jj + step];
                                tmp2[jj] = aa + bb; tmp2[jj + step] = aa - bb;
                            }
                    const float norm = 1.0f / 5.656854f; /* 1/sqrt(32) */
                    for (int ii = 0; ii < 32; ii++)
                        k_f32_tq3[hkv_block + ii] = tmp2[ii] * norm * tq3_signs[ii] * sc;
                }
            }
            memcpy(k_f32, k_f32_tq3, head_dim * sizeof(float));
        } else if (ctx->kv_type_k == KV_CACHE_TQ4) {
            /* TQ4 K: Q is pre-rotated with WHT forward (block=32).
             * Keep K in the rotated domain for the dot product:
             * just scale the codebook values (no inverse WHT). */
            for (int hkv_block = 0; hkv_block < head_dim; hkv_block += TQ4_BLOCK_SIZE) {
                const block_tq4 *blk = (const block_tq4 *)((const uint8_t *)kt +
                    (hkv_block / TQ4_BLOCK_SIZE) * sizeof(block_tq4));
                float sc = fp16_to_fp32(blk->d);
                for (int gg = 0; gg < 4; gg++) {
                    uint8_t idx8[8];
                    tq4_unpack_4bit_8(idx8, blk->qs + gg * 4);
                    for (int kk = 0; kk < 8; kk++)
                        k_f32[hkv_block + gg * 8 + kk] = tq4_codebook[idx8[kk]] * sc;
                }
            }
        } else {
            /* FP16: SIMD-accelerated conversion */
            const uint16_t *k16 = (const uint16_t *)kt;
            int d = 0;
            for (; d + 16 <= head_dim; d += 16) {
                __m512 kf = fp16x16_to_fp32_inline(k16 + d);
                _mm512_storeu_ps(k_f32 + d, kf);
            }
            for (; d < head_dim; d++) k_f32[d] = fp16_to_fp32(k16[d]);
        }

        if (ctx->kv_type_v == KV_CACHE_Q8_0) {
            dequantize_row_q8_0(vt, v_f32, head_dim);
        } else if (ctx->kv_type_v == KV_CACHE_Q4_0) {
            dequantize_row_q4_0(vt, v_f32, head_dim);
        } else if (ctx->kv_type_v == KV_CACHE_TQ3) {
            /* TQ3 V: dequant to f32 for uniform path */
            for (int hkv_block = 0; hkv_block < head_dim; hkv_block += TQ3_BLOCK_SIZE) {
                float rot[32];
                const block_tq3 *blk = (const block_tq3 *)((const uint8_t *)vt +
                    (hkv_block / TQ3_BLOCK_SIZE) * sizeof(block_tq3));
                float sc = fp16_to_fp32(blk->d);
                for (int gg = 0; gg < 4; gg++) {
                    uint8_t idx8[8];
                    tq3_unpack_3bit_8(idx8, blk->qs + gg * 3);
                    for (int kk = 0; kk < 8; kk++)
                        rot[gg * 8 + kk] = tq3_codebook[idx8[kk]];
                }
                {
                    float tmp2[32]; memcpy(tmp2, rot, sizeof(tmp2));
                    for (int step = 1; step < 32; step <<= 1)
                        for (int ii = 0; ii < 32; ii += step << 1)
                            for (int jj = ii; jj < ii + step; jj++) {
                                float aa = tmp2[jj], bb = tmp2[jj + step];
                                tmp2[jj] = aa + bb; tmp2[jj + step] = aa - bb;
                            }
                    const float norm = 1.0f / 5.656854f;
                    for (int ii = 0; ii < 32; ii++)
                        v_f32[hkv_block + ii] = tmp2[ii] * norm * tq3_signs[ii] * sc;
                }
            }
        } else if (ctx->kv_type_v == KV_CACHE_TQ4) {
            /* TQ4 V: dequant to f32 for AVX512 path */
            for (int hkv_block = 0; hkv_block < head_dim; hkv_block += TQ4_BLOCK_SIZE) {
                const block_tq4 *blk = (const block_tq4 *)((const uint8_t *)vt +
                    (hkv_block / TQ4_BLOCK_SIZE) * sizeof(block_tq4));
                float sc = fp16_to_fp32(blk->d);
                float rot[32];
                for (int gg = 0; gg < 4; gg++) {
                    uint8_t idx8[8];
                    tq4_unpack_4bit_8(idx8, blk->qs + gg * 4);
                    for (int kk = 0; kk < 8; kk++)
                        rot[gg * 8 + kk] = tq4_codebook[idx8[kk]];
                }
                {
                    float tmp2[32]; memcpy(tmp2, rot, sizeof(tmp2));
                    for (int step = 1; step < 32; step <<= 1)
                        for (int ii = 0; ii < 32; ii += step << 1)
                            for (int jj = ii; jj < ii + step; jj++) {
                                float aa = tmp2[jj], bb = tmp2[jj + step];
                                tmp2[jj] = aa + bb; tmp2[jj + step] = aa - bb;
                            }
                    const float norm = 1.0f / 5.656854f;
                    for (int ii = 0; ii < 32; ii++)
                        v_f32[hkv_block + ii] = tmp2[ii] * norm * tq3_signs[ii] * sc;
                }
            }
        } else {
            /* FP16: SIMD-accelerated conversion */
            const uint16_t *v16 = (const uint16_t *)vt;
            int d = 0;
            for (; d + 16 <= head_dim; d += 16) {
                __m512 vf = fp16x16_to_fp32_inline(v16 + d);
                _mm512_storeu_ps(v_f32 + d, vf);
            }
            for (; d < head_dim; d++) v_f32[d] = fp16_to_fp32(v16[d]);
        }

        for (int g = 0; g < kv_mul; g++) {
            const float *qg = ctx->q + (first_qh + g) * head_dim;
            float score = 0.0f;

            /* K.dot.Q */
            {
                __m512 s = _mm512_setzero_ps();
                int d = 0;
                for (; d + 16 <= head_dim; d += 16) {
                    __m512 kf = _mm512_loadu_ps(k_f32 + d);
                    __m512 qf = _mm512_loadu_ps(qg + d);
                    s = _mm512_fmadd_ps(kf, qf, s);
                }
                score = _mm512_reduce_add_ps(s);
                for (; d < head_dim; d++)
                    score += k_f32[d] * qg[d];
            }
            score *= ctx->attn_scale;

            float *accg = acc[g];

            if (score > max_score[g]) {
                float correction = expf(max_score[g] - score);
                sum_exp[g] = sum_exp[g] * correction + 1.0f;
                __m512 cv = _mm512_set1_ps(correction);
                int d = 0;
                for (; d + 16 <= head_dim; d += 16) {
                    __m512 af = _mm512_loadu_ps(accg + d);
                    __m512 vf = _mm512_loadu_ps(v_f32 + d);
                    _mm512_storeu_ps(accg + d, _mm512_fmadd_ps(af, cv, vf));
                }
                for (; d < head_dim; d++)
                    accg[d] = fmaf(accg[d], correction, v_f32[d]);
                max_score[g] = score;
            } else {
                float w = expf(score - max_score[g]);
                sum_exp[g] += w;
                __m512 wv = _mm512_set1_ps(w);
                int d = 0;
                for (; d + 16 <= head_dim; d += 16) {
                    __m512 af = _mm512_loadu_ps(accg + d);
                    __m512 vf = _mm512_loadu_ps(v_f32 + d);
                    _mm512_storeu_ps(accg + d, _mm512_fmadd_ps(vf, wv, af));
                }
                for (; d < head_dim; d++)
                    accg[d] = fmaf(w, v_f32[d], accg[d]);
            }
        }
#else
        /* Fallback: per-Q-head processing (same as attn_core, no grouping benefit) */
        for (int g = 0; g < kv_mul; g++) {
            const float *qg = ctx->q + (first_qh + g) * head_dim;
            float score;
            if (ctx->kv_type_k == KV_CACHE_Q8_0) score = vec_dot_q8_0_f32(kt, qg, head_dim);
            else if (ctx->kv_type_k == KV_CACHE_Q4_0) score = vec_dot_q4_0_f32(kt, qg, head_dim);
            else if (ctx->kv_type_k == KV_CACHE_TQ3) {
                float k_f32_local[256];
                memset(k_f32_local, 0, (size_t)head_dim * sizeof(float));
                scale_add_tq3_f32(k_f32_local, 1.0f, kt, head_dim);
                score = 0;
                for (int d = 0; d < head_dim; d++) score += qg[d] * k_f32_local[d];
            }
            else if (ctx->kv_type_k == KV_CACHE_TQ4) {
                /* TQ4 K: use codebook-lookup dot product (Q is pre-rotated) */
                score = vec_dot_tq4_f32(kt, qg, head_dim);
            }
            else score = vec_dot_f16_f32(kt, qg, head_dim);
            score *= ctx->attn_scale;

            float *accg = acc[g];
            if (score > max_score[g]) {
                float correction = expf(max_score[g] - score);
                sum_exp[g] = sum_exp[g] * correction + 1.0f;
                if (ctx->kv_type_v == KV_CACHE_Q8_0) fma_scale_q8_0_f32(accg, correction, vt, head_dim);
                else if (ctx->kv_type_v == KV_CACHE_Q4_0) fma_scale_q4_0_f32(accg, correction, vt, head_dim);
                else if (ctx->kv_type_v == KV_CACHE_TQ3) fma_scale_tq3_f32(accg, correction, vt, head_dim);
                else if (ctx->kv_type_v == KV_CACHE_TQ4) fma_scale_tq4_f32(accg, correction, vt, head_dim);
                else {
                    const uint16_t *vt16 = (const uint16_t *)vt;
                    for (int d = 0; d < head_dim; d++) accg[d] = fmaf(accg[d], correction, fp16_to_fp32(vt16[d]));
                }
                max_score[g] = score;
            } else {
                float w = expf(score - max_score[g]);
                sum_exp[g] += w;
                if (ctx->kv_type_v == KV_CACHE_Q8_0) scale_add_q8_0_f32(accg, w, vt, head_dim);
                else if (ctx->kv_type_v == KV_CACHE_Q4_0) scale_add_q4_0_f32(accg, w, vt, head_dim);
                else if (ctx->kv_type_v == KV_CACHE_TQ3) scale_add_tq3_f32(accg, w, vt, head_dim);
                else if (ctx->kv_type_v == KV_CACHE_TQ4) scale_add_tq4_f32(accg, w, vt, head_dim);
                else {
                    const uint16_t *vt16 = (const uint16_t *)vt;
                    for (int d = 0; d < head_dim; d++) accg[d] = fmaf(w, fp16_to_fp32(vt16[d]), accg[d]);
                }
            }
        }
#endif
    }

    /* Normalize and write output */
    for (int g = 0; g < kv_mul; g++) {
        float inv_sum = 1.0f / sum_exp[g];
        float *accg = acc[g];
        float *xbhg = ctx->xb + (first_qh + g) * head_dim;
#ifdef PICOLM_AVX512
        { __m512 inv = _mm512_set1_ps(inv_sum); int d = 0;
          for (; d + 16 <= head_dim; d += 16) { __m512 af = _mm512_loadu_ps(accg + d); _mm512_storeu_ps(xbhg + d, _mm512_mul_ps(af, inv)); }
          for (; d < head_dim; d++) xbhg[d] = accg[d] * inv_sum; }
#else
        for (int d = 0; d < head_dim; d++) xbhg[d] = accg[d] * inv_sum;
#endif
    }
}

/* ---- MoE Forward Pass ---- */

static void prefill_attn_task(int flat_idx, void *ctx_ptr) {
    prefill_attn_ctx_t *ctx = (prefill_attn_ctx_t *)ctx_ptr;
    int bi = flat_idx / ctx->n_heads;
    int h  = flat_idx % ctx->n_heads;
    int pos = ctx->start_pos + bi;
    int kv_h = h / ctx->kv_mul;
    const float *qh = ctx->q_batch + (size_t)bi * ctx->n_heads * ctx->head_dim + h * ctx->head_dim;
    float *xbh = ctx->xb_batch + (size_t)bi * ctx->xb_stride + h * ctx->head_dim;

    attn_core(xbh, qh, kv_h, pos, ctx->kcache, ctx->vcache,
              ctx->kv_type_k, ctx->kv_type_v,
              ctx->kv_row_size_k, ctx->kv_row_size_v,
              ctx->kv_head_stride_k, ctx->kv_head_stride_v,
              ctx->head_dim, ctx->attn_scale, ctx->n_swa);
}

/* Dequantize one TQ3/TQ4 row of a head into F32.
 * inv_wht=1 (what every caller here uses) undoes the sign-randomized WHT
 * applied at quantize time, so the result lives in the original head space
 * and the score is a plain dot product with an unrotated query. This is
 * equivalent to keeping K rotated and rotating Q instead (verified to 4e-7),
 * but avoids touching the query. */
static void ad_deq_tq_row(const uint8_t *src, float *dst, int hd, int bits4, int inv_wht) {
    const int bsz = bits4 ? (int)sizeof(block_tq4) : (int)sizeof(block_tq3);
    for (int b0 = 0; b0 < hd; b0 += 32) {
        const uint8_t *blk = src + (size_t)(b0 / 32) * bsz;
        float sc, rot[32];
        if (bits4) {
            const block_tq4 *bl = (const block_tq4 *)blk; sc = fp16_to_fp32(bl->d);
            for (int gg = 0; gg < 4; gg++) { uint8_t ix[8]; tq4_unpack_4bit_8(ix, bl->qs + gg * 4);
                for (int kk = 0; kk < 8; kk++) rot[gg * 8 + kk] = tq4_codebook[ix[kk]]; }
        } else {
            const block_tq3 *bl = (const block_tq3 *)blk; sc = fp16_to_fp32(bl->d);
            for (int gg = 0; gg < 4; gg++) { uint8_t ix[8]; tq3_unpack_3bit_8(ix, bl->qs + gg * 3);
                for (int kk = 0; kk < 8; kk++) rot[gg * 8 + kk] = tq3_codebook[ix[kk]]; }
        }
        if (!inv_wht) { for (int ii = 0; ii < 32; ii++) dst[b0 + ii] = rot[ii] * sc; continue; }
        for (int step = 1; step < 32; step <<= 1)
            for (int ii = 0; ii < 32; ii += step << 1)
                for (int jj = ii; jj < ii + step; jj++) {
                    float aa = rot[jj], bb = rot[jj + step];
                    rot[jj] = aa + bb; rot[jj + step] = aa - bb;
                }
        const float norm = 1.0f / 5.656854f;
        for (int ii = 0; ii < 32; ii++) dst[b0 + ii] = rot[ii] * norm * tq3_signs[ii] * sc;
    }
}
/* GQA-grouped prefill attention task: processes all kv_mul Q heads for one
 * (token, kv_head) pair. This reduces KV cache reads by kv_mul compared to
 * dispatching per-Q-head tasks (prefill_attn_task), since the KV cache scan
 * is done once per KV head instead of once per Q head.
 *
 * Task index = bi * n_kv_heads + kv_h (token-major for L2 locality of Q rows). */
static void prefill_attn_task_grouped(int flat_idx, void *ctx_ptr) {
    prefill_attn_ctx_t *ctx = (prefill_attn_ctx_t *)ctx_ptr;
    int bi = flat_idx / ctx->n_kv_heads;
    int kv_h = flat_idx % ctx->n_kv_heads;
    int pos = ctx->start_pos + bi;
    int kv_mul = ctx->kv_mul;
    int head_dim = ctx->head_dim;
    const float *q_base = ctx->q_batch + (size_t)bi * ctx->n_heads * head_dim
                        + kv_h * kv_mul * head_dim;
    float *xb_base = ctx->xb_batch + (size_t)bi * ctx->xb_stride
                   + kv_h * kv_mul * head_dim;

    /* Per-Q-head online-softmax state */
    assert(kv_mul <= 16 && head_dim <= 256);
    float max_score[16], sum_exp[16];
    for (int g = 0; g < kv_mul; g++) { max_score[g] = -1e30f; sum_exp[g] = 0.0f; }
    float acc[16][256];
    memset(acc, 0, sizeof(acc));

    /* Sliding window */
    int t_start = (ctx->n_swa > 0) ? (pos - ctx->n_swa + 1) : 0;
    if (t_start < 0) t_start = 0;

    for (int t = t_start; t <= pos; t++) {
        const uint8_t *kt = ctx->kcache + (size_t)t * ctx->kv_row_size_k
                          + kv_h * ctx->kv_head_stride_k;
        const uint8_t *vt = ctx->vcache + (size_t)t * ctx->kv_row_size_v
                          + kv_h * ctx->kv_head_stride_v;

        /* Compute scores for all kv_mul Q heads against this K position */
        float score[16];
        for (int g = 0; g < kv_mul; g++) {
            const float *qh = q_base + g * head_dim;
            if (ctx->kv_type_k == KV_CACHE_Q8_0)
                score[g] = vec_dot_q8_0_f32(kt, qh, head_dim);
            else if (ctx->kv_type_k == KV_CACHE_Q4_0)
                score[g] = vec_dot_q4_0_f32(kt, qh, head_dim);
            else if (ctx->kv_type_k == KV_CACHE_TQ3 || ctx->kv_type_k == KV_CACHE_TQ4) {
                /* TQ caches store K WHT-rotated. Dequantize with the inverse
                 * WHT so the score is a plain dot in head space (matches the
                 * tiled path, which packs the tile the same way). */
                float kf[256];
                ad_deq_tq_row(kt, kf, head_dim,
                              ctx->kv_type_k == KV_CACHE_TQ4, 1);
                float acc = 0.0f;
                for (int d = 0; d < head_dim; d++) acc += qh[d] * kf[d];
                score[g] = acc;
            }
            else
                score[g] = vec_dot_f16_f32(kt, qh, head_dim);
            score[g] *= ctx->attn_scale;
        }

        /* Online softmax update for all kv_mul heads */
        for (int g = 0; g < kv_mul; g++) {
            float *accg = acc[g];
            const float *qh = q_base + g * head_dim;
            if (score[g] > max_score[g]) {
                float correction = expf(max_score[g] - score[g]);
                sum_exp[g] = sum_exp[g] * correction + 1.0f;
                /* Rescale acc and add V */
                if (ctx->kv_type_v == KV_CACHE_F16) {
                    const uint16_t *vt16 = (const uint16_t *)vt;
#ifdef PICOLM_AVX512
                    { __m512 cv = _mm512_set1_ps(correction); int d = 0;
                      for (; d + 15 < head_dim; d += 16) {
                          __m512 vf = fp16x16_to_fp32_inline(vt16 + d);
                          __m512 af = _mm512_loadu_ps(accg + d);
                          _mm512_storeu_ps(accg + d, _mm512_fmadd_ps(af, cv, vf));
                      }
                      for (; d < head_dim; d++) accg[d] = fmaf(accg[d], correction, fp16_to_fp32(vt16[d])); }
#elif defined(PICOLM_AVX2) && defined(__F16C__)
                    { __m256 cv = _mm256_set1_ps(correction); int d = 0;
                      for (; d + 7 < head_dim; d += 8) {
                          __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt16 + d)));
                          __m256 af = _mm256_loadu_ps(accg + d);
                          _mm256_storeu_ps(accg + d, _mm256_fmadd_ps(af, cv, vf));
                      }
                      for (; d < head_dim; d++) accg[d] = fmaf(accg[d], correction, fp16_to_fp32(vt16[d])); }
#elif defined(PICOLM_AVX) && defined(__F16C__) && defined(PICOLM_FMA)
                    { __m128 cv = _mm_set1_ps(correction); int d = 0;
                      for (; d + 7 < head_dim; d += 8) {
                          __m128 vf = _mm_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt16 + d)));
                          __m128 af = _mm_loadu_ps(accg + d);
                          _mm_storeu_ps(accg + d, _mm_fmadd_ps(af, cv, vf));
                      }
                      for (; d < head_dim; d++) accg[d] = fmaf(accg[d], correction, fp16_to_fp32(vt16[d])); }
#else
                    for (int d = 0; d < head_dim; d++) accg[d] = fmaf(accg[d], correction, fp16_to_fp32(((const uint16_t *)vt)[d]));
#endif
                } else {
                    /* Quantized V: use scale_add with correction */
                    for (int d = 0; d < head_dim; d++) accg[d] *= correction;
                    /* Add V contribution */
                    if (ctx->kv_type_v == KV_CACHE_Q8_0) {
                        fma_scale_q8_0_f32(accg, 1.0f, vt, head_dim);
                    } else if (ctx->kv_type_v == KV_CACHE_Q4_0) {
                        fma_scale_q4_0_f32(accg, 1.0f, vt, head_dim);
                    } else if (ctx->kv_type_v == KV_CACHE_TQ3 || ctx->kv_type_v == KV_CACHE_TQ4) {
                        float vf[256];
                        ad_deq_tq_row(vt, vf, head_dim,
                                      ctx->kv_type_v == KV_CACHE_TQ4, 1);
                        for (int d = 0; d < head_dim; d++) accg[d] += vf[d];
                    } else {
                        for (int d = 0; d < head_dim; d++) accg[d] += fp16_to_fp32(((const uint16_t *)vt)[d]);
                    }
                }
                max_score[g] = score[g];
            } else {
                float w = expf(score[g] - max_score[g]);
                sum_exp[g] += w;
                if (ctx->kv_type_v == KV_CACHE_F16) {
                    const uint16_t *vt16 = (const uint16_t *)vt;
#ifdef PICOLM_AVX512
                    { __m512 wv = _mm512_set1_ps(w); int d = 0;
                      for (; d + 15 < head_dim; d += 16) {
                          __m512 vf = fp16x16_to_fp32_inline(vt16 + d);
                          __m512 af = _mm512_loadu_ps(accg + d);
                          _mm512_storeu_ps(accg + d, _mm512_fmadd_ps(vf, wv, af));
                      }
                      for (; d < head_dim; d++) accg[d] = fmaf(w, fp16_to_fp32(vt16[d]), accg[d]); }
#elif defined(PICOLM_AVX2) && defined(__F16C__)
                    { __m256 wv = _mm256_set1_ps(w); int d = 0;
                      for (; d + 7 < head_dim; d += 8) {
                          __m256 vf = _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt16 + d)));
                          __m256 af = _mm256_loadu_ps(accg + d);
                          _mm256_storeu_ps(accg + d, _mm256_fmadd_ps(vf, wv, af));
                      }
                      for (; d < head_dim; d++) accg[d] = fmaf(w, fp16_to_fp32(vt16[d]), accg[d]); }
#elif defined(PICOLM_AVX) && defined(__F16C__) && defined(PICOLM_FMA)
                    { __m128 wv = _mm_set1_ps(w); int d = 0;
                      for (; d + 7 < head_dim; d += 8) {
                          __m128 vf = _mm_cvtph_ps(_mm_loadu_si128((const __m128i *)(vt16 + d)));
                          __m128 af = _mm_loadu_ps(accg + d);
                          _mm_storeu_ps(accg + d, _mm_fmadd_ps(vf, wv, af));
                      }
                      for (; d < head_dim; d++) accg[d] = fmaf(w, fp16_to_fp32(vt16[d]), accg[d]); }
#else
                    for (int d = 0; d < head_dim; d++) accg[d] = fmaf(w, fp16_to_fp32(((const uint16_t *)vt)[d]), accg[d]);
#endif
                } else {
                    if (ctx->kv_type_v == KV_CACHE_Q8_0) {
                        scale_add_q8_0_f32(accg, w, vt, head_dim);
                    } else if (ctx->kv_type_v == KV_CACHE_Q4_0) {
                        scale_add_q4_0_f32(accg, w, vt, head_dim);
                    } else if (ctx->kv_type_v == KV_CACHE_TQ3 || ctx->kv_type_v == KV_CACHE_TQ4) {
                        float vf[256];
                        ad_deq_tq_row(vt, vf, head_dim,
                                      ctx->kv_type_v == KV_CACHE_TQ4, 1);
                        for (int d = 0; d < head_dim; d++) accg[d] += w * vf[d];
                    } else {
                        for (int d = 0; d < head_dim; d++) accg[d] += w * fp16_to_fp32(((const uint16_t *)vt)[d]);
                    }
                }
            }
        }
    }

    /* Normalize and write output for all kv_mul Q heads */
    for (int g = 0; g < kv_mul; g++) {
        float inv_sum = 1.0f / sum_exp[g];
        float *accg = acc[g];
        float *out = xb_base + g * head_dim;
#ifdef PICOLM_AVX512
        { __m512 inv = _mm512_set1_ps(inv_sum); int d = 0;
          for (; d + 15 < head_dim; d += 16) { __m512 af = _mm512_loadu_ps(accg + d); _mm512_storeu_ps(out + d, _mm512_mul_ps(af, inv)); }
          for (; d < head_dim; d++) out[d] = accg[d] * inv_sum; }
#elif defined(PICOLM_AVX2)
        { __m256 inv = _mm256_set1_ps(inv_sum); int d = 0;
          for (; d + 7 < head_dim; d += 8) { __m256 af = _mm256_loadu_ps(accg + d); _mm256_storeu_ps(out + d, _mm256_mul_ps(af, inv)); }
          for (; d < head_dim; d++) out[d] = accg[d] * inv_sum; }
#elif defined(PICOLM_AVX)
        { __m128 inv = _mm_set1_ps(inv_sum); int d = 0;
          for (; d + 3 < head_dim; d += 4) { __m128 af = _mm_loadu_ps(accg + d); _mm_storeu_ps(out + d, _mm_mul_ps(af, inv)); }
          for (; d < head_dim; d++) out[d] = accg[d] * inv_sum; }
#else
        for (int d = 0; d < head_dim; d++) out[d] = accg[d] * inv_sum;
#endif
    }
}

/* TODO: The grouped path above is the fallback when the tiled gate rejects
 * (high thread count + small batch, or non-F16 KV cache). Its V-accumulation
 * loops (acc += w * V) and fp16 dequant are scalar on everything except
 * AVX-512, making it 8-13x slower than the tiled path on AVX2/AVX/NEON.
 *
 * The tiled gate (ATTN_TILED_MIN_TOKENS + ATTN_TILED_EFF_FACTOR) is designed
 * to avoid the grouped path at realistic thread counts. On a 24-core machine
 * with Fimbulvetr2 (8 kv_heads), 44-token prompts still hit tiled because
 * 3 * 8 = 24 >= 24 threads. At 48+ physical cores the gate falls back.
 *
 * Future optimization opportunities (only impactful for 48+ core machines or
 * non-F16 KV cache):
 *   1. Add AVX2/NEON V-accumulation to prefill_attn_task_grouped, matching
 *      the existing simd paths in attn_core() (lines ~100-190). The F16
 *      case needs fp16x8_to_fp32_inline (AVX2) or vcvt_f32_f16 (NEON).
 *   2. Vectorize the normalization loop at the end (currently scalar on
 *      non-AVX512, unlike attn_core which has AVX/NEON/SSE2 paths).
 *   3. Consider a batched grouped variant that processes multiple KV
 *      positions at once, amortizing the fp16 dequant across a tile.
 *   4. At very long context (4k+ tokens) the tiled path dominates anyway,
 *      so these optimizations primarily benefit short-prompt, many-core
 *      decode workloads. */

/* Tiled attention: tile size in KV positions */
#define ATTN_TILE 64

/* The tiled path keeps scores in the log2 domain (Q is pre-scaled by
 * attn_scale * log2(e)), so softmax weights are 2^(s - M): this removes the
 * x*log2(e) multiply and the ln2 range-reduction step from the exp kernel.
 * M, S and acc are internally consistent in that domain; acc/S is unchanged. */
#define ATTN_LOG2E 1.4426950408889634f

/* Degree-6 minimax for 2^r on [-0.5, 0.5] with c0 == 1 exactly (so the row
 * max, x == 0, gets weight exactly 1.0). Max rel error 7.9e-8 (1.3 ulp) with
 * FMA Horner evaluation. Shared by the AVX-512 / AVX2 / NEON kernels. */
#define ATTN_EXP2_C6 1.535336196e-04f
#define ATTN_EXP2_C5 1.339887502e-03f
#define ATTN_EXP2_C4 9.618436918e-03f
#define ATTN_EXP2_C3 5.550332367e-02f
#define ATTN_EXP2_C2 2.402264774e-01f
#define ATTN_EXP2_C1 6.931471825e-01f
/* Below this the weight is forced to exactly 0. The clamp is REQUIRED: 2^x for
 * x < -126 is denormal, which is ~29x slower on vscalefps (measured) and is
 * not representable by the integer-exponent construction used on AVX2/NEON. */
#define ATTN_EXP2_LO (-125.0f)

#if defined(PICOLM_AVX) && !defined(PICOLM_AVX512)
static inline float attn_hmax256(__m256 v) {
    __m128 m = _mm_max_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_max_ps(m, _mm_movehl_ps(m, m));
    m = _mm_max_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
static inline float attn_hsum256(__m256 v) {
    __m128 m = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    m = _mm_add_ps(m, _mm_movehl_ps(m, m));
    m = _mm_add_ss(m, _mm_shuffle_ps(m, m, 1));
    return _mm_cvtss_f32(m);
}
#endif

/* ================================================================
 * Blocked decode attention + CPU split-KV (flash-decoding)
 *
 * Replaces the per-position scalar online softmax of attention_group_ref():
 *   1. Score AD_B positions for all kv_mul Q heads of one KV head
 *      (K row converted once, FMA'd against every Q head; two positions
 *      in flight to hide FMA latency).
 *   2. One block max + one rescale per head per block (instead of a
 *      branch + scalar expf + possible accumulator rescale per position);
 *      weights come from the vector exp2 polynomial used by the tiled
 *      prefill path. Q is pre-scaled by attn_scale*log2(e).
 *   3. V accumulation with the accumulators held in registers across the
 *      whole block (no acc load/store per position), V row converted once
 *      and used by all kv_mul heads.
 * Positions can be split across threads (attention_decode) when there are
 * more threads than KV heads; partial (m, l, acc) are merged exactly.
 *
 * Supported: AVX-512, or AVX2+FMA+F16C, head_dim % lane-width == 0,
 * head_dim <= 256, kv_mul <= 16 (in subgroups of <= 8; see ad_chunk()).
 * Anything else uses attention_group_ref().
 * All KV cache types are supported (non-F16 rows are dequantized to F32
 * with the same routines as the reference AVX-512 path).
 * ================================================================ */
#if defined(PICOLM_AVX512) || (defined(PICOLM_AVX2) && defined(__FMA__) && defined(__F16C__)) \
    || defined(PICOLM_NEON_AARCH64)
#define AD_SIMD 1
/* Block size: multiple of the lane width and of the 2-position unroll. */
#ifdef PICOLM_NEON_AARCH64
#define AD_B 32
#else
#define AD_B 32                     /* positions per block (multiple of lane width) */
#endif
#ifdef PICOLM_AVX512
#define AD_W 16
#define AD_MAX_HD_LANES 256
typedef __m512 adv;
#define AD_LOAD(p)      _mm512_loadu_ps(p)
#define AD_STORE(p, v)  _mm512_storeu_ps((p), (v))
#define AD_SET1(x)      _mm512_set1_ps(x)
#define AD_ZERO()       _mm512_setzero_ps()
#define AD_FMA(a, b, c) _mm512_fmadd_ps((a), (b), (c))
#define AD_MUL(a, b)    _mm512_mul_ps((a), (b))
#define AD_ADD(a, b)    _mm512_add_ps((a), (b))
#define AD_RSUM(v)      _mm512_reduce_add_ps(v)
#define AD_CVT16(p)     _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(p)))
#elif defined(PICOLM_NEON_AARCH64)
/* AArch64 NEON: 4-wide f32 lanes; F16->F32 via vcvt_f32_f16. vfmaq_f32 is
 * always available (mutiply-add), and vaddvq_f32 is the AArch64 reduction. */
#define AD_W 4
#define AD_MAX_HD_LANES 256
typedef float32x4_t adv;
#define AD_LOAD(p)      vld1q_f32(p)
#define AD_STORE(p, v)  vst1q_f32((p), (v))
#define AD_SET1(x)      vdupq_n_f32(x)
#define AD_ZERO()       vdupq_n_f32(0.0f)
#define AD_FMA(a, b, c) vfmaq_f32((c), (a), (b))
#define AD_MUL(a, b)    vmulq_f32((a), (b))
#define AD_ADD(a, b)    vaddq_f32((a), (b))
#define AD_RSUM(v)      vaddvq_f32(v)
#define AD_CVT16(p)     vcvt_f32_f16(vld1_f16((const float16_t *)(p)))
#else
#define AD_W 8
typedef __m256 adv;
#define AD_LOAD(p)      _mm256_loadu_ps(p)
#define AD_STORE(p, v)  _mm256_storeu_ps((p), (v))
#define AD_SET1(x)      _mm256_set1_ps(x)
#define AD_ZERO()       _mm256_setzero_ps()
#if defined(__FMA__)
#define AD_FMA(a, b, c) _mm256_fmadd_ps((a), (b), (c))
#else
#define AD_FMA(a, b, c) _mm256_add_ps(_mm256_mul_ps((a), (b)), (c))
#endif
#define AD_MUL(a, b)    _mm256_mul_ps((a), (b))
#define AD_ADD(a, b)    _mm256_add_ps((a), (b))
#define AD_RSUM(v)      attn_hsum256(v)
#define AD_CVT16(p)     _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(p)))
#endif

#define AD_LOG2E 1.44269504088896341f
#define AD_MIN_SPLIT_CHUNK 256      /* min positions per split-KV chunk */

static int ad_use_ref = 0;          /* PICOLM_ATTN_DECODE=ref */

/* Split-KV flash decoding splits the position range into S chunks, where S is
 * derived from tensor_get_n_threads(), then merges the S partial softmax
 * states in chunk order. Different S => a different summation tree => a
 * different rounded result, i.e. the decoded logits (and therefore the sampled
 * tokens at a fixed -s seed) change with -j.
 *
 * This used to be the default, was turned OFF in 40ee065 because of that
 * -j sensitivity ("reproducibility across thread counts is a hard contract"),
 * and is ON again by default: decode attention throughput matters more than
 * bit-reproducibility across thread counts. The trade-off is real and
 * deliberate, so if you are bisecting, comparing against another engine, or
 * chasing a token-level difference, pin the thread count (-j) -- or set
 * PICOLM_ATTN_SPLIT=0 to get the single-chunk path back. */
static int ad_split_on = 1;         /* PICOLM_ATTN_SPLIT=0 disables split-KV */
static int ad_min_chunk = AD_MIN_SPLIT_CHUNK;
static int ad_prefetch = 1;         /* PICOLM_ATTN_PF=0 disables sw prefetch */

/* env vars are read ONCE, lazily, on first use.
 *
 * This used to be a PICOLM_CONSTRUCTOR (__attribute__((constructor))) reading
 * getenv() before main(). That attribute is a GCC extension which quant.h
 * compiles out on MSVC and on old GCC (< 4: Mac OS X Tiger, OSF/1), so on
 * those targets the function was defined but never called -- the env vars were
 * silently ignored and every setting kept its compiled-in default. Harmless
 * while split-KV was opt-in (the flag just did nothing), but a default that
 * silently does not apply on half the supported platforms is not acceptable,
 * so resolve on first use like every other PICOLM_* getter in the tree. */
static int ad_env_done = 0;
static void ad_env_register(void) {
    if (ad_env_done) return;
    ad_env_done = 1;
    const char *e;
    if ((e = getenv("PICOLM_ATTN_DECODE")) && !strcmp(e, "ref")) ad_use_ref = 1;
    if ((e = getenv("PICOLM_ATTN_SPLIT"))) ad_split_on = atoi(e) != 0;
    if ((e = getenv("PICOLM_ATTN_SPLIT_AGGRESSIVE"))) ad_split_on = atoi(e) != 0;
    if ((e = getenv("PICOLM_ATTN_SPLIT_MIN")) && atoi(e) > 0) ad_min_chunk = atoi(e);
    if ((e = getenv("PICOLM_ATTN_PF"))) ad_prefetch = atoi(e) != 0;
}

static void ad_deq_row(int type, int is_k, const uint8_t *src, float *dst, int hd) {
    switch (type) {
    case KV_CACHE_Q8_0: dequantize_row_q8_0(src, dst, hd); break;
    case KV_CACHE_Q4_0: dequantize_row_q4_0(src, dst, hd); break;
    case KV_CACHE_TQ3:  ad_deq_tq_row(src, dst, hd, 0, 1); break;
    case KV_CACHE_TQ4:  ad_deq_tq_row(src, dst, hd, 1, is_k ? 0 : 1); break;
    default: {
        const uint16_t *p = (const uint16_t *)src; int d = 0;
        for (; d + AD_W <= hd; d += AD_W) AD_STORE(dst + d, AD_CVT16(p + d));
        for (; d < hd; d++) dst[d] = fp16_to_fp32(p[d]);
    }
    }
}

/* Vector exp2 over one padded score row (AD_B entries): s[i] = 2^(s[i]-m),
 * lanes below ATTN_EXP2_LO (incl. the -1e30 padding) become exactly 0.
 * Returns the row sum. Same polynomial as the tiled prefill kernel. */
static inline float ad_exp2_row(float *s, float m) {
#ifdef PICOLM_AVX512
    __m512 vm = _mm512_set1_ps(m), vsum = _mm512_setzero_ps();
    const __m512 vlo = _mm512_set1_ps(ATTN_EXP2_LO);
    for (int j = 0; j < AD_B; j += 16) {
        __m512 x = _mm512_sub_ps(_mm512_loadu_ps(s + j), vm);
        __mmask16 valid = _mm512_cmp_ps_mask(x, vlo, _CMP_GE_OQ);
        x = _mm512_max_ps(x, vlo);
        __m512 rn = _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m512 r = _mm512_sub_ps(x, rn);
        __m512 p = _mm512_set1_ps(ATTN_EXP2_C6);
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(ATTN_EXP2_C5));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(ATTN_EXP2_C4));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(ATTN_EXP2_C3));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(ATTN_EXP2_C2));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(ATTN_EXP2_C1));
        p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
        __m512 pow2 = _mm512_castsi512_ps(_mm512_slli_epi32(
            _mm512_add_epi32(_mm512_cvtps_epi32(rn), _mm512_set1_epi32(127)), 23));
        __m512 res = _mm512_maskz_mul_ps(valid, p, pow2);
        _mm512_storeu_ps(s + j, res);
        vsum = _mm512_add_ps(vsum, res);
    }
    return _mm512_reduce_add_ps(vsum);
#elif defined(PICOLM_NEON_AARCH64)
    float32x4_t vm = vdupq_n_f32(m), vsum = vdupq_n_f32(0.0f);
    const float32x4_t vlo = vdupq_n_f32(ATTN_EXP2_LO);
    const int32x4_t v127 = vdupq_n_s32(127);
    for (int j = 0; j < AD_B; j += 4) {
        float32x4_t x = vsubq_f32(vld1q_f32(s + j), vm);
        uint32x4_t valid = vcgeq_f32(x, vlo);
        x = vmaxq_f32(x, vlo);
        float32x4_t rn = vrndnq_f32(x);
        float32x4_t r = vsubq_f32(x, rn);
        float32x4_t p = vdupq_n_f32(ATTN_EXP2_C6);
        p = vfmaq_f32(vdupq_n_f32(ATTN_EXP2_C5), p, r);
        p = vfmaq_f32(vdupq_n_f32(ATTN_EXP2_C4), p, r);
        p = vfmaq_f32(vdupq_n_f32(ATTN_EXP2_C3), p, r);
        p = vfmaq_f32(vdupq_n_f32(ATTN_EXP2_C2), p, r);
        p = vfmaq_f32(vdupq_n_f32(ATTN_EXP2_C1), p, r);
        p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
        int32x4_t ni = vcvtnq_s32_f32(rn);
        float32x4_t pow2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, v127), 23));
        float32x4_t res = vreinterpretq_f32_u32(
            vandq_u32(vreinterpretq_u32_f32(vmulq_f32(p, pow2)), valid));
        vst1q_f32(s + j, res);
        vsum = vaddq_f32(vsum, res);
    }
    return vaddvq_f32(vsum);
#else
    __m256 vm = _mm256_set1_ps(m), vsum = _mm256_setzero_ps();
    const __m256 vlo = _mm256_set1_ps(ATTN_EXP2_LO);
    const __m256i v127 = _mm256_set1_epi32(127);
    for (int j = 0; j < AD_B; j += 8) {
        __m256 x = _mm256_sub_ps(_mm256_loadu_ps(s + j), vm);
        __m256 valid = _mm256_cmp_ps(x, vlo, _CMP_GE_OQ);
        x = _mm256_max_ps(x, vlo);
        __m256 rn = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        __m256 r = _mm256_sub_ps(x, rn);
        __m256 p = _mm256_set1_ps(ATTN_EXP2_C6);
        p = AD_FMA(p, r, _mm256_set1_ps(ATTN_EXP2_C5));
        p = AD_FMA(p, r, _mm256_set1_ps(ATTN_EXP2_C4));
        p = AD_FMA(p, r, _mm256_set1_ps(ATTN_EXP2_C3));
        p = AD_FMA(p, r, _mm256_set1_ps(ATTN_EXP2_C2));
        p = AD_FMA(p, r, _mm256_set1_ps(ATTN_EXP2_C1));
        p = AD_FMA(p, r, _mm256_set1_ps(1.0f));
        __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(
            _mm256_add_epi32(_mm256_cvtps_epi32(rn), v127), 23));
        __m256 res = _mm256_and_ps(_mm256_mul_ps(p, pow2), valid);
        _mm256_storeu_ps(s + j, res);
        vsum = _mm256_add_ps(vsum, res);
    }
    return attn_hsum256(vsum);
#endif
}
static inline float ad_max_row(const float *s) {
#ifdef PICOLM_AVX512
    __m512 v = _mm512_loadu_ps(s);
    for (int j = 16; j < AD_B; j += 16) v = _mm512_max_ps(v, _mm512_loadu_ps(s + j));
    return _mm512_reduce_max_ps(v);
#elif defined(PICOLM_NEON_AARCH64)
    float32x4_t v = vld1q_f32(s);
    for (int j = 4; j < AD_B; j += 4) v = vmaxq_f32(v, vld1q_f32(s + j));
    return vmaxvq_f32(v);
#else
    __m256 v = _mm256_loadu_ps(s);
    for (int j = 8; j < AD_B; j += 8) v = _mm256_max_ps(v, _mm256_loadu_ps(s + j));
    return attn_hmax256(v);
#endif
}

static inline void ad_prefetch_row(const uint8_t *p, size_t bytes) {
    for (size_t o = 0; o < bytes; o += 64) {
#if defined(_MSC_VER)
        _mm_prefetch((const char *)(p + o), _MM_HINT_T0);
#else
        __builtin_prefetch(p + o, 0, 3);
#endif
    }
}
/* Into L2 only (hint T1): uses the L2 queue instead of the ~10-12 L1 fill buffers,
 * so it can run much further ahead without stalling demand loads. */
static inline void ad_prefetch_row_l2(const uint8_t *p, size_t bytes) {
    for (size_t o = 0; o < bytes; o += 64) {
#if defined(_MSC_VER)
        _mm_prefetch((const char *)(p + o), _MM_HINT_T1);
#else
        __builtin_prefetch(p + o, 0, 2);
#endif
    }
}

/* Unroll hints for fixed-size loops. Empty on MSVC. */
#if defined(__clang__)
#define ATTN_UNROLL8 _Pragma("unroll 8")
#elif defined(__GNUC__)
#define ATTN_UNROLL8 _Pragma("GCC unroll 8")
#else
#define ATTN_UNROLL8
#endif

/* One KV head, positions [t0, t1). Writes the UNNORMALIZED result:
 * m_out[g] (log2-domain running max), l_out[g] (sum of weights relative to m),
 * acc_out[g*hd + d]. KVM / FAST are compile-time constants at the specialized
 * call sites (FAST = both caches F16, no dequant scratch needed). */
static inline PICOLM_ALWAYS_INLINE
void ad_chunk_impl(const attn_group_ctx_t *ctx, int kv_h, int t0, int t1,
                   float *m_out, float *l_out, float *acc_out,
                   const int KVM, const int FAST, const int GOFF) {
    const int hd = ctx->head_dim;
    const size_t row_k = ctx->kv_row_size_k, row_v = ctx->kv_row_size_v;
    const size_t hs_k = ctx->kv_head_stride_k, hs_v = ctx->kv_head_stride_v;
    const uint8_t *kbase = ctx->kcache + (size_t)kv_h * hs_k;
    const uint8_t *vbase = ctx->vcache + (size_t)kv_h * hs_v;
    const int first_qh = kv_h * ctx->kv_mul + GOFF;
    const int pf = ad_prefetch;
    float *acc = acc_out + (size_t)GOFF * hd; /* this subgroup's slice */

    float qs[8 * 256];
    PICOLM_ALIGNED(64) float s[8][AD_B];
    float kbuf[2 * 256];
    float vbuf[AD_B * 256];
    float corr[8], m[8], l[8];

    const float qscale = ctx->attn_scale * AD_LOG2E;
    ATTN_UNROLL8 for (int g = 0; g < KVM; g++) {
        const float *q = ctx->q + (size_t)(first_qh + g) * hd;
        for (int d = 0; d < hd; d++) qs[g * hd + d] = q[d] * qscale;
        m[g] = -1e30f; l[g] = 0.0f;
    }
    memset(acc, 0, (size_t)KVM * hd * sizeof(float));

    for (int t = t0; t < t1; t += AD_B) {
        const int n = (t1 - t < AD_B) ? (t1 - t) : AD_B;
        const uint8_t *kb = kbase + (size_t)t * row_k;
        const uint8_t *vb = vbase + (size_t)t * row_v;
        ATTN_UNROLL8 for (int g = 0; g < KVM; g++)
            for (int j = n; j < AD_B; j++) s[g][j] = -1e30f;

        /* ---- pass 1: scores s[g][i] (log2 domain) ---- */
        int i = 0;
        for (; i < n; i += 2) {
            const int two = (i + 1 < n);
            if (pf) {
                /* V row of this block is needed in pass 2; K row of next block soon. */
                ad_prefetch_row(vb + (size_t)i * row_v, hs_v);
                if (two) ad_prefetch_row(vb + (size_t)(i + 1) * row_v, hs_v);
                ad_prefetch_row(kb + (size_t)(i + AD_B) * row_k, hs_k);
                if (two) ad_prefetch_row(kb + (size_t)(i + 1 + AD_B) * row_k, hs_k);
            }
            const uint8_t *k0 = kb + (size_t)i * row_k;
            const uint8_t *k1 = two ? kb + (size_t)(i + 1) * row_k : k0;
            const float *kf0 = NULL, *kf1 = NULL;
            if (!FAST) {
                ad_deq_row(ctx->kv_type_k, 1, k0, kbuf, hd); kf0 = kbuf;
                if (two) { ad_deq_row(ctx->kv_type_k, 1, k1, kbuf + 256, hd); kf1 = kbuf + 256; }
                else kf1 = kf0;
            }
            adv a0[8], a1[8];
            ATTN_UNROLL8 for (int g = 0; g < KVM; g++) { a0[g] = AD_ZERO(); a1[g] = AD_ZERO(); }
            for (int d = 0; d < hd; d += AD_W) {
                adv x0, x1;
                if (FAST) { x0 = AD_CVT16((const uint16_t *)k0 + d); x1 = AD_CVT16((const uint16_t *)k1 + d); }
                else      { x0 = AD_LOAD(kf0 + d);                   x1 = AD_LOAD(kf1 + d); }
                ATTN_UNROLL8 for (int g = 0; g < KVM; g++) {
                    adv q = AD_LOAD(qs + g * hd + d);
                    a0[g] = AD_FMA(x0, q, a0[g]);
                    a1[g] = AD_FMA(x1, q, a1[g]);
                }
            }
            ATTN_UNROLL8 for (int g = 0; g < KVM; g++) {
                s[g][i] = AD_RSUM(a0[g]);
                if (two) s[g][i + 1] = AD_RSUM(a1[g]);
            }
        }

        /* ---- block softmax: one max / one rescale factor per head ---- */
        ATTN_UNROLL8 for (int g = 0; g < KVM; g++) {
            float bm = ad_max_row(s[g]);
            float c = 1.0f, nm = m[g];
            if (bm > m[g]) { c = (m[g] < -1e29f) ? 0.0f : exp2f(m[g] - bm); nm = bm; }
            corr[g] = c; m[g] = nm;
            l[g] = l[g] * c + ad_exp2_row(s[g], nm);
        }

        /* ---- pass 2: acc[g] = corr[g]*acc[g] + sum_i w[g][i] * V[i] ---- */
        if (!FAST)
            for (int j = 0; j < n; j++)
                ad_deq_row(ctx->kv_type_v, 0, vb + (size_t)j * row_v, vbuf + (size_t)j * hd, hd);
        for (int d = 0; d < hd; d += AD_W) {
            adv a0[8], a1[8];
            ATTN_UNROLL8 for (int g = 0; g < KVM; g++) {
                a0[g] = AD_MUL(AD_LOAD(acc + g * hd + d), AD_SET1(corr[g]));
                a1[g] = AD_ZERO();
            }
            int j = 0;
            for (; j + 1 < n; j += 2) {
                adv v0, v1;
                if (FAST) {
                    v0 = AD_CVT16((const uint16_t *)(vb + (size_t)j * row_v) + d);
                    v1 = AD_CVT16((const uint16_t *)(vb + (size_t)(j + 1) * row_v) + d);
                } else {
                    v0 = AD_LOAD(vbuf + (size_t)j * hd + d);
                    v1 = AD_LOAD(vbuf + (size_t)(j + 1) * hd + d);
                }
                ATTN_UNROLL8 for (int g = 0; g < KVM; g++) {
                    a0[g] = AD_FMA(AD_SET1(s[g][j]),     v0, a0[g]);
                    a1[g] = AD_FMA(AD_SET1(s[g][j + 1]), v1, a1[g]);
                }
            }
            if (j < n) {
                adv v0 = FAST ? AD_CVT16((const uint16_t *)(vb + (size_t)j * row_v) + d)
                              : AD_LOAD(vbuf + (size_t)j * hd + d);
                ATTN_UNROLL8 for (int g = 0; g < KVM; g++) a0[g] = AD_FMA(AD_SET1(s[g][j]), v0, a0[g]);
            }
            ATTN_UNROLL8 for (int g = 0; g < KVM; g++) AD_STORE(acc + g * hd + d, AD_ADD(a0[g], a1[g]));
        }
    }
    ATTN_UNROLL8 for (int g = 0; g < KVM; g++) { m_out[GOFF + g] = m[g]; l_out[GOFF + g] = l[g]; }
}

static void ad_chunk(const attn_group_ctx_t *ctx, int kv_h, int t0, int t1,
                     float *m, float *l, float *acc) {
    const int fast = (ctx->kv_type_k == KV_CACHE_F16 && ctx->kv_type_v == KV_CACHE_F16);
    /* kv_mul > 8 (e.g. Muse-Glimmer: 32 Q heads / 2 KV heads = 16): process
     * in subgroups of <= 8 Q heads, re-scanning the KV range per subgroup.
     * Keeping <= 8 accumulator vectors in flight bounds ZMM register
     * pressure (16 groups would need 32 accumulators and spill); the
     * extra KV pass is cheap next to the per-position scalar expf/dequant
     * of attention_group_ref() this path replaces. */
    if (ctx->kv_mul > 8) {
        if (fast) { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, 8, 1, 0); }
        else      { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, 8, 0, 0); }
        switch (ctx->kv_mul - 8) {
            case 1: if (fast) { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, 1, 1, 8); } else { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, 1, 0, 8); } break;
            case 2: if (fast) { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, 2, 1, 8); } else { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, 2, 0, 8); } break;
            case 4: if (fast) { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, 4, 1, 8); } else { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, 4, 0, 8); } break;
            case 8: if (fast) { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, 8, 1, 8); } else { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, 8, 0, 8); } break;
            default:
                if (fast) { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, ctx->kv_mul - 8, 1, 8); }
                else      { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, ctx->kv_mul - 8, 0, 8); }
                break;
        }
        return;
    }
#define AD_CASE(K) case K: { \
        if (fast) { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, K, 1, 0); } \
        else      { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, K, 0, 0); } \
        return; }
    switch (ctx->kv_mul) {
        AD_CASE(1) AD_CASE(2) AD_CASE(4) AD_CASE(8)
        default:
            if (fast) { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, ctx->kv_mul, 1, 0); }
            else      { ad_chunk_impl(ctx, kv_h, t0, t1, m, l, acc, ctx->kv_mul, 0, 0); }
    }
#undef AD_CASE
}

static void ad_env_register(void);

/* Entry point for every decision that depends on the AD_* env vars, so they are
 * resolved exactly once, before first use (they used to be read by a
 * PICOLM_CONSTRUCTOR, which MSVC and old GCC compile out). */
static inline int ad_supported(const attn_group_ctx_t *ctx) {
    ad_env_register();
    return !ad_use_ref && ctx->head_dim % AD_W == 0 && ctx->head_dim <= 256 &&
           ctx->kv_mul >= 1 && ctx->kv_mul <= 16;
}

static inline int ad_t_start(const attn_group_ctx_t *ctx) {
    int t = (ctx->n_swa > 0) ? (ctx->pos - ctx->n_swa + 1) : 0;
    return t < 0 ? 0 : t;
}

/* Single-chunk path for one KV head (no split): normalize and write xb. */
static void ad_group_full(int kv_h, const attn_group_ctx_t *ctx) {
    float m[16], l[16], acc[16 * 256];
    ad_chunk(ctx, kv_h, ad_t_start(ctx), ctx->pos + 1, m, l, acc);
    const int hd = ctx->head_dim;
    for (int g = 0; g < ctx->kv_mul; g++) {
        float inv = 1.0f / l[g];
        float *o = ctx->xb + (size_t)(kv_h * ctx->kv_mul + g) * hd;
        for (int d = 0; d < hd; d++) o[d] = acc[g * hd + d] * inv;
    }
}

typedef struct {
    const attn_group_ctx_t *g;
    int S, t_start, chunk_len;
    float *scratch; size_t stride;    /* per-task: m[kv_mul] l[kv_mul] acc[kv_mul*hd] */
} ad_split_ctx_t;

static void ad_split_task(int idx, void *p) {
    ad_split_ctx_t *sc = (ad_split_ctx_t *)p;
    const attn_group_ctx_t *ctx = sc->g;
    int kv_h = idx / sc->S, c = idx % sc->S;
    int t0 = sc->t_start + c * sc->chunk_len;
    int t1 = t0 + sc->chunk_len; if (t1 > ctx->pos + 1) t1 = ctx->pos + 1;
    float *base = sc->scratch + (size_t)idx * sc->stride;
    if (t0 >= t1) { for (int g = 0; g < ctx->kv_mul; g++) { base[g] = -1e30f; base[ctx->kv_mul + g] = 0.0f; } return; }
    ad_chunk(ctx, kv_h, t0, t1, base, base + ctx->kv_mul, base + 2 * ctx->kv_mul);
}

static PICOLM_TLS float *ad_scratch = NULL;
static PICOLM_TLS size_t ad_scratch_cap = 0;
#endif /* AD_SIMD */

/* Entry used by tensor_parallel_for over KV heads (also the GPT-2 path). */
void attention_group(int kv_head_idx, void *ctx_ptr) {
#ifdef AD_SIMD
    const attn_group_ctx_t *ctx = (const attn_group_ctx_t *)ctx_ptr;
    if (ad_supported(ctx)) { ad_group_full(kv_head_idx, ctx); return; }
#endif
    attention_group_ref(kv_head_idx, ctx_ptr);
}

/* Decode attention for all KV heads of one layer. Splits the position range
 * across threads when n_threads > n_kv_heads (long contexts), merging the
 * partial softmax states exactly (flash-decoding). */
void attention_decode(attn_group_ctx_t *ctx) {
#ifdef AD_SIMD
    if (ad_supported(ctx) && ad_split_on) {
        const int nk = ctx->n_kv_heads, nt = tensor_get_n_threads();
        const int t_start = ad_t_start(ctx), len = ctx->pos + 1 - t_start;
        int S = (nk > 0 && nt > nk) ? nt / nk : 1;
        if (S > len / ad_min_chunk) S = len / ad_min_chunk;
        if (S >= 2) {
            const int hd = ctx->head_dim, kvm = ctx->kv_mul;
            int chunk = (len + S - 1) / S;
            chunk = (chunk + AD_B - 1) / AD_B * AD_B;
            S = (len + chunk - 1) / chunk;      /* drop empty trailing chunks */
            if (S >= 2) {
                size_t stride = 2 * (size_t)kvm + (size_t)kvm * hd;
                size_t need = stride * (size_t)nk * S;
                if (need > ad_scratch_cap) {
                    free(ad_scratch);
                    ad_scratch = (float *)malloc(need * sizeof(float));
                    ad_scratch_cap = ad_scratch ? need : 0;
                }
                if (ad_scratch) {
                    ad_split_ctx_t sc = { ctx, S, t_start, chunk, ad_scratch, stride };
                    tensor_parallel_for(nk * S, ad_split_task, &sc);
                    for (int kv_h = 0; kv_h < nk; kv_h++)
                        for (int g = 0; g < kvm; g++) {
                            float M = -1e30f;
                            for (int c = 0; c < S; c++) {
                                float mc = ad_scratch[(size_t)(kv_h * S + c) * stride + g];
                                if (mc > M) M = mc;
                            }
                            float L = 0.0f;
                            float *o = ctx->xb + (size_t)(kv_h * kvm + g) * hd;
                            memset(o, 0, (size_t)hd * sizeof(float));
                            for (int c = 0; c < S; c++) {
                                const float *b = ad_scratch + (size_t)(kv_h * S + c) * stride;
                                if (b[kvm + g] == 0.0f) continue;      /* empty chunk */
                                float w = exp2f(b[g] - M);
                                L += w * b[kvm + g];
                                const float *a = b + 2 * kvm + (size_t)g * hd;
                                for (int d = 0; d < hd; d++) o[d] += w * a[d];
                            }
                            float inv = 1.0f / L;
                            for (int d = 0; d < hd; d++) o[d] *= inv;
                        }
                    return;
                }
            }
        }
    }
#endif
    tensor_parallel_for(ctx->n_kv_heads, attention_group, ctx);
}


/* Tiled-path size gate below 2*ATTN_TILE tokens. Measured single-thread
 * speedup of tiled over grouped at 32/8 heads, hd=128, AVX2: 3.2-5.8x for
 * 32..116 tokens. The tiled path has only n_kv_heads * ceil(n/ATTN_TILE) tasks
 * (grouped has n_tokens * n_heads), so for small batches it is chosen only
 * when that still keeps threads busy, assuming a conservative
 * ATTN_TILED_EFF_FACTOR efficiency advantage (the least-validated constant
 * here: it comes from a single-thread measurement). Override at run time with
 * PICOLM_ATTN_TILED_MIN_TOKENS (>= 2*ATTN_TILE restores the old behaviour)
 * and PICOLM_ATTN_TILED_EFF (larger = tiled is chosen at higher thread counts;
 * a huge value means "always tiled above MIN_TOKENS"). */
#ifndef ATTN_TILED_MIN_TOKENS
#define ATTN_TILED_MIN_TOKENS 32
#endif
#ifndef ATTN_TILED_EFF_FACTOR
#define ATTN_TILED_EFF_FACTOR 3   /* override: PICOLM_ATTN_TILED_EFF */
#endif

/* Lazy online-softmax rescale threshold (log2 units, 2^8 = 256x headroom).
 * 0 = only skip when the running max did not change. */
#ifndef ATTN_LAZY_RESCALE_THRESH
#define ATTN_LAZY_RESCALE_THRESH 8.0f
#endif
/* Tile/row-block skipping (default T=8, PICOLM_ATTN_SKIP_T=<log2 threshold>, 0=off).
 * A 16-row block is skipped for a KV tile when EVERY row's tile max is more than
 * T below that row's running max M. Per skipped element the softmax weight is
 * < 2^-T relative to the row's max element (S >= 1 in M units), so the error is
 * bounded per element and the test costs nothing (tile max is computed anyway).
 * Rows in a partly-skippable block are processed exactly. */
#ifndef ATTN_SKIP_RECENT
#define ATTN_SKIP_RECENT 4   /* recent tiles visited right after the sink tile */
#endif
static unsigned long g_skip_tiles, g_skip_tiles_all, g_skip_blocks, g_skip_blocks_all;
#if defined(__GNUC__) && (__GNUC__ > 4 || (__GNUC__ == 4 && __GNUC_MINOR__ >= 7))
#define ATTN_STAT_ADD(v, n) __atomic_fetch_add(&(v), (unsigned long)(n), __ATOMIC_RELAXED)
#else
#define ATTN_STAT_ADD(v, n) ((v) += (unsigned long)(n))
#endif

/* ================================================================
 * Tiled prefill attention: KV cache type support.
 *
 * The tiled path extracts K rows into a contiguous scratch tile and
 * dequantizes V rows to F32 (under every lane below).
 *
 *   F16 / Q8_0 / Q4_0  -- K rows are block layouts whose contiguous head
 *                         slice is exactly a per-row tile -> plain memcpy.
 *   TQ3 / TQ4          -- no GGUF equivalent; K tile is *dequantized*
 *                         (incl. inverse WHT, so scores use the plain dot
 *                         product), and V is dequantized the same way.
 *
 * QK^T (scores = q_rows @ K_tile^T) has three implementations:
 *   ATTN_QK_SGEMM_F32 -- K tile dequantized to F32, picolm_sgemm(F32,F32)
 *                        with nth=1 (serial, safe inside a pool worker)
 *   ATTN_QK_Q8R8      -- K tile packed to Q8_0_R8 and Q rows to Q8_0 once
 *                        per task, then sgemm_q8_0_r8_q8_0_avx2 with
 *                        nth=1 (integer SIMD; AVX2 only)
 *   ATTN_QK_GEMM      -- matmul_batch() on the packed K tile. Only safe for
 *                        F16/F32 (which dispatch to a *serial* picolm_sgemm);
 *                        the quantized activation formats dispatch back into
 *                        the thread pool and would deadlock here.
 *
 * IMPORTANT: every QK path must stay serial. This code runs inside a
 * tensor_parallel_for worker; a nested tensor_parallel_for on the same
 * pool deadlocks.
 * ================================================================ */
enum { ATTN_QK_GEMM = 0, ATTN_QK_SGEMM_F32 = 1, ATTN_QK_Q8R8 = 2 };

/* Map kv_cache_type_t to gguf_type_t for matmul_batch */
static gguf_type_t kv_cache_to_gguf_type(kv_cache_type_t kv_type) {
    switch (kv_type) {
        case KV_CACHE_F16:  return GGUF_TYPE_F16;
        case KV_CACHE_Q8_0: return GGUF_TYPE_Q8_0;
        case KV_CACHE_Q4_0: return GGUF_TYPE_Q4_0;
        case KV_CACHE_TQ3:  return GGUF_TYPE_F16; /* TQ3 doesn't have a GGUF equivalent */
        case KV_CACHE_TQ4:  return GGUF_TYPE_F16; /* TQ4 doesn't have a GGUF equivalent */
    }
    return GGUF_TYPE_F16;
}

/* Extract one KV head's row out of the GQA-interleaved cache row `src`
 * into the contiguous K-tile row `dst`, in `tile_gguf` format. */
static inline void attn_pack_k_row(const uint8_t *src, uint8_t *dst,
                                   int kv_type, gguf_type_t tile_gguf, int head_dim) {
    switch (tile_gguf) {
    case GGUF_TYPE_F32: {
        /* TQ caches: dequantize with the inverse WHT so the score is a
         * plain dot product in the original head space. */
        if (kv_type == KV_CACHE_TQ3) { ad_deq_tq_row(src, (float *)dst, head_dim, 0, 1); return; }
        if (kv_type == KV_CACHE_TQ4) { ad_deq_tq_row(src, (float *)dst, head_dim, 1, 1); return; }
        /* kv_type is a kv_cache_type_t, NOT a gguf_type_t -- the two enums have
         * different values (KV_CACHE_F16=0/Q8_0=1/Q4_0=2 vs
         * GGUF_TYPE_F16=1/Q4_0=2/Q8_0=8), so casting directly silently
         * dequantized a Q8_0 cache as F16 (producing NaNs) and a Q4_0 cache as
         * Q4_0 only by coincidence. This branch was previously reachable only
         * for TQ caches, which return above, so the confusion was latent until
         * the F32 QK path started dequantizing quantized caches too.
         * Use the dedicated mapping helper instead of a cast. */
        dequantize_row(src, (float *)dst, head_dim,
                       kv_cache_to_gguf_type((kv_cache_type_t)kv_type));
        return;
    }
    case GGUF_TYPE_F16:
        memcpy(dst, src, (size_t)head_dim * sizeof(uint16_t));
        return;
    default:
        /* Q8_0 / Q4_0: head slices are whole blocks, byte-identical. */
        memcpy(dst, src, gguf_type_row_size(tile_gguf, head_dim));
        return;
    }
}

/* Row present in the contiguous K tile, in `gguf` format. */
static size_t attn_ktile_row_bytes(gguf_type_t gguf, int head_dim) {
    if (gguf == GGUF_TYPE_F16) return (size_t)head_dim * sizeof(uint16_t);
    return gguf_type_row_size(gguf, head_dim);
}

/* Can the tiled path handle this pair of cache types? */
static int attn_tiled_kv_ok(int kv_type_k, int kv_type_v) {
    switch (kv_type_k) {
        case KV_CACHE_F16: case KV_CACHE_Q8_0: case KV_CACHE_Q4_0:
        case KV_CACHE_TQ3: case KV_CACHE_TQ4: break;
        default: return 0;
    }
    switch (kv_type_v) {
        case KV_CACHE_F16: case KV_CACHE_Q8_0: case KV_CACHE_Q4_0:
        case KV_CACHE_TQ3: case KV_CACHE_TQ4: break;
        default: return 0;
    }
    return 1;
}

/* The ATTN_QK_Q8R8 fast path needs 32-value blocks in the head dimension
 * and an R8 integer GEMM over Q8_0_R8 weights:
 *   AVX2+F16C  -> sgemm_q8_0_r8_q8_0_d_avx2 (AVX2/VNNI)
 *   AArch64+dotprod -> sgemm_q8_0_r8_q8_0_d_avx2 (vdotq_s32, see sgemm_q8_0_r8.c)
 * Both share the same signature/ABI, so the tile code is unchanged. */
static int attn_q8r8_ok(int head_dim) {
#if (defined(__AVX2__) && defined(__F16C__)) || \
    (defined(PICOLM_NEON_AARCH64) && defined(__ARM_FEATURE_DOTPROD))
    return head_dim > 0 && (head_dim % 32) == 0;
#else
    (void)head_dim;
    return 0;
#endif
}

/* Pick the QK implementation + the K-tile scratch format.
 * `*tile_gguf` is what the K-tile rows are stored as after extraction.
 *
 * PRECISION: the int8 path (ATTN_QK_Q8R8) quantizes the query rows to Q8_0
 * once per task before scoring. Measured (test/prec): quantizing Q costs up
 * to ~9 absolute score error on synthetic data with |q|,|k| <= 1, versus
 * ~0.03 for requantizing K -- i.e. Q quantization dominates the error
 * budget by ~300x. The resulting attention-output error is bounded and
 * proportional to that (measured 7e-3 worst case, 1e-3 typical, and it does
 * NOT grow with context length). PICOLM_ATTN_QK=f32 selects the exact F32
 * GEMM instead (bit-identical to the grouped reference, ~2-4x slower QK).
 * Default: int8 when available. */
static int attn_choose_qk_mode(int kv_type_k, int head_dim, gguf_type_t *tile_gguf) {
    const char *e = getenv("PICOLM_ATTN_QK");
    if (kv_type_k == KV_CACHE_F16) {
        *tile_gguf = GGUF_TYPE_F16;
        return ATTN_QK_GEMM;
    }
    /* Quantized caches: scored through integers or F32, never matmul_batch. */
    int want = attn_q8r8_ok(head_dim) ? ATTN_QK_Q8R8 : ATTN_QK_SGEMM_F32;
    if (e) {
        if (!strcmp(e, "f32")) want = ATTN_QK_SGEMM_F32;
        else if (!strcmp(e, "q8r8") && attn_q8r8_ok(head_dim)) want = ATTN_QK_Q8R8;
    }
    if (kv_type_k == KV_CACHE_TQ3 || kv_type_k == KV_CACHE_TQ4) {
        *tile_gguf = GGUF_TYPE_F32;   /* dequantized, WHT-inverted */
    } else if (want == ATTN_QK_SGEMM_F32) {
        /* The F32 QK path needs the K tile dequantized too: attn_pack_k_row()
         * switches on *tile_gguf* to decide how many bytes to write, and the
         * SGEMM_F32 consumer reads floats. Leaving tile_gguf as the raw cache
         * format here sized the tile row with gguf_type_row_size(Q4_0, hd)
         * while attn_pack_k_row wrote head_dim * sizeof(float) into it -- a
         * heap-buffer-overflow for any quantized K cache whose head_dim is not
         * a multiple of 32 (e.g. head_dim=48: row sized 27 bytes, 192 written;
         * caught by ASan as "heap-buffer-overflow ... in __interceptor_memcpy
         * <- attn_pack_k_row"). Reached whenever attn_q8r8_ok() rejects the
         * head_dim, i.e. exactly the models with an odd head_dim. */
        *tile_gguf = GGUF_TYPE_F32;
    } else {
        *tile_gguf = kv_cache_to_gguf_type((kv_cache_type_t)kv_type_k);
    }
    return want;
}

/* ================================================================
 * Int8 K shadow for F16 K caches (default on, PICOLM_ATTN_QK=f32 to disable).
 *
 * The default int8 QK path quantizes K to Q8_0 and repacks to Q8_0_R8 ONCE per
 * layer call (parallel over kv_head x tile chunks, ~0.1% of the layer), and
 * every tile visit scores through the AVX-512 VNNI R8 kernel on the prebuilt
 * tile. The old F16 path (matmul_batch -> F16 sgemm) converted K from f16 on
 * every tile visit and ran fp32 FMAs. A deep-context prefill visits each K
 * tile once per token group (41 groups for a 2.6k-token append), so the same
 * 64x256 tile was re-converted dozens of times per layer.
 *
 * This is a PRECISION TRADE-OFF (Q and K both become Q8_0, ~1e-3 output error),
 * but the speedup is large (2-3x QK). Only full ATTN_TILE tiles are shadowed;
 * the trailing partial tile and tiny batches keep the exact F16 path.
 * ================================================================ */
#define ATTN_K8_MAX_HD 512
#define ATTN_K8_CHUNK  16            /* tiles per build task */

static int attn_k8_requested(void) {
    const char *e = getenv("PICOLM_ATTN_QK");
    /* Default: int8 K shadow (i8). PICOLM_ATTN_QK=f32 to opt out. */
    if (e && !strcmp(e, "f32")) return 0;
    if (e && !strcmp(e, "q8r8")) return 0;
    return 1;
}

/* Probe once: does the VNNI R8 kernel work? */
static int attn_k8_vnni_ok(void) {
    static int ok = -1;
    if (ok < 0) {
        const char *e = getenv("PICOLM_Q8_VNNI");
        if (e && atoi(e) == 0) { ok = 0; return ok; }
        static block_q8_0_r8 w[1];
        static block_q8_0 y[1];
        static float out[8];
        memset(w, 0, sizeof(w)); memset(y, 0, sizeof(y));
        ok = sgemm_q8_0_r8_vnni_q8_0(8, 1, 32, w, y, out, 8, 0, 1) != 0;
    }
    return ok;
}

/* Probe once: is any R8 kernel available (VNNI or AVX2 or AVX)? */
static int attn_k8_ok(void) {
    static int ok = -1;
    if (ok < 0) {
        ok = attn_k8_vnni_ok() ? 1 : 0;
        /* AVX2, AVX and NEON R8 are always available in those builds */
#if defined(__AVX2__) || defined(__AVX__) || defined(__ARM_NEON) || defined(__ARM_NEON__)
        if (!ok) ok = 1;
#endif
    }
    return ok;
}

/* Which QK path will really run, for the [BATCH-ATTN] log line. (The old label
 * reported attn_q8r8_ok(head_dim), i.e. "int8" even for the exact F16 GEMM.) */
static const char *attn_qk_label(int tiled, int kv_type_k, int head_dim) {
    if (!tiled) return "-";
    gguf_type_t g;
    int m = attn_choose_qk_mode(kv_type_k, head_dim, &g);
    if (m == ATTN_QK_Q8R8) return "q8r8";
    if (m == ATTN_QK_SGEMM_F32) return "f32";
    if (kv_type_k == (int)KV_CACHE_F16 && attn_k8_requested() && attn_k8_ok() &&
        head_dim % 32 == 0 && head_dim <= ATTN_K8_MAX_HD) return "i8-shadow";
    return "f16-gemm";
}

typedef struct {
    const uint8_t *kcache;
    size_t row_stride, head_stride;
    int head_dim, n_full_tiles, chunks_per_head;
    uint8_t *dst;
    size_t tile_bytes;
} attn_k8_build_ctx_t;

static void attn_k8_build_task(int idx, void *p) {
    const attn_k8_build_ctx_t *c = (const attn_k8_build_ctx_t *)p;
    const int hd = c->head_dim, nb = hd / 32;
    const int h = idx / c->chunks_per_head, ch = idx % c->chunks_per_head;
    int t0 = ch * ATTN_K8_CHUNK, t1 = t0 + ATTN_K8_CHUNK;
    if (t1 > c->n_full_tiles) t1 = c->n_full_tiles;
    block_q8_0 rows[ATTN_TILE * (ATTN_K8_MAX_HD / 32)];
    float tmp[ATTN_K8_MAX_HD];
    for (int tl = t0; tl < t1; tl++) {
        for (int r = 0; r < ATTN_TILE; r++) {
            const uint8_t *src = c->kcache + (size_t)(tl * ATTN_TILE + r) * c->row_stride
                               + (size_t)h * c->head_stride;
            dequantize_row(src, tmp, hd, GGUF_TYPE_F16);
            quantize_row_q8_0(tmp, rows + (size_t)r * nb, hd);
        }
        repack_q8_0_to_q8_0_r8(rows, c->dst + ((size_t)h * c->n_full_tiles + tl) * c->tile_bytes,
                               ATTN_TILE, hd);
    }
}

/* Grow-only shadow buffer (kept between layers/calls; ~96 MB at 88k positions
 * x 4 KV heads x hd 256). Returns NULL when disabled/unsupported/OOM. */
static uint8_t *g_k8_shadow = NULL;
static size_t   g_k8_shadow_cap = 0;

static const uint8_t *attn_k8_shadow_build(const uint8_t *kcache, int total_pos, int n_kv_heads,
                                           int head_dim, size_t row_stride, size_t head_stride,
                                           int *n_full_tiles_out, size_t *tile_bytes_out) {
    if (!attn_k8_requested() || !attn_k8_ok()) return NULL;
    if (head_dim % 32 != 0 || head_dim > ATTN_K8_MAX_HD) return NULL;
    const int n_full = total_pos / ATTN_TILE;
    if (n_full < 1) return NULL;
    const int nb = head_dim / 32;
    const size_t tile_bytes = (size_t)(ATTN_TILE / 8) * nb * sizeof(block_q8_0_r8);
    const size_t need = (size_t)n_kv_heads * n_full * tile_bytes;
    if (need > g_k8_shadow_cap) {
        free(g_k8_shadow);
        size_t sz = (need + 63) & ~(size_t)63;
        g_k8_shadow = (uint8_t *)malloc(sz);
        g_k8_shadow_cap = g_k8_shadow ? need : 0;
        if (!g_k8_shadow) return NULL;
    }
    attn_k8_build_ctx_t bc;
    bc.kcache = kcache; bc.row_stride = row_stride; bc.head_stride = head_stride;
    bc.head_dim = head_dim; bc.n_full_tiles = n_full;
    bc.chunks_per_head = (n_full + ATTN_K8_CHUNK - 1) / ATTN_K8_CHUNK;
    bc.dst = g_k8_shadow; bc.tile_bytes = tile_bytes;
    tensor_parallel_for(n_kv_heads * bc.chunks_per_head, attn_k8_build_task, &bc);
    *n_full_tiles_out = n_full;
    *tile_bytes_out = tile_bytes;
    return g_k8_shadow;
}

typedef struct {
    int kv_h;
    int kv_mul;
    int n_kv_heads;
    int head_dim;
    int tile_size;
    int n_q_rows;
    int group_token_start;  /* first token index in this group */
    int kv_tile_start;      /* first KV position in this tile */
    int kv_tile_end;        /* one past last KV position */
    int is_diagonal;        /* 1 if this tile needs causal masking */

    gguf_type_t kv_gguf_k;  /* gguf_type of the K-tile scratch rows */
    size_t kv_row_size_k;   /* bytes per GQA row in cache */
    size_t kv_head_stride_k;/* bytes per head within GQA row */
    const uint8_t *kcache;  /* layer K cache base */
    const float *q_rows;    /* [n_q_rows x head_dim] query vectors (scaled, maybe WHT-rotated) */
    float *scores;          /* [n_q_rows x tile_size] score buffer */
    uint8_t *tile_k;        /* K-tile scratch [tile_size x head_dim] in kv_gguf_k format */
    float *tile_v_f32;      /* contiguous V-tile in F32 [tile_size x head_dim] */
    int qk_mode;            /* ATTN_QK_* : how scores = q_rows @ tile_k^T is computed */
    const block_q8_0 *q8_rows;  /* [n_q_rows x head_dim/32] Q8_0 of q_rows (QK_Q8R8) */
    const float *q8_delta;      /* [n_q_rows x head_dim/32] fp16 round-trip deltas (QK_Q8R8) */
    block_q8_0 *k8_rows;        /* [tile_size x head_dim/32] plain Q8_0 K rows (QK_Q8R8) */
    block_q8_0_r8 *k8r8;        /* [head_dim/32] Q8_0_R8 group of k8_rows (QK_Q8R8) */
    const block_q8_0_r8 *k8_shadow_tile; /* prebuilt Q8_0_R8 K tile (int8 shadow), or NULL */
    int v_sm;               /* tile_v_f32 is slice-major [hd/16][ts][16] (AVX-512 PV only) */
    float *M;               /* [n_q_rows] running max */
    float *S;               /* [n_q_rows] running sum_exp */
    float *acc;             /* [n_q_rows x head_dim] running accumulator */
    float *out;             /* [n_q_rows x head_dim] final output (written only after all tiles) */
    int last_tile;          /* 1 if this is the last tile to process */
    float attn_scale;       /* attention score scale factor */
    int n_swa;               /* 0 = full attention; >0 = sliding window size */
    float skip_T;           /* >0: skip exp+PV for 16-row blocks whose tile max is > skip_T (log2) below M */
    int pv_i16;             /* 1: int16 P x int16 V (vpdpwssd) PV kernel */
    int v16_ready;          /* 1: v16/vscale already point at a prebuilt shadow tile */
    int16_t *v16;           /* [hd/16][ts/2][16 lanes x 2] int16 V tile (pv_i16) */
    float *vscale;          /* [hd] V dequant scale per channel (pv_i16) */
    void (*v_prep)(void *); /* deferred V-tile extraction; called once iff the tile is not fully skipped */
    void *v_prep_arg;
} attn_tile_task_t;

/* Defined after attn_process_tile (the F16/Q8R8/F32 K-tile builder). */
static void attn_process_tile(attn_tile_task_t *t, float *tmp_f32);

/* Force complete unrolling of the fixed-size accumulator loops in the PV
 * kernel. attn_process_tile() is inlined into the huge batch_tiled_task(), and
 * there GCC leaves the 16-row loops rolled, which keeps `__m512 acc[16]` in a
 * stack array: every FMA then becomes load + FMA + store through memory
 * (~0.65 FMA/cycle measured vs ~1.5+ when the accumulators live in zmm
 * registers). Unrolled, SRA scalarizes the array into registers. Arithmetic
 * and accumulation order are unchanged, so results are bit-identical. */
#if defined(__clang__)
#define ATTN_UNROLL16 _Pragma("unroll 16")
#elif defined(__GNUC__)
#define ATTN_UNROLL16 _Pragma("GCC unroll 16")
#else
#define ATTN_UNROLL16
#endif
/* Needed by both the AVX-512 and the AVX2 slice-major PV kernels. */
#if !defined(ATTN_ALWAYS_INLINE)
#define ATTN_ALWAYS_INLINE inline PICOLM_ALWAYS_INLINE   /* project macro, see quant.h */
#endif

#if defined(PICOLM_AVX512)

/* PV multiply for a slice-major V tile: acc[q][d] += sum_j p[q][j] * V[j][d].
 *
 * V is stored [hd/16][ts][16]: each 16-float head-dim slice is one contiguous
 * ts*64-byte block (4 KB at ts=64). The row-major layout had a 1 KB row
 * stride, so the 64 lines of a slice mapped onto only 4 L1 sets (32 lines of
 * capacity) and were refetched from L2 for every row block. Here the loop
 * order is row-block outer / head-dim slice inner, so the 16-row score block
 * (4 KB, contiguous) stays in L1 across all hd/16 slices and each slice is a
 * conflict-free sequential read.
 *
 * TS and HD are passed as compile-time constants for the common full-tile
 * shape (see attn_pv_sm_avx512), which turns every r*TS score offset and the
 * accumulator row stride into immediates: with runtime values the 16 broadcast
 * loads need 15 live stride multiples and GCC runs out of GPRs.
 *
 * Accumulation per output element is still a single ascending-j FMA chain, so
 * results are bit-identical to the row-major kernel. */
static ATTN_ALWAYS_INLINE void attn_pv_sm_body(float *accp, const float *scores,
                                               const float *v_tile, int n_q,
                                               const int TS, const int HD) {
    const int n_blk = HD / 16;
    int r0 = 0;
    for (; r0 + 16 <= n_q; r0 += 16) {
        const float *sb = scores + (size_t)r0 * TS;
        float *ap = accp + (size_t)r0 * HD;
        for (int db = 0; db < n_blk; db++) {
            const float *vb = v_tile + (size_t)db * TS * 16;
            __m512 a[16];
            ATTN_UNROLL16
            for (int r = 0; r < 16; r++) a[r] = _mm512_loadu_ps(ap + (size_t)r * HD + db * 16);
            for (int j = 0; j < TS; j++) {
                __m512 vv = _mm512_loadu_ps(vb + (size_t)j * 16);
                ATTN_UNROLL16
                for (int r = 0; r < 16; r++)
                    a[r] = _mm512_fmadd_ps(vv, _mm512_set1_ps(sb[(size_t)r * TS + j]), a[r]);
            }
            ATTN_UNROLL16
            for (int r = 0; r < 16; r++) _mm512_storeu_ps(ap + (size_t)r * HD + db * 16, a[r]);
        }
    }
    if (r0 < n_q) {                         /* fewer than 16 rows left: runtime row count */
        const int rn = n_q - r0;
        const float *sb = scores + (size_t)r0 * TS;
        float *ap = accp + (size_t)r0 * HD;
        for (int db = 0; db < n_blk; db++) {
            const float *vb = v_tile + (size_t)db * TS * 16;
            __m512 a[16];
            for (int r = 0; r < rn; r++) a[r] = _mm512_loadu_ps(ap + (size_t)r * HD + db * 16);
            for (int j = 0; j < TS; j++) {
                __m512 vv = _mm512_loadu_ps(vb + (size_t)j * 16);
                for (int r = 0; r < rn; r++)
                    a[r] = _mm512_fmadd_ps(vv, _mm512_set1_ps(sb[(size_t)r * TS + j]), a[r]);
            }
            for (int r = 0; r < rn; r++) _mm512_storeu_ps(ap + (size_t)r * HD + db * 16, a[r]);
        }
    }
}

static void attn_pv_sm_avx512(float *accp, const float *scores, const float *v_tile,
                              int n_q, int ts, int hd) {
    if (ts == ATTN_TILE && hd == 256)       attn_pv_sm_body(accp, scores, v_tile, n_q, ATTN_TILE, 256);
    else if (ts == ATTN_TILE && hd == 128)  attn_pv_sm_body(accp, scores, v_tile, n_q, ATTN_TILE, 128);
    else if (ts == ATTN_TILE && hd == 64)   attn_pv_sm_body(accp, scores, v_tile, n_q, ATTN_TILE, 64);
    else                                    attn_pv_sm_body(accp, scores, v_tile, n_q, ts, hd);
}

/* ---- int16 PV (opt-in, PICOLM_ATTN_PV=i16) ---------------------------------
 * P (softmax numerators, scaled per row so the row's tile max maps to
 * ATTN_I16_PMAX) and V (per-channel scale, +-ATTN_I16_VMAX) are int16.
 * vpdpwssd does 2 MACs/lane/uop, i.e. half the uops of the fp32 FMA kernel for
 * the same work. Bounds: 64 j * 8191 * 2047 = 1.07e9 < 2^31, so the int32
 * accumulators cannot overflow for ts <= 128. */
#define ATTN_I16_PMAX 8191
#define ATTN_I16_VMAX 2047

/* slice-major F32 V tile [hd/16][ts][16] -> int16 pair layout [hd/16][ts/2][16][2] + scales. */
static void attn_v_to_i16(const float *vsm, int16_t *v16, float *vscale, int ts, int hd) {
    for (int db = 0; db < hd / 16; db++) {
        const float *vb = vsm + (size_t)db * ts * 16;
        __m512 m = _mm512_setzero_ps();
        const __m512 absmask = _mm512_castsi512_ps(_mm512_set1_epi32(0x7fffffff));
        for (int j = 0; j < ts; j++) m = _mm512_max_ps(m, _mm512_and_ps(_mm512_loadu_ps(vb + (size_t)j * 16), absmask));
        /* scale = max/VMAX (1 for an all-zero channel); inv = VMAX/max */
        __mmask16 z = _mm512_cmp_ps_mask(m, _mm512_setzero_ps(), _CMP_EQ_OQ);
        __m512 sc  = _mm512_mul_ps(m, _mm512_set1_ps(1.0f / ATTN_I16_VMAX));
        sc = _mm512_mask_mov_ps(sc, z, _mm512_set1_ps(1.0f));
        __m512 inv = _mm512_div_ps(_mm512_set1_ps(1.0f), sc);
        _mm512_storeu_ps(vscale + db * 16, sc);
        for (int j = 0; j < ts; j += 2) {
            __m512i q0 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(vb + (size_t)j * 16), inv));
            __m512i q1 = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(vb + (size_t)(j + 1) * 16), inv));
            __m512i w = _mm512_or_si512(_mm512_and_si512(q0, _mm512_set1_epi32(0xFFFF)),
                                        _mm512_slli_epi32(q1, 16));
            _mm512_storeu_si512((void *)(v16 + ((size_t)db * (ts / 2) + j / 2) * 32), w);
        }
    }
}

/* acc[r][d] += rowc[r] * vscale[d] * sum_j pq[r][j] * v16[j][d]   (rows [0,n_q)) */
static ATTN_ALWAYS_INLINE void attn_pv_i16_body(float *accp, const int16_t *pq, const float *rowc,
                               const int16_t *v16, const float *vscale,
                               int n_q, const int ts, int hd) {
    const int n_blk = hd / 16, hp = ts / 2;
    int r0 = 0;
    for (; r0 + 16 <= n_q; r0 += 16) {
        const int16_t *pb = pq + (size_t)r0 * ts;
        for (int db = 0; db < n_blk; db++) {
            const int16_t *vb = v16 + (size_t)db * hp * 32;
            __m512i a[16];
            ATTN_UNROLL16
            for (int r = 0; r < 16; r++) a[r] = _mm512_setzero_si512();
            for (int jp = 0; jp < hp; jp++) {
                __m512i vv = _mm512_loadu_si512((const void *)(vb + (size_t)jp * 32));
                ATTN_UNROLL16
                for (int r = 0; r < 16; r++) {
#if defined(__GNUC__)
                    /* GCC will not fold the broadcast into the VNNI op and, with 16
                     * accumulators live, spills/copies them every iteration (seen in
                     * the disassembly). Inline asm pins the 1-uop memory-broadcast
                     * form: vpdpwssd mem{1to16}, v, acc. */
                    __asm__("vpdpwssd %2%{1to16%}, %1, %0"
                            : "+v"(a[r])
                            : "v"(vv), "m"(*(const int32_t *)(const void *)(pb + (size_t)r * ts + 2 * jp)));
#else
                    a[r] = _mm512_dpbusd_epi32(a[r], vv, _mm512_set1_epi32(*(const int32_t *)(const void *)(pb + (size_t)r * ts + 2 * jp)));
#endif
                }
            }
            const __m512 vs = _mm512_loadu_ps(vscale + db * 16);
            ATTN_UNROLL16
            for (int r = 0; r < 16; r++) {
                float *ap = accp + (size_t)(r0 + r) * hd + db * 16;
                __m512 sc = _mm512_mul_ps(vs, _mm512_set1_ps(rowc[r0 + r]));
                _mm512_storeu_ps(ap, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a[r]), sc, _mm512_loadu_ps(ap)));
            }
        }
    }
    if (r0 < n_q) {                         /* < 16 rows left */
        const int rn = n_q - r0;
        const int16_t *pb = pq + (size_t)r0 * ts;
        for (int db = 0; db < n_blk; db++) {
            const int16_t *vb = v16 + (size_t)db * hp * 32;
            __m512i a[16];
            for (int r = 0; r < rn; r++) a[r] = _mm512_setzero_si512();
            for (int jp = 0; jp < hp; jp++) {
                __m512i vv = _mm512_loadu_si512((const void *)(vb + (size_t)jp * 32));
                for (int r = 0; r < rn; r++) {
                    int32_t pp; memcpy(&pp, pb + (size_t)r * ts + 2 * jp, 4);
                    a[r] = _mm512_dpwssd_epi32(a[r], vv, _mm512_set1_epi32(pp));
                }
            }
            const __m512 vs = _mm512_loadu_ps(vscale + db * 16);
            for (int r = 0; r < rn; r++) {
                float *ap = accp + (size_t)(r0 + r) * hd + db * 16;
                __m512 sc = _mm512_mul_ps(vs, _mm512_set1_ps(rowc[r0 + r]));
                _mm512_storeu_ps(ap, _mm512_fmadd_ps(_mm512_cvtepi32_ps(a[r]), sc, _mm512_loadu_ps(ap)));
            }
        }
    }
}

static void attn_pv_i16_avx512(float *accp, const int16_t *pq, const float *rowc,
                               const int16_t *v16, const float *vscale,
                               int n_q, int ts, int hd) {
    if (ts == ATTN_TILE) attn_pv_i16_body(accp, pq, rowc, v16, vscale, n_q, ATTN_TILE, hd);
    else                 attn_pv_i16_body(accp, pq, rowc, v16, vscale, n_q, ts, hd);
}

/* ---- int16 V shadow (PICOLM_ATTN_PV=i16, F16 V cache) -----------------------
 * Built once per layer call, parallel over kv_head x tile chunks (like the K
 * shadow). Each full tile holds [hd/16][ts/2][16x2] int16 + hd float scales, so
 * a tile visit does no V extraction or int16 conversion at all. Every token
 * group re-reads the same V tile (41 groups at 2.6k tokens), which is why
 * doing it once pays. */
#define ATTN_V16_CHUNK 16
typedef struct {
    const uint8_t *vcache; size_t row_stride, head_stride;
    int head_dim, n_full_tiles, chunks_per_head;
    uint8_t *dst; size_t tile_bytes;
} attn_v16_build_ctx_t;

static void attn_v16_build_task(int idx, void *p) {
    const attn_v16_build_ctx_t *c = (const attn_v16_build_ctx_t *)p;
    const int hd = c->head_dim;
    const int h = idx / c->chunks_per_head, ch = idx % c->chunks_per_head;
    int t0 = ch * ATTN_V16_CHUNK, t1 = t0 + ATTN_V16_CHUNK;
    if (t1 > c->n_full_tiles) t1 = c->n_full_tiles;
    float *sm = (float *)malloc((size_t)ATTN_TILE * hd * sizeof(float));
    float rowbuf[512];
    if (!sm) return;                      /* shadow stays unbuilt -> caller never sees this (see ok flag) */
    for (int tl = t0; tl < t1; tl++) {
        for (int r = 0; r < ATTN_TILE; r++) {
            const uint8_t *src = c->vcache + (size_t)(tl * ATTN_TILE + r) * c->row_stride
                               + (size_t)h * c->head_stride;
            dequantize_row(src, rowbuf, hd, GGUF_TYPE_F16);
            for (int db = 0; db < hd / 16; db++)
                memcpy(sm + ((size_t)db * ATTN_TILE + r) * 16, rowbuf + (size_t)db * 16, 16 * sizeof(float));
        }
        uint8_t *tile = c->dst + ((size_t)h * c->n_full_tiles + tl) * c->tile_bytes;
        attn_v_to_i16(sm, (int16_t *)tile, (float *)(tile + (size_t)ATTN_TILE * hd * sizeof(int16_t)),
                      ATTN_TILE, hd);
    }
    free(sm);
}

static uint8_t *g_v16_shadow = NULL;
static size_t   g_v16_shadow_cap = 0;

static const uint8_t *attn_v16_shadow_build(const uint8_t *vcache, int total_pos, int n_kv_heads,
                                            int head_dim, size_t row_stride, size_t head_stride,
                                            int *n_full_out, size_t *tile_bytes_out) {
    if (head_dim % 16 != 0 || head_dim > 512) return NULL;
    const int n_full = total_pos / ATTN_TILE;
    if (n_full < 1) return NULL;
    size_t tile_bytes = (size_t)ATTN_TILE * head_dim * sizeof(int16_t) + (size_t)head_dim * sizeof(float);
    tile_bytes = (tile_bytes + 63) & ~(size_t)63;
    const size_t need = (size_t)n_kv_heads * n_full * tile_bytes;
    if (need > g_v16_shadow_cap) {
        free(g_v16_shadow);
        g_v16_shadow = (uint8_t *)malloc((need + 63) & ~(size_t)63);
        g_v16_shadow_cap = g_v16_shadow ? need : 0;
        if (!g_v16_shadow) return NULL;
    }
    attn_v16_build_ctx_t bc;
    bc.vcache = vcache; bc.row_stride = row_stride; bc.head_stride = head_stride;
    bc.head_dim = head_dim; bc.n_full_tiles = n_full;
    bc.chunks_per_head = (n_full + ATTN_V16_CHUNK - 1) / ATTN_V16_CHUNK;
    bc.dst = g_v16_shadow; bc.tile_bytes = tile_bytes;
    tensor_parallel_for(n_kv_heads * bc.chunks_per_head, attn_v16_build_task, &bc);
    *n_full_out = n_full; *tile_bytes_out = tile_bytes;
    return g_v16_shadow;
}
#endif

#if defined(PICOLM_AVX2) && defined(__FMA__)
/* ---- slice-major PV availability: ONE source of truth ----------------------
 *
 * The tiled prefill chooses a V-tile LAYOUT (v_sm, in batch_tiled_task) and a
 * PV CONSUMER kernel (in attn_process_tile) in two separate places. A tile laid
 * out slice-major but consumed row-major is a silent transpose -- no crash, no
 * NaN, just wrong numbers. That is exactly what shipped on MSVC/AVX2, where
 * __FMA__ was undefined so every slice-major consumer compiled out while the
 * producer still asked for slice-major.
 *
 * ATTN_PV_SM_OK is the single switch. It is 1 only if a slice-major consumer is
 * actually compiled into this build. Both the producer (v_sm) and the consumer
 * chain read it, so the two cannot drift apart again.
 *
 * Consumers, exactly two:
 *   attn_pv_sm_avx512  -- PICOLM_AVX512            (no FMA needed)
 *   attn_pv_sm_avx2    -- PICOLM_AVX2 && __FMA__   (uses _mm256_fmadd_ps)
 *
 * Nothing here is x86-specific at the top level: on DOS/DJGPP, PPC, Alpha,
 * ARM etc. none of the terms are defined and ATTN_PV_SM_OK is 0, so v_sm is 0
 * and the portable row-major path runs -- behaviour identical to before.
 * ------------------------------------------------------------------------- */
#if defined(PICOLM_AVX512)
#  define ATTN_PV_SM_OK 1
#elif defined(PICOLM_AVX2) && defined(__FMA__)
#  define ATTN_PV_SM_OK 1
#else
#  define ATTN_PV_SM_OK 0
#endif

/* Compile-time tripwire for the exact misconfiguration that caused this bug.
 *
 * An x86 AVX2 build without __FMA__ has PICOLM_AVX2 set (so the tiled prefill
 * runs) but cannot compile the _mm256_fmadd_ps slice-major consumer. Before
 * ATTN_PV_SM_OK existed that combination silently fell through to the
 * row-major kernel and transposed every V tile. Now v_sm is forced to 0, so it
 * is merely SLOW -- but it is still almost certainly a build-flag mistake
 * (MSVC /arch:AVX2 defines __AVX2__ but not __FMA__; quant.h has a shim for
 * that), so refuse to build rather than quietly lose the fast path.
 *
 * C89-safe: a negative array size is a hard error in every C compiler we
 * target (MSVC, gcc 3.x/4.x, DJGPP, Alpha cc) -- no _Static_assert (C11) and
 * no __builtin_* needed. Zero runtime cost. Not a preprocessor #error so the
 * file stays one translation unit regardless of how the check evolves. */
#if defined(PICOLM_AVX2) && !defined(__FMA__)
typedef char attn_avx2_requires_fma_msvc_arch_avx2_defines_no_FMA_macro[-1];
#endif

/* And assert ATTN_PV_SM_OK is 1 exactly when a consumer exists, so the two
 * cannot drift if a third consumer is ever added. */
#if ATTN_PV_SM_OK != 1 && (defined(PICOLM_AVX512) || (defined(PICOLM_AVX2) && defined(__FMA__)))
typedef char attn_pv_sm_ok_must_be_1[-1];
#endif

/* ---- slice-major PV multiply, AVX2 -----------------------------------------
 *
 * The tiled path hands this code a V tile in ONE of two layouts, chosen by
 * v_sm in batch_tiled_task():
 *
 *   v_sm == 0   row-major     [ts][hd]        (head-dim contiguous per row)
 *   v_sm == 1   slice-major   [hd/8][ts][8]   (ts contiguous per 8-lane slice)
 *
 * attn_v_prep_run() writes whichever one v_sm asks for. A consumer that
 * assumes the other layout reads a TRANSPOSED tile -- every head-dim value
 * comes from the wrong KV position. Nothing goes out of bounds and no NaN is
 * produced, so it is silent: it shows up only as garbled text.
 *
 * AVX2 started setting v_sm=1 when the extractor gained an 8-wide slice-major
 * path (commit 8eca9e4), but the only slice-major *consumer* was the AVX-512
 * kernel above, which is compiled out on AVX2. The AVX2 PV kernel is
 * row-major, so it read the transposed tile: a Fimbulvetr2 IQ6_K prefill
 * degenerated into a repeated token.
 *
 * This is that missing consumer. It mirrors the AVX-512 kernel, 8-wide with
 * half the rows per block (8 rows x 8 lanes = 64 accumulator floats, which
 * still fits the 16 ymm registers alongside the broadcast). Loop order is
 * row-block outer / head-dim slice inner, as in the AVX-512 version, so each
 * 8-float slice of the tile is one contiguous run and the score block stays
 * in L1 across all hd/8 slices.
 *
 * Accumulation per output element is still a single ascending-j FMA chain, so
 * results are bit-identical to the row-major AVX2 kernel. */
#define ATTN_PV_R_AVX2 4
static ATTN_ALWAYS_INLINE void attn_pv_sm_body_avx2(float *accp, const float *scores,
                                                    const float *v_tile, int n_q,
                                                    const int TS, const int HD) {
    const int n_blk = HD / 8;
    int r0 = 0;
    for (; r0 + ATTN_PV_R_AVX2 <= n_q; r0 += ATTN_PV_R_AVX2) {
        const float *sb = scores + (size_t)r0 * TS;
        float *ap = accp + (size_t)r0 * HD;
        for (int db = 0; db < n_blk; db++) {
            const float *vb = v_tile + (size_t)db * TS * 8;
            __m256 a[ATTN_PV_R_AVX2];
            for (int r = 0; r < ATTN_PV_R_AVX2; r++)
                a[r] = _mm256_loadu_ps(ap + (size_t)r * HD + db * 8);
            for (int j = 0; j < TS; j++) {
                __m256 vv = _mm256_loadu_ps(vb + (size_t)j * 8);
                for (int r = 0; r < ATTN_PV_R_AVX2; r++)
                    a[r] = _mm256_fmadd_ps(vv, _mm256_set1_ps(sb[(size_t)r * TS + j]), a[r]);
            }
            for (int r = 0; r < ATTN_PV_R_AVX2; r++)
                _mm256_storeu_ps(ap + (size_t)r * HD + db * 8, a[r]);
        }
    }
    if (r0 < n_q) {                         /* fewer than R rows left: runtime row count */
        const int rn = n_q - r0;
        const float *sb = scores + (size_t)r0 * TS;
        float *ap = accp + (size_t)r0 * HD;
        for (int db = 0; db < n_blk; db++) {
            const float *vb = v_tile + (size_t)db * TS * 8;
            __m256 a[ATTN_PV_R_AVX2];
            for (int r = 0; r < rn; r++) a[r] = _mm256_loadu_ps(ap + (size_t)r * HD + db * 8);
            for (int j = 0; j < TS; j++) {
                __m256 vv = _mm256_loadu_ps(vb + (size_t)j * 8);
                for (int r = 0; r < rn; r++)
                    a[r] = _mm256_fmadd_ps(vv, _mm256_set1_ps(sb[(size_t)r * TS + j]), a[r]);
            }
            for (int r = 0; r < rn; r++) _mm256_storeu_ps(ap + (size_t)r * HD + db * 8, a[r]);
        }
    }
}

static void attn_pv_sm_avx2(float *accp, const float *scores, const float *v_tile,
                            int n_q, int ts, int hd) {
    if (ts == ATTN_TILE && hd == 256)      attn_pv_sm_body_avx2(accp, scores, v_tile, n_q, ATTN_TILE, 256);
    else if (ts == ATTN_TILE && hd == 128) attn_pv_sm_body_avx2(accp, scores, v_tile, n_q, ATTN_TILE, 128);
    else if (ts == ATTN_TILE && hd == 64)  attn_pv_sm_body_avx2(accp, scores, v_tile, n_q, ATTN_TILE, 64);
    else                                   attn_pv_sm_body_avx2(accp, scores, v_tile, n_q, ts, hd);
}
#endif /* PICOLM_AVX2 slice-major PV */

/* Context for the parallel tiled attention: one instance shared by all
 * concurrent tasks. Each task gets its own scratch slice from scratch_pool. */
typedef struct {
    float *xb_batch;
    const float *q_batch;
    const uint8_t *kcache;
    const uint8_t *vcache;
    int n_tokens, start_pos;
    int n_heads, n_kv_heads, kv_mul, head_dim;
    int xb_stride;
    int kv_type_k, kv_type_v;
    size_t kv_row_size_k, kv_row_size_v;
    size_t kv_head_stride_k, kv_head_stride_v;
    float attn_scale;
    int n_swa;
    int tile, n_token_groups, n_kv_tiles;
    gguf_type_t gguf_k;
    gguf_type_t gguf_v;
    size_t k_rb_gguf;
    int qk_mode;            /* ATTN_QK_* selected by batch_attention_tiled() */
    const uint8_t *k8_shadow; /* int8 K shadow (default on, PICOLM_ATTN_QK=f32 disables), or NULL */
    size_t k8_tile_bytes;
    int n_full_tiles;
    int q_rot;              /* 1 = TQ3-sign WHT-rotate query rows (TQ K caches) */
    float skip_T;           /* PICOLM_ATTN_SKIP_T: tile/row-block skip threshold (log2), default 8 */
    int pv_i16;             /* PICOLM_ATTN_PV=i16: int16 P x int16 V (vpdpwssd) PV kernel */
    const uint8_t *v16_shadow; /* prebuilt int16 V tiles (F16 V cache, full tiles), or NULL */
    size_t v16_tile_bytes;
    int n_full_tiles_v;
    int skip_order;         /* visit sink + recent tiles first (only when skip_T > 0) */
    /* Scratch pool: pre-allocated, sliced per concurrent task */
    uint8_t *scratch_pool;
    size_t scratch_per_task, scores_per, ms_per, acc_per, qr_per, tk_per, tv_per;
    size_t q8_per, q8_half, k8_per, k8_half, f32t_per;
    int max_concurrent;
} batch_tiled_ctx_t;

/* Deferred V-tile extraction: F16/quant/TQ cache rows -> F32 tile (slice-major
 * when v_sm). Identical to the code that used to sit inline in
 * batch_tiled_task(). */
typedef struct {
    const batch_tiled_ctx_t *bc;
    int kv_h, kv_t0, this_tile_size, v_sm;
    float *tile_v_f32;
} attn_v_prep_t;

static void attn_v_prep_run(void *arg) {
    const attn_v_prep_t *vp = (const attn_v_prep_t *)arg;
    const batch_tiled_ctx_t *bc = vp->bc;
    const int kv_h = vp->kv_h, kv_t0 = vp->kv_t0;
    const int this_tile_size = vp->this_tile_size, v_sm = vp->v_sm;
    const int head_dim = bc->head_dim;
    float *tile_v_f32 = vp->tile_v_f32;
    /* Lane width of the slice-major V-tile layout: 16 floats on AVX-512, 8 on
     * AVX2/AVX. Every slice-major writer below MUST use this, not a hardcoded
     * 16: the consumers index the tile as [hd/V_SM_LANES][ts][V_SM_LANES], and
     * a writer that uses a different stride lays the tile out transposed. That
     * is silent -- it stayed hidden for TQ3/TQ4 on AVX2 precisely because the
     * scalar writers hardcoded 16 while the F16 writers were correctly
     * per-arch. Row-major (v_sm == 0) writers are unaffected. */
#if defined(PICOLM_AVX512)
    const int V_SM_LANES = 16;
#else
    const int V_SM_LANES = 8;
#endif
    (void)head_dim;
        {
            size_t rb = bc->kv_row_size_v;
            size_t v_head_stride = bc->kv_head_stride_v;
            for (int p = 0; p < this_tile_size; p++) {
                const uint8_t *src = bc->vcache + (size_t)(kv_t0 + p) * rb
                                   + kv_h * v_head_stride;
                /* TQ caches have no GGUF equivalent (gguf_v is F16); decode
                 * them with the inverse WHT like the reference paths do. */
                if (bc->kv_type_v == KV_CACHE_TQ3 || bc->kv_type_v == KV_CACHE_TQ4) {
                    if (v_sm) {
                        /* Dequant to rowbuf, then rearrange into slice-major.
                         * The TQ dequant is scalar anyway, so the rearrange is free. */
                        float tq_buf[512];
                        ad_deq_tq_row(src, tq_buf, head_dim, bc->kv_type_v == KV_CACHE_TQ4, 1);
                        for (int db = 0; db < head_dim / V_SM_LANES; db++)
                            memcpy(tile_v_f32 + ((size_t)db * this_tile_size + p) * V_SM_LANES,
                                   tq_buf + (size_t)db * V_SM_LANES, V_SM_LANES * sizeof(float));
                    } else {
                        ad_deq_tq_row(src, tile_v_f32 + (size_t)p * head_dim,
                                      head_dim, bc->kv_type_v == KV_CACHE_TQ4, 1);
                    }
#if defined(PICOLM_AVX512)
                } else if (v_sm && bc->gguf_v == GGUF_TYPE_F16) {
                    for (int db = 0; db < head_dim / 16; db++)
                        _mm512_storeu_ps(tile_v_f32 + ((size_t)db * this_tile_size + p) * 16,
                            _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *)(src + (size_t)db * 32))));
#elif defined(PICOLM_AVX2)
                } else if (v_sm && bc->gguf_v == GGUF_TYPE_F16) {
                    for (int db = 0; db < head_dim / 8; db++)
                        _mm256_storeu_ps(tile_v_f32 + ((size_t)db * this_tile_size + p) * 8,
                            _mm256_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + (size_t)db * 16))));
#elif defined(PICOLM_AVX)
                } else if (v_sm && bc->gguf_v == GGUF_TYPE_F16) {
                    for (int db = 0; db < head_dim / 8; db++)
                        _mm_storeu_ps(tile_v_f32 + ((size_t)db * this_tile_size + p) * 8,
                            _mm_cvtph_ps(_mm_loadu_si128((const __m128i *)(src + (size_t)db * 16))));
#endif
                } else if (v_sm) {
                    float rowbuf[512];
                    dequantize_row(src, rowbuf, head_dim, bc->gguf_v);
                    for (int db = 0; db < head_dim / V_SM_LANES; db++)
                        memcpy(tile_v_f32 + ((size_t)db * this_tile_size + p) * V_SM_LANES,
                               rowbuf + (size_t)db * V_SM_LANES, V_SM_LANES * sizeof(float));
                } else {
                    dequantize_row(src, tile_v_f32 + (size_t)p * head_dim,
                                   head_dim, bc->gguf_v);
                }
            }
        }
}

/* Worker for tensor_parallel_for: task_idx maps to (kv_head, token_group).
 * kv_head = task_idx / n_token_groups, token_group = task_idx % n_token_groups.
 * This grouping ensures that tasks sharing the same KV head (and thus the
 * same K/V cache locality) run on the same thread when possible. */
static void batch_tiled_task(int task_idx, void *ctx_ptr) {
    batch_tiled_ctx_t *bc = (batch_tiled_ctx_t *)ctx_ptr;

    /* Get our scratch slice. tensor_parallel_for runs at most
     * bc->max_concurrent tasks concurrently, but to be safe we use
     * a slot per task index modulo max_concurrent. Since
     * tensor_parallel_for dispatches tasks in order and waits for
     * completion, tasks with non-overlapping indices never overlap
     * in time IF max_concurrent >= n_threads. We use task_idx
     * directly when n_tasks <= max_concurrent, otherwise modulo. */
    int slot = task_idx % bc->max_concurrent;
    uint8_t *scratch = bc->scratch_pool + (size_t)slot * bc->scratch_per_task;

    /* Layout the scratch slice (all offsets precomputed by the caller).
     *
     * Every float/block region is rounded up to 4 bytes before the next one
     * starts. tile_k is a uint8_t region of size tile * k_rb_gguf, which is
     * not a multiple of 4 in general (e.g. a Q4_0 row of 48 elements is 28
     * bytes); without the padding, tile_v_f32 and every region after it were
     * misaligned, and `qr[d] = ...` / other float stores there were undefined
     * behaviour (reported by UBSan as "store to misaligned address ... requires
     * 4 byte alignment"). x86 tolerates unaligned scalar stores so nothing
     * visibly broke, but the compiler is entitled to assume alignment, and
     * NEON/other targets may fault on the paired loads/stores used here. */
    #define ATTN_ALIGN4(n) (((n) + 3u) & ~(size_t)3u)
    float *scores = (float *)scratch;            scratch += bc->scores_per;
    float *M       = (float *)scratch;           scratch += bc->ms_per;
    float *S       = (float *)scratch;           scratch += bc->ms_per;
    float *acc     = (float *)scratch;           scratch += bc->acc_per;
    float *q_rows  = (float *)scratch;           scratch += bc->qr_per;
    uint8_t *tile_k = scratch;                   scratch += ATTN_ALIGN4(bc->tk_per);
    float *tile_v_f32 = (float *)scratch;        scratch += bc->tv_per;
    /* Non-F16 QK scratch (sized 1 byte when unused; never dereferenced then) */
    /* q8_per covers both halves: [q8_rows blocks][q8_delta floats] */
    block_q8_0 *q8_rows = (block_q8_0 *)scratch;
    float *q8_delta = (float *)(scratch + bc->q8_half);
    scratch += ATTN_ALIGN4(bc->q8_per);
    /* k8_per covers both halves: [k8_rows plain Q8_0][k8r8 Q8_0_R8 groups] */
    block_q8_0 *k8_rows = (block_q8_0 *)scratch;
    block_q8_0_r8 *k8r8 = (block_q8_0_r8 *)(scratch + bc->k8_half);
    scratch += ATTN_ALIGN4(bc->k8_per);
    float *k_tmp_f32 = (float *)scratch;          scratch += bc->f32t_per;
    #undef ATTN_ALIGN4

    int kv_h = task_idx / bc->n_token_groups;
    int tg = task_idx % bc->n_token_groups;
    int kv_mul = bc->kv_mul;
    int head_dim = bc->head_dim;
    int tile = bc->tile;
    int start_pos = bc->start_pos;
    int n_tokens = bc->n_tokens;
    int n_kv_tiles = bc->n_kv_tiles;

    int q_group_start = tg * tile;
    int q_group_end = q_group_start + tile;
    if (q_group_end > n_tokens) q_group_end = n_tokens;
    int n_q = q_group_end - q_group_start;
    int n_q_padded = n_q * kv_mul;

    /* Gather query rows for this (kv_head, token_group), pre-scaling by
     * attn_scale. This fuses the scale into the QK^T GEMM inputs,
     * eliminating the per-tile score-scaling loop (n_q*ts multiplies per
     * tile visit, ~884K total for a 3037-token prefill). The scale is
     * applied once per Q row (n_q*hd multiplies) instead of once per
     * score element (n_q*ts multiplies per tile).
     *
     * TQ caches store K WHT-rotated; this path inverts that rotation when
     * it dequantizes the K tile (see attn_pack_k_row), so the query is used
     * as-is and scores are a plain dot product in head space. */
    const float q_scale_log2 = bc->attn_scale * ATTN_LOG2E;  /* scores come out in log2 units */
    for (int ti = 0; ti < n_q; ti++) {
        const float *q_tok = bc->q_batch + (size_t)(q_group_start + ti) * bc->n_heads * head_dim;
        for (int g = 0; g < kv_mul; g++) {
            const float *qh = q_tok + (kv_h * kv_mul + g) * head_dim;
            float *qr = q_rows + ((size_t)ti * kv_mul + g) * head_dim;
            for (int d = 0; d < head_dim; d++)
                qr[d] = qh[d] * q_scale_log2;
        }
    }

    /* Q8_0_R8 QK path: quantize the query rows once per task (they are
     * reused by every KV tile, so this is O(n_q*hd) per task instead of
     * per tile). Deltas use the same fp16 round-trip convention as the
     * batched matmul_batch activation quantizer. */
    if (bc->k8_shadow) {
        /* Int8 K shadow: the VNNI R8 kernel reads plain Q8_0 columns and
         * needs no separate deltas. */
        const int nb = head_dim / 32;
        for (int i = 0; i < n_q_padded; i++)
            quantize_row_q8_0(q_rows + (size_t)i * head_dim, q8_rows + (size_t)i * nb, head_dim);
    } else if (bc->qk_mode == ATTN_QK_Q8R8) {
        const int nb = head_dim / 32;
        for (int i = 0; i < n_q_padded; i++) {
            const float *qr = q_rows + (size_t)i * head_dim;
            block_q8_0 *dst = q8_rows + (size_t)i * nb;
            quantize_row_q8_0(qr, dst, head_dim);
            for (int b = 0; b < nb; b++) {
                float d = fp16_to_fp32(dst[b].d);
                int8_t mn = 127, mx = -128;
                for (int j = 0; j < 32; j++) {
                    if (dst[b].qs[j] < mn) mn = dst[b].qs[j];
                    if (dst[b].qs[j] > mx) mx = dst[b].qs[j];
                }
                float dmx = mx > -mn ? (float)mx : (float)(-mn);
                q8_delta[(size_t)i * nb + b] = (dmx != 0.0f) ? (d * dmx / 127.0f) : d;
            }
        }
    }

    /* Initialize M, S, acc */
    for (int i = 0; i < n_q_padded; i++) {
        M[i] = -1e30f;
        S[i] = 0.0f;
    }
    memset(acc, 0, (size_t)n_q_padded * head_dim * sizeof(float));

    /* Tile loop over KV positions.
     *
     * With skipping on, visit the attention sink (tile 0) and the most recent
     * tiles first so the running max M is near its final value early and the
     * skip test (tile max << M) fires on as many middle tiles as possible.
     * Online softmax is order-independent mathematically; this only changes
     * fp rounding, so it is used only when skip_T > 0. */
    const int tk_last = (start_pos + q_group_end - 1) / tile;
    const int n_visit = (tk_last + 1 < n_kv_tiles) ? tk_last + 1 : n_kv_tiles;
    const int n_recent = (bc->skip_T > 0.0f && bc->skip_order)
                       ? (tk_last < ATTN_SKIP_RECENT ? tk_last : ATTN_SKIP_RECENT) : 0;
    for (int it = 0; it < n_visit; it++) {
        int tk;
        if (n_recent == 0)               tk = it;
        else if (it == 0)                tk = 0;
        else if (it <= n_recent)         tk = tk_last - (it - 1);
        else                             tk = it - n_recent;   /* 1 .. tk_last-n_recent */
        int kv_t0 = tk * tile;
        int kv_t1 = kv_t0 + tile;
        if (kv_t1 > start_pos + n_tokens) kv_t1 = start_pos + n_tokens;
        int first_pos = start_pos + q_group_start;
        /* Stop once the tile starts past the last row of this group.
         * (Do NOT also skip tiles past first_pos: when start_pos is not a
         * multiple of the tile size, the group's rows straddle KV tiles.) */
        if (kv_t0 >= start_pos + q_group_end) continue;

        /* Skip tiles entirely BEFORE every row's SWA window */
        if (bc->n_swa > 0) {
            int win_start_first = first_pos - bc->n_swa + 1;
            if (win_start_first < 0) win_start_first = 0;
            if (kv_t1 <= win_start_first) continue;
        }

        int this_tile_size = kv_t1 - kv_t0;
        if (this_tile_size <= 0) continue;

        /* Causal masking is needed whenever the tile has a column beyond the
         * FIRST row's position. Equals the old diagonal test when start_pos is
         * tile-aligned, but also covers unaligned starts. */
        int is_diag = (kv_t1 - 1 > first_pos);

        /* Int8 shadow serves full tiles only; the partial tail keeps the F16 path. */
        const int use_sh = bc->k8_shadow && this_tile_size == tile;

        /* Extract K-tile into contiguous scratch, in the layout the selected
         * QK path wants: byte copy for F16/Q8_0/Q4_0, dequantized (inverse
         * WHT) F32 rows for TQ caches. */
        if (!use_sh) {
            size_t rb = bc->kv_head_stride_k;
            size_t row_stride = bc->kv_row_size_k;
            for (int p = 0; p < this_tile_size; p++) {
                const uint8_t *src = bc->kcache + (size_t)(kv_t0 + p) * row_stride
                                   + kv_h * rb;
                uint8_t *dst = tile_k + (size_t)p * bc->k_rb_gguf;
                attn_pack_k_row(src, dst, bc->kv_type_k, bc->gguf_k, head_dim);
            }
        }

        /* v_sm asks attn_v_prep_run() for a slice-major V tile. It must only be
         * set when THIS build has a slice-major PV consumer, otherwise the
         * generic row-major fallback in attn_process_tile() reads the tile
         * transposed -- silent, no NaN, no OOB case, just garbled text. Keep the
         * two sides structurally linked: ATTN_PV_SM_OK is defined in exactly one
         * place and consulted by both. Do NOT reintroduce a hand-written
         * per-tier condition here. */
#if ATTN_PV_SM_OK && defined(PICOLM_AVX512)
        const int v_sm = (head_dim % 16 == 0 && head_dim <= 512);
#elif ATTN_PV_SM_OK && defined(PICOLM_AVX2)
        const int v_sm = (head_dim % 8 == 0 && head_dim <= 512);
#else
        const int v_sm = 0;
#endif
        /* V-tile extraction is deferred into attn_process_tile() (via v_prep) so
         * a tile whose rows are all skipped never pays for it. */
        attn_v_prep_t vprep = { bc, kv_h, kv_t0, this_tile_size, v_sm, tile_v_f32 };

        /* Build task context and process */
        attn_tile_task_t task;
        memset(&task, 0, sizeof(task));
        task.kv_h = kv_h;
        task.kv_mul = kv_mul;
        task.n_kv_heads = bc->n_kv_heads;
        task.head_dim = head_dim;
        task.tile_size = this_tile_size;
        task.n_q_rows = n_q_padded;
        task.group_token_start = first_pos;
        task.kv_tile_start = kv_t0;
        task.kv_tile_end = kv_t1;
        task.is_diagonal = is_diag;
        task.kv_gguf_k = bc->gguf_k;
        task.kv_row_size_k = bc->kv_row_size_k;
        task.kv_head_stride_k = bc->kv_head_stride_k;
        task.kcache = bc->kcache;
        task.q_rows = q_rows;
        task.scores = scores;
        task.tile_k = tile_k;
        task.tile_v_f32 = tile_v_f32;
        task.qk_mode = bc->qk_mode;
        task.q8_rows = q8_rows;
        task.q8_delta = q8_delta;
        task.k8_rows = k8_rows;
        task.k8r8 = k8r8;
        task.v_sm = v_sm;
        task.k8_shadow_tile = use_sh
            ? (const block_q8_0_r8 *)(bc->k8_shadow + ((size_t)kv_h * bc->n_full_tiles + tk) * bc->k8_tile_bytes)
            : NULL;
        task.M = M;
        task.S = S;
        task.acc = acc;
        task.attn_scale = bc->attn_scale;
        task.n_swa = bc->n_swa;
        task.skip_T = bc->skip_T;
        task.pv_i16 = bc->pv_i16 && v_sm && (this_tile_size & 1) == 0;
        task.v16 = (int16_t *)((uint8_t *)tile_v_f32 + (size_t)tile * head_dim * sizeof(float));
        task.vscale = (float *)(task.v16 + (size_t)tile * head_dim);
        task.v_prep = attn_v_prep_run;
        task.v_prep_arg = &vprep;
        task.v16_ready = 0;
#if defined(PICOLM_AVX512) && defined(__AVX512VNNI__)
        if (bc->v16_shadow && task.pv_i16 && this_tile_size == tile) {
            /* Prebuilt int16 V tile: no extraction, no conversion for this visit. */
            const uint8_t *vb = bc->v16_shadow + ((size_t)kv_h * bc->n_full_tiles_v + tk) * bc->v16_tile_bytes;
            task.v16 = (int16_t *)(uintptr_t)vb;
            task.vscale = (float *)(uintptr_t)(vb + (size_t)tile * head_dim * sizeof(int16_t));
            task.v16_ready = 1;
            task.v_prep = NULL;
        }
#endif

        attn_process_tile(&task, k_tmp_f32);
    }

    /* Normalize and write output */
    {
        static int _dbg_task = 0;
        const char *_dbg = getenv("PICOLM_ATTN_TASK_DBG");
        int _do_dbg = _dbg && _dbg_task < atoi(_dbg);
        if (_do_dbg) _dbg_task++;
        for (int ti = 0; ti < n_q; ti++) {
            for (int g = 0; g < kv_mul; g++) {
                int ri = ti * kv_mul + g;
                float inv_sum = 1.0f / S[ri];
                float *acc_row = acc + ri * head_dim;
                float *out = bc->xb_batch + (size_t)(q_group_start + ti) * bc->xb_stride
                           + (kv_h * kv_mul + g) * head_dim;
                for (int d = 0; d < head_dim; d++)
                    out[d] = acc_row[d] * inv_sum;
                if (_do_dbg && kv_h == 0 && ti < 3) {
                    fprintf(stderr, "[TASK kv_h=0 tg=%d ti=%d ri=%d] M=%g S=%g inv=%g out.sum=%g acc0=%g\n",
                            tg, ti, ri, M[ri], S[ri], inv_sum, out[0] + out[1] + out[2] + out[3], acc_row[0]);
                }
            }
        }
    }
}

static void batch_attention_tiled(
        float *xb_batch, const float *q_batch,
        const uint8_t *kcache, const uint8_t *vcache,
        int n_tokens, int start_pos,
        int n_heads, int n_kv_heads, int head_dim,
        int xb_stride,
        kv_cache_type_t kv_type_k, kv_cache_type_t kv_type_v,
        size_t kv_row_size_k, size_t kv_row_size_v,
        size_t kv_head_stride_k, size_t kv_head_stride_v,
        float attn_scale, int n_swa);

/* Forward declaration for callback to tensor_parallel_for */
static void prefill_attn_task(int flat_idx, void *ctx_ptr);

#include <time.h>

/* ---- Attention timing instrumentation (PICOLM_ATTN_TIMING=1) ---- */
static double attn_timing_total = 0.0;
static long long attn_timing_calls = 0;
static long long attn_timing_tokens = 0;
static long long attn_timing_ctx_sum = 0;   /* sum of start_pos*n_tokens */
static int attn_timing_enabled = -1;

#if !defined(PICOLM_DOS)
static double attn_now_ms(void) {
#if defined(_MSC_VER)
    LARGE_INTEGER f, t; QueryPerformanceFrequency(&f); QueryPerformanceCounter(&t);
    return (double)t.QuadPart / (double)f.QuadPart * 1000.0;
#else
#ifdef CLOCK_MONOTONIC
    struct timespec ts;
    clock_gettime(CLOCK_MONOTONIC, &ts);
    return ts.tv_sec * 1000.0 + ts.tv_nsec / 1000000.0;
#else
    return (double)clock() / (double)CLOCKS_PER_SEC * 1000.0;
#endif
#endif
}
#else
double attn_now_ms(void) { return 0.0; }
#endif

static void attn_timing_report(void) {
    if (attn_timing_calls == 0) return;
    fprintf(stderr, "[ATTN-TIMING] calls=%lld tokens=%lld avg_ctx=%lld total_ms=%.1f ms_per_token_ctx=%.6f\n",
            attn_timing_calls, attn_timing_tokens,
            attn_timing_tokens ? attn_timing_ctx_sum / attn_timing_tokens : 0,
            attn_timing_total,
            attn_timing_tokens ? attn_timing_total / attn_timing_tokens : 0);
}

static void attn_timing_register(void) PICOLM_CONSTRUCTOR;
static void attn_timing_register(void) {
    atexit(attn_timing_report);
}

void batch_attention_layer(
        float *xb_batch, const float *q_batch,
        const uint8_t *kcache, const uint8_t *vcache,
        int n_tokens, int start_pos,
        int n_heads, int n_kv_heads, int head_dim,
        int xb_stride,
        int kv_type_k, int kv_type_v,
        size_t kv_row_size_k, size_t kv_row_size_v,
        size_t kv_head_stride_k, size_t kv_head_stride_v,
        float attn_scale, int n_swa)
{
    double _attn_t0 = 0;
    if (attn_timing_enabled < 0)
        attn_timing_enabled = getenv("PICOLM_ATTN_TIMING") ? 1 : 0;
    if (attn_timing_enabled) _attn_t0 = attn_now_ms();

    /* Build the prefill_attn_ctx for both the original path and the test */
    prefill_attn_ctx_t ctx;
    memset(&ctx, 0, sizeof(ctx));
    ctx.n_heads = n_heads; ctx.n_kv_heads = n_kv_heads; ctx.kv_mul = n_heads / n_kv_heads;
    ctx.head_dim = head_dim; ctx.start_pos = start_pos;
    ctx.kv_type_k = kv_type_k; ctx.kv_type_v = kv_type_v;
    ctx.kv_row_size_k = kv_row_size_k; ctx.kv_row_size_v = kv_row_size_v;
    ctx.kv_head_stride_k = kv_head_stride_k; ctx.kv_head_stride_v = kv_head_stride_v;
    ctx.kcache = kcache; ctx.vcache = vcache;
    ctx.q_batch = q_batch; ctx.xb_batch = xb_batch; ctx.xb_stride = xb_stride;
    ctx.attn_scale = attn_scale;
    ctx.n_swa = n_swa;

    /* For large enough batches, use the tiled/batched attention path which
     * amortizes KV cache load/dequant across multiple query tokens.
     * For small batches, the per-(token,head) path has better parallelism
     * (n_tokens * n_heads tasks vs n_kv_heads * ceil(n_tokens/tile) tasks).
     *
     * Every KV cache type is supported (see attn_tiled_kv_ok): F16 reuses
     * the compact rows, Q8_0/Q4_0 are scored through an integer GEMM on a
     * requantized K tile, and TQ3/TQ4 dequantize the tile once (single-row
     * dequant, amortized over kv_mul*tile query rows). PICOLM_ATTN_TILED_KV
     * restricts the set at runtime: e.g. PICOLM_ATTN_TILED_KV=q8_0 only
     * tiles Q8_0 K+V caches and leaves everything else on the grouped path.
     * PICOLM_ATTN_TILED_KV=none disables tiling for all non-F16 caches.
     *
     * Verified against the grouped path by test_attn_diff (see
     * test_attn_diff_sweep.sh), including unaligned start_pos. */
    static int _layer_call = 0;
    int _layer_idx = _layer_call++;
    static int _tiled_min_tokens = -1, _tiled_eff = 1, _tiled_aggressive = 0;
    if (_tiled_min_tokens < 0) {
        const char *_mt = getenv("PICOLM_ATTN_TILED_MIN_TOKENS");
        _tiled_min_tokens = _mt ? atoi(_mt) : ATTN_TILED_MIN_TOKENS;
        if (_tiled_min_tokens < 1) _tiled_min_tokens = 1;
        const char *_ef = getenv("PICOLM_ATTN_TILED_EFF");
        _tiled_eff = _ef ? atoi(_ef) : ATTN_TILED_EFF_FACTOR;
        if (_tiled_eff < 1) _tiled_eff = 1;
        /* Read ONCE, here (this block runs on the first layer only), never in
         * the hot path below.
         *
         * Default: the tiled-vs-grouped decision is a pure function of SHAPE
         * (token count / KV-head count), never of tensor_get_n_threads().
         * The two paths are both correct but reduce Q.K and P.V with
         * different floating-point accumulation orders, so gating on the
         * thread count made the sampled output depend on -j at a fixed -s
         * seed (e.g. a 32-token prompt with 5 KV heads flips paths at -j 16,
         * producing logit deltas up to ~0.64). Reproducibility across thread
         * counts is a hard contract: same seed -> same output, always.
         *
         * PICOLM_ATTN_TILED_AGGRESSIVE=1 restores the old thread-count
         * heuristic (tiled whenever it would keep the pool busy). That is a
         * throughput mode and is explicitly NOT bit-reproducible across -j. */
        const char *_ag = getenv("PICOLM_ATTN_TILED_AGGRESSIVE");
        _tiled_aggressive = (_ag && _ag[0] && _ag[0] != '0') ? 1 : 0;
    }
    int _n_tiled_tasks = n_kv_heads * ((n_tokens + ATTN_TILE - 1) / ATTN_TILE);
    /* Shape-only gate by default (thread-count independent -> deterministic for
     * any -j). _tiled_aggressive opts back into the -j-sensitive heuristic. */
    int _size_ok = n_tokens >= 2 * ATTN_TILE ||
                   (n_tokens >= _tiled_min_tokens &&
                    (_tiled_aggressive
                         ? (long)_tiled_eff * _n_tiled_tasks >= tensor_get_n_threads()
                         : (long)_n_tiled_tasks >= 1));
    /* Scratch is sized by kv_mul (scores/ms/acc/qr in batch_attention_tiled),
     * so the tiled path handles kv_mul up to 16 (row_max in
     * attn_process_tile is ATTN_TILE * 16). Wider groups still take the
     * grouped path. */
    int _use_tiled = _size_ok && attn_tiled_kv_ok(kv_type_k, kv_type_v) && n_heads / n_kv_heads <= 16;
    if (_use_tiled && !(kv_type_k == KV_CACHE_F16 && kv_type_v == KV_CACHE_F16)) {
        /* Opt-out for quantized caches (unchanged default: tiled). */
        static int _kv_quant_ok = -1;
        if (_kv_quant_ok < 0) {
            const char *_kv = getenv("PICOLM_ATTN_TILED_KV");
            _kv_quant_ok = 1;
            if (_kv && !strcmp(_kv, "none")) _kv_quant_ok = 0;
            else if (_kv && strcmp(_kv, "all") != 0) {
                const char *nm = (kv_type_k == KV_CACHE_Q8_0 && kv_type_v == KV_CACHE_Q8_0) ? "q8_0"
                               : (kv_type_k == KV_CACHE_Q4_0 && kv_type_v == KV_CACHE_Q4_0) ? "q4_0"
                               : (kv_type_k == KV_CACHE_TQ3  && kv_type_v == KV_CACHE_TQ3)  ? "tq3"
                               : (kv_type_k == KV_CACHE_TQ4  && kv_type_v == KV_CACHE_TQ4)  ? "tq4" : "";
                _kv_quant_ok = (nm[0] && strstr(_kv, nm)) ? 1 : 0;
            }
        }
        if (!_kv_quant_ok) _use_tiled = 0;
    }
    {
        /* TEST HOOK: PICOLM_TEST_FORCE_TILED=0 -> grouped path,
         *            =1 -> tiled path regardless of size gate
         * PICOLM_ATTN_TILED_LAYERS=bitmask -> per-layer control (bit l) */
        const char *_ft = getenv("PICOLM_TEST_FORCE_TILED");
        if (_ft) _use_tiled = atoi(_ft);
        const char *_lm = getenv("PICOLM_ATTN_TILED_LAYERS");
        if (_lm) {
            int mask = (int)strtoul(_lm, NULL, 0);
            _use_tiled = (mask >> _layer_idx) & 1;
        }
    }
    {
        static int _dbg_once = 0;
        if (!_dbg_once) {
            _dbg_once = 1;
            const char *pv_label = getenv("PICOLM_ATTN_PV");
            fprintf(stderr, "[BATCH-ATTN] n_tokens=%d start_pos=%d n_heads=%d n_kv_heads=%d "
                    "head_dim=%d xb_stride=%d kv_type=%d/%d kv_row=%lu/%lu kv_hstride=%lu/%lu "
                    "scale=%g n_swa=%d tiled=%d qk=%s pv=%s\n",
                    n_tokens, start_pos, n_heads, n_kv_heads, head_dim, xb_stride,
                    kv_type_k, kv_type_v, (unsigned long)kv_row_size_k, (unsigned long)kv_row_size_v,
                    (unsigned long)kv_head_stride_k, (unsigned long)kv_head_stride_v,
                    attn_scale, n_swa, _use_tiled,
                    attn_qk_label(_use_tiled, kv_type_k, head_dim),
                    /* Must mirror the selection in batch_attention_tiled(): i16
                     * is the default, any other PICOLM_ATTN_PV value means f32. */
#if defined(PICOLM_AVX512) && defined(__AVX512VNNI__)
                    (!(pv_label && strcmp(pv_label, "i16") != 0) && ATTN_TILE <= 128) ? "i16" : "f32"
#else
                    "f32"
#endif
                    );
        }
    }
    if (_use_tiled) {
        batch_attention_tiled(xb_batch, q_batch, kcache, vcache,
                              n_tokens, start_pos,
                              n_heads, n_kv_heads, head_dim,
                              xb_stride,
                              (kv_cache_type_t)kv_type_k, (kv_cache_type_t)kv_type_v,
                              kv_row_size_k, kv_row_size_v,
                              kv_head_stride_k, kv_head_stride_v,
                              attn_scale, n_swa);
    } else {
        /* One dispatch per layer for the whole batch: n_tokens * n_kv_heads
         * independent (token, kv_head) tasks with GQA grouping. Each task
         * scans the causal range once for all kv_mul Q heads sharing this
         * KV head, reducing KV cache reads by kv_mul vs per-Q-head dispatch.
         * Still provides n_tokens * n_kv_heads tasks for thread parallelism
         * (e.g., 13 tokens * 8 kv_heads = 104 tasks on 16 threads). */
        tensor_parallel_for(n_tokens * n_kv_heads, prefill_attn_task_grouped, &ctx);
    }

    if (attn_timing_enabled) {
        double _attn_t1 = attn_now_ms();
        attn_timing_total += _attn_t1 - _attn_t0;
        attn_timing_calls++;
        attn_timing_tokens += n_tokens;
        attn_timing_ctx_sum += (long long)start_pos * n_tokens;
    }
    {
        static int _dbg_call = 0;
        const char *_dump = getenv("PICOLM_ATTN_DUMP_CHECKSUM");
        if (_dump && _dbg_call < atoi(_dump)) {
            _dbg_call++;
            double qsum_in = 0, ksum_in = 0, vsum_in = 0;
            for (int i = 0; i < n_tokens * n_heads * head_dim; i++) qsum_in += q_batch[i];
            for (int p = 0; p < n_tokens + start_pos; p++) {
                const uint16_t *kp = (const uint16_t *)(kcache + (size_t)p * kv_row_size_k);
                const uint16_t *vp = (const uint16_t *)(vcache + (size_t)p * kv_row_size_v);
                for (int d = 0; d < 8; d++) {
                    ksum_in += fp16_to_fp32_lookup(kp[d]);
                    vsum_in += fp16_to_fp32_lookup(vp[d]);
                }
            }
            fprintf(stderr, "[IN %d] qsum=%.4f ksum=%.4f vsum=%.4f\n", _dbg_call, qsum_in, ksum_in, vsum_in);
            {
                const char *df = getenv("PICOLM_ATTN_DUMP_IN");
                const char *dc = getenv("PICOLM_ATTN_DUMP_CALL");   /* which call (= layer, 1-based) to dump; default 2 */
                const char *kvh_s = getenv("PICOLM_ATTN_DUMP_KVH");
                if (df && kvh_s && _dbg_call == (dc ? atoi(dc) : 2)) {
                    /* Subset dump for long contexts (a full 80k-pos dump is ~540 MB): ONE kv head
                     * (its kv_mul q heads), a window of NTOK query tokens ending at TOK0+NTOK, and
                     * K/V for positions [0, start_pos+TOK0+NTOK) of that head only. Replay with the
                     * printed test_attn_diff command (n_kv=1, so the dump layout is self-consistent). */
                    const int kvh = atoi(kvh_s);
                    const char *nt_s = getenv("PICOLM_ATTN_DUMP_NTOK"), *t0_s = getenv("PICOLM_ATTN_DUMP_TOK0");
                    int nt = nt_s ? atoi(nt_s) : 128; if (nt > n_tokens) nt = n_tokens; if (nt < 1) nt = 1;
                    int t0 = t0_s ? atoi(t0_s) : n_tokens - nt; if (t0 < 0) t0 = 0; if (t0 + nt > n_tokens) t0 = n_tokens - nt;
                    const int kvm = n_heads / n_kv_heads;
                    FILE *f = fopen(df, "wb");
                    if (f && kvh >= 0 && kvh < n_kv_heads) {
                        for (int t = 0; t < nt; t++)
                            fwrite(q_batch + ((size_t)(t0 + t) * n_heads + (size_t)kvh * kvm) * head_dim,
                                   sizeof(float), (size_t)kvm * head_dim, f);
                        const int tot = start_pos + t0 + nt;
                        for (int c = 0; c < 2; c++) {
                            const uint8_t *base = c ? vcache : kcache;
                            const size_t rs = c ? kv_row_size_v : kv_row_size_k, hs = c ? kv_head_stride_v : kv_head_stride_k;
                            const size_t hb = (c ? kv_head_stride_v : kv_head_stride_k);
                            for (int pp = 0; pp < tot; pp++) fwrite(base + (size_t)pp * rs + (size_t)kvh * hs, 1, hb, f);
                        }
                        fclose(f);
                        fprintf(stderr, "[DUMP-SUB] kvh=%d window=[%d,%d) pos=%d. Replay:\n"
                                "  ./test_attn_diff %d 1 %d %d %d 0 1 <threads> %s\n",
                                kvh, t0, t0 + nt, tot, kvm, head_dim, nt, start_pos + t0, df);
                    }
                } else
                if (df && _dbg_call == (dc ? atoi(dc) : 2)) {
                    FILE *f = fopen(df, "wb");
                    if (f) {
                        size_t w1 = fwrite(q_batch, sizeof(float), (size_t)n_tokens * n_heads * head_dim, f);
                        size_t w2 = fwrite(kcache, 1, (size_t)(n_tokens + start_pos) * kv_row_size_k, f);
                        size_t w3 = fwrite(vcache, 1, (size_t)(n_tokens + start_pos) * kv_row_size_v, f);
                        fprintf(stderr, "[DUMP] w1=%zu w2=%zu w3=%zu (expect %d, %zu, %zu)\n",
                                w1, w2, w3, (size_t)n_tokens * n_heads * head_dim,
                                (size_t)(n_tokens + start_pos) * kv_row_size_k,
                                (size_t)(n_tokens + start_pos) * kv_row_size_v);
                        fclose(f);
                    }
                }
            }
            double sum = 0, sum2 = 0; int nan_cnt = 0;
            double qsum = 0, ksum = 0, vsum = 0;
            for (int i = 0; i < n_tokens * n_heads * head_dim; i++) {
                float v = xb_batch[i];
                if (isnan(v)) nan_cnt++;
                sum += v; sum2 += (double)v * v;
            }
            /* checksum Q input and first 64 K/V rows of kv head 0 */
            for (int i = 0; i < n_tokens * n_heads * head_dim; i++) {
                float v = q_batch[i];
                qsum += v; 
            }
            for (int p = 0; p < n_tokens + start_pos; p++) {
                const uint16_t *kp = (const uint16_t *)(kcache + (size_t)p * kv_row_size_k);
                const uint16_t *vp = (const uint16_t *)(vcache + (size_t)p * kv_row_size_v);
                for (int d = 0; d < head_dim; d++) {
                    ksum += fp16_to_fp32_lookup(kp[d]);
                    vsum += fp16_to_fp32_lookup(vp[d]);
                }
            }
            {
                int ntok_dbg = n_tokens < 129 ? n_tokens : 129;
                fprintf(stderr, "[ATTN-CALL %d] nt=%d sp=%d out.sum=%.4f out.sum2=%.4f nan=%d q.sum=%.4f k0.sum=%.4f v0.sum=%.4f tiled=%d per_tok=[",
                    _dbg_call, n_tokens, start_pos, sum, sum2, nan_cnt, qsum, ksum, vsum, _use_tiled);
                for (int t = 0; t < ntok_dbg; t++) {
                    double ts_ = 0;
                    for (int h = 0; h < n_heads * head_dim; h++) ts_ += xb_batch[(size_t)t * xb_stride + h];
                    fprintf(stderr, "%s%.6f", t ? "," : "", ts_);
                }
                fprintf(stderr, "]\n");
                const char *dumpf = getenv("PICOLM_ATTN_DUMP_FILE");
                if (dumpf && (_dbg_call == 1 || _dbg_call == 2)) {
                    char p2[512];
                    snprintf(p2, sizeof(p2), "%s.call%d", dumpf, _dbg_call);
                    FILE *df = fopen(p2, "wb");
                    if (df) { fwrite(xb_batch, sizeof(float), (size_t)n_tokens * xb_stride, df); fclose(df); }
                }
            }
        }
    }
}

/* ================================================================
 * Tiled/blocked attention for prefill.
 *
 * Reframes attention as a sequence of small matmul_batch calls,
 * tiling over KV positions. K/V tiles are extracted from the
 * interleaved KV cache into contiguous scratch buffers, then
 * processed through the existing weight-stationary batched matmul
 * infrastructure (same Q8_0 activation-quantization fast paths).
 *
 * Key insight: for GQA models, all kv_mul query heads sharing a KV
 * head see the same K/V tile. So the activation batch for the QK^T
 * matmul is kv_mul * GROUP_SIZE rows, amortizing the K/V tile load
 * across all grouped heads.
 *
 * Online-softmax merge across tiles: standard flash-attention
 * recurrence with per-query running (M, S, acc) state.
 *
 * Causal masking via block-diagonal scheme: GROUP_SIZE == TILE.
 * Tokens are partitioned into groups aligned with KV tile boundaries.
 * For each group, KV tiles before the group's own block are fully
 * visible (dense matmul), the diagonal tile needs row-wise masking,
 * and tiles after are skipped.
 * ================================================================ */

/* Build the GEMM weights for one K tile, in place of the old matmul_batch
 * (which cannot take a quantized K tile from inside a pool worker).
 *
 * Returns a pointer to the weights to use with the task's qk_mode; the
 * number of weight rows is always ts (the Q8R8 path pads to ts8 internally).
 *   ATTN_QK_SGEMM_F32 -> F32 rows (tile_k, dequantized if needed)
 *   ATTN_QK_Q8R8      -> Q8_0_R8 groups in t->k8r8, plain rows in t->k8_rows
 *   ATTN_QK_GEMM      -> the tile as-is (F16 only)
 * `tmp_f32` must hold ts*head_dim floats (Q8R8/F32 modes only).
 */
static const void *attn_build_k_tile(attn_tile_task_t *t, int ts, float *tmp_f32) {
    const int hd = t->head_dim;
    switch (t->qk_mode) {
    case ATTN_QK_Q8R8: {
        /* Source rows are Q8_0 (memcpy'd from cache) or F32 (TQ caches). */
        for (int p = 0; p < ts; p++) {
            if (t->kv_gguf_k == GGUF_TYPE_Q8_0) {
                dequantize_row_q8_0(t->tile_k + (size_t)p * gguf_type_row_size(GGUF_TYPE_Q8_0, hd),
                                    tmp_f32 + (size_t)p * hd, hd);
            } else if (t->kv_gguf_k == GGUF_TYPE_Q4_0) {
                dequantize_row_q4_0(t->tile_k + (size_t)p * gguf_type_row_size(GGUF_TYPE_Q4_0, hd),
                                    tmp_f32 + (size_t)p * hd, hd);
            } else { /* F32 rows already */
                memcpy(tmp_f32 + (size_t)p * hd, t->tile_k + (size_t)p * hd * sizeof(float),
                       (size_t)hd * sizeof(float));
            }
            quantize_row_q8_0(tmp_f32 + (size_t)p * hd, t->k8_rows + (size_t)p * (hd / 32), hd);
        }
        repack_q8_0_to_q8_0_r8(t->k8_rows, t->k8r8, ts, hd);
        return t->k8r8;
    }
    case ATTN_QK_SGEMM_F32:
        if (t->kv_gguf_k == GGUF_TYPE_F32) return t->tile_k;
        for (int p = 0; p < ts; p++) {
            const size_t rb = (t->kv_gguf_k == GGUF_TYPE_F16)
                            ? (size_t)hd * sizeof(uint16_t)
                            : gguf_type_row_size(t->kv_gguf_k, hd);
            dequantize_row(t->tile_k + (size_t)p * rb, tmp_f32 + (size_t)p * hd,
                           hd, t->kv_gguf_k);
        }
        return tmp_f32;
    default:
        return t->tile_k;
    }
}

/* Specialized attention QK^T kernel for F16 KV cache tiles.
 * Computes scores[n_q][ts] = q_rows[n_q][hd] @ K[ts][hd]^T * scale.
 *
 * Unlike the generic sgemm_f16_f32, this kernel:
 *   - Converts K-tile from F16 to F32 ONCE (not per Q-row block)
 *   - Avoids the 1672-byte stack frame of the generic GEMM
 *   - Uses a simple 1 Q-row x 16 K-cols inner loop optimized for
 *     the small tile sizes used in attention (ts <= 64, n_q <= 256)
 *
 * Called once per (kv_head, token_group, kv_tile) visit.
 * Only compiled for AVX-512 (the generic path is used elsewhere). */
/* Process one tile within a (kv_head, token_group) task.
 * Called inline from the task loop.
 * `tmp_f32` is a per-task scratch of ts*head_dim floats used to
 * dequantize/requantize the K tile for the non-F16 QK paths. */
static void attn_process_tile(attn_tile_task_t *t, float *tmp_f32) {
    int n_q = t->n_q_rows;
    int ts = t->tile_size;
    int hd = t->head_dim;
    int is_diag = t->is_diagonal;
    int kv_tile_start = t->kv_tile_start;
    int group_token_start = t->group_token_start;

    /* NOTE: the K tile has ALREADY been extracted from the GQA KV cache into
     * t->tile_k by batch_tiled_task(). It used to be extracted here as well,
     * doubling the K-cache read traffic per tile visit. */

    /* QK^T -> scores[n_q][ts], scores[b*ts + i] = q_rows[b] . K_tile[i].
     * attn_scale * log2(e) is pre-applied to q_rows during gather, so the
     * scores come out in the log2 domain and need no per-tile scaling.
     *
     * Every path here is SERIAL: we are inside a tensor_parallel_for worker,
     * and a nested dispatch on the same pool would deadlock. */
    switch (t->qk_mode) {
    case ATTN_QK_Q8R8: {
        const void *w = attn_build_k_tile(t, ts, tmp_f32);
        /* m = ts rows (K positions, padded to a multiple of 8 below),
         * n = n_q columns (query rows), k = hd values. */
        int ts8 = (ts + 7) & ~7;
        if (ts8 > ATTN_TILE) ts8 = ATTN_TILE;      /* ts <= ATTN_TILE always */
        if (ts8 != ts) {
            /* Zero-pad the weight groups so the row grid is complete: the
             * extra rows score 0 for every query and are masked out below.
             * k8_rows row ts..(ts8-1) still holds the previous tile's data,
             * so it must be cleared explicitly. */
            memset(t->k8_rows + (size_t)ts * (hd / 32), 0,
                   (size_t)(ts8 - ts) * (hd / 32) * sizeof(block_q8_0));
            repack_q8_0_to_q8_0_r8(t->k8_rows, t->k8r8, ts8, hd);
        }
        /* ith=0, nth=1 -> fully serial single pass (we are already inside a
         * pool worker). Activation deltas are the fp16 round-trip ones so the
         * scores match matmul_batch's batched-activation numerics. */
        const int nb = hd / 32;
        sgemm_q8_0_r8_q8_0_d_avx2(ts8, n_q, hd, w, t->q8_rows,
                                  t->q8_delta, nb,
                                  t->scores, (size_t)ts, 0, 1);
        break;
    }
    case ATTN_QK_SGEMM_F32: {
        const float *w = (const float *)attn_build_k_tile(t, ts, tmp_f32);
        /* C[m=ts][n=n_q] = A[m][n_k=hd] * B[n_k][n=n_q], column-major rows of
         * length ldc=ts. picolm_sgemm requires m%4==0 && k%16==0; anything
         * else returns 0 and we fall back to plain dot products. */
        if (!picolm_sgemm(ts, n_q, hd, w, hd, t->q_rows, hd, t->scores, ts,
                          GGUF_TYPE_F32, GGUF_TYPE_F32, 0, 1)) {
            for (int i = 0; i < n_q; i++)
                for (int p = 0; p < ts; p++) {
                    const float *kr = w + (size_t)p * hd;
                    const float *qr = t->q_rows + (size_t)i * hd;
                    float acc = 0.0f;
                    for (int d = 0; d < hd; d++) acc += qr[d] * kr[d];
                    t->scores[(size_t)i * ts + p] = acc;
                }
        }
        break;
    }
    default: {
        if (t->k8_shadow_tile) {
            /* Prebuilt int8 K tile (ts == ATTN_TILE rows, a multiple of 8):
             * scores[c*ts + r], serial (nth=1), inside a pool worker. */
            if (sgemm_q8_0_r8_vnni_q8_0(ts, n_q, hd, t->k8_shadow_tile, t->q8_rows,
                                        t->scores, (size_t)ts, 0, 1))
                break;
#if defined(__AVX2__) || defined(__AVX__)
            /* VNNI unavailable: fall back to AVX2/AVX R8. */
            if (sgemm_q8_0_r8_q8_0_avx2(ts, n_q, hd, t->k8_shadow_tile, t->q8_rows,
                                        t->scores, (size_t)ts, 0, 1))
                break;
#endif
            /* Kernel refused: the K tile was not packed, so build it now. */
            for (int p = 0; p < ts; p++)
                memcpy(t->tile_k + (size_t)p * hd * sizeof(uint16_t),
                       t->kcache + (size_t)(t->kv_tile_start + p) * t->kv_row_size_k
                                 + (size_t)t->kv_h * t->kv_head_stride_k,
                       (size_t)hd * sizeof(uint16_t));
        }
        /* F16 K tile: matmul_batch -> picolm_sgemm(F16/F32) with nth=1. */
        matmul_batch(t->scores, t->q_rows, n_q, t->tile_k, hd, ts, t->kv_gguf_k);
        break;
    }
    }

    /* Causal masking for diagonal tile: for each query row i,
     * only positions [0, i_within_group] are valid.
     * Within the diagonal tile, query row i (0..n_q-1) corresponds to
     * absolute position (group_token_start + i/kv_mul) -- group_token_start
     * is set by the caller as start_pos + q_group_start, i.e. already
     * absolute (see batch_attention_tiled()).
     * The diagonal tile starts at kv_tile_start. The query's causal limit
     * is pos = group_token_start + i/kv_mul.
     * Within this tile, valid columns are [0, pos - kv_tile_start]. */

    if (is_diag) {
        for (int i = 0; i < n_q; i++) {
            int token_idx = i / t->kv_mul;
            int pos = group_token_start + token_idx;
            int valid_cols = pos - kv_tile_start + 1;
            if (valid_cols < 0) valid_cols = 0;
            if (valid_cols > ts) valid_cols = ts;
            float *row = t->scores + i * ts;
            for (int j = valid_cols; j < ts; j++)
                row[j] = -1e30f;
        }
    }

    /* Sliding-window masking: applies to EVERY tile, not just the
     * diagonal one -- a tile fully in the causal past can still contain
     * KV positions older than a row's SWA window and must be masked
     * there too. For row i (absolute position `pos`), valid columns are
     * those with absolute KV position >= max(0, pos - n_swa + 1); columns
     * before that (relative to this tile's start) are masked to -inf,
     * exactly like the causal mask above, just on the other side. */
    if (t->n_swa > 0) {
        for (int i = 0; i < n_q; i++) {
            int token_idx = i / t->kv_mul;
            int pos = group_token_start + token_idx;
            int win_start = pos - t->n_swa + 1;
            if (win_start < 0) win_start = 0;
            int mask_upto = win_start - kv_tile_start; /* columns [0, mask_upto) predate the window */
            if (mask_upto > 0) {
                if (mask_upto > ts) mask_upto = ts;
                float *row = t->scores + i * ts;
                for (int j = 0; j < mask_upto; j++)
                    row[j] = -1e30f;
            }
        }
    }

    /* Online softmax merge:
     * For each query row i:
     *   tile_max[i] = max(scores[i*ts .. (i+1)*ts - 1])
     *   new_M[i] = max(old_M[i], tile_max[i])
     *   corr[i] = exp(old_M[i] - new_M[i])
     *   tile_exp[i*j] = exp(scores[i*j] - new_M[i])
     *   tile_sum[i] = sum(tile_exp[i*0..ts-1])
     *   old_S[i] *= corr[i]
     *   old_acc[i*] *= corr[i]
     *   S[i] = old_S[i] + tile_sum[i]
     *   acc[i*] += tile_exp[i*] @ V_tile (row-major: tile_sum_i = sum_j tile_exp[i*j] * V[j*])
     *
     * For the acc update: tile_exp[n_q x ts] @ V_tile[ts x hd]
     * = matmul_batch(acc_add, tile_exp, n_q, V_tile_T, ts, hd, F32)
     * But V_tile_T would need to be quantized... Instead do it manually.
     *
     * Actually: we can do acc_add = tile_exp @ V_tile as a matmul_batch
     * where V_tile is in F32 format stored [ts][hd].
     * matmul_batch wants weight [d rows][n cols] = [hd rows][ts cols]
     * which is the TRANSPOSE of V_tile. So we need V_t[hd x ts].
     */

    /* Per-row tile_exp buffer (tile_size wide, tile_size <= ATTN_TILE = 64) */
    float tile_exp_buf[ATTN_TILE];

    /* ---- Compute per-row score max ONCE, shared by skip + softmax ---------
     * This eliminates the redundant scalar scan that the old skip decision
     * performed. The softmax merge below needs the same value.
     * n_q can be up to ATTN_TILE * kv_mul (e.g. 64*6=384 for Qwen3.6). */
    float row_max[1024];  /* max n_q = ATTN_TILE * 16 (kv_mul <= 16, see batch_attention_tiled gate) */
#if defined(PICOLM_AVX512)
    {
        for (int i = 0; i < n_q; i++) {
            const float *srow = t->scores + (size_t)i * ts;
            __m512 vmax = _mm512_set1_ps(srow[0]);
            int j = 1;
            for (; j + 15 < ts; j += 16)
                vmax = _mm512_max_ps(vmax, _mm512_loadu_ps(srow + j));
            float rmax = _mm512_reduce_max_ps(vmax);
            for (; j < ts; j++) if (srow[j] > rmax) rmax = srow[j];
            row_max[i] = rmax;
        }
    }
#elif defined(PICOLM_AVX)
    {
        for (int i = 0; i < n_q; i++) {
            const float *srow = t->scores + (size_t)i * ts;
            __m256 vmax = _mm256_set1_ps(srow[0]);
            int j = 1;
            for (; j + 7 < ts; j += 8)
                vmax = _mm256_max_ps(vmax, _mm256_loadu_ps(srow + j));
            row_max[i] = attn_hmax256(vmax);
            for (; j < ts; j++) if (srow[j] > row_max[i]) row_max[i] = srow[j];
        }
    }
#elif defined(PICOLM_NEON_AARCH64)
    {
        for (int i = 0; i < n_q; i++) {
            const float *srow = t->scores + (size_t)i * ts;
            float32x4_t vmax = vdupq_n_f32(srow[0]);
            int j = 1;
            for (; j + 3 < ts; j += 4)
                vmax = vmaxq_f32(vmax, vld1q_f32(srow + j));
            row_max[i] = vmaxvq_f32(vmax);
            for (; j < ts; j++) if (srow[j] > row_max[i]) row_max[i] = srow[j];
        }
    }
#else
    {
        for (int i = 0; i < n_q; i++) {
            const float *srow = t->scores + (size_t)i * ts;
            float rmax = srow[0];
            for (int j = 1; j < ts; j++) if (srow[j] > rmax) rmax = srow[j];
            row_max[i] = rmax;
        }
    }
#endif

    /* ---- Tile / row-block skip decision (opt-in, using precomputed row_max) */
#define ATTN_SKIP_MAXBLK 256
    uint8_t blk_skip[ATTN_SKIP_MAXBLK];
    const int n_blk_rows = (n_q + 15) / 16;
    int any_live = 1;
    if (t->skip_T > 0.0f && n_blk_rows <= ATTN_SKIP_MAXBLK) {
        any_live = 0;
        int n_sk = 0;
        for (int b = 0; b < n_blk_rows; b++) {
            const int r_lo = b * 16, r_hi = (r_lo + 16 < n_q) ? r_lo + 16 : n_q;
            int skip = 1;
            for (int i = r_lo; i < r_hi && skip; i++) {
                /* M == -1e30 (first tile) never skips. */
                if (!(t->M[i] > -1e29f && row_max[i] + t->skip_T < t->M[i])) skip = 0;
            }
            blk_skip[b] = (uint8_t)skip;
            if (skip) n_sk++; else any_live = 1;
        }
        ATTN_STAT_ADD(g_skip_blocks, n_sk);
        ATTN_STAT_ADD(g_skip_blocks_all, n_blk_rows);
        ATTN_STAT_ADD(g_skip_tiles_all, 1);
        if (!any_live) { ATTN_STAT_ADD(g_skip_tiles, 1); return; }
    } else {
        memset(blk_skip, 0, (size_t)(n_blk_rows <= ATTN_SKIP_MAXBLK ? n_blk_rows : ATTN_SKIP_MAXBLK));
    }
    const int skip_on = (t->skip_T > 0.0f && n_blk_rows <= ATTN_SKIP_MAXBLK);
    if (t->v_prep) { t->v_prep(t->v_prep_arg); t->v_prep = NULL; }
#if defined(PICOLM_AVX512) && defined(__AVX512VNNI__)
    const int use_i16 = t->pv_i16 && t->v_sm && n_q <= ATTN_SKIP_MAXBLK * 16;
    float rowc_buf[ATTN_SKIP_MAXBLK * 16];   /* per-row P dequant factor (int16 PV) */
    if (use_i16 && !t->v16_ready) attn_v_to_i16(t->tile_v_f32, t->v16, t->vscale, ts, hd);
#else
    const int use_i16 = 0;
    (void)use_i16;
#endif

    /* Process each query row independently: use precomputed row_max, exp, sum, acc */
    for (int i = 0; i < n_q; i++) {
        float *srow = t->scores + i * ts;
        if (skip_on && blk_skip[i >> 4]) continue;

        float rmax = row_max[i];  /* precomputed above, SIMD */

        /* Update running M. Rescale S/acc only when the max grows by more than
         * ATTN_LAZY_RESCALE_THRESH (log2 units). Otherwise keep the
         * stale M: the 2^x arguments may then be slightly positive (<= THRESH,
         * far from float32 overflow) but acc/S stay mutually consistent, so
         * the final acc/S is mathematically unchanged. THRESH = 0 gives the
         * exact "skip when the max did not move" behaviour. */
        float old_M = t->M[i];
        float new_M = old_M;
        if (rmax > old_M + ATTN_LAZY_RESCALE_THRESH) {
            new_M = rmax;
            t->M[i] = new_M;
            float corr = exp2f(old_M - new_M);

            /* Scale old S and acc by correction */
            t->S[i] *= corr;
            float *acc_row = t->acc + i * hd;
#if defined(PICOLM_AVX512)
            {
                __m512 vc = _mm512_set1_ps(corr);
                for (int d = 0; d + 15 < hd; d += 16)
                    _mm512_storeu_ps(acc_row + d, _mm512_mul_ps(_mm512_loadu_ps(acc_row + d), vc));
                for (int d = (hd / 16) * 16; d < hd; d++)
                    acc_row[d] *= corr;
            }
#elif defined(PICOLM_AVX2)
            {
                __m256 vc = _mm256_set1_ps(corr);
                for (int d = 0; d + 7 < hd; d += 8)
                    _mm256_storeu_ps(acc_row + d, _mm256_mul_ps(_mm256_loadu_ps(acc_row + d), vc));
                for (int d = (hd / 8) * 8; d < hd; d++)
                    acc_row[d] *= corr;
            }
#elif defined(PICOLM_AVX)
            {
                __m256 vc = _mm256_set1_ps(corr);
                for (int d = 0; d + 7 < hd; d += 8)
                    _mm256_storeu_ps(acc_row + d, _mm256_mul_ps(_mm256_loadu_ps(acc_row + d), vc));
                for (int d = (hd / 8) * 8; d < hd; d++)
                    acc_row[d] *= corr;
            }
#elif defined(PICOLM_NEON) || defined(PICOLM_NEON_AARCH64)
            {
                float32x4_t vc = vdupq_n_f32(corr);
                for (int d = 0; d + 3 < hd; d += 4)
                    vst1q_f32(acc_row + d, vmulq_f32(vld1q_f32(acc_row + d), vc));
                for (int d = (hd / 4) * 4; d < hd; d++)
                    acc_row[d] *= corr;
            }
#else
            for (int d = 0; d < hd; d++)
                acc_row[d] *= corr;
#endif
        }

        /* Compute 2^(s[j] - new_M) for this row and accumulate. Scores are in
         * the log2 domain (see ATTN_LOG2E). With the lazy rescale above the
         * argument can be slightly positive (<= ATTN_LAZY_RESCALE_THRESH). */
        float rsum = 0.0f;
#if defined(PICOLM_AVX512)
        {
            __m512 vm = _mm512_set1_ps(new_M);
            __m512 vsum = _mm512_setzero_ps();
            const __m512 vlo = _mm512_set1_ps(ATTN_EXP2_LO);
            int j = 0;
            for (; j + 15 < ts; j += 16) {
                __m512 x = _mm512_sub_ps(_mm512_loadu_ps(srow + j), vm);
                /* Lanes below ATTN_EXP2_LO (incl. masked -1e30) are forced to 0. */
                __mmask16 valid = _mm512_cmp_ps_mask(x, vlo, _CMP_GE_OQ);
                x = _mm512_max_ps(x, vlo);
                /* 2^x = 2^n * 2^r, n = round(x), r in [-0.5, 0.5] */
                __m512 rn = _mm512_roundscale_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m512 r  = _mm512_sub_ps(x, rn);
                /* Degree-6 minimax polynomial (ATTN_EXP2_C*) */
                __m512 p = _mm512_set1_ps(ATTN_EXP2_C6);
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(ATTN_EXP2_C5));
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(ATTN_EXP2_C4));
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(ATTN_EXP2_C3));
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(ATTN_EXP2_C2));
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(ATTN_EXP2_C1));
                p = _mm512_fmadd_ps(p, r, _mm512_set1_ps(1.0f));
                /* 2^rn via bit-trick (vscalefps is slow on Cascade Lake). */
                __m512 e2 = _mm512_castsi512_ps(
                    _mm512_cvtps_epi32(_mm512_add_ps(
                        _mm512_mul_ps(rn, _mm512_set1_ps(8388608.0f)),
                        _mm512_set1_ps(1065353216.0f))));
                __m512 result = _mm512_maskz_mov_ps(valid, _mm512_mul_ps(p, e2));
                _mm512_storeu_ps(tile_exp_buf + j, result);
                vsum = _mm512_add_ps(vsum, result);
            }
            rsum = _mm512_reduce_add_ps(vsum);
            for (; j < ts; j++) {
                tile_exp_buf[j] = exp2f(srow[j] - new_M);
                rsum += tile_exp_buf[j];
            }
        }
#elif defined(PICOLM_AVX2) && defined(__FMA__)
        {
            __m256 vm = _mm256_set1_ps(new_M);
            __m256 vsum = _mm256_setzero_ps();
            const __m256 vlo = _mm256_set1_ps(ATTN_EXP2_LO);
            const __m256i v127 = _mm256_set1_epi32(127);
            int j = 0;
            for (; j + 7 < ts; j += 8) {
                __m256 x = _mm256_sub_ps(_mm256_loadu_ps(srow + j), vm);
                __m256 valid = _mm256_cmp_ps(x, vlo, _CMP_GE_OQ);
                x = _mm256_max_ps(x, vlo);
                __m256 rn = _mm256_round_ps(x, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
                __m256 r  = _mm256_sub_ps(x, rn);
                __m256 p = _mm256_set1_ps(ATTN_EXP2_C6);
                p = AD_FMA(p, r, _mm256_set1_ps(ATTN_EXP2_C5));
                p = AD_FMA(p, r, _mm256_set1_ps(ATTN_EXP2_C4));
                p = AD_FMA(p, r, _mm256_set1_ps(ATTN_EXP2_C3));
                p = AD_FMA(p, r, _mm256_set1_ps(ATTN_EXP2_C2));
                p = AD_FMA(p, r, _mm256_set1_ps(ATTN_EXP2_C1));
                p = AD_FMA(p, r, _mm256_set1_ps(1.0f));
                /* 2^n by exponent-field construction: n in [-125, ~8+], so
                 * n + 127 is in [2, 255) and the result is a normal float. */
                __m256i ni = _mm256_cvtps_epi32(rn);
                __m256 pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_add_epi32(ni, v127), 23));
                __m256 result = _mm256_and_ps(_mm256_mul_ps(p, pow2), valid);
                _mm256_storeu_ps(tile_exp_buf + j, result);
                vsum = _mm256_add_ps(vsum, result);
            }
            rsum = attn_hsum256(vsum);
            for (; j < ts; j++) {
                tile_exp_buf[j] = exp2f(srow[j] - new_M);
                rsum += tile_exp_buf[j];
            }
        }
#elif defined(PICOLM_NEON_AARCH64)
        {
            float32x4_t vm = vdupq_n_f32(new_M);
            float32x4_t vsum = vdupq_n_f32(0.0f);
            const float32x4_t vlo = vdupq_n_f32(ATTN_EXP2_LO);
            const int32x4_t v127 = vdupq_n_s32(127);
            int j = 0;
            for (; j + 3 < ts; j += 4) {
                float32x4_t x = vsubq_f32(vld1q_f32(srow + j), vm);
                uint32x4_t valid = vcgeq_f32(x, vlo);
                x = vmaxq_f32(x, vlo);
                float32x4_t rn = vrndnq_f32(x);
                float32x4_t r  = vsubq_f32(x, rn);
                /* vfmaq_f32(a, b, c) = a + b*c (Horner: ci + p*r) */
                float32x4_t p = vdupq_n_f32(ATTN_EXP2_C6);
                p = vfmaq_f32(vdupq_n_f32(ATTN_EXP2_C5), p, r);
                p = vfmaq_f32(vdupq_n_f32(ATTN_EXP2_C4), p, r);
                p = vfmaq_f32(vdupq_n_f32(ATTN_EXP2_C3), p, r);
                p = vfmaq_f32(vdupq_n_f32(ATTN_EXP2_C2), p, r);
                p = vfmaq_f32(vdupq_n_f32(ATTN_EXP2_C1), p, r);
                p = vfmaq_f32(vdupq_n_f32(1.0f), p, r);
                int32x4_t ni = vcvtnq_s32_f32(rn);
                float32x4_t pow2 = vreinterpretq_f32_s32(vshlq_n_s32(vaddq_s32(ni, v127), 23));
                float32x4_t result = vreinterpretq_f32_u32(
                    vandq_u32(vreinterpretq_u32_f32(vmulq_f32(p, pow2)), valid));
                vst1q_f32(tile_exp_buf + j, result);
                vsum = vaddq_f32(vsum, result);
            }
            rsum = vaddvq_f32(vsum);
            for (; j < ts; j++) {
                tile_exp_buf[j] = exp2f(srow[j] - new_M);
                rsum += tile_exp_buf[j];
            }
        }
#else
        for (int j = 0; j < ts; j++) {
            tile_exp_buf[j] = exp2f(srow[j] - new_M);
            rsum += tile_exp_buf[j];
        }
#endif
        #if defined(PICOLM_AVX512) && defined(__AVX512VNNI__)
        if (use_i16) {
            /* Quantize this row's numerators to int16 in place (int16 row i lives
             * inside float row i/2's storage, which is already consumed), with the
             * row max mapped to ATTN_I16_PMAX. S uses the SAME quantized weights so
             * the normalisation matches what PV actually multiplies. */
            __m512 vmx = _mm512_setzero_ps();
            int j = 0;
            for (; j + 15 < ts; j += 16) vmx = _mm512_max_ps(vmx, _mm512_loadu_ps(tile_exp_buf + j));
            float pmax = _mm512_reduce_max_ps(vmx);
            for (int jj = j; jj < ts; jj++) pmax = tile_exp_buf[jj] > pmax ? tile_exp_buf[jj] : pmax;
            int16_t *qrow = ((int16_t *)t->scores) + (size_t)i * ts;
            if (pmax > 0.0f) {
                const float inv = (float)ATTN_I16_PMAX / pmax;
                const __m512 vinv = _mm512_set1_ps(inv);
                __m512i vsum = _mm512_setzero_si512();
                for (j = 0; j + 15 < ts; j += 16) {
                    __m512i q = _mm512_cvtps_epi32(_mm512_mul_ps(_mm512_loadu_ps(tile_exp_buf + j), vinv));
                    _mm256_storeu_si256((__m256i *)(qrow + j), _mm512_cvtepi32_epi16(q));
                    vsum = _mm512_add_epi32(vsum, q);
                }
                int isum = _mm512_reduce_add_epi32(vsum);
                for (; j < ts; j++) { int q = (int)lrintf(tile_exp_buf[j] * inv); qrow[j] = (int16_t)q; isum += q; }
                rowc_buf[i] = pmax / (float)ATTN_I16_PMAX;
                t->S[i] += rowc_buf[i] * (float)isum;
            } else {
                for (j = 0; j < ts; j++) qrow[j] = 0;
                rowc_buf[i] = 0.0f;
            }
            continue;
        }
#endif
        t->S[i] += rsum;

        /* Keep every row's exponentiated scores live at once, in place in
         * t->scores (srow is not read again after this point), so that the
         * PV accumulation below can be done as a row-blocked pass over all
         * rows instead of one query row at a time. */
        memcpy(srow, tile_exp_buf, (size_t)ts * sizeof(float));
    }

    /* ---- acc += exp(scores) @ V_tile, row-blocked over query rows --------
     *
     * The old form put the query-row loop OUTSIDE this multiply, so for each
     * of n_q rows it re-streamed the whole V tile: n_q * ts * hd * 4 bytes per
     * KV tile, i.e. 64 redundant reads of the same 32 KB at ts=hd=...  The
     * broadcast weight also fed one row's accumulators only, so a single
     * scalar _mm512_set1_ps served 8 FMAs.
     *
     * Here the row block is the inner unit and the head-dim block is the outer
     * unit: one 16-float head slice of V is loaded once and reused across R
     * rows, with R independent accumulator chains. R is chosen so that
     * R * (hd/16) accumulators fit in the 32 zmm registers with room to spare.
     * That cuts V-tile traffic by R and gives R independent FMAs per broadcast.
     *
     * hd=256 is covered by the same code: the head-dim loop walks D_BLK=16
     * chunks, so the working set stays 16 floats per row regardless of hd.
     *
     * Numerical note: this reorders the accumulation of the PV product (row
     * block outer, head-dim block middle, j inner) but keeps the j (KV
     * position) order strictly ascending within each accumulator, exactly as
     * before. Each output element is still a single ascending-j FMA chain, so
     * the result is bit-identical to the per-row kernel. */
    {
        float *pv_acc0 = t->acc; float *pv_sc0 = t->scores; const int pv_nq0 = n_q;
        int pv_rr = 0;
        while (pv_rr < pv_nq0) {
        int pv_re;
        if (skip_on && blk_skip[pv_rr >> 4]) { pv_rr = (pv_rr + 16 < pv_nq0) ? pv_rr + 16 : pv_nq0; continue; }
        pv_re = pv_rr;
        while (pv_re < pv_nq0 && !(skip_on && blk_skip[pv_re >> 4])) pv_re = (pv_re + 16 < pv_nq0) ? pv_re + 16 : pv_nq0;
        /* [pv_rr, pv_re) is a run of live 16-row blocks starting 16-aligned, so
         * the kernels below block exactly as they did for the whole tile. */
        t->acc = pv_acc0 + (size_t)pv_rr * hd; t->scores = pv_sc0 + (size_t)pv_rr * ts; n_q = pv_re - pv_rr;
        {
        const float *v_tile = t->tile_v_f32;
#if defined(PICOLM_AVX512)
        if (t->v_sm) {
#if defined(PICOLM_AVX512) && defined(__AVX512VNNI__)
            if (use_i16)
                attn_pv_i16_avx512(t->acc, (const int16_t *)pv_sc0 + (size_t)pv_rr * ts,
                                   rowc_buf + pv_rr, t->v16, t->vscale, n_q, ts, hd);
            else
#endif
            attn_pv_sm_avx512(t->acc, t->scores, v_tile, n_q, ts, hd);
        } else
        {
            const int D_BLK = 16;                 /* floats per zmm */
            const int n_blk = hd / D_BLK;         /* complete 16-float slices */
            const int R_MAX = 16;                 /* rows per block */
            /* MSVC doesn't accept 'const int' as array bound; use a macro for array sizing */
            #define ATTN_R_MAX 16
#define ATTN_PV_BLOCK(ACC, RN, SBASE, OFF)                                    \
            do {                                                                 \
                /* One db slice, RN rows. V[j] is loaded once per j and reused    \
                 * across all RN rows; the score for row r at position j is        \
                 * scores[r*ts + j]. SBASE is &scores[r0*ts + j] hoisted by the    \
                 * caller so the row index is a constant offset (r*ts) from it.    \
                 * Accumulation stays strictly ascending in j. */                  \
                const float *__v = v_tile + (size_t)OFF;                          \
                for (int j = 0; j < ts; j++) {                                   \
                    __m512 vv = _mm512_loadu_ps(__v + (size_t)j * hd);           \
                    ATTN_UNROLL16                                                \
                    for (int r = 0; r < (RN); r++)                               \
                        ACC[r] = _mm512_fmadd_ps(                                 \
                            vv, _mm512_set1_ps(SBASE[(size_t)r * ts + j]), ACC[r]); \
                }                                                                 \
            } while (0)

            for (int db = 0; db < n_blk; db++) {
                const int off = db * D_BLK;
                int r0 = 0;
                /* Full blocks: RN is the compile-time R_MAX, so GCC emits a
                 * flat, fully unrolled body with no per-row bound test. The
                 * runtime `rn` form it replaced spent more cycles on the loop
                 * bound comparison (cmp $0xN) than on the FMAs themselves
                 * (perf: 11.3% of the function on one cmp). */
                for (; r0 + R_MAX <= n_q; r0 += R_MAX) {
                    __m512 acc[ATTN_R_MAX];
                    ATTN_UNROLL16
                    for (int r = 0; r < R_MAX; r++)
                        acc[r] = _mm512_loadu_ps(t->acc + (size_t)(r0 + r) * hd + off);
                    const float *sbase = t->scores + (size_t)r0 * ts;
                    ATTN_PV_BLOCK(acc, R_MAX, sbase, off);
                    ATTN_UNROLL16
                    for (int r = 0; r < R_MAX; r++)
                        _mm512_storeu_ps(t->acc + (size_t)(r0 + r) * hd + off, acc[r]);
                }
                /* Runtime tail (fewer than R_MAX rows left). */
                if (r0 < n_q) {
                    int rn = n_q - r0;
                    __m512 acc[ATTN_R_MAX];
                    for (int r = 0; r < rn; r++)
                        acc[r] = _mm512_loadu_ps(t->acc + (size_t)(r0 + r) * hd + off);
                    const float *sbase = t->scores + (size_t)r0 * ts;
                    for (int j = 0; j < ts; j++) {
                        __m512 vv = _mm512_loadu_ps(v_tile + (size_t)j * hd + off);
                        for (int r = 0; r < rn; r++)
                            acc[r] = _mm512_fmadd_ps(
                                vv, _mm512_set1_ps(sbase[(size_t)r * ts + j]), acc[r]);
                    }
                    for (int r = 0; r < rn; r++)
                        _mm512_storeu_ps(t->acc + (size_t)(r0 + r) * hd + off, acc[r]);
                }
            }
#undef ATTN_PV_BLOCK
#undef ATTN_R_MAX
            /* Scalar tail for hd % 16 != 0. */
            for (int d = n_blk * D_BLK; d < hd; d++) {
                for (int r = 0; r < n_q; r++) {
                    const float *srow = t->scores + (size_t)r * ts;
                    float a = t->acc[(size_t)r * hd + d];
                    for (int j = 0; j < ts; j++)
                        a += srow[j] * v_tile[(size_t)j * hd + d];
                    t->acc[(size_t)r * hd + d] = a;
                }
            }
        }
#elif ATTN_PV_SM_OK && defined(PICOLM_AVX2)
        /* AVX2 PV multiply. Two layouts, selected by t->v_sm -- see
         * attn_pv_sm_avx2() for why this dispatch is mandatory. */
        if (t->v_sm) {
            attn_pv_sm_avx2(t->acc, t->scores, v_tile, n_q, ts, hd);
        } else
        {
            const int D_BLK = 8;
            const int n_blk = hd / D_BLK;
            const int R_MAX = 4;
            #define ATTN_R_MAX 4
            for (int db = 0; db < n_blk; db++) {
                const int off = db * D_BLK;
                int r0 = 0;
                for (; r0 + R_MAX <= n_q; r0 += R_MAX) {
                    __m256 acc[ATTN_R_MAX];
                    for (int r = 0; r < R_MAX; r++)
                        acc[r] = _mm256_loadu_ps(t->acc + (size_t)(r0 + r) * hd + off);
                    for (int j = 0; j < ts; j++) {
                        __m256 vv = _mm256_loadu_ps(v_tile + (size_t)j * hd + off);
                        for (int r = 0; r < R_MAX; r++) {
                            float s = t->scores[(size_t)(r0 + r) * ts + j];
                            acc[r] = _mm256_fmadd_ps(vv, _mm256_set1_ps(s), acc[r]);
                        }
                    }
                    for (int r = 0; r < R_MAX; r++)
                        _mm256_storeu_ps(t->acc + (size_t)(r0 + r) * hd + off, acc[r]);
                }
                if (r0 < n_q) {
                    int rn = n_q - r0;
                    __m256 acc[ATTN_R_MAX];
                    for (int r = 0; r < rn; r++)
                        acc[r] = _mm256_loadu_ps(t->acc + (size_t)(r0 + r) * hd + off);
                    for (int j = 0; j < ts; j++) {
                        __m256 vv = _mm256_loadu_ps(v_tile + (size_t)j * hd + off);
                        for (int r = 0; r < rn; r++) {
                            float s = t->scores[(size_t)(r0 + r) * ts + j];
                            acc[r] = _mm256_fmadd_ps(vv, _mm256_set1_ps(s), acc[r]);
                        }
                    }
                    for (int r = 0; r < rn; r++)
                        _mm256_storeu_ps(t->acc + (size_t)(r0 + r) * hd + off, acc[r]);
                }
            }
            /* Scalar tail for hd % 8 != 0 */
            for (int d = n_blk * D_BLK; d < hd; d++) {
                for (int r = 0; r < n_q; r++) {
                    const float *srow = t->scores + (size_t)r * ts;
                    float a = t->acc[(size_t)r * hd + d];
                    for (int j = 0; j < ts; j++)
                        a += srow[j] * v_tile[(size_t)j * hd + d];
                    t->acc[(size_t)r * hd + d] = a;
                }
            }
        }
#elif defined(PICOLM_AVX) && defined(__FMA__)
        /* AVX FMA row-blocked PV multiply: 8-wide FMA, up to 4 rows.
         *
         * TODO(slice-major): Same prospect as AVX2 above. See that comment. */
        {
            const int D_BLK = 8;
            const int n_blk = hd / D_BLK;
            const int R_MAX = 4;
            #define ATTN_R_MAX 4
            for (int db = 0; db < n_blk; db++) {
                const int off = db * D_BLK;
                int r0 = 0;
                for (; r0 + R_MAX <= n_q; r0 += R_MAX) {
                    __m256 acc[ATTN_R_MAX];
                    for (int r = 0; r < R_MAX; r++)
                        acc[r] = _mm256_loadu_ps(t->acc + (size_t)(r0 + r) * hd + off);
                    for (int j = 0; j < ts; j++) {
                        __m256 vv = _mm256_loadu_ps(v_tile + (size_t)j * hd + off);
                        for (int r = 0; r < R_MAX; r++) {
                            float s = t->scores[(size_t)(r0 + r) * ts + j];
                            acc[r] = _mm256_fmadd_ps(vv, _mm256_set1_ps(s), acc[r]);
                        }
                    }
                    for (int r = 0; r < R_MAX; r++)
                        _mm256_storeu_ps(t->acc + (size_t)(r0 + r) * hd + off, acc[r]);
                }
                if (r0 < n_q) {
                    int rn = n_q - r0;
                    __m256 acc[ATTN_R_MAX];
                    for (int r = 0; r < rn; r++)
                        acc[r] = _mm256_loadu_ps(t->acc + (size_t)(r0 + r) * hd + off);
                    for (int j = 0; j < ts; j++) {
                        __m256 vv = _mm256_loadu_ps(v_tile + (size_t)j * hd + off);
                        for (int r = 0; r < rn; r++) {
                            float s = t->scores[(size_t)(r0 + r) * ts + j];
                            acc[r] = _mm256_fmadd_ps(vv, _mm256_set1_ps(s), acc[r]);
                        }
                    }
                    for (int r = 0; r < rn; r++)
                        _mm256_storeu_ps(t->acc + (size_t)(r0 + r) * hd + off, acc[r]);
                }
            }
            /* Scalar tail */
            for (int d = n_blk * D_BLK; d < hd; d++) {
                for (int r = 0; r < n_q; r++) {
                    const float *srow = t->scores + (size_t)r * ts;
                    float a = t->acc[(size_t)r * hd + d];
                    for (int j = 0; j < ts; j++)
                        a += srow[j] * v_tile[(size_t)j * hd + d];
                    t->acc[(size_t)r * hd + d] = a;
                }
            }
        }
#undef ATTN_R_MAX
#elif defined(PICOLM_NEON) || defined(PICOLM_NEON_AARCH64)
        /* NEON row-blocked PV multiply.
         *
         * 8-wide D blocking with 8 rows in flight. Each V "double vector"
         * v[off..off+7] is loaded once per j and reused across 8 rows, while
         * 8 rows x 2 vector accumulators (16 live float32x4 registers) keep
         * the FMA pipeline saturated. Measured on Cortex-A720/A520 (8-wide D,
         * R=8) vs the previous 4-wide/R=4 form: 2.9x (0.208 -> 0.071 ms for
         * n_q=64, ts=64, hd=256). Bit-identical to the 4-wide form (same
         * accumulation order per output element). */
        {
            const int D_BLK = 8;              /* two float32x4 per step */
            const int R_MAX = 8;
            const int n_blk = hd / D_BLK;
            for (int db = 0; db < n_blk; db++) {
                const int off = db * D_BLK;
                int r0 = 0;
                for (; r0 + R_MAX <= n_q; r0 += R_MAX) {
                    float32x4_t a0[R_MAX], a1[R_MAX];
                    for (int r = 0; r < R_MAX; r++) {
                        a0[r] = vld1q_f32(t->acc + (size_t)(r0 + r) * hd + off);
                        a1[r] = vld1q_f32(t->acc + (size_t)(r0 + r) * hd + off + 4);
                    }
                    for (int j = 0; j < ts; j++) {
                        float32x4_t v0 = vld1q_f32(v_tile + (size_t)j * hd + off);
                        float32x4_t v1 = vld1q_f32(v_tile + (size_t)j * hd + off + 4);
                        for (int r = 0; r < R_MAX; r++) {
                            float32x4_t sv = vdupq_n_f32(t->scores[(size_t)(r0 + r) * ts + j]);
                            a0[r] = vmlaq_f32(a0[r], v0, sv);
                            a1[r] = vmlaq_f32(a1[r], v1, sv);
                        }
                    }
                    for (int r = 0; r < R_MAX; r++) {
                        vst1q_f32(t->acc + (size_t)(r0 + r) * hd + off, a0[r]);
                        vst1q_f32(t->acc + (size_t)(r0 + r) * hd + off + 4, a1[r]);
                    }
                }
                /* Runtime row tail (n_q not a multiple of R_MAX). */
                if (r0 < n_q) {
                    const int rn = n_q - r0;
                    float32x4_t a0[R_MAX], a1[R_MAX];
                    for (int r = 0; r < rn; r++) {
                        a0[r] = vld1q_f32(t->acc + (size_t)(r0 + r) * hd + off);
                        a1[r] = vld1q_f32(t->acc + (size_t)(r0 + r) * hd + off + 4);
                    }
                    for (int j = 0; j < ts; j++) {
                        float32x4_t v0 = vld1q_f32(v_tile + (size_t)j * hd + off);
                        float32x4_t v1 = vld1q_f32(v_tile + (size_t)j * hd + off + 4);
                        for (int r = 0; r < rn; r++) {
                            float32x4_t sv = vdupq_n_f32(t->scores[(size_t)(r0 + r) * ts + j]);
                            a0[r] = vmlaq_f32(a0[r], v0, sv);
                            a1[r] = vmlaq_f32(a1[r], v1, sv);
                        }
                    }
                    for (int r = 0; r < rn; r++) {
                        vst1q_f32(t->acc + (size_t)(r0 + r) * hd + off, a0[r]);
                        vst1q_f32(t->acc + (size_t)(r0 + r) * hd + off + 4, a1[r]);
                    }
                }
            }
            /* Scalar tail for hd % 8 != 0 (head_dim is 64/128/256 in practice,
             * so this only covers odd models). */
            for (int d = n_blk * D_BLK; d < hd; d++) {
                for (int r = 0; r < n_q; r++) {
                    const float *srow = t->scores + (size_t)r * ts;
                    float a = t->acc[(size_t)r * hd + d];
                    for (int j = 0; j < ts; j++)
                        a += srow[j] * v_tile[(size_t)j * hd + d];
                    t->acc[(size_t)r * hd + d] = a;
                }
            }
        }
#else
        /* The row-blocked AVX-512 form above needs 512-bit registers to be
         * worth it; on other targets keep the simple per-row loop. V is still
         * read once per row here, which is what those builds did before. */
        for (int r = 0; r < n_q; r++) {
            const float *srow = t->scores + (size_t)r * ts;
            float *acc_row = t->acc + (size_t)r * hd;
            for (int d = 0; d < hd; d++) {
                float a = acc_row[d];
                for (int j = 0; j < ts; j++)
                    a += srow[j] * v_tile[(size_t)j * hd + d];
                acc_row[d] = a;
            }
        }
#endif
        }
        pv_rr = pv_re;
        }
        t->acc = pv_acc0; t->scores = pv_sc0; n_q = pv_nq0;
    }

}

static void batch_attention_tiled(
        float *xb_batch, const float *q_batch,
        const uint8_t *kcache, const uint8_t *vcache,
        int n_tokens, int start_pos,
        int n_heads, int n_kv_heads, int head_dim,
        int xb_stride,
        kv_cache_type_t kv_type_k, kv_cache_type_t kv_type_v,
        size_t kv_row_size_k, size_t kv_row_size_v,
        size_t kv_head_stride_k, size_t kv_head_stride_v,
        float attn_scale, int n_swa)
{
    /* kv_head_stride_v is used below in V-tile extraction */
    int kv_mul = n_heads / n_kv_heads;
    int tile = ATTN_TILE;

    /* Clamp tile to n_tokens for small batches */
    if (tile > n_tokens) tile = n_tokens;
    if (tile < 1) tile = 1;

    int n_token_groups = (n_tokens + tile - 1) / tile;
    int n_kv_tiles = (start_pos + n_tokens + tile - 1) / tile;

    /* gguf_k is the format of the K *tile*: for TQ caches the tile holds
     * dequantized F32 rows (inverse WHT applied), so it can go straight into
     * an F32 or an int8 GEMM. gguf_v is the on-disk V format for dequantize_row. */
    gguf_type_t gguf_k = GGUF_TYPE_F16;
    int qk_mode = attn_choose_qk_mode((int)kv_type_k, head_dim, &gguf_k);
    gguf_type_t gguf_v = kv_cache_to_gguf_type((kv_cache_type_t)kv_type_v);
    size_t k_rb_gguf = attn_ktile_row_bytes(gguf_k, head_dim);

    if (n_kv_heads < 1 || n_token_groups < 1) return;

    /* Run all (kv_head, token_group) tasks in parallel via tensor_parallel_for.
     * Each task processes one (kv_head, token_group) pair across ALL KV tiles,
     * with its own pre-allocated scratch buffers (no malloc inside the task). */
    batch_tiled_ctx_t bctx;
    memset(&bctx, 0, sizeof(bctx));
    bctx.xb_batch = xb_batch;
    bctx.q_batch = q_batch;
    bctx.kcache = kcache;
    bctx.vcache = vcache;
    bctx.n_tokens = n_tokens;
    bctx.start_pos = start_pos;
    bctx.n_heads = n_heads;
    bctx.n_kv_heads = n_kv_heads;
    bctx.kv_mul = kv_mul;
    bctx.head_dim = head_dim;
    bctx.xb_stride = xb_stride;
    bctx.kv_type_k = (int)kv_type_k;
    bctx.kv_type_v = (int)kv_type_v;
    bctx.kv_row_size_k = kv_row_size_k;
    bctx.kv_row_size_v = kv_row_size_v;
    bctx.kv_head_stride_k = kv_head_stride_k;
    bctx.kv_head_stride_v = kv_head_stride_v;
    bctx.attn_scale = attn_scale;
    bctx.n_swa = n_swa;
    bctx.tile = tile;
    bctx.n_token_groups = n_token_groups;
    bctx.n_kv_tiles = n_kv_tiles;
    {   /* tile/row-block skipping (default T=8) */
        const char *e = getenv("PICOLM_ATTN_SKIP_T");
        bctx.skip_T = e ? (float)atof(e) : 8.0f;
        if (bctx.skip_T < 0.0f) bctx.skip_T = 0.0f;
        const char *o = getenv("PICOLM_ATTN_SKIP_ORDER");
        bctx.skip_order = (o && atoi(o) == 0) ? 0 : 1;
    }
    {   /* int16 PV (default where AVX-512 VNNI exists) */
        const char *pvm = getenv("PICOLM_ATTN_PV");
#if defined(PICOLM_AVX512) && defined(__AVX512VNNI__)
        /* Default on. PICOLM_ATTN_PV=f32 (or any value other than "i16") keeps
         * the fp32 FMA PV kernel; PICOLM_ATTN_PV=i16 is still accepted so old
         * scripts keep working.
         *
         * Overflow bound, from the kernel header: 64 j * 8191 * 2047 = 1.07e9
         * < 2^31, valid for ts <= 128. ATTN_TILE is 64 and a tail tile is never
         * larger, so it holds for every tile the tiled path can produce -- the
         * check below makes that explicit rather than assumed, and falls back
         * to fp32 if a future tile size breaks the precondition. */
        int want = !(pvm && strcmp(pvm, "i16") != 0);   /* on unless set to something else */
        bctx.pv_i16 = want && (ATTN_TILE <= 128);
        if (want && ATTN_TILE > 128)
            fprintf(stderr, "WARN: int16 PV disabled: ATTN_TILE=%d exceeds the "
                            "int32 accumulator bound (ts <= 128)\n", ATTN_TILE);
#else
        (void)pvm;
#endif
    }
    bctx.gguf_k = gguf_k;
    bctx.gguf_v = gguf_v;
    bctx.k_rb_gguf = k_rb_gguf;
    bctx.qk_mode = qk_mode;
    bctx.q_rot = 0;

    /* Optional int8 K shadow (F16 K cache + full 64-row tiles only). */
    int use_k8 = 0;
    if (kv_type_k == KV_CACHE_F16 && qk_mode == ATTN_QK_GEMM && tile == ATTN_TILE) {
        int n_full = 0; size_t tb = 0;
        const uint8_t *sh = attn_k8_shadow_build(kcache, start_pos + n_tokens, n_kv_heads, head_dim,
                                                 kv_row_size_k, kv_head_stride_k, &n_full, &tb);
        if (sh) {
            bctx.k8_shadow = sh; bctx.k8_tile_bytes = tb; bctx.n_full_tiles = n_full;
            use_k8 = 1;
            static int _once = 0;
            if (!_once) { _once = 1; fprintf(stderr, "[BATCH-ATTN] int8 K shadow + VNNI QK enabled (default)\n"); }
        }
    }

#if defined(PICOLM_AVX512) && defined(__AVX512VNNI__)
    /* int16 V shadow (F16 V cache, full tiles). PICOLM_ATTN_V16SH=0 disables (A/B). */
    if (bctx.pv_i16 && kv_type_v == KV_CACHE_F16 && tile == ATTN_TILE && head_dim % 16 == 0) {
        const char *e = getenv("PICOLM_ATTN_V16SH");
        if (!(e && atoi(e) == 0)) {
            int n_full = 0; size_t tb = 0;
            const uint8_t *sh = attn_v16_shadow_build(vcache, start_pos + n_tokens, n_kv_heads, head_dim,
                                                      kv_row_size_v, kv_head_stride_v, &n_full, &tb);
            if (sh) { bctx.v16_shadow = sh; bctx.v16_tile_bytes = tb; bctx.n_full_tiles_v = n_full; }
        }
    }
#endif

    /* Pre-allocate scratch for all tasks. Each task needs:
     *   scores: kv_mul*tile * tile floats
     *   M,S:    kv_mul*tile floats each
     *   acc:    kv_mul*tile * head_dim floats
     *   q_rows: kv_mul*tile * head_dim floats
     *   tile_k: tile * k_rb_gguf bytes
     *   tile_v: tile * head_dim floats
     *   q8/k8:  per-QK-mode scratch (see q8_per/k8_per below)
     * We allocate a pool of scratch spaces, one per possible concurrent task.
 * The maximum concurrent tasks equals the thread count. */
    int n_tasks = n_kv_heads * n_token_groups;
    /* Scratch slots must cover the maximum number of concurrently running
     * tasks. tensor_parallel_for runs up to pool_total_threads(n_threads)
     * tasks at once (one per pool thread), so cap at the THREAD COUNT, not
     * an arbitrary 16. The old cap of 16 made slot = task_idx % 16 alias
     * between concurrently running tasks whenever active > 16 (e.g. 24
     * threads: thread 0 on idx 0 and thread 8 on idx 112 both use slot 0),
     * silently corrupting attention scratch (scores/acc) for prompts long
     * enough to spawn > 16 tasks. Cost: ~370KB per slot x n_threads. */
    int max_concurrent;
    {
        int nth = tensor_get_n_threads();
        max_concurrent = n_tasks < nth ? n_tasks : nth;
    }
    size_t scores_per = (size_t)kv_mul * tile * tile * sizeof(float);
    size_t ms_per     = (size_t)kv_mul * tile * sizeof(float);
    size_t acc_per    = (size_t)kv_mul * tile * head_dim * sizeof(float);
    size_t qr_per     = (size_t)kv_mul * tile * head_dim * sizeof(float);
    size_t tk_per     = (size_t)tile * k_rb_gguf;
    size_t tv_per     = (size_t)tile * head_dim * sizeof(float)
                      + (size_t)tile * head_dim * sizeof(int16_t)
                      + (size_t)head_dim * sizeof(float) + 64;
    /* Extra scratch for the non-F16 QK paths. Kept at 1 byte when unused so
     * the slot layout always has the same number of regions. */
    size_t q8_per = 1, q8_half = 0, k8_per = 1, k8_half = 0, f32t_per = 1;
    if (use_k8) {
        const int nb = head_dim / 32;
        size_t qrows = (size_t)kv_mul * tile;
        q8_half = qrows * nb * sizeof(block_q8_0);
        q8_per = q8_half + qrows * nb * sizeof(float);   /* delta half unused by VNNI; keeps layout uniform */
    }
    if (qk_mode == ATTN_QK_Q8R8) {
        const int nb = head_dim / 32;
        size_t qrows = (size_t)kv_mul * tile;
        size_t krows = (size_t)ATTN_TILE;   /* padded tile rows */
        q8_half = qrows * nb * sizeof(block_q8_0);
        q8_per = q8_half + qrows * nb * sizeof(float);
        k8_half = krows * nb * sizeof(block_q8_0);
        k8_per = k8_half + krows * nb * sizeof(block_q8_0_r8);
        f32t_per = (size_t)tile * head_dim * sizeof(float);  /* dequant staging */
    } else if (qk_mode == ATTN_QK_SGEMM_F32 && gguf_k != GGUF_TYPE_F32) {
        f32t_per = (size_t)tile * head_dim * sizeof(float);  /* F32 dequant tile */
    }
    /* Must match the ATTN_ALIGN4() rounding in batch_tiled_task's layout, or
     * slot N+1 starts at a different offset than the task believes and every
     * region after tile_k is misaligned again. */
    #define ATTN_ALIGN4(n) (((n) + 3u) & ~(size_t)3u)
    /* The final ATTN_ALIGN4 is essential: the per-task stride itself must be a
     * multiple of 4 or slot N+1 begins at a misaligned address and every float
     * region in it is misaligned again, however carefully each region inside
     * one slot is laid out. (Measured: with unaligned tk_per/q8_per/k8_per the
     * stride came out 96393, so slot 1 started at ...803 and UBSan flagged the
     * very first float store in the slot.) */
    size_t scratch_per_task = ATTN_ALIGN4(scores_per + 2*ms_per + acc_per + qr_per
                            + ATTN_ALIGN4(tk_per) + tv_per
                            + ATTN_ALIGN4(q8_per) + ATTN_ALIGN4(k8_per) + f32t_per);
    #undef ATTN_ALIGN4
    size_t total_scratch = (size_t)max_concurrent * scratch_per_task;

    /* Scratch pool: pre-allocated, sliced per concurrent task.
     * Uses mmap + guard page on UNIX to catch overflows; malloc on WIN32.
     * Guard page requires page-aligned boundary -- if mprotect fails we
     * fall back to malloc so cleanup can't mix free() and munmap(). */
    uint8_t *scratch_pool;
    int scratch_is_mmap = 0;
#if !defined(_WIN32) && !defined(PICOLM_DOS)
    {
        size_t pg = (size_t)getpagesize();
        size_t aligned = (total_scratch + pg - 1) & ~(pg - 1);
        uint8_t *pool = mmap(NULL, aligned + pg,
                             PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
        if (pool != MAP_FAILED &&
            mprotect(pool + aligned, pg, PROT_NONE) == 0) {
            scratch_pool = pool;
            scratch_is_mmap = 1;
        } else {
            scratch_pool = malloc(total_scratch);
        }
        (void)pg;
    }
#else
    scratch_pool = malloc(total_scratch);
#endif
    if (!scratch_pool) {
        /* OOM: fall back to the per-(token,head) non-tiled path */
        prefill_attn_ctx_t ctx;
        memset(&ctx, 0, sizeof(ctx));
        ctx.n_heads = n_heads; ctx.n_kv_heads = n_kv_heads; ctx.kv_mul = kv_mul;
        ctx.head_dim = head_dim; ctx.start_pos = start_pos;
        ctx.kv_type_k = (int)kv_type_k; ctx.kv_type_v = (int)kv_type_v;
        ctx.kv_row_size_k = kv_row_size_k; ctx.kv_row_size_v = kv_row_size_v;
        ctx.kv_head_stride_k = kv_head_stride_k; ctx.kv_head_stride_v = kv_head_stride_v;
        ctx.kcache = kcache; ctx.vcache = vcache;
        ctx.q_batch = q_batch; ctx.xb_batch = xb_batch; ctx.xb_stride = xb_stride;
        ctx.attn_scale = attn_scale;
        ctx.n_swa = n_swa;
        tensor_parallel_for(n_tokens * n_kv_heads, prefill_attn_task_grouped, &ctx);
        return;
    }
    bctx.scratch_pool = scratch_pool;
    bctx.scratch_per_task = scratch_per_task;
    bctx.scores_per = scores_per;
    bctx.ms_per = ms_per;
    bctx.acc_per = acc_per;
    bctx.qr_per = qr_per;
    bctx.tk_per = tk_per;
    bctx.tv_per = tv_per;
    bctx.q8_per = q8_per;
    bctx.q8_half = q8_half;
    bctx.k8_per = k8_per;
    bctx.k8_half = k8_half;
    bctx.f32t_per = f32t_per;
    bctx.max_concurrent = max_concurrent;

    /* Strided dispatch: task index -> (kv_head, token_group) with work growing
     * linearly with the group index (causal: group g sees g+1 KV tiles).
     * Contiguous chunking hands the last thread ~4x the work of the first
     * (measured: 226ms avg wall per layer vs 57ms perfectly-balanced).
     * Striding interleaves heavy and light tasks across threads so every
     * thread's total converges to the mean. Scratch slots stay safe: with
     * stride = active, in-flight indices are t + w*active, so idx % active
     * is unique per in-flight task (given max_concurrent >= active). */
    tensor_parallel_for_strided(n_tasks, batch_tiled_task, &bctx);
    if (bctx.skip_T > 0.0f) {
        const char *st = getenv("PICOLM_ATTN_SKIP_STATS");
        if (st && atoi(st)) {
            fprintf(stderr, "[ATTN-SKIP] T=%.1f tiles fully skipped %lu/%lu (%.1f%%)  16-row blocks skipped %lu/%lu (%.1f%%)\n",
                    bctx.skip_T, g_skip_tiles, g_skip_tiles_all,
                    g_skip_tiles_all ? 100.0 * g_skip_tiles / g_skip_tiles_all : 0.0,
                    g_skip_blocks, g_skip_blocks_all,
                    g_skip_blocks_all ? 100.0 * g_skip_blocks / g_skip_blocks_all : 0.0);
        }
        g_skip_tiles = g_skip_tiles_all = g_skip_blocks = g_skip_blocks_all = 0;
    }
    /* Release the pool */
#ifndef _WIN32
    if (scratch_is_mmap) {
        size_t pg = (size_t)getpagesize();
        size_t aligned = (total_scratch + pg - 1) & ~(pg - 1);
        munmap(scratch_pool, aligned + pg);
    } else
#endif
    {
        free(scratch_pool);
    }
}
