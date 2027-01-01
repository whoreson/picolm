/* ================================================================
 * IQ5_K (GGUF type 140) x Q8_K kernels
 * ================================================================
 * Layout per 256-value block (see quant.h block_iq5_k):
 *   d (fp16), extra (1 LUT-select bit per 16-value group),
 *   scales_h[4] (2 bits/scale), scales_l[8] (4 bits/scale),
 *   qs[128] (4-bit low), qh[32] (1-bit high).
 * Per 64-value sub-block, 4 groups of 16: scale = 6-bit signed
 * (scales_l nibble | scales_h 2-bit field) - 32, LUT half from
 * the group's extra bit. Value = d * scale * iq5nl_values[idx].
 *
 * Kernels:
 *  - vec_dot_iq5_k_q8_k_avx2/avx512: decode-once per block into an
 *    int8 LUT-value array (vectorized group decode), then a
 *    maddubs/dpbusd group dot.
 *  - iq5_k_batch_avx2/avx512: decode once per row, dot against
 *    every activation column.
 *  - sgemm_iq5_k_q8_k_r8t (AVX2): decode-once R8 GEMM. 8 weight rows
 *    are decoded once per column panel into a transposed int8
 *    scratch (per-16-value-group int16 scales, 8 fp32 row scales),
 *    then a sign+maddubs+madd tile streams the scratch.
 *  - sgemm_iq5_k_q8_k_r8v (AVX-512 VNNI + VL): same scratch but
 *    weights stored as w+128 (unsigned operand) with -128*bsum group
 *    seeds, dpbusd inner loop.
 * ================================================================ */

#include "quant.h"
#include <stdlib.h>
#include <stdio.h>
#include <string.h>

#if defined(__x86_64__) || defined(__i386__)
#  if __GNUC__ >= 4 && __GNUC_MINOR__ >= 7
#    include <immintrin.h>
#  else
#    if defined(__SSE__) || defined(__SSE2__) || defined(__SSSE3__) || defined(__SSE4_1__) || defined(__AVX__)
#      include <xmmintrin.h>
#      include <emmintrin.h>
#      ifdef __SSSE3__
#        include <tmmintrin.h>
#      endif
#      ifdef __SSE4_1__
#        include <smmintrin.h>
#      endif
#    endif
#  endif
#endif

/* Decode one IQ5_K block into LUT values w[0..255] (signed int8) and
 * per-16-group scales dl[0..15] (6-bit signed ints). */
static void iq5_decode_block(const block_iq5_k *x, int8_t w[256], int dl[16]) {
    const uint8_t *qs = x->qs;
    const uint8_t *qh = x->qh;
    const uint8_t *sl = x->scales_l;
    const uint8_t *sh = x->scales_h;
    uint16_t extra = x->extra;
    int shift = 0;
    for (int ib64 = 0; ib64 < QK_K / 64; ++ib64) {
        dl[4*ib64+0] = (((sl[2*ib64+0] & 0xf) | ((sh[ib64] << 4) & 0x30)) - 32);
        dl[4*ib64+1] = (((sl[2*ib64+0] >>  4) | ((sh[ib64] << 2) & 0x30)) - 32);
        dl[4*ib64+2] = (((sl[2*ib64+1] & 0xf) | ((sh[ib64] >> 0) & 0x30)) - 32);
        dl[4*ib64+3] = (((sl[2*ib64+1] >>  4) | ((sh[ib64] >> 2) & 0x30)) - 32);
        const int8_t *values1 = iq5nl_values + ((extra & 1) << 5);
        const int8_t *values2 = iq5nl_values + ((extra & 2) << 4);
        const int8_t *values3 = iq5nl_values + ((extra & 4) << 3);
        const int8_t *values4 = iq5nl_values + ((extra & 8) << 2);
        for (int j = 0; j < 16; ++j) {
            w[j+ 0] = values1[(qs[j+ 0] & 0xf) | (((qh[j+ 0] >> shift) & 1) << 4)];
            w[j+16] = values2[(qs[j+16] & 0xf) | (((qh[j+16] >> shift) & 1) << 4)];
            w[j+32] = values3[(qs[j+ 0] >>  4) | (((qh[j+ 0] >> shift) & 2) << 3)];
            w[j+48] = values4[(qs[j+16] >>  4) | (((qh[j+16] >> shift) & 2) << 3)];
        }
        qs += 32;
        w += 64;
        extra >>= 4;
        shift += 2;
        if (shift == 8) { qh += 32; shift = 0; }
    }
}

#if defined(PICOLM_NEON)
#include <arm_neon.h>
/* ================================================================
 * Pure NEON (no DOTPROD / I8MM) IQ5_K x Q8_K kernels.
 * Decode: one 16-value group per vqtbl2q_u8 -- the 5-bit index is
 * nibble | qh_bit<<4, and the 32-entry table (iq5nl_values half
 * selected by the group's extra bit) is the two 16-byte registers
 * vqtbl2q looks into. Dot: vmull_s8 + vpaddlq_s16, no SDOT.
 * ================================================================ */
static inline int iq5_neon_scale(const block_iq5_k *x, int g) {
    const int ib64 = g >> 2, p = g & 3;
    const int nib = (x->scales_l[2 * ib64 + (p >> 1)] >> (4 * (p & 1))) & 0xf;
    const int h = x->scales_h[ib64];
    const int ext = (p == 0) ? ((h << 4) & 0x30) : (p == 1) ? ((h << 2) & 0x30)
                : (p == 2) ? (h & 0x30) : ((h >> 2) & 0x30);
    return (nib | ext) - 32;
}

static inline int8x16_t iq5_neon_decode_group(const block_iq5_k *x, int g,
                                              const int8x16_t tbl[4]) {
    const int ib64 = g >> 2, p = g & 3;
    const uint8x16_t qs = vld1q_u8(x->qs + 32 * ib64 + (p & 1) * 16);
    const uint8x16_t qh = vld1q_u8(x->qh + (p & 1) * 16);
    const int qh_bit = 2 * ib64 + (p >= 2);
    uint8x16_t idx = p >= 2 ? vshrq_n_u8(qs, 4) : vandq_u8(qs, vdupq_n_u8(0x0f));
    uint8x16_t b = vandq_u8(qh, vdupq_n_u8((uint8_t)(1u << qh_bit)));
    switch (qh_bit) {
    case 0: break;
    case 1: b = vshrq_n_u8(b, 1); break;
    case 2: b = vshrq_n_u8(b, 2); break;
    case 3: b = vshrq_n_u8(b, 3); break;
    case 4: b = vshrq_n_u8(b, 4); break;
    case 5: b = vshrq_n_u8(b, 5); break;
    case 6: b = vshrq_n_u8(b, 6); break;
    default: b = vshrq_n_u8(b, 7); break;
    }
    b = vandq_u8(b, vdupq_n_u8(1));
    idx = vorrq_u8(idx, vshlq_n_u8(b, 4));
    uint8x16x2_t t2;
    t2.val[0] = vreinterpretq_u8_s8(((x->extra >> g) & 1) ? tbl[2] : tbl[0]);
    t2.val[1] = vreinterpretq_u8_s8(((x->extra >> g) & 1) ? tbl[3] : tbl[1]);
    return vreinterpretq_s8_u8(vqtbl2q_u8(t2, idx));
}

static inline void iq5_neon_load_tables(int8x16_t tbl[4]) {
    tbl[0] = vld1q_s8(iq5nl_values + 0);
    tbl[1] = vld1q_s8(iq5nl_values + 16);
    tbl[2] = vld1q_s8(iq5nl_values + 32);
    tbl[3] = vld1q_s8(iq5nl_values + 48);
}

static inline int32_t iq5_neon_dot16(int8x16_t w, const int8_t *q8) {
    const int8x16_t a = vld1q_s8(q8);
    const int16x8_t p0 = vmull_s8(vget_low_s8(w), vget_low_s8(a));
    const int16x8_t p1 = vmull_s8(vget_high_s8(w), vget_high_s8(a));
    const int32x4_t s = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
    return vgetq_lane_s32(s, 0) + vgetq_lane_s32(s, 1)
         + vgetq_lane_s32(s, 2) + vgetq_lane_s32(s, 3);
}

void vec_dot_iq5_k_q8_k_neon(const void *vx, const void *wy, int n, float *out) {
    const block_iq5_k *x = (const block_iq5_k *)vx;
    const block_q8_K *y = (const block_q8_K *)wy;
    const int nb = n / QK_K;
    float sumf = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        int8x16_t tbl[4];
        iq5_neon_load_tables(tbl);
        const float dd = fp16_to_fp32_lookup(x[ibl].d) * y[ibl].d;
        int32_t block_sum = 0;
        for (int g = 0; g < 16; ++g) {
            block_sum += iq5_neon_scale(&x[ibl], g)
                       * iq5_neon_dot16(iq5_neon_decode_group(&x[ibl], g, tbl),
                                        y[ibl].qs + 16 * g);
        }
        sumf += dd * (float)block_sum;
    }
    *out = sumf;
}

/* Decode-once per row, dot against every activation column. */
static void iq5_k_batch_neon(const void *vx, const void *wy, size_t y_stride,
                             int n, int ncols, float *out) {
    const block_iq5_k *x = (const block_iq5_k *)vx;
    const int nb = n / QK_K;
    for (int ibl = 0; ibl < nb; ++ibl) {
        int8_t w[256];
        int dl[16];
        int8x16_t tbl[4];
        iq5_neon_load_tables(tbl);
        for (int g = 0; g < 16; ++g) {
            vst1q_s8(w + 16 * g, iq5_neon_decode_group(&x[ibl], g, tbl));
            dl[g] = iq5_neon_scale(&x[ibl], g);
        }
        const float d = fp16_to_fp32_lookup(x[ibl].d);
        for (int c = 0; c < ncols; ++c) {
            const block_q8_K *yb = (const block_q8_K *)((const char *)wy + (size_t)c * y_stride) + ibl;
            int32_t block_sum = 0;
            for (int g = 0; g < 16; ++g)
                block_sum += dl[g] * iq5_neon_dot16(vld1q_s8(w + 16 * g), yb->qs + 16 * g);
            out[c] += d * yb->d * (float)block_sum;
        }
    }
}
#endif /* PICOLM_NEON */

#if defined(PICOLM_AVX2) && defined(__AVX2__)
/* One 16-value group decoded with pshufb: qs byte (low/high nibble) +
 * qh byte bit (shifted by 2*(ib64&3), bit 0 or 1) selects a
 * iq5nl_values entry. */
static inline __m128i iq5_group128(const block_iq5_k *x, int g) {
    const int ib64 = g >> 2, p = g & 3;
    const uint8_t *qs = x->qs + 32 * ib64 + (p & 1) * 16;
    const uint8_t *qh = x->qh + 32 * (ib64 >> 2) + (p & 1) * 16;
    const int shift = 2 * (ib64 & 3);
    const __m128i v = _mm_loadu_si128((const __m128i *)qs);
    __m128i lo = p < 2 ? _mm_and_si128(v, _mm_set1_epi8(0x0f))
                       : _mm_and_si128(_mm_srli_epi16(v, 4), _mm_set1_epi8(0x0f));
    __m128i bit = _mm_and_si128(_mm_loadu_si128((const __m128i *)qh),
                               _mm_set1_epi8(p < 2 ? (1 << shift) : (2 << shift)));
    /* srli_epi16 shifts 16-bit words: only bit 0 of each byte is
     * trustworthy after the shift; mask the neighbours off. */
    bit = _mm_and_si128(_mm_srli_epi16(bit, shift + (p >= 2)), _mm_set1_epi8(1));
    /* The qh bit is the 5th index bit in both cases: mask each
     * byte to the single shifted bit (slli_epi16 shifts 16-bit
     * words, so neighbours would otherwise bleed in). */
    const __m128i idx = _mm_or_si128(lo, _mm_and_si128(_mm_slli_epi16(bit, 4), _mm_set1_epi8(0x10)));
    /* pshufb only uses the low 4 bits: split the 32-entry table in
     * half and select per byte on idx bit 4. */
    const int8_t *lut = iq5nl_values + (((x->extra >> g) & 1) * 32);
    const __m128i lo16 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)lut),
                                           _mm_and_si128(idx, _mm_set1_epi8(0x0f)));
    const __m128i hi16 = _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)(lut + 16)),
                                           _mm_and_si128(idx, _mm_set1_epi8(0x0f)));
    const __m128i hi = _mm_cmpgt_epi8(idx, _mm_set1_epi8(15));
    return _mm_blendv_epi8(lo16, hi16, hi);
}

/* Vectorized scale decode: the scalar per-byte version cost
 * ~100 instructions per block and dominated vec_dot. dl is
 * int16_t (scales are -32..31); callers widen on use. */
static inline void iq5_decode_scales(const block_iq5_k *x, int16_t dl[16]) {
    /* dl[g] = nibble(scales_l[g/2], g&1) | ext(scales_h[g/4], g%4) - 32.
     * Nibbles: lo = low nibbles of the 8 scale bytes, hi =
     * _mm_srli_epi16(v, 4) & 0x0f0f (word shift moves each byte's
     * high nibble into its low nibble). unpacklo interleaves lo[i],
     * hi[i] as nib[2i], nib[2i+1]. Then one OR, one widening, one
     * subtract - ~10 vector ops total. */
    const __m128i sl = _mm_loadl_epi64((const __m128i *)x->scales_l);
    const __m128i lo = _mm_and_si128(sl, _mm_set1_epi8(0x0f));
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(sl, 4), _mm_set1_epi16(0x0f0f));
    const __m128i nib = _mm_unpacklo_epi8(lo, hi);
    uint8_t extb[16];
    for (int i = 0; i < 4; ++i) {
        const uint32_t h = x->scales_h[i];
        extb[4 * i + 0] = (uint8_t)(((h << 4) & 0x30));
        extb[4 * i + 1] = (uint8_t)(((h << 2) & 0x30));
        extb[4 * i + 2] = (uint8_t)(h & 0x30);
        extb[4 * i + 3] = (uint8_t)((h >> 2) & 0x30);
    }
    const __m128i ext = _mm_loadu_si128((const __m128i *)extb);
    const __m128i comb = _mm_or_si128(nib, ext);
    const __m256i v = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_cvtepu8_epi16(comb)),
        _mm_cvtepu8_epi16(_mm_srli_si128(comb, 8)), 1);
    _mm256_storeu_si256((__m256i *)dl,
                        _mm256_sub_epi16(v, _mm256_set1_epi16(32)));
}

static void iq5_decode_block_vec(const block_iq5_k *x, int8_t w[256], int16_t dl[16]) {
    for (int g = 0; g < 16; ++g) {
        _mm_storeu_si128((__m128i *)(w + 16 * g), iq5_group128(x, g));
    }
    iq5_decode_scales(x, dl);
}
#endif

/* One 16-value group dot: AVX2 maddubs path. */
#if defined(PICOLM_AVX2) && defined(__AVX2__)
static inline int32_t iq5_group_dot_avx2(const int8_t *w, const int8_t *q8) {
    __m128i a = _mm_loadu_si128((const __m128i *)q8);
    __m128i b = _mm_loadu_si128((const __m128i *)w);
    __m128i aa = _mm_sign_epi8(a, a);          /* |q8| */
    __m128i bb = _mm_sign_epi8(b, a);          /* w * sign(q8) */
    __m128i t = _mm_maddubs_epi16(aa, bb);     /* 8 int16 */
    __m128i ones = _mm_set1_epi16(1);
    __m128i acc = _mm_madd_epi16(t, ones);     /* 4 int32 */
    return _mm_cvtsi128_si32(acc)
         + _mm_extract_epi32(acc, 1)
         + _mm_extract_epi32(acc, 2)
         + _mm_extract_epi32(acc, 3);
}
#endif

#if defined(PICOLM_AVX512) && defined(__AVX512F__)
static inline int32_t iq5_group_dot_avx512(const int8_t *w, const int8_t *q8) {
    /* Load only the 16-byte group (mask off the upper 48 bytes, which
     * belong to the following groups and must not enter the reduction). */
    __m512i a = _mm512_maskz_loadu_epi8(0xFFFFu, (const void *)q8);
    __m512i b = _mm512_maskz_loadu_epi8(0xFFFFu, (const void *)w);
    /* sign(a) trick without _mm512_sign_epi8 (GCC 11): blend on a<0 mask. */
    __m512i zero = _mm512_setzero_si512();
    __mmask64 neg_mask = _mm512_cmpgt_epi8_mask(zero, a);
    __m512i bb = _mm512_mask_blend_epi8(neg_mask, b, _mm512_sub_epi8(zero, b));
    __m512i aa = _mm512_mask_blend_epi8(neg_mask, a, _mm512_sub_epi8(zero, a));
    /* _mm512_dpbusd_epi32(dest, unsigned, signed): dest += unsigned*signed. */
    __m512i acc = _mm512_dpbusd_epi32(zero, aa, bb);
    return _mm512_reduce_add_epi32(acc);
}
#endif

#if defined(__AVX2__)
/* The iq5nl_values table held in four 256-bit registers (two
 * 16-byte halves per extra-bit choice), loaded once per vec_dot
 * call like IQ6's iq6_luts_init: reloading the LUT from memory for
 * every pair put a load latency on the decode critical path. */
typedef struct { __m256i e0lo, e0hi, e1lo, e1hi; } iq5_luts_t;
static inline iq5_luts_t iq5_luts_init(void) {
    iq5_luts_t L;
    L.e0lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(iq5nl_values + 0)));
    L.e0hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(iq5nl_values + 16)));
    L.e1lo = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(iq5nl_values + 32)));
    L.e1hi = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(iq5nl_values + 48)));
    return L;
}
/* Decode one 16-value group lane (16 bytes of LUT values). The
 * block layout (verified against dequantize_row_iq5_k) is:
 *   group g (elements 16g..16g+15), ib64 = g/4, p = g%4:
 *     qs bytes 32*ib64 + (p odd ? 16 : 0), low nibble if p<2 else high;
 *     qh bytes (p odd ? 16 : 0), bit 2*ib64 + (p>=2);
 *     iq5nl_values half selected by bit p of extra. */
static inline __m128i iq5_lane_lookup(const __m128i qs16, const __m128i qh16,
                                      int nibble_hi, int qh_bit, int extra_bit,
                                      const iq5_luts_t *L) {
    /* Branchless: the old version let GCC duplicate the whole lane
     * decode behind a data-dependent branch on extra_bit (random in
     * real weights, so ~half mispredicted). Select the table half
     * with blendv instead. */
    const __m128i m0f = _mm_set1_epi8(0x0f);
    __m128i v = nibble_hi ? _mm_srli_epi16(qs16, 4) : qs16;
    v = _mm_and_si128(v, m0f);
    __m128i b = _mm_and_si128(qh16, _mm_set1_epi8((char)(1 << qh_bit)));
    b = _mm_and_si128(_mm_srli_epi16(b, qh_bit), _mm_set1_epi8(1));
    const __m128i sel_hi = _mm_cmpgt_epi8(b, _mm_setzero_si128());
    const __m128i sel_tab = _mm_set1_epi8(extra_bit ? -1 : 0);
    const __m128i elo = _mm_blendv_epi8(_mm256_castsi256_si128(L->e0lo),
                                        _mm256_castsi256_si128(L->e1lo), sel_tab);
    const __m128i ehi = _mm_blendv_epi8(_mm256_castsi256_si128(L->e0hi),
                                        _mm256_castsi256_si128(L->e1hi), sel_tab);
    return _mm_blendv_epi8(_mm_shuffle_epi8(elo, v),
                           _mm_shuffle_epi8(ehi, v), sel_hi);
}

/* One 6-bit signed group scale, scalar. Cheaper than the vector
 * iq5_decode_scales() (whose generated code was ~100 instructions
 * per block) when only the two scales of the current chunk are
 * needed. */
static inline int iq5_scale_scalar(const block_iq5_k *x, int g) {
    const int ib64 = g >> 2, p = g & 3;
    const int nib = (x->scales_l[2 * ib64 + (p >> 1)] >> (4 * (p & 1))) & 0xf;
    const int h = x->scales_h[ib64];
    const int ext = (p == 0) ? ((h << 4) & 0x30) : (p == 1) ? ((h << 2) & 0x30)
                : (p == 2) ? (h & 0x30) : ((h >> 2) & 0x30);
    return (nib | ext) - 32;
}

/* 256-bit decode of one 32-value chunk (IQ6-style): low lane is one
 * 16-value group, high lane the next. The 32-entry LUT (per extra
 * bit) splits into two 16-entry halves (per qh bit), i.e. four
 * 16-byte tables; four 256-bit shuffles + three blends decode all
 * 32 values at once, instead of two 128-bit lane decodes. */
typedef struct { __m256i t0, t1, t2, t3; } iq5_luts256_t;
static inline iq5_luts256_t iq5_luts256_init(void) {
    iq5_luts256_t L;
    L.t0 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(iq5nl_values + 0)));
    L.t1 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(iq5nl_values + 16)));
    L.t2 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(iq5nl_values + 32)));
    L.t3 = _mm256_broadcastsi128_si256(_mm_loadu_si128((const __m128i *)(iq5nl_values + 48)));
    return L;
}
static inline __m256i iq5_decode32_256(const __m256i qs256, const __m256i qh256,
                                       int nibble_hi, int qh_bit,
                                       int extra_lo, int extra_hi,
                                       const iq5_luts256_t *L) {
    const __m256i m0f = _mm256_set1_epi8(0x0f);
    const __m256i idx = _mm256_and_si256(nibble_hi ? _mm256_srli_epi16(qs256, 4) : qs256, m0f);
    __m256i b = _mm256_and_si256(qh256, _mm256_set1_epi8((char)(1 << qh_bit)));
    b = _mm256_and_si256(_mm256_srli_epi16(b, qh_bit), _mm256_set1_epi8(1));
    const __m256i sel_qh = _mm256_cmpgt_epi8(b, _mm256_setzero_si256());
    const __m256i v_lo = _mm256_blendv_epi8(_mm256_shuffle_epi8(L->t0, idx),
                                            _mm256_shuffle_epi8(L->t1, idx), sel_qh);
    const __m256i v_hi = _mm256_blendv_epi8(_mm256_shuffle_epi8(L->t2, idx),
                                            _mm256_shuffle_epi8(L->t3, idx), sel_qh);
    const __m256i sel_ex = _mm256_inserti128_si256(
        _mm256_castsi128_si256(_mm_set1_epi8(extra_lo ? -1 : 0)),
        _mm_set1_epi8(extra_hi ? -1 : 0), 1);
    return _mm256_blendv_epi8(v_lo, v_hi, sel_ex);
}

/* Decode one 256-value block into w[8] (32 values each, element order:
 *   w[2*ib64]   low lane = group 4*ib64+0, high lane = group 4*ib64+1
 *   w[2*ib64+1] low lane = group 4*ib64+2, high lane = group 4*ib64+3 */
static inline void iq5_decode_block_vec256(const block_iq5_k *x, const iq5_luts_t *L,
                                           __m256i w[8]) {
    const uint16_t extra = x->extra;
    for (int ib64 = 0; ib64 < 4; ++ib64) {
        const __m128i qs0 = _mm_loadu_si128((const __m128i *)(x->qs + 32 * ib64));
        const __m128i qs1 = _mm_loadu_si128((const __m128i *)(x->qs + 32 * ib64 + 16));
        const __m128i qh0 = _mm_loadu_si128((const __m128i *)(x->qh + 0));
        const __m128i qh1 = _mm_loadu_si128((const __m128i *)(x->qh + 16));
        const int bit_lo = 2 * ib64;
        const int bit_hi = 2 * ib64 + 1;
        /* the reference consumes 4 extra bits per 64-value sub-block
         * (extra >>= 4 each ib64); so group p of ib64 uses bit 4*ib64+p */
        const uint16_t ex = (uint16_t)(extra >> (4 * ib64));
        /* groups 4ib64+0 (ex bit 0) and 4ib64+1 (ex bit 1): low nibbles */
        const __m128i a0 = iq5_lane_lookup(qs0, qh0, 0, bit_lo, (ex >> 0) & 1, L);
        const __m128i a1 = iq5_lane_lookup(qs1, qh1, 0, bit_lo, (ex >> 1) & 1, L);
        /* groups 4ib64+2 (ex bit 2) and 4ib64+3 (ex bit 3): high nibbles */
        const __m128i b0 = iq5_lane_lookup(qs0, qh0, 1, bit_hi, (ex >> 2) & 1, L);
        const __m128i b1 = iq5_lane_lookup(qs1, qh1, 1, bit_hi, (ex >> 3) & 1, L);
        w[2 * ib64]     = _mm256_inserti128_si256(_mm256_castsi128_si256(a0), a1, 1);
        w[2 * ib64 + 1] = _mm256_inserti128_si256(_mm256_castsi128_si256(b0), b1, 1);
    }
}

/* Signed int8 x int8 dot into 4 partial int32 lanes.
 * dpbusd(zero, a, b) treats a as UNSIGNED int8, so use the sign trick:
 * |w| * (sign(w) * y) == w * y. pabsb/psignb are SSSE3.
 * Without AVX-512 VNNI (plain AVX2 builds) fall back to the maddubs +
 * madd path, which wastes no cross terms on signed data. */
#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(PICOLM_AVX2)
static inline __m128i iq5_dpbusd_signed(const __m128i w, const __m128i y) {
    const __m128i aw = _mm_abs_epi8(w);
    const __m128i sy = _mm_sign_epi8(y, w);
    return _mm_dpbusd_epi32(_mm_setzero_si128(), aw, sy);
}
#else
static inline __m128i iq5_dpbusd_signed(const __m128i w, const __m128i y) {
    const __m128i aw = _mm_abs_epi8(w);
    const __m128i sy = _mm_sign_epi8(y, w);
    const __m128i t = _mm_maddubs_epi16(aw, sy);
    return _mm_madd_epi16(t, _mm_set1_epi16(1));
}
#endif

/* dot: one decoded block against one Q8_K block, IQ6-style.
 * Writes 16 int32 to grp (one per 16-value group). */
static inline void iq5_block_dot_vnni(const __m256i w[8], const block_q8_K *yb,
                                     int32_t grp[16]) {
    const int8_t *q8 = yb->qs;
    for (int k = 0; k < 8; ++k) {
        const __m128i w_lo = _mm256_castsi256_si128(w[k]);
        const __m128i w_hi = _mm256_extracti128_si256(w[k], 1);
        const __m128i y_lo = _mm_loadu_si128((const __m128i *)(q8 + 32 * k));
        const __m128i y_hi = _mm_loadu_si128((const __m128i *)(q8 + 32 * k + 16));
        __m128i dp_lo = iq5_dpbusd_signed(w_lo, y_lo);
        __m128i dp_hi = iq5_dpbusd_signed(w_hi, y_hi);
        __m128i h_lo = _mm_add_epi32(dp_lo, _mm_shuffle_epi32(dp_lo, 0x1B));
        h_lo = _mm_add_epi32(h_lo, _mm_shuffle_epi32(h_lo, 0x4E));
        __m128i h_hi = _mm_add_epi32(dp_hi, _mm_shuffle_epi32(dp_hi, 0x1B));
        h_hi = _mm_add_epi32(h_hi, _mm_shuffle_epi32(h_hi, 0x4E));
        grp[2 * k]     = _mm_cvtsi128_si32(h_lo);
        grp[2 * k + 1] = _mm_cvtsi128_si32(h_hi);
    }
}
#endif /* __AVX2__ */

#if defined(PICOLM_AVX2) && defined(__AVX2__)
/* Streaming GEMV (IQ4_K/IQ6_K shape, not decode-once): per 32-value
 * chunk, decode the two 16-value lanes straight into one __m256i w,
 * then maddubs(|w|, sign(q8,w)) + madd_epi16(., scale_pair) into a
 * single __m256i accumulator for the whole 256-value block, with one
 * horizontal reduction per block. The previous decode-once version
 * stored w[8] and reduced every 16-value group separately (16
 * horizontal reductions + 16 scalar float fixups per block), which
 * measured ~1.4 GB/s single-thread on k=6656. */
static void iq5_vec_dot_streaming(const void *vx, const void *wy, int n, float *out) {
    const block_iq5_k *x = (const block_iq5_k *)vx;
    const block_q8_K *y = (const block_q8_K *)wy;
    const int nb = n / QK_K;
    const iq5_luts256_t L = iq5_luts256_init();
    float result = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const block_iq5_k *xb = &x[ibl];
        /* qh is shared by all four 64-value sub-blocks of the block. */
        const __m256i qh256 = _mm256_loadu_si256((const __m256i *)(xb->qh));
        const uint16_t extra = xb->extra;
        const int8_t *q8 = y[ibl].qs;
        __m256i acc = _mm256_setzero_si256();
#if defined(__GNUC__) && !defined(__clang__)
#  pragma GCC unroll 4
#endif
        for (int ib64 = 0; ib64 < 4; ++ib64) {
            const __m256i qs256 = _mm256_loadu_si256((const __m256i *)(xb->qs + 32 * ib64));
            const uint16_t ex = (uint16_t)(extra >> (4 * ib64));
            /* All four group scales of this sub-block, once: nibble
             * from scales_l, 2-bit extension from scales_h, - 32. */
            const unsigned l0 = xb->scales_l[2 * ib64], l1 = xb->scales_l[2 * ib64 + 1];
            const unsigned h = xb->scales_h[ib64];
            const short s0 = (short)(((l0 & 0xf) | ((h << 4) & 0x30)) - 32);
            const short s1 = (short)(((l0 >> 4) | ((h << 2) & 0x30)) - 32);
            const short s2 = (short)(((l1 & 0xf) | (h & 0x30)) - 32);
            const short s3 = (short)(((l1 >> 4) | ((h >> 2) & 0x30)) - 32);
            /* Chunk A: groups 4*ib64+0/+1 (low nibbles). */
            {
                const __m256i w = iq5_decode32_256(qs256, qh256, 0, 2 * ib64,
                                                   ex & 1, (ex >> 1) & 1, &L);
                const __m256i yy = _mm256_loadu_si256((const __m256i *)(q8 + 32 * (2 * ib64)));
                const __m256i sc = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_set1_epi16(s0)),
                    _mm_set1_epi16(s1), 1);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(yy, w)), sc));
            }
            /* Chunk B: groups 4*ib64+2/+3 (high nibbles). */
            {
                const __m256i w = iq5_decode32_256(qs256, qh256, 1, 2 * ib64 + 1,
                                                   (ex >> 2) & 1, (ex >> 3) & 1, &L);
                const __m256i yy = _mm256_loadu_si256((const __m256i *)(q8 + 32 * (2 * ib64 + 1)));
                const __m256i sc = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_set1_epi16(s2)),
                    _mm_set1_epi16(s3), 1);
                acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(yy, w)), sc));
            }
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xb1));
        result += (float)_mm_cvtsi128_si32(s4) * fp16_to_fp32_lookup(xb->d) * y[ibl].d;
    }
    *out = result;
}

void vec_dot_iq5_k_q8_k_avx2(const void *vx, const void *wy, int n, float *out) {
    iq5_vec_dot_streaming(vx, wy, n, out);
}
#endif

#if defined(PICOLM_AVX512) && defined(__AVX512F__)
void vec_dot_iq5_k_q8_k_avx512(const void *vx, const void *wy, int n, float *out) {
#if defined(PICOLM_AVX2) && defined(__AVX2__)
    iq5_vec_dot_streaming(vx, wy, n, out);
#else
    const block_iq5_k *x = (const block_iq5_k *)vx;
    const block_q8_K *y = (const block_q8_K *)wy;
    const int nb = n / QK_K;
    float sumf = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        int8_t w[256];
        int16_t dl[16];
        iq5_decode_block(&x[ibl], w, dl);
        const int8_t *q8 = y[ibl].qs;
        int sumb = 0;
        for (int g = 0; g < 16; ++g)
            sumb += dl[g] * iq5_group_dot_avx512(w + 16 * g, q8 + 16 * g);
        sumf += fp16_to_fp32_lookup(x[ibl].d) * y[ibl].d * (float)sumb;
    }
    *out = sumf;
#endif
}
#endif

/* Decode-once per row, dot against every activation column. */
#if defined(PICOLM_AVX2) && defined(__AVX2__)
static void iq5_k_batch_avx2(const void *vx, const void *wy, size_t y_stride,
                            int n, int ncols, float *out) {
    const block_iq5_k *x = (const block_iq5_k *)vx;
    const int nb = n / QK_K;
    for (int ibl = 0; ibl < nb; ++ibl) {
        int8_t w[256];
        int16_t dl[16];
        iq5_decode_block_vec(&x[ibl], w, dl);
        const float d = fp16_to_fp32_lookup(x[ibl].d);
        for (int c = 0; c < ncols; ++c) {
            const block_q8_K *y = (const block_q8_K *)((const char *)wy + (size_t)c * y_stride) + ibl;
            const int8_t *q8 = y->qs;
            int sumb = 0;
            for (int g = 0; g < 16; ++g)
                sumb += dl[g] * iq5_group_dot_avx2(w + 16 * g, q8 + 16 * g);
            out[c] += d * y->d * (float)sumb;
        }
    }
}
#endif

#if defined(PICOLM_AVX512) && defined(__AVX512F__)
static void iq5_k_batch_avx512(const void *vx, const void *wy, size_t y_stride,
                               int n, int ncols, float *out) {
    const block_iq5_k *x = (const block_iq5_k *)vx;
    const int nb = n / QK_K;
    for (int ibl = 0; ibl < nb; ++ibl) {
        int8_t w[256];
        int16_t dl[16];
#if defined(PICOLM_AVX2) && defined(__AVX2__)
        iq5_decode_block_vec(&x[ibl], w, dl);
#else
        iq5_decode_block(&x[ibl], w, dl);
#endif
        const float d = fp16_to_fp32_lookup(x[ibl].d);
        for (int c = 0; c < ncols; ++c) {
            const block_q8_K *y = (const block_q8_K *)((const char *)wy + (size_t)c * y_stride) + ibl;
            const int8_t *q8 = y->qs;
            int sumb = 0;
            for (int g = 0; g < 16; ++g)
                sumb += dl[g] * iq5_group_dot_avx512(w + 16 * g, q8 + 16 * g);
            out[c] += d * y->d * (float)sumb;
        }
    }
}
#endif

/* ================================================================
 * IQ5_K_R4 (GGUF type 340) x Q8_K AVX2 kernels.
 * Per 32-value subblock ib, row k, half h (0=dl1, 1=dl2): the 16
 * values come from 8 qs bytes (4 from chunk h*16, 4 from chunk
 * h*16+32) and 4 qh bytes. iq5_r4_decode16 extracts those bytes
 * scalar-ly and decodes the group with two 128-bit shuffles.
 * ================================================================ */
#if defined(PICOLM_AVX2) && defined(__AVX2__)
static inline int iq5_r4_scale(const block_iq5_k_r4 *b, int ib, int k, int half) {
    const int is = 8 * ib + k + (half ? 4 : 0);
    return (((b->scales_l[is % 32] >> (4 * (is / 32))) & 0xf) |
            (((b->scales_h[is % 16] >> (2 * (is / 16))) & 3) << 4)) - 32;
}

typedef struct {
    __m128i dup_idx, dup_qh_idx, first8, last8, pos[4], bitm[2][4];
} iq5_r4_masks_t;

static inline iq5_r4_masks_t iq5_r4_masks_init(void) {
    iq5_r4_masks_t M;
    M.dup_idx = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7);
    M.dup_qh_idx = _mm_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3);
    M.first8 = _mm_setr_epi8(-1, -1, -1, -1, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0);
    M.last8 = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1);
    M.pos[0] = _mm_setr_epi8(-1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0);
    M.pos[1] = _mm_setr_epi8(0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0, 0, 0, 0, 0);
    M.pos[2] = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, 0, 0, 0, 0);
    M.pos[3] = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1);
    for (int h = 0; h < 2; ++h) {
        const int base = h ? 2 : 0;
        M.bitm[h][0] = _mm_set1_epi8((char)(1 << base));
        M.bitm[h][1] = _mm_set1_epi8((char)(1 << (base + 1)));
        M.bitm[h][2] = _mm_set1_epi8((char)(1 << (base + 4)));
        M.bitm[h][3] = _mm_set1_epi8((char)(1 << (base + 5)));
    }
    return M;
}

static inline void iq5_r4_decode16(const block_iq5_k_r4 *b, int ib, int k, int half,
                                   const __m128i tbl[4], const iq5_r4_masks_t *M,
                                   __m128i *out) {
    const int off = half ? 16 : 0;
    /* Extract this row's 8 qs bytes (4 from chunk off, 4 from chunk
     * off+32) and 4 qh bytes with shuffles instead of scalar loads. */
    const __m128i src = _mm_shuffle_epi8(
        _mm256_castsi256_si128(_mm256_loadu_si256((const __m256i *)(b->qs + 64 * ib + off))),
        _mm_setr_epi8(4 * k + 0, 4 * k + 1, 4 * k + 2, 4 * k + 3,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80));
    const __m128i src_b = _mm_shuffle_epi8(
        _mm256_castsi256_si128(_mm256_loadu_si256((const __m256i *)(b->qs + 64 * ib + off + 32))),
        _mm_setr_epi8(4 * k + 0, 4 * k + 1, 4 * k + 2, 4 * k + 3,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80));
    const __m128i src8 = _mm_shuffle_epi8(
        _mm_unpacklo_epi64(src, src_b),
        _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80));
    const __m128i qh4v = _mm_shuffle_epi8(
        _mm_loadu_si128((const __m128i *)(b->qh + 16 * ib)),
        _mm_setr_epi8(4 * k + 0, 4 * k + 1, 4 * k + 2, 4 * k + 3,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                      (char)0x80, (char)0x80, (char)0x80, (char)0x80));
    /* Natural order: first 8 values are the low nibbles of src[0..7]
     * (positions 0-3, 4-7), next 8 the high nibbles. */
    const __m128i dup = _mm_shuffle_epi8(src8, M->dup_idx);
    const __m128i nib = _mm_or_si128(
        _mm_and_si128(_mm_and_si128(dup, _mm_set1_epi8(0x0f)), M->first8),
        _mm_and_si128(_mm_and_si128(_mm_srli_epi16(dup, 4), _mm_set1_epi8(0x0f)), M->last8));
    const __m128i dup_qh = _mm_shuffle_epi8(qh4v, M->dup_qh_idx);
    const int base = half ? 2 : 0;
    /* Four position groups, each with its own qh bit:
     * 0-3: bit base, 4-7: bit base+4, 8-11: bit base+1, 12-15: bit base+5. */
    __m128i t0 = _mm_and_si128(dup_qh, M->bitm[half][0]);
    __m128i t1 = _mm_and_si128(dup_qh, M->bitm[half][1]);
    __m128i t2 = _mm_and_si128(dup_qh, M->bitm[half][2]);
    __m128i t3 = _mm_and_si128(dup_qh, M->bitm[half][3]);
    if (base) t0 = _mm_srli_epi16(t0, base);
    t1 = _mm_srli_epi16(t1, base + 1);
    t2 = _mm_srli_epi16(t2, base + 4);
    t3 = _mm_srli_epi16(t3, base + 5);
    t0 = _mm_and_si128(t0, _mm_set1_epi8(1));
    t1 = _mm_and_si128(t1, _mm_set1_epi8(1));
    t2 = _mm_and_si128(t2, _mm_set1_epi8(1));
    t3 = _mm_and_si128(t3, _mm_set1_epi8(1));
    const __m128i qh01 = _mm_or_si128(
        _mm_or_si128(_mm_and_si128(t0, M->pos[0]), _mm_and_si128(t2, M->pos[1])),
        _mm_or_si128(_mm_and_si128(t1, M->pos[2]), _mm_and_si128(t3, M->pos[3])));
    const __m128i idx = _mm_or_si128(nib, _mm_slli_epi16(qh01, 4));
    const int extra_bit = (b->extra[k + half * 4] >> ib) & 1;
    const __m128i sel_tab = _mm_set1_epi8(extra_bit ? -1 : 0);
    const __m128i elo = _mm_blendv_epi8(tbl[0], tbl[2], sel_tab);
    const __m128i ehi = _mm_blendv_epi8(tbl[1], tbl[3], sel_tab);
    const __m128i low = _mm_and_si128(idx, _mm_set1_epi8(0x0f));
    *out = _mm_blendv_epi8(_mm_shuffle_epi8(elo, low),
                           _mm_shuffle_epi8(ehi, low),
                           _mm_cmpgt_epi8(idx, _mm_set1_epi8(15)));
}

/* Fast decode path: all four rows for one 32-value subblock ib are
 * decoded together, sharing the two 256-bit qs loads and the 16-byte
 * qh load. The LUT lookup is a single 256-bit shuffle pair, and the
 * qh bit for all 32 positions is built in three vector ops: AND with
 * a per-word (1<<f) mask, then cmpgt/AND to collapse (1<<f) to 1. */
static inline int iq5_r4_scale_fast(const block_iq5_k_r4 *b, int ib, int k, int half) {
    const int is = 8 * ib + k + (half ? 4 : 0);
    return (((b->scales_l[is & 31] >> (4 * ((is >> 5) & 1))) & 0xf) |
           (((b->scales_h[is & 15] >> (2 * ((is >> 4) & 3))) & 3) << 4)) - 32;
}

static void iq5_r4_decode_avx2(const void *vx, const void *wy, int n, float *out) {
    const block_iq5_k_r4 *blocks = (const block_iq5_k_r4 *)vx;
    const block_q8_K *y = (const block_q8_K *)wy;
    const int nb = n / QK_K;
    __m128i tbl[4];
    tbl[0] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 0));
    tbl[1] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 16));
    tbl[2] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 32));
    tbl[3] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 48));
    const __m256i t0_256 = _mm256_inserti128_si256(_mm256_castsi128_si256(tbl[0]), tbl[0], 1);
    const __m256i t1_256 = _mm256_inserti128_si256(_mm256_castsi128_si256(tbl[1]), tbl[1], 1);
    const __m256i t2_256 = _mm256_inserti128_si256(_mm256_castsi128_si256(tbl[2]), tbl[2], 1);
    const __m256i t3_256 = _mm256_inserti128_si256(_mm256_castsi128_si256(tbl[3]), tbl[3], 1);
    /* qs extract masks: bytes [4k..4k+3] of each lane (chunk 0 in the low
     * lane, chunk 16/32/48 in the corresponding lane of the second load). */
    __m256i mask_k[4];
    for (int k = 0; k < 4; ++k) {
        uint8_t mb[32];
        for (int lane = 0; lane < 2; ++lane)
            for (int i = 0; i < 16; ++i)
                mb[lane * 16 + i] = (uint8_t)(i < 4 ? 4 * k + i : 0x80);
        mask_k[k] = _mm256_loadu_si256((const __m256i *)mb);
    }
    __m128i mask_k_qh[4];
    for (int k = 0; k < 4; ++k) {
        uint8_t mb[16];
        for (int i = 0; i < 16; ++i) mb[i] = (uint8_t)(i < 4 ? 4 * k + i : 0x80);
        mask_k_qh[k] = _mm_loadu_si128((const __m128i *)mb);
    }
    const __m128i m0f = _mm_set1_epi8(0x0f);
    const __m128i idx_lo = _mm_setr_epi8(0, 1, 2, 3, 4, 5, 6, 7, 0, 1, 2, 3, 4, 5, 6, 7);
    const __m128i idx_hi = _mm_setr_epi8(8, 9, 10, 11, 12, 13, 14, 15, 8, 9, 10, 11, 12, 13, 14, 15);
    const __m128i mask_hi = _mm_setr_epi8(0, 0, 0, 0, 0, 0, 0, 0, -1, -1, -1, -1, -1, -1, -1, -1);
    const __m128i dup_idx = _mm_setr_epi8(0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3, 0, 1, 2, 3);
    const __m256i m0f256 = _mm256_set1_epi8(0x0f);
    /* Per-word (1<<f) mask: f = [0,4,1,5,2,6,3,7] by 32-bit word. */
    const __m256i mask_f256 = _mm256_loadu_si256((const __m256i *)((const uint8_t[]){
        1, 1, 1, 1, 16, 16, 16, 16, 2, 2, 2, 2, 32, 32, 32, 32,
        4, 4, 4, 4, 64, 64, 64, 64, 8, 8, 8, 8, 128, 128, 128, 128 }));
    float result[4] = { 0.0f, 0.0f, 0.0f, 0.0f };
    for (int ibl = 0; ibl < nb; ++ibl) {
        const block_iq5_k_r4 *b = blocks + ibl;
        short sc[4][16];
        for (int k = 0; k < 4; ++k)
            for (int ib = 0; ib < 8; ++ib) {
                sc[k][2 * ib] = (short)iq5_r4_scale_fast(b, ib, k, 0);
                sc[k][2 * ib + 1] = (short)iq5_r4_scale_fast(b, ib, k, 1);
            }
        __m256i acc[4];
        for (int k = 0; k < 4; ++k) acc[k] = _mm256_setzero_si256();
        for (int ib = 0; ib < 8; ++ib) {
            const __m256i L0 = _mm256_loadu_si256((const __m256i *)(b->qs + 64 * ib));
            const __m256i L1 = _mm256_loadu_si256((const __m256i *)(b->qs + 64 * ib + 32));
            const __m128i Qh128 = _mm_loadu_si128((const __m128i *)(b->qh + 16 * ib));
            for (int k = 0; k < 4; ++k) {
                /* Extract [A(4), B(4), C(4), D(4)] for row k: the shuffle
                 * picks bytes [4k..4k+3] of each lane, i.e. chunks 0/16 from
                 * L0 and 32/48 from L1. */
                const __m256i s0 = _mm256_shuffle_epi8(L0, mask_k[k]);
                const __m256i s1 = _mm256_shuffle_epi8(L1, mask_k[k]);
                const __m128i ac = _mm_shuffle_epi8(
                    _mm_unpacklo_epi64(_mm256_castsi256_si128(s0),
                                        _mm256_extracti128_si256(s0, 1)),
                    _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11,
                                  (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                  (char)0x80, (char)0x80, (char)0x80, (char)0x80));
                const __m128i bd = _mm_shuffle_epi8(
                    _mm_unpacklo_epi64(_mm256_castsi256_si128(s1),
                                        _mm256_extracti128_si256(s1, 1)),
                    _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11,
                                  (char)0x80, (char)0x80, (char)0x80, (char)0x80,
                                  (char)0x80, (char)0x80, (char)0x80, (char)0x80));
                const __m128i qs16 = _mm_shuffle_epi8(
                    _mm_unpacklo_epi64(ac, bd),
                    _mm_setr_epi8(0, 1, 2, 3, 8, 9, 10, 11, 4, 5, 6, 7,
                                  12, 13, 14, 15));
                const __m128i lo = _mm_and_si128(qs16, m0f);
                const __m128i hi = _mm_and_si128(_mm_srli_epi16(qs16, 4), m0f);
                const __m128i low16 = _mm_blendv_epi8(_mm_shuffle_epi8(lo, idx_lo),
                                                      _mm_shuffle_epi8(hi, idx_lo), mask_hi);
                const __m128i high16 = _mm_blendv_epi8(_mm_shuffle_epi8(lo, idx_hi),
                                                        _mm_shuffle_epi8(hi, idx_hi), mask_hi);
                const __m256i nibble256 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(low16), high16, 1);
                /* qh bit for all 32 positions. */
                const __m128i d128 = _mm_shuffle_epi8(
                    _mm_shuffle_epi8(Qh128, mask_k_qh[k]), dup_idx);
                const __m256i d256 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(d128), d128, 1);
                /* AND result is either 0 or (1<<f); cmpeq against the mask
                 * distinguishes them (cmpgt would misread 0x80 as -128). */
                const __m256i qh_bit = _mm256_and_si256(
                    _mm256_cmpeq_epi8(_mm256_and_si256(d256, mask_f256), mask_f256),
                    _mm256_set1_epi8(1));
                const __m256i idx256 = _mm256_or_si256(
                    nibble256,
                    _mm256_and_si256(_mm256_slli_epi16(qh_bit, 4),
                                      _mm256_set1_epi8(0x10)));
                const __m256i sel = _mm256_and_si256(idx256, m0f256);
                /* extra bit selects the 32-entry LUT half: extra[k] for the
                 * first 16 values, extra[k+4] for the second 16. */
                const __m256i sel_extra = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_set1_epi8(((b->extra[k] >> ib) & 1) ? -1 : 0)),
                    _mm_set1_epi8(((b->extra[k + 4] >> ib) & 1) ? -1 : 0), 1);
                const __m256i w = _mm256_blendv_epi8(
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(t0_256, sel),
                                       _mm256_shuffle_epi8(t1_256, sel),
                                       _mm256_cmpgt_epi8(idx256, _mm256_set1_epi8(15))),
                    _mm256_blendv_epi8(_mm256_shuffle_epi8(t2_256, sel),
                                       _mm256_shuffle_epi8(t3_256, sel),
                                       _mm256_cmpgt_epi8(idx256, _mm256_set1_epi8(15))),
                    sel_extra);
                const __m256i yy = _mm256_loadu_si256((const __m256i *)(y[ibl].qs + 32 * ib));
                const __m256i sc256 = _mm256_inserti128_si256(
                    _mm256_castsi128_si256(_mm_set1_epi16(sc[k][2 * ib])),
                    _mm_set1_epi16(sc[k][2 * ib + 1]), 1);
                acc[k] = _mm256_add_epi32(acc[k], _mm256_madd_epi16(
                    _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(yy, w)),
                    sc256));
            }
        }
        for (int k = 0; k < 4; ++k) {
            __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc[k]),
                                       _mm256_extracti128_si256(acc[k], 1));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
            s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xb1));
            result[k] += (float)_mm_cvtsi128_si32(s4) *
                         fp16_to_fp32_lookup(b->d[k]) * y[ibl].d;
        }
    }
    for (int k = 0; k < 4; ++k) out[k] = result[k];
}

static void iq5_r4_row_dot(const block_iq5_k_r4 *blocks, const block_q8_K *y,
                           int n, int k, float *out) {
    const int nb = n / QK_K;
    __m128i tbl[4];
    tbl[0] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 0));
    tbl[1] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 16));
    tbl[2] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 32));
    tbl[3] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 48));
    const iq5_r4_masks_t M = iq5_r4_masks_init();
    float result = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        __m256i acc = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            __m128i w_lo, w_hi;
            iq5_r4_decode16(&blocks[ibl], ib, k, 0, tbl, &M, &w_lo);
            iq5_r4_decode16(&blocks[ibl], ib, k, 1, tbl, &M, &w_hi);
            const __m256i w = _mm256_inserti128_si256(_mm256_castsi128_si256(w_lo), w_hi, 1);
            const __m256i yy = _mm256_loadu_si256((const __m256i *)(y[ibl].qs + 32 * ib));
            const __m256i sc = _mm256_inserti128_si256(
                _mm256_castsi128_si256(_mm_set1_epi16((short)iq5_r4_scale(&blocks[ibl], ib, k, 0))),
                _mm_set1_epi16((short)iq5_r4_scale(&blocks[ibl], ib, k, 1)), 1);
            acc = _mm256_add_epi32(acc, _mm256_madd_epi16(
                _mm256_maddubs_epi16(_mm256_sign_epi8(w, w), _mm256_sign_epi8(yy, w)), sc));
        }
        __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(acc), _mm256_extracti128_si256(acc, 1));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
        s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xb1));
        result += (float)_mm_cvtsi128_si32(s4) * fp16_to_fp32_lookup(blocks[ibl].d[k]) * y[ibl].d;
    }
    *out = result;
}

void vec_dot_iq5_k_r4_q8_k_avx2(const void *vx, const void *wy, int n, float *out, int nrows) {
    if (nrows == 4 && n % QK_K == 0) {
        iq5_r4_decode_avx2(vx, wy, n, out);
        return;
    }
    if (nrows != 4 || n % QK_K != 0) {
        vec_dot_r4_q8_k_dequant_ref(vx, wy, n, out, nrows,
            (void (*)(const void *, float *, int, int))dequantize_row_iq5_k_r4_single,
            sizeof(block_iq5_k_r4));
        return;
    }
    for (int k = 0; k < 4; ++k)
        iq5_r4_row_dot((const block_iq5_k_r4 *)vx, (const block_q8_K *)wy, n, k, &out[k]);
}

int sgemm_iq5_k_r4_q8_k_avx2(int nrows, int ncols, int k, const void *vx, const void *vy,
                             float *out, size_t bs, int ith, int nth) {
    if (nrows < 4 || ncols < 1 || k % QK_K != 0 || nrows % 4 != 0 || nth < 1) return 0;
    const int nb = k / QK_K;
    const int ngroups = nrows / 4;
    const int gpt = (ngroups + nth - 1) / nth;
    const int g0 = ith * gpt, g1 = (ith + 1) * gpt < ngroups ? (ith + 1) * gpt : ngroups;
    if (g0 >= g1) return nrows;
    float *acc = (float *)malloc((size_t)ncols * sizeof(float));
    if (!acc) return 0;
    __m128i tbl[4];
    tbl[0] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 0));
    tbl[1] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 16));
    tbl[2] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 32));
    tbl[3] = _mm_loadu_si128((const __m128i *)(iq5nl_values + 48));
    const iq5_r4_masks_t M = iq5_r4_masks_init();
    for (int g = g0; g < g1; ++g) {
        const block_iq5_k_r4 *wgroup = (const block_iq5_k_r4 *)vx + (size_t)g * nb;
        for (int r = 0; r < 4; ++r) {
            for (int c = 0; c < ncols; ++c) acc[c] = 0.0f;
            for (int ibl = 0; ibl < nb; ++ibl) {
                /* Decode the block once into 8 __m256i chunks (32 values
                 * each), then dot every column with a single __m256i
                 * accumulator per block (one reduction per column). */
                __m256i wv[8];
                __m256i scv[8];
                for (int ib = 0; ib < QK_K / 32; ++ib) {
                    __m128i w_lo, w_hi;
                    iq5_r4_decode16(&wgroup[ibl], ib, r, 0, tbl, &M, &w_lo);
                    iq5_r4_decode16(&wgroup[ibl], ib, r, 1, tbl, &M, &w_hi);
                    wv[ib] = _mm256_inserti128_si256(_mm256_castsi128_si256(w_lo), w_hi, 1);
                    scv[ib] = _mm256_inserti128_si256(
                        _mm256_castsi128_si256(_mm_set1_epi16((short)iq5_r4_scale(&wgroup[ibl], ib, r, 0))),
                        _mm_set1_epi16((short)iq5_r4_scale(&wgroup[ibl], ib, r, 1)), 1);
                }
                const float d = fp16_to_fp32_lookup(wgroup[ibl].d[r]);
                for (int c = 0; c < ncols; ++c) {
                    const block_q8_K *yb = (const block_q8_K *)((const char *)vy + (size_t)c * nb * sizeof(block_q8_K)) + ibl;
                    __m256i a = _mm256_setzero_si256();
                    for (int ib = 0; ib < QK_K / 32; ++ib) {
                        const __m256i yy = _mm256_loadu_si256((const __m256i *)(yb->qs + 32 * ib));
                        a = _mm256_add_epi32(a, _mm256_madd_epi16(
                            _mm256_maddubs_epi16(_mm256_sign_epi8(wv[ib], wv[ib]),
                                                 _mm256_sign_epi8(yy, wv[ib])), scv[ib]));
                    }
                    __m128i s4 = _mm_add_epi32(_mm256_castsi256_si128(a), _mm256_extracti128_si256(a, 1));
                    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0x4e));
                    s4 = _mm_add_epi32(s4, _mm_shuffle_epi32(s4, 0xb1));
                    acc[c] += d * yb->d * (float)_mm_cvtsi128_si32(s4);
                }
            }
            for (int c = 0; c < ncols; ++c) out[(size_t)c * bs + g * 4 + r] = acc[c];
        }
    }
    free(acc);
    return nrows;
}

int sgemm_iq5_k_r4_q8_k_best(int nrows, int ncols, int k, const void *vx, const void *vy,
                             float *out, size_t bs, int ith, int nth) {
    return sgemm_iq5_k_r4_q8_k_avx2(nrows, ncols, k, vx, vy, out, bs, ith, nth);
}
#else
int sgemm_iq5_k_r4_q8_k_best(int nrows, int ncols, int k, const void *vx, const void *vy,
                             float *out, size_t bs, int ith, int nth) {
    (void)nrows; (void)ncols; (void)k; (void)vx; (void)vy; (void)out; (void)bs; (void)ith; (void)nth;
    return 0;
}
#endif

/* ================================================================
 * Decode-once R8 GEMM (AVX2): 8 rows x NC columns per tile.
 * Scratch per 256-value block (same contract as IQ6_K's R8):
 *   w[ib*2048 + v*32]  -- int8 LUT values, transposed: vector v
 *     (0..63) holds dword v of each of the 8 rows, 4 consecutive
 *     values per row; scales[g*16 + 2*r] = group scale (int16 pairs)
 *   d[ib*8 + r]       -- fp32 row scales
 * ================================================================ */
#if defined(PICOLM_AVX2) && defined(__AVX2__)
typedef struct { int8_t *w; int16_t *sc; float *d; size_t w_cap, sc_cap, d_cap; } iq5t_scratch_t;
static PICOLM_TLS iq5t_scratch_t iq5t_tl;

static int iq5t_reserve(int nb) {
    const size_t w = (size_t)nb * 2048, sc = (size_t)nb * 512, d = (size_t)nb * 32;
    if (iq5t_tl.w_cap < w)   { _mm_free(iq5t_tl.w);  iq5t_tl.w  = (int8_t *)_mm_malloc(w, 64);  iq5t_tl.w_cap  = iq5t_tl.w  ? w  : 0; }
    if (iq5t_tl.sc_cap < sc) { _mm_free(iq5t_tl.sc); iq5t_tl.sc = (int16_t *)_mm_malloc(sc, 64); iq5t_tl.sc_cap = iq5t_tl.sc ? sc : 0; }
    if (iq5t_tl.d_cap < d)   { _mm_free(iq5t_tl.d);  iq5t_tl.d  = (float *)_mm_malloc(d, 64);   iq5t_tl.d_cap  = iq5t_tl.d  ? d  : 0; }
    return iq5t_tl.w && iq5t_tl.sc && iq5t_tl.d;
}

static inline void iq5t_transpose8(const __m256i r[8], __m256i o[8]) {
    const __m256i t0 = _mm256_unpacklo_epi32(r[0], r[1]), t1 = _mm256_unpackhi_epi32(r[0], r[1]);
    const __m256i t2 = _mm256_unpacklo_epi32(r[2], r[3]), t3 = _mm256_unpackhi_epi32(r[2], r[3]);
    const __m256i t4 = _mm256_unpacklo_epi32(r[4], r[5]), t5 = _mm256_unpackhi_epi32(r[4], r[5]);
    const __m256i t6 = _mm256_unpacklo_epi32(r[6], r[7]), t7 = _mm256_unpackhi_epi32(r[6], r[7]);
    const __m256i u0 = _mm256_unpacklo_epi64(t0, t2), u1 = _mm256_unpackhi_epi64(t0, t2);
    const __m256i u2 = _mm256_unpacklo_epi64(t1, t3), u3 = _mm256_unpackhi_epi64(t1, t3);
    const __m256i u4 = _mm256_unpacklo_epi64(t4, t6), u5 = _mm256_unpackhi_epi64(t4, t6);
    const __m256i u6 = _mm256_unpacklo_epi64(t5, t7), u7 = _mm256_unpackhi_epi64(t5, t7);
    o[0] = _mm256_permute2x128_si256(u0, u4, 0x20); o[1] = _mm256_permute2x128_si256(u1, u5, 0x20);
    o[2] = _mm256_permute2x128_si256(u2, u6, 0x20); o[3] = _mm256_permute2x128_si256(u3, u7, 0x20);
    o[4] = _mm256_permute2x128_si256(u0, u4, 0x31); o[5] = _mm256_permute2x128_si256(u1, u5, 0x31);
    o[6] = _mm256_permute2x128_si256(u2, u6, 0x31); o[7] = _mm256_permute2x128_si256(u3, u7, 0x31);
}

/* Decode one block of one row into 8 vectors of 32 values (groups
 * 2k, 2k+1), plus the 16 group scales. */
static inline int iq5t_group_scale(const block_iq5_k *x, int g) {
    const int ib64 = g >> 2, p = g & 3;
    const int nib = (x->scales_l[2 * ib64 + (g >> 1 & 1)] >> (4 * (p & 1))) & 0xf;
    const int ext = (p == 0) ? ((x->scales_h[ib64] << 4) & 0x30)
              : (p == 1) ? ((x->scales_h[ib64] << 2) & 0x30)
              : (p == 2) ? (x->scales_h[ib64] & 0x30)
                        : ((x->scales_h[ib64] >> 2) & 0x30);
    return (nib | ext) - 32;
}

static inline void iq5t_decode_w(const block_iq5_k *x, __m256i wv[8], int16_t sc[16]) {
    for (int k = 0; k < 8; ++k) {
        __m128i lo = iq5_group128(x, 2 * k);
        __m128i hi = iq5_group128(x, 2 * k + 1);
        wv[k] = _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
        sc[2 * k] = (int16_t)iq5t_group_scale(x, 2 * k);
        sc[2 * k + 1] = (int16_t)iq5t_group_scale(x, 2 * k + 1);
    }
}

static void iq5t_decode_group(const char *wbase, size_t w_row_bytes, int nb) {
    for (int ib = 0; ib < nb; ++ib) {
        __m256i wv[8][8];
        float dd[8];
        int16_t *scb = iq5t_tl.sc + (size_t)ib * 256;
        for (int r = 0; r < 8; ++r) {
            const block_iq5_k *x = (const block_iq5_k *)(wbase + (size_t)r * w_row_bytes) + ib;
            int16_t sc[16];
            iq5t_decode_w(x, wv[r], sc);
            dd[r] = fp16_to_fp32_lookup(x->d);
            for (int g = 0; g < 16; ++g) {
                scb[g * 16 + 2 * r] = sc[g];
                scb[g * 16 + 2 * r + 1] = sc[g];
            }
        }
        int8_t *wb = iq5t_tl.w + (size_t)ib * 2048;
        for (int k = 0; k < 8; ++k) {
            __m256i rr[8], o[8];
            for (int r = 0; r < 8; ++r) rr[r] = wv[r][k];
            iq5t_transpose8(rr, o);
            for (int j = 0; j < 8; ++j) _mm256_storeu_si256((__m256i *)(wb + (size_t)(8 * k + j) * 32), o[j]);
        }
        _mm256_storeu_ps(iq5t_tl.d + (size_t)ib * 8, _mm256_loadu_ps(dd));
    }
}

#define IQ5T_NCMAX 4
static void iq5t_tile(int nb, const char *y0, size_t y_row_bytes, float *out, size_t bs, const int NC) {
    __m256 facc[IQ5T_NCMAX];
    for (int c = 0; c < NC; ++c) facc[c] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const int8_t *wb = iq5t_tl.w + (size_t)ib * 2048;
        const int16_t *sb = iq5t_tl.sc + (size_t)ib * 256;
        const block_q8_K *yb[IQ5T_NCMAX];
        for (int c = 0; c < NC; ++c) yb[c] = (const block_q8_K *)(y0 + (size_t)c * y_row_bytes) + ib;
        __m256i acc[IQ5T_NCMAX];
        for (int c = 0; c < NC; ++c) acc[c] = _mm256_setzero_si256();
        for (int g = 0; g < 16; ++g) {
            const __m256i s16 = _mm256_loadu_si256((const __m256i *)(sb + g * 16));
            for (int jj = 0; jj < 4; ++jj) {
                const int v = 4 * g + jj;
                const __m256i w = _mm256_loadu_si256((const __m256i *)(wb + (size_t)v * 32));
                const __m256i aw = _mm256_sign_epi8(w, w);
                for (int c = 0; c < NC; ++c) {
                    int yd; memcpy(&yd, yb[c]->qs + 4 * v, 4);
                    const __m256i sy = _mm256_sign_epi8(_mm256_set1_epi32(yd), w);
                    acc[c] = _mm256_add_epi32(acc[c], _mm256_madd_epi16(_mm256_maddubs_epi16(aw, sy), s16));
                }
            }
        }
        const __m256 wsc = _mm256_loadu_ps(iq5t_tl.d + (size_t)ib * 8);
        for (int c = 0; c < NC; ++c)
#if defined(__FMA__)
            facc[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(acc[c]),
                                      _mm256_mul_ps(wsc, _mm256_set1_ps(yb[c]->d)), facc[c]);
#else
            facc[c] = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(acc[c]),
                                      _mm256_mul_ps(wsc, _mm256_set1_ps(yb[c]->d))), facc[c]);
#endif
    }
    for (int c = 0; c < NC; ++c) _mm256_storeu_ps(out + (size_t)c * bs, facc[c]);
}

int sgemm_iq5_k_q8_k_r8t(int nrows, int ncols, int k, const void *vx, const void *vy,
                          float *out, size_t bs, int ith, int nth) {
    if (nrows < 8 || (nrows % 8) != 0 || ncols < 1 || k < QK_K || (k % QK_K) != 0 || nth < 1) return 0;
    const int nb = k / QK_K, groups = nrows / 8;
    const int gpt = (groups + nth - 1) / nth;
    const int g_start = ith * gpt, g_end = (ith + 1) * gpt < groups ? (ith + 1) * gpt : groups;
    if (g_start >= g_end) return nrows;
    if (!iq5t_reserve(nb)) return 0;
    const size_t w_row_bytes = (size_t)nb * sizeof(block_iq5_k), y_row_bytes = (size_t)nb * sizeof(block_q8_K);
    for (int c0 = 0; c0 < ncols; c0 += 96) {
        const int pc = (ncols - c0 < 96) ? (ncols - c0) : 96;
        for (int g = g_start; g < g_end; ++g) {
            iq5t_decode_group((const char *)vx + (size_t)g * 8 * w_row_bytes, w_row_bytes, nb);
            float *og = out + (size_t)c0 * bs + (size_t)g * 8;
            int cc = 0;
            for (; cc + 4 <= pc; cc += 4)
                iq5t_tile(nb, (const char *)vy + (size_t)(c0 + cc) * y_row_bytes, y_row_bytes, og + (size_t)cc * bs, bs, 4);
            if (cc < pc) iq5t_tile(nb, (const char *)vy + (size_t)(c0 + cc) * y_row_bytes, y_row_bytes, og + (size_t)cc * bs, bs, pc - cc);
        }
    }
    return nrows;
}
#else
int sgemm_iq5_k_q8_k_r8t(int nrows, int ncols, int k, const void *vx, const void *vy,
                          float *out, size_t bs, int ith, int nth) {
    (void)nrows; (void)ncols; (void)k; (void)vx; (void)vy; (void)out; (void)bs; (void)ith; (void)nth;
    return 0;
}
#endif

/* ================================================================
 * VNNI variant (AVX-512 VNNI + VL): weights stored as w+128
 * (unsigned operand), per-group seeds -128*bsum cancel the bias.
 * Scales are int32 per group per row.
 * ================================================================ */
#if defined(__AVX512VNNI__) && defined(__AVX512VL__) && defined(PICOLM_AVX2)
#define IQ5V_NC 8

typedef struct { uint8_t *w; int32_t *sl; float *d; int32_t *cr; size_t w_cap, sl_cap, d_cap, cr_cap; } iq5v_scratch_t;
static PICOLM_TLS iq5v_scratch_t iq5v_tl;

static int iq5v_reserve(int nb, int pc) {
    const size_t w = (size_t)nb * 2048, sl = (size_t)nb * 512, d = (size_t)nb * 32, cr = (size_t)pc * nb * 64;
    if (iq5v_tl.w_cap < w)   { _mm_free(iq5v_tl.w);  iq5v_tl.w  = (uint8_t *)_mm_malloc(w, 64);  iq5v_tl.w_cap  = iq5v_tl.w  ? w  : 0; }
    if (iq5v_tl.sl_cap < sl) { _mm_free(iq5v_tl.sl); iq5v_tl.sl = (int32_t *)_mm_malloc(sl, 64); iq5v_tl.sl_cap = iq5v_tl.sl ? sl : 0; }
    if (iq5v_tl.d_cap < d)   { _mm_free(iq5v_tl.d);  iq5v_tl.d  = (float *)_mm_malloc(d, 64);   iq5v_tl.d_cap  = iq5v_tl.d  ? d  : 0; }
    if (iq5v_tl.cr_cap < cr) { _mm_free(iq5v_tl.cr); iq5v_tl.cr = (int32_t *)_mm_malloc(cr, 64); iq5v_tl.cr_cap = iq5v_tl.cr ? cr : 0; }
    return iq5v_tl.w && iq5v_tl.sl && iq5v_tl.d && iq5v_tl.cr;
}

static void iq5v_decode_group(const char *wbase, size_t w_row_bytes, int nb) {
    const __m256i x80 = _mm256_set1_epi8((char)0x80);
    for (int ib = 0; ib < nb; ++ib) {
        __m256i wv[8][8];
        float dd[8];
        int32_t *slb = iq5v_tl.sl + (size_t)ib * 128;
        for (int r = 0; r < 8; ++r) {
            const block_iq5_k *x = (const block_iq5_k *)(wbase + (size_t)r * w_row_bytes) + ib;
            int16_t sc[16];
            iq5t_decode_w(x, wv[r], sc);
            for (int k = 0; k < 8; ++k) wv[r][k] = _mm256_xor_si256(wv[r][k], x80);   /* w + 128 as u8 */
            dd[r] = fp16_to_fp32_lookup(x->d);
            for (int g = 0; g < 16; ++g) slb[g * 8 + r] = (int32_t)sc[g];
        }
        uint8_t *wb = iq5v_tl.w + (size_t)ib * 2048;
        for (int k = 0; k < 8; ++k) {
            __m256i rr[8], o[8];
            for (int r = 0; r < 8; ++r) rr[r] = wv[r][k];
            iq5t_transpose8(rr, o);
            for (int j = 0; j < 8; ++j) _mm256_storeu_si256((__m256i *)(wb + (size_t)(8 * k + j) * 32), o[j]);
        }
        _mm256_storeu_ps(iq5v_tl.d + (size_t)ib * 8, _mm256_loadu_ps(dd));
    }
}

static void iq5v_stage_seeds(const char *vy, size_t y_row_bytes, int c0, int pc, int nb) {
    for (int c = 0; c < pc; ++c) {
        const block_q8_K *yb = (const block_q8_K *)(vy + (size_t)(c0 + c) * y_row_bytes);
        int32_t *dst = iq5v_tl.cr + (size_t)c * nb * 16;
        for (int ib = 0; ib < nb; ++ib) {
            const __m256i b16 = _mm256_loadu_si256((const __m256i *)yb[ib].bsums);
            const __m256i lo = _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_castsi256_si128(b16)), 7);
            const __m256i hi = _mm256_slli_epi32(_mm256_cvtepi16_epi32(_mm256_extracti128_si256(b16, 1)), 7);
            _mm256_storeu_si256((__m256i *)(dst + (size_t)ib * 16),     _mm256_sub_epi32(_mm256_setzero_si256(), lo));
            _mm256_storeu_si256((__m256i *)(dst + (size_t)ib * 16 + 8), _mm256_sub_epi32(_mm256_setzero_si256(), hi));
        }
    }
}

static void iq5v_tile(int nb, const char *y0, size_t y_row_bytes, const int32_t *cr0,
                      float *out, size_t bs, const int NC) {
    __m256 facc[IQ5V_NC];
    for (int c = 0; c < NC; ++c) facc[c] = _mm256_setzero_ps();
    for (int ib = 0; ib < nb; ++ib) {
        const uint8_t *wb = iq5v_tl.w + (size_t)ib * 2048;
        const int32_t *slb = iq5v_tl.sl + (size_t)ib * 128;
        const block_q8_K *yb[IQ5V_NC];
        const int32_t *crb[IQ5V_NC];
        for (int c = 0; c < NC; ++c) {
            yb[c] = (const block_q8_K *)(y0 + (size_t)c * y_row_bytes) + ib;
            crb[c] = cr0 + ((size_t)c * nb + ib) * 16;
        }
        __m256i isum[IQ5V_NC];
        for (int c = 0; c < NC; ++c) isum[c] = _mm256_setzero_si256();
        for (int g = 0; g < 16; ++g) {
            const __m256i w0 = _mm256_loadu_si256((const __m256i *)(wb + (size_t)(4 * g + 0) * 32));
            const __m256i w1 = _mm256_loadu_si256((const __m256i *)(wb + (size_t)(4 * g + 1) * 32));
            const __m256i w2 = _mm256_loadu_si256((const __m256i *)(wb + (size_t)(4 * g + 2) * 32));
            const __m256i w3 = _mm256_loadu_si256((const __m256i *)(wb + (size_t)(4 * g + 3) * 32));
            const __m256i s32 = _mm256_loadu_si256((const __m256i *)(slb + g * 8));
            for (int c = 0; c < NC; ++c) {
                const int8_t *q = yb[c]->qs + 16 * g;
                int d0, d1, d2, d3;
                memcpy(&d0, q, 4); memcpy(&d1, q + 4, 4); memcpy(&d2, q + 8, 4); memcpy(&d3, q + 12, 4);
                __m256i t = _mm256_set1_epi32(crb[c][g]);
                t = _mm256_dpbusd_epi32(t, w0, _mm256_set1_epi32(d0));
                t = _mm256_dpbusd_epi32(t, w1, _mm256_set1_epi32(d1));
                t = _mm256_dpbusd_epi32(t, w2, _mm256_set1_epi32(d2));
                t = _mm256_dpbusd_epi32(t, w3, _mm256_set1_epi32(d3));
                isum[c] = _mm256_add_epi32(isum[c], _mm256_mullo_epi32(t, s32));
            }
        }
        const __m256 wsc = _mm256_loadu_ps(iq5v_tl.d + (size_t)ib * 8);
        for (int c = 0; c < NC; ++c)
#if defined(__FMA__)
            facc[c] = _mm256_fmadd_ps(_mm256_cvtepi32_ps(isum[c]),
                                      _mm256_mul_ps(wsc, _mm256_set1_ps(yb[c]->d)), facc[c]);
#else
            facc[c] = _mm256_add_ps(_mm256_mul_ps(_mm256_cvtepi32_ps(isum[c]),
                                      _mm256_mul_ps(wsc, _mm256_set1_ps(yb[c]->d))), facc[c]);
#endif
    }
    for (int c = 0; c < NC; ++c) _mm256_storeu_ps(out + (size_t)c * bs, facc[c]);
}

int sgemm_iq5_k_q8_k_r8v(int nrows, int ncols, int k, const void *vx, const void *vy,
                          float *out, size_t bs, int ith, int nth) {
    if (nrows < 8 || (nrows % 8) != 0 || ncols < 1 || k < QK_K || (k % QK_K) != 0 || nth < 1) return 0;
    const int nb = k / QK_K, groups = nrows / 8;
    const int gpt = (groups + nth - 1) / nth;
    const int g_start = ith * gpt, g_end = (ith + 1) * gpt < groups ? (ith + 1) * gpt : groups;
    if (g_start >= g_end) return nrows;
    if (!iq5v_reserve(nb, ncols < 96 ? ncols : 96)) return 0;
    const size_t w_row_bytes = (size_t)nb * sizeof(block_iq5_k), y_row_bytes = (size_t)nb * sizeof(block_q8_K);
    for (int c0 = 0; c0 < ncols; c0 += 96) {
        const int pc = (ncols - c0 < 96) ? (ncols - c0) : 96;
        iq5v_stage_seeds((const char *)vy, y_row_bytes, c0, pc, nb);
        for (int g = g_start; g < g_end; ++g) {
            iq5v_decode_group((const char *)vx + (size_t)g * 8 * w_row_bytes, w_row_bytes, nb);
            float *og = out + (size_t)c0 * bs + (size_t)g * 8;
            int cc = 0;
            for (; cc + 8 <= pc; cc += 8)
                iq5v_tile(nb, (const char *)vy + (size_t)(c0 + cc) * y_row_bytes, y_row_bytes,
                          iq5v_tl.cr + (size_t)cc * nb * 16, og + (size_t)cc * bs, bs, 8);
            if (cc + 4 <= pc) { iq5v_tile(nb, (const char *)vy + (size_t)(c0 + cc) * y_row_bytes, y_row_bytes, iq5v_tl.cr + (size_t)cc * nb * 16, og + (size_t)cc * bs, bs, 4); cc += 4; }
            if (cc + 2 <= pc) { iq5v_tile(nb, (const char *)vy + (size_t)(c0 + cc) * y_row_bytes, y_row_bytes, iq5v_tl.cr + (size_t)cc * nb * 16, og + (size_t)cc * bs, bs, 2); cc += 2; }
            if (cc < pc) iq5v_tile(nb, (const char *)vy + (size_t)(c0 + cc) * y_row_bytes, y_row_bytes, iq5v_tl.cr + (size_t)cc * nb * 16, og + (size_t)cc * bs, bs, 1);
        }
    }
    return nrows;
}
#else
int sgemm_iq5_k_q8_k_r8v(int nrows, int ncols, int k, const void *vx, const void *vy,
                          float *out, size_t bs, int ith, int nth) {
    (void)nrows; (void)ncols; (void)k; (void)vx; (void)vy; (void)out; (void)bs; (void)ith; (void)nth;
    return 0;   /* no AVX-512 VNNI+VL: caller falls back to r8t */
}
#endif

int sgemm_iq5_k_q8_k_best(int nrows, int ncols, int k, const void *vx, const void *vy,
                          float *out, size_t bs, int ith, int nth) {
    if (nrows < 1 || ncols < 1 || k % QK_K != 0) return 0;
    static int r8_en = -1;
    if (r8_en < 0) { const char *e = getenv("PICOLM_IQ5K_R8"); r8_en = !(e && e[0] == '0'); }
    if (r8_en && nrows % 8 == 0 && ncols >= 4) {
        int r = sgemm_iq5_k_q8_k_r8v(nrows, ncols, k, vx, vy, out, bs, ith, nth);
        if (!r) r = sgemm_iq5_k_q8_k_r8t(nrows, ncols, k, vx, vy, out, bs, ith, nth);
        if (r) return r;
    }
    /* Fallback: decode-once per row, dot against all columns. */
    const int nb = k / QK_K;
    const int gpt = (nrows + nth - 1) / nth;
    const int r0 = ith * gpt;
    const int r1 = (ith + 1) * gpt < nrows ? (ith + 1) * gpt : nrows;
#if defined(PICOLM_AVX512) && defined(__AVX512F__) && !defined(PICOLM_FORCE_SCALAR)
    {
        float *tmp = (float *)malloc((size_t)ncols * sizeof(float));
        if (!tmp) return 0;
        for (int i = r0; i < r1; ++i) {
            const void *w = (const char *)vx + (size_t)i * nb * sizeof(block_iq5_k);
            for (int c = 0; c < ncols; ++c) tmp[c] = 0.0f;
            iq5_k_batch_avx512(w, vy, (size_t)nb * sizeof(block_q8_K), k, ncols, tmp);
            for (int c = 0; c < ncols; ++c) out[(size_t)c * bs + i] = tmp[c];
        }
        free(tmp);
    }
#elif defined(PICOLM_AVX2) && defined(__AVX2__) && !defined(PICOLM_FORCE_SCALAR)
    {
        float *tmp = (float *)malloc((size_t)ncols * sizeof(float));
        if (!tmp) return 0;
        for (int i = r0; i < r1; ++i) {
            const void *w = (const char *)vx + (size_t)i * nb * sizeof(block_iq5_k);
            for (int c = 0; c < ncols; ++c) tmp[c] = 0.0f;
            iq5_k_batch_avx2(w, vy, (size_t)nb * sizeof(block_q8_K), k, ncols, tmp);
            for (int c = 0; c < ncols; ++c) out[(size_t)c * bs + i] = tmp[c];
        }
        free(tmp);
    }
#elif defined(PICOLM_NEON) && !defined(PICOLM_FORCE_SCALAR)
    {
        float *tmp = (float *)malloc((size_t)ncols * sizeof(float));
        if (!tmp) return 0;
        for (int i = r0; i < r1; ++i) {
            const void *w = (const char *)vx + (size_t)i * nb * sizeof(block_iq5_k);
            for (int c = 0; c < ncols; ++c) tmp[c] = 0.0f;
            iq5_k_batch_neon(w, vy, (size_t)nb * sizeof(block_q8_K), k, ncols, tmp);
            for (int c = 0; c < ncols; ++c) out[(size_t)c * bs + i] = tmp[c];
        }
        free(tmp);
    }
#else
    for (int i = r0; i < r1; ++i)
        for (int c = 0; c < ncols; ++c)
            out[(size_t)c * bs + i] = vec_dot_iq5_k_q8_k(
                (const char *)vx + (size_t)i * nb * sizeof(block_iq5_k),
                (const char *)vy + (size_t)c * nb * sizeof(block_q8_K), k);
#endif
    return 1;
}