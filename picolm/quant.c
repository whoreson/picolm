#include "quant.h"
#include <string.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <assert.h>
#include <stdbool.h>

/* ================================================================
 * IQ4_NL dequantization lookup table
 * 16 non-linear int8 values, one per 4-bit index.
 * Derived from llama.cpp ggml-common.h GGML_TABLE_BEGIN(int8_t, kvalues_iq4nl, 16)
 * Provides better accuracy than linear Q4_0 mapping at same 2.25 BPW.
 * ================================================================ */
const int8_t kvalues_iq4nl[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
      1,   13,   25,  38,  53,  69,  89, 113,
};

/* MXFP4 E2M1 values, doubled (llama.cpp kvalues_fp4 / ik_llama kvalues_mxfp4).
 * Entry n corresponds to nibble n: bit3 = sign, bits2..1 = exponent, bit0 = mant.
 * The doubled values combine with picolm_e8m0_to_fp32_half() (which is 0.5*2^(e-127))
 * so that d * nibble_v equals the true E2M1 float. */
const int8_t kvalues_mxfp4[16] = {
    0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12,
};

/* ================================================================
 * IQ2_K non-linear values table (8 entries, int8)
 * Derived from llama.cpp ggml-common.h GGML_TABLE_BEGIN(int8_t, iq2nl_values, 8)
 * Normal table (indices 0-3): {-31, -13, 1, 17}
 * Shifted table (indices 4-7): {-26, -8, 6, 22}
 * ================================================================ */
const int8_t iq2nl_values[8] = { -31, -13, 1, 17,  -26, -8, 6, 22 };

/* ================================================================
 * IQ3_K non-linear values table (16 entries, int8)
 * Derived from llama.cpp ggml-common.h GGML_TABLE_BEGIN(int8_t, iq3nl_values, 16)
 * Normal table (indices 0-7):  {-63, -40, -23, -10, 1, 13, 28, 47}
 * Shifted table (indices 8-15): {-59, -36, -19, -6, 5, 17, 32, 51}
 * ================================================================ */
const int8_t iq3nl_values[16] = {
    -63, -40, -23, -10, 1, 13, 28, 47,
    -59, -36, -19,  -6, 5, 17, 32, 51,
};

/* ================================================================
 * IQ4_K non-linear values table (32 entries, int8)
 * Derived from llama.cpp ggml-common.h GGML_TABLE_BEGIN(int8_t, iq4k_values, 32)
 * Table 0 (indices 0-15):  {-127,-104,-83,-65,-49,-35,-22,-10, 1,13,25,38,53,69,89,113}
 * Table 1 (indices 16-31): {-123,-100,-79,-61,-45,-31,-18, -6, 5,17,29,42,57,73,93,117}
 * ================================================================ */
const int8_t iq4k_values[32] = {
    -127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113,
    -123, -100, -79, -61, -45, -31, -18,  -6, 5, 17, 29, 42, 57, 73, 93, 117,
};

/* IQ5_K non-linear values table (64 entries, int8).
 * Derived from ik_llama.cpp ggml-common.h GGML_TABLE_BEGIN(int8_t, iq5nl_values, 64). */
const int8_t iq5nl_values[64] = {
    -126, -114, -103,  -92,  -83,  -74,  -65,  -57,  -50,  -43,  -36,  -30,  -24,  -18,  -12,   -6,
     -1,    5,   11,   17,   23,   29,   36,   43,   51,   59,   68,   77,   87,   97,  109,  121,
    -124, -112, -101,  -90,  -81,  -72,  -63,  -55,  -48,  -41,  -34,  -28,  -22,  -16,  -10,  -4,
     1,    7,   13,   19,   25,   31,   38,   45,   53,   61,   70,   79,   89,   99,  111,  123,
};

/* IQ2_K_R4 constant: QK_K = 256 (standard K-quant block size) */
#define QK_K 256

/* Forward decl for vec_dot path */
void dequantize_row_iq2_k_r4_single(const block_iq2_k_r4 *x, float *dst, int n, int row);
void dequantize_row_iq3_k_r4_single(const block_iq3_k_r4 *x, float *dst, int n, int row);
void dequantize_row_iq4_k_r4_single(const block_iq4_k_r4 *x, float *dst, int n, int row);
void dequantize_row_iq4_k(const void *src, float *dst, int n);
void dequantize_row_iq4_k_r4(const void *src, float *dst, int n);
void dequantize_row_iq6_k(const void *src, float *dst, int n);
void dequantize_row_q4_k_r4(const void *src, float *dst, int n);
void dequantize_row_q4_k_r4_single(const block_q4_k_r4 *x, float *dst, int n, int row);

/* ================================================================
 * FP16 <-> FP32 lookup table (mirrors llama.cpp's ggml_table_f32_f16)
 *
 * 64KB table initialized once at startup. Each entry maps a uint16_t
 * FP16 bit pattern to its FP32 value. This is significantly faster
 * than computing the conversion on-the-fly, especially without F16C.
 * ================================================================ */

static float fp16_to_fp32_table[1 << 16];
static int fp16_table_initialized = 0;

#ifdef PICOLM_PS
/* PowerPC paired-singles globals.
 *
 * These MUST be declared up here, above every user: the paired-singles code
 * is spread over the whole file (vec_dot_q8_0_f32 near the top uses ps_zero),
 * while the ps_* helper block that originally defined them sits near line
 * 10600. A definition down there only works if every earlier user happens to
 * be compiled out -- which is why HAVE_PS never actually built: the first
 * -DHAVE_PS compile failed with "'ps_zero' undeclared" at the first
 * vec_dot_q8_0_f32 use. */
#define GQR_S8 0x00060006u  /* GQR7: load/store type s8, scale 0 */
static const float ps_zero[2] __attribute__((aligned(8))) = {0.0f, 0.0f};

#include "paired_singles.h"
/* Define the ps_* / psq_* assembler macros used by the kernels below.
 *
 * With PICOLM_PS_LONG_OPCODES they emit raw .long words, which is what makes
 * this code assemblable by a binutils without paired-singles support (the
 * Wii's as 2.18 rejects every ps_* mnemonic). Without it they merely re-map
 * PicoLM's (rt, dq, ra, w, i) call convention onto the canonical "dq(ra)"
 * syntax, for assemblers that do understand the mnemonics.
 *
 * See paired_singles.h for the bit-field layout, the verification, and the
 * important caveat: this only fixes ASSEMBLY. On a kernel built without
 * CONFIG_ALTIVEC the instructions still raise SIGILL at run time. */
__asm__(PICOLM_PS_ASM_PRELUDE);
#endif

void fp16_table_init(void) {
    if (fp16_table_initialized) return;
    for (int i = 0; i < (1 << 16); i++) {
        fp16_to_fp32_table[i] = fp16_to_fp32((uint16_t)i);
    }
    fp16_table_initialized = 1;
#ifdef PICOLM_PS
    ps_init_gqr(); /* Set GQR7 to s8 type for paired-singles int8 loads */
#endif
}

/* Fast lookup-based FP16->FP32 conversion */
float fp16_to_fp32_lookup(uint16_t h) {
#ifdef PICOLM_NEON_AARCH64
    __fp16 tmp;
    memcpy(&tmp, &h, 2);
    return (float)tmp;
#elif defined(PICOLM_NEON)
    /* 32-bit ARM: no __fp16 type, use lookup table */
    return fp16_to_fp32_table[h];
#else
    return fp16_to_fp32_table[h];
#endif
}

/* ================================================================
 * FP16 <-> FP32 conversion (software, no hardware dependency)
 * ================================================================ */

/* fp16-fp32 dot product: sum of fp16_to_fp32_lookup(k[i]) * x[i] for i=0..n-1 */
float vec_dot_f16_f32(const void *src, const float *x, int n) {
    const uint16_t *k = (const uint16_t *)src;
#ifdef PICOLM_AVX512
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512 kf = fp16x16_to_fp32_inline(k + i);
        __m512 xf = _mm512_loadu_ps(x + i);
        acc = _mm512_fmadd_ps(kf, xf, acc);
    }
    float sumf = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) sumf += fp16_to_fp32_lookup(k[i]) * x[i];
    return sumf;
#elif defined(PICOLM_NEON)
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        /* vcvt_f32_f16: hardware vector F16->F32 conversion (4 at a time) */
        float16x4_t hf0 = vld1_f16((const float16_t *)k + i);
        float32x4_t kf0 = vcvt_f32_f16(hf0);
        float32x4_t xf0 = vld1q_f32(x + i);
        acc0 = vmlaq_f32(acc0, kf0, xf0);
        float16x4_t hf1 = vld1_f16((const float16_t *)k + i + 4);
        float32x4_t kf1 = vcvt_f32_f16(hf1);
        float32x4_t xf1 = vld1q_f32(x + i + 4);
        acc1 = vmlaq_f32(acc1, kf1, xf1);
    }
    float sumf = vaddvq_f32(vaddq_f32(acc0, acc1));
    for (; i < n; i++) sumf += fp16_to_fp32_lookup(k[i]) * x[i];
    return sumf;
#elif defined(PICOLM_AVX)
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 kf = fp16x8_to_fp32_inline(k + i);
        __m256 xf = _mm256_loadu_ps(x + i);
        acc = _mm256_add_ps(acc, _mm256_mul_ps(kf, xf));
    }
    float sumf = hsum_avx(acc);
    for (; i < n; i++) sumf += fp16_to_fp32_lookup(k[i]) * x[i];
    return sumf;
#elif defined(PICOLM_SSE2)
    __m128 acc = _mm_setzero_ps();
    int i = 0;
    for (; i + 3 < n; i += 4) {
        __m128 kf = fp16x4_to_fp32_inline(k + i);
        __m128 xf = _mm_loadu_ps(x + i);
        acc = _mm_add_ps(acc, _mm_mul_ps(kf, xf));
    }
    float sumf = hsum_sse(acc);
    for (; i < n; i++) sumf += fp16_to_fp32_lookup(k[i]) * x[i];
    return sumf;
#else
    float sumf = 0.0f;
    for (int i = 0; i < n; i++) sumf += fp16_to_fp32_lookup(k[i]) * x[i];
    return sumf;
#endif
}

float fp16_to_fp32(uint16_t h) {
    /* Pure integer FP16->FP32 conversion. Avoids FPU arithmetic entirely.
     * Replaces the "magic subtraction" trick which was buggy on GCC 3.3.6
     * Alpha (FPU register corruption) and works correctly on all platforms. */
    uint32_t sign = (uint32_t)(h >> 15) << 31;
    uint32_t exp_mant = h & 0x7FFF;

    if (exp_mant == 0) {
        uint32_t result = sign;
        float rv; memcpy(&rv, &result, sizeof(float)); return rv;
    }
    if (exp_mant >= 0x7C00) {
        uint32_t result = sign | (exp_mant == 0x7C00 ? 0x7F800000U : 0x7FC00000U);
        float rv; memcpy(&rv, &result, sizeof(float)); return rv;
    }
    if ((exp_mant >> 10) == 0) {
        uint32_t m = exp_mant & 0x3FF;
        int shift = 0;
        while ((m & 0x200) == 0) { m <<= 1; shift++; }
        /* FP32 exponent: normalized FP16 subnormal is 0.m * 2^-14,
         * after shifting left by 'shift' bits to normalize:
         * 1.fraction * 2^(-15-shift). FP32 biased exponent = 112 - shift */
        uint32_t exp32 = 112 - shift;
        uint32_t mant32 = (m & 0x1FF) << (23 - 9);
        uint32_t result = sign | (exp32 << 23) | mant32;
        float rv; memcpy(&rv, &result, sizeof(float)); return rv;
    }

    uint32_t exp16 = exp_mant >> 10;
    uint32_t mant16 = exp_mant & 0x3FF;
    uint32_t result = sign | ((exp16 - 15 + 127) << 23) | (mant16 << 13);
    float rv; memcpy(&rv, &result, sizeof(float)); return rv;
}

/* BF16 -> FP32 conversion */
float bf16_to_fp32(uint16_t x) {
    union { uint32_t u; float f; } o;
    o.u = ((uint32_t)x) << 16;
    return o.f;
}

float vec_dot_bf16_f32(const void *src, const float *x, int n) {
    const uint16_t *bf16 = (const uint16_t *)src;
#ifdef PICOLM_AVX512
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        /* _mm512_cvtepu16_epi32: 16 x uint16 -> 16 x uint32 (zero-extended) */
        __m512i bits = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(bf16 + i)));
        __m512 bf = _mm512_castsi512_ps(_mm512_slli_epi32(bits, 16));
        __m512 xf = _mm512_loadu_ps(x + i);
        acc = _mm512_fmadd_ps(bf, xf, acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) sum += bf16_to_fp32(bf16[i]) * x[i];
    return sum;
#elif defined(PICOLM_AVX2)
    /* AVX2: _mm256_cvtepu16_epi32 doesn't exist, so we widen 8 uint16 ->
     * 8 uint32 via two 4-wide lanes (low 4 from low 64 bits, high 4 from
     * bits 64..127), then shift-left 16 to produce fp32 bitcasts. */
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i *)(bf16 + i));
        __m128i lo4 = _mm_cvtepu16_epi32(_mm_unpacklo_epi64(h, h)); /* [0,1,2,3] */
        __m128i hi4 = _mm_cvtepu16_epi32(_mm_unpackhi_epi64(h, h)); /* [4,5,6,7] */
        __m256i bits = _mm256_set_m128i(hi4, lo4);
        __m256 bf = _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16));
        __m256 xf = _mm256_loadu_ps(x + i);
        acc = _mm256_fmadd_ps(bf, xf, acc);
    }
    float sum = hsum_avx(acc);
    for (; i < n; i++) sum += bf16_to_fp32(bf16[i]) * x[i];
    return sum;
#elif defined(PICOLM_AVX)
    /* AVX without AVX2 integer: convert 8 bf16 -> fp32 scalar, then
     * vectorized multiply-add. The bottleneck is the conversion, not the
     * MAC, so a tight scalar inner + 256-bit FMA is still a win over
     * fully scalar. */
    __m256 acc = _mm256_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m256 bf = _mm256_set_ps(bf16_to_fp32(bf16[i+7]), bf16_to_fp32(bf16[i+6]),
                                   bf16_to_fp32(bf16[i+5]), bf16_to_fp32(bf16[i+4]),
                                   bf16_to_fp32(bf16[i+3]), bf16_to_fp32(bf16[i+2]),
                                   bf16_to_fp32(bf16[i+1]), bf16_to_fp32(bf16[i]));
        __m256 xf = _mm256_loadu_ps(x + i);
        acc = _mm256_add_ps(_mm256_mul_ps(bf, xf), acc);
    }
    float sum = hsum_avx(acc);
    for (; i < n; i++) sum += bf16_to_fp32(bf16[i]) * x[i];
    return sum;
#elif defined(PICOLM_NEON)
    /* NEON: 4-wide bf16 -> fp32 via shift+reinterpret.
     * bf16 bitcast: uint16 value << 16 = fp32 with same sign/exp/mantissa. */
    float32x4_t acc0 = vdupq_n_f32(0.0f);
    float32x4_t acc1 = vdupq_n_f32(0.0f);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        uint16x4_t h0 = vld1_u16(bf16 + i);
        uint16x4_t h1 = vld1_u16(bf16 + i + 4);
        /* uint16 -> uint32 (zero-extend low/half), shift << 16, reinterpret as fp32 */
        uint32x4_t bits0 = vshlq_n_u32(vmovl_u16(h0), 16);
        uint32x4_t bits1 = vshlq_n_u32(vmovl_u16(h1), 16);
        float32x4_t bf0 = vreinterpretq_f32_u32(bits0);
        float32x4_t bf1 = vreinterpretq_f32_u32(bits1);
        float32x4_t xf0 = vld1q_f32(x + i);
        float32x4_t xf1 = vld1q_f32(x + i + 4);
        acc0 = vmlaq_f32(acc0, bf0, xf0);
        acc1 = vmlaq_f32(acc1, bf1, xf1);
    }
    float sum = vaddvq_f32_compat(vaddq_f32(acc0, acc1));
    for (; i < n; i++) sum += bf16_to_fp32(bf16[i]) * x[i];
    return sum;
#else
    float sum = 0.0f;
    for (int i = 0; i < n; i++) sum += bf16_to_fp32(bf16[i]) * x[i];
    return sum;
#endif
}

void dequantize_row_bf16(const void *src, float *dst, int n) {
    const uint16_t *bf16 = (const uint16_t *)src;
#ifdef PICOLM_AVX512
    int i = 0;
    for (; i + 15 < n; i += 16) {
        __m512i bits = _mm512_cvtepu16_epi32(_mm256_loadu_si256((const __m256i *)(bf16 + i)));
        __m512 bf = _mm512_castsi512_ps(_mm512_slli_epi32(bits, 16));
        _mm512_storeu_ps(dst + i, bf);
    }
    for (; i < n; i++) dst[i] = bf16_to_fp32(bf16[i]);
#elif defined(PICOLM_AVX2)
    int i = 0;
    for (; i + 7 < n; i += 8) {
        __m128i h = _mm_loadu_si128((const __m128i *)(bf16 + i));
        __m128i lo4 = _mm_cvtepu16_epi32(_mm_unpacklo_epi64(h, h));
        __m128i hi4 = _mm_cvtepu16_epi32(_mm_unpackhi_epi64(h, h));
        __m256i bits = _mm256_set_m128i(hi4, lo4);
        _mm256_storeu_ps(dst + i, _mm256_castsi256_ps(_mm256_slli_epi32(bits, 16)));
    }
    for (; i < n; i++) dst[i] = bf16_to_fp32(bf16[i]);
#elif defined(PICOLM_AVX)
    int i = 0;
    for (; i + 7 < n; i += 8) {
        dst[i]     = bf16_to_fp32(bf16[i]);
        dst[i + 1] = bf16_to_fp32(bf16[i + 1]);
        dst[i + 2] = bf16_to_fp32(bf16[i + 2]);
        dst[i + 3] = bf16_to_fp32(bf16[i + 3]);
        dst[i + 4] = bf16_to_fp32(bf16[i + 4]);
        dst[i + 5] = bf16_to_fp32(bf16[i + 5]);
        dst[i + 6] = bf16_to_fp32(bf16[i + 6]);
        dst[i + 7] = bf16_to_fp32(bf16[i + 7]);
    }
    for (; i < n; i++) dst[i] = bf16_to_fp32(bf16[i]);
#elif defined(PICOLM_NEON)
    int i = 0;
    for (; i + 7 < n; i += 8) {
        uint16x4_t h0 = vld1_u16(bf16 + i);
        uint16x4_t h1 = vld1_u16(bf16 + i + 4);
        vst1q_f32(dst + i,     vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(h0), 16)));
        vst1q_f32(dst + i + 4, vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(h1), 16)));
    }
    for (; i < n; i++) dst[i] = bf16_to_fp32(bf16[i]);
#else
    for (int i = 0; i < n; i++) dst[i] = bf16_to_fp32(bf16[i]);
#endif
}

uint16_t fp32_to_fp16(float f) {
#ifdef PICOLM_NEON_AARCH64
    __fp16 tmp = f;
    uint16_t res;
    memcpy(&res, &tmp, 2);
    return res;
#else
    /* 32-bit ARM and non-NEON: software conversion */
    uint32_t bits;
    memcpy(&bits, &f, sizeof(float));

    uint32_t sign = (bits >> 16) & 0x8000;
    int      exp  = (int)((bits >> 23) & 0xFF) - 127 + 15;
    uint32_t mant = bits & 0x7FFFFF;

    if (((bits >> 23) & 0xFF) == 0) {
        return (uint16_t)sign; /* zero or f32 subnormal -> fp16 zero */
    }
    if (((bits >> 23) & 0xFF) == 0xFF) {
        /* inf / nan */
        return (uint16_t)(sign | 0x7C00 | (mant ? 0x0200 : 0));
    }
    if (exp >= 31) {
        return (uint16_t)(sign | 0x7C00); /* overflow -> inf */
    }
    if (exp <= 0) {
        if (exp < -10) return (uint16_t)sign; /* too small -> zero */
        /* subnormal fp16 */
        mant |= 0x800000;
        uint32_t shift = (uint32_t)(14 - exp);
        /* round to nearest */
        uint32_t round_bit = 1U << (shift - 1);
        mant = (mant + round_bit) >> shift;
        return (uint16_t)(sign | mant);
    }

    /* round to nearest even */
    mant += 0x00001000; /* bit 12 */
    if (mant & 0x00800000) {
        mant = 0;
        exp++;
        if (exp >= 31) return (uint16_t)(sign | 0x7C00);
    }
    return (uint16_t)(sign | ((uint32_t)exp << 10) | (mant >> 13));
#endif
}

/* ---- Q4_K helpers ---- */

static inline void get_scale_min_k4(int j, const uint8_t *q, uint8_t *sc, uint8_t *mn) {
    if (j < 4) {
        *sc = q[j] & 63;
        *mn = q[j + 4] & 63;
    } else {
        *sc = (uint8_t)((q[j + 4] & 0xF) | ((q[j - 4] >> 6) << 4));
        *mn = (uint8_t)((q[j + 4] >>  4) | ((q[j    ] >> 6) << 4));
    }
}

/* ================================================================
 * Dequantization kernels (scalar — used for embedding lookup etc.)
 * ================================================================ */

void dequantize_row_q4_K(const void *src, float *dst, int n) {
    const block_q4_K *blocks = (const block_q4_K *)src;
    int nb = n / 256;

    for (int i = 0; i < nb; i++) {
        const block_q4_K *b = &blocks[i];
        float d    = fp16_to_fp32_lookup(b->d);
        float dmin = fp16_to_fp32_lookup(b->dmin);
        const uint8_t *q = b->qs;
        float *y = dst + i * 256;

        int is = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t sc, mn;
            get_scale_min_k4(is, b->scales, &sc, &mn);
            float d1 = d * (float)sc;
            float m1 = dmin * (float)mn;
            get_scale_min_k4(is + 1, b->scales, &sc, &mn);
            float d2 = d * (float)sc;
            float m2 = dmin * (float)mn;

            for (int l = 0; l < 32; l++) {
                y[l]      = d1 * (float)(q[l] & 0xF) - m1;
            }
            for (int l = 0; l < 32; l++) {
                y[l + 32] = d2 * (float)(q[l] >> 4)  - m2;
            }
            y  += 64;
            q  += 32;
            is += 2;
        }
    }
}

void dequantize_row_q3_K(const void *src, float *dst, int n) {
    /* Ported from llama.cpp ggml-quants.c dequantize_row_q3_K */
    const block_q3_K *blocks = (const block_q3_K *)src;
    int nb = n / 256;

    for (int i = 0; i < nb; i++) {
        const block_q3_K *b = &blocks[i];
        float d = fp16_to_fp32_lookup(b->d);

        /* Unpack 16 scales from 12 bytes using llama.cpp's bit-interleaving */
        uint32_t aux[4];
        memcpy(aux, b->scales, 12);
        uint32_t tmp = aux[2];
        aux[2] = ((aux[0] >> 4) & 0x0F0F0F0F) | (((tmp >> 4) & 0x03030303) << 4);
        aux[3] = ((aux[1] >> 4) & 0x0F0F0F0F) | (((tmp >> 6) & 0x03030303) << 4);
        aux[0] = (aux[0] & 0x0F0F0F0F) | (((tmp >> 0) & 0x03030303) << 4);
        aux[1] = (aux[1] & 0x0F0F0F0F) | (((tmp >> 2) & 0x03030303) << 4);
        const int8_t *scales = (const int8_t *)aux;

        const uint8_t *q = b->qs;
        const uint8_t *hm = b->hmask;
        uint8_t m = 1;

        float *y = dst + i * 256;
        int is = 0;
        float dl;
        for (int chunk = 0; chunk < 256; chunk += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                dl = d * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * (float)((int8_t)((q[l] >> shift) & 3) - ((hm[l] & m) ? 0 : 4));
                }
                dl = d * (scales[is++] - 32);
                for (int l = 0; l < 16; ++l) {
                    *y++ = dl * (float)((int8_t)((q[l+16] >> shift) & 3) - ((hm[l+16] & m) ? 0 : 4));
                }
                shift += 2;
                m <<= 1;
            }
            q += 32;
        }
    }
}

void dequantize_row_q2_K(const void *src, float *dst, int n) {
    /* Q2_K: 256 values per block, 84 bytes
     * Dequant: val = d * scale * q - dmin * min
     * q is 2-bit, scale and min are 4-bit each, packed in scales[16]
     * Quant layout: for each 128-value chunk, 4 bit-shifts (0,2,4,6)
     * across 32 qs bytes (2 groups of 16), giving 128 values per chunk.
     * Two chunks per block = 256 values total.
     * Ported from llama.cpp ggml-quants.c dequantize_row_q2_K */
    const block_q2_K *blocks = (const block_q2_K *)src;
    int nb = n / 256;

    for (int i = 0; i < nb; i++) {
        const block_q2_K *b = &blocks[i];
        float d    = fp16_to_fp32_lookup(b->d);
        float dmin = fp16_to_fp32_lookup(b->dmin);

        const uint8_t *q = b->qs;
        float *y = dst + i * 256;

        int is = 0;
        float dl, ml;
        for (int chunk = 0; chunk < 256; chunk += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = b->scales[is++];
                dl = d * (sc & 0xF); ml = dmin * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * (int8_t)((q[l] >> shift) & 3) - ml;

                sc = b->scales[is++];
                dl = d * (sc & 0xF); ml = dmin * (sc >> 4);
                for (int l = 0; l < 16; ++l) *y++ = dl * (int8_t)((q[l+16] >> shift) & 3) - ml;

                shift += 2;
            }
            q += 32;
        }
    }
}

void dequantize_row_q6_K(const void *src, float *dst, int n) {
    const block_q6_K *blocks = (const block_q6_K *)src;
    int nb = n / 256;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint8_t *ql = blocks[i].ql;
        const uint8_t *qh = blocks[i].qh;
        const int8_t  *sc = blocks[i].scales;
        float *y = dst + i * 256;

        for (int chunk = 0; chunk < 256; chunk += 128) {
            int is = chunk / 16;
            for (int l = 0; l < 32; l++) {
                int q1 = (int)((ql[l]      & 0xF) | (((qh[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql[l + 32] & 0xF) | (((qh[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql[l]      >> 4)  | (((qh[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql[l + 32] >> 4)  | (((qh[l] >> 6) & 3) << 4)) - 32;
                int is_l = is + (l / 16);
                y[l]      = d * (float)sc[is_l + 0] * (float)q1;
                y[l + 32] = d * (float)sc[is_l + 2] * (float)q2;
                y[l + 64] = d * (float)sc[is_l + 4] * (float)q3;
                y[l + 96] = d * (float)sc[is_l + 6] * (float)q4;
            }
            y  += 128;
            ql += 64;
            qh += 32;
        }
    }
}

/* Q6_K_R4 dequantize: 4 interleaved rows of 256 values, 840 bytes/block group.
 * Ported bit-for-bit from ik_llama.cpp's dequantize_row_q6_k_r4()
 * (ggml/src/iqk/iqk_quantize.cpp). n = elements per logical row (multiple
 * of 256); dst must hold 4*n floats, row k at dst + k*n. */
void dequantize_row_q6_K_R4(const void *src, float *dst, int n) {
    const block_q6_K_R4 *x = (const block_q6_K_R4 *)src;
    const int nb = n / 256;

    for (int k = 0; k < 4; k++) {
        float *yk = dst + k * n;
        for (int ibl = 0; ibl < nb; ibl++) {
            const float d = fp16_to_fp32_lookup(x[ibl].d[k]);
            const uint8_t *ql = x[ibl].ql;
            const uint8_t *qh = x[ibl].qh;
            float *y = yk + ibl * 256;

            for (int ib = 0; ib < 8; ib++) {
                const float dl1 = d * (float)x[ibl].scales[8 * ib + k + 0];
                const float dl2 = d * (float)x[ibl].scales[8 * ib + k + 4];
                float *yp = y + ib * 32;

                for (int i = 0; i < 4; i++) {
                    yp[i +  0] = dl1 * (float)(((ql[4 * k + i +  0] & 0xf) | ((qh[4 * k + i +  0] << 4) & 0x30)) - 32);
                    yp[i +  8] = dl1 * (float)(((ql[4 * k + i +  0] >> 4)  | ((qh[4 * k + i +  0] << 2) & 0x30)) - 32);
                    yp[i + 16] = dl2 * (float)(((ql[4 * k + i + 16] & 0xf) | ((qh[4 * k + i + 16] << 4) & 0x30)) - 32);
                    yp[i + 24] = dl2 * (float)(((ql[4 * k + i + 16] >> 4)  | ((qh[4 * k + i + 16] << 2) & 0x30)) - 32);
                    yp[i +  4] = dl1 * (float)(((ql[4 * k + i + 32] & 0xf) | ((qh[4 * k + i +  0] >> 0) & 0x30)) - 32);
                    yp[i + 12] = dl1 * (float)(((ql[4 * k + i + 32] >> 4)  | ((qh[4 * k + i +  0] >> 2) & 0x30)) - 32);
                    yp[i + 20] = dl2 * (float)(((ql[4 * k + i + 48] & 0xf) | ((qh[4 * k + i + 16] >> 0) & 0x30)) - 32);
                    yp[i + 28] = dl2 * (float)(((ql[4 * k + i + 48] >> 4)  | ((qh[4 * k + i + 16] >> 2) & 0x30)) - 32);
                }
                ql += 64;
                qh += 32;
            }
        }
    }
}

/* Q6_0 dequantize: 32 values per block, 6-bit signed [-32..31] + FP16 scale.
 * Ported from llama.cpp ggml-quants.c dequantize_row_q6_0.
 *
 * Each block has 32 values stored as:
 *   qs[j] (j=0..15): low 4 bits of value j (low nibble) and value j+16 (high nibble)
 *   qh[j%8]: 5th+6th bits packed 2 bits per value, 4 values per byte
 *     byte j/4 holds bits for values j, j+1, j+2, j+3 within the 0..7 or 8..15 or 16..23 or 24..31 range
 *
 * Dequant formula: val[j] = (full_6bit[j] - 32) * d
 *   where full_6bit = (low4 | (high2 << 4))
 */
void dequantize_row_q6_0(const void *src, float *dst, int n) {
    const block_q6_0 *blocks = (const block_q6_0 *)src;
    const int qk = 32;
    int nb = n / qk;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint8_t *qs = blocks[i].qs;
        const uint8_t *qh = blocks[i].qh;
        float *y = dst + i * qk;

        for (int j = 0; j < qk / 2; ++j) {
            const uint8_t h = qh[j % (qk / 4)] >> (4 * (j / (qk / 4)));
            const int32_t x0 = ((qs[j] & 0x0F) | ((h << 4) & 0x30)) - 32;
            const int32_t x1 = ((qs[j] >> 4)  | ((h << 2) & 0x30)) - 32;
            y[j]       = x0 * d;
            y[j + qk / 2] = x1 * d;
        }
    }
}

void dequantize_row_q8_0(const void *src, float *dst, int n) {
    const block_q8_0 *blocks = (const block_q8_0 *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        for (int j = 0; j < 32; j++) {
            dst[i * 32 + j] = d * (float)blocks[i].qs[j];
        }
    }
}

void dequantize_row_q4_0(const void *src, float *dst, int n) {
    const block_q4_0 *blocks = (const block_q4_0 *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint8_t *qs = blocks[i].qs;
        float *dp = dst + i * 32;
        /* GGUF Q4_0: qs[j] = {b[j] low nibble, b[j+16] high nibble} */
        for (int j = 0; j < 16; j++) {
            dp[j]      = d * ((float)(qs[j] & 0xF) - 8.0f);
            dp[j + 16] = d * ((float)(qs[j] >> 4) - 8.0f);
        }
    }
}

/* Dequantize IQ4_NL: val = kvalues_iq4nl[nibble] * d (non-linear LUT) */
void dequantize_row_iq4_nl(const void *src, float *dst, int n) {
    const block_iq4_nl *blocks = (const block_iq4_nl *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint8_t *qs = blocks[i].qs;
        float *dp = dst + i * 32;
        /* IQ4_NL: same nibble layout as Q4_0, but LUT-based dequant */
        for (int j = 0; j < 16; j++) {
            dp[j]      = d * (float)kvalues_iq4nl[qs[j] & 0xF];
            dp[j + 16] = d * (float)kvalues_iq4nl[qs[j] >> 4];
        }
    }
}

/* Dequantize MXFP4 (GGUF type 39): val = e8m0_to_fp32_half(e) * kvalues_mxfp4[nibble]
 * Same nibble layout as Q4_0/IQ4_NL (low = j, high = j+16), but the block
 * header is a single E8M0 byte instead of an FP16 delta, and the LUT holds
 * E2M1 FP4 values doubled. */
void dequantize_row_mxfp4(const void *src, float *dst, int n) {
    const block_mxfp4 *blocks = (const block_mxfp4 *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        float d = picolm_e8m0_to_fp32_half(blocks[i].e);
        const uint8_t *qs = blocks[i].qs;
        float *dp = dst + i * 32;
        for (int j = 0; j < 16; j++) {
            dp[j]      = d * (float)kvalues_mxfp4[qs[j] & 0xF];
            dp[j + 16] = d * (float)kvalues_mxfp4[qs[j] >> 4];
        }
    }
}

/* Dequantize IQ4_NL_R4: 4-row interleaved, single row.
 * Same interleaving pattern as Q4_0_4_4 (blocklen=4), but uses non-linear
 * LUT instead of signed nibble extraction. No XOR with 0x88.
 *
 * Interleaving (blocklen=4): for each k=0..3:
 *   qs[k*16 + 0..3]   = row0 nibble-bytes at offset k*4..k*4+3
 *   qs[k*16 + 4..7]   = row1 nibble-bytes at offset k*4..k*4+3
 *   qs[k*16 + 8..11]  = row2 nibble-bytes at offset k*4..k*4+3
 *   qs[k*16 + 12..15] = row3 nibble-bytes at offset k*4..k*4+3
 * Output: 32 values per block, laid out as 4 groups of 8 values each
 * (matching the repack pattern: 0..3, 8..11, 16..19, 24..27, 4..7, 12..15, 20..23, 28..31). */
void dequantize_row_iq4_nl_r4_single(const block_iq4_nl_r4 *x, float *dst, int n, int row) {
    int nb = n / 32;  /* blocks per row */

    for (int ib = 0; ib < nb; ib++) {
        float d = fp16_to_fp32_lookup(x[ib].d[row]);
        float *dp = dst + ib * 32;
        const uint8_t *qs = x[ib].qs;
        for (int i = 0; i < 4; ++i) {
            dp[i+ 0] = d * (float)kvalues_iq4nl[qs[4*row+i+ 0] & 0xf];
            dp[i+ 8] = d * (float)kvalues_iq4nl[qs[4*row+i+ 0] >>  4];
            dp[i+16] = d * (float)kvalues_iq4nl[qs[4*row+i+16] & 0xf];
            dp[i+24] = d * (float)kvalues_iq4nl[qs[4*row+i+16] >>  4];
            dp[i+ 4] = d * (float)kvalues_iq4nl[qs[4*row+i+32] & 0xf];
            dp[i+12] = d * (float)kvalues_iq4nl[qs[4*row+i+32] >>  4];
            dp[i+20] = d * (float)kvalues_iq4nl[qs[4*row+i+48] & 0xf];
            dp[i+28] = d * (float)kvalues_iq4nl[qs[4*row+i+48] >>  4];
        }
    }
}

/* Dequantize IQ4_NL_R4: all 4 rows at once (called by generic dispatcher) */
void dequantize_row_iq4_nl_r4(const void *src, float *dst, int n) {
    dequantize_row_iq4_nl_r4_single((const block_iq4_nl_r4 *)src, dst, n, 0);
}

/* Dequantize IQ4_XS: val = d * scale[subblock] * kvalues_iq4nl[nibble]
 * Each block has 256 values, 8 sub-scales (32 values each).
 * Scale = (scales_l_nib | (scales_h_nib << 4)) - 32 */
void dequantize_row_iq4_xs(const void *src, float *dst, int n) {
    const block_iq4_xs *x = (const block_iq4_xs *)src;
    int nb = n / QK_K;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            int ls = ((x[i].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((x[i].scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                dst[j + 0] = dl * (float)kvalues_iq4nl[qs[j] & 0xf];
                dst[j + 16] = dl * (float)kvalues_iq4nl[qs[j] >> 4];
            }
            dst += 32;
            qs += 16;
        }
    }
}

void dequantize_row_q4_1(const void *src, float *dst, int n) {
    const block_q4_1 *blocks = (const block_q4_1 *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        float m = fp16_to_fp32_lookup(blocks[i].m);
        for (int j = 0; j < 16; j++) {
            uint8_t byte = blocks[i].qs[j];
            dst[i * 32 + j]        = (float)(byte & 0x0F) * d + m;
            dst[i * 32 + j + 16]   = (float)(byte >> 4)   * d + m;
        }
    }
}

/* Dequantize Q5_0: val = ((qs & 0xF) | (qh_bit << 4)) * d */
void dequantize_row_q5_0(const void *src, float *dst, int n) {
    /* Q5_0: signed 5-bit values (-16..15), block = d(FP16) + qh[4] + qs[16] = 22 bytes/32 vals
     * qh layout: bits 0..15 are 5th bits for low nibbles (vals 0..15),
     *            bits 16..31 are 5th bits for high nibbles (vals 16..31).
     * Dequant: val = (5bit_val - 16) * d  (centered around 0) */
    const block_q5_0 *blocks = (const block_q5_0 *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint32_t qh = picolm_qh_load(blocks[i].qh);
        float *dp = dst + i * 32;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = blocks[i].qs[j];
            int x0 = ((byte & 0x0F) | (((qh >> j) & 1) << 4)) - 16;
            int x1 = ((byte >> 4)     | (((qh >> (j + 16)) & 1) << 4)) - 16;
            dp[j]      = (float)x0 * d;
            dp[j + 16] = (float)x1 * d;
        }
    }
}

/* Dequantize Q5_1: val = 5bit_val * d + m (unsigned 5-bit: 0..31)
 * block = d(FP16) + m(FP16) + qh[4] + qs[16] = 24 bytes/32 vals
 * qh layout: bits 0..15 for low nibbles, bits 12..27 for high nibbles. */
void dequantize_row_q5_1(const void *src, float *dst, int n) {
    const block_q5_1 *blocks = (const block_q5_1 *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(blocks[i].d);
        const float m = fp16_to_fp32_lookup(blocks[i].m);
        const uint32_t qh = picolm_qh_load(blocks[i].qh);
        float *dp = dst + i * 32;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = blocks[i].qs[j];
            int x0 = (byte & 0x0F) | (((qh >> j) & 1) << 4);
            int x1 = (byte >> 4)     | (((qh >> (j + 16)) & 1) << 4);
            dp[j]      = (float)x0 * d + m;
            dp[j + 16] = (float)x1 * d + m;
        }
    }
}

/* Dequantize Q1_0: val[j] = (bit[j] ? +d : -d) */
void dequantize_row_q1_0(const void *src, float *dst, int n) {
    const block_q1_0 *blocks = (const block_q1_0 *)src;
    int nb = n / 128;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        float neg_d = -d;
        for (int j = 0; j < 128; j++) {
            int byte_idx = j / 8;
            int bit_off  = j % 8;
            dst[i * 128 + j] = ((blocks[i].qs[byte_idx] >> bit_off) & 1) ? d : neg_d;
        }
    }
}

/* Dequantize Q2_0: val[j] = ((qs[j] & 3) - 1) * d */
void dequantize_row_q2_0(const void *src, float *dst, int n) {
    const block_q2_0 *blocks = (const block_q2_0 *)src;
    int nb = n / 128;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        for (int j = 0; j < 128; j++) {
            int byte_idx = j / 4;
            int bit_off  = (j % 4) * 2;
            int q = (blocks[i].qs[byte_idx] >> bit_off) & 0x03;
            dst[i * 128 + j] = (float)(q - 1) * d;
        }
    }
}

/* Dequantize a single row from Q4_0_4_4 interleaved format to float32.
 * Dequantizes row 0 from a group of 4 interleaved rows.
 * Interleaving: qs[k*16 + r*4 + j] = row_r.qs[k*4 + j] ^ 0x88
 * For row 0: qs[k*16 + j] for k=0..3, j=0..3 */
/* Q4_0_4_4 / Q4_0_4_8 / Q4_0_8_8 ("q4_0_4x4", "q4_0_4x8", "q4_0_8x8")
 *
 * Older generation of weight repacking: N rows of Q4_0 interleaved into one
 * block so a SIMD kernel can process N rows at once. Superseded by the _R4 /
 * _R8 family, but llama-quantize still writes them, so they must decode.
 *
 * The authoritative indexing comes from ik's own GEMV in ggml-aarch64.c:
 *
 *     qs[ k * ncols_interleaved * blocklen + j * blocklen + i ]
 *        low  nibble -> value k * blocklen + i
 *        high nibble -> value k * blocklen + i + qk/2      (qk = 32)
 *
 * with j = row, blocklen = 4 for *_4_4 / *_4_8 and 8 for *_8_8, and
 * k = 0 .. (qk / (2*blocklen) - 1). Nibbles are pre-XOR'd with 0x88 during
 * repacking, which turns Q4_0's biased 0..15 into signed -8..7 in place, so a
 * decode is just a sign-extending shift of each nibble.
 *
 * The previous implementations here were wrong in three independent ways:
 * hardcoded row 0 (so rows 1..N-1 used the wrong scale), extracted nibbles
 * with (int8_t)(byte<<4)>>4 which steps by 16 instead of 1, and laid values
 * out at k*8+j*2 rather than the documented k*blocklen+i. They were never
 * covered by a test, and PicoLM produced <unk> forever on a model using these
 * types while llama-quantize reported success.
 *
 * All three are row-aware: pass `row` in [0, ncols_interleaved). */

/* Shared decoder: row `row` of an interleaved Q4_0 block group.
 * qs_block_stride = ncols*blocklen bytes per k-chunk. */
static void dequant_row_q4_0_interleaved(const void *blocks_, size_t block_bytes,
                                         float *dst, int nb, int row,
                                         int ncols, int blocklen) {
    const int qk = 32;
    const int chunks = qk / (2 * blocklen);
    const uint8_t *base = (const uint8_t *)blocks_;
    for (int ib = 0; ib < nb; ib++) {
        /* Blocks are individual structs of block_bytes: {fp16 d[ncols]; u8 qs[...]}
         * -- d[] and qs[] live INSIDE each block, they are not separate arrays
         * spanning all blocks. Indexing d as [(uint16_t*)base][ib*ncols+row]
         * silently reads qs bytes of the previous block. */
        const uint8_t *blk = base + (size_t)ib * block_bytes;
        const float d = fp16_to_fp32_lookup(((const uint16_t *)blk)[row]);
        const uint8_t *q = blk + (size_t)ncols * sizeof(uint16_t);
        float *dp = dst + (size_t)ib * (size_t)qk;
        for (int k = 0; k < chunks; k++) {
            for (int i = 0; i < blocklen; i++) {
                const uint8_t byte = q[k * ncols * blocklen + row * blocklen + i];
                const int lo = (int8_t)(byte << 4) >> 4;
                const int hi = (int8_t)(byte & 0xF0) >> 4;
                dp[k * blocklen + i]          = d * (float)lo;
                dp[k * blocklen + i + qk / 2] = d * (float)hi;
            }
        }
    }
}

void dequantize_row_q4_0_4_4_single(const block_q4_0x4 *x, float *dst, int n, int row) {
    dequant_row_q4_0_interleaved(x, sizeof(block_q4_0x4), dst, n / 32, row, 4, 4);
}
void dequantize_row_q4_0_4_4(const void *src, float *dst, int n) {
    dequantize_row_q4_0_4_4_single((const block_q4_0x4 *)src, dst, n, 0);
}

void dequantize_row_q4_0_4_8_single(const block_q4_0x4 *x, float *dst, int n, int row) {
    dequant_row_q4_0_interleaved(x, sizeof(block_q4_0x4), dst, n / 32, row, 4, 8);
}
void dequantize_row_q4_0_4_8(const void *src, float *dst, int n) {
    dequantize_row_q4_0_4_8_single((const block_q4_0x4 *)src, dst, n, 0);
}

void dequantize_row_q4_0_8_8_single(const block_q4_0x8 *x, float *dst, int n, int row) {
    dequant_row_q4_0_interleaved(x, sizeof(block_q4_0x8), dst, n / 32, row, 8, 8);
}
void dequantize_row_q4_0_8_8(const void *src, float *dst, int n) {
    dequantize_row_q4_0_8_8_single((const block_q4_0x8 *)src, dst, n, 0);
}

/* Dequantize a single row from Q4I_0_8_8 (pre-dequantized int8) format to float32.
 * Each row is 32 int8 values within a block_q4i_0x8 (8 rows x 32 values).
 * The int8 values are stored in dpbusd lane order within each chunk.
 *
 * For row r within an 8-row group:
 *   Row r belongs to either even group {0,1,4,5} or odd group {2,3,6,7}
 *   Within the group, row r's data is in the appropriate chunk position.
 *
 * The qs layout per block:
 *   chunks 0-3 (offset 0..96):  even rows {0,1,4,5}
 *   chunks 4-7 (offset 128..224): odd rows {2,3,6,7}
 *   Each chunk: 4 rows x 8 values = 32 bytes, dpbusd lane order
 *   Within a chunk: row_ri vals [0..3][4..7] for each of 4 rows
 */
void dequantize_row_q4i_0_8_8(const void *src, float *dst, int n) {
    const block_q4i_0x8 *blocks = (const block_q4i_0x8 *)src;
    int nb = n / 32;
    int row_in_group = 0;  /* dequant row 0 of the group */

    /* Row 0 belongs to even group, position 0 within {0,1,4,5}.
     * Layout: vals 0-3 for all 4 rows first, then vals 4-7.
     * Row 0's vals 0-3 are at offset 0..3, vals 4-7 at offset 16..19. */
    int row_pos = 0;  /* position within group */

    for (int b = 0; b < nb; b++) {
        float d = fp16_to_fp32_lookup(blocks[b].d[row_in_group]);
        for (int k = 0; k < 4; k++) {
            /* Even group chunk k: base offset = k*32 */
            /* vals 0-3 for row_pos: offset = row_pos * 4 */
            /* vals 4-7 for row_pos: offset = (row_pos + 4) * 4 */
            const int8_t *vals_lo = blocks[b].qs + k * 32 + row_pos * 4;
            const int8_t *vals_hi = blocks[b].qs + k * 32 + (row_pos + 4) * 4;
            for (int j = 0; j < 4; j++) {
                dst[b * 32 + k * 8 + j] = d * (float)vals_lo[j];
            }
            for (int j = 0; j < 4; j++) {
                dst[b * 32 + k * 8 + 4 + j] = d * (float)vals_hi[j];
            }
        }
    }
}

void dequantize_row_f16(const void *src, float *dst, int n) {
    const uint16_t *fp16 = (const uint16_t *)src;
#ifdef PICOLM_NEON
    int i;
    for (i = 0; i + 3 < n; i += 4) {
        float16x4_t hf = vld1_f16((const float16_t *)fp16 + i);
        float32x4_t xf = vcvt_f32_f16(hf);
        vst1q_f32(dst + i, xf);
    }
#ifdef PICOLM_NEON_AARCH64
    __fp16 tmp;
    for (; i < n; i++) {
        memcpy(&tmp, &fp16[i], 2);
        dst[i] = (float)tmp;
    }
#else
    for (; i < n; i++) {
        dst[i] = fp16_to_fp32_lookup(fp16[i]);
    }
#endif
#elif defined(__AVX2__) && defined(__F16C__)
    {
        int i;
        for (i = 0; i + 7 < n; i += 8) {
            __m128i h = _mm_loadu_si128((const __m128i *)(fp16 + i));
            __m256 f = _mm256_cvtph_ps(h);
            _mm256_storeu_ps(dst + i, f);
        }
        for (; i < n; i++) {
            dst[i] = fp16_to_fp32_lookup(fp16[i]);
        }
    }
#elif defined(__AVX__) && defined(__F16C__)
    {
        int i;
        for (i = 0; i + 3 < n; i += 4) {
            __m128i h = _mm_loadu_si128((const __m128i *)(fp16 + i));
            __m128 f = _mm_cvtph_ps(h);
            _mm_storeu_ps(dst + i, f);
        }
        for (; i < n; i++) {
            dst[i] = fp16_to_fp32_lookup(fp16[i]);
        }
    }
#else
    for (int i = 0; i < n; i++) {
        dst[i] = fp16_to_fp32_lookup(fp16[i]);
    }
#endif
}

void dequantize_row_f32(const void *src, float *dst, int n) {
    /* F32 tensors are byte-swapped at load time (model_gguf.c) for big-endian.
     * No per-row swap needed. */
    memcpy(dst, src, (size_t)n * sizeof(float));
}

/* Q5_K dequantize: 256 elements per block, 5-bit quants with per-subblock scale+min */
void dequantize_row_q5_K(const void *src, float *dst, int n) {
    const block_q5_K *x = (const block_q5_K *)src;
    const int nb = n / 256;
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32(x[i].d);
        const float dm = fp16_to_fp32(x[i].dm);
        const uint8_t *ql = x[i].qs;
        const uint8_t *qh = x[i].qh;
        uint8_t sc, m;
        uint8_t u1 = 1, u2 = 2;
        for (int j = 0; j < 256; j += 64) {
            get_scale_min_k4(j/32 + 0, x[i].scales, &sc, &m);
            const float d1 = d * sc, m1 = dm * m;
            get_scale_min_k4(j/32 + 1, x[i].scales, &sc, &m);
            const float d2 = d * sc, m2 = dm * m;
            for (int l = 0; l < 32; ++l) *dst++ = d1 * (float)((ql[l] & 0xF) + (qh[l] & u1 ? 16 : 0)) - m1;
            for (int l = 0; l < 32; ++l) *dst++ = d2 * (float)((ql[l] >> 4) + (qh[l] & u2 ? 16 : 0)) - m2;
            ql += 32; u1 <<= 2; u2 <<= 2;
        }
    }
}

void dequantize_row(const void *src, float *dst, int n, gguf_type_t type) {
    switch (type) {
        case GGUF_TYPE_F32:   dequantize_row_f32(src, dst, n);  break;
        case GGUF_TYPE_F16:   dequantize_row_f16(src, dst, n);  break;
        case GGUF_TYPE_BF16:  dequantize_row_bf16(src, dst, n); break;
        case GGUF_TYPE_Q4_0:  dequantize_row_q4_0(src, dst, n); break;
        case GGUF_TYPE_Q4_1:  dequantize_row_q4_1(src, dst, n); break;
        case GGUF_TYPE_Q5_0:  dequantize_row_q5_0(src, dst, n); break;
        case GGUF_TYPE_Q5_1:  dequantize_row_q5_1(src, dst, n); break;
        case GGUF_TYPE_Q8_0:  dequantize_row_q8_0(src, dst, n); break;
        case GGUF_TYPE_Q2_K:  dequantize_row_q2_K(src, dst, n); break;
        case GGUF_TYPE_Q3_K:  dequantize_row_q3_K(src, dst, n); break;
        case GGUF_TYPE_Q4_K:  dequantize_row_q4_K(src, dst, n); break;
        case GGUF_TYPE_Q5_K:  dequantize_row_q5_K(src, dst, n); break;
        case GGUF_TYPE_Q6_K:  dequantize_row_q6_K(src, dst, n); break;
        case GGUF_TYPE_Q4_0_4_4: dequantize_row_q4_0_4_4(src, dst, n); break;
        case GGUF_TYPE_Q4_0_4_8: dequantize_row_q4_0_4_8(src, dst, n); break;
        case GGUF_TYPE_Q4_0_8_8: dequantize_row_q4_0_8_8(src, dst, n); break;
        case GGUF_TYPE_Q4I_0_8_8: dequantize_row_q4i_0_8_8(src, dst, n); break;
        case GGUF_TYPE_Q1_0:     dequantize_row_q1_0(src, dst, n); break;
        case GGUF_TYPE_Q2_0:     dequantize_row_q2_0(src, dst, n); break;
        case GGUF_TYPE_Q6_0:     dequantize_row_q6_0(src, dst, n); break;
        case GGUF_TYPE_IQ4_NL:   dequantize_row_iq4_nl(src, dst, n); break;
        case GGUF_TYPE_MXFP4:    dequantize_row_mxfp4(src, dst, n); break;
        case GGUF_TYPE_IQ4_NL_R4: dequantize_row_iq4_nl_r4(src, dst, n); break;
        case GGUF_TYPE_IQ4_XS:   dequantize_row_iq4_xs(src, dst, n); break;
case GGUF_TYPE_Q4_0_R8:  dequantize_row_q4_0_r8(src, dst, n); break;
        case GGUF_TYPE_Q8_0_R8:  dequantize_row_q8_0_r8(src, dst, n); break;
        case GGUF_TYPE_Q8_K_R8:  dequantize_row_q8_k_r8(src, dst, n); break;
        case GGUF_TYPE_IQ2_K:    dequantize_row_iq2_k(src, dst, n); break;
        case GGUF_TYPE_IQ3_K:    dequantize_row_iq3_k(src, dst, n); break;
        case GGUF_TYPE_IQ2_K_R4: dequantize_row_iq2_k_r4(src, dst, n); break;
        case GGUF_TYPE_IQ3_K_R4: dequantize_row_iq3_k_r4(src, dst, n); break;
        case GGUF_TYPE_IQ4_K:    dequantize_row_iq4_k(src, dst, n); break;
        case GGUF_TYPE_IQ4_K_R4: dequantize_row_iq4_k_r4(src, dst, n); break;
        case GGUF_TYPE_IQ5_K:    dequantize_row_iq5_k(src, dst, n); break;
        case GGUF_TYPE_IQ5_K_R4: dequantize_row_iq5_k_r4(src, dst, n); break;
        case GGUF_TYPE_IQ6_K:    dequantize_row_iq6_k(src, dst, n); break;
        case GGUF_TYPE_Q6_K_R4:  dequantize_row_q6_K_R4(src, dst, n); break;
        case GGUF_TYPE_Q4_K_R4:  dequantize_row_q4_k_r4(src, dst, n); break;
        case GGUF_TYPE_Q5_K_R4:  dequantize_row_q5_k_r4(src, dst, n); break;
        case GGUF_TYPE_Q2_K_R4:  dequantize_row_q2_k_r4(src, dst, n); break;
        case GGUF_TYPE_IQ3_XXS:  dequantize_row_iq3_xxs(src, dst, n); break;
        case GGUF_TYPE_IQ2_XXS:  dequantize_row_iq2_xxs(src, dst, n); break;
        case GGUF_TYPE_IQ2_XS:   dequantize_row_iq2_xs(src, dst, n); break;
        case GGUF_TYPE_IQ1_S:    dequantize_row_iq1_s(src, dst, n); break;
        case GGUF_TYPE_IQ3_S:    dequantize_row_iq3_s(src, dst, n); break;
        case GGUF_TYPE_IQ2_S:    dequantize_row_iq2_s(src, dst, n); break;
        case GGUF_TYPE_IQ1_M:    dequantize_row_iq1_m(src, dst, n); break;
        /* R4/R8 group dequant: emits all rows (4 or 8) stacked. */
        case GGUF_TYPE_IQ3_XXS_R4: dequantize_row_iq3_xxs_r4(src, dst, n); break;
        case GGUF_TYPE_IQ4_XS_R8:  dequantize_row_iq4_xs_r8(src, dst, n); break;
        default:
            fprintf(stderr, "dequantize_row: unsupported type %d\n", type);
            exit(1);
    }
}

/* dequantize_row with tensor base pointer, so R4/R8 interleaved types can
 * resolve the row-within-group. For non-interleaved types, delegates to
 * dequantize_row() (identical behavior). */
void dequantize_row_ex(const void *base, const void *src, float *dst, int n, gguf_type_t type) {
    int rpb = gguf_type_rows_per_block(type);
    if (rpb <= 1) { dequantize_row(src, dst, n, type); return; }
    size_t row_sz = gguf_type_row_size(type, n);
    int row = (int)(((const uint8_t *)src - (const uint8_t *)base) / (size_t)row_sz);
    int rin = row % rpb;
    const void *blk = gguf_type_row_ptr(base, type, row_sz, row);
    switch (type) {
    case GGUF_TYPE_IQ3_XXS_R4:
        dequantize_row_iq3_xxs_r4_single((const block_iq3_xxs_r4 *)blk, dst, n, rin); break;
    case GGUF_TYPE_IQ4_XS_R8:
        dequantize_row_iq4_xs_r8_single((const block_iq4_xs_r8 *)blk, dst, n, rin); break;
    default:
        /* Other R4/R8 types: fall back to the full-group dequant (works if dst
         * is large enough for all rows; for single-row callers this is a bug
         * waiting to happen, but at least we don't silently produce wrong data
         * for types that have no _single variant yet). */
        dequantize_row(src, dst, n, type); break;
    }
}

/* ---- Type info ---- */

int gguf_type_block_size(gguf_type_t type) {
    switch (type) {
        case GGUF_TYPE_F32:   return 1;
        case GGUF_TYPE_F16:   return 1;
        case GGUF_TYPE_Q4_0:  return 32;
        case GGUF_TYPE_Q4_1:  return 32;
        case GGUF_TYPE_IQ4_NL: return 32;
        case GGUF_TYPE_MXFP4:  return 32;
        case GGUF_TYPE_IQ4_NL_R4: return 32;  /* same as IQ4_NL: 32 values per row per block */
        case GGUF_TYPE_IQ4_XS: return QK_K;    /* 256 values per block */
        case GGUF_TYPE_IQ2_K:    return 256;  /* QK_K values per row */
        case GGUF_TYPE_IQ3_K:    return 256;  /* QK_K values per row */
        case GGUF_TYPE_IQ2_K_R4: return 256;  /* QK_K values per row */
        case GGUF_TYPE_IQ3_K_R4: return 256;  /* QK_K values per row */
        case GGUF_TYPE_IQ4_K:    return 256;  /* QK_K values per row */
        case GGUF_TYPE_IQ4_K_R4: return 256;  /* QK_K values per row */
        case GGUF_TYPE_IQ5_K:    return 256;  /* QK_K values per row */
        case GGUF_TYPE_IQ5_K_R4: return 256;  /* QK_K values per row */
        case GGUF_TYPE_IQ6_K:    return 256;  /* QK_K values per row */
        case GGUF_TYPE_Q5_0:  return 32;
        case GGUF_TYPE_Q5_1:  return 32;
        case GGUF_TYPE_Q8_0:  return 32;
        case GGUF_TYPE_Q8_1:  return 32;
        case GGUF_TYPE_Q2_K:  return 256;
        case GGUF_TYPE_Q3_K:  return 256;
        case GGUF_TYPE_Q4_K:  return 256;
        case GGUF_TYPE_Q5_K:  return 256;
        case GGUF_TYPE_Q6_K:  return 256;
        case PICOLM_ACT_Q8_K:  return 256;
        case GGUF_TYPE_Q4_0_4_4: return 32;  /* each block covers 32 values per row */
        case GGUF_TYPE_Q4_0_4_8: return 32;
        case GGUF_TYPE_Q4_0_8_8: return 32;
        case GGUF_TYPE_Q4I_0_8_8: return 32;  /* same as Q4_0_8_8: 32 values per row per block */
        case GGUF_TYPE_BF16:     return 1;  /* BF16: 1 element per block, 2 bytes each */
        case GGUF_TYPE_IQ1_M:    return 256;
        case GGUF_TYPE_Q1_0:     return 128;
        case GGUF_TYPE_Q2_0:     return 128;
        case GGUF_TYPE_Q6_0:     return 32;
        case GGUF_TYPE_Q4_0_R8:  return 32;  /* same as Q4_0_8_8: 32 values per row */
        case GGUF_TYPE_Q8_0_R8:  return 32;  /* 32 values per row */
        case GGUF_TYPE_Q8_K_R8:  return 256; /* same as Q8_K: 256 values per row */
        case GGUF_TYPE_Q6_K_R4:  return 256; /* same as Q6_K: 256 values per row */
        case GGUF_TYPE_Q4_K_R4:  return 256; /* same as Q4_K: 256 values per row */
        case GGUF_TYPE_Q5_K_R4:  return 256;
        case GGUF_TYPE_IQ3_XXS_R4: return 256;
        case GGUF_TYPE_IQ4_XS_R8:  return 256;
        case GGUF_TYPE_Q2_K_R4:  return 256; /* same as Q2_K: 256 values per row */
        case GGUF_TYPE_IQ3_XXS:  return 256; /* QK_K values per block */
        case GGUF_TYPE_IQ2_XXS:  return 256;
        case GGUF_TYPE_IQ2_XS:   return 256;
        case GGUF_TYPE_IQ1_S:    return 256;
        case GGUF_TYPE_IQ3_S:    return 256;
        case GGUF_TYPE_IQ2_S:    return 256;
        default: return 0;
    }
}

int gguf_type_quant_size(gguf_type_t type) {
    switch (type) {
        case GGUF_TYPE_F32:   return 4;
        case GGUF_TYPE_F16:   return 2;
        case GGUF_TYPE_Q4_0:  return 18;
        case GGUF_TYPE_Q4_1:  return 20;
        case GGUF_TYPE_IQ4_NL: return 18;  /* same layout as Q4_0 */
        case GGUF_TYPE_MXFP4:  return (int)sizeof(block_mxfp4);  /* 17: E8M0 byte + 16 nibble bytes */
        case GGUF_TYPE_IQ4_NL_R4: return (int)sizeof(block_iq4_nl_r4);  /* 72: 4 rows interleaved */
        case GGUF_TYPE_IQ4_XS: return (int)sizeof(block_iq4_xs);  /* 136: single row */
        case GGUF_TYPE_IQ2_K:    return (int)sizeof(block_iq2_k);  /* 76: single row */
        case GGUF_TYPE_IQ3_K:    return (int)sizeof(block_iq3_k);  /* 110: single row */
        case GGUF_TYPE_IQ2_K_R4: return (int)sizeof(block_iq2_k_r4);  /* 304: 4 rows interleaved */
        case GGUF_TYPE_IQ3_K_R4: return (int)sizeof(block_iq3_k_r4);  /* 440: 4 rows interleaved */
        case GGUF_TYPE_IQ4_K:    return (int)sizeof(block_iq4_k);     /* 144: single row */
        case GGUF_TYPE_IQ4_K_R4: return (int)sizeof(block_iq4_k_r4);  /* 576: 4 rows interleaved */
        case GGUF_TYPE_IQ5_K:    return (int)sizeof(block_iq5_k);     /* 176: single row */
        case GGUF_TYPE_IQ5_K_R4: return (int)sizeof(block_iq5_k_r4);  /* 704: 4 rows interleaved */
        case GGUF_TYPE_IQ6_K:    return (int)sizeof(block_iq6_k);     /* 212: single row */
        case GGUF_TYPE_Q5_0:  return 22;
        case GGUF_TYPE_Q5_1:  return 24;
        case GGUF_TYPE_Q8_0:  return 34;
        case GGUF_TYPE_Q8_1:  return 40;
        case GGUF_TYPE_Q2_K:  return 84;
        case GGUF_TYPE_Q3_K:  return 110;
        case GGUF_TYPE_Q4_K:  return 144;
        case GGUF_TYPE_Q5_K:  return 176;
        case GGUF_TYPE_Q6_K:  return 210;
        case PICOLM_ACT_Q8_K:  return (int)sizeof(block_q8_K);
        case GGUF_TYPE_Q4_0_4_4: return (int)sizeof(block_q4_0);  /* 18: GGUF stores same layout as Q4_0 */
        case GGUF_TYPE_Q4_0_4_8: return (int)sizeof(block_q4_0);  /* 18: same per-row stride as Q4_0 */
        case GGUF_TYPE_Q4_0_8_8: return (int)sizeof(block_q4_0);  /* 18: GGUF stores same layout as Q4_0 */
        case GGUF_TYPE_Q4I_0_8_8: return (int)(sizeof(block_q4i_0x8) / 8);  /* 34: bytes per row per block (272/8) */
        case GGUF_TYPE_BF16:     return 2;  /* BF16: 2 bytes per element */
        case GGUF_TYPE_IQ1_M:    return (int)sizeof(block_iq1_m);    /* 56 */
        case GGUF_TYPE_Q1_0:     return 18;
        case GGUF_TYPE_Q2_0:     return 34;
        case GGUF_TYPE_Q6_0:     return 26;
        case GGUF_TYPE_Q4_0_R8:  return (int)sizeof(block_q4_0);  /* 18: per-row block size */
        case GGUF_TYPE_Q8_0_R8:  return (int)sizeof(block_q8_0);   /* 34: same per-row stride as Q8_0 */
        case GGUF_TYPE_Q8_K_R8:  return (int)(sizeof(block_q8_k_r8) / 8); /* 258: per-row block size */
        case GGUF_TYPE_Q6_K_R4:  return (int)sizeof(block_q6_K);  /* 210: per-row block size (840/4) */
        case GGUF_TYPE_Q4_K_R4:  return (int)sizeof(block_q4_k_r4);  /* 576: 4 rows interleaved */
        case GGUF_TYPE_Q5_K_R4:  return (int)sizeof(block_q5_k_r4);  /* 704: 4 rows interleaved */
        case GGUF_TYPE_IQ3_XXS_R4: return (int)sizeof(block_iq3_xxs_r4); /* 392: 4 rows */
        case GGUF_TYPE_IQ4_XS_R8:  return (int)sizeof(block_iq4_xs_r8);  /* 1088: 8 rows */
        case GGUF_TYPE_Q2_K_R4:  return (int)sizeof(block_q2_k_r4);  /* 336: 4 rows interleaved */
        case GGUF_TYPE_IQ3_XXS:  return (int)sizeof(block_iq3_xxs);  /* 98: single row */
        case GGUF_TYPE_IQ2_XXS:  return (int)sizeof(block_iq2_xxs);  /* 66 */
        case GGUF_TYPE_IQ2_XS:   return (int)sizeof(block_iq2_xs);   /* 74 */
        case GGUF_TYPE_IQ1_S:    return (int)sizeof(block_iq1_s);    /* 50 */
        case GGUF_TYPE_IQ3_S:    return (int)sizeof(block_iq3_s);    /* 110 */
        case GGUF_TYPE_IQ2_S:    return (int)sizeof(block_iq2_s);    /* 82 */
        default: return 0;
    }
}

size_t gguf_type_row_size(gguf_type_t type, int n) {
    int bs = gguf_type_block_size(type);
    int qs = gguf_type_quant_size(type);
    if (bs == 0 || qs == 0) return 0;
    /* IQ2_K_R4: 4 rows per block. Each block = 304 bytes, covers 4 rows x 256 values.
     * Row stride = block_size * (n / QK_K) / 4 = 304 * (n/256) / 4.
     * This is the number of bytes from row i to row i+1. */
    if (type == GGUF_TYPE_IQ2_K_R4) {
        return (size_t)sizeof(block_iq2_k_r4) * (size_t)(n / QK_K) / 4;
    }
    /* IQ3_K_R4: 4 rows per block. Each block = 440 bytes, covers 4 rows x 256 values. */
    if (type == GGUF_TYPE_IQ3_K_R4) {
        return (size_t)sizeof(block_iq3_k_r4) * (size_t)(n / QK_K) / 4;
    }
    /* IQ4_K_R4: 4 rows per block. Each block = 568 bytes, covers 4 rows x 256 values. */
    if (type == GGUF_TYPE_IQ4_K_R4) {
        return (size_t)sizeof(block_iq4_k_r4) * (size_t)(n / QK_K) / 4;
    }
    /* IQ5_K_R4: 4 rows per block. Each block = 704 bytes, covers 4 rows x 256 values. */
    if (type == GGUF_TYPE_IQ5_K_R4) {
        return (size_t)sizeof(block_iq5_k_r4) * (size_t)(n / QK_K) / 4;
    }
    /* Q4_K_R4: 4 rows per block. Each block = 576 bytes, covers 4 rows x 256 values. */
    if (type == GGUF_TYPE_Q4_K_R4) {
        return (size_t)sizeof(block_q4_k_r4) * (size_t)(n / QK_K) / 4;
    }
    /* Q5_K_R4: 4 rows per block. Each block = 704 bytes, covers 4 rows x 256 values. */
    if (type == GGUF_TYPE_Q5_K_R4) {
        return (size_t)sizeof(block_q5_k_r4) * (size_t)(n / QK_K) / 4;
    }
    /* Q2_K_R4: 4 rows per block. Each block = 336 bytes, covers 4 rows x 256 values. */
    if (type == GGUF_TYPE_Q2_K_R4) {
        return (size_t)sizeof(block_q2_k_r4) * (size_t)(n / QK_K) / 4;
    }
    /* IQ4_NL_R4: 4 rows per block. Each block = 72 bytes, covers 4 rows x 32 values. */
    if (type == GGUF_TYPE_IQ4_NL_R4) {
        return (size_t)sizeof(block_iq4_nl_r4) * (size_t)(n / 32) / 4;
    }
    /* IQ3_XXS_R4: 4 rows per block. Each block = 392 bytes, covers 4 rows x 256 values. */
    if (type == GGUF_TYPE_IQ3_XXS_R4) {
        return (size_t)sizeof(block_iq3_xxs_r4) * (size_t)(n / QK_K) / 4;
    }
    /* IQ4_XS_R8: 8 rows per block. Each block = 1088 bytes, covers 8 rows x 256 values. */
    if (type == GGUF_TYPE_IQ4_XS_R8) {
        return (size_t)sizeof(block_iq4_xs_r8) * (size_t)(n / QK_K) / 8;
    }
    /* GGUF stores tensors as flat block arrays. Each row contains
     * ceil(n / bs) blocks, so the row stride in bytes is:
     *   qs * ceil(n / bs) = qs * ((n + bs - 1) / bs)
     * The vec_dot functions only process n/bs complete blocks per row,
     * so the partial block's data is present but unused. */
    return (size_t)qs * (((size_t)n + (size_t)bs - 1) / (size_t)bs);
}

/* ================================================================
 * Fused dequant + dot-product: compute dot(dequant(row), x) without
 * materializing the full dequantized row.
 *
 * Three tiers per format:
 *   1. NEON (ARM Pi 3/4/5)
 *   2. SSE2 (x86 development)
 *   3. Scalar fallback
 * ================================================================ */

/* ---- vec_dot_f32_f32 ---- */

/* acc[i] += a * v[i]. The attention context accumulation: a tight axpy over the
 * head dimension, called once per (head, visible key). Deliberately a separate
 * function rather than an inline loop so every build tier vectorises it. */
void vec_axpy_f32(float *acc, const float *v, float a, int n)
{
#if defined(PICOLM_AVX512)
    const __m512 av = _mm512_set1_ps(a);
    int i = 0;
    for (; i + 15 < n; i += 16)
        _mm512_storeu_ps(acc + i,
            _mm512_fmadd_ps(av, _mm512_loadu_ps(v + i), _mm512_loadu_ps(acc + i)));
    for (; i < n; i++) acc[i] += a * v[i];
#elif defined(PICOLM_AVX)
    const __m256 av = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(acc + i,
            _mm256_fmadd_ps(av, _mm256_loadu_ps(v + i), _mm256_loadu_ps(acc + i)));
    for (; i < n; i++) acc[i] += a * v[i];
#elif defined(PICOLM_NEON)
    const float32x4_t av = vdupq_n_f32(a);
    int i = 0;
    for (; i + 3 < n; i += 4)
        vst1q_f32(acc + i, vmlaq_f32(vld1q_f32(acc + i), av, vld1q_f32(v + i)));
    for (; i < n; i++) acc[i] += a * v[i];
#else
    for (int i = 0; i < n; i++) acc[i] += a * v[i];
#endif
}

/* out[i] = a * v[i]. The "first term" half of hc_pre/hc_post (out = a*post[x]
 * followed by axpy of the residual streams), so it gets the same tiers. */
void vec_scale_copy_f32(float *out, const float *v, float a, int n)
{
#if defined(PICOLM_AVX512)
    const __m512 av = _mm512_set1_ps(a);
    int i = 0;
    for (; i + 15 < n; i += 16)
        _mm512_storeu_ps(out + i, _mm512_mul_ps(av, _mm512_loadu_ps(v + i)));
    for (; i < n; i++) out[i] = a * v[i];
#elif defined(PICOLM_AVX)
    const __m256 av = _mm256_set1_ps(a);
    int i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(out + i, _mm256_mul_ps(av, _mm256_loadu_ps(v + i)));
    for (; i < n; i++) out[i] = a * v[i];
#elif defined(PICOLM_NEON)
    const float32x4_t av = vdupq_n_f32(a);
    int i = 0;
    for (; i + 3 < n; i += 4) vst1q_f32(out + i, vmulq_f32(av, vld1q_f32(v + i)));
    for (; i < n; i++) out[i] = a * v[i];
#else
    for (int i = 0; i < n; i++) out[i] = a * v[i];
#endif
}

/* v[i] *= s */
void vec_scale_f32(float *v, float s, int n)
{
#if defined(PICOLM_AVX512)
    const __m512 sv = _mm512_set1_ps(s);
    int i = 0;
    for (; i + 15 < n; i += 16)
        _mm512_storeu_ps(v + i, _mm512_mul_ps(_mm512_loadu_ps(v + i), sv));
    for (; i < n; i++) v[i] *= s;
#elif defined(PICOLM_AVX)
    const __m256 sv = _mm256_set1_ps(s);
    int i = 0;
    for (; i + 7 < n; i += 8)
        _mm256_storeu_ps(v + i, _mm256_mul_ps(_mm256_loadu_ps(v + i), sv));
    for (; i < n; i++) v[i] *= s;
#elif defined(PICOLM_NEON)
    const float32x4_t sv = vdupq_n_f32(s);
    int i = 0;
    for (; i + 3 < n; i += 4) vst1q_f32(v + i, vmulq_f32(vld1q_f32(v + i), sv));
    for (; i < n; i++) v[i] *= s;
#else
    for (int i = 0; i < n; i++) v[i] *= s;
#endif
}

float vec_dot_f32_f32(const void *src, const float *x, int n) {
    const float *w = (const float *)src;

#ifdef PICOLM_NEON
    float32x4_t acc0 = vdupq_n_f32(0);
    float32x4_t acc1 = vdupq_n_f32(0);
    int i = 0;
    for (; i + 7 < n; i += 8) {
        acc0 = vmlaq_f32(acc0, vld1q_f32(w + i),     vld1q_f32(x + i));
        acc1 = vmlaq_f32(acc1, vld1q_f32(w + i + 4), vld1q_f32(x + i + 4));
    }
    float sum = vaddvq_f32_compat(vaddq_f32(acc0, acc1));
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;

#elif defined(PICOLM_AVX512)
    __m512 acc = _mm512_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        acc = _mm512_fmadd_ps(_mm512_loadu_ps(w + i), _mm512_loadu_ps(x + i), acc);
    }
    float sum = _mm512_reduce_add_ps(acc);
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;

#elif defined(PICOLM_AVX)
    __m256 acc0 = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();
    int i = 0;
    for (; i + 15 < n; i += 16) {
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(w + i),     _mm256_loadu_ps(x + i)));
        acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_loadu_ps(w + i + 8), _mm256_loadu_ps(x + i + 8)));
    }
    /* pick up a trailing group of 8 (common: hidden sizes are multiples of 8 not 16) */
    for (; i + 7 < n; i += 8)
        acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(_mm256_loadu_ps(w + i), _mm256_loadu_ps(x + i)));
    float sum = hsum_avx(_mm256_add_ps(acc0, acc1));
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;

#elif defined(PICOLM_SSE2)
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    int i = 0;
    for (; i + 7 < n; i += 8) {
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_loadu_ps(w + i),     _mm_loadu_ps(x + i)));
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_loadu_ps(w + i + 4), _mm_loadu_ps(x + i + 4)));
    }
    float sum = hsum_sse(_mm_add_ps(acc0, acc1));
    for (; i < n; i++) sum += w[i] * x[i];
    return sum;

#else
    float sum = 0.0f;
    for (int i = 0; i < n; i++) {
        sum += w[i] * x[i];
    }
    return sum;
#endif
}

/* ---- vec_dot_q4_K_f32 ---- */

float vec_dot_q4_K_f32(const void *src, const float *x, int n) {
    const block_q4_K *blocks = (const block_q4_K *)src;
    int nb = n / 256;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const block_q4_K *b = &blocks[i];
        float d    = fp16_to_fp32_lookup(b->d);
        float dmin = fp16_to_fp32_lookup(b->dmin);
        const uint8_t *q = b->qs;
        const float *xp = x + i * 256;

        int is = 0;
        for (int j = 0; j < 4; j++) {
            uint8_t sc, mn;
            get_scale_min_k4(is, b->scales, &sc, &mn);
            float d1 = d * (float)sc;
            float m1 = dmin * (float)mn;
            get_scale_min_k4(is + 1, b->scales, &sc, &mn);
            float d2 = d * (float)sc;
            float m2 = dmin * (float)mn;

#ifdef PICOLM_NEON
            float32x4_t sum_qx1_v = vdupq_n_f32(0);
            float32x4_t sum_x1_v  = vdupq_n_f32(0);
            float32x4_t sum_qx2_v = vdupq_n_f32(0);
            float32x4_t sum_x2_v  = vdupq_n_f32(0);

            for (int l = 0; l < 32; l += 8) {
                /* Load 8 quantized bytes, extract nibbles */
                uint8x8_t qbytes = vld1_u8(q + l);
                uint8x8_t q_lo_8 = vand_u8(qbytes, vdup_n_u8(0xF));
                uint8x8_t q_hi_8 = vshr_n_u8(qbytes, 4);

                /* Widen to 16-bit */
                uint16x8_t q_lo_16 = vmovl_u8(q_lo_8);
                uint16x8_t q_hi_16 = vmovl_u8(q_hi_8);

                /* First 4 elements */
                float32x4_t qf0 = vcvtq_f32_u32(vmovl_u16(vget_low_u16(q_lo_16)));
                float32x4_t xv0 = vld1q_f32(xp + l);
                sum_qx1_v = vmlaq_f32(sum_qx1_v, qf0, xv0);
                sum_x1_v  = vaddq_f32(sum_x1_v, xv0);

                float32x4_t qf0h = vcvtq_f32_u32(vmovl_u16(vget_low_u16(q_hi_16)));
                float32x4_t xv0h = vld1q_f32(xp + l + 32);
                sum_qx2_v = vmlaq_f32(sum_qx2_v, qf0h, xv0h);
                sum_x2_v  = vaddq_f32(sum_x2_v, xv0h);

                /* Next 4 elements */
                float32x4_t qf1 = vcvtq_f32_u32(vmovl_u16(vget_high_u16(q_lo_16)));
                float32x4_t xv1 = vld1q_f32(xp + l + 4);
                sum_qx1_v = vmlaq_f32(sum_qx1_v, qf1, xv1);
                sum_x1_v  = vaddq_f32(sum_x1_v, xv1);

                float32x4_t qf1h = vcvtq_f32_u32(vmovl_u16(vget_high_u16(q_hi_16)));
                float32x4_t xv1h = vld1q_f32(xp + l + 32 + 4);
                sum_qx2_v = vmlaq_f32(sum_qx2_v, qf1h, xv1h);
                sum_x2_v  = vaddq_f32(sum_x2_v, xv1h);
            }

            float sum_qx1 = vaddvq_f32_compat(sum_qx1_v);
            float sum_x1  = vaddvq_f32_compat(sum_x1_v);
            float sum_qx2 = vaddvq_f32_compat(sum_qx2_v);
            float sum_x2  = vaddvq_f32_compat(sum_x2_v);
#elif defined(PICOLM_AVX2)
            /* AVX2: 256-bit integer ops allow zero-extending 8 uint8 nibbles
             * to 8 int32 in one _mm256_cvtepu8_epi32 instruction, then a
             * single _mm256_cvtepi32_ps — no multi-step unpack chain needed. */
            __m256 sum_qx1_v = _mm256_setzero_ps();
            __m256 sum_x1_v  = _mm256_setzero_ps();
            __m256 sum_qx2_v = _mm256_setzero_ps();
            __m256 sum_x2_v  = _mm256_setzero_ps();
            const __m128i mask4 = _mm_set1_epi8(0x0F);

            for (int l = 0; l < 32; l += 8) {
                __m128i qb  = _mm_loadl_epi64((const __m128i *)(q + l));
                __m128i lo8 = _mm_and_si128(qb, mask4);
                __m128i hi8 = _mm_and_si128(_mm_srli_epi16(qb, 4), mask4);

                /* AVX2: zero-extend 8 uint8 → 8 int32 → 8 float in 2 ops */
                __m256 qf_lo = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(lo8));
                __m256 qf_hi = _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(hi8));

                __m256 xv_lo = _mm256_loadu_ps(xp + l);
                __m256 xv_hi = _mm256_loadu_ps(xp + l + 32);

                sum_qx1_v = _mm256_add_ps(sum_qx1_v, _mm256_mul_ps(qf_lo, xv_lo));
                sum_x1_v  = _mm256_add_ps(sum_x1_v,  xv_lo);
                sum_qx2_v = _mm256_add_ps(sum_qx2_v, _mm256_mul_ps(qf_hi, xv_hi));
                sum_x2_v  = _mm256_add_ps(sum_x2_v,  xv_hi);
            }
            float sum_qx1 = hsum_avx(sum_qx1_v);
            float sum_x1  = hsum_avx(sum_x1_v);
            float sum_qx2 = hsum_avx(sum_qx2_v);
            float sum_x2  = hsum_avx(sum_x2_v);
#elif defined(PICOLM_AVX)
            /* AVX: 128-bit nibble extraction (no AVX2 int needed), 256-bit float accumulators */
            __m256 sum_qx1_v = _mm256_setzero_ps();
            __m256 sum_x1_v  = _mm256_setzero_ps();
            __m256 sum_qx2_v = _mm256_setzero_ps();
            __m256 sum_x2_v  = _mm256_setzero_ps();
            const __m128i mask4  = _mm_set1_epi8(0x0F);
            const __m128i zero_i = _mm_setzero_si128();

            for (int l = 0; l < 32; l += 8) {
                __m128i qb  = _mm_loadl_epi64((const __m128i *)(q + l));
                __m128i lo8 = _mm_and_si128(qb, mask4);
                __m128i hi8 = _mm_and_si128(_mm_srli_epi16(qb, 4), mask4);

                __m128i lo16 = _mm_unpacklo_epi8(lo8, zero_i);
                __m128i hi16 = _mm_unpacklo_epi8(hi8, zero_i);

                /* Combine two __m128 → one __m256 of 8 floats */
                __m256 qf_lo = _mm256_set_m128(
                    _mm_cvtepi32_ps(_mm_unpackhi_epi16(lo16, zero_i)),
                    _mm_cvtepi32_ps(_mm_unpacklo_epi16(lo16, zero_i)));
                __m256 qf_hi = _mm256_set_m128(
                    _mm_cvtepi32_ps(_mm_unpackhi_epi16(hi16, zero_i)),
                    _mm_cvtepi32_ps(_mm_unpacklo_epi16(hi16, zero_i)));

                __m256 xv_lo = _mm256_loadu_ps(xp + l);
                __m256 xv_hi = _mm256_loadu_ps(xp + l + 32);

                sum_qx1_v = _mm256_add_ps(sum_qx1_v, _mm256_mul_ps(qf_lo, xv_lo));
                sum_x1_v  = _mm256_add_ps(sum_x1_v,  xv_lo);
                sum_qx2_v = _mm256_add_ps(sum_qx2_v, _mm256_mul_ps(qf_hi, xv_hi));
                sum_x2_v  = _mm256_add_ps(sum_x2_v,  xv_hi);
            }
            float sum_qx1 = hsum_avx(sum_qx1_v);
            float sum_x1  = hsum_avx(sum_x1_v);
            float sum_qx2 = hsum_avx(sum_qx2_v);
            float sum_x2  = hsum_avx(sum_x2_v);
#elif defined(PICOLM_SSE2)
            /* SSE2: lo nibble → group1 (xp+l), hi nibble → group2 (xp+l+32) */
            __m128 sum_qx1_v = _mm_setzero_ps();
            __m128 sum_x1_v  = _mm_setzero_ps();
            __m128 sum_qx2_v = _mm_setzero_ps();
            __m128 sum_x2_v  = _mm_setzero_ps();
            const __m128i mask4 = _mm_set1_epi8(0x0F);
            const __m128i zero_i = _mm_setzero_si128();

            for (int l = 0; l < 32; l += 8) {
                /* Load 8 quantized bytes -> 8 lo + 8 hi nibbles */
                __m128i qb  = _mm_loadl_epi64((const __m128i *)(q + l));
                __m128i lo8 = _mm_and_si128(qb, mask4);
                __m128i hi8 = _mm_and_si128(_mm_srli_epi16(qb, 4), mask4);

                /* Widen uint8 nibbles -> int32 -> float (8 values each) */
                __m128i lo16 = _mm_unpacklo_epi8(lo8, zero_i);
                __m128i hi16 = _mm_unpacklo_epi8(hi8, zero_i);
                __m128 qf_lo0 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(lo16, zero_i));
                __m128 qf_lo1 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(lo16, zero_i));
                __m128 qf_hi0 = _mm_cvtepi32_ps(_mm_unpacklo_epi16(hi16, zero_i));
                __m128 qf_hi1 = _mm_cvtepi32_ps(_mm_unpackhi_epi16(hi16, zero_i));

                __m128 xv_lo0 = _mm_loadu_ps(xp + l);
                __m128 xv_lo1 = _mm_loadu_ps(xp + l + 4);
                __m128 xv_hi0 = _mm_loadu_ps(xp + l + 32);
                __m128 xv_hi1 = _mm_loadu_ps(xp + l + 36);

                sum_qx1_v = _mm_add_ps(sum_qx1_v,
                    _mm_add_ps(_mm_mul_ps(qf_lo0, xv_lo0), _mm_mul_ps(qf_lo1, xv_lo1)));
                sum_x1_v  = _mm_add_ps(sum_x1_v,  _mm_add_ps(xv_lo0, xv_lo1));
                sum_qx2_v = _mm_add_ps(sum_qx2_v,
                    _mm_add_ps(_mm_mul_ps(qf_hi0, xv_hi0), _mm_mul_ps(qf_hi1, xv_hi1)));
                sum_x2_v  = _mm_add_ps(sum_x2_v,  _mm_add_ps(xv_hi0, xv_hi1));
            }
            float sum_qx1 = hsum_sse(sum_qx1_v);
            float sum_x1  = hsum_sse(sum_x1_v);
            float sum_qx2 = hsum_sse(sum_qx2_v);
            float sum_x2  = hsum_sse(sum_x2_v);
#else
            float sum_qx1 = 0.0f, sum_x1 = 0.0f;
            float sum_qx2 = 0.0f, sum_x2 = 0.0f;
            for (int l = 0; l < 32; l++) {
                float x_lo = xp[l];
                float x_hi = xp[l + 32];
                sum_qx1 += (float)(q[l] & 0xF) * x_lo;
                sum_x1  += x_lo;
                sum_qx2 += (float)(q[l] >> 4) * x_hi;
                sum_x2  += x_hi;
            }
#endif
            sumf += d1 * sum_qx1 - m1 * sum_x1 + d2 * sum_qx2 - m2 * sum_x2;

            xp += 64;
            q  += 32;
            is += 2;
        }
    }
    return sumf;
}

/* ---- vec_dot_q6_K_f32 ---- */

float vec_dot_q6_K_f32(const void *src, const float *x, int n) {
    const block_q6_K *blocks = (const block_q6_K *)src;
    int nb = n / 256;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint8_t *ql = blocks[i].ql;
        const uint8_t *qh = blocks[i].qh;
        const int8_t  *sc = blocks[i].scales;
        const float *xp = x + i * 256;

        float sums[16] = {0};

/* sign-extend packed int8 → two __m128 floats; used by AVX and SSE2 paths.
 * Idiom: unpacklo_epi8(zero, x) places each byte in the HIGH byte of a 16-bit
 * lane; srai_epi16(..., 8) then arithmetic-shifts it down, propagating the sign
 * bit — equivalent to a sign-extending byte→int16 widening without SSE4.1. */
#if defined(PICOLM_AVX) || defined(PICOLM_SSE2)
#define Q6K_CONV(qi8, fa, fb) do { \
    __m128i w16 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, qi8), 8); \
    fa = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpacklo_epi16(zero_i, w16), 16)); \
    fb = _mm_cvtepi32_ps(_mm_srai_epi32(_mm_unpackhi_epi16(zero_i, w16), 16)); \
} while (0)
#endif

#ifdef PICOLM_AVX2
        /* AVX2: _mm256_cvtepi8_epi32 replaces the 4-op Q6K_CONV sign-extension chain */
        const __m128i mask4  = _mm_set1_epi8(0x0F);
        const __m128i mask3  = _mm_set1_epi8(0x03);
        const __m128i sub32  = _mm_set1_epi8(32);

        for (int chunk = 0; chunk < 2; chunk++) {
            int is = chunk * 8;
            const uint8_t *ql_c = ql + chunk * 64;
            const uint8_t *qh_c = qh + chunk * 32;
            const float   *xp_c = xp + chunk * 128;

            for (int half = 0; half < 2; half++) {
                int l0   = half * 16;
                int sidx = is + half;
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();
                __m256 acc4 = _mm256_setzero_ps();

                for (int l = l0; l < l0 + 16; l += 8) {
                    __m128i qla = _mm_loadl_epi64((const __m128i *)(ql_c + l));
                    __m128i qlb = _mm_loadl_epi64((const __m128i *)(ql_c + l + 32));
                    __m128i qhv = _mm_loadl_epi64((const __m128i *)(qh_c + l));

                    __m128i lo_a = _mm_and_si128(qla, mask4);
                    __m128i hi_a = _mm_and_si128(_mm_srli_epi16(qla, 4), mask4);
                    __m128i lo_b = _mm_and_si128(qlb, mask4);
                    __m128i hi_b = _mm_and_si128(_mm_srli_epi16(qlb, 4), mask4);

                    __m128i h01 = _mm_and_si128(qhv, mask3);
                    __m128i h23 = _mm_and_si128(_mm_srli_epi16(qhv, 2), mask3);
                    __m128i h45 = _mm_and_si128(_mm_srli_epi16(qhv, 4), mask3);
                    __m128i h67 = _mm_and_si128(_mm_srli_epi16(qhv, 6), mask3);

                    __m128i q1_i8 = _mm_sub_epi8(_mm_or_si128(lo_a, _mm_slli_epi16(h01, 4)), sub32);
                    __m128i q2_i8 = _mm_sub_epi8(_mm_or_si128(lo_b, _mm_slli_epi16(h23, 4)), sub32);
                    __m128i q3_i8 = _mm_sub_epi8(_mm_or_si128(hi_a, _mm_slli_epi16(h45, 4)), sub32);
                    __m128i q4_i8 = _mm_sub_epi8(_mm_or_si128(hi_b, _mm_slli_epi16(h67, 4)), sub32);

                    /* AVX2: sign-extend 8 int8 → 8 int32 → 8 float in 2 ops */
                    __m256 qf1 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q1_i8));
                    __m256 qf2 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q2_i8));
                    __m256 qf3 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q3_i8));
                    __m256 qf4 = _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(q4_i8));

                    acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(qf1, _mm256_loadu_ps(xp_c + l)));
                    acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(qf2, _mm256_loadu_ps(xp_c + l + 32)));
                    acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(qf3, _mm256_loadu_ps(xp_c + l + 64)));
                    acc4 = _mm256_add_ps(acc4, _mm256_mul_ps(qf4, _mm256_loadu_ps(xp_c + l + 96)));
                }
                sums[sidx + 0] += hsum_avx(acc1);
                sums[sidx + 2] += hsum_avx(acc2);
                sums[sidx + 4] += hsum_avx(acc3);
                sums[sidx + 6] += hsum_avx(acc4);
            }
        }
#elif defined(PICOLM_AVX)
        /* AVX: 128-bit integer extraction, 256-bit float accumulators */
        const __m128i mask4  = _mm_set1_epi8(0x0F);
        const __m128i mask3  = _mm_set1_epi8(0x03);
        const __m128i sub32  = _mm_set1_epi8(32);
        const __m128i zero_i = _mm_setzero_si128();

        for (int chunk = 0; chunk < 2; chunk++) {
            int is = chunk * 8;
            const uint8_t *ql_c = ql + chunk * 64;
            const uint8_t *qh_c = qh + chunk * 32;
            const float   *xp_c = xp + chunk * 128;

            for (int half = 0; half < 2; half++) {
                int l0   = half * 16;
                int sidx = is + half;
                __m256 acc1 = _mm256_setzero_ps();
                __m256 acc2 = _mm256_setzero_ps();
                __m256 acc3 = _mm256_setzero_ps();
                __m256 acc4 = _mm256_setzero_ps();

                for (int l = l0; l < l0 + 16; l += 8) {
                    __m128i qla = _mm_loadl_epi64((const __m128i *)(ql_c + l));
                    __m128i qlb = _mm_loadl_epi64((const __m128i *)(ql_c + l + 32));
                    __m128i qhv = _mm_loadl_epi64((const __m128i *)(qh_c + l));

                    __m128i lo_a = _mm_and_si128(qla, mask4);
                    __m128i hi_a = _mm_and_si128(_mm_srli_epi16(qla, 4), mask4);
                    __m128i lo_b = _mm_and_si128(qlb, mask4);
                    __m128i hi_b = _mm_and_si128(_mm_srli_epi16(qlb, 4), mask4);

                    __m128i h01 = _mm_and_si128(qhv, mask3);
                    __m128i h23 = _mm_and_si128(_mm_srli_epi16(qhv, 2), mask3);
                    __m128i h45 = _mm_and_si128(_mm_srli_epi16(qhv, 4), mask3);
                    __m128i h67 = _mm_and_si128(_mm_srli_epi16(qhv, 6), mask3);

                    __m128i q1_i8 = _mm_sub_epi8(_mm_or_si128(lo_a, _mm_slli_epi16(h01, 4)), sub32);
                    __m128i q2_i8 = _mm_sub_epi8(_mm_or_si128(lo_b, _mm_slli_epi16(h23, 4)), sub32);
                    __m128i q3_i8 = _mm_sub_epi8(_mm_or_si128(hi_a, _mm_slli_epi16(h45, 4)), sub32);
                    __m128i q4_i8 = _mm_sub_epi8(_mm_or_si128(hi_b, _mm_slli_epi16(h67, 4)), sub32);

                    __m128 qf1a, qf1b, qf2a, qf2b, qf3a, qf3b, qf4a, qf4b;
                    Q6K_CONV(q1_i8, qf1a, qf1b);
                    Q6K_CONV(q2_i8, qf2a, qf2b);
                    Q6K_CONV(q3_i8, qf3a, qf3b);
                    Q6K_CONV(q4_i8, qf4a, qf4b);

                    acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(_mm256_set_m128(qf1b, qf1a), _mm256_loadu_ps(xp_c + l)));
                    acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(_mm256_set_m128(qf2b, qf2a), _mm256_loadu_ps(xp_c + l + 32)));
                    acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(_mm256_set_m128(qf3b, qf3a), _mm256_loadu_ps(xp_c + l + 64)));
                    acc4 = _mm256_add_ps(acc4, _mm256_mul_ps(_mm256_set_m128(qf4b, qf4a), _mm256_loadu_ps(xp_c + l + 96)));
                }
                sums[sidx + 0] += hsum_avx(acc1);
                sums[sidx + 2] += hsum_avx(acc2);
                sums[sidx + 4] += hsum_avx(acc3);
                sums[sidx + 6] += hsum_avx(acc4);
            }
        }
#elif defined(PICOLM_SSE2)
        /* SSE2: 6-bit values = lo4(ql) | hi2(qh)<<4, biased by 32 */
        const __m128i mask4  = _mm_set1_epi8(0x0F);
        const __m128i mask3  = _mm_set1_epi8(0x03);
        const __m128i sub32  = _mm_set1_epi8(32);
        const __m128i zero_i = _mm_setzero_si128();

        for (int chunk = 0; chunk < 2; chunk++) {
            int is = chunk * 8;
            const uint8_t *ql_c = ql + chunk * 64;
            const uint8_t *qh_c = qh + chunk * 32;
            const float   *xp_c = xp + chunk * 128;

            for (int half = 0; half < 2; half++) { /* half=0 -> sums[+0,2,4,6], half=1 -> [+1,3,5,7] */
                int l0   = half * 16;
                int sidx = is + half;
                __m128 acc1a = _mm_setzero_ps(), acc1b = _mm_setzero_ps();
                __m128 acc2a = _mm_setzero_ps(), acc2b = _mm_setzero_ps();
                __m128 acc3a = _mm_setzero_ps(), acc3b = _mm_setzero_ps();
                __m128 acc4a = _mm_setzero_ps(), acc4b = _mm_setzero_ps();

                for (int l = l0; l < l0 + 16; l += 8) {
                    __m128i qla = _mm_loadl_epi64((const __m128i *)(ql_c + l));
                    __m128i qlb = _mm_loadl_epi64((const __m128i *)(ql_c + l + 32));
                    __m128i qhv = _mm_loadl_epi64((const __m128i *)(qh_c + l));

                    __m128i lo_a = _mm_and_si128(qla, mask4);
                    __m128i hi_a = _mm_and_si128(_mm_srli_epi16(qla, 4), mask4);
                    __m128i lo_b = _mm_and_si128(qlb, mask4);
                    __m128i hi_b = _mm_and_si128(_mm_srli_epi16(qlb, 4), mask4);

                    /* epi16 shifts on qh: avoids byte-lane bleed from epi8 shifts */
                    __m128i h01 = _mm_and_si128(qhv, mask3);
                    __m128i h23 = _mm_and_si128(_mm_srli_epi16(qhv, 2), mask3);
                    __m128i h45 = _mm_and_si128(_mm_srli_epi16(qhv, 4), mask3);
                    __m128i h67 = _mm_and_si128(_mm_srli_epi16(qhv, 6), mask3);

                    __m128i q1_i8 = _mm_sub_epi8(_mm_or_si128(lo_a, _mm_slli_epi16(h01, 4)), sub32);
                    __m128i q2_i8 = _mm_sub_epi8(_mm_or_si128(lo_b, _mm_slli_epi16(h23, 4)), sub32);
                    __m128i q3_i8 = _mm_sub_epi8(_mm_or_si128(hi_a, _mm_slli_epi16(h45, 4)), sub32);
                    __m128i q4_i8 = _mm_sub_epi8(_mm_or_si128(hi_b, _mm_slli_epi16(h67, 4)), sub32);

                    __m128 qf1a, qf1b, qf2a, qf2b, qf3a, qf3b, qf4a, qf4b;
                    Q6K_CONV(q1_i8, qf1a, qf1b);
                    Q6K_CONV(q2_i8, qf2a, qf2b);
                    Q6K_CONV(q3_i8, qf3a, qf3b);
                    Q6K_CONV(q4_i8, qf4a, qf4b);

                    acc1a = _mm_add_ps(acc1a, _mm_mul_ps(qf1a, _mm_loadu_ps(xp_c + l)));
                    acc1b = _mm_add_ps(acc1b, _mm_mul_ps(qf1b, _mm_loadu_ps(xp_c + l + 4)));
                    acc2a = _mm_add_ps(acc2a, _mm_mul_ps(qf2a, _mm_loadu_ps(xp_c + l + 32)));
                    acc2b = _mm_add_ps(acc2b, _mm_mul_ps(qf2b, _mm_loadu_ps(xp_c + l + 36)));
                    acc3a = _mm_add_ps(acc3a, _mm_mul_ps(qf3a, _mm_loadu_ps(xp_c + l + 64)));
                    acc3b = _mm_add_ps(acc3b, _mm_mul_ps(qf3b, _mm_loadu_ps(xp_c + l + 68)));
                    acc4a = _mm_add_ps(acc4a, _mm_mul_ps(qf4a, _mm_loadu_ps(xp_c + l + 96)));
                    acc4b = _mm_add_ps(acc4b, _mm_mul_ps(qf4b, _mm_loadu_ps(xp_c + l + 100)));
                }
                sums[sidx + 0] += hsum_sse(_mm_add_ps(acc1a, acc1b));
                sums[sidx + 2] += hsum_sse(_mm_add_ps(acc2a, acc2b));
                sums[sidx + 4] += hsum_sse(_mm_add_ps(acc3a, acc3b));
                sums[sidx + 6] += hsum_sse(_mm_add_ps(acc4a, acc4b));
            }
        }
#else
        for (int chunk = 0; chunk < 2; chunk++) {
            int is = chunk * 8;
            const uint8_t *ql_c = ql + chunk * 64;
            const uint8_t *qh_c = qh + chunk * 32;
            const float *xp_c = xp + chunk * 128;

            for (int l = 0; l < 16; l++) {
                int q1 = (int)((ql_c[l]      & 0xF) | (((qh_c[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql_c[l + 32] & 0xF) | (((qh_c[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql_c[l]      >> 4)  | (((qh_c[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql_c[l + 32] >> 4)  | (((qh_c[l] >> 6) & 3) << 4)) - 32;
                sums[is + 0] += (float)q1 * xp_c[l];
                sums[is + 2] += (float)q2 * xp_c[l + 32];
                sums[is + 4] += (float)q3 * xp_c[l + 64];
                sums[is + 6] += (float)q4 * xp_c[l + 96];
            }
            for (int l = 16; l < 32; l++) {
                int q1 = (int)((ql_c[l]      & 0xF) | (((qh_c[l] >> 0) & 3) << 4)) - 32;
                int q2 = (int)((ql_c[l + 32] & 0xF) | (((qh_c[l] >> 2) & 3) << 4)) - 32;
                int q3 = (int)((ql_c[l]      >> 4)  | (((qh_c[l] >> 4) & 3) << 4)) - 32;
                int q4 = (int)((ql_c[l + 32] >> 4)  | (((qh_c[l] >> 6) & 3) << 4)) - 32;
                sums[is + 1] += (float)q1 * xp_c[l];
                sums[is + 3] += (float)q2 * xp_c[l + 32];
                sums[is + 5] += (float)q3 * xp_c[l + 64];
                sums[is + 7] += (float)q4 * xp_c[l + 96];
            }
        }
#endif

#undef Q6K_CONV

        for (int j = 0; j < 16; j++) {
            sumf += d * (float)sc[j] * sums[j];
        }
    }
    return sumf;
}

/* ================================================================
 * vec_dot_q6_K_q8_K: int8 MAC for Q6_K weights * Q8_K input
 *
 * Q6_K stores 6-bit values per weight, biased by 32: stored [0..63], actual [-32..31].
 * 256 weights per block, 16 per-subblock scales, 16 bsums precomputed for Q8_K input.
 *
 * The key optimization from llama.cpp:
 *   sum((q6_stored[j] - 32) * q8[j] * scale[sub])
 * = sum(q6_stored[j] * q8[j] * scale[sub]) - 32 * bsums[sub] * scale[sub]
 *
 * We do unsigned int8 MAC with stored [0..63] values, then subtract
 * the bias correction: 32 * bsums[j] * scales[j], precomputed per block.
 *
 * AVX-512 VNNI: _mm256_dpbusd_epi32 for 32-wide dot per sub-block
 * AVX2:         _mm256_maddubs_epi16 for 32-wide multiply-accumulate
 * AVX:          _mm_maddubs_epi16 for 16-wide (two lanes)
 * ================================================================ */

#if defined(PICOLM_AVX2) || defined(PICOLM_AVX)
/* Scale shuffle for Q6_K: 16 scales, each repeated 8 times per 32-byte lane.
 * Q6_K has one scale per 16-element sub-block. For AVX2 32-wide ops, each
 * scale needs to be duplicated across the lanes it applies to.
 * Each scale index is repeated 8 times (covering 8 values per 32-lane register).
 * Two consecutive scales cover 16 values each = 32 values per chunk of the shuffle.
 * Used by both AVX2 (32-wide) and AVX (16-wide) code paths. */
static const uint8_t get_scale_shuffle_k6[144] = {
     0, 0, 0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2, 3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4, 5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6, 7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8, 9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10,11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12,13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14,15,15,15,15,15,15,15,15,
};
#endif

float vec_dot_q6_K_q8_K(const void *src_q6, const void *src_q8, int n) {
    const block_q6_K *x = (const block_q6_K *)src_q6;
    const block_q8_K *y = (const block_q8_K *)src_q8;
    int nb = n / 256;

/* AVX2: 256-bit integer SIMD for 2x wider dequantization vs AVX 128-bit.
 * AVX-512 (with AVX-512VL) also uses this path since _mm256_maddubs_epi16
 * is available. The scale shuffle uses llama.cpp's proven approach. */
#if defined(PICOLM_AVX2)
    const __m256i m3  = _mm256_set1_epi8(3);
    const __m256i m15 = _mm256_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);

        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *q8 = y[i].qs;

        /* Bias correction: 32 * bsums[j] * scales[j], computed as 256-bit */
        const __m256i q8sums   = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i scales   = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);
        const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5);

        __m256i sumi = _mm256_setzero_si256();
        int is = 0;

        for (int j = 0; j < 2; j++) {  /* 2 chunks of 128 values per block */
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i*)ql); ql += 32;
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i*)ql); ql += 32;
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i*)qh); qh += 32;

            const __m256i q4h_0 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4);
            const __m256i q4h_1 = _mm256_slli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(12)), 2);
            const __m256i q4h_2 = _mm256_and_si256(q4bitsH, _mm256_set1_epi8(48));
            const __m256i q4h_3 = _mm256_srli_epi16(_mm256_and_si256(q4bitsH, _mm256_set1_epi8(-64)), 2);

            const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15), q4h_0);
            const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15), q4h_1);
            const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), q4h_2);
            const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), q4h_3);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q4_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q4_1, q8_1);
            __m256i p16_2 = _mm256_maddubs_epi16(q4_2, q8_2);
            __m256i p16_3 = _mm256_maddubs_epi16(q4_3, q8_3);

            const __m128i scale_0 = _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*)(get_scale_shuffle_k6 + 16*(is+0))));
            const __m128i scale_1 = _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*)(get_scale_shuffle_k6 + 16*(is+1))));
            const __m128i scale_2 = _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*)(get_scale_shuffle_k6 + 16*(is+2))));
            const __m128i scale_3 = _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*)(get_scale_shuffle_k6 + 16*(is+3))));
            is += 4;

            p16_0 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_1), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_2), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_cvtepi8_epi16(scale_3), p16_3);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_2, p16_3));
        }

        sumi = _mm256_sub_epi32(sumi, q8sclsub);
        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }
    float result = hsum_avx(acc);
    return result;

#elif defined(PICOLM_AVX)
    /* AVX-only: 128-bit integer, 256-bit float accumulation (proven correct) */
    const __m128i m3_128  = _mm_set1_epi8(3);
    const __m128i m15_128 = _mm_set1_epi8(15);
    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);

        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *q8 = y[i].qs;

        /* Bias correction using bsums */
        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)y[i].bsums);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)y[i].bsums + 1);
        const __m128i scales = _mm_loadu_si128((const __m128i*)x[i].scales);
        const __m128i scales_16_0 = _mm_cvtepi8_epi16(scales);
        const __m128i scales_16_1 = _mm_cvtepi8_epi16(_mm_bsrli_si128(scales, 8));
        const __m128i q8sclsub_0 = _mm_slli_epi32(_mm_madd_epi16(q8sums_0, scales_16_0), 5);
        const __m128i q8sclsub_1 = _mm_slli_epi32(_mm_madd_epi16(q8sums_1, scales_16_1), 5);

        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();
        int is = 0;

        for (int j = 0; j < 2; j++) {  /* 2 chunks of 128 */
            const __m128i q4bitsH_0 = _mm_loadu_si128((const __m128i*)qh); qh += 16;
            const __m128i q4bitsH_1 = _mm_loadu_si128((const __m128i*)qh); qh += 16;

            const __m128i q4h_0 = _mm_slli_epi16(_mm_and_si128(q4bitsH_0, m3_128), 4);
            const __m128i q4h_1 = _mm_slli_epi16(_mm_and_si128(q4bitsH_1, m3_128), 4);
            const __m128i q4h_2 = _mm_slli_epi16(_mm_and_si128(q4bitsH_0, _mm_set1_epi8(12)), 2);
            const __m128i q4h_3 = _mm_slli_epi16(_mm_and_si128(q4bitsH_1, _mm_set1_epi8(12)), 2);
            const __m128i q4h_4 = _mm_and_si128(q4bitsH_0, _mm_set1_epi8(48));
            const __m128i q4h_5 = _mm_and_si128(q4bitsH_1, _mm_set1_epi8(48));
            const __m128i q4h_6 = _mm_srli_epi16(_mm_and_si128(q4bitsH_0, _mm_set1_epi8(-64)), 2);
            const __m128i q4h_7 = _mm_srli_epi16(_mm_and_si128(q4bitsH_1, _mm_set1_epi8(-64)), 2);

            const __m128i q4bits1_0 = _mm_loadu_si128((const __m128i*)ql); ql += 16;
            const __m128i q4bits1_1 = _mm_loadu_si128((const __m128i*)ql); ql += 16;
            const __m128i q4bits2_0 = _mm_loadu_si128((const __m128i*)ql); ql += 16;
            const __m128i q4bits2_1 = _mm_loadu_si128((const __m128i*)ql); ql += 16;

            const __m128i q4_0 = _mm_or_si128(_mm_and_si128(q4bits1_0, m15_128), q4h_0);
            const __m128i q4_1 = _mm_or_si128(_mm_and_si128(q4bits1_1, m15_128), q4h_1);
            const __m128i q4_2 = _mm_or_si128(_mm_and_si128(q4bits2_0, m15_128), q4h_2);
            const __m128i q4_3 = _mm_or_si128(_mm_and_si128(q4bits2_1, m15_128), q4h_3);
            const __m128i q4_4 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_0, 4), m15_128), q4h_4);
            const __m128i q4_5 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits1_1, 4), m15_128), q4h_5);
            const __m128i q4_6 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_0, 4), m15_128), q4h_6);
            const __m128i q4_7 = _mm_or_si128(_mm_and_si128(_mm_srli_epi16(q4bits2_1, 4), m15_128), q4h_7);

            const __m128i q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_2 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_3 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_4 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_5 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_6 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            const __m128i q8_7 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;

            __m128i p16_0 = _mm_maddubs_epi16(q4_0, q8_0);
            __m128i p16_1 = _mm_maddubs_epi16(q4_1, q8_1);
            __m128i p16_2 = _mm_maddubs_epi16(q4_2, q8_2);
            __m128i p16_3 = _mm_maddubs_epi16(q4_3, q8_3);
            __m128i p16_4 = _mm_maddubs_epi16(q4_4, q8_4);
            __m128i p16_5 = _mm_maddubs_epi16(q4_5, q8_5);
            __m128i p16_6 = _mm_maddubs_epi16(q4_6, q8_6);
            __m128i p16_7 = _mm_maddubs_epi16(q4_7, q8_7);

            const __m128i scale_0 = _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*)(get_scale_shuffle_k6 + 16*(is+0))));
            const __m128i scale_1 = _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*)(get_scale_shuffle_k6 + 16*(is+1))));
            const __m128i scale_2 = _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*)(get_scale_shuffle_k6 + 16*(is+2))));
            const __m128i scale_3 = _mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i*)(get_scale_shuffle_k6 + 16*(is+3))));
            is += 4;

            p16_0 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_0), p16_0);
            p16_1 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_0, 8)), p16_1);
            p16_2 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_1), p16_2);
            p16_3 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_1, 8)), p16_3);
            p16_4 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_2), p16_4);
            p16_5 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_2, 8)), p16_5);
            p16_6 = _mm_madd_epi16(_mm_cvtepi8_epi16(scale_3), p16_6);
            p16_7 = _mm_madd_epi16(_mm_cvtepi8_epi16(_mm_bsrli_si128(scale_3, 8)), p16_7);

            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_0, p16_2));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_1, p16_3));
            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_4, p16_6));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_5, p16_7));
        }

        sumi_0 = _mm_sub_epi32(sumi_0, q8sclsub_0);
        sumi_1 = _mm_sub_epi32(sumi_1, q8sclsub_1);
        const __m256i sumi = _mm256_insertf128_si256(_mm256_castsi128_si256(sumi_0), sumi_1, 1);
        acc = _mm256_add_ps(_mm256_mul_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi)), acc);
    }
    float result = hsum_avx(acc);
    return result;

#elif defined(PICOLM_NEON)
    {
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *q8 = y[i].qs;
        const int8_t  *sc = x[i].scales;

        int block_sum = 0;
        {
            int32_t sums[16] = {0};
            for (int chunk = 0; chunk < 2; chunk++) {
                int is = chunk * 8;
                const uint8_t *ql_c = ql + chunk * 64;
                const uint8_t *qh_c = qh + chunk * 32;
                const int8_t  *q8_c = q8 + chunk * 128;

                /* Process all 32 qh bytes, 16 at a time */
                for (int half = 0; half < 2; half++) {
                    const uint8_t *ql_h = ql_c + half * 16;
                    const uint8_t *ql_h2 = ql_c + 32 + half * 16;
                    const uint8_t *qh_h = qh_c + half * 16;

                    const uint8x16_t ql_lo = vld1q_u8(ql_h);
                    const uint8x16_t ql_lo2 = vld1q_u8(ql_h2);
                    const uint8x16_t ql_hi = vshrq_n_u8(ql_lo, 4);
                    const uint8x16_t ql_hi2 = vshrq_n_u8(ql_lo2, 4);
                    const uint8x16_t ql_lo_masked = vandq_u8(ql_lo, vdupq_n_u8(0x0F));
                    const uint8x16_t ql_lo2_masked = vandq_u8(ql_lo2, vdupq_n_u8(0x0F));

                    /* 4 sub-blocks from each 16-byte qh slice */
                    const uint8x16_t qh_hv = vld1q_u8(qh_h);
                    const uint8x16_t qh0 = vandq_u8(qh_hv, vdupq_n_u8(0x03));
                    const uint8x16_t qh1 = vandq_u8(vshrq_n_u8(qh_hv, 2), vdupq_n_u8(0x03));
                    const uint8x16_t qh2 = vandq_u8(vshrq_n_u8(qh_hv, 4), vdupq_n_u8(0x03));
                    const uint8x16_t qh3 = vandq_u8(vshrq_n_u8(qh_hv, 6), vdupq_n_u8(0x03));

                    /* Combine: 4 low + 2 high bits = 6-bit value */
                    const uint8x16_t q6_0 = vorrq_u8(ql_lo_masked, vshlq_n_u8(qh0, 4));
                    const uint8x16_t q6_1 = vorrq_u8(ql_lo2_masked, vshlq_n_u8(qh1, 4));
                    const uint8x16_t q6_2 = vorrq_u8(ql_hi, vshlq_n_u8(qh2, 4));
                    const uint8x16_t q6_3 = vorrq_u8(ql_hi2, vshlq_n_u8(qh3, 4));

                    /* Multiply-accumulate: half=0 -> even sb, half=1 -> odd sb */
                    int sb_off = half;  /* 0 for even, 1 for odd */
                    /* Sub-block is+(sb_off+0): q6_0 * q8_c[half*16 .. half*16+15] */
                    { const int8x16_t q8v = vld1q_s8(q8_c + half * 16);
                      int16x8_t p0 = vmull_s8(vget_low_s8(vreinterpretq_s8_u8(q6_0)), vget_low_s8(q8v));
                      int16x8_t p1 = vmull_s8(vget_high_s8(vreinterpretq_s8_u8(q6_0)), vget_high_s8(q8v));
                      sums[is + sb_off + 0] += vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1))); }
                    /* Sub-block is+(sb_off+2): q6_1 * q8_c[32+half*16 .. ] */
                    { const int8x16_t q8v = vld1q_s8(q8_c + 32 + half * 16);
                      int16x8_t p0 = vmull_s8(vget_low_s8(vreinterpretq_s8_u8(q6_1)), vget_low_s8(q8v));
                      int16x8_t p1 = vmull_s8(vget_high_s8(vreinterpretq_s8_u8(q6_1)), vget_high_s8(q8v));
                      sums[is + sb_off + 2] += vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1))); }
                    /* Sub-block is+(sb_off+4): q6_2 * q8_c[64+half*16 .. ] */
                    { const int8x16_t q8v = vld1q_s8(q8_c + 64 + half * 16);
                      int16x8_t p0 = vmull_s8(vget_low_s8(vreinterpretq_s8_u8(q6_2)), vget_low_s8(q8v));
                      int16x8_t p1 = vmull_s8(vget_high_s8(vreinterpretq_s8_u8(q6_2)), vget_high_s8(q8v));
                      sums[is + sb_off + 4] += vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1))); }
                    /* Sub-block is+(sb_off+6): q6_3 * q8_c[96+half*16 .. ] */
                    { const int8x16_t q8v = vld1q_s8(q8_c + 96 + half * 16);
                      int16x8_t p0 = vmull_s8(vget_low_s8(vreinterpretq_s8_u8(q6_3)), vget_low_s8(q8v));
                      int16x8_t p1 = vmull_s8(vget_high_s8(vreinterpretq_s8_u8(q6_3)), vget_high_s8(q8v));
                      sums[is + sb_off + 6] += vaddvq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1))); }
                }
            }
            for (int j = 0; j < 16; j++) {
                block_sum += sc[j] * sums[j] - 32 * y[i].bsums[j] * sc[j];
            }
        }
        sumf += d * (float)block_sum;
    }
    return sumf;
}

#else
    /* Scalar fallback */
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const uint8_t *ql = x[i].ql;
        const uint8_t *qh = x[i].qh;
        const int8_t  *q8 = y[i].qs;
        const int8_t  *sc = x[i].scales;

        int block_sum = 0;
        {
            int sums[16] = {0};
            for (int chunk = 0; chunk < 2; chunk++) {
                int is = chunk * 8;
                const uint8_t *ql_c = ql + chunk * 64;
                const uint8_t *qh_c = qh + chunk * 32;
                const int8_t  *q8_c = q8 + chunk * 128;

                for (int l = 0; l < 16; l++) {
                    int q1 = (ql_c[l]      & 0xF) | (((qh_c[l] >> 0) & 3) << 4);
                    int q2 = (ql_c[l + 32] & 0xF) | (((qh_c[l] >> 2) & 3) << 4);
                    int q3 = (ql_c[l]      >> 4)  | (((qh_c[l] >> 4) & 3) << 4);
                    int q4 = (ql_c[l + 32] >> 4)  | (((qh_c[l] >> 6) & 3) << 4);
                    sums[is + 0] += q1 * q8_c[l];
                    sums[is + 2] += q2 * q8_c[l + 32];
                    sums[is + 4] += q3 * q8_c[l + 64];
                    sums[is + 6] += q4 * q8_c[l + 96];
                }
                for (int l = 16; l < 32; l++) {
                    int q1 = (ql_c[l]      & 0xF) | (((qh_c[l] >> 0) & 3) << 4);
                    int q2 = (ql_c[l + 32] & 0xF) | (((qh_c[l] >> 2) & 3) << 4);
                    int q3 = (ql_c[l]      >> 4)  | (((qh_c[l] >> 4) & 3) << 4);
                    int q4 = (ql_c[l + 32] >> 4)  | (((qh_c[l] >> 6) & 3) << 4);
                    sums[is + 1] += q1 * q8_c[l];
                    sums[is + 3] += q2 * q8_c[l + 32];
                    sums[is + 5] += q3 * q8_c[l + 64];
                    sums[is + 7] += q4 * q8_c[l + 96];
                }
            }
            for (int j = 0; j < 16; j++) {
                block_sum += sc[j] * sums[j] - 32 * y[i].bsums[j] * sc[j];
            }
        }
        sumf += d * (float)block_sum;
    }
    return sumf;
#endif
}

/* Decode-once multi-column Q6_K x Q8_K dot: unpacks each weight block once and
 * dots against up to 4 activation columns (bit-identical to vec_dot_q6_K_q8_K). */
#if defined(PICOLM_AVX2)
#define Q6K_COL_DEF(NC)                                                                        \
static void q6k_dotn_##NC(const block_q6_K *x, const block_q8_K *const *yp, int nb,            \
                          float *res) {                                                        \
    const __m256i m3   = _mm256_set1_epi8(3);                                                  \
    const __m256i m12  = _mm256_set1_epi8(12);                                                 \
    const __m256i m15  = _mm256_set1_epi8(15);                                                 \
    const __m256i m48  = _mm256_set1_epi8(48);                                                 \
    const __m256i m64  = _mm256_set1_epi8(-64);                                                \
    __m256 acc[NC];                                                                            \
    for (int c = 0; c < NC; ++c) acc[c] = _mm256_setzero_ps();                                 \
    for (int i = 0; i < nb; ++i) {                                                             \
        const float dw = fp16_to_fp32_lookup(x[i].d);                                          \
        const uint8_t *ql = x[i].ql;                                                           \
        const uint8_t *qh = x[i].qh;                                                           \
        const __m128i scales = _mm_loadu_si128((const __m128i *)x[i].scales);                  \
        const __m256i scales_16 = _mm256_cvtepi8_epi16(scales);                                \
        __m256i sumi[NC];                                                                      \
        for (int c = 0; c < NC; ++c) {                                                         \
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *)yp[c][i].bsums);        \
            const __m256i q8sclsub = _mm256_slli_epi32(_mm256_madd_epi16(q8sums, scales_16), 5); \
            sumi[c] = _mm256_sub_epi32(_mm256_setzero_si256(), q8sclsub);                      \
        }                                                                                      \
        int is = 0;                                                                            \
        for (int j = 0; j < 2; ++j) {                                                          \
            const __m256i q4bits1 = _mm256_loadu_si256((const __m256i *)ql); ql += 32;         \
            const __m256i q4bits2 = _mm256_loadu_si256((const __m256i *)ql); ql += 32;         \
            const __m256i q4bitsH = _mm256_loadu_si256((const __m256i *)qh); qh += 32;         \
            const int off = j * 128;                                                           \
            {                                                                                  \
                const __m256i q4_0 = _mm256_or_si256(_mm256_and_si256(q4bits1, m15),           \
                                     _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m3), 4));     \
                const __m256i q4_1 = _mm256_or_si256(_mm256_and_si256(q4bits2, m15),           \
                                     _mm256_slli_epi16(_mm256_and_si256(q4bitsH, m12), 2));    \
                const __m256i sc_0 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales,             \
                                     _mm_loadu_si128((const __m128i *)(get_scale_shuffle_k6 + 16 * (is + 0))))); \
                const __m256i sc_1 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales,             \
                                     _mm_loadu_si128((const __m128i *)(get_scale_shuffle_k6 + 16 * (is + 1))))); \
                for (int c = 0; c < NC; ++c) {                                                 \
                    const int8_t *q8 = yp[c][i].qs + off;                                      \
                    const __m256i p0 = _mm256_madd_epi16(sc_0, _mm256_maddubs_epi16(q4_0,      \
                                       _mm256_loadu_si256((const __m256i *)(q8 +  0))));       \
                    const __m256i p1 = _mm256_madd_epi16(sc_1, _mm256_maddubs_epi16(q4_1,      \
                                       _mm256_loadu_si256((const __m256i *)(q8 + 32))));       \
                    sumi[c] = _mm256_add_epi32(sumi[c], _mm256_add_epi32(p0, p1));             \
                }                                                                              \
            }                                                                                  \
            {                                                                                  \
                const __m256i q4_2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits1, 4), m15), \
                                     _mm256_and_si256(q4bitsH, m48));                          \
                const __m256i q4_3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(q4bits2, 4), m15), \
                                     _mm256_srli_epi16(_mm256_and_si256(q4bitsH, m64), 2));    \
                const __m256i sc_2 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales,             \
                                     _mm_loadu_si128((const __m128i *)(get_scale_shuffle_k6 + 16 * (is + 2))))); \
                const __m256i sc_3 = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales,             \
                                     _mm_loadu_si128((const __m128i *)(get_scale_shuffle_k6 + 16 * (is + 3))))); \
                for (int c = 0; c < NC; ++c) {                                                 \
                    const int8_t *q8 = yp[c][i].qs + off;                                      \
                    const __m256i p2 = _mm256_madd_epi16(sc_2, _mm256_maddubs_epi16(q4_2,      \
                                       _mm256_loadu_si256((const __m256i *)(q8 + 64))));       \
                    const __m256i p3 = _mm256_madd_epi16(sc_3, _mm256_maddubs_epi16(q4_3,      \
                                       _mm256_loadu_si256((const __m256i *)(q8 + 96))));       \
                    sumi[c] = _mm256_add_epi32(sumi[c], _mm256_add_epi32(p2, p3));             \
                }                                                                              \
            }                                                                                  \
            is += 4;                                                                           \
        }                                                                                      \
        for (int c = 0; c < NC; ++c) {                                                         \
            const float d = yp[c][i].d * dw;                                                   \
            acc[c] = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi[c]), acc[c]); \
        }                                                                                      \
    }                                                                                          \
    for (int c = 0; c < NC; ++c) res[c] = hsum_avx(acc[c]);                                    \
}
Q6K_COL_DEF(1)
Q6K_COL_DEF(2)
Q6K_COL_DEF(3)
Q6K_COL_DEF(4)
#undef Q6K_COL_DEF
#endif

void vec_dot_q6_K_q8_K_ptrs(const void *src_q6, const block_q8_K *const *yp, int nc, int n, float *res) {
#if defined(PICOLM_AVX2)
    if (n % 256 == 0) {
        const block_q6_K *x = (const block_q6_K *)src_q6;
        const int nb = n / 256;
        int c = 0;
        while (c < nc) {
            const int g = (nc - c >= 4) ? 4 : (nc - c);
            switch (g) {
            case 4: q6k_dotn_4(x, yp + c, nb, res + c); break;
            case 3: q6k_dotn_3(x, yp + c, nb, res + c); break;
            case 2: q6k_dotn_2(x, yp + c, nb, res + c); break;
            default: q6k_dotn_1(x, yp + c, nb, res + c); break;
            }
            c += g;
        }
        return;
    }
#endif
    for (int c = 0; c < nc; ++c) res[c] = vec_dot_q6_K_q8_K(src_q6, yp[c], n);
}

void vec_dot_q6_K_q8_K_cols(const void *vx, const void *vy, size_t ystride, int nc, int n, float *res) {
    const char *yb = (const char *)vy;
    int c = 0;
    while (c < nc) {
        const block_q8_K *ptrs[8];
        const int g = (nc - c >= 8) ? 8 : (nc - c);
        for (int j = 0; j < g; ++j) ptrs[j] = (const block_q8_K *)(yb + (size_t)(c + j) * ystride);
        vec_dot_q6_K_q8_K_ptrs(vx, ptrs, g, n, res + c);
        c += g;
    }
}

/* ================================================================
 * vec_dot_q6_K_R4_q8_K: Q6_K_R4 (4-row interleaved) GEMV against Q8_K.
 *
 * Processes one block group (4 interleaved weight rows) against one
 * Q8_K-quantized activation row, writing 4 output floats (one per row).
 * This mirrors ik_llama.cpp's mul_mat_q6_k_r4_q8_k (nrc_y==1 case),
 * ggml/src/iqk/iqk_gemm_kquants.cpp, using the portable AVX2 maddubs/madd
 * path (no VNNI/AVX-512 dependency). The bias correction trick is the same
 * one used by vec_dot_q6_K_q8_K above: unsigned MAC on the [0..63]-range
 * dequantized 6-bit codes, then subtract 32 * bsums * scale (computed via
 * the block's precomputed per-16-element bsums).
 * ================================================================ */

#if defined(PICOLM_AVX2)
/* Reorders 16 int8 scale bytes (widened to int16) from Q6_K_R4's natural
 * row-interleaved order (index % 4 == row) into per-row-pair groups, so
 * that after extracting the two 128-bit lanes we get 2 rows' worth of
 * 8 consecutive per-sub-block scales in the low lane and the other 2 rows'
 * in the high lane. Ported from ik_llama.cpp's k_shuff table
 * (iqk_gemm_kquants.cpp, mul_mat_q6_k_r4_q8_k). */
static const uint8_t q6_k_r4_scale_shuffle[32] = {
    0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
    0, 1, 8, 9, 2, 3, 10, 11, 4, 5, 12, 13, 6, 7, 14, 15,
};
#endif

void vec_dot_q6_K_R4_q8_K(const void *vx, const void *vy, int n, float *out) {
    const block_q6_K_R4 *x = (const block_q6_K_R4 *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nbl = n / 256;

#if defined(PICOLM_AVX2)
    const __m256i m4  = _mm256_set1_epi8(0x0f);
    const __m256i m30 = _mm256_set1_epi8(0x30);
    const __m256i m1  = _mm256_set1_epi16(1);
    const __m256i shuff = _mm256_loadu_si256((const __m256i *)q6_k_r4_scale_shuffle);
    __m256 acc = _mm256_setzero_ps();

    for (int ibl = 0; ibl < nbl; ibl++) {
        /* 4 per-row weight deltas, broadcast into both 128-bit lanes, then
         * pre-multiplied by this activation row's Q8_K delta (nrc_y==1
         * specialization: fold q8 scale into d4 up front). */
        const __m128 dl = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)x[ibl].d));
        __m256 d4 = _mm256_set_m128(dl, dl);
        d4 = _mm256_mul_ps(d4, _mm256_set1_ps(y[ibl].d));

        /* ---- bias correction: -32 * bsums * scale, one term per 16-elem
         * sub-block, summed via madd against the shuffled per-row scales ---- */
        const __m256 dmin = _mm256_mul_ps(d4, _mm256_set1_ps(-32.0f));

        __m256i t1 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x[ibl].scales +  0))), shuff);
        __m256i t2 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x[ibl].scales + 16))), shuff);
        __m256i t3 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x[ibl].scales + 32))), shuff);
        __m256i t4 = _mm256_shuffle_epi8(_mm256_cvtepi8_epi16(_mm_loadu_si128((const __m128i *)(x[ibl].scales + 48))), shuff);

        __m256i s1 = _mm256_set_m128i(_mm256_extracti128_si256(t3, 0), _mm256_extracti128_si256(t1, 0));
        __m256i s2 = _mm256_set_m128i(_mm256_extracti128_si256(t3, 1), _mm256_extracti128_si256(t1, 1));
        __m256i s3 = _mm256_set_m128i(_mm256_extracti128_si256(t4, 0), _mm256_extracti128_si256(t2, 0));
        __m256i s4 = _mm256_set_m128i(_mm256_extracti128_si256(t4, 1), _mm256_extracti128_si256(t2, 1));

        const __m256i bsums = _mm256_loadu_si256((const __m256i *)y[ibl].bsums);
        __m256i sumi = _mm256_setzero_si256();
        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s1, _mm256_shuffle_epi32(bsums, 0x00)));
        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s2, _mm256_shuffle_epi32(bsums, 0x55)));
        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s3, _mm256_shuffle_epi32(bsums, 0xaa)));
        sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(s4, _mm256_shuffle_epi32(bsums, 0xff)));
        acc = _mm256_fmadd_ps(dmin, _mm256_cvtepi32_ps(sumi), acc);

        /* ---- main MAC: unsigned 6-bit codes (0..63) times signed Q8_K,
         * scaled per sub-block (8 groups of 32 values) ---- */
        const uint32_t *scales_u32 = (const uint32_t *)x[ibl].scales;
        const uint8_t *ql = x[ibl].ql;
        const uint8_t *qh = x[ibl].qh;
        const int8_t  *q8 = y[ibl].qs;

        for (int ib = 0; ib < 8; ib++) {
            /* 8 consecutive scale bytes = [row0..3 dl1, row0..3 dl2] for
             * this sub-block pair (matches the "scales[8*ib+k+{0,4}]"
             * packing used by dequantize_row_q6_K_R4 / repack_q6_k). */
            __m256i iscales = _mm256_cvtepi8_epi32(_mm_loadl_epi64((const __m128i *)(scales_u32 + 2 * ib)));
            __m256 scales_f = _mm256_mul_ps(d4, _mm256_cvtepi32_ps(iscales));

            __m256i lbits1 = _mm256_loadu_si256((const __m256i *)(ql + 0));
            __m256i lbits2 = _mm256_loadu_si256((const __m256i *)(ql + 32));
            __m256i hbits  = _mm256_loadu_si256((const __m256i *)qh);

            __m256i qx0 = _mm256_or_si256(_mm256_and_si256(lbits1, m4), _mm256_and_si256(m30, _mm256_slli_epi16(hbits, 4)));
            __m256i qx1 = _mm256_or_si256(_mm256_and_si256(lbits2, m4), _mm256_and_si256(m30, hbits));
            __m256i qx2 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits1, 4), m4), _mm256_and_si256(m30, _mm256_slli_epi16(hbits, 2)));
            __m256i qx3 = _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(lbits2, 4), m4), _mm256_and_si256(m30, _mm256_srli_epi16(hbits, 2)));

            __m256i yv = _mm256_loadu_si256((const __m256i *)q8);

            __m256i sumi1 = _mm256_add_epi16(_mm256_maddubs_epi16(qx0, _mm256_shuffle_epi32(yv, 0x00)),
                                              _mm256_maddubs_epi16(qx1, _mm256_shuffle_epi32(yv, 0x55)));
            __m256i sumi2 = _mm256_add_epi16(_mm256_maddubs_epi16(qx2, _mm256_shuffle_epi32(yv, 0xaa)),
                                              _mm256_maddubs_epi16(qx3, _mm256_shuffle_epi32(yv, 0xff)));
            __m256i sumi_ib = _mm256_add_epi32(_mm256_madd_epi16(m1, sumi1), _mm256_madd_epi16(m1, sumi2));
            acc = _mm256_fmadd_ps(scales_f, _mm256_cvtepi32_ps(sumi_ib), acc);

            ql += 64;
            qh += 32;
            q8 += 32;
        }
    }

    /* acc holds 8 lanes = [row0..3, row0..3] (both halves accumulated the
     * same 4 logical rows across different sub-block groups); fold down
     * to 4 floats. */
    const __m128 lo = _mm256_castps256_ps128(acc);
    const __m128 hi = _mm256_extractf128_ps(acc, 1);
    _mm_storeu_ps(out, _mm_add_ps(lo, hi));

#else
    /* Portable scalar fallback: direct per-element dequantize + multiply,
     * matching dequantize_row_q6_K_R4 exactly, computed once for all 4
     * rows in a single pass over each block group. */
    for (int k = 0; k < 4; k++) out[k] = 0.0f;

    for (int ibl = 0; ibl < nbl; ibl++) {
        const uint8_t *ql = x[ibl].ql;
        const uint8_t *qh = x[ibl].qh;
        const int8_t  *q8 = y[ibl].qs;
        const float q8d = y[ibl].d;

        for (int k = 0; k < 4; k++) {
            const float d = q8d * fp16_to_fp32_lookup(x[ibl].d[k]);
            const uint8_t *qlk = ql;
            const uint8_t *qhk = qh;
            const int8_t  *q8c = q8;
            int block_sum = 0;

            for (int ib = 0; ib < 8; ib++) {
                const int s0 = x[ibl].scales[8 * ib + k + 0];
                const int s1 = x[ibl].scales[8 * ib + k + 4];

                for (int i = 0; i < 4; i++) {
                    const uint8_t ql0 = qlk[4 * k + i +  0];
                    const uint8_t ql1 = qlk[4 * k + i + 16];
                    const uint8_t ql2 = qlk[4 * k + i + 32];
                    const uint8_t ql3 = qlk[4 * k + i + 48];
                    const uint8_t qh0 = qhk[4 * k + i +  0];
                    const uint8_t qh1 = qhk[4 * k + i + 16];

                    block_sum += s0 * (int)(((ql0 & 0xf) | ((qh0 << 4) & 0x30)) - 32) * q8c[i +  0];
                    block_sum += s0 * (int)(((ql0 >> 4)  | ((qh0 << 2) & 0x30)) - 32) * q8c[i +  8];
                    block_sum += s1 * (int)(((ql1 & 0xf) | ((qh1 << 4) & 0x30)) - 32) * q8c[i + 16];
                    block_sum += s1 * (int)(((ql1 >> 4)  | ((qh1 << 2) & 0x30)) - 32) * q8c[i + 24];
                    block_sum += s0 * (int)(((ql2 & 0xf) | ((qh0 >> 0) & 0x30)) - 32) * q8c[i +  4];
                    block_sum += s0 * (int)(((ql2 >> 4)  | ((qh0 >> 2) & 0x30)) - 32) * q8c[i + 12];
                    block_sum += s1 * (int)(((ql3 & 0xf) | ((qh1 >> 0) & 0x30)) - 32) * q8c[i + 20];
                    block_sum += s1 * (int)(((ql3 >> 4)  | ((qh1 >> 2) & 0x30)) - 32) * q8c[i + 28];
                }
                qlk += 64;
                qhk += 32;
                q8c += 32;
            }
            out[k] += d * (float)block_sum;
        }
    }
#endif
}

/* ---- vec_dot_q6_0_f32: Q6_0 weights * F32 activations (scalar) ---- */
float vec_dot_q6_0_f32(const void *src, const float *x, int n) {
    const block_q6_0 *blocks = (const block_q6_0 *)src;
    const int qk = 32;
    int nb = n / qk;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint8_t *qs = blocks[i].qs;
        const uint8_t *qh = blocks[i].qh;
        const float *xp = x + i * qk;

        for (int j = 0; j < qk / 2; ++j) {
            const uint8_t h = qh[j % (qk / 4)] >> (4 * (j / (qk / 4)));
            const int32_t x0 = ((qs[j] & 0x0F) | ((h << 4) & 0x30)) - 32;
            const int32_t x1 = ((qs[j] >> 4)  | ((h << 2) & 0x30)) - 32;
            sumf += xp[j] * x0 * d + xp[j + qk / 2] * x1 * d;
        }
    }
    return sumf;
}

/* ---- vec_dot_q6_0_q8_0: Q6_0 weights * Q8_0 activations ---- */
float vec_dot_q6_0_q8_0(const void *src_q6, const void *src_q8, int n) {
    const block_q6_0 *x = (const block_q6_0 *)src_q6;
    const block_q8_0 *y = (const block_q8_0 *)src_q8;
    const int qk = 32;
    int nb = n / qk;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d) * fp16_to_fp32_lookup(y[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const int8_t *q8 = y[i].qs;
        float block_sum = 0.0f;

        for (int j = 0; j < qk / 2; ++j) {
            const uint8_t h = qh[j % (qk / 4)] >> (4 * (j / (qk / 4)));
            const int32_t v0 = (qs[j] & 0x0F) | ((h << 4) & 0x30);
            const int32_t v1 = (qs[j] >> 4)  | ((h << 2) & 0x30);
            block_sum += (float)((int32_t)q8[j]       * (int32_t)(v0 - 32)) +
                         (float)((int32_t)q8[j + qk / 2] * (int32_t)(v1 - 32));
        }
        sumf += block_sum * d;
    }
    return sumf;
}

/* ================================================================
 * quantize_row_q8_0: quantize float32 -> Q8_0 blocks
 *
 * Adapted from llama.cpp's AVX quantize_row_q8_0.
 * ================================================================ */

void quantize_row_q8_0(const float *x, void *dst, int n) {
    block_q8_0 *y = (block_q8_0 *)dst;
    int nb = n / 32;

#ifdef PICOLM_AVX512
    { int i = 0;
    /* AVX-512: cvtps_epi32 -> cvtepi32_epi8 (16 i32 -> 16 i8 each).
     * Two calls per 32-element block, stored low+high. */
    for (; i + 1 < nb; i += 2) {
        __m512 v0 = _mm512_loadu_ps(x);
        __m512 v1 = _mm512_loadu_ps(x + 16);
        __m512 v2 = _mm512_loadu_ps(x + 32);
        __m512 v3 = _mm512_loadu_ps(x + 48);
        x += 64;

        __m512 maxAbs = _mm512_max_ps(_mm512_abs_ps(v0), _mm512_abs_ps(v1));
        float maxS = _mm512_reduce_max_ps(maxAbs);
        y[i].d = fp32_to_fp16(maxS / 127.0f);
        float id = (maxS != 0.0f) ? 127.0f / maxS : 0.0f;
        __m512 mul = _mm512_set1_ps(id);
        __m512i i0 = _mm512_cvtps_epi32(_mm512_mul_ps(v0, mul));
        __m512i i1 = _mm512_cvtps_epi32(_mm512_mul_ps(v1, mul));
        __m128i q0l = _mm512_cvtepi32_epi8(i0);  /* i32[0..15] -> i8[0..15] */
        __m128i q0h = _mm512_cvtepi32_epi8(i1);  /* i32[16..31] -> i8[16..31] */
        _mm_storeu_si128((__m128i *)(y[i].qs), q0l);
        _mm_storeu_si128((__m128i *)(y[i].qs + 16), q0h);

        maxAbs = _mm512_max_ps(_mm512_abs_ps(v2), _mm512_abs_ps(v3));
        float maxS2 = _mm512_reduce_max_ps(maxAbs);
        y[i+1].d = fp32_to_fp16(maxS2 / 127.0f);
        float id2 = (maxS2 != 0.0f) ? 127.0f / maxS2 : 0.0f;
        __m512 mul2 = _mm512_set1_ps(id2);
        __m512i i2 = _mm512_cvtps_epi32(_mm512_mul_ps(v2, mul2));
        __m512i i3 = _mm512_cvtps_epi32(_mm512_mul_ps(v3, mul2));
        __m128i q1l = _mm512_cvtepi32_epi8(i2);
        __m128i q1h = _mm512_cvtepi32_epi8(i3);
        _mm_storeu_si128((__m128i *)(y[i+1].qs), q1l);
        _mm_storeu_si128((__m128i *)(y[i+1].qs + 16), q1h);
    }
    for (; i < nb; i++) {
        float asmax = 0.0f;
        for (int j = 0; j < 32; j++) { float v = x[j]; if (v < 0) v = -v; if (v > asmax) asmax = v; }
        float d = asmax / 127.0f;
        y[i].d = fp32_to_fp16(d);
        float id = (asmax != 0.0f) ? 127.0f / asmax : 0.0f;
        for (int j = 0; j < 32; j++) {
            int v = (int)lroundf(x[j] * id);
            if (v > 127) v = 127;
            if (v < -127) v = -128;
            y[i].qs[j] = (int8_t)v;
        }
        x += 32;
    }
    } /* end AVX-512 block */
#elif defined(PICOLM_AVX2)
    /* AVX2: same as AVX but uses _mm256_permutevar8x32_epi32 for shuffle */
    for (int i = 0; i < nb; i++) {
        const __m256 signBit = _mm256_set1_ps(-0.0f);
        __m256 v0 = _mm256_loadu_ps(x);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += 32;

        __m256 maxAbs = _mm256_andnot_ps(signBit, v0);
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v1));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v2));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v3));
        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        float maxScalar = _mm_cvtss_f32(max4);

        float d = maxScalar / 127.0f;
        y[i].d = fp32_to_fp16(d);
        float id = (maxScalar != 0.0f) ? 127.0f / maxScalar : 0.0f;
        __m256 mul = _mm256_set1_ps(id);

        v0 = _mm256_mul_ps(v0, mul);
        v1 = _mm256_mul_ps(v1, mul);
        v2 = _mm256_mul_ps(v2, mul);
        v3 = _mm256_mul_ps(v3, mul);

        v0 = _mm256_round_ps(v0, _MM_ROUND_NEAREST);
        v1 = _mm256_round_ps(v1, _MM_ROUND_NEAREST);
        v2 = _mm256_round_ps(v2, _MM_ROUND_NEAREST);
        v3 = _mm256_round_ps(v3, _MM_ROUND_NEAREST);

        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);

        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        i0 = _mm256_permutevar8x32_epi32(i0, perm);
        _mm256_storeu_si256((__m256i *)y[i].qs, i0);
    }
#elif defined(PICOLM_AVX)
    for (int i = 0; i < nb; i++) {
        /* Compute max(abs(e)) for the block */
        const __m256 signBit = _mm256_set1_ps(-0.0f);
        __m256 v0 = _mm256_loadu_ps(x);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += 32;

        __m256 maxAbs = _mm256_andnot_ps(signBit, v0);
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v1));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v2));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v3));

        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        float maxScalar = _mm_cvtss_f32(max4);

        float d = maxScalar / 127.0f;
        y[i].d = fp32_to_fp16(d);
        float id = (maxScalar != 0.0f) ? 127.0f / maxScalar : 0.0f;
        __m256 mul = _mm256_set1_ps(id);

        v0 = _mm256_mul_ps(v0, mul);
        v1 = _mm256_mul_ps(v1, mul);
        v2 = _mm256_mul_ps(v2, mul);
        v3 = _mm256_mul_ps(v3, mul);

        v0 = _mm256_round_ps(v0, _MM_ROUND_NEAREST);
        v1 = _mm256_round_ps(v1, _MM_ROUND_NEAREST);
        v2 = _mm256_round_ps(v2, _MM_ROUND_NEAREST);
        v3 = _mm256_round_ps(v3, _MM_ROUND_NEAREST);

        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);

        /* int32 -> int16 -> int8 via packs (same as llama.cpp AVX path) */
        __m128i ni0 = _mm256_castsi256_si128(i0);
        __m128i ni1 = _mm256_extractf128_si256(i0, 1);
        __m128i ni2 = _mm256_castsi256_si128(i1);
        __m128i ni3 = _mm256_extractf128_si256(i1, 1);
        __m128i ni4 = _mm256_castsi256_si128(i2);
        __m128i ni5 = _mm256_extractf128_si256(i2, 1);
        __m128i ni6 = _mm256_castsi256_si128(i3);
        __m128i ni7 = _mm256_extractf128_si256(i3, 1);

        ni0 = _mm_packs_epi32(ni0, ni1);
        ni2 = _mm_packs_epi32(ni2, ni3);
        ni4 = _mm_packs_epi32(ni4, ni5);
        ni6 = _mm_packs_epi32(ni6, ni7);
        ni0 = _mm_packs_epi16(ni0, ni2);
        ni4 = _mm_packs_epi16(ni4, ni6);

        _mm_storeu_si128((__m128i *)(y[i].qs + 0), ni0);
        _mm_storeu_si128((__m128i *)(y[i].qs + 16), ni4);
    }
#elif defined(PICOLM_NEON)
    /* NEON quantize_row_q8_0: adapted from llama.cpp ARM impl */
    for (int i = 0; i < nb; i++) {
        float32x4_t srcv[8], asrcv[8], amaxv[8];
        for (int j = 0; j < 8; j++) srcv[j] = vld1q_f32(x + i*32 + 4*j);
        for (int j = 0; j < 8; j++) asrcv[j] = vabsq_f32(srcv[j]);
        for (int j = 0; j < 4; j++) amaxv[2*j] = vmaxq_f32(asrcv[2*j], asrcv[2*j+1]);
        for (int j = 0; j < 2; j++) amaxv[4*j] = vmaxq_f32(amaxv[4*j], amaxv[4*j+2]);
        for (int j = 0; j < 1; j++) amaxv[8*j] = vmaxq_f32(amaxv[8*j], amaxv[8*j+4]);
        const float amax = vmaxvq_f32(amaxv[0]);
        const float d = amax / 127.0f;
        y[i].d = fp32_to_fp16(d);
        const float id = amax > 0.0f ? 127.0f / amax : 0.0f;
        for (int j = 0; j < 8; j++) {
            const float32x4_t v = vmulq_n_f32(srcv[j], id);
            const int32x4_t vi = vcvtnq_s32_f32(v);
            y[i].qs[4*j+0] = (int8_t)vgetq_lane_s32(vi, 0);
            y[i].qs[4*j+1] = (int8_t)vgetq_lane_s32(vi, 1);
            y[i].qs[4*j+2] = (int8_t)vgetq_lane_s32(vi, 2);
            y[i].qs[4*j+3] = (int8_t)vgetq_lane_s32(vi, 3);
        }
    }
#elif defined(PICOLM_SSE2)
    for (int i = 0; i < nb; i++) {
        float maxAbs = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = x[j] < 0 ? -x[j] : x[j];
            if (a > maxAbs) maxAbs = a;
        }
        float d = maxAbs / 127.0f;
        y[i].d = fp32_to_fp16(d);
        float id = (maxAbs != 0.0f) ? 127.0f / maxAbs : 0.0f;
        for (int j = 0; j < 32; j++) {
            y[i].qs[j] = (int8_t)((int)(x[j] * id + (x[j] >= 0 ? 0.5f : -0.5f)));
        }
        x += 32;
    }
#else
    for (int i = 0; i < nb; i++) {
        float maxAbs = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = x[j] < 0 ? -x[j] : x[j];
            if (a > maxAbs) maxAbs = a;
        }
        float d = maxAbs / 127.0f;
        y[i].d = fp32_to_fp16(d);
        float id = (maxAbs != 0.0f) ? 127.0f / maxAbs : 0.0f;
        for (int j = 0; j < 32; j++) {
            y[i].qs[j] = (int8_t)((int)(x[j] * id + (x[j] >= 0 ? 0.5f : -0.5f)));
        }
        x += 32;
    }
#endif
}

/* Quantize one F32 row to Q8_2 blocks (Q8_0 + precomputed int16 sum).
 * The sum is used by Q4_0_R8 kernels to avoid a scalar loop over
 * activation bytes for the bias-correction term 8*sum(qs). */
void quantize_row_q8_2(const float *x, void *dst, int n) {
    block_q8_2 *y = (block_q8_2 *)dst;
    int nb = n / 32;

#ifdef PICOLM_AVX2
    for (int i = 0; i < nb; i++) {
        const __m256 signBit = _mm256_set1_ps(-0.0f);
        __m256 v0 = _mm256_loadu_ps(x);
        __m256 v1 = _mm256_loadu_ps(x + 8);
        __m256 v2 = _mm256_loadu_ps(x + 16);
        __m256 v3 = _mm256_loadu_ps(x + 24);
        x += 32;

        __m256 maxAbs = _mm256_andnot_ps(signBit, v0);
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v1));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v2));
        maxAbs = _mm256_max_ps(maxAbs, _mm256_andnot_ps(signBit, v3));
        __m128 max4 = _mm_max_ps(_mm256_extractf128_ps(maxAbs, 1), _mm256_castps256_ps128(maxAbs));
        max4 = _mm_max_ps(max4, _mm_movehl_ps(max4, max4));
        max4 = _mm_max_ss(max4, _mm_movehdup_ps(max4));
        float maxScalar = _mm_cvtss_f32(max4);

        float d = maxScalar / 127.0f;
        y[i].d = fp32_to_fp16(d);
        float id = (maxScalar != 0.0f) ? 127.0f / maxScalar : 0.0f;
        __m256 mul = _mm256_set1_ps(id);

        v0 = _mm256_mul_ps(v0, mul);
        v1 = _mm256_mul_ps(v1, mul);
        v2 = _mm256_mul_ps(v2, mul);
        v3 = _mm256_mul_ps(v3, mul);

        v0 = _mm256_round_ps(v0, _MM_ROUND_NEAREST);
        v1 = _mm256_round_ps(v1, _MM_ROUND_NEAREST);
        v2 = _mm256_round_ps(v2, _MM_ROUND_NEAREST);
        v3 = _mm256_round_ps(v3, _MM_ROUND_NEAREST);

        __m256i i0 = _mm256_cvtps_epi32(v0);
        __m256i i1 = _mm256_cvtps_epi32(v1);
        __m256i i2 = _mm256_cvtps_epi32(v2);
        __m256i i3 = _mm256_cvtps_epi32(v3);

        i0 = _mm256_packs_epi32(i0, i1);
        i2 = _mm256_packs_epi32(i2, i3);
        i0 = _mm256_packs_epi16(i0, i2);
        const __m256i perm = _mm256_setr_epi32(0, 4, 1, 5, 2, 6, 3, 7);
        i0 = _mm256_permutevar8x32_epi32(i0, perm);
        _mm256_storeu_si256((__m256i *)y[i].qs, i0);

        /* Compute signed sum of 32 int8 values using AVX2.
         * Split each 128-bit lane into even/odd bytes via shuffle,
         * sign-extend to int16, add pairs, reduce via madd_epi16+hadd. */
        {
            __m128i t0 = _mm_loadu_si128((const __m128i *)y[i].qs + 0);
            __m128i t1 = _mm_loadu_si128((const __m128i *)y[i].qs + 1);
            /* Interleave even and odd bytes: {0,2,4,6,1,3,5,7,...} ->
             * low 8 = bytes 0,2,4,6,8,10,12,14 (even positions)
             * high 8 = bytes 1,3,5,7,9,11,13,15 (odd positions) */
            __m128i even = _mm_shuffle_epi8(t0, _mm_set_epi8(15,13,11,9,7,5,3,1,14,12,10,8,6,4,2,0));
            __m128i odd  = _mm_shuffle_epi8(t0, _mm_set_epi8(14,12,10,8,6,4,2,0,15,13,11,9,7,5,3,1));
            __m128i s0 = _mm_madd_epi16(_mm_add_epi16(
                _mm_cvtepi8_epi16(even), _mm_cvtepi8_epi16(odd)), _mm_set1_epi16(1));
            even = _mm_shuffle_epi8(t1, _mm_set_epi8(15,13,11,9,7,5,3,1,14,12,10,8,6,4,2,0));
            odd  = _mm_shuffle_epi8(t1, _mm_set_epi8(14,12,10,8,6,4,2,0,15,13,11,9,7,5,3,1));
            __m128i s1 = _mm_madd_epi16(_mm_add_epi16(
                _mm_cvtepi8_epi16(even), _mm_cvtepi8_epi16(odd)), _mm_set1_epi16(1));
            __m128i s = _mm_add_epi32(s0, s1);
            s = _mm_hadd_epi32(s, s);
            s = _mm_hadd_epi32(s, s);
            y[i].s = (int16_t)_mm_cvtsi128_si32(s);
        }
    }
#else
    /* Scalar fallback */
    for (int i = 0; i < nb; i++) {
        float maxAbs = 0.0f;
        for (int j = 0; j < 32; j++) {
            float a = x[j] < 0 ? -x[j] : x[j];
            if (a > maxAbs) maxAbs = a;
        }
        float d = maxAbs / 127.0f;
        y[i].d = fp32_to_fp16(d);
        float id = (maxAbs != 0.0f) ? 127.0f / maxAbs : 0.0f;
        int asum = 0;
        for (int j = 0; j < 32; j++) {
            y[i].qs[j] = (int8_t)((int)(x[j] * id + (x[j] >= 0 ? 0.5f : -0.5f)));
            asum += (int)y[i].qs[j];
        }
        y[i].s = asum;
        x += 32;
    }
#endif
}

/* Quantize 4 rows of F32 activations into interleaved block_q8_0x4. */
void quantize_mat_q8_0x4(const float *x, void *dst, int n, int row_stride) {
    block_q8_0x4 *y = (block_q8_0x4 *)dst;
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        float srcv[4][32];
        float id[4];
        int is_zero[4];
        for (int r = 0; r < 4; r++) {
            const float *xr = x + r * row_stride + b * 32;
            float amax = 0.0f;
            for (int j = 0; j < 32; j++) {
                srcv[r][j] = xr[j];
                float a = xr[j] < 0 ? -xr[j] : xr[j];
                if (a > amax) amax = a;
            }
            /* An all-zero row (e.g. a batch-padding row) must produce an
             * exact zero delta and zero qs. The previous `id = 1e-30f`
             * fallback instead produced d = 1/id = 1e30, which overflows
             * FP16 to +Infinity; a later Infinity * 0 dequant/dot-product
             * multiply then yields NaN even though every real input was
             * zero. Handle it explicitly instead, matching the safe
             * pattern already used by quantize_row_q8_K() below. */
            is_zero[r] = (amax == 0.0f);
            id[r] = is_zero[r] ? 0.0f : 127.0f / amax;
            int8_t *q = y[b].qs + r * 32;
            for (int j = 0; j < 32; j++)
                /* nearbyintf (round-half-to-even under the default FP
                 * environment) matches the rounding used by the SIMD
                 * quantize_row_q8_0() paths (_MM_ROUND_NEAREST / NEON
                 * vcvtnq). Using roundf() here (round-half-away-from-zero)
                 * would occasionally quantize the exact same activation
                 * row to a different int8 value depending on whether it
                 * went through quantize_row_q8_0() or this function --
                 * a real, if rare, source of divergence between the
                 * GEMV and GEMM code paths for identical inputs. */
                q[j] = is_zero[r] ? 0 : (int8_t)(srcv[r][j] * id[r] + (srcv[r][j] * id[r] >= 0 ? 0.5f : -0.5f));
        }
        /* Store scales as FP16 */
        for (int r = 0; r < 4; r++)
            y[b].d[r] = is_zero[r] ? 0 : fp32_to_fp16(1.0f / id[r]);
    }
}


/* ================================================================
 * quantize_row_q8_K: quantize float32 -> Q8_K blocks
 * Used for intermediate quantization in Q4_K/Q6_K matmul
 * Adapted from llama.cpp's quantize_row_q8_K_ref
 */
void quantize_row_q8_K(const float *x, void *dst, int n) {
    block_q8_K *y = (block_q8_K *)dst;
    int nb = n / 256;

    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * 256;
        float amax = 0.0f;
#if defined(PICOLM_AVX)
        {   /* branchless max |x|: same value as the scalar scan (NaN lanes are ignored by max_ps(ax, vm)) */
            const __m256 sgn = _mm256_set1_ps(-0.0f);
            __m256 vm = _mm256_setzero_ps();
            for (int j = 0; j < 256; j += 8)
                vm = _mm256_max_ps(_mm256_andnot_ps(sgn, _mm256_loadu_ps(xb + j)), vm);
            __m128 h = _mm_max_ps(_mm256_castps256_ps128(vm), _mm256_extractf128_ps(vm, 1));
            h = _mm_max_ps(h, _mm_movehl_ps(h, h));
            h = _mm_max_ss(h, _mm_shuffle_ps(h, h, 1));
            amax = _mm_cvtss_f32(h);
        }
#else
        for (int j = 0; j < 256; ++j) {
            float ax = xb[j] < 0 ? -xb[j] : xb[j];
            if (ax > amax) amax = ax;
        }
#endif
        if (amax == 0.0f) {
            /* All activations zero: set zero scale/qs/bsums to avoid inf/NaN */
            y[i].d = 0.0f;
            memset(y[i].qs, 0, 256);
            memset(y[i].bsums, 0, 16 * sizeof(int16_t));
            continue;
        }
        float id = 127.0f / amax;
        y[i].d = 1.0f / id;
        
#ifdef PICOLM_NEON
        for (int j = 0; j < 256; j += 8) {
            float32x4_t v0 = vld1q_f32(xb + j);
            float32x4_t v1 = vld1q_f32(xb + j + 4);
            int32x4_t vi0 = vcvtnq_s32_f32(vmulq_n_f32(v0, id));
            int32x4_t vi1 = vcvtnq_s32_f32(vmulq_n_f32(v1, id));
            int16x4_t s0 = vmovn_s32(vi0);
            int16x4_t s1 = vmovn_s32(vi1);
            int16x8_t s8 = vcombine_s16(s0, s1);
            int8x8_t qi = vmovn_s16(s8);
            vst1_s8(y[i].qs + j, qi);
        }
#elif defined(PICOLM_AVX)
        const __m256 v_id = _mm256_set1_ps(id);
        for (int j = 0; j < 256; j += 32) {
            __m256 v0 = _mm256_loadu_ps(xb + j + 0);
            __m256 v1 = _mm256_loadu_ps(xb + j + 8);
            __m256 v2 = _mm256_loadu_ps(xb + j + 16);
            __m256 v3 = _mm256_loadu_ps(xb + j + 24);
            __m256i i0 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v0, v_id), _MM_ROUND_NEAREST));
            __m256i i1 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v1, v_id), _MM_ROUND_NEAREST));
            __m256i i2 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v2, v_id), _MM_ROUND_NEAREST));
            __m256i i3 = _mm256_cvtps_epi32(_mm256_round_ps(_mm256_mul_ps(v3, v_id), _MM_ROUND_NEAREST));
            __m128i p0 = _mm256_castsi256_si128(i0);
            __m128i p1 = _mm256_extractf128_si256(i0, 1);
            __m128i p2 = _mm256_castsi256_si128(i1);
            __m128i p3 = _mm256_extractf128_si256(i1, 1);
            p0 = _mm_packs_epi32(p0, p1);
            p2 = _mm_packs_epi32(p2, p3);
            p0 = _mm_packs_epi16(p0, p2);
            _mm_storeu_si128((__m128i *)(y[i].qs + j), p0);
            /* Next 16 */
            p0 = _mm256_castsi256_si128(i2);
            p1 = _mm256_extractf128_si256(i2, 1);
            p2 = _mm256_castsi256_si128(i3);
            p3 = _mm256_extractf128_si256(i3, 1);
            p0 = _mm_packs_epi32(p0, p1);
            p2 = _mm_packs_epi32(p2, p3);
            p0 = _mm_packs_epi16(p0, p2);
            _mm_storeu_si128((__m128i *)(y[i].qs + j + 16), p0);
        }
#else
        for (int j = 0; j < 256; j++) {
            y[i].qs[j] = (int8_t)((int)(xb[j] * id + (xb[j] >= 0 ? 0.5f : -0.5f)));
        }
#endif

        /* Compute bsums: sum of quants in groups of 16 */
#if defined(PICOLM_AVX2)
        {
            const __m256i ones = _mm256_set1_epi16(1);
            for (int j = 0; j < 16; ++j) {
                __m128i qs = _mm_loadu_si128((const __m128i*)(y[i].qs + j * 16));
                __m256i qs16 = _mm256_cvtepi8_epi16(qs);  /* 16 int8 -> 16 int16 (sign-extended) */
                __m256i s0 = _mm256_madd_epi16(qs16, ones);
                /* Horizontal sum of 16 int32 -> single int32 */
                __m128i s128 = _mm_add_epi32(_mm256_castsi256_si128(s0), _mm256_extractf128_si256(s0, 1));
                s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x1B));
                s128 = _mm_add_epi32(s128, _mm_shuffle_epi32(s128, 0x4E));
                y[i].bsums[j] = (int16_t)_mm_cvtsi128_si32(s128);
            }
        }
#elif defined(PICOLM_AVX)
        {
            const __m128i ones = _mm_set1_epi16(1);
            for (int j = 0; j < 16; ++j) {
                __m128i qs = _mm_loadu_si128((const __m128i*)(y[i].qs + j * 16));
                /* Sign-extend low 8 bytes -> 8 int16, then high 8 bytes -> 8 int16 */
                __m128i lo = _mm_cvtepi8_epi16(qs);          /* sign-extend bytes 0-7 */
                __m128i hi = _mm_cvtepi8_epi16(_mm_bsrli_si128(qs, 8));  /* sign-extend bytes 8-15 */
                __m128i s0 = _mm_madd_epi16(lo, ones);
                __m128i s1 = _mm_madd_epi16(hi, ones);
                s0 = _mm_add_epi32(s0, s1);
                s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, 0x1B));
                s0 = _mm_add_epi32(s0, _mm_shuffle_epi32(s0, 0x4E));
                y[i].bsums[j] = (int16_t)_mm_cvtsi128_si32(s0);
            }
        }
#else
        for (int j = 0; j < 16; ++j) {
            int sum = 0;
            for (int ii = 0; ii < 16; ++ii) {
                sum += y[i].qs[j * 16 + ii];
            }
            y[i].bsums[j] = (int16_t)sum;
        }
#endif
    }
}

/* ================================================================ */
#ifdef PICOLM_AVX2
/* Q2_K scale shuffle table for AVX2.
 * The pattern is identical for both chunks (j=0 and j=1) since scales[j]
 * holds 8 local scale int16s duplicated across both 128-bit lanes.
 * For shift s: low 8 lanes need scale 2s (bytes 4s,4s+1),
 * high 8 lanes need scale 2s+1 (bytes 4s+2,4s+3).
 * Matches llama.cpp's get_scale_shuffle_q3k (128 bytes, 4 entries). */
static inline __m256i get_scale_shuffle_q2k(int shift) {
    #ifdef _MSC_VER
    static const __declspec(align(32)) uint8_t k_shuffle[128] = {
#else
    static const uint8_t k_shuffle[128] __attribute__((aligned(32))) = {
#endif
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,  2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,  6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13, 14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    };
    return _mm256_loadu_si256((const __m256i*)k_shuffle + shift);
}
#endif

/* GCC 4.2.1 (Mac OS X 10.6) ICEs when _mm_maddubs_epi16 and _mm_cvtepi32_ps
 * appear in the same function. Split the SSE4.1 conversion into a separate
 * inline to avoid the compiler bug. */
#if defined(PICOLM_SSSE3) && defined(__SSE4_1__) && \
    defined(__GNUC__) && __GNUC__ == 4 && __GNUC_MINOR__ <= 2
static PICOLM_NOINLINE __m128 ssse3_cvtepi32_ps(__m128i a) {
    return _mm_cvtepi32_ps(a);
}
static PICOLM_NOINLINE __m128 ssse3_cvtepi32_ps_add(__m128i a, __m128i b) {
    return _mm_add_ps(_mm_cvtepi32_ps(a), _mm_cvtepi32_ps(b));
}
/* Q1_0 SSSE3 block: expand 32 sign bits into sign masks, maddubs with Q8_0,
 * reduce to int32 sum. Returned as int32x4 to avoid _mm_cvtepi32_ps in the
 * caller (which would ICE with _mm_maddubs_epi16 in the same function). */
static PICOLM_NOINLINE __m128i ssse3_q1_block(const uint32_t *qs32, int qs_off,
        const int8_t *qy_base, const __m128i byte_shuf,
        const __m128i bit_masks, const __m128i zero,
        const __m128i ones_8, const __m128i ones_16) {
    __m128i qs16 = _mm_cvtsi32_si128((int)qs32[qs_off / 4]);
    __m128i rep_lo = _mm_shufflelo_epi16(qs16, 0);
    __m128i sm0 = _mm_cmpeq_epi8(
        _mm_and_si128(_mm_shuffle_epi8(rep_lo, byte_shuf), bit_masks), zero);
    __m128i rep_hi = _mm_shufflelo_epi16(qs16, 0x11);
    __m128i sm1 = _mm_cmpeq_epi8(
        _mm_and_si128(_mm_shuffle_epi8(rep_hi, byte_shuf), bit_masks), zero);
    __m128i qy0 = _mm_loadu_si128((const __m128i *)qy_base);
    __m128i qy1 = _mm_loadu_si128((const __m128i *)(qy_base + 16));
    __m128i sy0 = _mm_sub_epi8(_mm_xor_si128(qy0, sm0), sm0);
    __m128i sy1 = _mm_sub_epi8(_mm_xor_si128(qy1, sm1), sm1);
    __m128i sum_0 = _mm_madd_epi16(_mm_maddubs_epi16(ones_8, sy0), ones_16);
    __m128i sum_1 = _mm_madd_epi16(_mm_maddubs_epi16(ones_8, sy1), ones_16);
    return _mm_add_epi32(sum_0, sum_1);
}
#endif

/* vec_dot_q4_K_q8_K: int8 MAC for Q4_K weights * Q8_K input
 * Adapted from llama.cpp's ggml_vec_dot_q4_K_q8_K (AVX2, AVX1, NEON, scalar)
 * The key optimization: nibble extraction to int8, int8 MAC with
 * per-subblock scale factors, only 8 final float ops per block.
 */
float vec_dot_q4_K_q8_K(const void *src_q4, const void *src_q8, int n) {
    const block_q4_K *x = (const block_q4_K *)src_q4;
    const block_q8_K *y = (const block_q8_K *)src_q8;
    int nb = n / 256;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;

    uint32_t utmp[4];

#ifdef PICOLM_AVX2
    /* AVX2 path: 256-bit SIMD nibble extraction + maddubs_epi16 */
    const __m256i m4 = _mm256_set1_epi8(0xF);
    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const float dmin = -y[i].d * fp16_to_fp32_lookup(x[i].dmin);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t *q4 = x[i].qs;
        const int8_t  *q8 = y[i].qs;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));

        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales256 = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);

        static const uint8_t k_shuffle[256] = {
             0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
             2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
             4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
             6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
             8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
            10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
            12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
            14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
        };
        __m256i sumi = _mm256_setzero_si256();
        for (int j = 0; j < 4; ++j) {
            const __m256i scale_l = _mm256_shuffle_epi8(scales256,
                _mm256_loadu_si256((const __m256i*)k_shuffle + 2*j));
            const __m256i scale_h = _mm256_shuffle_epi8(scales256,
                _mm256_loadu_si256((const __m256i*)k_shuffle + 2*j+1));

            const __m256i q4bits = _mm256_loadu_si256((const __m256i*)q4); q4 += 32;
            const __m256i q4l = _mm256_and_si256(q4bits, m4);
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

            const __m256i q8l = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
            p16l = _mm256_madd_epi16(scale_l, p16l);

            const __m256i q8h = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
            p16h = _mm256_madd_epi16(scale_h, p16h);

            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
        }

        __m256 vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    __m128 res = _mm256_extractf128_ps(acc, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(acc));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));

    return _mm_cvtss_f32(res) + _mm_cvtss_f32(acc_m);

#elif defined(PICOLM_AVX)
    /* AVX1 path: 128-bit integer + 256-bit float accumulation */
    const __m128i m4_128 = _mm_set1_epi8(0xF);
    const __m128i m2 = _mm_set1_epi8(0x2);
    __m256 acc = _mm256_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const float dmin = -y[i].d * fp16_to_fp32_lookup(x[i].dmin);

        const uint8_t *q4 = x[i].qs;
        const int8_t  *q8 = y[i].qs;

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m128i utmps = _mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]);
        const __m128i scales128 = _mm_unpacklo_epi8(utmps, _mm_setzero_si128());
        const __m128i mins128 = _mm_unpacklo_epi8(_mm_unpackhi_epi64(utmps, utmps), _mm_setzero_si128());

        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)&y[i].bsums[0]);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)&y[i].bsums[8]);
        const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
        const __m128i prod = _mm_madd_epi16(mins128, q8s);
#if defined(__GNUC__) && __GNUC__ == 4 && __GNUC_MINOR__ <= 2
        acc_m = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(dmin), ssse3_cvtepi32_ps(prod)), acc_m);
#else
        acc_m = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod)), acc_m);
#endif

        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        __m128i shuffle = _mm_set1_epi16(0x0100);
        for (int j = 0; j < 4; ++j) {
            const __m128i scale_l = _mm_shuffle_epi8(scales128, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i scale_h = _mm_shuffle_epi8(scales128, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);

            __m128i q4bits = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4l_0 = _mm_and_si128(q4bits, m4_128);
            const __m128i q4h_0 = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4_128);
            q4bits = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4l_1 = _mm_and_si128(q4bits, m4_128);
            const __m128i q4h_1 = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4_128);

            const __m128i q8l_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16l = _mm_maddubs_epi16(q4l_0, q8l_0);
            p16l = _mm_madd_epi16(scale_l, p16l);
            sumi_0 = _mm_add_epi32(sumi_0, p16l);
            const __m128i q8l_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            p16l = _mm_maddubs_epi16(q4l_1, q8l_1);
            p16l = _mm_madd_epi16(scale_l, p16l);
            sumi_1 = _mm_add_epi32(sumi_1, p16l);

            const __m128i q8h_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16h = _mm_maddubs_epi16(q4h_0, q8h_0);
            p16h = _mm_madd_epi16(scale_h, p16h);
            sumi_0 = _mm_add_epi32(sumi_0, p16h);
            const __m128i q8h_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            p16h = _mm_maddubs_epi16(q4h_1, q8h_1);
            p16h = _mm_madd_epi16(scale_h, p16h);
            sumi_1 = _mm_add_epi32(sumi_1, p16h);
        }

        __m256 vd = _mm256_set1_ps(d);
        __m256i sumi = _mm256_insertf128_si256(_mm256_castsi128_si256(sumi_0), sumi_1, 1);
        acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);
    }

    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));

    __m128 res = _mm256_extractf128_ps(acc, 1);
    res = _mm_add_ps(res, _mm256_castps256_ps128(acc));
    res = _mm_add_ps(res, _mm_movehl_ps(res, res));
    res = _mm_add_ss(res, _mm_movehdup_ps(res));

    return _mm_cvtss_f32(res) + _mm_cvtss_f32(acc_m);

#elif defined(PICOLM_SSSE3)
    /* SSSE3/SSE3 path: 128-bit integer + 128-bit float accumulation.
     * Uses pmaddubsw (_mm_maddubs_epi16) for signed int8 MAC.
     * Same algorithm as AVX1 path but with SSE registers throughout. */
    const __m128i m4_128 = _mm_set1_epi8(0xF);
    const __m128i m2 = _mm_set1_epi8(0x2);
    __m128 acc = _mm_setzero_ps();
    __m128 acc_m = _mm_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const float dmin = -y[i].d * fp16_to_fp32_lookup(x[i].dmin);

        const uint8_t *q4 = x[i].qs;
        const int8_t  *q8 = y[i].qs;

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m128i utmps = _mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]);
        const __m128i scales128 = _mm_unpacklo_epi8(utmps, _mm_setzero_si128());
        const __m128i mins128 = _mm_unpacklo_epi8(_mm_unpackhi_epi64(utmps, utmps), _mm_setzero_si128());

        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)&y[i].bsums[0]);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)&y[i].bsums[8]);
        const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
        const __m128i prod = _mm_madd_epi16(mins128, q8s);
#if defined(__GNUC__) && __GNUC__ == 4 && __GNUC_MINOR__ <= 2
        acc_m = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(dmin), ssse3_cvtepi32_ps(prod)), acc_m);
#else
        acc_m = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod)), acc_m);
#endif

        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        __m128i shuffle = _mm_set1_epi16(0x0100);
        for (int j = 0; j < 4; ++j) {
            const __m128i scale_l = _mm_shuffle_epi8(scales128, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i scale_h = _mm_shuffle_epi8(scales128, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);

            __m128i q4bits = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4l_0 = _mm_and_si128(q4bits, m4_128);
            const __m128i q4h_0 = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4_128);
            q4bits = _mm_loadu_si128((const __m128i*)q4); q4 += 16;
            const __m128i q4l_1 = _mm_and_si128(q4bits, m4_128);
            const __m128i q4h_1 = _mm_and_si128(_mm_srli_epi16(q4bits, 4), m4_128);

            const __m128i q8l_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16l = _mm_maddubs_epi16(q4l_0, q8l_0);
            p16l = _mm_madd_epi16(scale_l, p16l);
            sumi_0 = _mm_add_epi32(sumi_0, p16l);
            const __m128i q8l_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            p16l = _mm_maddubs_epi16(q4l_1, q8l_1);
            p16l = _mm_madd_epi16(scale_l, p16l);
            sumi_1 = _mm_add_epi32(sumi_1, p16l);

            const __m128i q8h_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16h = _mm_maddubs_epi16(q4h_0, q8h_0);
            p16h = _mm_madd_epi16(scale_h, p16h);
            sumi_0 = _mm_add_epi32(sumi_0, p16h);
            const __m128i q8h_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            p16h = _mm_maddubs_epi16(q4h_1, q8h_1);
            p16h = _mm_madd_epi16(scale_h, p16h);
            sumi_1 = _mm_add_epi32(sumi_1, p16h);
        }

        const __m128 vd = _mm_set1_ps(d);
#if defined(__GNUC__) && __GNUC__ == 4 && __GNUC_MINOR__ <= 2
        __m128 sf = ssse3_cvtepi32_ps_add(sumi_0, sumi_1);
#else
        __m128 sf = _mm_add_ps(_mm_cvtepi32_ps(sumi_0), _mm_cvtepi32_ps(sumi_1));
#endif
        acc = _mm_add_ps(acc, _mm_mul_ps(vd, sf));
    }

    acc_m = _mm_add_ps(acc_m, acc);
    acc_m = _mm_add_ps(acc_m, _mm_movehl_ps(acc_m, acc_m));
    acc_m = _mm_add_ss(acc_m, _mm_movehdup_ps(acc_m));
    return _mm_cvtss_f32(acc_m);

#elif defined(PICOLM_I8MM)
    /* I8MM: vmmlaq_s32 for 16x int8 MAC -> 4x int32 lanes per call.
     * Q4_K has 8 sub-blocks of 32 values each (256 total).
     * Each sub-block has its own 6-bit scale factor.
     *
     * Layout: qs[0..127] (128 bytes = 256 nibbles).
     * Scalar extraction: for j=0..3, read qs[j*32..j*32+31] (32 bytes):
     *   low nibbles  (32 values) -> sub-block j*2
     *   high nibbles (32 values) -> sub-block j*2+1
     * Each sub-block pairs with 32 consecutive Q8_K values.
     *
     * vmmlaq_s32 processes 16 int8 x int8 -> 4 int32 lanes.
     * Lanes 0 and 3 each accumulate an 8-element dot product.
     * For 32 values, need 2 vmmlaq calls (16+16). */
    const uint8x16_t m4 = vdupq_n_u8(0x0F);

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const uint8_t *q4 = x[i].qs;
        const int8_t  *q8 = y[i].qs;

        /* Decode 6-bit scales and mins from packed 12 bytes */
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const uint8_t *scales8 = (const uint8_t *)&utmp[0];
        const uint8_t *mins8   = (const uint8_t *)&utmp[2];

        /* Compute dmin * sum(bsums * mins) for bias correction */
        int sumi = 0;
        for (int j = 0; j < 16; j++) sumi += y[i].bsums[j] * (int)mins8[j / 2];

        const float d    = fp16_to_fp32_lookup(x[i].d) * y[i].d;
        const float dmin = fp16_to_fp32_lookup(x[i].dmin) * y[i].d;

        int32_t sub_sums[8] = {0};

        /* Process 4 groups of 32 bytes (64 nibbles = 32 low + 32 high) */
        for (int j = 0; j < 4; j++) {
            /* Load 32 Q4_K bytes -> 64 nibbles: 32 low + 32 high */
            const uint8x16_t q4a = vld1q_u8(q4);
            const uint8x16_t q4b = vld1q_u8(q4 + 16);
            q4 += 32;

            const int8x16_t q4lo_a = vreinterpretq_s8_u8(vandq_u8(q4a, m4));
            const int8x16_t q4lo_b = vreinterpretq_s8_u8(vandq_u8(q4b, m4));
            const int8x16_t q4hi_a = vreinterpretq_s8_u8(vshrq_n_u8(q4a, 4));
            const int8x16_t q4hi_b = vreinterpretq_s8_u8(vshrq_n_u8(q4b, 4));

            /* Sub-block j*2: low nibbles (32 values) vs q8[32*j*2 .. 32*j*2+31]
             * vmmlaq_s32 = smmla (matrix multiply). result[0]=dot_lo, [3]=dot_hi.
             * Use lanes 0+3 only (lanes 1+2 are cross terms). */
            int sb_lo = j * 2;
            const int8x16_t q8a = vld1q_s8(q8); q8 += 16;
            const int8x16_t q8b = vld1q_s8(q8); q8 += 16;
            int32x4_t s0 = vmmlaq_s32(vdupq_n_s32(0), q4lo_a, q8a);
            int32x4_t s1 = vmmlaq_s32(vdupq_n_s32(0), q4lo_b, q8b);
            int32x4_t sl = vaddq_s32(s0, s1);
            sub_sums[sb_lo] += (vgetq_lane_s32(sl, 0) + vgetq_lane_s32(sl, 3)) * scales8[sb_lo];

            /* Sub-block j*2+1: high nibbles (32 values) vs q8[32*(j*2+1) .. 32*(j*2+1)+31] */
            int sb_hi = j * 2 + 1;
            const int8x16_t q8c = vld1q_s8(q8); q8 += 16;
            const int8x16_t q8d = vld1q_s8(q8); q8 += 16;
            int32x4_t s2 = vmmlaq_s32(vdupq_n_s32(0), q4hi_a, q8c);
            int32x4_t s3 = vmmlaq_s32(vdupq_n_s32(0), q4hi_b, q8d);
            int32x4_t sh = vaddq_s32(s2, s3);
            sub_sums[sb_hi] += (vgetq_lane_s32(sh, 0) + vgetq_lane_s32(sh, 3)) * scales8[sb_hi];
        }

        /* Sum all 8 sub-block contributions */
        int32_t total = 0;
        for (int j = 0; j < 8; j++) total += sub_sums[j];

        sumf += d * (float)total - dmin * (float)sumi;
    }
    return sumf;

#elif defined(PICOLM_NEON)
    {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const uint8_t *q4 = x[i].qs;
        const int8_t  *q8 = y[i].qs;
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        { const uint32_t uaux = utmp[1] & kmask1; utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4); utmp[2] = uaux; }
        utmp[0] &= kmask1;
        const uint8_t *scales8 = (const uint8_t *)&utmp[0];
        const uint8_t *mins8 = (const uint8_t *)&utmp[2];
        int sumi = 0;
        for (int j = 0; j < 16; j++) sumi += y[i].bsums[j] * (int)mins8[j / 2];
        const float d = fp16_to_fp32_lookup(x[i].d) * y[i].d;
        const float dmin = fp16_to_fp32_lookup(x[i].dmin) * y[i].d;
        int32_t sub_sums[8] = {0};
        for (int j = 0; j < 4; j++) {
            const uint8x16_t q4a = vld1q_u8(q4);
            const uint8x16_t q4b = vld1q_u8(q4 + 16);
            q4 += 32;
            const int8x16_t q4lo_a = vreinterpretq_s8_u8(vandq_u8(q4a, m4));
            const int8x16_t q4lo_b = vreinterpretq_s8_u8(vandq_u8(q4b, m4));
            const int8x16_t q4hi_a = vreinterpretq_s8_u8(vshrq_n_u8(q4a, 4));
            const int8x16_t q4hi_b = vreinterpretq_s8_u8(vshrq_n_u8(q4b, 4));
            {
                const int8x16_t q8a = vld1q_s8(q8); q8 += 16;
                const int8x16_t q8b = vld1q_s8(q8); q8 += 16;
                int16x8_t p0 = vmull_s8(vget_low_s8(q4lo_a), vget_low_s8(q8a));
                int16x8_t p1 = vmull_s8(vget_high_s8(q4lo_a), vget_high_s8(q8a));
                int16x8_t p2 = vmull_s8(vget_low_s8(q4lo_b), vget_low_s8(q8b));
                int16x8_t p3 = vmull_s8(vget_high_s8(q4lo_b), vget_high_s8(q8b));
                int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)), vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                sub_sums[j*2] += vaddvq_s32(s) * (int)scales8[j*2];
            }
            {
                const int8x16_t q8c = vld1q_s8(q8); q8 += 16;
                const int8x16_t q8d = vld1q_s8(q8); q8 += 16;
                int16x8_t p0 = vmull_s8(vget_low_s8(q4hi_a), vget_low_s8(q8c));
                int16x8_t p1 = vmull_s8(vget_high_s8(q4hi_a), vget_high_s8(q8c));
                int16x8_t p2 = vmull_s8(vget_low_s8(q4hi_b), vget_low_s8(q8d));
                int16x8_t p3 = vmull_s8(vget_high_s8(q4hi_b), vget_high_s8(q8d));
                int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)), vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                sub_sums[j*2+1] += vaddvq_s32(s) * (int)scales8[j*2+1];
            }
        }
        int32_t total = 0;
        for (int j = 0; j < 8; j++) total += sub_sums[j];
        sumf += d * (float)total - dmin * (float)sumi;
    }
    return sumf;
}

#else
    /* Scalar fallback: nibble extraction + int8 MAC */
    /* Used on x86 without AVX or NEON without I8MM */
    const uint8_t *scales = (const uint8_t *)&utmp[0];
    const uint8_t *mins   = (const uint8_t *)&utmp[2];
    int8_t  aux8[256];
    int16_t aux16[8];
    float   sums[8] = {0};
    int32_t aux32[8];

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const uint8_t *q4 = x[i].qs;
        const int8_t  *q8 = y[i].qs;

        int8_t *a = aux8;
        for (int j = 0; j < 4; j++) {
            for (int l = 0; l < 32; l++) a[l] = (int8_t)(q4[l] & 0xF);
            a += 32;
            for (int l = 0; l < 32; l++) a[l] = (int8_t)(q4[l] >> 4);
            a += 32;
            q4 += 32;
        }

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        int sumi = 0;
        for (int j = 0; j < 16; j++) sumi += y[i].bsums[j] * (int)mins[j / 2];

        memset(aux32, 0, sizeof(aux32));
        a = aux8;
        int is = 0;
        for (int j = 0; j < 8; j++) {
            int32_t scale = (int32_t)scales[is++];
            for (int l = 0; l < 8; l++) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; l++) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; l++) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; l++) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; l++) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; l++) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
            for (int l = 0; l < 8; l++) aux16[l] = q8[l] * a[l];
            for (int l = 0; l < 8; l++) aux32[l] += scale * aux16[l];
            q8 += 8; a += 8;
        }

        const float d = fp16_to_fp32_lookup(x[i].d) * y[i].d;
        for (int l = 0; l < 8; l++) sums[l] += d * (float)aux32[l];

        const float dmin = fp16_to_fp32_lookup(x[i].dmin) * y[i].d;
        sumf -= dmin * (float)sumi;
    }
    for (int l = 0; l < 8; l++) sumf += sums[l];
    return sumf;
#endif
}

/* ================================================================
 * vec_dot_q8_0_q8_0: int8 MAC for two Q8_0 vectors
 *
 * Three tiers (mirrors llama.cpp/llamafile approach):
 *   AVX2: 256-bit int8 MAC via _mm256_maddubs_epi16, 32 pairs/block
 *   AVX:  128-bit int8 MAC via _mm_maddubs_epi16, 256-bit float accum
 *   SSE2: 128-bit int8 MAC, scalar float accum
 * ================================================================ */

/* mul_sum_i8_pairs_avx512 is now defined in quant.h (shared with tensor.c) */

#if defined(PICOLM_AVX2) || defined(PICOLM_AVX) || defined(PICOLM_SSSE3)
static inline __m128i mul_sum_i8_pairs_sse(const __m128i x, const __m128i y) {
    __m128i ax = _mm_sign_epi8(x, x);
    __m128i sy = _mm_sign_epi8(y, x);
    __m128i dot = _mm_maddubs_epi16(ax, sy);
    __m128i ones = _mm_set1_epi16(1);
    return _mm_madd_epi16(ones, dot);
}
#endif

#if defined(PICOLM_AVX2)
/* AVX2-only helpers */
static inline __m256i mul_sum_i8_pairs_avx2(const __m256i x, const __m256i y) {
    __m256i ax = _mm256_sign_epi8(x, x);
    __m256i sy = _mm256_sign_epi8(y, x);
    __m256i dot = _mm256_maddubs_epi16(ax, sy);
    __m256i ones = _mm256_set1_epi16(1);
    return _mm256_madd_epi16(ones, dot);
}

static inline __m256 sum_i16_pairs_float(const __m256i x) {
    const __m256i ones = _mm256_set1_epi16(1);
    return _mm256_cvtepi32_ps(_mm256_madd_epi16(ones, x));
}

static inline __m256i bytes_from_nibbles_32(const uint8_t *qs) {
    const __m128i tmp = _mm_loadu_si128((const __m128i *)qs);
    __m256i bytes = _mm256_set_m128i(_mm_srli_epi16(tmp, 4), tmp);
    return _mm256_and_si256(bytes, _mm256_set1_epi8(0xF));
}

/* Expand 32 bits into a 256-bit vector of 0x00 or 0xFF per byte.
 * Each input byte contains 8 sign bits; output has 32 bytes (4 lanes of 8).
 * Adapted from llama.cpp bytes_from_bits_32. */
static inline __m256i bytes_from_bits_32(const uint8_t *x) {
    uint32_t x32;
    memcpy(&x32, x, sizeof(uint32_t));
    const __m256i shuf_mask = _mm256_set_epi64x(
            0x0303030303030303ULL, 0x0202020202020202ULL,
            0x0101010101010101ULL, 0x0000000000000000ULL);
    __m256i bytes = _mm256_shuffle_epi8(_mm256_set1_epi32((int)x32), shuf_mask);
    const __m256i bit_mask = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeULL);
    bytes = _mm256_or_si256(bytes, bit_mask);
    return _mm256_cmpeq_epi8(bytes, _mm256_set1_epi64x(-1));
}

static inline __m256 mul_sum_i8_pairs_float(const __m256i x, const __m256i y) {
    const __m256i ax = _mm256_sign_epi8(x, x);
    const __m256i sy = _mm256_sign_epi8(y, x);
    const __m256i dot = _mm256_maddubs_epi16(ax, sy);
    return sum_i16_pairs_float(dot);
}
#elif defined(PICOLM_AVX)
/* AVX-only helpers (no AVX2 intrinsics) */
static inline __m256 sum_i16_pairs_float(const __m128i xh, const __m128i xl) {
    const __m128i ones = _mm_set1_epi16(1);
    const __m128i sh = _mm_madd_epi16(ones, xh);
    const __m128i sl = _mm_madd_epi16(ones, xl);
    return _mm256_cvtepi32_ps(_mm256_set_m128i(sh, sl));
}

static inline __m128i mul_add_epi8_sse(const __m128i x, const __m128i y) {
    const __m128i ax = _mm_sign_epi8(x, x);
    const __m128i sy = _mm_sign_epi8(y, x);
    return _mm_maddubs_epi16(ax, sy);
}
#endif

/* Decode-once multi-column Q4_K x Q8_K dot: unpacks scales and nibbles once per
 * 256-weight block and dots against up to 4 activation columns (bit-identical to
 * vec_dot_q4_K_q8_K). */
#if defined(PICOLM_AVX2)
static const uint8_t kq45_scale_shuffle[256] = {
     0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
     4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
     8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
    12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
};

#define Q4K_COL_DEF(NC)                                                                        \
static void q4k_dotn_##NC(const block_q4_K *x, const block_q8_K *const *yp, int nb,            \
                          float *res) {                                                        \
    static const uint32_t kmask1 = 0x3f3f3f3f;                                                 \
    static const uint32_t kmask2 = 0x0f0f0f0f;                                                 \
    static const uint32_t kmask3 = 0x03030303;                                                 \
    const __m256i m4 = _mm256_set1_epi8(0xF);                                                  \
    __m256 acc[NC];                                                                            \
    __m128 acc_m[NC];                                                                          \
    for (int c = 0; c < NC; ++c) { acc[c] = _mm256_setzero_ps(); acc_m[c] = _mm_setzero_ps(); } \
    for (int i = 0; i < nb; ++i) {                                                             \
        const float dw = fp16_to_fp32_lookup(x[i].d);                                          \
        const float dmin_w = fp16_to_fp32_lookup(x[i].dmin);                                   \
        uint32_t utmp[4];                                                                      \
        memcpy(utmp, x[i].scales, 12);                                                         \
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);                \
        { const uint32_t uaux = utmp[1] & kmask1;                                              \
          utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);                     \
          utmp[2] = uaux; }                                                                    \
        utmp[0] &= kmask1;                                                                     \
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(                                  \
            _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));            \
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);                  \
        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);                         \
        const __m256i scales256 = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1); \
        __m256i sumi[NC];                                                                      \
        for (int c = 0; c < NC; ++c) {                                                         \
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *)yp[c][i].bsums);        \
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums),                 \
                                               _mm256_extracti128_si256(q8sums, 1));           \
            const __m128i prod = _mm_madd_epi16(mins128, q8s);                                 \
            acc_m[c] = _mm_fmadd_ps(_mm_set1_ps(-yp[c][i].d * dmin_w),                         \
                                    _mm_cvtepi32_ps(prod), acc_m[c]);                          \
            sumi[c] = _mm256_setzero_si256();                                                  \
        }                                                                                      \
        const uint8_t *q4 = x[i].qs;                                                           \
        for (int j = 0; j < 4; ++j) {                                                          \
            const __m256i scale_l = _mm256_shuffle_epi8(scales256,                             \
                _mm256_loadu_si256((const __m256i *)kq45_scale_shuffle + 2 * j));              \
            const __m256i scale_h = _mm256_shuffle_epi8(scales256,                             \
                _mm256_loadu_si256((const __m256i *)kq45_scale_shuffle + 2 * j + 1));          \
            const __m256i q4bits = _mm256_loadu_si256((const __m256i *)q4); q4 += 32;          \
            const __m256i q4l = _mm256_and_si256(q4bits, m4);                                  \
            const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);            \
            const int off = j * 64;                                                            \
            for (int c = 0; c < NC; ++c) {                                                     \
                const int8_t *q8 = yp[c][i].qs + off;                                          \
                const __m256i p16l = _mm256_madd_epi16(scale_l, _mm256_maddubs_epi16(q4l,      \
                                     _mm256_loadu_si256((const __m256i *)(q8 +  0))));         \
                const __m256i p16h = _mm256_madd_epi16(scale_h, _mm256_maddubs_epi16(q4h,      \
                                     _mm256_loadu_si256((const __m256i *)(q8 + 32))));         \
                sumi[c] = _mm256_add_epi32(sumi[c], _mm256_add_epi32(p16l, p16h));             \
            }                                                                                  \
        }                                                                                      \
        for (int c = 0; c < NC; ++c)                                                           \
            acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(yp[c][i].d * dw),                          \
                                     _mm256_cvtepi32_ps(sumi[c]), acc[c]);                     \
    }                                                                                          \
    for (int c = 0; c < NC; ++c) {                                                             \
        __m128 m = _mm_add_ps(acc_m[c], _mm_movehl_ps(acc_m[c], acc_m[c]));                    \
        m = _mm_add_ss(m, _mm_movehdup_ps(m));                                                 \
        __m128 r = _mm_add_ps(_mm256_extractf128_ps(acc[c], 1), _mm256_castps256_ps128(acc[c])); \
        r = _mm_add_ps(r, _mm_movehl_ps(r, r));                                                \
        r = _mm_add_ss(r, _mm_movehdup_ps(r));                                                 \
        res[c] = _mm_cvtss_f32(r) + _mm_cvtss_f32(m);                                          \
    }                                                                                          \
}
Q4K_COL_DEF(1)
Q4K_COL_DEF(2)
Q4K_COL_DEF(3)
Q4K_COL_DEF(4)
#undef Q4K_COL_DEF
#endif

void vec_dot_q4_K_q8_K_ptrs(const void *src_q4, const block_q8_K *const *yp, int nc, int n, float *res) {
#if defined(PICOLM_AVX2)
    if (n % 256 == 0) {
        const block_q4_K *x = (const block_q4_K *)src_q4;
        const int nb = n / 256;
        int c = 0;
        while (c < nc) {
            const int g = (nc - c >= 4) ? 4 : (nc - c);
            switch (g) {
            case 4: q4k_dotn_4(x, yp + c, nb, res + c); break;
            case 3: q4k_dotn_3(x, yp + c, nb, res + c); break;
            case 2: q4k_dotn_2(x, yp + c, nb, res + c); break;
            default: q4k_dotn_1(x, yp + c, nb, res + c); break;
            }
            c += g;
        }
        return;
    }
#endif
    for (int c = 0; c < nc; ++c) res[c] = vec_dot_q4_K_q8_K(src_q4, yp[c], n);
}

void vec_dot_q4_K_q8_K_cols(const void *vx, const void *vy, size_t ystride, int nc, int n, float *res) {
    const char *yb = (const char *)vy;
    int c = 0;
    while (c < nc) {
        const block_q8_K *ptrs[8];
        const int g = (nc - c >= 8) ? 8 : (nc - c);
        for (int j = 0; j < g; ++j) ptrs[j] = (const block_q8_K *)(yb + (size_t)(c + j) * ystride);
        vec_dot_q4_K_q8_K_ptrs(vx, ptrs, g, n, res + c);
        c += g;
    }
}
/* ================================================================
 * vec_dot_q5_K_q8_K: int8 MAC for Q5_K weights * Q8_K input
 * Adapted from llama.cpp's ggml_vec_dot_q5_K_q8_K (AVX2, AVX, scalar).
 *
 * Q5_K: 256 values/block, 5-bit values (4 low + 1 high).
 * 8 sub-blocks of 32, each with 6-bit scale and 6-bit min (packed 12 bytes).
 * ================================================================ */
/* ================================================================
 * vec_dot_q5_K_q8_K: int8 MAC for Q5_K weights * Q8_K input
 * Directly ported from llama.cpp ggml_vec_dot_q5_K_q8_K (x86 quants.c)
 * ================================================================ */
float vec_dot_q5_K_q8_K(const void *src_q5, const void *src_q8, int n) {
    const block_q5_K *x = (const block_q5_K *)src_q5;
    const block_q8_K *y = (const block_q8_K *)src_q8;
    const int nb = n / 256;

    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    uint32_t utmp[4];

#if defined(PICOLM_AVX2)
    static const uint8_t k_shuffle[256] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,
         2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,
         6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,
        10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,
        14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15
    };

    const __m256i m4 = _mm256_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m256i mone  = _mm256_set1_epi8(1);
    __m256 acc = _mm256_setzero_ps();
    float summs = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const uint8_t *q5 = x[i].qs;
        const int8_t  *q8 = y[i].qs;
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const float dmin = -y[i].d * fp16_to_fp32_lookup(x[i].dm);

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));
        
        const __m256i q8sums = _mm256_loadu_si256((const __m256i*)y[i].bsums);
        const __m128i q8s = _mm_hadd_epi16(_mm256_extracti128_si256(q8sums, 0), _mm256_extracti128_si256(q8sums, 1));
        const __m128i prod = _mm_madd_epi16(_mm256_extracti128_si256(mins_and_scales, 1), q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * (float)_mm_extract_epi32(hsum, 0);

        const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);

        const __m256i hbits = _mm256_loadu_si256((const __m256i*)x[i].qh);
        __m256i hmask = mone;
        __m256i sumi = _mm256_setzero_si256();
        int bit = 0;

        for (int j = 0; j < 4; ++j) {
            const __m256i scale_0 = _mm256_shuffle_epi8(scales, _mm256_loadu_si256((const __m256i*)k_shuffle + 2*j+0));
            const __m256i scale_1 = _mm256_shuffle_epi8(scales, _mm256_loadu_si256((const __m256i*)k_shuffle + 2*j+1));

            const __m256i q5bits = _mm256_loadu_si256((const __m256i*)q5); q5 += 32;

            const __m256i q5l_0 = _mm256_and_si256(q5bits, m4);
            const __m256i q5h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_0  = _mm256_add_epi8(q5l_0, q5h_0);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q5l_1 = _mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4);
            const __m256i q5h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4);
            const __m256i q5_1  = _mm256_add_epi8(q5l_1, q5h_1);
            hmask = _mm256_slli_epi16(hmask, 1);

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            __m256i p16_0 = _mm256_maddubs_epi16(q5_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q5_1, q8_1);
            p16_0 = _mm256_madd_epi16(scale_0, p16_0);
            p16_1 = _mm256_madd_epi16(scale_1, p16_1);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_1));
        }

        __m256 vd = _mm256_set1_ps(d);
        acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_avx(acc) + summs;

#elif defined(PICOLM_AVX)
    const __m128i m4 = _mm_set1_epi8(0xF);
    const __m128i mzero = _mm_setzero_si128();
    const __m128i mone  = _mm_set1_epi8(1);
    const __m128i m2 = _mm_set1_epi8(2);
    __m256 acc = _mm256_setzero_ps();
    float summs = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const float dmin = -y[i].d * fp16_to_fp32_lookup(x[i].dm);
        const uint8_t *q5 = x[i].qs;
        const int8_t  *q8 = y[i].qs;

        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        const uint32_t uaux = utmp[1] & kmask1;
        utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
        utmp[2] = uaux;
        utmp[0] &= kmask1;

        const __m128i utmps = _mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]);
        const __m128i scales = _mm_unpacklo_epi8(utmps, _mm_setzero_si128());
        const __m128i mins = _mm_unpacklo_epi8(_mm_unpackhi_epi64(utmps, utmps), _mm_setzero_si128());

        const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)&y[i].bsums[0]);
        const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)&y[i].bsums[8]);
        const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
        const __m128i prod = _mm_madd_epi16(mins, q8s);
        const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);
        summs += dmin * (float)_mm_extract_epi32(hsum, 0);

        const __m128i hbits_0 = _mm_loadu_si128((const __m128i*)&x[i].qh[0]);
        const __m128i hbits_1 = _mm_loadu_si128((const __m128i*)&x[i].qh[16]);
        __m128i hmask = mone;
        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();
        int bit = 0;
        __m128i shuffle = _mm_set1_epi16(0x0100);

        for (int j = 0; j < 4; ++j) {
            const __m128i scale_0 = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);
            const __m128i scale_1 = _mm_shuffle_epi8(scales, shuffle);
            shuffle = _mm_add_epi16(shuffle, m2);

            const __m128i q5bits_0 = _mm_loadu_si128((const __m128i*)q5); q5 += 16;
            const __m128i q5bits_1 = _mm_loadu_si128((const __m128i*)q5); q5 += 16;

            __m128i q5l_0 = _mm_and_si128(q5bits_0, m4);
            __m128i q5l_1 = _mm_and_si128(q5bits_1, m4);
            __m128i q5h_0 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_0, hmask), bit), 4);
            __m128i q5h_1 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_1, hmask), bit++), 4);
            __m128i q5_0  = _mm_add_epi8(q5l_0, q5h_0);
            __m128i q5_1  = _mm_add_epi8(q5l_1, q5h_1);
            hmask = _mm_slli_epi16(hmask, 1);

            __m128i q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16_0 = _mm_maddubs_epi16(q5_0, q8_0);
            __m128i p16_1 = _mm_maddubs_epi16(q5_1, q8_1);
            p16_0 = _mm_madd_epi16(scale_0, p16_0);
            p16_1 = _mm_madd_epi16(scale_0, p16_1);

            q5l_0 = _mm_and_si128(_mm_srli_epi16(q5bits_0, 4), m4);
            q5l_1 = _mm_and_si128(_mm_srli_epi16(q5bits_1, 4), m4);
            q5h_0 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_0, hmask), bit), 4);
            q5h_1 = _mm_slli_epi16(_mm_srli_epi16(_mm_and_si128(hbits_1, hmask), bit++), 4);
            q5_0  = _mm_add_epi8(q5l_0, q5h_0);
            q5_1  = _mm_add_epi8(q5l_1, q5h_1);
            hmask = _mm_slli_epi16(hmask, 1);

            q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
            __m128i p16_2 = _mm_maddubs_epi16(q5_0, q8_0);
            __m128i p16_3 = _mm_maddubs_epi16(q5_1, q8_1);
            p16_2 = _mm_madd_epi16(scale_1, p16_2);
            p16_3 = _mm_madd_epi16(scale_1, p16_3);

            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_0, p16_2));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_1, p16_3));
        }

        __m256 vd = _mm256_set1_ps(d);
        __m256i sumi = _mm256_insertf128_si256(_mm256_castsi128_si256(sumi_0), sumi_1, 1);
        acc = _mm256_add_ps(_mm256_mul_ps(vd, _mm256_cvtepi32_ps(sumi)), acc);
    }
    return hsum_avx(acc) + summs;

#elif defined(PICOLM_NEON)
    {
    const uint8x16_t m4 = vdupq_n_u8(0x0F);
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const uint8_t *q4 = x[i].qs;
        const uint8_t *qh = x[i].qh;  /* 32 bytes: 1 bit per quant, shared across all sub-blocks */
        const int8_t  *q8 = y[i].qs;
        memcpy(utmp, x[i].scales, 12);
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
        { const uint32_t uaux = utmp[1] & kmask1; utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4); utmp[2] = uaux; }
        utmp[0] &= kmask1;
        const uint8_t *scales8 = (const uint8_t *)&utmp[0];
        const uint8_t *mins8 = (const uint8_t *)&utmp[2];
        int sumi = 0;
        for (int j = 0; j < 16; j++) sumi += y[i].bsums[j] * (int)mins8[j / 2];
        const float d = fp16_to_fp32_lookup(x[i].d) * y[i].d;
        const float dmin = fp16_to_fp32_lookup(x[i].dm) * y[i].d;
        int32_t sub_sums[8] = {0};
        int qh_bit = 1;
        for (int j = 0; j < 4; j++) {
            const uint8x16_t q4a = vld1q_u8(q4);
            const uint8x16_t q4b = vld1q_u8(q4 + 16);
            q4 += 32;
            const int8x16_t q4lo_a = vreinterpretq_s8_u8(vandq_u8(q4a, m4));
            const int8x16_t q4lo_b = vreinterpretq_s8_u8(vandq_u8(q4b, m4));
            const int8x16_t q4hi_a = vreinterpretq_s8_u8(vshrq_n_u8(q4a, 4));
            const int8x16_t q4hi_b = vreinterpretq_s8_u8(vshrq_n_u8(q4b, 4));
            /* Build high-bit correction arrays. All 32 values use the same
             * bit position within their qh byte. Low nibble uses bit 2*j,
             * high nibble uses bit 2*j+1. */
            int qh_hi_bit = qh_bit << 1;
            int8_t qh_a[16], qh_b[16], qh_c[16], qh_d[16];
            for (int l = 0; l < 16; l++) {
                qh_a[l] = (qh[l] & qh_bit) ? 16 : 0;
                qh_b[l] = (qh[l+16] & qh_bit) ? 16 : 0;
                qh_c[l] = (qh[l] & qh_hi_bit) ? 16 : 0;
                qh_d[l] = (qh[l+16] & qh_hi_bit) ? 16 : 0;
            }
            qh_bit <<= 2;
            const int8x16_t qha = vld1q_s8(qh_a);
            const int8x16_t qhb = vld1q_s8(qh_b);
            const int8x16_t qhc = vld1q_s8(qh_c);
            const int8x16_t qhd = vld1q_s8(qh_d);
            /* Sub-block j*2: low nibbles + high bit */
            {
                const int8x16_t q5a = vaddq_s8(q4lo_a, qha);
                const int8x16_t q5b = vaddq_s8(q4lo_b, qhb);
                const int8x16_t q8a = vld1q_s8(q8); q8 += 16;
                const int8x16_t q8b = vld1q_s8(q8); q8 += 16;
                int16x8_t p0 = vmull_s8(vget_low_s8(q5a), vget_low_s8(q8a));
                int16x8_t p1 = vmull_s8(vget_high_s8(q5a), vget_high_s8(q8a));
                int16x8_t p2 = vmull_s8(vget_low_s8(q5b), vget_low_s8(q8b));
                int16x8_t p3 = vmull_s8(vget_high_s8(q5b), vget_high_s8(q8b));
                int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)), vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                sub_sums[j*2] += vaddvq_s32(s) * (int)scales8[j*2];
            }
            /* Sub-block j*2+1: high nibbles + high bit */
            {
                const int8x16_t q5a = vaddq_s8(q4hi_a, qhc);
                const int8x16_t q5b = vaddq_s8(q4hi_b, qhd);
                const int8x16_t q8c = vld1q_s8(q8); q8 += 16;
                const int8x16_t q8d = vld1q_s8(q8); q8 += 16;
                int16x8_t p0 = vmull_s8(vget_low_s8(q5a), vget_low_s8(q8c));
                int16x8_t p1 = vmull_s8(vget_high_s8(q5a), vget_high_s8(q8c));
                int16x8_t p2 = vmull_s8(vget_low_s8(q5b), vget_low_s8(q8d));
                int16x8_t p3 = vmull_s8(vget_high_s8(q5b), vget_high_s8(q8d));
                int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)), vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                sub_sums[j*2+1] += vaddvq_s32(s) * (int)scales8[j*2+1];
            }
        }
        int32_t total = 0;
        for (int j = 0; j < 8; j++) total += sub_sums[j];
        sumf += d * (float)total - dmin * (float)sumi;
    }
    return sumf;
}

#else
    /* Scalar fallback: ported from llama.cpp ggml_vec_dot_q5_K_q8_K_generic */
    {
        int8_t aux8[256];
        int32_t aux32[8];
        float sums[8];
        float sumf = 0.0f;

        for (int s = 0; s < 8; s++) sums[s] = 0.0f;

        for (int i = 0; i < nb; i++) {
            const uint8_t *q4 = x[i].qs;
            const uint8_t *hm = x[i].qh;
            const int8_t *q8 = y[i].qs;

            for (int s = 0; s < 8; s++) aux32[s] = 0;

            int8_t *a = aux8;
            uint8_t m = 1;
            for (int j = 0; j < 4; ++j) {
                for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] & 0xF);
                for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
                a += 32; m <<= 1;
                for (int l = 0; l < 32; ++l) a[l] = (int8_t)(q4[l] >> 4);
                for (int l = 0; l < 32; ++l) a[l] += (hm[l] & m ? 16 : 0);
                a += 32; m <<= 1;
                q4 += 32;
            }
            memcpy(utmp, x[i].scales, 12);
            utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
            { const uint32_t uaux = utmp[1] & kmask1; utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4); utmp[2] = uaux; }
            utmp[0] &= kmask1;

            const uint8_t *scales = (const uint8_t *)&utmp[0];
            const uint8_t *mins = (const uint8_t *)&utmp[2];
            
            int sumi = 0;
            for (int j = 0; j < 16; ++j) sumi += y[i].bsums[j] * mins[j / 2];

            a = aux8;
            int is = 0;
            for (int j = 0; j < 8; ++j) {
                int32_t scale = scales[is++];
                for (int g = 0; g < 4; g++) {
                    for (int l = 0; l < 8; ++l) aux32[l] += scale * (q8[l] * a[l]);
                    q8 += 8; a += 8;
                }
            }

            float d = fp16_to_fp32_lookup(x[i].d) * y[i].d;
            for (int l = 0; l < 8; ++l) sums[l] += d * aux32[l];

            float dmin = fp16_to_fp32_lookup(x[i].dm) * y[i].d;
            sumf -= dmin * sumi;
        }
        for (int l = 0; l < 8; ++l) sumf += sums[l];
        return sumf;
    }
#endif
}

/* Decode-once multi-column Q5_K x Q8_K dot: unpacks scales, low nibbles and
 * high bits once per 256-weight block and dots against up to 4 activation
 * columns (bit-identical to vec_dot_q5_K_q8_K). */
#if defined(PICOLM_AVX2)
#define Q5K_COL_DEF(NC)                                                                        \
static void q5k_dotn_##NC(const block_q5_K *x, const block_q8_K *const *yp, int nb,            \
                          float *res) {                                                        \
    static const uint32_t kmask1 = 0x3f3f3f3f;                                                 \
    static const uint32_t kmask2 = 0x0f0f0f0f;                                                 \
    static const uint32_t kmask3 = 0x03030303;                                                 \
    const __m256i m4 = _mm256_set1_epi8(0xF);                                                  \
    const __m128i mzero = _mm_setzero_si128();                                                 \
    const __m256i mone = _mm256_set1_epi8(1);                                                  \
    __m256 acc[NC];                                                                            \
    float summs[NC];                                                                           \
    for (int c = 0; c < NC; ++c) { acc[c] = _mm256_setzero_ps(); summs[c] = 0.0f; }            \
    for (int i = 0; i < nb; ++i) {                                                             \
        const float dw = fp16_to_fp32_lookup(x[i].d);                                          \
        const float dmin_w = fp16_to_fp32_lookup(x[i].dm);                                     \
        uint32_t utmp[4];                                                                      \
        memcpy(utmp, x[i].scales, 12);                                                         \
        utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);                \
        { const uint32_t uaux = utmp[1] & kmask1;                                              \
          utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);                     \
          utmp[2] = uaux; }                                                                    \
        utmp[0] &= kmask1;                                                                     \
        const __m256i mins_and_scales = _mm256_cvtepu8_epi16(                                  \
            _mm_set_epi32((int)utmp[3], (int)utmp[2], (int)utmp[1], (int)utmp[0]));            \
        const __m128i mins128 = _mm256_extracti128_si256(mins_and_scales, 1);                  \
        const __m128i sc128 = _mm256_castsi256_si128(mins_and_scales);                         \
        const __m256i scales = _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1); \
        __m256i sumi[NC];                                                                      \
        for (int c = 0; c < NC; ++c) {                                                         \
            const __m256i q8sums = _mm256_loadu_si256((const __m256i *)yp[c][i].bsums);        \
            const __m128i q8s = _mm_hadd_epi16(_mm256_castsi256_si128(q8sums),                 \
                                               _mm256_extracti128_si256(q8sums, 1));           \
            const __m128i prod = _mm_madd_epi16(mins128, q8s);                                 \
            const __m128i hsum = _mm_hadd_epi32(_mm_hadd_epi32(prod, mzero), mzero);           \
            summs[c] += (-yp[c][i].d * dmin_w) * (float)_mm_extract_epi32(hsum, 0);            \
            sumi[c] = _mm256_setzero_si256();                                                  \
        }                                                                                      \
        const uint8_t *q5 = x[i].qs;                                                           \
        const __m256i hbits = _mm256_loadu_si256((const __m256i *)x[i].qh);                    \
        __m256i hmask = mone;                                                                  \
        int bit = 0;                                                                           \
        for (int j = 0; j < 4; ++j) {                                                          \
            const __m256i scale_0 = _mm256_shuffle_epi8(scales,                                \
                _mm256_loadu_si256((const __m256i *)kq45_scale_shuffle + 2 * j + 0));          \
            const __m256i scale_1 = _mm256_shuffle_epi8(scales,                                \
                _mm256_loadu_si256((const __m256i *)kq45_scale_shuffle + 2 * j + 1));          \
            const __m256i q5bits = _mm256_loadu_si256((const __m256i *)q5); q5 += 32;          \
            const __m256i q5_0 = _mm256_add_epi8(_mm256_and_si256(q5bits, m4),                 \
                _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4)); \
            hmask = _mm256_slli_epi16(hmask, 1);                                               \
            const __m256i q5_1 = _mm256_add_epi8(_mm256_and_si256(_mm256_srli_epi16(q5bits, 4), m4), \
                _mm256_slli_epi16(_mm256_srli_epi16(_mm256_and_si256(hbits, hmask), bit++), 4)); \
            hmask = _mm256_slli_epi16(hmask, 1);                                               \
            const int off = j * 64;                                                            \
            for (int c = 0; c < NC; ++c) {                                                     \
                const int8_t *q8 = yp[c][i].qs + off;                                          \
                const __m256i p0 = _mm256_madd_epi16(scale_0, _mm256_maddubs_epi16(q5_0,       \
                                   _mm256_loadu_si256((const __m256i *)(q8 +  0))));           \
                const __m256i p1 = _mm256_madd_epi16(scale_1, _mm256_maddubs_epi16(q5_1,       \
                                   _mm256_loadu_si256((const __m256i *)(q8 + 32))));           \
                sumi[c] = _mm256_add_epi32(sumi[c], _mm256_add_epi32(p0, p1));                 \
            }                                                                                  \
        }                                                                                      \
        for (int c = 0; c < NC; ++c)                                                           \
            acc[c] = _mm256_fmadd_ps(_mm256_set1_ps(yp[c][i].d * dw),                          \
                                     _mm256_cvtepi32_ps(sumi[c]), acc[c]);                     \
    }                                                                                          \
    for (int c = 0; c < NC; ++c) res[c] = hsum_avx(acc[c]) + summs[c];                         \
}
Q5K_COL_DEF(1)
Q5K_COL_DEF(2)
Q5K_COL_DEF(3)
Q5K_COL_DEF(4)
#undef Q5K_COL_DEF
#endif

void vec_dot_q5_K_q8_K_ptrs(const void *src_q5, const block_q8_K *const *yp, int nc, int n, float *res) {
#if defined(PICOLM_AVX2)
    if (n % 256 == 0) {
        const block_q5_K *x = (const block_q5_K *)src_q5;
        const int nb = n / 256;
        int c = 0;
        while (c < nc) {
            const int g = (nc - c >= 4) ? 4 : (nc - c);
            switch (g) {
            case 4: q5k_dotn_4(x, yp + c, nb, res + c); break;
            case 3: q5k_dotn_3(x, yp + c, nb, res + c); break;
            case 2: q5k_dotn_2(x, yp + c, nb, res + c); break;
            default: q5k_dotn_1(x, yp + c, nb, res + c); break;
            }
            c += g;
        }
        return;
    }
#endif
    for (int c = 0; c < nc; ++c) res[c] = vec_dot_q5_K_q8_K(src_q5, yp[c], n);
}

void vec_dot_q5_K_q8_K_cols(const void *vx, const void *vy, size_t ystride, int nc, int n, float *res) {
    const char *yb = (const char *)vy;
    int c = 0;
    while (c < nc) {
        const block_q8_K *ptrs[8];
        const int g = (nc - c >= 8) ? 8 : (nc - c);
        for (int j = 0; j < g; ++j) ptrs[j] = (const block_q8_K *)(yb + (size_t)(c + j) * ystride);
        vec_dot_q5_K_q8_K_ptrs(vx, ptrs, g, n, res + c);
        c += g;
    }
}

/* ================================================================
 * vec_dot_q3_K_q8_K: int8 MAC for Q3_K weights * Q8_K input
 * Directly ported from llama.cpp ggml_vec_dot_q3_K_q8_K (x86 quants.c)
 * ================================================================ */
float vec_dot_q3_K_q8_K(const void *src_q3, const void *src_q8, int n) {
    const block_q3_K *x = (const block_q3_K *)src_q3;
    const block_q8_K *y = (const block_q8_K *)src_q8;
    const int nb = n / 256;

#if defined(PICOLM_AVX2)
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    uint32_t aux[3];
    static const uint8_t k_shuffle[128] = {
         0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1,     2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3,
         4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5, 4, 5,     6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7, 6, 7,
         8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9, 8, 9,    10,11,10,11,10,11,10,11,10,11,10,11,10,11,10,11,
        12,13,12,13,12,13,12,13,12,13,12,13,12,13,12,13,    14,15,14,15,14,15,14,15,14,15,14,15,14,15,14,15,
    };

    const __m256i m3 = _mm256_set1_epi8(3);
    const __m256i mone = _mm256_set1_epi8(1);
    const __m128i m32 = _mm_set1_epi8(32);
    __m256 acc = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const uint8_t *q3 = x[i].qs;
        const int8_t  *q8 = y[i].qs;

        memcpy(aux, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
                ((aux[1] >> 4) & kmask2) | (((aux[2] >> 6) & kmask1) << 4),
                ((aux[0] >> 4) & kmask2) | (((aux[2] >> 4) & kmask1) << 4),
                (aux[1] & kmask2) | (((aux[2] >> 2) & kmask1) << 4),
                (aux[0] & kmask2) | (((aux[2] >> 0) & kmask1) << 4));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m256i all_scales = _mm256_cvtepi8_epi16(scales128);
        const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
        const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
        const __m256i scales[2] = {
            _mm256_insertf128_si256(_mm256_castsi128_si256(l_scales), l_scales, 1),
            _mm256_insertf128_si256(_mm256_castsi128_si256(h_scales), h_scales, 1)
        };

        const __m256i hbits = _mm256_loadu_si256((const __m256i*)x[i].hmask);
        __m256i sumi = _mm256_setzero_si256();
        int bit = 0;
        int is = 0;

        for (int j = 0; j < 2; ++j) {
            const __m256i q3bits = _mm256_loadu_si256((const __m256i*)q3); q3 += 32;

            const __m256i q3l_0 = _mm256_and_si256(q3bits, m3);
            const __m256i q3h_0 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;
            const __m256i q3l_1 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 2), m3);
            const __m256i q3h_1 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;
            const __m256i q3l_2 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 4), m3);
            const __m256i q3h_2 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;
            const __m256i q3l_3 = _mm256_and_si256(_mm256_srli_epi16(q3bits, 6), m3);
            const __m256i q3h_3 = _mm256_slli_epi16(_mm256_srli_epi16(_mm256_andnot_si256(hbits, _mm256_slli_epi16(mone, bit)), bit), 2);
            ++bit;

            const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
            const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

            __m256i q8s_0 = _mm256_maddubs_epi16(q3h_0, q8_0);
            __m256i q8s_1 = _mm256_maddubs_epi16(q3h_1, q8_1);
            __m256i q8s_2 = _mm256_maddubs_epi16(q3h_2, q8_2);
            __m256i q8s_3 = _mm256_maddubs_epi16(q3h_3, q8_3);

            __m256i p16_0 = _mm256_maddubs_epi16(q3l_0, q8_0);
            __m256i p16_1 = _mm256_maddubs_epi16(q3l_1, q8_1);
            __m256i p16_2 = _mm256_maddubs_epi16(q3l_2, q8_2);
            __m256i p16_3 = _mm256_maddubs_epi16(q3l_3, q8_3);

            p16_0 = _mm256_sub_epi16(p16_0, q8s_0);
            p16_1 = _mm256_sub_epi16(p16_1, q8s_1);
            p16_2 = _mm256_sub_epi16(p16_2, q8s_2);
            p16_3 = _mm256_sub_epi16(p16_3, q8s_3);

            p16_0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], _mm256_loadu_si256((const __m256i*)k_shuffle + (is + 0))), p16_0);
            p16_1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], _mm256_loadu_si256((const __m256i*)k_shuffle + (is + 1))), p16_1);
            p16_2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], _mm256_loadu_si256((const __m256i*)k_shuffle + (is + 2))), p16_2);
            p16_3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], _mm256_loadu_si256((const __m256i*)k_shuffle + (is + 3))), p16_3);

            p16_0 = _mm256_add_epi32(p16_0, p16_1);
            p16_2 = _mm256_add_epi32(p16_2, p16_3);
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16_0, p16_2));
        }

        acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
    }
    return hsum_avx(acc);

#elif defined(PICOLM_AVX)
    const __m128i m3   = _mm_set1_epi8(3);
    const __m128i mone = _mm_set1_epi8(1);
    const __m128i m32  = _mm_set1_epi8(32);
    const __m128i m2   = _mm_set1_epi8(2);
    const uint32_t kmask1 = 0x03030303;
    const uint32_t kmask2 = 0x0f0f0f0f;
    __m256 acc = _mm256_setzero_ps();
    uint32_t auxv[3];

    for (int i = 0; i < nb; ++i) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const uint8_t *q3 = x[i].qs;
        const int8_t  *q8 = y[i].qs;

        memcpy(auxv, x[i].scales, 12);
        __m128i scales128 = _mm_set_epi32(
                ((auxv[1] >> 4) & kmask2) | (((auxv[2] >> 6) & kmask1) << 4),
                ((auxv[0] >> 4) & kmask2) | (((auxv[2] >> 4) & kmask1) << 4),
                (auxv[1] & kmask2) | (((auxv[2] >> 2) & kmask1) << 4),
                (auxv[0] & kmask2) | (((auxv[2] >> 0) & kmask1) << 4));
        scales128 = _mm_sub_epi8(scales128, m32);
        const __m128i scales_0 = _mm_cvtepi8_epi16(scales128);
        const __m128i scales_1 = _mm_cvtepi8_epi16(_mm_unpackhi_epi64(scales128, scales128));
        const __m128i scales[2] = {scales_0, scales_1};

        const __m128i hbits_0 = _mm_loadu_si128((const __m128i*)&x[i].hmask[0]);
        const __m128i hbits_1 = _mm_loadu_si128((const __m128i*)&x[i].hmask[16]);
        __m128i sumi_0 = _mm_setzero_si128();
        __m128i sumi_1 = _mm_setzero_si128();

        for (int j = 0; j < 2; ++j) {
            const __m128i q3bits_0 = _mm_loadu_si128((const __m128i*)q3); q3 += 16;
            const __m128i q3bits_1 = _mm_loadu_si128((const __m128i*)q3); q3 += 16;
            const int bit = j << 2;

            const __m128i q3l_0 = _mm_and_si128(q3bits_0, m3);
            const __m128i q3l_1 = _mm_and_si128(q3bits_1, m3);
            const __m128i q3h_0 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_0, _mm_slli_epi16(mone, bit)), bit), 2);
            const __m128i q3h_1 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_1, _mm_slli_epi16(mone, bit)), bit), 2);
            const __m128i q3l_2 = _mm_and_si128(_mm_srli_epi16(q3bits_0, 2), m3);
            const __m128i q3l_3 = _mm_and_si128(_mm_srli_epi16(q3bits_1, 2), m3);
            const __m128i q3h_2 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_0, _mm_slli_epi16(mone, bit+1)), bit+1), 2);
            const __m128i q3h_3 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_1, _mm_slli_epi16(mone, bit+1)), bit+1), 2);
            const __m128i q3l_4 = _mm_and_si128(_mm_srli_epi16(q3bits_0, 4), m3);
            const __m128i q3l_5 = _mm_and_si128(_mm_srli_epi16(q3bits_1, 4), m3);
            const __m128i q3h_4 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_0, _mm_slli_epi16(mone, bit+2)), bit+2), 2);
            const __m128i q3h_5 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_1, _mm_slli_epi16(mone, bit+2)), bit+2), 2);
            const __m128i q3l_6 = _mm_and_si128(_mm_srli_epi16(q3bits_0, 6), m3);
            const __m128i q3l_7 = _mm_and_si128(_mm_srli_epi16(q3bits_1, 6), m3);
            const __m128i q3h_6 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_0, _mm_slli_epi16(mone, bit+3)), bit+3), 2);
            const __m128i q3h_7 = _mm_slli_epi16(_mm_srli_epi16(_mm_andnot_si128(hbits_1, _mm_slli_epi16(mone, bit+3)), bit+3), 2);

            const __m128i q8_0 = _mm_loadu_si128((const __m128i*)(q8+0)); q8 += 16;
            const __m128i q8_1 = _mm_loadu_si128((const __m128i*)(q8+0)); q8 += 16;
            const __m128i q8_2 = _mm_loadu_si128((const __m128i*)(q8+0)); q8 += 16;
            const __m128i q8_3 = _mm_loadu_si128((const __m128i*)(q8+0)); q8 += 16;
            const __m128i q8_4 = _mm_loadu_si128((const __m128i*)(q8+0)); q8 += 16;
            const __m128i q8_5 = _mm_loadu_si128((const __m128i*)(q8+0)); q8 += 16;
            const __m128i q8_6 = _mm_loadu_si128((const __m128i*)(q8+0)); q8 += 16;
            const __m128i q8_7 = _mm_loadu_si128((const __m128i*)(q8+0)); q8 += 16;

            __m128i q8s_0 = _mm_maddubs_epi16(q3h_0, q8_0);
            __m128i q8s_1 = _mm_maddubs_epi16(q3h_1, q8_1);
            __m128i q8s_2 = _mm_maddubs_epi16(q3h_2, q8_2);
            __m128i q8s_3 = _mm_maddubs_epi16(q3h_3, q8_3);
            __m128i q8s_4 = _mm_maddubs_epi16(q3h_4, q8_4);
            __m128i q8s_5 = _mm_maddubs_epi16(q3h_5, q8_5);
            __m128i q8s_6 = _mm_maddubs_epi16(q3h_6, q8_6);
            __m128i q8s_7 = _mm_maddubs_epi16(q3h_7, q8_7);

            __m128i p16_0 = _mm_sub_epi16(_mm_maddubs_epi16(q3l_0, q8_0), q8s_0);
            __m128i p16_1 = _mm_sub_epi16(_mm_maddubs_epi16(q3l_1, q8_1), q8s_1);
            __m128i p16_2 = _mm_sub_epi16(_mm_maddubs_epi16(q3l_2, q8_2), q8s_2);
            __m128i p16_3 = _mm_sub_epi16(_mm_maddubs_epi16(q3l_3, q8_3), q8s_3);
            __m128i p16_4 = _mm_sub_epi16(_mm_maddubs_epi16(q3l_4, q8_4), q8s_4);
            __m128i p16_5 = _mm_sub_epi16(_mm_maddubs_epi16(q3l_5, q8_5), q8s_5);
            __m128i p16_6 = _mm_sub_epi16(_mm_maddubs_epi16(q3l_6, q8_6), q8s_6);
            __m128i p16_7 = _mm_sub_epi16(_mm_maddubs_epi16(q3l_7, q8_7), q8s_7);

            __m128i shuffle = _mm_set1_epi16(0x0100);
            p16_0 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_0);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_1 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_1);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_2 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_2);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_3 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_3);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_4 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_4);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_5 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_5);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_6 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_6);
            shuffle = _mm_add_epi16(shuffle, m2);
            p16_7 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p16_7);

            p16_0 = _mm_add_epi32(p16_0, p16_1);
            p16_2 = _mm_add_epi32(p16_2, p16_3);
            p16_4 = _mm_add_epi32(p16_4, p16_5);
            p16_6 = _mm_add_epi32(p16_6, p16_7);
            sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p16_0, p16_2));
            sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p16_4, p16_6));
        }
        __m256i sumi = _mm256_insertf128_si256(_mm256_castsi128_si256(sumi_1), sumi_0, 1);
        acc = _mm256_add_ps(_mm256_mul_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi)), acc);
    }
    return hsum_avx(acc);

#elif defined(PICOLM_NEON)
    {
    const uint8x16_t m3 = vdupq_n_u8(3);
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const uint8_t *q3 = x[i].qs;
        const uint8_t *hm = x[i].hmask;
        const int8_t  *q8 = y[i].qs;
        uint32_t auxs[4];
        memcpy(auxs, x[i].scales, 12);
        { uint32_t tmp = auxs[2];
          auxs[2] = ((auxs[0] >> 4) & 0x0F0F0F0F) | (((tmp >> 4) & 0x03030303) << 4);
          auxs[3] = ((auxs[1] >> 4) & 0x0F0F0F0F) | (((tmp >> 6) & 0x03030303) << 4);
          auxs[0] = (auxs[0] & 0x0F0F0F0F) | (((tmp >> 0) & 0x03030303) << 4);
          auxs[1] = (auxs[1] & 0x0F0F0F0F) | (((tmp >> 2) & 0x03030303) << 4); }
        const int8_t *scales = (const int8_t *)auxs;
        int32_t sub_sums[16] = {0};
        int is = 0;
        uint16_t hmv = 1;
        for (int chunk = 0; chunk < 2; chunk++) {
            const uint8x16_t q3a_raw = vld1q_u8(q3);
            const uint8x16_t q3b_raw = vld1q_u8(q3 + 16);
            /* vshrq_n_u8 requires compile-time constant shift; accumulate by 2 each iteration */
            uint8x16_t q3a_shifted = q3a_raw, q3b_shifted = q3b_raw;
            for (int j = 0; j < 4; j++) {
                uint8x16_t q3l_a = vandq_u8(q3a_shifted, m3);
                uint8x16_t q3l_b = vandq_u8(q3b_shifted, m3);
                q3a_shifted = vshrq_n_u8(q3a_shifted, 2);
                q3b_shifted = vshrq_n_u8(q3b_shifted, 2);
                uint8_t hm_sub_a[16], hm_sub_b[16];
                for (int l = 0; l < 16; l++) {
                    hm_sub_a[l] = (hm[l] & hmv) ? 0 : 4;
                    hm_sub_b[l] = (hm[l+16] & hmv) ? 0 : 4;
                }
                const int8x16_t q3v_a = vreinterpretq_s8_u8(vsubq_u8(q3l_a, vld1q_u8(hm_sub_a)));
                const int8x16_t q3v_b = vreinterpretq_s8_u8(vsubq_u8(q3l_b, vld1q_u8(hm_sub_b)));
                {
                    const int8x16_t q8a = vld1q_s8(q8); q8 += 16;
                    int16x8_t p0 = vmull_s8(vget_low_s8(q3v_a), vget_low_s8(q8a));
                    int16x8_t p1 = vmull_s8(vget_high_s8(q3v_a), vget_high_s8(q8a));
                    int32x4_t s = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
                    int scale = scales[is] - 32;
                    sub_sums[is++] += vaddvq_s32(s) * scale;
                }
                {
                    const int8x16_t q8b = vld1q_s8(q8); q8 += 16;
                    int16x8_t p0 = vmull_s8(vget_low_s8(q3v_b), vget_low_s8(q8b));
                    int16x8_t p1 = vmull_s8(vget_high_s8(q3v_b), vget_high_s8(q8b));
                    int32x4_t s = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
                    int scale = scales[is] - 32;
                    sub_sums[is++] += vaddvq_s32(s) * scale;
                }
                hmv <<= 1;
            }
            q3 += 32;
        }
        int32_t total = 0;
        for (int j = 0; j < 16; j++) total += sub_sums[j];
        sumf += d * (float)total;
    }
    return sumf;
}

#else
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        const uint8_t *q3 = x[i].qs;
        const uint8_t *hm = x[i].hmask;
        const int8_t  *q8 = y[i].qs;
        uint32_t auxs[4];
        memcpy(auxs, x[i].scales, 12);
        uint32_t tmp = auxs[2];
        auxs[2] = ((auxs[0] >> 4) & 0x0F0F0F0F) | (((tmp >> 4) & 0x03030303) << 4);
        auxs[3] = ((auxs[1] >> 4) & 0x0F0F0F0F) | (((tmp >> 6) & 0x03030303) << 4);
        auxs[0] = (auxs[0] & 0x0F0F0F0F) | (((tmp >> 0) & 0x03030303) << 4);
        auxs[1] = (auxs[1] & 0x0F0F0F0F) | (((tmp >> 2) & 0x03030303) << 4);
        const int8_t *scales = (const int8_t *)auxs;
        int is = 0;
        uint16_t hmv = 1;
        for (int chunk = 0; chunk < 2; chunk++) {
            int shift = 0;
            for (int j = 0; j < 4; j++) {
                float dl = d * (scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    int8_t v = (int8_t)(((q3[l] >> shift) & 3) - ((hm[l] & hmv) ? 0 : 4));
                    sumf += dl * (float)v * q8[l];
                }
                float dl2 = d * (scales[is++] - 32);
                for (int l = 0; l < 16; l++) {
                    int8_t v = (int8_t)(((q3[l+16] >> shift) & 3) - ((hm[l+16] & hmv) ? 0 : 4));
                    sumf += dl2 * (float)v * q8[16+l];
                }
                shift += 2;
                hmv <<= 1;
                q8 += 32;
            }
            q3 += 32;
        }
    }
    return sumf;
#endif
}





/* ================================================================
 * vec_dot_q4_0_q8_0: Q4_0 weights x Q8_0 input (int8 MAC)
 * Adapted from llama.cpp ggml_vec_dot_q4_0_q8_0.
 *
 * Q4_0: 16 bytes qs + 2 bytes d(FP16) per 32 values.
 * Q8_0: 32 bytes qs + 2 bytes d(FP16) per 32 values.
 * Both use block size 32.
 * ================================================================ */
float vec_dot_q4_0_q8_0(const void *vx, const void *wy, int n) {
    const block_q4_0 *x = (const block_q4_0 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    int nb = n / 32;
    int ib = 0;
    float sumf = 0;

#if defined(PICOLM_AVX2)
    {
        __m256 acc = _mm256_setzero_ps();
        const __m256i off = _mm256_set1_epi8(8);

        for (; ib < nb; ++ib) {
            const __m256 d = _mm256_set1_ps(
                fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d));
            __m256i qx = _mm256_sub_epi8(bytes_from_nibbles_32(x[ib].qs), off);
            __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);
            acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc);
        }
        sumf = hsum_avx(acc);
    }

#elif defined(PICOLM_AVX)
    {
        __m256 accum = _mm256_setzero_ps();
        const __m128i mask4 = _mm_set1_epi8(15);
        const __m128i off = _mm_set1_epi8(8);

        for (; ib + 1 < nb; ib += 2) {
            const __m128i q4bits_1 = _mm_loadu_si128((const __m128i *)x[ib + 0].qs);
            const __m128i q4bits_2 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
            const __m128i q8b_1_0 = _mm_loadu_si128((const __m128i *)y[ib + 0].qs);
            const __m128i q8b_1_1 = _mm_loadu_si128((const __m128i *)y[ib + 0].qs + 1);
            const __m128i q8b_2_0 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs);
            const __m128i q8b_2_1 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs + 1);

            const __m128i q4b_1_0 = _mm_sub_epi8(_mm_and_si128(mask4, q4bits_1), off);
            const __m128i q4b_1_1 = _mm_sub_epi8(_mm_and_si128(mask4, _mm_srli_epi16(q4bits_1, 4)), off);
            const __m128i q4b_2_0 = _mm_sub_epi8(_mm_and_si128(mask4, q4bits_2), off);
            const __m128i q4b_2_1 = _mm_sub_epi8(_mm_and_si128(mask4, _mm_srli_epi16(q4bits_2, 4)), off);

            const __m128i p16_1_0 = mul_add_epi8_sse(q4b_1_0, q8b_1_0);
            const __m128i p16_1_1 = mul_add_epi8_sse(q4b_1_1, q8b_1_1);
            const __m128i p16_2_0 = mul_add_epi8_sse(q4b_2_0, q8b_2_0);
            const __m128i p16_2_1 = mul_add_epi8_sse(q4b_2_1, q8b_2_1);
            const __m128i p_1 = _mm_add_epi16(p16_1_0, p16_1_1);
            const __m128i p_2 = _mm_add_epi16(p16_2_0, p16_2_1);

            __m256 p = sum_i16_pairs_float(p_2, p_1);
            float d0 = fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);
            float d1 = fp16_to_fp32_lookup(x[ib + 1].d) * fp16_to_fp32_lookup(y[ib + 1].d);
            __m256 deltas = _mm256_set_m128(_mm_set1_ps(d1), _mm_set1_ps(d0));
            accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
        }
        sumf = hsum_avx(accum);
    }

#elif defined(PICOLM_I8MM)
    /* I8MM: vmmlaq_s32 (smmla) is a 2x2 matrix multiply, not a dot product.
     * result[0]=dot(a_lo,b_lo), result[1]=CROSS, result[2]=CROSS, result[3]=dot(a_hi,b_hi).
     * For dot product: use lanes 0+3. Two vmmlaq calls (lo+hi) + vaddq per block. */
    {
        const uint8x16_t mask4 = vdupq_n_u8(0x0F);
        const int8x16_t offset8 = vdupq_n_s8(8);

        for (; ib + 3 < nb; ib += 4) {
            for (int k = 0; k < 4; k++) {
                int ki = ib + k;
                const uint8x16_t qx4k = vld1q_u8(x[ki].qs);
                const int8x16_t qy0k = vld1q_s8(y[ki].qs);
                const int8x16_t qy1k = vld1q_s8(y[ki].qs + 16);
                int8x16_t qx_lo_k = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx4k, mask4)), offset8);
                int8x16_t qx_hi_k = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx4k, 4)), offset8);
                int32x4_t s = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), qx_lo_k, qy0k),
                                         vmmlaq_s32(vdupq_n_s32(0), qx_hi_k, qy1k));
                int32_t dot = vgetq_lane_s32(s, 0) + vgetq_lane_s32(s, 3);
                sumf += (float)dot * fp16_to_fp32_lookup(x[ki].d) * fp16_to_fp32_lookup(y[ki].d);
            }
        }
        for (; ib + 1 < nb; ib += 2) {
            const uint8x16_t qx4 = vld1q_u8(x[ib].qs);
            const int8x16_t qy0 = vld1q_s8(y[ib].qs);
            const int8x16_t qy1 = vld1q_s8(y[ib].qs + 16);
            int8x16_t qx_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx4, mask4)), offset8);
            int8x16_t qx_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx4, 4)), offset8);
            int32x4_t s = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), qx_lo, qy0),
                                     vmmlaq_s32(vdupq_n_s32(0), qx_hi, qy1));
            int32_t dot_i = vgetq_lane_s32(s, 0) + vgetq_lane_s32(s, 3);
            sumf += (float)dot_i * fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);

            const uint8x16_t qx4b = vld1q_u8(x[ib+1].qs);
            const int8x16_t qyb0 = vld1q_s8(y[ib+1].qs);
            const int8x16_t qyb1 = vld1q_s8(y[ib+1].qs + 16);
            int8x16_t qx_lo_b = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx4b, mask4)), offset8);
            int8x16_t qx_hi_b = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx4b, 4)), offset8);
            int32x4_t sb = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), qx_lo_b, qyb0),
                                      vmmlaq_s32(vdupq_n_s32(0), qx_hi_b, qyb1));
            int32_t dot_j = vgetq_lane_s32(sb, 0) + vgetq_lane_s32(sb, 3);
            sumf += (float)dot_j * fp16_to_fp32_lookup(x[ib+1].d) * fp16_to_fp32_lookup(y[ib+1].d);
        }
        for (; ib < nb; ib++) {
            const uint8x16_t qx4 = vld1q_u8(x[ib].qs);
            const int8x16_t qy0 = vld1q_s8(y[ib].qs);
            const int8x16_t qy1 = vld1q_s8(y[ib].qs + 16);
            int8x16_t qx_lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx4, mask4)), offset8);
            int8x16_t qx_hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx4, 4)), offset8);
            int32x4_t s = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), qx_lo, qy0),
                                     vmmlaq_s32(vdupq_n_s32(0), qx_hi, qy1));
            int32_t dot_i = vgetq_lane_s32(s, 0) + vgetq_lane_s32(s, 3);
            sumf += (float)dot_i * fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);
        }
    }

#elif defined(PICOLM_NEON)
    /* NEON: 4-lane vector accumulation.
     * 4 partial int32 sums -> float32x4 -> fmul(d) -> vmlaq_f32 accumulator.
     * TODO: match hsum_avx reduction order (pairwise vs tree). */
    {
        const uint8x16_t mask4 = vdupq_n_u8(0x0F);
        const int8x16_t off = vdupq_n_s8(8);
        float32x4_t acc = vdupq_n_f32(0.0f);

        for (; ib + 1 < nb; ib += 2) {
            /* Block ib */
            {
                const uint8x16_t qx = vld1q_u8(x[ib].qs);
                const int8x16_t qy0 = vld1q_s8(y[ib].qs);
                const int8x16_t qy1 = vld1q_s8(y[ib].qs + 16);
                int8x16_t qxl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx, mask4)), off);
                int8x16_t qxh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx, 4)), off);
                int16x8_t p0 = vmull_s8(vget_low_s8(qxl), vget_low_s8(qy0));
                int16x8_t p1 = vmull_s8(vget_high_s8(qxl), vget_high_s8(qy0));
                int16x8_t p2 = vmull_s8(vget_low_s8(qxh), vget_low_s8(qy1));
                int16x8_t p3 = vmull_s8(vget_high_s8(qxh), vget_high_s8(qy1));
                int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                        vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                const float d0 = fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);
                acc = vmlaq_n_f32(acc, vcvtq_f32_s32(s), d0);
            }
            /* Block ib+1 */
            {
                const uint8x16_t qx = vld1q_u8(x[ib + 1].qs);
                const int8x16_t qy0 = vld1q_s8(y[ib + 1].qs);
                const int8x16_t qy1 = vld1q_s8(y[ib + 1].qs + 16);
                int8x16_t qxl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx, mask4)), off);
                int8x16_t qxh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx, 4)), off);
                int16x8_t p0 = vmull_s8(vget_low_s8(qxl), vget_low_s8(qy0));
                int16x8_t p1 = vmull_s8(vget_high_s8(qxl), vget_high_s8(qy0));
                int16x8_t p2 = vmull_s8(vget_low_s8(qxh), vget_low_s8(qy1));
                int16x8_t p3 = vmull_s8(vget_high_s8(qxh), vget_high_s8(qy1));
                int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                        vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                const float d1 = fp16_to_fp32_lookup(x[ib + 1].d) * fp16_to_fp32_lookup(y[ib + 1].d);
                acc = vmlaq_n_f32(acc, vcvtq_f32_s32(s), d1);
            }
        }
        /* Tail: single block */
        for (; ib < nb; ib++) {
            const uint8x16_t qx = vld1q_u8(x[ib].qs);
            const int8x16_t qy0 = vld1q_s8(y[ib].qs);
            const int8x16_t qy1 = vld1q_s8(y[ib].qs + 16);
            int8x16_t qxl = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(qx, mask4)), off);
            int8x16_t qxh = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(qx, 4)), off);
            int16x8_t p0 = vmull_s8(vget_low_s8(qxl), vget_low_s8(qy0));
            int16x8_t p1 = vmull_s8(vget_high_s8(qxl), vget_high_s8(qy0));
            int16x8_t p2 = vmull_s8(vget_low_s8(qxh), vget_low_s8(qy1));
            int16x8_t p3 = vmull_s8(vget_high_s8(qxh), vget_high_s8(qy1));
            int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                    vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
            const float d0 = fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(s), d0);
        }
        sumf = vaddvq_f32(acc);
    }

#elif defined(PICOLM_SSSE3)
    {
        const __m128i mask4 = _mm_set1_epi8(15);
        const __m128i off = _mm_set1_epi8(8);
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        __m128 acc2 = _mm_setzero_ps();
        __m128 acc3 = _mm_setzero_ps();

        for (; ib + 1 < nb; ib += 2) {
            const __m128 d_0_1 = _mm_set1_ps(
                fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d));
            const __m128i tmp_0_1 = _mm_loadu_si128((const __m128i *)x[ib].qs);
            __m128i bx_0 = _mm_sub_epi8(_mm_and_si128(mask4, tmp_0_1), off);
            const __m128i i32_0 = mul_sum_i8_pairs_sse(bx_0, _mm_loadu_si128((const __m128i *)y[ib].qs));
            __m128i bx_1 = _mm_sub_epi8(_mm_and_si128(mask4, _mm_srli_epi64(tmp_0_1, 4)), off);
            const __m128i i32_1 = mul_sum_i8_pairs_sse(bx_1, _mm_loadu_si128((const __m128i *)(y[ib].qs + 16)));

            const __m128 d_2_3 = _mm_set1_ps(
                fp16_to_fp32_lookup(x[ib + 1].d) * fp16_to_fp32_lookup(y[ib + 1].d));
            const __m128i tmp_2_3 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
            __m128i bx_2 = _mm_sub_epi8(_mm_and_si128(mask4, tmp_2_3), off);
            const __m128i i32_2 = mul_sum_i8_pairs_sse(bx_2, _mm_loadu_si128((const __m128i *)y[ib + 1].qs));
            __m128i bx_3 = _mm_sub_epi8(_mm_and_si128(mask4, _mm_srli_epi64(tmp_2_3, 4)), off);
            const __m128i i32_3 = mul_sum_i8_pairs_sse(bx_3, _mm_loadu_si128((const __m128i *)(y[ib + 1].qs + 16)));

            acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(i32_0), d_0_1));
            acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(i32_1), d_0_1));
            acc2 = _mm_add_ps(acc2, _mm_mul_ps(_mm_cvtepi32_ps(i32_2), d_2_3));
            acc3 = _mm_add_ps(acc3, _mm_mul_ps(_mm_cvtepi32_ps(i32_3), d_2_3));
        }
        sumf = hsum_sse(_mm_add_ps(_mm_add_ps(acc0, acc1), _mm_add_ps(acc2, acc3)));
    }

#else
    /* Scalar fallback (same as llama.cpp generic path) */
#endif

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;
        for (int j = 0; j < 16; ++j) {
            const int v0 = (x[ib].qs[j] & 0x0F) - 8;
            const int v1 = (x[ib].qs[j] >> 4) - 8;
            sumi0 += v0 * y[ib].qs[j];
            sumi1 += v1 * y[ib].qs[j + 16];
        }
        sumf += (float)(sumi0 + sumi1) * fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);
    }

    return sumf;
}

/* ================================================================
 * vec_dot_iq4_nl_q8_0: IQ4_NL weights x Q8_0 input (int8 MAC)
 * Identical structure to vec_dot_q4_0_q8_0, but uses LUT-based
 * dequant instead of linear (nibble-8).
 *
 * IQ4_NL: 16 bytes qs + 2 bytes d(FP16) per 32 values.
 * Q8_0: 32 bytes qs + 2 bytes d(FP16) per 32 values.
 * Both use block size 32.
 * ================================================================ */
float vec_dot_iq4_nl_q8_0(const void *vx, const void *wy, int n) {
    const block_iq4_nl *x = (const block_iq4_nl *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    int nb = n / 32;
    int ib = 0;
    float sumf = 0;

#if defined(PICOLM_AVX512)
    /* AVX-512: 2 blocks per iteration (64 values), VPSHUFB LUT lookup + VNNI dot.
     * Each block: 16 bytes qs -> low/high nibble VPSHUFB -> 32 int8 values.
     * Two blocks' int8 data combined into __m512i for mul_sum_i8_pairs_avx512. */
    {
        __m512 acc = _mm512_setzero_ps();
        const __m128i iq4lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
        const __m128i mask4 = _mm_set1_epi8(15);

        for (; ib + 1 < nb; ib += 2) {
            /* Block ib: IQ4_NL LUT dequant -> 32 int8 */
            const __m128i qs0 = _mm_loadu_si128((const __m128i *)x[ib].qs);
            const __m128i q4lo0 = _mm_and_si128(mask4, qs0);
            const __m128i q4hi0 = _mm_and_si128(mask4, _mm_srli_epi16(qs0, 4));
            const __m128i qx0_lo = _mm_shuffle_epi8(iq4lut, q4lo0);
            const __m128i qx0_hi = _mm_shuffle_epi8(iq4lut, q4hi0);
            const __m256i qx0 = _mm256_insertf128_si256(_mm256_castsi128_si256(qx0_lo), qx0_hi, 1);

            /* Block ib+1: IQ4_NL LUT dequant -> 32 int8 */
            const __m128i qs1 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
            const __m128i q4lo1 = _mm_and_si128(mask4, qs1);
            const __m128i q4hi1 = _mm_and_si128(mask4, _mm_srli_epi16(qs1, 4));
            const __m128i qx1_lo = _mm_shuffle_epi8(iq4lut, q4lo1);
            const __m128i qx1_hi = _mm_shuffle_epi8(iq4lut, q4hi1);
            const __m256i qx1 = _mm256_insertf128_si256(_mm256_castsi128_si256(qx1_lo), qx1_hi, 1);

            /* Combine into 512-bit: 64 dequantized int8 values */
            const __m512i qx = _mm512_inserti64x4(_mm512_castsi256_si512(qx0), qx1, 1);

            /* Q8_0 activations: 64 int8 values (2 blocks) */
            const __m256i qy0 = _mm256_loadu_si256((const __m256i *)y[ib].qs);
            const __m256i qy1 = _mm256_loadu_si256((const __m256i *)y[ib + 1].qs);
            const __m512i qy = _mm512_inserti64x4(_mm512_castsi256_si512(qy0), qy1, 1);

            const __m512i dot = mul_sum_i8_pairs_avx512(qx, qy);
            const __m512 f = _mm512_cvtepi32_ps(dot);

            float d0 = fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);
            float d1 = fp16_to_fp32_lookup(x[ib + 1].d) * fp16_to_fp32_lookup(y[ib + 1].d);
            const __m512 dvec = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)),
                                                     _mm256_set1_ps(d1), 1);
            acc = _mm512_fmadd_ps(f, dvec, acc);
        }
        sumf = _mm512_reduce_add_ps(acc);
    }

#elif defined(PICOLM_AVX2)
    {
        __m256 acc = _mm256_setzero_ps();
        /* LUT table loaded once: 2x __m128i for low/high nibble lookup.
         * _mm_shuffle_epi8 uses the low 4 bits as index, ignores high bits. */
        const __m128i iq4lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);

        for (; ib < nb; ++ib) {
            const __m256 d = _mm256_set1_ps(
                fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d));
            /* Load 16 qs bytes, split into low/high nibbles, lookup each via LUT */
            const __m128i qs = _mm_loadu_si128((const __m128i *)x[ib].qs);
            const __m128i q4lo = _mm_and_si128(_mm_set1_epi8(15), qs);
            const __m128i q4hi = _mm_and_si128(_mm_set1_epi8(15), _mm_srli_epi16(qs, 4));
            const __m128i qx_lo = _mm_shuffle_epi8(iq4lut, q4lo);
            const __m128i qx_hi = _mm_shuffle_epi8(iq4lut, q4hi);
            const __m256i qx = _mm256_insertf128_si256(_mm256_castsi128_si256(qx_lo), qx_hi, 1);
            const __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);
            acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc);
        }
        sumf = hsum_avx(acc);
    }

#elif defined(PICOLM_AVX)
    {
        __m256 accum = _mm256_setzero_ps();
        const __m128i mask4 = _mm_set1_epi8(15);
        const __m128i iq4lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);

        for (; ib + 1 < nb; ib += 2) {
            /* AVX: process 2 blocks at once with 4 accumulators */
            {
                const __m128i qs1 = _mm_loadu_si128((const __m128i *)x[ib].qs);
                const __m128i q4lo1 = _mm_and_si128(mask4, qs1);
                const __m128i q4hi1 = _mm_and_si128(mask4, _mm_srli_epi16(qs1, 4));
                const __m128i qx1_lo = _mm_shuffle_epi8(iq4lut, q4lo1);
                const __m128i qx1_hi = _mm_shuffle_epi8(iq4lut, q4hi1);
                const __m128i q81_0 = _mm_loadu_si128((const __m128i *)y[ib].qs);
                const __m128i q81_1 = _mm_loadu_si128((const __m128i *)y[ib].qs + 1);
                const __m128i p16_1_0 = mul_add_epi8_sse(qx1_lo, q81_0);
                const __m128i p16_1_1 = mul_add_epi8_sse(qx1_hi, q81_1);
                const __m128i qs2 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
                const __m128i q4lo2 = _mm_and_si128(mask4, qs2);
                const __m128i q4hi2 = _mm_and_si128(mask4, _mm_srli_epi16(qs2, 4));
                const __m128i qx2_lo = _mm_shuffle_epi8(iq4lut, q4lo2);
                const __m128i qx2_hi = _mm_shuffle_epi8(iq4lut, q4hi2);
                const __m128i q82_0 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs);
                const __m128i q82_1 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs + 1);
                const __m128i p16_2_0 = mul_add_epi8_sse(qx2_lo, q82_0);
                const __m128i p16_2_1 = mul_add_epi8_sse(qx2_hi, q82_1);
                const __m128i p_1 = _mm_add_epi16(p16_1_0, p16_1_1);
                const __m128i p_2 = _mm_add_epi16(p16_2_0, p16_2_1);
                __m256 p = sum_i16_pairs_float(p_2, p_1);
                float d0 = fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);
                float d1 = fp16_to_fp32_lookup(x[ib + 1].d) * fp16_to_fp32_lookup(y[ib + 1].d);
                __m256 deltas = _mm256_set_m128(_mm_set1_ps(d1), _mm_set1_ps(d0));
                accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
            }
        }
        sumf = hsum_avx(accum);
    }

#elif defined(PICOLM_NEON)
    /* Plain NEON: vmull_s8 + vpaddlq_s16 with LUT-based dequant.
     * Uses vqtbl1q_u8 for the 16-entry LUT lookup on each nibble.
     * BUG FIX: vqtbl1q_u8 uses the full byte as index, so we must mask
     * low nibble with vandq_u8(mask4, qx). High nibble via vshrq_n_u8
     * is already in range 0-15 (shifted by 4 bits). */
    {
        const uint8x16_t iq4lut = vld1q_u8((const uint8_t *)kvalues_iq4nl);

        for (; ib + 1 < nb; ib += 2) {
            float d0 = fp16_to_fp32_lookup(x[ib + 0].d) * fp16_to_fp32_lookup(y[ib + 0].d);
            float d1 = fp16_to_fp32_lookup(x[ib + 1].d) * fp16_to_fp32_lookup(y[ib + 1].d);

            /* Block ib: LUT lookup for low and high nibbles */
            {
                const uint8x16_t qx = vld1q_u8(x[ib].qs);
                const uint8x16_t qx_lo = vandq_u8(vdupq_n_u8(0x0F), qx);
                const uint8x16_t qx_hi = vshrq_n_u8(qx, 4);
                const int8x16_t qy0 = vld1q_s8(y[ib].qs);
                const int8x16_t qy1 = vld1q_s8(y[ib].qs + 16);
                int8x16_t qxl = vreinterpretq_s8_u8(vqtbl1q_u8(iq4lut, qx_lo));
                int8x16_t qxh = vreinterpretq_s8_u8(vqtbl1q_u8(iq4lut, qx_hi));
                int16x8_t p0 = vmull_s8(vget_low_s8(qxl), vget_low_s8(qy0));
                int16x8_t p1 = vmull_s8(vget_high_s8(qxl), vget_high_s8(qy0));
                int16x8_t p2 = vmull_s8(vget_low_s8(qxh), vget_low_s8(qy1));
                int16x8_t p3 = vmull_s8(vget_high_s8(qxh), vget_high_s8(qy1));
                int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                        vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                sumf += d0 * (float)vaddvq_s32(s);
            }
            /* Block ib+1 */
            {
                const uint8x16_t qx = vld1q_u8(x[ib + 1].qs);
                const uint8x16_t qx_lo = vandq_u8(vdupq_n_u8(0x0F), qx);
                const uint8x16_t qx_hi = vshrq_n_u8(qx, 4);
                const int8x16_t qy0 = vld1q_s8(y[ib + 1].qs);
                const int8x16_t qy1 = vld1q_s8(y[ib + 1].qs + 16);
                int8x16_t qxl = vreinterpretq_s8_u8(vqtbl1q_u8(iq4lut, qx_lo));
                int8x16_t qxh = vreinterpretq_s8_u8(vqtbl1q_u8(iq4lut, qx_hi));
                int16x8_t p0 = vmull_s8(vget_low_s8(qxl), vget_low_s8(qy0));
                int16x8_t p1 = vmull_s8(vget_high_s8(qxl), vget_high_s8(qy0));
                int16x8_t p2 = vmull_s8(vget_low_s8(qxh), vget_low_s8(qy1));
                int16x8_t p3 = vmull_s8(vget_high_s8(qxh), vget_high_s8(qy1));
                int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                        vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                sumf += d1 * (float)vaddvq_s32(s);
            }
        }
        /* Tail: single block */
        for (; ib < nb; ib++) {
            float d0 = fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);
            const uint8x16_t qx = vld1q_u8(x[ib].qs);
            const uint8x16_t qx_lo = vandq_u8(vdupq_n_u8(0x0F), qx);
            const uint8x16_t qx_hi = vshrq_n_u8(qx, 4);
            const int8x16_t qy0 = vld1q_s8(y[ib].qs);
            const int8x16_t qy1 = vld1q_s8(y[ib].qs + 16);
            int8x16_t qxl = vreinterpretq_s8_u8(vqtbl1q_u8(iq4lut, qx_lo));
            int8x16_t qxh = vreinterpretq_s8_u8(vqtbl1q_u8(iq4lut, qx_hi));
            int16x8_t p0 = vmull_s8(vget_low_s8(qxl), vget_low_s8(qy0));
            int16x8_t p1 = vmull_s8(vget_high_s8(qxl), vget_high_s8(qy0));
            int16x8_t p2 = vmull_s8(vget_low_s8(qxh), vget_low_s8(qy1));
            int16x8_t p3 = vmull_s8(vget_high_s8(qxh), vget_high_s8(qy1));
            int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                    vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
            sumf += d0 * (float)vaddvq_s32(s);
        }
    }

#else
    /* Scalar fallback */
#endif

    for (; ib < nb; ++ib) {
        int sumi0 = 0;
        int sumi1 = 0;
        for (int j = 0; j < 16; ++j) {
            const int v0 = kvalues_iq4nl[x[ib].qs[j] & 0x0F];
            const int v1 = kvalues_iq4nl[x[ib].qs[j] >> 4];
            sumi0 += v0 * y[ib].qs[j];
            sumi1 += v1 * y[ib].qs[j + 16];
        }
        sumf += (float)(sumi0 + sumi1) * fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);
    }

    return sumf;
}

/* iq4_nl_row_to_q8_0_shadow: Convert IQ4_NL row to Q8_0 for batched reuse.
 * IQ4_NL dequant = kvalues_iq4nl[nibble] (not linear like Q4_0).
 * The output Q8_0 stores int8 values directly with a d=1 scale, since
 * the LUT values are already the final int8 values. The IQ4_NL's own
 * d scale is carried in a separate float array (like Q8_0 delta arrays). */
void iq4_nl_row_to_q8_0_shadow(const void *iq4_row, void *q8_row_out, int n) {
    const block_iq4_nl *iq4 = (const block_iq4_nl *)iq4_row;
    block_q8_0 *q8 = (block_q8_0 *)q8_row_out;
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        q8[b].d = iq4[b].d;
        for (int j = 0; j < 16; j++) {
            uint8_t byte = iq4[b].qs[j];
            q8[b].qs[j]      = (int8_t)kvalues_iq4nl[byte & 0x0F];
            q8[b].qs[j + 16] = (int8_t)kvalues_iq4nl[byte >> 4];
        }
    }
}

/* ================================================================
 * vec_dot_mxfp4_q8_0: MXFP4 weights x Q8_0 input (int8 MAC)
 *
 * MXFP4: 17 bytes per 32 values (uint8_t E8M0 scale + 16 nibble bytes).
 * Q8_0:  34 bytes per 32 values (uint16_t FP16 d + int8 qs[32]).
 * Same nibble layout as Q4_0/IQ4_NL; values come from the E2M1 LUT
 * kvalues_mxfp4[], scale is e8m0_to_fp32_half(e) (not an FP16 field).
 * Ported from llama.cpp ggml_vec_dot_mxfp4_q8_0 / ggml_vec_dot_mxfp4_q8_0_generic.
 * ================================================================ */
float vec_dot_mxfp4_q8_0(const void *vx, const void *wy, int n) {
    const block_mxfp4 *x = (const block_mxfp4 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    int nb = n / 32;
    int ib = 0;
    float sumf = 0;

#if defined(PICOLM_AVX512)
    /* AVX-512: 2 blocks per iteration (64 values), VPSHUFB LUT + VNNI dot */
    {
        __m512 acc = _mm512_setzero_ps();
        const __m128i fp4lut = _mm_loadu_si128((const __m128i *)kvalues_mxfp4);
        const __m128i mask4 = _mm_set1_epi8(15);

        for (; ib + 1 < nb; ib += 2) {
            const __m128i qs0 = _mm_loadu_si128((const __m128i *)x[ib].qs);
            const __m128i qx0_lo = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, qs0));
            const __m128i qx0_hi = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, _mm_srli_epi16(qs0, 4)));
            const __m256i qx0 = _mm256_insertf128_si256(_mm256_castsi128_si256(qx0_lo), qx0_hi, 1);

            const __m128i qs1 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
            const __m128i qx1_lo = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, qs1));
            const __m128i qx1_hi = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, _mm_srli_epi16(qs1, 4)));
            const __m256i qx1 = _mm256_insertf128_si256(_mm256_castsi128_si256(qx1_lo), qx1_hi, 1);

            const __m512i qx = _mm512_inserti64x4(_mm512_castsi256_si512(qx0), qx1, 1);
            const __m256i qy0 = _mm256_loadu_si256((const __m256i *)y[ib].qs);
            const __m256i qy1 = _mm256_loadu_si256((const __m256i *)y[ib + 1].qs);
            const __m512i qy = _mm512_inserti64x4(_mm512_castsi256_si512(qy0), qy1, 1);

            const __m512 f = _mm512_cvtepi32_ps(mul_sum_i8_pairs_avx512(qx, qy));
            float d0 = fp16_to_fp32_lookup(y[ib].d)     * picolm_e8m0_to_fp32_half(x[ib].e);
            float d1 = fp16_to_fp32_lookup(y[ib + 1].d) * picolm_e8m0_to_fp32_half(x[ib + 1].e);
            const __m512 dvec = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)),
                                                     _mm256_set1_ps(d1), 1);
            acc = _mm512_fmadd_ps(f, dvec, acc);
        }
        sumf = _mm512_reduce_add_ps(acc);
    }

#elif defined(PICOLM_AVX2)
    {
        __m256 acc = _mm256_setzero_ps();
        const __m128i fp4lut = _mm_loadu_si128((const __m128i *)kvalues_mxfp4);
        const __m128i mask4 = _mm_set1_epi8(15);

        for (; ib < nb; ++ib) {
            const __m256 d = _mm256_set1_ps(
                fp16_to_fp32_lookup(y[ib].d) * picolm_e8m0_to_fp32_half(x[ib].e));
            const __m128i qs = _mm_loadu_si128((const __m128i *)x[ib].qs);
            const __m128i qx_lo = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, qs));
            const __m128i qx_hi = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, _mm_srli_epi16(qs, 4)));
            const __m256i qx = _mm256_insertf128_si256(_mm256_castsi128_si256(qx_lo), qx_hi, 1);
            const __m256i qy = _mm256_loadu_si256((const __m256i *)y[ib].qs);
            acc = _mm256_fmadd_ps(d, mul_sum_i8_pairs_float(qx, qy), acc);
        }
        sumf = hsum_avx(acc);
    }

#elif defined(PICOLM_AVX)
    {
        __m256 accum = _mm256_setzero_ps();
        const __m128i mask4 = _mm_set1_epi8(15);
        const __m128i fp4lut = _mm_loadu_si128((const __m128i *)kvalues_mxfp4);

        for (; ib + 1 < nb; ib += 2) {
            const __m128i qs1 = _mm_loadu_si128((const __m128i *)x[ib].qs);
            const __m128i qx1_lo = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, qs1));
            const __m128i qx1_hi = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, _mm_srli_epi16(qs1, 4)));
            const __m128i q81_0 = _mm_loadu_si128((const __m128i *)y[ib].qs);
            const __m128i q81_1 = _mm_loadu_si128((const __m128i *)y[ib].qs + 1);
            const __m128i p16_1_0 = mul_add_epi8_sse(qx1_lo, q81_0);
            const __m128i p16_1_1 = mul_add_epi8_sse(qx1_hi, q81_1);
            const __m128i qs2 = _mm_loadu_si128((const __m128i *)x[ib + 1].qs);
            const __m128i qx2_lo = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, qs2));
            const __m128i qx2_hi = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, _mm_srli_epi16(qs2, 4)));
            const __m128i q82_0 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs);
            const __m128i q82_1 = _mm_loadu_si128((const __m128i *)y[ib + 1].qs + 1);
            const __m128i p16_2_0 = mul_add_epi8_sse(qx2_lo, q82_0);
            const __m128i p16_2_1 = mul_add_epi8_sse(qx2_hi, q82_1);
            const __m128i p_1 = _mm_add_epi16(p16_1_0, p16_1_1);
            const __m128i p_2 = _mm_add_epi16(p16_2_0, p16_2_1);
            __m256 p = sum_i16_pairs_float(p_2, p_1);
            float d0 = fp16_to_fp32_lookup(y[ib].d)     * picolm_e8m0_to_fp32_half(x[ib].e);
            float d1 = fp16_to_fp32_lookup(y[ib + 1].d) * picolm_e8m0_to_fp32_half(x[ib + 1].e);
            __m256 deltas = _mm256_set_m128(_mm_set1_ps(d1), _mm_set1_ps(d0));
            accum = _mm256_add_ps(_mm256_mul_ps(deltas, p), accum);
        }
        sumf = hsum_avx(accum);
    }

#elif defined(PICOLM_NEON)
    {
        const uint8x16_t fp4lut = vld1q_u8((const uint8_t *)kvalues_mxfp4);
        for (; ib + 1 < nb; ib += 2) {
            float d0 = fp16_to_fp32_lookup(y[ib + 0].d) * picolm_e8m0_to_fp32_half(x[ib + 0].e);
            float d1 = fp16_to_fp32_lookup(y[ib + 1].d) * picolm_e8m0_to_fp32_half(x[ib + 1].e);
            {
                const uint8x16_t qx = vld1q_u8(x[ib].qs);
                const uint8x16_t qx_lo = vandq_u8(vdupq_n_u8(0x0F), qx);
                const uint8x16_t qx_hi = vshrq_n_u8(qx, 4);
                const int8x16_t qy0 = vld1q_s8(y[ib].qs);
                const int8x16_t qy1 = vld1q_s8(y[ib].qs + 16);
                int8x16_t qxl = vreinterpretq_s8_u8(vqtbl1q_u8(fp4lut, qx_lo));
                int8x16_t qxh = vreinterpretq_s8_u8(vqtbl1q_u8(fp4lut, qx_hi));
                int16x8_t p0 = vmull_s8(vget_low_s8(qxl), vget_low_s8(qy0));
                int16x8_t p1 = vmull_s8(vget_high_s8(qxl), vget_high_s8(qy0));
                int16x8_t p2 = vmull_s8(vget_low_s8(qxh), vget_low_s8(qy1));
                int16x8_t p3 = vmull_s8(vget_high_s8(qxh), vget_high_s8(qy1));
                int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                        vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                sumf += d0 * (float)vaddvq_s32(s);
            }
            {
                const uint8x16_t qx = vld1q_u8(x[ib + 1].qs);
                const uint8x16_t qx_lo = vandq_u8(vdupq_n_u8(0x0F), qx);
                const uint8x16_t qx_hi = vshrq_n_u8(qx, 4);
                const int8x16_t qy0 = vld1q_s8(y[ib + 1].qs);
                const int8x16_t qy1 = vld1q_s8(y[ib + 1].qs + 16);
                int8x16_t qxl = vreinterpretq_s8_u8(vqtbl1q_u8(fp4lut, qx_lo));
                int8x16_t qxh = vreinterpretq_s8_u8(vqtbl1q_u8(fp4lut, qx_hi));
                int16x8_t p0 = vmull_s8(vget_low_s8(qxl), vget_low_s8(qy0));
                int16x8_t p1 = vmull_s8(vget_high_s8(qxl), vget_high_s8(qy0));
                int16x8_t p2 = vmull_s8(vget_low_s8(qxh), vget_low_s8(qy1));
                int16x8_t p3 = vmull_s8(vget_high_s8(qxh), vget_high_s8(qy1));
                int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                        vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                sumf += d1 * (float)vaddvq_s32(s);
            }
        }
    }

#else
    /* Scalar fallback */
#endif

    for (; ib < nb; ++ib) {
        const float d = fp16_to_fp32_lookup(y[ib].d) * picolm_e8m0_to_fp32_half(x[ib].e);
        int sumi0 = 0;
        int sumi1 = 0;
        for (int j = 0; j < 16; ++j) {
            const int v0 = kvalues_mxfp4[x[ib].qs[j] & 0x0F];
            const int v1 = kvalues_mxfp4[x[ib].qs[j] >> 4];
            sumi0 += v0 * y[ib].qs[j];
            sumi1 += v1 * y[ib].qs[j + 16];
        }
        sumf += (float)(sumi0 + sumi1) * d;
    }

    return sumf;
}

/* ================================================================
 * vec_dot_iq4_xs_q8_k: IQ4_XS weights x Q8_K input (int8 MAC)
 *
 * IQ4_XS: 136 bytes per block (QK_K=256 values).
 *   d (FP16) + scales_h (16-bit) + scales_l[4] + qs[128]
 *   8 sub-scales, each 6 bits (4 low from scales_l, 2 high from scales_h)
 *   scale = (scales_l_nib | (scales_h_nib << 4)) - 32
 *   dequant: val = d * scale[subblock] * kvalues_iq4nl[nibble]
 *
 * Q8_K: 290 bytes per block (QK_K=256 values).
 *   d (float) + qs[256]
 *
 * Strategy: LUT-based dequant -> int8, multiply by per-subblock scale,
 * accumulate with Q8_K activations.
 * ================================================================ */
float vec_dot_iq4_xs_q8_k(const void *vx, const void *wy, int n) {
    const block_iq4_xs *x = (const block_iq4_xs *)vx;
    const block_q8_K *y = (const block_q8_K *)wy;
    int nb = n / QK_K;
    float sumf = 0.0f;

#if defined(PICOLM_AVX2) && defined(__AVX2__) && !defined(PICOLM_FORCE_SCALAR)
    vec_dot_iq4_xs_q8_k_avx2(vx, wy, n, &sumf);
#elif defined(PICOLM_NEON) && !defined(PICOLM_FORCE_SCALAR)
    vec_dot_iq4_xs_q8_k_neon(vx, wy, n, &sumf);
#else
    /* Scalar fallback */
    for (int ibl = 0; ibl < nb; ++ibl) {
        const uint8_t *qs = x[ibl].qs;
        const int8_t *q8 = y[ibl].qs;
        float dd = fp16_to_fp32_lookup(x[ibl].d) * y[ibl].d;
        int sumi = 0;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            int ls = ((x[ibl].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((x[ibl].scales_h >> (2 * ib)) & 3) << 4);
            ls -= 32;
            for (int j = 0; j < 16; ++j) {
                sumi += kvalues_iq4nl[qs[j] & 0xf] * q8[j] * ls;
                sumi += kvalues_iq4nl[qs[j] >> 4] * q8[j + 16] * ls;
            }
            qs += 16;
            q8 += 32;
        }
        sumf += dd * (float)sumi;
    }
#endif

    return sumf;
}

/* vec_dot_iq4_xs_f32: IQ4_XS weights x F32 input (dequant+dot fallback) */
float vec_dot_iq4_xs_f32(const void *vx, const float *x, int n) {
    const block_iq4_xs *b = (const block_iq4_xs *)vx;
    int nb = n / QK_K;
    float sumf = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d = fp16_to_fp32_lookup(b[ibl].d);
        const uint8_t *qs = b[ibl].qs;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            int ls = ((b[ibl].scales_l[ib / 2] >> (4 * (ib % 2))) & 0xf) | (((b[ibl].scales_h >> (2 * ib)) & 3) << 4);
            float dl = d * (ls - 32);
            for (int j = 0; j < 16; ++j) {
                sumf += dl * (float)kvalues_iq4nl[qs[j] & 0xf] * x[j + 0];
                sumf += dl * (float)kvalues_iq4nl[qs[j] >> 4] * x[j + 16];
            }
            qs += 16;
            x += 32;
        }
    }
    return sumf;
}

/* IQ4_NL_R4 x Q8_0 scalar vec_dot (single row, row 0).
 * Interleaving: 4 groups of 4 bytes per row, at offsets 0,16,32,48.
 * Each byte produces 2 dequant values at non-contiguous output positions:
 *   qs[4*r+i+ 0]: low->out[i+0], high->out[i+8]
 *   qs[4*r+i+16]: low->out[i+16], high->out[i+24]
 *   qs[4*r+i+32]: low->out[i+4], high->out[i+12]
 *   qs[4*r+i+48]: low->out[i+20], high->out[i+28]
 * Match each dequant value with the corresponding activation index. */
float vec_dot_iq4_nl_r4_q8_0(const void *vx, const void *wy, int n) {
    const block_iq4_nl_r4 *xb = (const block_iq4_nl_r4 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    int nb = n / 32;
    float sumf = 0.0f;

    for (int ib = 0; ib < nb; ib++) {
        float dd = fp16_to_fp32_lookup(xb[ib].d[0]) * fp16_to_fp32_lookup(y[ib].d);
        const uint8_t *qs = xb[ib].qs;
        const int8_t *ya = y[ib].qs;
        int sumi = 0;
        for (int i = 0; i < 4; i++) {
            uint8_t b0 = qs[0 + i];
            uint8_t b1 = qs[16 + i];
            uint8_t b2 = qs[32 + i];
            uint8_t b3 = qs[48 + i];
            sumi += kvalues_iq4nl[b0 & 0xf] * ya[i + 0];
            sumi += kvalues_iq4nl[b0 >> 4] * ya[i + 8];
            sumi += kvalues_iq4nl[b1 & 0xf] * ya[i + 16];
            sumi += kvalues_iq4nl[b1 >> 4] * ya[i + 24];
            sumi += kvalues_iq4nl[b2 & 0xf] * ya[i + 4];
            sumi += kvalues_iq4nl[b2 >> 4] * ya[i + 12];
            sumi += kvalues_iq4nl[b3 & 0xf] * ya[i + 20];
            sumi += kvalues_iq4nl[b3 >> 4] * ya[i + 28];
        }
        sumf += (float)sumi * dd;
    }
    return sumf;
}

/* IQ4_NL_R4 x Q8_0 batched vec_dot: 4 rows at once. */
void vec_dot_iq4_nl_r4_q8_0_batch4(const void *vx, const void *wy, int n, float *out) {
    const block_iq4_nl_r4 *xb = (const block_iq4_nl_r4 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    int nb = n / 32;

#if defined(PICOLM_AVX2)
    vec_dot_iq4_nl_r4_q8_0_avx2(vx, wy, n, out, 4);
#else
    /* Scalar: process each of 4 rows individually from interleaved data.
     * Row r: qs[4*r+i+offset] for offset = 0,16,32,48 and i=0..3.
     * Each byte produces 2 values at non-contiguous positions. */
    for (int r = 0; r < 4; r++) {
        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ib++) {
            float dd = fp16_to_fp32_lookup(xb[ib].d[r]) * fp16_to_fp32_lookup(y[ib].d);
            const uint8_t *qs = xb[ib].qs;
            const int8_t *ya = y[ib].qs;
            int sumi = 0;
            for (int i = 0; i < 4; i++) {
                uint8_t b0 = qs[4*r+i+ 0];
                uint8_t b1 = qs[4*r+i+16];
                uint8_t b2 = qs[4*r+i+32];
                uint8_t b3 = qs[4*r+i+48];
                sumi += kvalues_iq4nl[b0 & 0xf] * ya[i + 0];
                sumi += kvalues_iq4nl[b0 >> 4] * ya[i + 8];
                sumi += kvalues_iq4nl[b1 & 0xf] * ya[i + 16];
                sumi += kvalues_iq4nl[b1 >> 4] * ya[i + 24];
                sumi += kvalues_iq4nl[b2 & 0xf] * ya[i + 4];
                sumi += kvalues_iq4nl[b2 >> 4] * ya[i + 12];
                sumi += kvalues_iq4nl[b3 & 0xf] * ya[i + 20];
                sumi += kvalues_iq4nl[b3 >> 4] * ya[i + 28];
            }
            sumf += (float)sumi * dd;
        }
        out[r] = sumf;
    }
#endif
}

void q4_0_row_to_q8_0_shadow(const void *q4_row, void *q8_row_out, int n) {
    const block_q4_0 *q4 = (const block_q4_0 *)q4_row;
    block_q8_0 *q8 = (block_q8_0 *)q8_row_out;
    int nb = n / 32;
    for (int b = 0; b < nb; b++) {
        q8[b].d = q4[b].d; /* same fp16 scale bits -- no conversion needed */
        for (int j = 0; j < 16; j++) {
            uint8_t byte = q4[b].qs[j];
            q8[b].qs[j]      = (int8_t)(byte & 0x0F) - 8;
            q8[b].qs[j + 16] = (int8_t)(byte >> 4)    - 8;
        }
    }
}

float vec_dot_q8_0_q8_0(const void *qx, const void *qw, int n) {
    const block_q8_0 *x = (const block_q8_0 *)qx;
    const block_q8_0 *w = (const block_q8_0 *)qw;
    int nb = n / 32;
    float sumf = 0.0f;
    int i = 0;
#if defined(PICOLM_PS)
    /* PowerPC paired-singles: psq_l (int8->float) + ps_madd (2 FMA per instr).
     * Processes 4 int8 pairs per loop iteration. Requires GQR7=s8 (ps_init_gqr).
     * Adapted from iiama2.c (Broadway/Wii paired-singles). */
    {
        float block_sum;
        for (i = 0; i < nb; i++) {
            ps_q8_row_dot(x[i].qs, w[i].qs, 32, &block_sum);
            float dx = fp16_to_fp32_lookup(x[i].d);
            float dw = fp16_to_fp32_lookup(w[i].d);
            sumf += block_sum * dx * dw;
        }
    }
    return sumf;
#elif !defined(PICOLM_VNNI) && !defined(PICOLM_I8MM) && !defined(PICOLM_NEON) && !defined(PICOLM_AVX2) && !defined(PICOLM_AVX) && !defined(PICOLM_SSSE3)
    /* Pure scalar path: no SIMD available */
    for (i = 0; i < nb; i++) {
        int sumi = 0;
        for (int j = 0; j < 32; j++) sumi += x[i].qs[j] * w[i].qs[j];
        sumf += (float)sumi * fp16_to_fp32_lookup(x[i].d) * fp16_to_fp32_lookup(w[i].d);
    }
    return sumf;
#endif

#ifdef PICOLM_VNNI
    /* AVX-512 VNNI: dpbusd + sign trick for signed int8 MAC.
     * dpbusd(zero, abs(x), sign(y,x)) = sum(x*y) for signed int8.
     * Server CPUs have AVX512-VNNI (not client AVX-VNNI),
     * so we use 256-bit dpbusd via __AVX512VL__. */
    __m256 acc = _mm256_setzero_ps();
    for (i = 0; i + 1 < nb; i += 2) {
        __m256i qx0 = _mm256_loadu_si256((const __m256i *)x[i].qs);
        __m256i qw0 = _mm256_loadu_si256((const __m256i *)w[i].qs);
        __m256i qx1 = _mm256_loadu_si256((const __m256i *)x[i+1].qs);
        __m256i qw1 = _mm256_loadu_si256((const __m256i *)w[i+1].qs);

        __m256i ax0 = _mm256_sign_epi8(qx0, qx0);
        __m256i sx0 = _mm256_sign_epi8(qw0, qx0);
        __m256i s0 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax0, sx0);

        __m256i ax1 = _mm256_sign_epi8(qx1, qx1);
        __m256i sx1 = _mm256_sign_epi8(qw1, qx1);
        __m256i s1 = _mm256_dpbusd_epi32(_mm256_setzero_si256(), ax1, sx1);

        __m256 f0 = _mm256_cvtepi32_ps(s0);
        __m256 f1 = _mm256_cvtepi32_ps(s1);

        float d0 = fp16_to_fp32_lookup(x[i].d) * fp16_to_fp32_lookup(w[i].d);
        float d1 = fp16_to_fp32_lookup(x[i+1].d) * fp16_to_fp32_lookup(w[i+1].d);
        __m256 dd0 = _mm256_set1_ps(d0);
        __m256 dd1 = _mm256_set1_ps(d1);

        acc = _mm256_add_ps(_mm256_mul_ps(f0, dd0), _mm256_add_ps(_mm256_mul_ps(f1, dd1), acc));
    }
    sumf = hsum_avx(acc);

#elif defined(PICOLM_I8MM)
    /* I8MM: vmmlaq_s32 (smmla) is a 2x2 int8 matrix multiply, NOT a dot product.
     * vmmlaq_s32(acc, a, b) treats a and b as 2-row x 8-col matrices:
     *   result[0] = dot(a[0:7],   b[0:7])    -- diagonal (dot of low halves)
     *   result[1] = dot(a[0:7],   b[8:15])   -- cross-term (low x high)
     *   result[2] = dot(a[8:15],  b[0:7])    -- cross-term (high x low)
     *   result[3] = dot(a[8:15],  b[8:15])   -- diagonal (dot of high halves)
     * For dot product: use lanes 0+3 only. Lanes 1+2 are cross terms.
     * For 32-element block: two vmmlaq calls (lo+hi), vaddq combines them.
     *   vaddq result[0] = dot(a_lo[0:7],b_lo[0:7]) + dot(a_hi[0:7],b_hi[0:7])
     *   vaddq result[3] = dot(a_lo[8:15],b_lo[8:15]) + dot(a_hi[8:15],b_hi[8:15])
     * Total dot = lane[0] + lane[3]. */
    {
        for (i = 0; i + 3 < nb; i += 4) {
            for (int k = 0; k < 4; k++) {
                int ki = i + k;
                const int8x16_t xi0 = vld1q_s8(x[ki].qs);
                const int8x16_t xi1 = vld1q_s8(x[ki].qs + 16);
                const int8x16_t wi0 = vld1q_s8(w[ki].qs);
                const int8x16_t wi1 = vld1q_s8(w[ki].qs + 16);
                int32x4_t s = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), xi0, wi0),
                                         vmmlaq_s32(vdupq_n_s32(0), xi1, wi1));
                int32_t dot = vgetq_lane_s32(s, 0) + vgetq_lane_s32(s, 3);
                sumf += (float)dot * fp16_to_fp32_lookup(x[ki].d) * fp16_to_fp32_lookup(w[ki].d);
            }
        }
        for (; i + 1 < nb; i += 2) {
            const int8x16_t xi_0 = vld1q_s8(x[i].qs);
            const int8x16_t xi_1 = vld1q_s8(x[i].qs + 16);
            const int8x16_t wi_0 = vld1q_s8(w[i].qs);
            const int8x16_t wi_1 = vld1q_s8(w[i].qs + 16);
            int32x4_t si = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), xi_0, wi_0),
                                      vmmlaq_s32(vdupq_n_s32(0), xi_1, wi_1));
            int32_t dot_i = vgetq_lane_s32(si, 0) + vgetq_lane_s32(si, 3);
            sumf += (float)dot_i * fp16_to_fp32_lookup(x[i].d) * fp16_to_fp32_lookup(w[i].d);

            const int8x16_t xj_0 = vld1q_s8(x[i+1].qs);
            const int8x16_t xj_1 = vld1q_s8(x[i+1].qs + 16);
            const int8x16_t wj_0 = vld1q_s8(w[i+1].qs);
            const int8x16_t wj_1 = vld1q_s8(w[i+1].qs + 16);
            int32x4_t sj = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), xj_0, wj_0),
                                      vmmlaq_s32(vdupq_n_s32(0), xj_1, wj_1));
            int32_t dot_j = vgetq_lane_s32(sj, 0) + vgetq_lane_s32(sj, 3);
            sumf += (float)dot_j * fp16_to_fp32_lookup(x[i+1].d) * fp16_to_fp32_lookup(w[i+1].d);
        }
        for (; i < nb; i++) {
            const int8x16_t xi_0 = vld1q_s8(x[i].qs);
            const int8x16_t xi_1 = vld1q_s8(x[i].qs + 16);
            const int8x16_t wi_0 = vld1q_s8(w[i].qs);
            const int8x16_t wi_1 = vld1q_s8(w[i].qs + 16);
            int32x4_t si = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), xi_0, wi_0),
                                      vmmlaq_s32(vdupq_n_s32(0), xi_1, wi_1));
            int32_t dot_i = vgetq_lane_s32(si, 0) + vgetq_lane_s32(si, 3);
            sumf += (float)dot_i * fp16_to_fp32_lookup(x[i].d) * fp16_to_fp32_lookup(w[i].d);
        }
    }

#elif defined(PICOLM_NEON)
    /* NEON: vmull_s8 + vpaddlq_s16 -> 4 int32 partial sums (8 elements each),
     * convert to float32x4, multiply by d, accumulate in 4-lane float.
     * Matches AVX2's 4-lane accumulation order. */
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (i = 0; i + 1 < nb; i += 2) {
        {
            const int8x16_t x0_0 = vld1q_s8(x[i].qs);
            const int8x16_t x0_1 = vld1q_s8(x[i].qs + 16);
            const int8x16_t w0_0 = vld1q_s8(w[i].qs);
            const int8x16_t w0_1 = vld1q_s8(w[i].qs + 16);
            const int16x8_t p0 = vmull_s8(vget_low_s8(x0_0), vget_low_s8(w0_0));
            const int16x8_t p1 = vmull_s8(vget_high_s8(x0_0), vget_high_s8(w0_0));
            const int16x8_t p2 = vmull_s8(vget_low_s8(x0_1), vget_low_s8(w0_1));
            const int16x8_t p3 = vmull_s8(vget_high_s8(x0_1), vget_high_s8(w0_1));
            const int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                          vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
            const float d = fp16_to_fp32_lookup(x[i].d) * fp16_to_fp32_lookup(w[i].d);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(s), d);
        }
        {
            const int8x16_t x1_0 = vld1q_s8(x[i+1].qs);
            const int8x16_t x1_1 = vld1q_s8(x[i+1].qs + 16);
            const int8x16_t w1_0 = vld1q_s8(w[i+1].qs);
            const int8x16_t w1_1 = vld1q_s8(w[i+1].qs + 16);
            const int16x8_t p0 = vmull_s8(vget_low_s8(x1_0), vget_low_s8(w1_0));
            const int16x8_t p1 = vmull_s8(vget_high_s8(x1_0), vget_high_s8(w1_0));
            const int16x8_t p2 = vmull_s8(vget_low_s8(x1_1), vget_low_s8(w1_1));
            const int16x8_t p3 = vmull_s8(vget_high_s8(x1_1), vget_high_s8(w1_1));
            const int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                          vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
            const float d = fp16_to_fp32_lookup(x[i+1].d) * fp16_to_fp32_lookup(w[i+1].d);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(s), d);
        }
    }
    sumf = vaddvq_f32(acc);

#elif defined(PICOLM_AVX2)
    /* AVX2: load 32 int8 with _mm256_loadu_si256, 256-bit maddubs */
    __m256 acc = _mm256_setzero_ps();
    for (i = 0; i + 1 < nb; i += 2) {
        __m256i qx0 = _mm256_loadu_si256((const __m256i *)x[i].qs);
        __m256i qx1 = _mm256_loadu_si256((const __m256i *)x[i + 1].qs);
        __m256i qw0 = _mm256_loadu_si256((const __m256i *)w[i].qs);
        __m256i qw1 = _mm256_loadu_si256((const __m256i *)w[i + 1].qs);

        __m256i s0 = mul_sum_i8_pairs_avx2(qx0, qw0);
        __m256i s1 = mul_sum_i8_pairs_avx2(qx1, qw1);

        __m256 f0 = _mm256_cvtepi32_ps(s0);
        __m256 f1 = _mm256_cvtepi32_ps(s1);

        float d0 = fp16_to_fp32_lookup(x[i].d) * fp16_to_fp32_lookup(w[i].d);
        float d1 = fp16_to_fp32_lookup(x[i + 1].d) * fp16_to_fp32_lookup(w[i + 1].d);
        __m256 dd0 = _mm256_set1_ps(d0);
        __m256 dd1 = _mm256_set1_ps(d1);

        acc = _mm256_fmadd_ps(f0, dd0, _mm256_fmadd_ps(f1, dd1, acc));
    }
    sumf = hsum_avx(acc);

#elif defined(PICOLM_AVX)
    /* AVX (no AVX2): SSE4.1 maddubs_epi16, 256-bit float accum */
    /* Process 2 blocks per iteration for instruction-level parallelism */
    __m256 acc = _mm256_setzero_ps();
    for (i = 0; i + 1 < nb; i += 2) {
        __m128i qx0 = _mm_loadu_si128((const __m128i *)x[i].qs);
        __m128i qx1 = _mm_loadu_si128((const __m128i *)x[i].qs + 1);
        __m128i qw0 = _mm_loadu_si128((const __m128i *)w[i].qs);
        __m128i qw1 = _mm_loadu_si128((const __m128i *)w[i].qs + 1);
        __m128i qx2 = _mm_loadu_si128((const __m128i *)x[i + 1].qs);
        __m128i qx3 = _mm_loadu_si128((const __m128i *)x[i + 1].qs + 1);
        __m128i qw2 = _mm_loadu_si128((const __m128i *)w[i + 1].qs);
        __m128i qw3 = _mm_loadu_si128((const __m128i *)w[i + 1].qs + 1);

        __m128i p0 = mul_sum_i8_pairs_sse(qx0, qw0);
        __m128i p1 = mul_sum_i8_pairs_sse(qx1, qw1);
        __m128i p2 = mul_sum_i8_pairs_sse(qx2, qw2);
        __m128i p3 = mul_sum_i8_pairs_sse(qx3, qw3);

        __m128i sum0 = _mm_add_epi32(p0, p1);
        __m128i sum1 = _mm_add_epi32(p2, p3);
        __m256 sums = _mm256_cvtepi32_ps(_mm256_set_m128i(sum1, sum0));

        float d0 = fp16_to_fp32_lookup(x[i].d) * fp16_to_fp32_lookup(w[i].d);
        float d1 = fp16_to_fp32_lookup(x[i + 1].d) * fp16_to_fp32_lookup(w[i + 1].d);
        __m256 deltas = _mm256_set_m128(_mm_set1_ps(d1), _mm_set1_ps(d0));
        acc = _mm256_add_ps(_mm256_mul_ps(deltas, sums), acc);
    }
    sumf = hsum_avx(acc);

#elif defined(PICOLM_SSSE3)
    /* SSSE3: process 2 blocks per iteration with 2 accumulators */
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();
    for (i = 0; i + 1 < nb; i += 2) {
        /* Block i */
        __m128i qx0 = _mm_loadu_si128((const __m128i *)x[i].qs);
        __m128i qx1 = _mm_loadu_si128((const __m128i *)x[i].qs + 1);
        __m128i qw0 = _mm_loadu_si128((const __m128i *)w[i].qs);
        __m128i qw1 = _mm_loadu_si128((const __m128i *)w[i].qs + 1);
        __m128i s0 = _mm_add_epi32(mul_sum_i8_pairs_sse(qx0, qw0),
                                    mul_sum_i8_pairs_sse(qx1, qw1));
        float d0 = fp16_to_fp32_lookup(x[i].d) * fp16_to_fp32_lookup(w[i].d);
        __m128 dd0 = _mm_set1_ps(d0);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(s0), dd0));

        /* Block i+1 */
        __m128i qx2 = _mm_loadu_si128((const __m128i *)x[i + 1].qs);
        __m128i qx3 = _mm_loadu_si128((const __m128i *)x[i + 1].qs + 1);
        __m128i qw2 = _mm_loadu_si128((const __m128i *)w[i + 1].qs);
        __m128i qw3 = _mm_loadu_si128((const __m128i *)w[i + 1].qs + 1);
        __m128i s1 = _mm_add_epi32(mul_sum_i8_pairs_sse(qx2, qw2),
                                    mul_sum_i8_pairs_sse(qx3, qw3));
        float d1 = fp16_to_fp32_lookup(x[i + 1].d) * fp16_to_fp32_lookup(w[i + 1].d);
        __m128 dd1 = _mm_set1_ps(d1);
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(s1), dd1));
    }
    sumf = hsum_sse(_mm_add_ps(acc0, acc1));
#endif

    /* Scalar tail for remaining blocks */
    for (; i < nb; i++) {
        int sumi = 0;
        for (int j = 0; j < 32; j++) {
            sumi += x[i].qs[j] * w[i].qs[j];
        }
        sumf += (float)sumi * fp16_to_fp32_lookup(x[i].d) * fp16_to_fp32_lookup(w[i].d);
    }
    return sumf;
}

/* ================================================================
 * vec_dot_q4_0x4_q8_0: Q4_0_4_4 interleaved weights x Q8_0 input
 *
 * Processes 4 rows simultaneously from the interleaved Q4_0_4_4 layout.
 * Adapted from llama.cpp ggml_gemv_q4_0_4x4_q8_0_generic.
 *
 * Layout: block_q4_0x4 with d[4] (FP16) + qs[64] (interleaved nibbles)
 * Interleaving (blocklen=4): for each k=0..3:
 *   qs[k*16 + 0..3]   = row0 nibble-bytes at offset k*4..k*4+3
 *   qs[k*16 + 4..7]   = row1 nibble-bytes at offset k*4..k*4+3
 *   qs[k*16 + 8..11]  = row2 nibble-bytes at offset k*4..k*4+3
 *   qs[k*16 + 12..15] = row3 nibble-bytes at offset k*4..k*4+3
 *
 * Nibbles are XOR'd with 0x88 during repacking. Extraction uses:
 *   v0 = (int8_t)(byte << 4) >> 4  -- sign-extends low nibble
 *   v1 = (int8_t)(byte & 0xF0) >> 4  -- extracts signed high nibble
 *
 * Q8_0 input (y): k*4+0..3 -> first half, k*4+0..3 + 16 -> second half.
 * ================================================================ */
void vec_dot_q4_0x4_q8_0(const void *vx, const void *wy, int n, float *out, int nrows) {
    const block_q4_0x4 *xb = (const block_q4_0x4 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    int nb = n / 32;  /* blocks per row */

#if defined(PICOLM_DOTPROD)
    /* Ported from ggml's ggml_gemv_q4_0_4x4_q8_0 (ggml-cpu/arch/arm/repack.cpp).
     * vdotq_laneq_s32 computes a 4-way signed dot-product-accumulate in one
     * instruction -- no shuffle/blend choreography needed, unlike the AVX2
     * LUT approach above. The `<<4` / `&0xf0U` trick isolates each nibble
     * into the top of its byte; interpreted as signed int8 that's exactly
     * 16*sign_extend_4bit(nibble), and since the repack step already XORs
     * every nibble with 8, sign_extend_4bit(nibble^8) == nibble-8 for all
     * 16 values (same identity verified for the AVX2 LUT, just via shift
     * instead of table lookup) -- confirmed both algebraically and by
     * running this exact kernel under QEMU's cortex-a76 dotprod emulation
     * against the scalar reference before shipping it, since there's no
     * real dotprod hardware available to test on directly. */
    for (int row_group = 0; row_group < nrows; row_group += 4) {
        const block_q4_0x4 *b_ptr = xb + (size_t)(row_group / 4) * (size_t)nb;
        const block_q8_0 *a_ptr = y;
        float32x4_t acc = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            int8x16_t b0 = vld1q_s8((const int8_t *)b_ptr->qs);
            int8x16_t b1 = vld1q_s8((const int8_t *)b_ptr->qs + 16);
            int8x16_t b2 = vld1q_s8((const int8_t *)b_ptr->qs + 32);
            int8x16_t b3 = vld1q_s8((const int8_t *)b_ptr->qs + 48);
            float16x4_t bd = vld1_f16((const __fp16 *)b_ptr->d);

            int8x16_t a0 = vld1q_s8(a_ptr->qs);
            int8x16_t a1 = vld1q_s8(a_ptr->qs + 16);
            float16x4_t ad = vld1_dup_f16((const __fp16 *)&a_ptr->d);

            int32x4_t ret = vdupq_n_s32(0);
            ret = vdotq_laneq_s32(ret, vshlq_n_s8(b0, 4), a0, 0);
            ret = vdotq_laneq_s32(ret, vshlq_n_s8(b1, 4), a0, 1);
            ret = vdotq_laneq_s32(ret, vshlq_n_s8(b2, 4), a0, 2);
            ret = vdotq_laneq_s32(ret, vshlq_n_s8(b3, 4), a0, 3);
            ret = vdotq_laneq_s32(ret, vandq_s8(b0, vdupq_n_s8((int8_t)0xf0U)), a1, 0);
            ret = vdotq_laneq_s32(ret, vandq_s8(b1, vdupq_n_s8((int8_t)0xf0U)), a1, 1);
            ret = vdotq_laneq_s32(ret, vandq_s8(b2, vdupq_n_s8((int8_t)0xf0U)), a1, 2);
            ret = vdotq_laneq_s32(ret, vandq_s8(b3, vdupq_n_s8((int8_t)0xf0U)), a1, 3);

            acc = vfmaq_f32(acc, vcvtq_n_f32_s32(ret, 4),
                             vmulq_f32(vcvt_f32_f16(ad), vcvt_f32_f16(bd)));
            a_ptr++;
            b_ptr++;
        }
        vst1q_f32(out + row_group, acc);
    }
    return;
#endif

/* Scalar: process each row individually from interleaved data.
     * Adapted from llama.cpp ggml_gemv_q4_0_4x4_q8_0_generic.
     * Groups of 4 rows are stored consecutively (each group = nb
     * consecutive block_q4_0x4 structs), so a row beyond the first group
     * needs both its group offset (group * nb) and its local index
     * within that group (row % 4) -- using `row` directly as the local
     * index only worked by accident for the first 4 rows. */
    for (int row = 0; row < nrows; row++) {
        int group = row / 4;
        int local_row = row % 4;
        const block_q4_0x4 *group_base = xb + (size_t)group * (size_t)nb;
        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ib++) {
            const block_q4_0x4 *b = group_base + ib;
            float dd = fp16_to_fp32_lookup(b->d[local_row]) * fp16_to_fp32_lookup(y[ib].d);
            int sumi = 0;
            for (int k = 0; k < 4; k++) {
                for (int i = 0; i < 4; i++) {
                    uint8_t byte = b->qs[k * 16 + local_row * 4 + i];
                    int v0 = (int8_t)(byte << 4) >> 4;
                    int v1 = (int8_t)(byte & 0xF0) >> 4;
                    sumi += ((v0 * y[ib].qs[k * 4 + i]) +
                             (v1 * y[ib].qs[k * 4 + i + 16]));
                }
            }
            sumf += (float)sumi * dd;
        }
        out[row] = sumf;
    }
}

/* ---- vec_dot_q4_0x4_4x8_q8_0: Q4_0_4x8 interleaved x Q8_0 (DOTPROD) ----
 * Processes 4 output rows simultaneously.
 * Adapted from llama.cpp's ggml_gemv_q4_0_4x8_q8_0.
 *
 * Q4_0_4_8 layout (blocklen=8): 4 rows interleaved in blocks of 8 bytes.
 * qs[k*32 + r*8 + j] for k=0..1, r=0..3, j=0..7.
 * Each block has 2 groups of 32 bytes, each group has 4 rows x 8 bytes.
 *
 * The DOTPROD kernel uses vdotq_s32 (not vdotq_laneq_s32) because blocklen=8.
 * Each vdotq_s32 computes 4 dot products of 4-byte segments.
 * The Q8_0 input (32 bytes = 2x16) is loaded as 4x8-byte duplicated chunks. */
void vec_dot_q4_0x4_4x8_q8_0(const void *vx, const void *wy, int n, float *out, int nrows) {
    const block_q4_0x4 *xb = (const block_q4_0x4 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    int nb = n / 32;

#if defined(PICOLM_DOTPROD)
    for (int row_group = 0; row_group < nrows; row_group += 4) {
        const block_q4_0x4 *b_ptr = xb + (size_t)(row_group / 4) * (size_t)nb;
        const block_q8_0 *a_ptr = y;
        float32x4_t acc = vdupq_n_f32(0);
        for (int b = 0; b < nb; b++) {
            int8x16_t b0 = vld1q_s8((const int8_t *)b_ptr->qs);
            int8x16_t b1 = vld1q_s8((const int8_t *)b_ptr->qs + 16);
            int8x16_t b2 = vld1q_s8((const int8_t *)b_ptr->qs + 32);
            int8x16_t b3 = vld1q_s8((const int8_t *)b_ptr->qs + 48);
            float16x4_t bd = vld1_f16((const __fp16 *)b_ptr->d);

            /* Q8_0 input: duplicate each 8-byte chunk to fill 16-byte register */
            int8x16_t a0 = (int8x16_t)vld1q_dup_s64((const int64_t *)a_ptr->qs);
            int8x16_t a1 = (int8x16_t)vld1q_dup_s64((const int64_t *)a_ptr->qs + 1);
            int8x16_t a2 = (int8x16_t)vld1q_dup_s64((const int64_t *)a_ptr->qs + 2);
            int8x16_t a3 = (int8x16_t)vld1q_dup_s64((const int64_t *)a_ptr->qs + 3);
            float16x4_t ad = vld1_dup_f16((const __fp16 *)&a_ptr->d);

            int32x4_t ret0 = vdupq_n_s32(0);
            int32x4_t ret1 = vdupq_n_s32(0);

            /* Low nibbles: b0/b1 with a0, b2/b3 with a1 */
            ret0 = vdotq_s32(ret0, vshlq_n_s8(b0, 4), a0);
            ret1 = vdotq_s32(ret1, vshlq_n_s8(b1, 4), a0);
            ret0 = vdotq_s32(ret0, vshlq_n_s8(b2, 4), a1);
            ret1 = vdotq_s32(ret1, vshlq_n_s8(b3, 4), a1);

            /* High nibbles: b0/b1 with a2, b2/b3 with a3 */
            ret0 = vdotq_s32(ret0, vandq_s8(b0, vdupq_n_s8((int8_t)0xf0U)), a2);
            ret1 = vdotq_s32(ret1, vandq_s8(b1, vdupq_n_s8((int8_t)0xf0U)), a2);
            ret0 = vdotq_s32(ret0, vandq_s8(b2, vdupq_n_s8((int8_t)0xf0U)), a3);
            ret1 = vdotq_s32(ret1, vandq_s8(b3, vdupq_n_s8((int8_t)0xf0U)), a3);

            /* Horizontal pair-add to combine ret0+ret1 */
            int32x4_t ret = vpaddq_s32(ret0, ret1);

            acc = vfmaq_f32(acc, vcvtq_n_f32_s32(ret, 4),
                             vmulq_f32(vcvt_f32_f16(ad), vcvt_f32_f16(bd)));
            a_ptr++;
            b_ptr++;
        }
        vst1q_f32(out + row_group, acc);
    }
    return;
#endif

    /* Scalar fallback for Q4_0_4_8 (blocklen=8) */
    for (int row = 0; row < nrows; row++) {
        int group = row / 4;
        int local_row = row % 4;
        const block_q4_0x4 *group_base = xb + (size_t)group * (size_t)nb;
        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ib++) {
            const block_q4_0x4 *b = group_base + ib;
            float dd = fp16_to_fp32_lookup(b->d[local_row]) * fp16_to_fp32_lookup(y[ib].d);
            int sumi = 0;
            for (int k = 0; k < 2; k++) {
                for (int i = 0; i < 8; i++) {
                    uint8_t byte = b->qs[k * 32 + local_row * 8 + i];
                    int v0 = (int8_t)(byte << 4) >> 4;
                    int v1 = (int8_t)(byte & 0xF0) >> 4;
                    sumi += ((v0 * y[ib].qs[k * 8 + i]) +
                             (v1 * y[ib].qs[k * 8 + i + 16]));
                }
            }
            sumf += (float)sumi * dd;
        }
        out[row] = sumf;
    }
}

/* ---- repack_q8_0_for_i8mm: rearrange Q8_0 activations for smmla ----
 *
 * Standard Q8_0 block: d[2] + qs[0..31]
 * Repacked: qs[0..7] + qs[16..23] + qs[8..15] + qs[24..31]
 * Stored as int8_t[32] per block (no delta, deltas stored separately).
 *
 * After repack, smmla(A=[weight_lo, weight_hi], B=[repacked_0..7, repacked_8..15])
 * gives [dot(lo,lo), dot(lo,hi), dot(hi,lo), dot(hi,hi)]
 * where [0]+[3] = the correct dot product for one row block. */
#if defined(PICOLM_I8MM)
void repack_q8_0_for_i8mm(const void *src, int8_t *dst, float *dst_d, int n, int n_batch) {
    int nb = n / 32;
    for (int b = 0; b < n_batch; b++) {
        const block_q8_0 *x = (const block_q8_0 *)((const int8_t *)src + (size_t)b * gguf_type_row_size(GGUF_TYPE_Q8_0, n));
        /* Store per-block activation deltas */
        for (int ib = 0; ib < nb; ib++)
            dst_d[(size_t)b * (size_t)nb + (size_t)ib] = fp16_to_fp32_lookup(x[ib].d);
        for (int ib = 0; ib < nb; ib++) {
            int8_t *out = dst + (size_t)b * (size_t)nb * 32 + (size_t)ib * 32;
#if defined(PICOLM_I8MM)
            /* Repack: [qs[0..7], qs[16..23], qs[8..15], qs[24..31]]
             * This lets smmla extract dot(lo, qs[0..7]) + dot(hi, qs[16..23]) as diagonal. */
            int8x8_t a0 = vld1_s8(x[ib].qs);      /* qs[0..7] */
            int8x8_t a1 = vld1_s8(x[ib].qs + 16); /* qs[16..23] */
            int8x8_t a2 = vld1_s8(x[ib].qs + 8);  /* qs[8..15] */
            int8x8_t a3 = vld1_s8(x[ib].qs + 24); /* qs[24..31] */
            vst1_s8(out + 0, a0);
            vst1_s8(out + 8, a1);
            vst1_s8(out + 16, a2);
            vst1_s8(out + 24, a3);
#else
            /* Scalar repack: simple copy */
            for (int i = 0; i < 8; i++) {
                out[i] = x[ib].qs[i];
                out[i + 8] = x[ib].qs[i + 16];
                out[i + 16] = x[ib].qs[i + 8];
                out[i + 24] = x[ib].qs[i + 24];
            }
#endif
        }
    }
}
#endif /* PICOLM_I8MM */

/* ---- gemm_q4_0_4x8_i8mm: I8MM batched matmul with repacked activations ----
 *
 * Weights: Q4_0_4x8 interleaved (standard GGUF layout)
 * Activations: repacked via repack_q8_0_for_i8mm
 * Output: float32, [n_batch x d], row-major
 *
 * For each weight row:
 *   Expand 8 nibble bytes to low[8]+high[8] int8.
 *   smmla(A=[low, high], B=[repacked[0..7], repacked[8..15]])
 *   -> [0]=dot(low, repacked[0..7]), [3]=dot(high, repacked[8..15])
 *   -> [0]+[3] = correct dot product for this block
 *
 * Process 4 rows at a time, accumulating int32 sums across nb blocks. */
#if defined(PICOLM_I8MM)
void gemm_q4_0_4x8_i8mm(const void *W, const int8_t *X_repacked, const float *ad,
                         int n, float *out, int d, int n_batch) {
    int nb = n / 32;
    int d4 = (d / 4) * 4;

    for (int br = 0; br < d4; br += 4) {
        const block_q4_0x4 *wb = (const block_q4_0x4 *)W + (size_t)(br / 4) * (size_t)nb;

        for (int bc = 0; bc < n_batch; bc++) {
            /* Fused I8MM: process 4 blocks per group, accumulating int32
             * in NEON registers, then doing scvtf + fmul(scale) in float32x4.
             *
             * Each block has different wd[r] and adelta, so we cannot
             * accumulate raw int32 across all blocks and multiply once.
             * Instead, we group 4 blocks: accumulate int32 per block in
             * 4 int32x4 registers, then convert to float32 and multiply
             * by the combined scale (wd[r]*adelta), adding into a running
             * float32 accumulator. This mirrors MNN's approach where
             * scale multiply happens inside the SIMD kernel. */
            float row_sum[4] = {0};
            const int8_t *xrep = X_repacked + (size_t)bc * (size_t)nb * 32;
            const float *ad_bc = ad + (size_t)bc * (size_t)nb;

            /* Process 4 blocks per group */
            int ib;
            for (ib = 0; ib + 3 < nb; ib += 4) {
                float32x4_t f_acc[4];
                f_acc[0] = vdupq_n_f32(0.0f);
                f_acc[1] = vdupq_n_f32(0.0f);
                f_acc[2] = vdupq_n_f32(0.0f);
                f_acc[3] = vdupq_n_f32(0.0f);

                for (int k = 0; k < 4; k++) {
                    int ki = ib + k;
                    const block_q4_0x4 *b = wb + ki;
                    const uint8_t *wqs = (const uint8_t *)b->qs;
                    const int8_t *aq = xrep + ki * 32;
                    float adelta = ad_bc[ki];

                    int8x16_t B0 = vld1q_s8(aq);
                    int8x16_t B1 = vld1q_s8(aq + 16);

                    for (int r = 0; r < 4; r++) {
                        uint8x8_t wb0 = vld1_u8(wqs + r * 8);
                        int8x8_t lo0 = vshl_n_s8(vreinterpret_s8_u8(wb0), 4);
                        lo0 = vshr_n_s8(lo0, 4);
                        int8x8_t hi0 = vshr_n_s8(vreinterpret_s8_u8(wb0), 4);

                        uint8x8_t wb1 = vld1_u8(wqs + 32 + r * 8);
                        int8x8_t lo1 = vshl_n_s8(vreinterpret_s8_u8(wb1), 4);
                        lo1 = vshr_n_s8(lo1, 4);
                        int8x8_t hi1 = vshr_n_s8(vreinterpret_s8_u8(wb1), 4);

                        int8x16_t A0 = vcombine_s8(lo0, hi0);
                        int8x16_t A1 = vcombine_s8(lo1, hi1);

                        int32x4_t r0 = vmmlaq_s32(vdupq_n_s32(0), A0, B0);
                        int32x4_t r1 = vmmlaq_s32(vdupq_n_s32(0), A1, B1);
                        int32x4_t sum = vaddq_s32(r0, r1);

                        float scale = fp16_to_fp32_lookup(b->d[r]) * adelta;
                        f_acc[r] = vmlaq_n_f32(f_acc[r], vcvtq_f32_s32(sum), scale);
                    }
                }

                for (int r = 0; r < 4; r++)
                    row_sum[r] += vaddvq_f32(f_acc[r]);
            }

            /* Tail: 1-3 blocks */
            for (; ib < nb; ib++) {
                const block_q4_0x4 *b = wb + ib;
                const uint8_t *wqs = (const uint8_t *)b->qs;
                const int8_t *aq = xrep + ib * 32;
                float adelta = ad_bc[ib];

                int8x16_t B0 = vld1q_s8(aq);
                int8x16_t B1 = vld1q_s8(aq + 16);

                for (int r = 0; r < 4; r++) {
                    uint8x8_t wb0 = vld1_u8(wqs + r * 8);
                    int8x8_t lo0 = vshl_n_s8(vreinterpret_s8_u8(wb0), 4);
                    lo0 = vshr_n_s8(lo0, 4);
                    int8x8_t hi0 = vshr_n_s8(vreinterpret_s8_u8(wb0), 4);

                    uint8x8_t wb1 = vld1_u8(wqs + 32 + r * 8);
                    int8x8_t lo1 = vshl_n_s8(vreinterpret_s8_u8(wb1), 4);
                    lo1 = vshr_n_s8(lo1, 4);
                    int8x8_t hi1 = vshr_n_s8(vreinterpret_s8_u8(wb1), 4);

                    int8x16_t A0 = vcombine_s8(lo0, hi0);
                    int8x16_t A1 = vcombine_s8(lo1, hi1);

                    int32x4_t r0 = vmmlaq_s32(vdupq_n_s32(0), A0, B0);
                    int32x4_t r1 = vmmlaq_s32(vdupq_n_s32(0), A1, B1);
                    int32x4_t sum = vaddq_s32(r0, r1);
                    int32_t ra[4]; vst1q_s32(ra, sum);
                    row_sum[r] += (float)(ra[0] + ra[3]) *
                        fp16_to_fp32_lookup(b->d[r]) * adelta;
                }
            }

            for (int r = 0; r < 4; r++)
                out[(size_t)bc * (size_t)d + (size_t)br + (size_t)r] = row_sum[r];
        }
    }
}
#endif /* PICOLM_I8MM */

/* ---- gemm_q4_0_4x8_q8_0: dispatch with optional I8MM path ----
 *
 * When n_batch is large enough, repack activations and use I8MM smmla.
 * Otherwise fall back to DOTPROD gemv per token. */
void gemm_q4_0_4x8_q8_0(const void *W, const void *X, int n,
                         float *out, int d, int n_batch) {
    int b;
#if defined(PICOLM_I8MM)
    /* Use I8MM for batched prefill (n_batch >= 8) */
    if (n_batch >= 8) {
        int nb = n / 32;
        int8_t *xrep = malloc((size_t)n_batch * (size_t)nb * 32);
        float *ad = malloc((size_t)n_batch * (size_t)nb * sizeof(float));
        if (xrep && ad) {
            int d4 = (d / 4) * 4;
            repack_q8_0_for_i8mm(X, xrep, ad, n, n_batch);

            gemm_q4_0_4x8_i8mm(W, xrep, ad, n, out, d4, n_batch);

            /* Tail rows via DOTPROD */
            if (d4 < d) {
                size_t q8_rb = gguf_type_row_size(GGUF_TYPE_Q8_0, n);
                for (int bi = 0; bi < n_batch; bi++) {
                    const void *xb = (const int8_t *)X + (size_t)bi * q8_rb;
                    vec_dot_q4_0x4_4x8_q8_0(W, xb, n, out + (size_t)bi * (size_t)d + (size_t)d4, d - d4);
                }
            }
            free(xrep);
            free(ad);
            return;
        }
    }
#endif
    /* DOTPROD gemv fallback */
    size_t q8_rb = gguf_type_row_size(GGUF_TYPE_Q8_0, n);
#ifdef _OPENMP
#pragma omp parallel for
#endif
    for (b = 0; b < n_batch; b++) {
        const void *xb = (const int8_t *)X + (size_t)b * q8_rb;
        vec_dot_q4_0x4_4x8_q8_0(W, xb, n, out + (size_t)b * (size_t)d, d);
    }
}


/* ================================================================
 * vec_dot_q8_0_q8_0_deltas: int8 MAC with pre-converted x deltas
 *
 * Same as vec_dot_q8_0_q8_0 but takes pre-converted float32 deltas
 * for the quantized input x, avoiding per-block fp16_to_fp32 calls.
 * This saves ~nb/2 fp16_to_fp32 calls per vec_dot invocation.
 * ================================================================ */

float vec_dot_q8_0_q8_0_deltas(const void *qx, const float *qx_d, const void *qw, int n) {
    const block_q8_0 *x = (const block_q8_0 *)qx;
    const block_q8_0 *w = (const block_q8_0 *)qw;
    int nb = n / 32;
    float sumf = 0.0f;
    int i = 0;
#if defined(PICOLM_PS)
    /* PowerPC paired-singles: psq_l (int8->float) + ps_madd.
     * Both x and w are Q8_0 int8; scales applied per-block by caller. */
    {
        float block_sum;
        for (i = 0; i < nb; i++) {
            ps_q8_row_dot(x[i].qs, w[i].qs, 32, &block_sum);
            sumf += block_sum * qx_d[i] * fp16_to_fp32_lookup(w[i].d);
        }
    }
    return sumf;
#elif !defined(PICOLM_I8MM) && !defined(PICOLM_NEON) && !defined(PICOLM_AVX512) && !defined(PICOLM_AVX2) && !defined(PICOLM_AVX) && !defined(PICOLM_SSSE3)
    /* Pure scalar path: no SIMD available */
    {
        for (i = 0; i < nb; i++) {
            int sumi = 0;
            for (int j = 0; j < 32; j++) sumi += x[i].qs[j] * w[i].qs[j];
            sumf += (float)sumi * qx_d[i] * fp16_to_fp32_lookup(w[i].d);
        }
        }
    return sumf;
#endif

#ifdef PICOLM_I8MM
    /* I8MM: vmmlaq_s32 (smmla) is a 2x2 matrix multiply.
     * result[0]=dot(a_lo,b_lo), result[3]=dot(a_hi,b_hi). Use lanes 0+3. */
    for (i = 0; i + 1 < nb; i += 2) {
        const int8x16_t xi_0 = vld1q_s8(x[i].qs);
        const int8x16_t xi_1 = vld1q_s8(x[i].qs + 16);
        const int8x16_t wi_0 = vld1q_s8(w[i].qs);
        const int8x16_t wi_1 = vld1q_s8(w[i].qs + 16);
        int32x4_t si = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), xi_0, wi_0),
                                  vmmlaq_s32(vdupq_n_s32(0), xi_1, wi_1));
        int32_t dot_i = vgetq_lane_s32(si, 0) + vgetq_lane_s32(si, 3);
        float d = qx_d[i] * fp16_to_fp32_lookup(w[i].d);
        sumf += (float)dot_i * d;

        const int8x16_t xj_0 = vld1q_s8(x[i+1].qs);
        const int8x16_t xj_1 = vld1q_s8(x[i+1].qs + 16);
        const int8x16_t wj_0 = vld1q_s8(w[i+1].qs);
        const int8x16_t wj_1 = vld1q_s8(w[i+1].qs + 16);
        int32x4_t sj = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), xj_0, wj_0),
                                  vmmlaq_s32(vdupq_n_s32(0), xj_1, wj_1));
        int32_t dot_j = vgetq_lane_s32(sj, 0) + vgetq_lane_s32(sj, 3);
        float dj = qx_d[i+1] * fp16_to_fp32_lookup(w[i+1].d);
        sumf += (float)dot_j * dj;
    }
    for (; i < nb; i++) {
        const int8x16_t xi_0 = vld1q_s8(x[i].qs);
        const int8x16_t xi_1 = vld1q_s8(x[i].qs + 16);
        const int8x16_t wi_0 = vld1q_s8(w[i].qs);
        const int8x16_t wi_1 = vld1q_s8(w[i].qs + 16);
        int32x4_t si = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), xi_0, wi_0),
                                  vmmlaq_s32(vdupq_n_s32(0), xi_1, wi_1));
        int32_t dot_i = vgetq_lane_s32(si, 0) + vgetq_lane_s32(si, 3);
        sumf += (float)dot_i * qx_d[i] * fp16_to_fp32_lookup(w[i].d);
    }

#elif defined(PICOLM_NEON)
    /* NEON: 4-lane vector accumulation.
     * 4 partial int32 sums -> float32x4 -> fmul(d) -> vmlaq_f32 accumulator.
     * TODO: match hsum_avx reduction order (pairwise vs tree). */
    float32x4_t acc = vdupq_n_f32(0.0f);
    for (i = 0; i + 1 < nb; i += 2) {
        {
            const int8x16_t x0_0 = vld1q_s8(x[i].qs);
            const int8x16_t x0_1 = vld1q_s8(x[i].qs + 16);
            const int8x16_t w0_0 = vld1q_s8(w[i].qs);
            const int8x16_t w0_1 = vld1q_s8(w[i].qs + 16);
            const int16x8_t p0 = vmull_s8(vget_low_s8(x0_0), vget_low_s8(w0_0));
            const int16x8_t p1 = vmull_s8(vget_high_s8(x0_0), vget_high_s8(w0_0));
            const int16x8_t p2 = vmull_s8(vget_low_s8(x0_1), vget_low_s8(w0_1));
            const int16x8_t p3 = vmull_s8(vget_high_s8(x0_1), vget_high_s8(w0_1));
            const int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                          vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
            const float d = qx_d[i] * fp16_to_fp32_lookup(w[i].d);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(s), d);
        }
        {
            const int8x16_t x1_0 = vld1q_s8(x[i+1].qs);
            const int8x16_t x1_1 = vld1q_s8(x[i+1].qs + 16);
            const int8x16_t w1_0 = vld1q_s8(w[i+1].qs);
            const int8x16_t w1_1 = vld1q_s8(w[i+1].qs + 16);
            const int16x8_t p0 = vmull_s8(vget_low_s8(x1_0), vget_low_s8(w1_0));
            const int16x8_t p1 = vmull_s8(vget_high_s8(x1_0), vget_high_s8(w1_0));
            const int16x8_t p2 = vmull_s8(vget_low_s8(x1_1), vget_low_s8(w1_1));
            const int16x8_t p3 = vmull_s8(vget_high_s8(x1_1), vget_high_s8(w1_1));
            const int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                          vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
            const float d = qx_d[i+1] * fp16_to_fp32_lookup(w[i+1].d);
            acc = vmlaq_n_f32(acc, vcvtq_f32_s32(s), d);
        }
    }
    sumf = vaddvq_f32(acc);

#elif defined(PICOLM_AVX512)
    /* 512-bit wide: 2 q8_0 blocks (64 int8 elements) per iteration,
     * instead of AVX2's 1 block (32 elements) per iteration -- see
     * mul_sum_i8_pairs_avx512's comment for the VNNI vs. maddubs+madd
     * choice. Each 512-bit dot-product result holds 16 int32 lanes:
     * lanes 0-7 are block i's partial sums, lanes 8-15 are block i+1's,
     * so the two blocks' (different) per-block deltas are packed into
     * a matching low-8/high-8 float vector and applied with one fmadd
     * instead of extracting and horizontally summing each half
     * separately -- only the running accumulator needs a final
     * reduce, same as the AVX2 path's single hsum_avx after the loop. */
    __m512 acc = _mm512_setzero_ps();

    for (i = 0; i + 1 < nb; i += 2) {
        __m256i qx0 = _mm256_loadu_si256((const __m256i *)x[i].qs);
        __m256i qx1 = _mm256_loadu_si256((const __m256i *)x[i + 1].qs);
        __m256i qw0 = _mm256_loadu_si256((const __m256i *)w[i].qs);
        __m256i qw1 = _mm256_loadu_si256((const __m256i *)w[i + 1].qs);
        __m512i xx = _mm512_inserti64x4(_mm512_castsi256_si512(qx0), qx1, 1);
        __m512i ww = _mm512_inserti64x4(_mm512_castsi256_si512(qw0), qw1, 1);

        __m512i dot = mul_sum_i8_pairs_avx512(xx, ww);
        __m512 f = _mm512_cvtepi32_ps(dot);

        float d0 = qx_d[i] * fp16_to_fp32_lookup(w[i].d);
        float d1 = qx_d[i + 1] * fp16_to_fp32_lookup(w[i + 1].d);
        __m512 dvec = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)),
                                          _mm256_set1_ps(d1), 1);
        acc = _mm512_fmadd_ps(f, dvec, acc);
    }
    sumf = _mm512_reduce_add_ps(acc);

#elif defined(PICOLM_AVX2)
    __m256 acc = _mm256_setzero_ps();

    for (i = 0; i + 1 < nb; i += 2) {
        __m256i qx0 = _mm256_loadu_si256((const __m256i *)x[i].qs);
        __m256i qx1 = _mm256_loadu_si256((const __m256i *)x[i + 1].qs);
        __m256i qw0 = _mm256_loadu_si256((const __m256i *)w[i].qs);
        __m256i qw1 = _mm256_loadu_si256((const __m256i *)w[i + 1].qs);

        __m256i s0 = mul_sum_i8_pairs_avx2(qx0, qw0);
        __m256i s1 = mul_sum_i8_pairs_avx2(qx1, qw1);
        __m256 f0 = _mm256_cvtepi32_ps(s0);
        __m256 f1 = _mm256_cvtepi32_ps(s1);

        float d0 = qx_d[i] * fp16_to_fp32_lookup(w[i].d);
        float d1 = qx_d[i + 1] * fp16_to_fp32_lookup(w[i + 1].d);
        __m256 dd0 = _mm256_set1_ps(d0);
        __m256 dd1 = _mm256_set1_ps(d1);
        acc = _mm256_fmadd_ps(f0, dd0, _mm256_fmadd_ps(f1, dd1, acc));
    }
    sumf = hsum_avx(acc);

#elif defined(PICOLM_AVX)
    __m256 acc = _mm256_setzero_ps();

    for (i = 0; i + 1 < nb; i += 2) {
        __m128i qx0 = _mm_loadu_si128((const __m128i *)x[i].qs);
        __m128i qx1 = _mm_loadu_si128((const __m128i *)x[i].qs + 1);
        __m128i qw0 = _mm_loadu_si128((const __m128i *)w[i].qs);
        __m128i qw1 = _mm_loadu_si128((const __m128i *)w[i].qs + 1);
        __m128i qx2 = _mm_loadu_si128((const __m128i *)x[i + 1].qs);
        __m128i qx3 = _mm_loadu_si128((const __m128i *)x[i + 1].qs + 1);
        __m128i qw2 = _mm_loadu_si128((const __m128i *)w[i + 1].qs);
        __m128i qw3 = _mm_loadu_si128((const __m128i *)w[i + 1].qs + 1);

        __m128i p0 = mul_sum_i8_pairs_sse(qx0, qw0);
        __m128i p1 = mul_sum_i8_pairs_sse(qx1, qw1);
        __m128i p2 = mul_sum_i8_pairs_sse(qx2, qw2);
        __m128i p3 = mul_sum_i8_pairs_sse(qx3, qw3);
        __m128i sum0 = _mm_add_epi32(p0, p1);
        __m128i sum1 = _mm_add_epi32(p2, p3);
        __m256 sums = _mm256_cvtepi32_ps(_mm256_set_m128i(sum1, sum0));

        float d0 = qx_d[i] * fp16_to_fp32_lookup(w[i].d);
        float d1 = qx_d[i + 1] * fp16_to_fp32_lookup(w[i + 1].d);
        __m256 deltas = _mm256_set_m128(_mm_set1_ps(d1), _mm_set1_ps(d0));
        acc = _mm256_add_ps(_mm256_mul_ps(deltas, sums), acc);
    }
    sumf = hsum_avx(acc);

#elif defined(PICOLM_SSSE3)
    __m128 acc0 = _mm_setzero_ps();
    __m128 acc1 = _mm_setzero_ps();

    for (i = 0; i + 1 < nb; i += 2) {
        __m128i qx0 = _mm_loadu_si128((const __m128i *)x[i].qs);
        __m128i qx1 = _mm_loadu_si128((const __m128i *)x[i].qs + 1);
        __m128i qw0 = _mm_loadu_si128((const __m128i *)w[i].qs);
        __m128i qw1 = _mm_loadu_si128((const __m128i *)w[i].qs + 1);
        __m128i s0 = _mm_add_epi32(mul_sum_i8_pairs_sse(qx0, qw0),
                                    mul_sum_i8_pairs_sse(qx1, qw1));
        float d0 = qx_d[i] * fp16_to_fp32_lookup(w[i].d);
        __m128 dd0 = _mm_set1_ps(d0);
        acc0 = _mm_add_ps(acc0, _mm_mul_ps(_mm_cvtepi32_ps(s0), dd0));

        __m128i qx2 = _mm_loadu_si128((const __m128i *)x[i + 1].qs);
        __m128i qx3 = _mm_loadu_si128((const __m128i *)x[i + 1].qs + 1);
        __m128i qw2 = _mm_loadu_si128((const __m128i *)w[i + 1].qs);
        __m128i qw3 = _mm_loadu_si128((const __m128i *)w[i + 1].qs + 1);
        __m128i s1 = _mm_add_epi32(mul_sum_i8_pairs_sse(qx2, qw2),
                                    mul_sum_i8_pairs_sse(qx3, qw3));
        float d1 = qx_d[i + 1] * fp16_to_fp32_lookup(w[i + 1].d);
        __m128 dd1 = _mm_set1_ps(d1);
        acc1 = _mm_add_ps(acc1, _mm_mul_ps(_mm_cvtepi32_ps(s1), dd1));
    }
    sumf = hsum_sse(_mm_add_ps(acc0, acc1));
#endif

    for (; i < nb; i++) {
        int sumi = 0;
        for (int j = 0; j < 32; j++) sumi += x[i].qs[j] * w[i].qs[j];
        sumf += (float)sumi * qx_d[i] * fp16_to_fp32_lookup(w[i].d);
    }
    return sumf;
}

/* ================================================================
 * vec_dot_q8_0_q8_0_deltas_batch4: compute 4 dot products
 *
 * Takes 4 pre-quantized token activations (x0..x3) against a single
 * weight row (w), returning 4 dot products. The weight is loaded once
 * per block and reused across all 4 activations, multiplying memory
 * bandwidth efficiency by 4x for the weight portion.
 *
 * Each activation has its own per-block delta (qx_d0..qx_d3), while
 * the weight has a shared per-block delta (w[i].d).
 * ================================================================ */
void vec_dot_q8_0_q8_0_deltas_batch4(
        const void *qx0, const float *qx_d0,
        const void *qx1, const float *qx_d1,
        const void *qx2, const float *qx_d2,
        const void *qx3, const float *qx_d3,
        const void *qw, int n,
        float *out0, float *out1, float *out2, float *out3) {
    const block_q8_0 *x[4] = {
        (const block_q8_0 *)qx0, (const block_q8_0 *)qx1,
        (const block_q8_0 *)qx2, (const block_q8_0 *)qx3
    };
    const float *qx_d[4] = { qx_d0, qx_d1, qx_d2, qx_d3 };
    float *out[4] = { out0, out1, out2, out3 };
    const block_q8_0 *w = (const block_q8_0 *)qw;
    int nb = n / 32;
    int i = 0;

#ifdef PICOLM_AVX512
    __m512 acc[4] = {
        _mm512_setzero_ps(), _mm512_setzero_ps(),
        _mm512_setzero_ps(), _mm512_setzero_ps()
    };

    for (i = 0; i + 1 < nb; i += 2) {
        __m256i qw0 = _mm256_loadu_si256((const __m256i *)w[i].qs);
        __m256i qw1 = _mm256_loadu_si256((const __m256i *)w[i + 1].qs);
        __m512i ww = _mm512_inserti64x4(_mm512_castsi256_si512(qw0), qw1, 1);

        float wd0 = fp16_to_fp32_lookup(w[i].d);
        float wd1 = fp16_to_fp32_lookup(w[i + 1].d);

        for (int b = 0; b < 4; b++) {
            __m256i qx0v = _mm256_loadu_si256((const __m256i *)x[b][i].qs);
            __m256i qx1v = _mm256_loadu_si256((const __m256i *)x[b][i + 1].qs);
            __m512i xx = _mm512_inserti64x4(_mm512_castsi256_si512(qx0v), qx1v, 1);

            __m512i dot = mul_sum_i8_pairs_avx512(xx, ww);
            __m512 f = _mm512_cvtepi32_ps(dot);

            float d0 = qx_d[b][i] * wd0;
            float d1 = qx_d[b][i + 1] * wd1;
            __m512 dvec = _mm512_insertf32x8(_mm512_castps256_ps512(_mm256_set1_ps(d0)),
                                              _mm256_set1_ps(d1), 1);
            acc[b] = _mm512_fmadd_ps(f, dvec, acc[b]);
        }
    }
    for (int b = 0; b < 4; b++) *out[b] = _mm512_reduce_add_ps(acc[b]);

#elif defined(PICOLM_AVX2)
    __m256 acc[4] = {
        _mm256_setzero_ps(), _mm256_setzero_ps(),
        _mm256_setzero_ps(), _mm256_setzero_ps()
    };

    for (i = 0; i + 1 < nb; i += 2) {
        __m256i qw0 = _mm256_loadu_si256((const __m256i *)w[i].qs);
        __m256i qw1 = _mm256_loadu_si256((const __m256i *)w[i + 1].qs);

        float wd0 = fp16_to_fp32_lookup(w[i].d);
        float wd1 = fp16_to_fp32_lookup(w[i + 1].d);

        for (int b = 0; b < 4; b++) {
            __m256i qx0v = _mm256_loadu_si256((const __m256i *)x[b][i].qs);
            __m256i qx1v = _mm256_loadu_si256((const __m256i *)x[b][i + 1].qs);

            __m256i s0 = mul_sum_i8_pairs_avx2(qx0v, qw0);
            __m256i s1 = mul_sum_i8_pairs_avx2(qx1v, qw1);
            __m256 f0 = _mm256_cvtepi32_ps(s0);
            __m256 f1 = _mm256_cvtepi32_ps(s1);

            acc[b] = _mm256_fmadd_ps(f0, _mm256_set1_ps(qx_d[b][i] * wd0),
                       _mm256_fmadd_ps(f1, _mm256_set1_ps(qx_d[b][i + 1] * wd1), acc[b]));
        }
    }
    for (int b = 0; b < 4; b++) *out[b] = hsum_avx(acc[b]);

#elif defined(PICOLM_NEON)
    /* NEON: 4-lane vector accumulation.
     * 4 partial int32 sums -> float32x4 -> fmul(d) -> vmlaq_f32 accumulator.
     * TODO: match hsum_avx reduction order in all paths (hsum_avx does
     * (a[0]+a[4]+a[2]+a[6])+(a[1]+a[5]+a[3]+a[7]) while vaddvq_f32 does
     * pairwise (a[0]+a[1])+(a[2]+a[3]). For 4-lane NEON the scalar remainder
     * below also uses a different order. Resolve later. */
    float32x4_t acc[4] = {
        vdupq_n_f32(0), vdupq_n_f32(0),
        vdupq_n_f32(0), vdupq_n_f32(0)
    };

    for (i = 0; i + 1 < nb; i += 2) {
        const int8x16_t qw0_lo = vld1q_s8(w[i].qs);
        const int8x16_t qw0_hi = vld1q_s8(w[i].qs + 16);
        const int8x16_t qw1_lo = vld1q_s8(w[i+1].qs);
        const int8x16_t qw1_hi = vld1q_s8(w[i+1].qs + 16);

        float wd0 = fp16_to_fp32_lookup(w[i].d);
        float wd1 = fp16_to_fp32_lookup(w[i+1].d);

        for (int b = 0; b < 4; b++) {
            const int8x16_t qx0_lo = vld1q_s8(x[b][i].qs);
            const int8x16_t qx0_hi = vld1q_s8(x[b][i].qs + 16);
            const int8x16_t qx1_lo = vld1q_s8(x[b][i+1].qs);
            const int8x16_t qx1_hi = vld1q_s8(x[b][i+1].qs + 16);

            /* 4 partial sums of 8 elements each (inline neon_vdot_32) */
            {
                int16x8_t p0 = vmull_s8(vget_low_s8(qx0_lo), vget_low_s8(qw0_lo));
                int16x8_t p1 = vmull_s8(vget_high_s8(qx0_lo), vget_high_s8(qw0_lo));
                int16x8_t p2 = vmull_s8(vget_low_s8(qx0_hi), vget_low_s8(qw0_hi));
                int16x8_t p3 = vmull_s8(vget_high_s8(qx0_hi), vget_high_s8(qw0_hi));
                int32x4_t s0 = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                         vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                acc[b] = vmlaq_n_f32(acc[b], vcvtq_f32_s32(s0), qx_d[b][i] * wd0);
            }
            {
                int16x8_t p0 = vmull_s8(vget_low_s8(qx1_lo), vget_low_s8(qw1_lo));
                int16x8_t p1 = vmull_s8(vget_high_s8(qx1_lo), vget_high_s8(qw1_lo));
                int16x8_t p2 = vmull_s8(vget_low_s8(qx1_hi), vget_low_s8(qw1_hi));
                int16x8_t p3 = vmull_s8(vget_high_s8(qx1_hi), vget_high_s8(qw1_hi));
                int32x4_t s1 = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                         vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                acc[b] = vmlaq_n_f32(acc[b], vcvtq_f32_s32(s1), qx_d[b][i + 1] * wd1);
            }
        }
    }
    for (int b = 0; b < 4; b++) *out[b] = vaddvq_f32(acc[b]);

#else
    /* Fallback: 4 separate scalar dot products */
    for (int b = 0; b < 4; b++) {
        float s = 0.0f;
        for (i = 0; i < nb; i++) {
            int sumi = 0;
            for (int j = 0; j < 32; j++) sumi += x[b][i].qs[j] * w[i].qs[j];
            s += (float)sumi * qx_d[b][i] * fp16_to_fp32_lookup(w[i].d);
        }
        *out[b] = s;
    }
    return;
#endif

    /* Scalar remainder (same for all 4 outputs) */
    for (int b = 0; b < 4; b++) {
        float s = 0.0f;
        for (; i < nb; i++) {
            int sumi = 0;
            for (int j = 0; j < 32; j++) sumi += x[b][i].qs[j] * w[i].qs[j];
            s += (float)sumi * qx_d[b][i] * fp16_to_fp32_lookup(w[i].d);
        }
        *out[b] += s;
    }
}

/* ================================================================
 * vec_dot_q8_0_f32: fused dequant + dot for Q8_0 x float32
 *
 * Strategy: load int8 quantized values, widen to int32, multiply
 * by float32 input x, accumulate.
 *
 * With SSE2: process 8 elements per iteration (8 int8 -> 4x2 int32)
 * With AVX:  process 8 elements per iteration with 256-bit float accum
 * ================================================================ */

float vec_dot_q8_0_f32(const void *src, const float *x, int n) {
    const block_q8_0 *blocks = (const block_q8_0 *)src;
    int nb = n / 32;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        const block_q8_0 *b = &blocks[i];
        float d = fp16_to_fp32_lookup(b->d);
        const int8_t *qs = b->qs;
        const float *xp = x + i * 32;

#ifdef PICOLM_NEON
        float32x4_t acc = vdupq_n_f32(0);

        for (int j = 0; j < 32; j += 8) {
            int8x8_t q8 = vld1_s8(qs + j);
            int16x8_t q16 = vmovl_s8(q8);
            /* Widen int16 -> int32, then convert to float32 */
            float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t xf  = vld1q_f32(xp + j);
            acc = vmlaq_f32(acc, qf0, xf);

            float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            float32x4_t xf1 = vld1q_f32(xp + j + 4);
            acc = vmlaq_f32(acc, qf1, xf1);
        }
        sumf += d * vaddvq_f32_compat(acc);

#elif defined(PICOLM_AVX)
        /* AVX: load 8 int8s, widen to int32, convert to float, mul by x, accumulate */
        __m256 acc = _mm256_setzero_ps();
        const __m128i zero_i = _mm_setzero_si128();

        for (int j = 0; j < 32; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(qs + j));
            /* sign-extend int8 -> int16: unpack with zero in high byte, then srai 8 */
            __m128i q16 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, q8), 8);
            /* sign-extend int16 -> int32: same trick */
            __m128i q32lo = _mm_srai_epi32(_mm_unpacklo_epi16(zero_i, q16), 16);
            __m128i q32hi = _mm_srai_epi32(_mm_unpackhi_epi16(zero_i, q16), 16);
            __m256 qf = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi, q32lo));
            __m256 xf = _mm256_loadu_ps(xp + j);
            acc = _mm256_add_ps(acc, _mm256_mul_ps(qf, xf));
        }
        sumf += d * hsum_avx(acc);

#elif defined(PICOLM_SSE2)
        /* SSE2: load 8 int8s, widen to int32, convert to float, mul by x, accumulate */
        __m128 acc0 = _mm_setzero_ps();
        __m128 acc1 = _mm_setzero_ps();
        const __m128i zero_i = _mm_setzero_si128();

        for (int j = 0; j < 32; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(qs + j));
            __m128i q16 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, q8), 8);
            __m128i q32lo = _mm_srai_epi32(_mm_unpacklo_epi16(zero_i, q16), 16);
            __m128i q32hi = _mm_srai_epi32(_mm_unpackhi_epi16(zero_i, q16), 16);
            __m128 qf0 = _mm_cvtepi32_ps(q32lo);
            __m128 qf1 = _mm_cvtepi32_ps(q32hi);
            __m128 xf0 = _mm_loadu_ps(xp + j);
            __m128 xf1 = _mm_loadu_ps(xp + j + 4);
            acc0 = _mm_add_ps(acc0, _mm_mul_ps(qf0, xf0));
            acc1 = _mm_add_ps(acc1, _mm_mul_ps(qf1, xf1));
        }
        sumf += d * hsum_sse(_mm_add_ps(acc0, acc1));

#elif defined(PICOLM_PS)
        /* PowerPC paired-singles: psq_l (int8->float via GQR7=s8) +
         * psq_l (float via GQR0) + ps_madd. 4 elements per iteration.
         * This is the inline equivalent of ps_q8_row_dot but with float x. */
        {
            // shared zero from ps_zero
            double acc, tmp_q, tmp_x;
            float block_sum;
            const int8_t *qsp = qs;
            const float *xpp = xp;

            __asm__ volatile(
                "psq_l %[acc], 0, %[ps_zero], 0, 0\n\t"
                "mtctr %[nq]\n"
                "1:\n\t"
                "psq_l %[tmp_q], 0, %[qsp], 0, 7\n\t"   /* 2 int8 -> 2 float */
                "psq_l %[tmp_x], 0, %[xpp], 0, 0\n\t"   /* 2 float from x */
                "ps_madd %[acc], %[tmp_q], %[tmp_x], %[acc]\n\t"
                "psq_l %[tmp_q], 2, %[qsp], 0, 7\n\t"   /* next 2 int8 */
                "psq_l %[tmp_x], 8, %[xpp], 0, 0\n\t"   /* next 2 float */
                "ps_madd %[acc], %[tmp_q], %[tmp_x], %[acc]\n\t"
                "addi %[qsp], %[qsp], 4\n\t"
                "addi %[xpp], %[xpp], 16\n\t"
                "bdnz 1b\n\t"
                /* Reduce: swap lanes and add */
                "ps_mr %[tmp_q], %[acc]\n\t"
                "ps_swap %[tmp_q], %[tmp_q]\n\t"
                "ps_add %[acc], %[acc], %[tmp_q]\n\t"
                "psq_st %[acc], 0, %[out], 1, 0\n\t"  /* W=1: store 1 float */
                : [acc] "=&f"(acc), [tmp_q] "=&f"(tmp_q), [tmp_x] "=&f"(tmp_x),
                  [qsp] "+b"(qsp), [xpp] "+b"(xpp)
                : [ps_zero] "b"(ps_zero), [nq] "r"(8), [out] "b"(&block_sum)
                : "ctr", "memory");
            sumf += d * block_sum;
        }
#else
        /* Scalar fallback */
        {
            float block_sum = 0.0f;
            for (int j = 0; j < 32; j++) {
                block_sum += (float)qs[j] * xp[j];
            }
            sumf += d * block_sum;
        }
#endif
    }
    return sumf;
}

/* vec_dot2_q8_0_f32: dot product of 2 Q8_0 weight rows against the same
 * float32 activation x. Processes 2 output elements at once.
 *
 * out[0] = dot(w0, x), out[1] = dot(w1, x)
 *
 * Uses ps_q8_row_dot2 on PowerPC paired-singles for 2x throughput
 * (activation x is loaded once and shared between both rows).
 * Scalar fallback on other architectures. */
void vec_dot2_q8_0_f32(const void *w0, const void *w1, const float *x, int n, float *out) {
    const block_q8_0 *b0 = (const block_q8_0 *)w0;
    const block_q8_0 *b1 = (const block_q8_0 *)w1;
    int nb = n / 32;
    float sum0 = 0.0f, sum1 = 0.0f;

#ifdef PICOLM_PS
    {
        float out2[2];
        for (int i = 0; i < nb; i++) {
            ps_q8_row_dot2(x + i * 32, b0[i].qs, b1[i].qs, 32, out2);
            float d0 = fp16_to_fp32_lookup(b0[i].d);
            float d1 = fp16_to_fp32_lookup(b1[i].d);
            sum0 += out2[0] * d0;
            sum1 += out2[1] * d1;
        }
    }
#else
    for (int i = 0; i < nb; i++) {
        float block0 = 0.0f, block1 = 0.0f;
        const int8_t *qs0 = b0[i].qs;
        const int8_t *qs1 = b1[i].qs;
        const float *xp = x + i * 32;
        for (int j = 0; j < 32; j++) {
            block0 += (float)qs0[j] * xp[j];
            block1 += (float)qs1[j] * xp[j];
        }
        sum0 += block0 * fp16_to_fp32_lookup(b0[i].d);
        sum1 += block1 * fp16_to_fp32_lookup(b1[i].d);
    }
#endif
    out[0] = sum0;
    out[1] = sum1;
}

/* vec_dot_q8_0_f32_batch4: dot product of 4 Q8_0 activations against the same
 * float32 weight vector. Keeps the weight vector w resident in cache/registers
 * while processing 4 tokens simultaneously. Each token has its own per-block
 * quantization delta (d0..d3), applied correctly per-token.
 *
 * Correct implementation: for each Q8_0 block, load 8 qs from each of the 4
 * tokens, sign-extend to float32, multiply by the same 8 w floats, accumulate
 * into 4 separate per-token accumulators. After the block, scale each
 * accumulator by its token's delta and add to the running sum. */
void vec_dot_q8_0_f32_batch4(const void *qx0, const void *qx1, const void *qx2, const void *qx3,
                              const float *w, int n,
                              float *out0, float *out1, float *out2, float *out3) {
#ifdef PICOLM_AVX2
    const block_q8_0 *b0 = (const block_q8_0 *)qx0;
    const block_q8_0 *b1 = (const block_q8_0 *)qx1;
    const block_q8_0 *b2 = (const block_q8_0 *)qx2;
    const block_q8_0 *b3 = (const block_q8_0 *)qx3;
    int nb = n / 32;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const __m128i zero_i = _mm_setzero_si128();

    for (int i = 0; i < nb; i++) {
        float d0 = fp16_to_fp32_lookup(b0[i].d);
        float d1 = fp16_to_fp32_lookup(b1[i].d);
        float d2 = fp16_to_fp32_lookup(b2[i].d);
        float d3 = fp16_to_fp32_lookup(b3[i].d);
        const int8_t *qs0 = b0[i].qs, *qs1 = b1[i].qs, *qs2 = b2[i].qs, *qs3 = b3[i].qs;
        const float *wp = w + i * 32;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

        for (int j = 0; j < 32; j += 8) {
            __m256 xf = _mm256_loadu_ps(wp + j);
            __m128i q8_0 = _mm_loadl_epi64((const __m128i *)(qs0 + j));
            __m128i q8_1 = _mm_loadl_epi64((const __m128i *)(qs1 + j));
            __m128i q8_2 = _mm_loadl_epi64((const __m128i *)(qs2 + j));
            __m128i q8_3 = _mm_loadl_epi64((const __m128i *)(qs3 + j));
            __m128i q16_0 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, q8_0), 8);
            __m128i q16_1 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, q8_1), 8);
            __m128i q16_2 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, q8_2), 8);
            __m128i q16_3 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, q8_3), 8);
            __m128i q32lo_0 = _mm_srai_epi32(_mm_unpacklo_epi16(zero_i, q16_0), 16);
            __m128i q32hi_0 = _mm_srai_epi32(_mm_unpackhi_epi16(zero_i, q16_0), 16);
            __m128i q32lo_1 = _mm_srai_epi32(_mm_unpacklo_epi16(zero_i, q16_1), 16);
            __m128i q32hi_1 = _mm_srai_epi32(_mm_unpackhi_epi16(zero_i, q16_1), 16);
            __m128i q32lo_2 = _mm_srai_epi32(_mm_unpacklo_epi16(zero_i, q16_2), 16);
            __m128i q32hi_2 = _mm_srai_epi32(_mm_unpackhi_epi16(zero_i, q16_2), 16);
            __m128i q32lo_3 = _mm_srai_epi32(_mm_unpacklo_epi16(zero_i, q16_3), 16);
            __m128i q32hi_3 = _mm_srai_epi32(_mm_unpackhi_epi16(zero_i, q16_3), 16);
            __m256 qf0 = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi_0, q32lo_0));
            __m256 qf1 = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi_1, q32lo_1));
            __m256 qf2 = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi_2, q32lo_2));
            __m256 qf3 = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi_3, q32lo_3));
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(qf0, xf));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(qf1, xf));
            acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(qf2, xf));
            acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(qf3, xf));
        }
        sum0 += d0 * hsum_avx(acc0);
        sum1 += d1 * hsum_avx(acc1);
        sum2 += d2 * hsum_avx(acc2);
        sum3 += d3 * hsum_avx(acc3);
    }
    *out0 = sum0;
    *out1 = sum1;
    *out2 = sum2;
    *out3 = sum3;
#elif defined(PICOLM_AVX)
    const block_q8_0 *b0 = (const block_q8_0 *)qx0;
    const block_q8_0 *b1 = (const block_q8_0 *)qx1;
    const block_q8_0 *b2 = (const block_q8_0 *)qx2;
    const block_q8_0 *b3 = (const block_q8_0 *)qx3;
    int nb = n / 32;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;
    const __m128i zero_i = _mm_setzero_si128();

    for (int i = 0; i < nb; i++) {
        float d0 = fp16_to_fp32_lookup(b0[i].d);
        float d1 = fp16_to_fp32_lookup(b1[i].d);
        float d2 = fp16_to_fp32_lookup(b2[i].d);
        float d3 = fp16_to_fp32_lookup(b3[i].d);
        const int8_t *qs0 = b0[i].qs, *qs1 = b1[i].qs, *qs2 = b2[i].qs, *qs3 = b3[i].qs;
        const float *wp = w + i * 32;
        __m256 acc0 = _mm256_setzero_ps(), acc1 = _mm256_setzero_ps();
        __m256 acc2 = _mm256_setzero_ps(), acc3 = _mm256_setzero_ps();

        for (int j = 0; j < 32; j += 8) {
            __m256 xf = _mm256_loadu_ps(wp + j);
            __m128i q8_0 = _mm_loadl_epi64((const __m128i *)(qs0 + j));
            __m128i q8_1 = _mm_loadl_epi64((const __m128i *)(qs1 + j));
            __m128i q8_2 = _mm_loadl_epi64((const __m128i *)(qs2 + j));
            __m128i q8_3 = _mm_loadl_epi64((const __m128i *)(qs3 + j));
            __m128i q16_0 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, q8_0), 8);
            __m128i q16_1 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, q8_1), 8);
            __m128i q16_2 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, q8_2), 8);
            __m128i q16_3 = _mm_srai_epi16(_mm_unpacklo_epi8(zero_i, q8_3), 8);
            __m128i q32lo_0 = _mm_srai_epi32(_mm_unpacklo_epi16(zero_i, q16_0), 16);
            __m128i q32hi_0 = _mm_srai_epi32(_mm_unpackhi_epi16(zero_i, q16_0), 16);
            __m128i q32lo_1 = _mm_srai_epi32(_mm_unpacklo_epi16(zero_i, q16_1), 16);
            __m128i q32hi_1 = _mm_srai_epi32(_mm_unpackhi_epi16(zero_i, q16_1), 16);
            __m128i q32lo_2 = _mm_srai_epi32(_mm_unpacklo_epi16(zero_i, q16_2), 16);
            __m128i q32hi_2 = _mm_srai_epi32(_mm_unpackhi_epi16(zero_i, q16_2), 16);
            __m128i q32lo_3 = _mm_srai_epi32(_mm_unpacklo_epi16(zero_i, q16_3), 16);
            __m128i q32hi_3 = _mm_srai_epi32(_mm_unpackhi_epi16(zero_i, q16_3), 16);
            __m256 qf0 = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi_0, q32lo_0));
            __m256 qf1 = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi_1, q32lo_1));
            __m256 qf2 = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi_2, q32lo_2));
            __m256 qf3 = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi_3, q32lo_3));
            acc0 = _mm256_add_ps(acc0, _mm256_mul_ps(qf0, xf));
            acc1 = _mm256_add_ps(acc1, _mm256_mul_ps(qf1, xf));
            acc2 = _mm256_add_ps(acc2, _mm256_mul_ps(qf2, xf));
            acc3 = _mm256_add_ps(acc3, _mm256_mul_ps(qf3, xf));
        }
        sum0 += d0 * hsum_avx(acc0);
        sum1 += d1 * hsum_avx(acc1);
        sum2 += d2 * hsum_avx(acc2);
        sum3 += d3 * hsum_avx(acc3);
    }
    *out0 = sum0;
    *out1 = sum1;
    *out2 = sum2;
    *out3 = sum3;
#elif defined(PICOLM_NEON)
    const block_q8_0 *b0 = (const block_q8_0 *)qx0;
    const block_q8_0 *b1 = (const block_q8_0 *)qx1;
    const block_q8_0 *b2 = (const block_q8_0 *)qx2;
    const block_q8_0 *b3 = (const block_q8_0 *)qx3;
    int nb = n / 32;
    float sum0 = 0.0f, sum1 = 0.0f, sum2 = 0.0f, sum3 = 0.0f;

    for (int i = 0; i < nb; i++) {
        float d0 = fp16_to_fp32_lookup(b0[i].d);
        float d1 = fp16_to_fp32_lookup(b1[i].d);
        float d2 = fp16_to_fp32_lookup(b2[i].d);
        float d3 = fp16_to_fp32_lookup(b3[i].d);
        const int8_t *qs0 = b0[i].qs, *qs1 = b1[i].qs, *qs2 = b2[i].qs, *qs3 = b3[i].qs;
        const float *wp = w + i * 32;
        float32x4_t acc0 = vdupq_n_f32(0), acc1 = vdupq_n_f32(0);
        float32x4_t acc2 = vdupq_n_f32(0), acc3 = vdupq_n_f32(0);

        for (int j = 0; j < 32; j += 8) {
            float32x4_t xf = vld1q_f32(wp + j);
            int8x8_t q8_0 = vld1_s8(qs0 + j);
            int8x8_t q8_1 = vld1_s8(qs1 + j);
            int8x8_t q8_2 = vld1_s8(qs2 + j);
            int8x8_t q8_3 = vld1_s8(qs3 + j);
            int16x8_t q16_0 = vmovl_s8(q8_0);
            int16x8_t q16_1 = vmovl_s8(q8_1);
            int16x8_t q16_2 = vmovl_s8(q8_2);
            int16x8_t q16_3 = vmovl_s8(q8_3);
            float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_0)));
            float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_1)));
            float32x4_t qf2 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_2)));
            float32x4_t qf3 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16_3)));
            acc0 = vmlaq_f32(acc0, qf0, xf);
            acc1 = vmlaq_f32(acc1, qf1, xf);
            acc2 = vmlaq_f32(acc2, qf2, xf);
            acc3 = vmlaq_f32(acc3, qf3, xf);
            qf0 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_0)));
            qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_1)));
            qf2 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_2)));
            qf3 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16_3)));
            xf  = vld1q_f32(wp + j + 4);
            acc0 = vmlaq_f32(acc0, qf0, xf);
            acc1 = vmlaq_f32(acc1, qf1, xf);
            acc2 = vmlaq_f32(acc2, qf2, xf);
            acc3 = vmlaq_f32(acc3, qf3, xf);
        }
        sum0 += d0 * vaddvq_f32_compat(acc0);
        sum1 += d1 * vaddvq_f32_compat(acc1);
        sum2 += d2 * vaddvq_f32_compat(acc2);
        sum3 += d3 * vaddvq_f32_compat(acc3);
    }
    *out0 = sum0;
    *out1 = sum1;
    *out2 = sum2;
    *out3 = sum3;
#else
    /* Scalar fallback: 4 independent calls */
    *out0 = vec_dot_q8_0_f32(qx0, w, n);
    *out1 = vec_dot_q8_0_f32(qx1, w, n);
    *out2 = vec_dot_q8_0_f32(qx2, w, n);
    *out3 = vec_dot_q8_0_f32(qx3, w, n);
#endif
}

/* ================================================================
 * vec_dot_q4_0_f32: fused dequant + dot for Q4_0 x float32
 *
 * Q4_0 block: 16 bytes qs + 2 bytes d(FP16) = 18 bytes for 32 values.
 *   vals[0..15]  = low  nibble of qs[0..15]  (qs[j] & 0xF)
 *   vals[16..31] = high nibble of qs[0..15]  (qs[j] >> 4)
 * Each val in [0..15], offset by -8 to get signed [-8..+7].
 * ================================================================ */

float vec_dot_q4_0_f32(const void *src, const float *x, int n) {
    const block_q4_0 *blocks = (const block_q4_0 *)src;
    int nb = n / 32;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint8_t *qs = blocks[i].qs;
        const float *xp = x + i * 32;
        float block_sum = 0.0f;
        for (int j = 0; j < 16; j++) {
            block_sum += (float)((qs[j] & 0xF) - 8) * xp[j];
            block_sum += (float)((qs[j] >> 4) - 8) * xp[j + 16];
        }
        sumf += d * block_sum;
    }
    return sumf;
}

/* vec_dot_iq4_nl_f32: fused dequant + dot for IQ4_NL x float32
 * IQ4_NL: same nibble layout as Q4_0, but LUT-based dequant.
 * val = kvalues_iq4nl[nibble] * d */
float vec_dot_iq4_nl_f32(const void *src, const float *x, int n) {
    const block_iq4_nl *blocks = (const block_iq4_nl *)src;
    int nb = n / 32;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint8_t *qs = blocks[i].qs;
        const float *xp = x + i * 32;
        float block_sum = 0.0f;
        for (int j = 0; j < 16; j++) {
            block_sum += (float)kvalues_iq4nl[qs[j] & 0xF] * xp[j];
            block_sum += (float)kvalues_iq4nl[qs[j] >> 4] * xp[j + 16];
        }
        sumf += d * block_sum;
    }
    return sumf;
}

/* vec_dot_mxfp4_f32: fused dequant + dot for MXFP4 x float32
 * MXFP4: 17-byte blocks (E8M0 scale + 16 nibble bytes), same nibble layout
 * as Q4_0/IQ4_NL, but LUT-based on E2M1 values and a byte exponent scale. */
float vec_dot_mxfp4_f32(const void *src, const float *x, int n) {
    const block_mxfp4 *blocks = (const block_mxfp4 *)src;
    int nb = n / 32;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        float d = picolm_e8m0_to_fp32_half(blocks[i].e);
        const uint8_t *qs = blocks[i].qs;
        const float *xp = x + i * 32;
        float block_sum = 0.0f;
        for (int j = 0; j < 16; j++) {
            block_sum += (float)kvalues_mxfp4[qs[j] & 0xF] * xp[j];
            block_sum += (float)kvalues_mxfp4[qs[j] >> 4] * xp[j + 16];
        }
        sumf += d * block_sum;
    }
    return sumf;
}

/* vec_dot_q4_1_f32: fused dequant + dot for Q4_1 x float32
 * Q4_1 block: 16 bytes qs + 2 bytes d(FP16) + 2 bytes m(FP16) = 20 bytes for 32 values.
 *   vals[0..15]  = low  nibble of qs[0..15]  (unsigned, 0..15)
 *   vals[16..31] = high nibble of qs[0..15]  (unsigned, 0..15)
 * Dequant: val = qs[j] * d + m */
float vec_dot_q4_1_f32(const void *src, const float *x, int n) {
    const block_q4_1 *blocks = (const block_q4_1 *)src;
    int nb = n / 32;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        float m = fp16_to_fp32_lookup(blocks[i].m);
        const uint8_t *qs = blocks[i].qs;
        const float *xp = x + i * 32;
        float block_sum = 0.0f;
        float m_sum = 0.0f;
        for (int j = 0; j < 16; j++) {
            uint8_t lo = qs[j] & 0xF;
            uint8_t hi = qs[j] >> 4;
            block_sum += (float)lo * xp[j];
            block_sum += (float)hi * xp[j + 16];
            m_sum += xp[j];
            m_sum += xp[j + 16];
        }
        sumf += d * block_sum + m * m_sum;
    }
    return sumf;
}

/* vec_dot_q5_0_f32: fused dequant + dot for Q5_0 x float32
 * Q5_0: signed 5-bit (-16..15). qh bits 0..15 for low nibbles, 16..31 for high. */
float vec_dot_q5_0_f32(const void *src, const float *x, int n) {
    const block_q5_0 *blocks = (const block_q5_0 *)src;
    int nb = n / 32;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint32_t qh = picolm_qh_load(blocks[i].qh);
        const uint8_t *qs = blocks[i].qs;
        const float *xp = x + i * 32;
        float block_sum = 0.0f;
        for (int j = 0; j < 16; j++) {
            int x0 = ((qs[j] & 0x0F) | (((qh >> j) & 1) << 4)) - 16;
            int x1 = ((qs[j] >> 4)     | (((qh >> (j + 16)) & 1) << 4)) - 16;
            block_sum += (float)x0 * xp[j];
            block_sum += (float)x1 * xp[j + 16];
        }
        sumf += d * block_sum;
    }
    return sumf;
}

/* vec_dot_q4_1_q8_0: Q4_1 weights x Q8_0 activations.
 *
 * Q4_1 is unsigned 4-bit with an affine min term: value = q*d + m. So the dot
 * is d*sum(q*y) + m*sum(y), and the second term needs the activation sum that
 * Q8_0 blocks do not store -- it is recomputed here per block.
 *
 * WHY THIS EXISTS
 * ---------------
 * Q4_1 had NO entry in the type table at all (type_dispatch.c), so it fell
 * through matmul_worker_f to the generic vec_dot() -- which for Q4_1 is
 * vec_dot_q4_1_f32(), i.e. it wants FLOAT activations while every caller hands
 * it the QUANTIZED buffer. Same class of bug as Q5_0: the model decoded to
 * garbage while llama-quantize reported success, and ik_llama produced correct
 * text from the identical file.
 *
 * Portable scalar on purpose: works on every target including MS-DOS.
 */
float vec_dot_q4_1_q8_0(const void *vx, const void *wy, int n) {
    const block_q4_1 *x = (const block_q4_1 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    const int nb = n / 32;
    float sumf = 0.0f;

    for (int ib = 0; ib < nb; ib++) {
        const float d = fp16_to_fp32_lookup(x[ib].d);
        const float m = fp16_to_fp32_lookup(x[ib].m);
        const float dy = fp16_to_fp32_lookup(y[ib].d);
        const uint8_t *qs = x[ib].qs;
        const int8_t *ya = y[ib].qs;
        int sumi = 0, ysum = 0;
        for (int j = 0; j < 16; j++) {
            sumi += (int)(qs[j] & 0x0F) * ya[j];
            sumi += (int)(qs[j] >> 4)   * ya[j + 16];
            ysum += ya[j] + ya[j + 16];
        }
        /* y is scaled by dy, so the min term is m*dy*ysum. */
        sumf += (float)sumi * d * dy + m * dy * (float)ysum;
    }
    return sumf;
}

/* vec_dot_q5_0_q8_0: Q5_0 weights x Q8_0 activations (integer MAC + per-block
 * float scale).
 *
 * WHY THIS EXISTS
 * ---------------
 * Every other 4/5-bit legacy type has a fused "<type> x Q8_0" scalar dot
 * (vec_dot_q4_0_q8_0, vec_dot_q5_1_q8_0, vec_dot_iq4_nl_q8_0, ...). Q5_0 did
 * not -- it only had vec_dot_q5_0_f32, which wants FLOAT activations. Because
 * Q5_0's declared activation format is Q8_0, every generic caller hands it the
 * QUANTIZED buffer, so there was no way to consume a Q5_0 tensor at all
 * without a SIMD GEMM:
 *
 *   - matmul_worker_f's last-resort branch passed the raw block_q8_0 bytes to
 *     the F32 path, i.e. reinterpreted Q8_0 blocks as float* -> NaN;
 *   - with no fn_gemv, that branch is what a scalar-only build (MS-DOS, or any
 *     target without picolm_sgemm_d) would take for a Q5_0 tensor.
 *
 * That made Q5_0 the one legacy type that could not be used on a scalar build,
 * which is why this function is written to be portable C with no #ifdef: the
 * point is that it works everywhere, not that it is fast. A single 48-byte
 * block processed as 32 int8 MACs is trivial for any target.
 *
 * Layout: block_q5_0 = {fp16 d; u8 qh[4]; u8 qs[16]}. qh bit j is value j's
 * 5th bit (j = 0..31); qs[j] low nibble is value j, high nibble value j+16.
 * Values are signed 5-bit, centred by subtracting 16.
 */
float vec_dot_q5_0_q8_0(const void *vx, const void *wy, int n) {
    const block_q5_0 *x = (const block_q5_0 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    const int nb = n / 32;
    float sumf = 0.0f;

    for (int ib = 0; ib < nb; ib++) {
        const float d = fp16_to_fp32_lookup(x[ib].d) * fp16_to_fp32_lookup(y[ib].d);
        const uint32_t qh = picolm_qh_load(x[ib].qh);
        const uint8_t *qs = x[ib].qs;
        const int8_t  *ya = y[ib].qs;
        int sumi = 0;
        for (int j = 0; j < 16; j++) {
            const int q0 = ((qs[j] & 0x0F) | (int)((qh >> j) & 1u) << 4) - 16;         /* value j      */
            const int q1 = ((qs[j] >> 4)   | (int)((qh >> (j + 16)) & 1u) << 4) - 16;  /* value j + 16 */
            sumi += q0 * ya[j] + q1 * ya[j + 16];
        }
        sumf += (float)sumi * d;
    }
    return sumf;
}

/* vec_dot_q5_1_f32: fused dequant + dot for Q5_1 x float32
 * Q5_1: unsigned 5-bit (0..31) + min offset. qh bits 0..15 for low, 16..31 for high. */
float vec_dot_q5_1_f32(const void *src, const float *x, int n) {
    const block_q5_1 *blocks = (const block_q5_1 *)src;
    int nb = n / 32;
    float sumf = 0.0f;

    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        float m = fp16_to_fp32_lookup(blocks[i].m);
        const uint32_t qh = picolm_qh_load(blocks[i].qh);
        const uint8_t *qs = blocks[i].qs;
        const float *xp = x + i * 32;
        float block_sum = 0.0f;
        float m_sum = 0.0f;
        for (int j = 0; j < 16; j++) {
            int x0 = (qs[j] & 0x0F) | (((qh >> j) & 1) << 4);
            int x1 = (qs[j] >> 4)     | (((qh >> (j + 16)) & 1) << 4);
            block_sum += (float)x0 * xp[j];
            block_sum += (float)x1 * xp[j + 16];
            m_sum += xp[j];
            m_sum += xp[j + 16];
        }
        sumf += d * block_sum + m * m_sum;
    }
    return sumf;
}

/* vec_dot_q5_1_q8_0: Q5_1 weights x Q8_0 input (int8 MAC)
 * Q5_1: unsigned 5-bit (0..31) + FP16 scale d + FP16 min m, 24 bytes/block.
 * Dequant: val = (5bit) * d + m
 * Dot product: sum(val_i * x_i) = d * sum(5bit_i * x_i) + m * sum(x_i)
 *
 * 5-bit values (0..31) fit in signed int8 as positive values.
 * Activation sum is computed from Q8_0 qs directly.
 *
 * TODO: The activation quant overhead means this is not necessarily faster
 * than the scalar F32 fallback for tiny workloads. The benefit comes from
 * avoiding per-element F32 dequant of 5-bit values on each invocation.
 */
float vec_dot_q5_1_q8_0(const void *vx, const void *wy, int n) {
    const block_q5_1 *x = (const block_q5_1 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    int nb = n / 32;
    int ib = 0;
    float sumf = 0.0f;

#if defined(PICOLM_I8MM_TODO) || defined(PICOLM_NEON)
    {
        const uint8x16_t mask4 = vdupq_n_u8(0x0F);
        static const uint8_t bitidx[8] __attribute__((aligned(16))) = {0,1,2,3,4,5,6,7};

        for (ib = 0; ib < nb; ib++) {
            const float dw = fp16_to_fp32_lookup(x[ib].d);
            const float mw = fp16_to_fp32_lookup(x[ib].m);
            const float da = fp16_to_fp32_lookup(y[ib].d);
            const uint8x16_t qx4 = vld1q_u8(x[ib].qs);
            const int8x16_t qy0 = vld1q_s8(y[ib].qs);
            const int8x16_t qy1 = vld1q_s8(y[ib].qs + 16);

            /* Extract 5th bits from qh[4], same pattern as sgemm.c neon_q5_qs */
            uint8x8_t qh = vld1_u8(x[ib].qh);
            uint8x8_t qh0 = vdup_n_u8(vget_lane_u8(qh, 0));
            uint8x8_t qh1 = vdup_n_u8(vget_lane_u8(qh, 1));
            uint8x8_t qh2 = vdup_n_u8(vget_lane_u8(qh, 2));
            uint8x8_t qh3 = vdup_n_u8(vget_lane_u8(qh, 3));
            uint8x8_t sh = vld1_u8(bitidx);
            int8x8_t shs = vreinterpret_s8_u8(sh);

            /* Low nibbles: 5th bit from qh bytes 0..1 (qh bits 0..15) */
            uint8x8_t b0 = vand_u8(vshl_u8(qh0, vneg_s8(shs)), vdup_n_u8(1));
            uint8x8_t b1 = vand_u8(vshl_u8(qh1, vneg_s8(shs)), vdup_n_u8(1));
            b0 = vshl_n_u8(b0, 4); b1 = vshl_n_u8(b1, 4);
            uint8x16_t bit_lo = vcombine_u8(b0, b1);

            /* High nibbles: 5th bit from qh bytes 2..3 (qh bits 16..31) */
            uint8x8_t b2 = vand_u8(vshl_u8(qh2, vneg_s8(shs)), vdup_n_u8(1));
            uint8x8_t b3 = vand_u8(vshl_u8(qh3, vneg_s8(shs)), vdup_n_u8(1));
            b2 = vshl_n_u8(b2, 4); b3 = vshl_n_u8(b3, 4);
            uint8x16_t bit_hi = vcombine_u8(b2, b3);

            int8x16_t qx_lo = vreinterpretq_s8_u8(vorrq_u8(vandq_u8(qx4, mask4), bit_lo));
            int8x16_t qx_hi = vreinterpretq_s8_u8(vorrq_u8(vshrq_n_u8(qx4, 4), bit_hi));

#if defined(PICOLM_I8MM_TODO)
            /* I8MM path (TODO: vmmlaq_s32 on I8MM hardware) */
            int32x4_t s = vaddq_s32(vmmlaq_s32(vdupq_n_s32(0), qx_lo, qy0),
                                     vmmlaq_s32(vdupq_n_s32(0), qx_hi, qy1));
            int32_t dot_i = vaddvq_s32(s);
#else
            /* Plain NEON: vmull_s8 + vpaddlq_s16 */
            int16x8_t p0 = vmull_s8(vget_low_s8(qx_lo), vget_low_s8(qy0));
            int16x8_t p1 = vmull_s8(vget_high_s8(qx_lo), vget_high_s8(qy0));
            int16x8_t p2 = vmull_s8(vget_low_s8(qx_hi), vget_low_s8(qy1));
            int16x8_t p3 = vmull_s8(vget_high_s8(qx_hi), vget_high_s8(qy1));
            int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                    vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
            int32_t dot_i = vaddvq_s32(s);
#endif
            sumf += dw * da * (float)dot_i;

            /* m * sum(x_i) = m * d_act * sum(qs)
             * Sum all 32 int8 values: vpaddlq_s8 (int8->int16 pairwise add)
             * then widen to int32 and reduce */
            int16x8_t qs0 = vpaddlq_s8(qy0);
            int16x8_t qs1 = vpaddlq_s8(qy1);
            int32_t qs_sum = vaddvq_s32(vaddl_s16(vget_low_s16(qs0), vget_low_s16(qs1)))
                           + vaddvq_s32(vaddl_high_s16(qs0, qs1));
            sumf += mw * da * (float)qs_sum;
        }
    }

#else
    /* Scalar fallback */
    for (ib = 0; ib < nb; ib++) {
        const float dw = fp16_to_fp32_lookup(x[ib].d);
        const float mw = fp16_to_fp32_lookup(x[ib].m);
        const float da = fp16_to_fp32_lookup(y[ib].d);
        const uint32_t qh = picolm_qh_load(x[ib].qh);
        const uint8_t *qs = x[ib].qs;
        const int8_t *qy = y[ib].qs;
        int dot_sum = 0;
        int qs_sum = 0;
        for (int j = 0; j < 16; j++) {
            int w0 = (qs[j] & 0x0F) | (((qh >> j) & 1) << 4);
            int w1 = (qs[j] >> 4)     | (((qh >> (j + 16)) & 1) << 4);
            dot_sum += w0 * qy[j] + w1 * qy[j + 16];
            qs_sum += qy[j] + qy[j + 16];
        }
        sumf += dw * da * (float)dot_sum + mw * da * (float)qs_sum;
    }
#endif

    return sumf;
}

/* q5_1_row_to_q8_0_shadow: dequant Q5_1 row to Q8_0 shadow for weight-stationary batching.
 * Dequantizes to exact F32, then re-quantizes to int8 with optimal per-block scale. */
void q5_1_row_to_q8_0_shadow(const void *src, void *dst, int n) {
    const block_q5_1 *blocks = (const block_q5_1 *)src;
    block_q8_0 *shadow = (block_q8_0 *)dst;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(blocks[i].d);
        const float m = fp16_to_fp32_lookup(blocks[i].m);
        const uint32_t qh = picolm_qh_load(blocks[i].qh);
        const uint8_t *qs = blocks[i].qs;
        int8_t *sq = shadow[i].qs;

        float f32vals[32];
        for (int j = 0; j < 16; j++) {
            int w0 = (qs[j] & 0x0F) | (((qh >> j) & 1) << 4);
            int w1 = (qs[j] >> 4)     | (((qh >> (j + 16)) & 1) << 4);
            f32vals[j] = (float)w0 * d + m;
            f32vals[j + 16] = (float)w1 * d + m;
        }

        float absmax = 127.0f;
        for (int j = 0; j < 32; j++) {
            float av = f32vals[j] < 0 ? -f32vals[j] : f32vals[j];
            if (av > absmax) absmax = av;
        }
        if (absmax < 1e-6f) absmax = 1e-6f;
        float scale = absmax / 127.0f;

        for (int j = 0; j < 32; j++) {
            int v = (int)((f32vals[j] / scale) + (f32vals[j] >= 0 ? 0.5f : -0.5f));
            if (v > 127) v = 127;
            if (v < -128) v = -128;
            sq[j] = (int8_t)v;
        }
        shadow[i].d = fp32_to_fp16(scale);
    }
}

/* vec_dot_q1_0_f32: fused dequant + dot for Q1_0 x float32
 * Q1_0 block: 16 bytes qs (128 bits) + 2 bytes d(FP16) = 18 bytes per 128 values.
 * Dequant: val[j] = (bit[j] ? +d : -d) */
float vec_dot_q1_0_f32(const void *src, const float *x, int n) {
    /* Pre-quantize x to Q8_0 and delegate to vec_dot_q1_0_q8_0.
     * This allows the AVX2/VNNI path to be used even with F32 activations. */
    if (n >= 128 && n % 128 == 0) {
        size_t nq8 = (size_t)(n / 32) * sizeof(block_q8_0);
        block_q8_0 qx_buf[4]; /* stack buffer for typical sizes */
        block_q8_0 *qx;
        int qx_owned = 0;

        if (nq8 <= sizeof(qx_buf)) {
            qx = qx_buf;
        } else {
            qx = (block_q8_0 *)malloc(nq8);
            if (!qx) goto scalar_path;
            qx_owned = 1;
        }
        quantize_row_q8_0(x, qx, n);
        float result = vec_dot_q1_0_q8_0(src, qx, n);
        if (qx_owned) free(qx);
        return result;

    scalar_path:
        ;
    }

    const block_q1_0 *blocks = (const block_q1_0 *)src;
    int nb = n / 128;
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint8_t *qs = blocks[i].qs;
        const float *xp = x + i * 128;
        float block_sum = 0.0f;
        for (int j = 0; j < 128; j++) {
            int byte_idx = j / 8;
            int bit_off  = j % 8;
            int bit = (qs[byte_idx] >> bit_off) & 1;
            block_sum += bit ? xp[j] : -xp[j];
        }
        sumf += d * block_sum;
    }
    return sumf;
}

/* vec_dot_q2_0_f32: fused dequant + dot for Q2_0 x float32
 * Q2_0 block: 32 bytes qs + 2 bytes d(FP16) = 34 bytes per 128 values.
 * Dequant: val[j] = ((qs[j] & 3) - 1) * d */
float vec_dot_q2_0_f32(const void *src, const float *x, int n) {
    /* Pre-quantize x to Q8_0 and delegate to vec_dot_q2_0_q8_0.
     * This allows the VNNI path to be used even with F32 activations.
     * For small n (<128), the quantization overhead dominates; fall back
     * to scalar. */
    if (n >= 128 && n % 128 == 0) {
        size_t nq8 = (size_t)(n / 32) * sizeof(block_q8_0);
        block_q8_0 qx_buf[4]; /* stack buffer for typical sizes */
        block_q8_0 *qx;
        int qx_owned = 0;

        if (nq8 <= sizeof(qx_buf)) {
            qx = qx_buf;
        } else {
            qx = (block_q8_0 *)malloc(nq8);
            if (!qx) goto scalar_path;
            qx_owned = 1;
        }
        quantize_row_q8_0(x, qx, n);
        float result = vec_dot_q2_0_q8_0(src, qx, n);
        if (qx_owned) free(qx);
        return result;

    scalar_path:
        ;
    }

    const block_q2_0 *blocks = (const block_q2_0 *)src;
    int nb = n / 128;
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        float d = fp16_to_fp32_lookup(blocks[i].d);
        const uint8_t *qs = blocks[i].qs;
        const float *xp = x + i * 128;
        float block_sum = 0.0f;
        for (int j = 0; j < 128; j++) {
            int byte_idx = j / 4;
            int bit_off  = (j % 4) * 2;
            int q = (qs[byte_idx] >> bit_off) & 0x03;
            block_sum += (float)(q - 1) * xp[j];
        }
        sumf += d * block_sum;
    }
    return sumf;
}

/* vec_dot_q1_0_q8_0: Q1_0 weights x Q8_0 input (int8 MAC)
 * Ported from llama.cpp ggml_vec_dot_q1_0_q8_0.
 * Q1_0: 16 bytes qs (128 bits) + 2 bytes d per 128 values.
 * Q8_0: 32 bytes qs + 2 bytes d per 32 values.
 * Each Q1_0 block (128 vals) matches 4 Q8_0 blocks (4*32 = 128 vals).
 *
 * Algorithm: For each Q1_0 block, expand the 128 sign bits into sign masks,
 * then for each of the 4 Q8_0 sub-blocks, use sign masks to conditionally
 * negate Q8_0 values, then sum with maddubs_epi16 + madd_epi16.
 * The result is sum of signed Q8_0 values, scaled by d0*d1. */
float vec_dot_q1_0_q8_0(const void *vx, const void *wy, int n) {
    const block_q1_0 *x = (const block_q1_0 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    int nb = n / 128;

#if defined(PICOLM_AVX2)
    {
        const __m256i ones_8  = _mm256_set1_epi8(1);
        const __m256i ones_16 = _mm256_set1_epi16(1);
        const __m256i byte_shuf = _mm256_setr_epi8(
            0, 0, 0, 0, 0, 0, 0, 0,
            1, 1, 1, 1, 1, 1, 1, 1,
            2, 2, 2, 2, 2, 2, 2, 2,
            3, 3, 3, 3, 3, 3, 3, 3);
        const __m256i bit_masks = _mm256_setr_epi8(
            1, 2, 4, 8, 16, 32, 64, (char)-128,
            1, 2, 4, 8, 16, 32, 64, (char)-128,
            1, 2, 4, 8, 16, 32, 64, (char)-128,
            1, 2, 4, 8, 16, 32, 64, (char)-128);
        const __m256i zero = _mm256_setzero_si256();
        float sumf = 0.0f;
        __m256 acc = _mm256_setzero_ps();

        for (int ib = 0; ib < nb; ib++) {
            float d0 = fp16_to_fp32_lookup(x[ib].d);
            const uint32_t *qs32 = (const uint32_t *)x[ib].qs;
            const block_q8_0 *yp = &y[ib * 4];
            __m256 acc_block = _mm256_setzero_ps();

            for (int K = 0; K < 4; K++) {
                __m256i qy = _mm256_loadu_si256((const __m256i *)yp[K].qs);
                __m256i qs_vec = _mm256_set1_epi32(qs32[K]);
                __m256i sm = _mm256_cmpeq_epi8(
                    _mm256_and_si256(
                        _mm256_shuffle_epi8(qs_vec, byte_shuf),
                        bit_masks), zero);
                __m256i sy = _mm256_sub_epi8(_mm256_xor_si256(qy, sm), sm);
                __m256i s32 = _mm256_madd_epi16(_mm256_maddubs_epi16(ones_8, sy), ones_16);
                float d1 = fp16_to_fp32_lookup(yp[K].d);
                acc_block = _mm256_fmadd_ps(
                    _mm256_set1_ps(d1), _mm256_cvtepi32_ps(s32), acc_block);
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d0), acc_block, acc);
        }
        sumf = hsum_avx(acc);
        return sumf;
    }
#elif defined(PICOLM_AVX)
    /* AVX path: broadcast 32-bit sign value via AVX, split into two
     * 128-bit halves for pshufb expansion + maddubs (SSE4.1).
     * Uses a correct 256-bit bit expansion via _mm256_set1_epi32
     * (AVX, not AVX2) + two 128-bit _mm_shuffle_epi8 calls. */
    {
        const __m128i ones_8  = _mm_set1_epi8(1);
        const __m128i ones_16 = _mm_set1_epi16(1);
        const __m128i zero = _mm_setzero_si128();
        /* pshufb index: replicate each of the 4 bytes 8 times */
        const __m128i byte_shuf = _mm_setr_epi8(
            0,0,0,0,0,0,0,0,
            1,1,1,1,1,1,1,1);
        const __m128i bit_masks = _mm_setr_epi8(
            1,2,4,8,16,32,64,(char)-128,
            1,2,4,8,16,32,64,(char)-128);
        float sumf;
        __m256 acc = _mm256_setzero_ps();

        for (int ib = 0; ib < nb; ib++) {
            float d0 = fp16_to_fp32_lookup(x[ib].d);
            const uint32_t *qs32 = (const uint32_t *)x[ib].qs;
            const block_q8_0 *yp = &y[ib * 4];
            __m256 acc_block = _mm256_setzero_ps();

            for (int K = 0; K < 4; K++) {
                /* Expand 32 bits into 32 bytes of 0x00/0xFF sign mask.
                 * Split the 32-bit value into two 16-bit halves (low=bytes 0,1,
                 * high=bytes 2,3), replicate each to all 16-bit slots, then
                 * use pshufb to replicate each byte 8x for bit testing. */
                __m128i qs16 = _mm_cvtsi32_si128((int)qs32[K]);
                __m128i rep_lo = _mm_shufflelo_epi16(qs16, 0);
                __m128i sm_lo = _mm_cmpeq_epi8(
                    _mm_and_si128(_mm_shuffle_epi8(rep_lo, byte_shuf), bit_masks), zero);
                __m128i rep_hi = _mm_shufflelo_epi16(qs16, 0x11);
                __m128i sm_hi = _mm_cmpeq_epi8(
                    _mm_and_si128(_mm_shuffle_epi8(rep_hi, byte_shuf), bit_masks), zero);
                /* Load Q8_0 in two 128-bit chunks */
                __m128i qy0 = _mm_loadu_si128((const __m128i *)yp[K].qs);
                __m128i qy1 = _mm_loadu_si128((const __m128i *)(yp[K].qs + 16));
                __m128i sy0 = _mm_sub_epi8(_mm_xor_si128(qy0, sm_lo), sm_lo);
                __m128i sy1 = _mm_sub_epi8(_mm_xor_si128(qy1, sm_hi), sm_hi);
                __m128i s16_0 = _mm_maddubs_epi16(ones_8, sy0);
                __m128i s16_1 = _mm_maddubs_epi16(ones_8, sy1);
                __m128i s32_0 = _mm_madd_epi16(s16_0, ones_16);
                __m128i s32_1 = _mm_madd_epi16(s16_1, ones_16);
                __m256 q = _mm256_cvtepi32_ps(_mm256_set_m128i(s32_1, s32_0));
                float d1 = fp16_to_fp32_lookup(yp[K].d);
                acc_block = _mm256_add_ps(acc_block, _mm256_mul_ps(_mm256_set1_ps(d1), q));
            }
            acc = _mm256_add_ps(acc, _mm256_mul_ps(_mm256_set1_ps(d0), acc_block));
        }
        sumf = hsum_avx(acc);
        return sumf;
    }
#elif defined(PICOLM_SSSE3)
    /* SSSE3 path: 128-bit bit expansion + 128-bit maddubs (SSE4.1).
     * Uses 4 independent __m128 accumulators for the 4 Q8_0 sub-blocks.
     * Ported from llama.cpp.
     * GCC 4.2.1 ICEs when _mm_maddubs_epi16 and _mm_cvtepi32_ps are in the
     * same function, so we use helper functions that isolate the SSE4.1
     * conversion in a separate compilation unit scope. */
    {
        float sumf;
        const __m128i ones_8  = _mm_set1_epi8(1);
        const __m128i ones_16 = _mm_set1_epi16(1);
        const __m128i byte_shuf = _mm_setr_epi8(
            0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
        const __m128i bit_masks = _mm_setr_epi8(
            1,2,4,8,16,32,64,(char)-128,
            1,2,4,8,16,32,64,(char)-128);
        const __m128i zero = _mm_setzero_si128();
        __m128 acc_0 = _mm_setzero_ps();
        __m128 acc_1 = _mm_setzero_ps();
        __m128 acc_2 = _mm_setzero_ps();
        __m128 acc_3 = _mm_setzero_ps();

        for (int ib = 0; ib < nb; ib++) {
            __m128 d0 = _mm_set1_ps(fp16_to_fp32_lookup(x[ib].d));
            const uint32_t *qs32 = (const uint32_t *)x[ib].qs;
            const block_q8_0 *yp = &y[ib * 4];
#if defined(__GNUC__) && __GNUC__ == 4 && __GNUC_MINOR__ <= 2
            /* GCC 4.2.1: use helper to avoid ICE with maddubs+cvtepi32_ps */
            {
                __m128i s0 = ssse3_q1_block(qs32, 0, yp[0].qs, byte_shuf, bit_masks, zero, ones_8, ones_16);
                __m128i s1 = ssse3_q1_block(qs32, 4, yp[1].qs, byte_shuf, bit_masks, zero, ones_8, ones_16);
                __m128i s2 = ssse3_q1_block(qs32, 8, yp[2].qs, byte_shuf, bit_masks, zero, ones_8, ones_16);
                __m128i s3 = ssse3_q1_block(qs32, 12, yp[3].qs, byte_shuf, bit_masks, zero, ones_8, ones_16);
                __m128 q0 = ssse3_cvtepi32_ps(s0);
                __m128 q1 = ssse3_cvtepi32_ps(s1);
                __m128 q2 = ssse3_cvtepi32_ps(s2);
                __m128 q3 = ssse3_cvtepi32_ps(s3);
                acc_0 = _mm_add_ps(acc_0, _mm_mul_ps(_mm_mul_ps(d0, _mm_set1_ps(fp16_to_fp32_lookup(yp[0].d))), q0));
                acc_1 = _mm_add_ps(acc_1, _mm_mul_ps(_mm_mul_ps(d0, _mm_set1_ps(fp16_to_fp32_lookup(yp[1].d))), q1));
                acc_2 = _mm_add_ps(acc_2, _mm_mul_ps(_mm_mul_ps(d0, _mm_set1_ps(fp16_to_fp32_lookup(yp[2].d))), q2));
                acc_3 = _mm_add_ps(acc_3, _mm_mul_ps(_mm_mul_ps(d0, _mm_set1_ps(fp16_to_fp32_lookup(yp[3].d))), q3));
            }
#else
#define Q1_SSSE3_BLOCK(QS_OFF, Y_IDX, ACC) \
            { \
                __m128i qs16 = _mm_cvtsi32_si128((int)qs32[QS_OFF / 4]); \
                /* Expand low 16 bits (bytes 0,1) into 16 sign mask bytes */ \
                __m128i rep_lo = _mm_shufflelo_epi16(qs16, 0); \
                __m128i sm0 = _mm_cmpeq_epi8( \
                    _mm_and_si128(_mm_shuffle_epi8(rep_lo, byte_shuf), bit_masks), zero); \
                /* Expand high 16 bits (bytes 2,3) into 16 sign mask bytes */ \
                __m128i rep_hi = _mm_shufflelo_epi16(qs16, 0x11); \
                __m128i sm1 = _mm_cmpeq_epi8( \
                    _mm_and_si128(_mm_shuffle_epi8(rep_hi, byte_shuf), bit_masks), zero); \
                __m128i qy0 = _mm_loadu_si128((const __m128i *)yp[Y_IDX].qs); \
                __m128i qy1 = _mm_loadu_si128((const __m128i *)(yp[Y_IDX].qs + 16)); \
                __m128i sy0 = _mm_sub_epi8(_mm_xor_si128(qy0, sm0), sm0); \
                __m128i sy1 = _mm_sub_epi8(_mm_xor_si128(qy1, sm1), sm1); \
                __m128i sum_0 = _mm_madd_epi16(_mm_maddubs_epi16(ones_8, sy0), ones_16); \
                __m128i sum_1 = _mm_madd_epi16(_mm_maddubs_epi16(ones_8, sy1), ones_16); \
                __m128 q = _mm_cvtepi32_ps(_mm_add_epi32(sum_0, sum_1)); \
                (ACC) = _mm_add_ps((ACC), _mm_mul_ps(_mm_mul_ps(d0, \
                    _mm_set1_ps(fp16_to_fp32_lookup(yp[Y_IDX].d))), q)); \
            }
            Q1_SSSE3_BLOCK(0, 0, acc_0)
            Q1_SSSE3_BLOCK(4, 1, acc_1)
            Q1_SSSE3_BLOCK(8, 2, acc_2)
            Q1_SSSE3_BLOCK(12, 3, acc_3)
#undef Q1_SSSE3_BLOCK
#endif
        }
        sumf = hsum_sse(_mm_add_ps(_mm_add_ps(acc_0, acc_1), _mm_add_ps(acc_2, acc_3)));
        return sumf;
    }
#elif defined(PICOLM_NEON)
    /* Plain NEON: expand 32 sign bits -> 32 sign masks via vcreate_u8 from
     * precomputed lookup table (mirrors llama.cpp approach), XOR+subtract Q8_0,
     * accumulate with vpadalq_s16. 1 bit/value, 128 values/block.
     *
     * table_q1_mask: 256 entries of 8 bytes each. For each input byte value
     * 0..255, each of its 8 bits expands to a sign mask byte:
     *   bit=1 -> 0x00 (keep Q8_0 sign), bit=0 -> 0xFF (negate Q8_0).
     * vcreate_u8 converts each 64-bit table entry directly into a uint8x8_t. */
    {
        /* Generate table at first call: for byte value v, each bit i
         * produces byte (v & (1<<i)) ? 0x00 : 0xFF */
        static uint64_t table_q1_mask[256];
        static int tbl_init = 0;
        if (!tbl_init) {
            for (int v = 0; v < 256; v++) {
                uint64_t entry = 0;
                for (int i = 0; i < 8; i++) {
                    entry |= (uint64_t)((v & (1 << i)) ? 0x00 : 0xFF) << (i * 8);
                }
                table_q1_mask[v] = entry;
            }
            tbl_init = 1;
        }

        float sumf = 0.0f;
        for (int ib = 0; ib < nb; ib++) {
            float d0 = fp16_to_fp32_lookup(x[ib].d);
            const uint8_t *qs = x[ib].qs;
            const block_q8_0 *yp = &y[ib * 4];
            float sumi = 0.0f;

            for (int K = 0; K < 4; K++) {
                const uint8_t *bits = &qs[K * 4];

                /* Expand 4 bytes of sign bits -> 32 sign mask bytes
                 * via 4 table lookups + vcreate_u8 -> 2 int8x16 vectors */
                const int8x16_t sm0 = vreinterpretq_s8_u8(
                    vcombine_u8(vcreate_u8(table_q1_mask[bits[0]]),
                                vcreate_u8(table_q1_mask[bits[1]])));
                const int8x16_t sm1 = vreinterpretq_s8_u8(
                    vcombine_u8(vcreate_u8(table_q1_mask[bits[2]]),
                                vcreate_u8(table_q1_mask[bits[3]])));

                /* sy = xor(qy, sm) - sm: bit=1 -> +qy, bit=0 -> -qy */
                const int8x16_t qy0 = vld1q_s8(yp[K].qs);
                const int8x16_t qy1 = vld1q_s8(yp[K].qs + 16);
                const int8x16_t sy0 = vsubq_s8(veorq_s8(qy0, sm0), sm0);
                const int8x16_t sy1 = vsubq_s8(veorq_s8(qy1, sm1), sm1);

                /* Horizontal sum: pairwise add long accumulate */
                int32x4_t p = vdupq_n_s32(0);
                p = vpadalq_s16(p, vpaddlq_s8(sy0));
                p = vpadalq_s16(p, vpaddlq_s8(sy1));
                float d1 = fp16_to_fp32_lookup(yp[K].d);
                sumi += d1 * (float)vaddvq_s32(p);
            }
            sumf += d0 * sumi;
        }
        return sumf;
    }

#else
    /* Scalar fallback */
    float sumf = 0.0f;
    for (int ib = 0; ib < nb; ib++) {
        float d0 = fp16_to_fp32_lookup(x[ib].d);
        float sumi = 0.0f;
        for (int K = 0; K < 4; K++) {
            float d1 = fp16_to_fp32_lookup(y[ib * 4 + K].d);
            int sumi_block = 0;
            const uint8_t *bits = &x[ib].qs[K * 4];
            const int8_t *qy = y[ib * 4 + K].qs;
            for (int b = 0; b < 4; b++, qy += 8) {
                unsigned mask = bits[b];
                sumi_block += ((mask & 0x01) ? qy[0] : -qy[0])
                            + ((mask & 0x02) ? qy[1] : -qy[1])
                            + ((mask & 0x04) ? qy[2] : -qy[2])
                            + ((mask & 0x08) ? qy[3] : -qy[3])
                            + ((mask & 0x10) ? qy[4] : -qy[4])
                            + ((mask & 0x20) ? qy[5] : -qy[5])
                            + ((mask & 0x40) ? qy[6] : -qy[6])
                            + ((mask & 0x80) ? qy[7] : -qy[7]);
            }
            sumi += d1 * (float)sumi_block;
        }
        sumf += d0 * sumi;
    }
    return sumf;
#endif
}

/* vec_dot_q2_0_q8_0: Q2_0 weights x Q8_0 input
 * Q2_0: 32 bytes qs + 2 bytes d per 128 values.
 * Q8_0: 32 bytes qs + 2 bytes d per 32 values.
 * Each Q2_0 block (128 vals) matches 4 Q8_0 blocks. */
float vec_dot_q2_0_q8_0(const void *vx, const void *wy, int n) {
    const block_q2_0 *x = (const block_q2_0 *)vx;
    const block_q8_0 *y = (const block_q8_0 *)wy;
    int nb = n / 128;
    float sumf = 0.0f;

#ifdef PICOLM_VNNI
    /* AVX-512-VNNI path: unpack 2-bit codes c in {0,1,2,3} (value = c-1),
     * then dot((c-1), qy) = dpbusd(c, qy) - dpbusd(1, qy).
     * Ported from llama.cpp ggml_vec_dot_q2_0_q8_0. */
    {
        const __m256i ones   = _mm256_set1_epi8(1);
        const __m128i idxlo  = _mm_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
        const __m128i idxhi  = _mm_setr_epi8(4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7);
        const __m256i mul    = _mm256_setr_epi16(64,16,4,1, 64,16,4,1, 64,16,4,1, 64,16,4,1);
        const __m256i three  = _mm256_set1_epi16(3);

        for (int i = 0; i < nb; i++) {
            const float d0 = fp16_to_fp32_lookup(x[i].d);
            float sumi = 0.0f;
            for (int k = 0; k < 4; k++) {
                const block_q8_0 *yb = &y[i * 4 + k];
                const float d1 = fp16_to_fp32_lookup(yb->d);
                const __m256i qy = _mm256_loadu_si256((const __m256i *)yb->qs);
                /* Load 8 bytes of qs (covers 32 2-bit values for this Q8_0 block) */
                const __m128i src = _mm_loadl_epi64((const __m128i *)&x[i].qs[k * 8]);
                /* Replicate each byte 4x -> 32 bytes in low+high 128-bit lanes */
                const __m256i rep = _mm256_set_m128i(
                    _mm_shuffle_epi8(src, idxhi), _mm_shuffle_epi8(src, idxlo));
                /* Expand bytes to 16-bit, extract 2-bit fields via multiply+shift */
                __m256i r0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rep));
                __m256i r1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(rep, 1));
                r0 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(r0, mul), 6), three);
                r1 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(r1, mul), 6), three);
                /* Pack back to 32 ordered codes */
                __m256i codes = _mm256_permute4x64_epi64(_mm256_packus_epi16(r0, r1), 0xD8);
                const int dp = hsum_i32_8(_mm256_dpbusd_epi32(_mm256_setzero_si256(), codes, qy));
                const int sy = hsum_i32_8(_mm256_dpbusd_epi32(_mm256_setzero_si256(), ones,  qy));
                sumi += d1 * (float)(dp - sy);
            }
            sumf += d0 * sumi;
        }
    }
#elif defined(PICOLM_AVX2)
    /* AVX2 path: same 2-bit unpack as VNNI (pshufb + cvtepu8 + mul+shift),
     * but dot product via pmaddubsw + pmaddwd instead of dpbusd.
     * codes in {0,1,2,3} -> sign-extend to int8 -> pmaddubsw with qy.
     * Then subtract dot(1, qy) for the offset. */
    {
        const __m128i idxlo  = _mm_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
        const __m128i idxhi  = _mm_setr_epi8(4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7);
        const __m256i mul    = _mm256_setr_epi16(64,16,4,1, 64,16,4,1, 64,16,4,1, 64,16,4,1);
        const __m256i three  = _mm256_set1_epi16(3);
        const __m256i ones   = _mm256_set1_epi8(1);

        for (int i = 0; i < nb; i++) {
            const float d0 = fp16_to_fp32_lookup(x[i].d);
            float sumi = 0.0f;
            for (int k = 0; k < 4; k++) {
                const block_q8_0 *yb = &y[i * 4 + k];
                const float d1 = fp16_to_fp32_lookup(yb->d);
                const __m256i qy = _mm256_loadu_si256((const __m256i *)yb->qs);
                /* Unpack 8 bytes of qs -> 32 2-bit codes (same as VNNI) */
                const __m128i src = _mm_loadl_epi64((const __m128i *)&x[i].qs[k * 8]);
                const __m256i rep = _mm256_set_m128i(
                    _mm_shuffle_epi8(src, idxhi), _mm_shuffle_epi8(src, idxlo));
                __m256i r0 = _mm256_cvtepu8_epi16(_mm256_castsi256_si128(rep));
                __m256i r1 = _mm256_cvtepu8_epi16(_mm256_extracti128_si256(rep, 1));
                r0 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(r0, mul), 6), three);
                r1 = _mm256_and_si256(_mm256_srli_epi16(_mm256_mullo_epi16(r1, mul), 6), three);
                __m256i codes = _mm256_permute4x64_epi64(_mm256_packus_epi16(r0, r1), 0xD8);
                /* Dot product: codes are unsigned {0,1,2,3}, qy is signed int8.
                 * pmaddubsw: unsigned x signed -> signed 16-bit (16 pairs).
                 * pmaddwd: sum adjacent 16-bit -> 32-bit (8 sums). */
                __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(codes, qy),
                                                _mm256_set1_epi16(1));
                int dp = hsum_i32_8(p);
                /* Subtract offset: dot(1, qy) */
                __m256i sy_p = _mm256_madd_epi16(_mm256_maddubs_epi16(ones, qy),
                                                   _mm256_set1_epi16(1));
                int sy = hsum_i32_8(sy_p);
                sumi += d1 * (float)(dp - sy);
            }
            sumf += d0 * sumi;
        }
    }
#elif defined(PICOLM_FMA)
    /* AVX+FMA path: 128-bit unpack + maddubs. Process one Q2_0 block at a time
     * using 128-bit pshufb for the 2-bit expansion. Two 128-bit halves per block.
     * Uses SSE2 punpcklbw/punpckhbw for byte->16-bit expansion (AVX2-only
     * _mm_cvtepu8_epi16 not available without AVX2). */
    {
        const __m128i idxlo   = _mm_setr_epi8(0,0,0,0,1,1,1,1,2,2,2,2,3,3,3,3);
        const __m128i idxhi   = _mm_setr_epi8(4,4,4,4,5,5,5,5,6,6,6,6,7,7,7,7);
        const __m128i ones_16 = _mm_set1_epi16(1);
        const __m128i ones_8  = _mm_set1_epi8(1);
        const __m128i mulhi_s = _mm_setr_epi16(64,16,4,1, 64,16,4,1);
        const __m128i mul   = mulhi_s;  /* [64,16,4,1, 64,16,4,1] in low 8 */
        const __m128i mulhi = _mm_slli_si128(mulhi_s, 8);  /* [0,0,0,0, 0,0,0,0, 64,16,4,1, 64,16,4,1] */
        const __m128i three   = _mm_set1_epi16(3);
        __m256 acc = _mm256_setzero_ps();

        for (int i = 0; i < nb; i++) {
            const float d0 = fp16_to_fp32_lookup(x[i].d);
            __m256 acc_block = _mm256_setzero_ps();
            for (int k = 0; k < 4; k++) {
                const block_q8_0 *yb = &y[i * 4 + k];
                const float d1 = fp16_to_fp32_lookup(yb->d);
                const __m128i src = _mm_loadl_epi64((const __m128i *)&x[i].qs[k * 8]);

                /* Unpack low 4 bytes of qs (16 2-bit codes) -> 16 int8 values */
                {
                    const __m128i rep = _mm_shuffle_epi8(src, idxlo);
                    /* punpcklbw + punpckhbw replaces AVX2-only _mm_cvtepu8_epi16 */
                    __m128i r0 = _mm_unpacklo_epi8(rep, _mm_setzero_si128());
                    r0 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(r0, mul), 6), three);
                    __m128i r1 = _mm_unpackhi_epi8(rep, _mm_setzero_si128());
                    r1 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(r1, mulhi), 6), three);
                    __m128i codes = _mm_packus_epi16(r0, r1);
                    /* codes: 16 unsigned bytes {0,1,2,3}; qy0: 16 signed bytes */
                    const __m128i qy0 = _mm_loadl_epi64((const __m128i *)&yb->qs[0]);
                    __m128i p = _mm_madd_epi16(_mm_maddubs_epi16(codes, qy0), ones_16);
                    __m128i sy = _mm_madd_epi16(_mm_maddubs_epi16(ones_8, qy0), ones_16);
                    p = _mm_sub_epi32(p, sy);
                    acc_block = _mm256_fmadd_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(p)),
                                                 _mm256_set1_ps(d1), acc_block);
                }
                /* Unpack high 4 bytes of qs (16 2-bit codes) -> 16 int8 values */
                {
                    const __m128i rep = _mm_shuffle_epi8(src, idxhi);
                    __m128i r0 = _mm_unpacklo_epi8(rep, _mm_setzero_si128());
                    r0 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(r0, mul), 6), three);
                    __m128i r1 = _mm_unpackhi_epi8(rep, _mm_setzero_si128());
                    r1 = _mm_and_si128(_mm_srli_epi16(_mm_mullo_epi16(r1, mulhi), 6), three);
                    __m128i codes = _mm_packus_epi16(r0, r1);
                    const __m128i qy0 = _mm_loadl_epi64((const __m128i *)&yb->qs[16]);
                    __m128i p = _mm_madd_epi16(_mm_maddubs_epi16(codes, qy0), ones_16);
                    __m128i sy = _mm_madd_epi16(_mm_maddubs_epi16(ones_8, qy0), ones_16);
                    p = _mm_sub_epi32(p, sy);
                    acc_block = _mm256_fmadd_ps(_mm256_castps128_ps256(_mm_cvtepi32_ps(p)),
                                                 _mm256_set1_ps(d1), acc_block);
                }
            }
            acc = _mm256_fmadd_ps(_mm256_set1_ps(d0), acc_block, acc);
        }
        sumf = hsum_avx(acc);
    }
#elif defined(PICOLM_NEON)
    /* Plain NEON: expand 2-bit codes from qs via vqtbl1q_u8 table lookup,
     * subtract offset 1, multiply by Q8_0, sum with vmull_s8 + vpaddlq_s16.
     * Mirrors llama.cpp approach but without DOTPROD.
     *
     * Each Q2_0 block: 32 bytes qs = 128 2-bit values, matching 4 Q8_0 blocks.
     * Per Q8_0 sub-block: 8 bytes of qs -> 32 2-bit codes -> 32 int8 values. */
    {
        /* Replicate pattern: each of 4 bytes repeated 4 times */
        static const uint8_t tbl_idx_lo[16] = {0,0,0,0, 1,1,1,1, 2,2,2,2, 3,3,3,3};
        static const uint8_t tbl_idx_hi[16] = {4,4,4,4, 5,5,5,5, 6,6,6,6, 7,7,7,7};
        /* Arithmetic right-shift by 0,2,4,6 for each 2-bit field */
        static const int8_t shift_vals[16] = {0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6, 0,-2,-4,-6};
        const uint8x16_t idx_lo = vld1q_u8(tbl_idx_lo);
        const uint8x16_t idx_hi = vld1q_u8(tbl_idx_hi);
        const int8x16_t shifts = vld1q_s8(shift_vals);
        const uint8x16_t mask2 = vdupq_n_u8(3);
        const int8x16_t one = vdupq_n_s8(1);

        for (int i = 0; i < nb; i++) {
            const float d0 = fp16_to_fp32_lookup(x[i].d);
            float sumi = 0.0f;

            for (int k = 0; k < 4; k++) {
                const block_q8_0 *yb = &y[i * 4 + k];
                const float d1 = fp16_to_fp32_lookup(yb->d);

                /* Load 8 bytes of packed 2-bit values, duplicate to fill 16 */
                const uint8x8_t raw = vld1_u8(&x[i].qs[k * 8]);
                const uint8x16_t raw16 = vcombine_u8(raw, raw);

                /* Expand bytes 0-3: replicate each byte 4x, shift, mask -> 16 2-bit codes */
                uint8x16_t bytes0 = vqtbl1q_u8(raw16, idx_lo);
                int8x16_t qv0 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshlq_u8(bytes0, shifts), mask2)),
                    one);

                /* Expand bytes 4-7: replicate each byte 4x, shift, mask -> 16 2-bit codes */
                uint8x16_t bytes1 = vqtbl1q_u8(raw16, idx_hi);
                int8x16_t qv1 = vsubq_s8(
                    vreinterpretq_s8_u8(vandq_u8(vshlq_u8(bytes1, shifts), mask2)),
                    one);

                /* Dot product: vmull_s8 + vpaddlq_s16 (no DOTPROD) */
                const int8x16_t y0 = vld1q_s8(yb->qs);
                const int8x16_t y1 = vld1q_s8(yb->qs + 16);

                /* qv0 . y0 */
                int16x8_t p0 = vmull_s8(vget_low_s8(qv0), vget_low_s8(y0));
                int16x8_t p1 = vmull_s8(vget_high_s8(qv0), vget_high_s8(y0));
                /* qv1 . y1 */
                int16x8_t p2 = vmull_s8(vget_low_s8(qv1), vget_low_s8(y1));
                int16x8_t p3 = vmull_s8(vget_high_s8(qv1), vget_high_s8(y1));

                int32x4_t s0 = vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1));
                int32x4_t s1 = vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3));
                int32_t total = vaddvq_s32(vaddq_s32(s0, s1));

                sumi += d1 * (float)total;
            }
            sumf += d0 * sumi;
        }
    }
#else
    /* Scalar fallback */
    for (int ib = 0; ib < nb; ib++) {
        float d0 = fp16_to_fp32_lookup(x[ib].d);
        float sumi = 0.0f;
        for (int K = 0; K < 4; K++) {
            float d1 = fp16_to_fp32_lookup(y[ib * 4 + K].d);
            int sumi_block = 0;
            const uint8_t *qs = &x[ib].qs[K * 8];
            const int8_t *qy = y[ib * 4 + K].qs;
            for (int b = 0; b < 8; b++) {
                uint8_t byte = qs[b];
                sumi_block += ((int)((byte >> 0) & 3) - 1) * qy[b*4 + 0];
                sumi_block += ((int)((byte >> 2) & 3) - 1) * qy[b*4 + 1];
                sumi_block += ((int)((byte >> 4) & 3) - 1) * qy[b*4 + 2];
                sumi_block += ((int)((byte >> 6) & 3) - 1) * qy[b*4 + 3];
            }
            sumi += d1 * (float)sumi_block;
        }
        sumf += d0 * sumi;
    }
#endif
    return sumf;
}

/* vec_dot for Q4_0_4_4: dequantize row 0 of interleaved block, then dot
 * Interleaving: qs[k*16 + r*4 + j] = row_r.qs[k*4 + j] ^ 0x88
 * For row 0: qs[k*16 + j] for k=0..3, j=0..3 */
/* Row-0 dot for the generic vec_dot() fallback. Delegates to the dequantizer
 * rather than re-implementing the nibble walk: the previous hand-written copy
 * had the same three bugs as the old dequantizer (row 0 only, wrong nibble
 * extraction, wrong value order), and duplicating the layout twice is what let
 * them drift apart in the first place. */
float vec_dot_q4_0_4_4_f32(const void *src, const float *x, int n) {
    float tmp_stack[256];
    float *tmp = (n <= 256) ? tmp_stack : (float *)malloc((size_t)n * sizeof(float));
    if (!tmp) return 0.0f;
    dequantize_row_q4_0_4_4(src, tmp, n);
    float r = vec_dot_f32_f32(tmp, x, n);
    if (tmp != tmp_stack) free(tmp);
    return r;
}

/* vec_dot for Q4_0_4_8: dequantize row 0 of interleaved block (blocklen=8), then dot
 * Interleaving: qs[k*32 + r*8 + j] = row_r.qs[k*8 + j] ^ 0x88
 * For row 0: qs[k*32 + j] for k=0..1, j=0..7 */
/* Row-0 dot; delegates to the dequantizer (see vec_dot_q4_0_4_4_f32). */
float vec_dot_q4_0_4_8_f32(const void *src, const float *x, int n) {
    float tmp_stack[256];
    float *tmp = (n <= 256) ? tmp_stack : (float *)malloc((size_t)n * sizeof(float));
    if (!tmp) return 0.0f;
    dequantize_row_q4_0_4_8(src, tmp, n);
    float r = vec_dot_f32_f32(tmp, x, n);
    if (tmp != tmp_stack) free(tmp);
    return r;
}

/* vec_dot for Q4_0_8_8: dequantize row 0 of interleaved block, then dot product */
/* Row-0 dot; delegates to the dequantizer (see vec_dot_q4_0_4_4_f32). */
float vec_dot_q4_0_8_8_f32(const void *src, const float *x, int n) {
    float tmp_stack[256];
    float *tmp = (n <= 256) ? tmp_stack : (float *)malloc((size_t)n * sizeof(float));
    if (!tmp) return 0.0f;
    dequantize_row_q4_0_8_8(src, tmp, n);
    float r = vec_dot_f32_f32(tmp, x, n);
    if (tmp != tmp_stack) free(tmp);
    return r;
}

/* ================================================================
 * vec_dot_q2_K_q8_K: int8 MAC for Q2_K weights * Q8_K input
 * Adapted from llama.cpp ggml_vec_dot_q2_K_q8_K (arm NEON path + generic).
 *
 * Q2_K block: 256 values, 84 bytes
 *   scales[16] - packed 4-bit scales+mins (lower 4 = scale, upper 4 = min)
 *   qs[64]     - 2-bit quantized values (2 bits * 64 * 2 chunks = 256)
 *   d          - super-block scale (FP16)
 *   dmin       - super-block min   (FP16)
 *
 * Dequant formula: val = d * scale * q - dmin * min
 * where q in {0,1,2,3} and scale/min are 4-bit each.
 *
 * Dot product: sum(d * scale * q * q8 - dmin * min * q8)
 *            = d * sum(scale * (q*q8)) - dmin * sum(min * sum(q8_per_group))
 *
 * The second term uses bsums (precomputed sum of q8 in groups of 16).
 * ================================================================ */
float vec_dot_q2_K_q8_K(const void *src_q2, const void *src_q8, int n) {
    const block_q2_K *x = (const block_q2_K *)src_q2;
    const block_q8_K *y = (const block_q8_K *)src_q8;
    const int nb = n / 256;
    float sumf = 0.0f;

#ifdef PICOLM_I8MM
    /* I8MM: vmmlaq_s32 for 16x int8 MAC -> 4x int32 lanes per call.
     * Each Q2_K block = 256 values in 2 chunks of 128.
     * Per chunk: 4 shifts x 2 halves (16 values each) = 8 sub-blocks of 16.
     * vmmlaq_s32: 16 int8 x int8 -> 4 int32 lanes.
     * Lanes 0+3 = full 16-element dot product.
     * One vmmlaq call per 16-element group. */
    const uint8x16_t m3 = vdupq_n_u8(0x3);
    const uint8x16_t m4 = vdupq_n_u8(0xF);

    for (int i = 0; i < nb; ++i) {
        const float d    = fp16_to_fp32_lookup(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32_lookup(x[i].dmin) * y[i].d;

        const uint8_t *q2 = x[i].qs;
        const int8_t  *q8 = y[i].qs;
        const uint8_t *sc = x[i].scales;

        /* Extract scales (lower 4 bits) */
        const uint8x16_t mins_and_scales = vld1q_u8(sc);
        const uint8x16_t scales_v = vandq_u8(mins_and_scales, m4);
        const int8x16_t  scales_s8 = vreinterpretq_s8_u8(scales_v);

        /* Min correction: dmin * sum(bsums[j] * min[j]) */
        const uint8x16_t mins_v = vshrq_n_u8(mins_and_scales, 4);
        const int16x4_t b0 = vld1_s16(y[i].bsums);
        const int16x4_t b1 = vld1_s16(y[i].bsums + 4);
        const int16x4_t b2 = vld1_s16(y[i].bsums + 8);
        const int16x4_t b3 = vld1_s16(y[i].bsums + 12);
        const int32x4_t mm0 = vmull_s16(vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins_v)))), b0);
        const int32x4_t mm1 = vmull_s16(vget_high_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins_v)))), b1);
        const int32x4_t mm2 = vmull_s16(vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins_v)))), b2);
        const int32x4_t mm3 = vmull_s16(vget_high_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins_v)))), b3);
        const int32x4_t msum = vaddq_s32(vaddq_s32(mm0, mm1), vaddq_s32(mm2, mm3));
        const int summs = vaddvq_s32(msum);

        int isum = 0;
        int is = 0;
        for (int chunk = 0; chunk < 2; ++chunk) {
            uint8x16_t q2a = vld1q_u8(q2);
            uint8x16_t q2b = vld1q_u8(q2 + 16);
            q2 += 32;

            for (int shift_i = 0; shift_i < 4; ++shift_i) {
                const int8x16_t qa = vreinterpretq_s8_u8(vandq_u8(q2a, m3));
                const int8x16_t qb = vreinterpretq_s8_u8(vandq_u8(q2b, m3));
                q2a = vshrq_n_u8(q2a, 2);
                q2b = vshrq_n_u8(q2b, 2);

                const int8x16_t q8a = vld1q_s8(q8);
                const int8x16_t q8b = vld1q_s8(q8 + 16);
                q8 += 32;

                int32x4_t s0 = vmmlaq_s32(vdupq_n_s32(0), qa, q8a);
                int32x4_t s1 = vmmlaq_s32(vdupq_n_s32(0), qb, q8b);
                /* SMMLA diagonal: lanes 0+3 are the dot products,
                 * lanes 1+2 are cross-terms. Extract 0+3. */
                int dot_a = vgetq_lane_s32(s0, 0) + vgetq_lane_s32(s0, 3);
                int dot_b = vgetq_lane_s32(s1, 0) + vgetq_lane_s32(s1, 3);

                isum += dot_a * (int)scales_s8[is] + dot_b * (int)scales_s8[is + 1];
                is += 2;
            }
        }

        sumf += d * (float)isum - dmin * (float)summs;
    }

#elif defined(PICOLM_DOTPROD)
    /* ARMv8.2 dotprod: vdotq_s32 for 16x int8 MAC -> 1 int32 accumulation.
     * Each 16-element group uses one vdotq_s32 call.
     * Pattern mirrors llama.cpp's NEON dotprod Q2_K path. */
    const uint8x16_t m3 = vdupq_n_u8(0x3);
    const uint8x16_t m4 = vdupq_n_u8(0xF);

    for (int i = 0; i < nb; ++i) {
        const float d    = fp16_to_fp32_lookup(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32_lookup(x[i].dmin) * y[i].d;

        const uint8_t *q2 = x[i].qs;
        const int8_t  *q8 = y[i].qs;
        const uint8_t *sc = x[i].scales;

        const uint8x16_t mins_and_scales = vld1q_u8(sc);
        const uint8x16_t scales_v = vandq_u8(mins_and_scales, m4);
        const int8x16_t  scales_s8 = vreinterpretq_s8_u8(scales_v);

        const uint8x16_t mins_v = vshrq_n_u8(mins_and_scales, 4);
        const int16x4_t b0 = vld1_s16(y[i].bsums);
        const int16x4_t b1 = vld1_s16(y[i].bsums + 4);
        const int16x4_t b2 = vld1_s16(y[i].bsums + 8);
        const int16x4_t b3 = vld1_s16(y[i].bsums + 12);
        const int32x4_t mm0 = vmull_s16(vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins_v)))), b0);
        const int32x4_t mm1 = vmull_s16(vget_high_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins_v)))), b1);
        const int32x4_t mm2 = vmull_s16(vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins_v)))), b2);
        const int32x4_t mm3 = vmull_s16(vget_high_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins_v)))), b3);
        const int32x4_t msum = vaddq_s32(vaddq_s32(mm0, mm1), vaddq_s32(mm2, mm3));
        const int summs = vaddvq_s32(msum);

        int isum = 0;
        int is = 0;
        const int32x4_t vzero = vdupq_n_s32(0);

        for (int chunk = 0; chunk < 2; ++chunk) {
            uint8x16_t q2a = vld1q_u8(q2);
            uint8x16_t q2b = vld1q_u8(q2 + 16);
            q2 += 32;

            for (int shift_i = 0; shift_i < 4; ++shift_i) {
                const int8x16_t qa = vreinterpretq_s8_u8(vandq_u8(q2a, m3));
                const int8x16_t qb = vreinterpretq_s8_u8(vandq_u8(q2b, m3));
                q2a = vshrq_n_u8(q2a, 2);
                q2b = vshrq_n_u8(q2b, 2);

                const int8x16_t q8a = vld1q_s8(q8);
                const int8x16_t q8b = vld1q_s8(q8 + 16);
                q8 += 32;

                int dot_a = vaddvq_s32(vdotq_s32(vzero, qa, q8a));
                int dot_b = vaddvq_s32(vdotq_s32(vzero, qb, q8b));

                isum += dot_a * (int)scales_s8[is] + dot_b * (int)scales_s8[is + 1];
                is += 2;
            }
        }

        sumf += d * (float)isum - dmin * (float)summs;
    }

#elif defined(PICOLM_NEON)
    /* Plain NEON (no dotprod, no I8MM): vmull_s8 + vpaddlq_s16.
     * Same algorithm as above but without dotprod or I8MM instructions. */
    const uint8x16_t m3  = vdupq_n_u8(0x3);
    const uint8x16_t m4  = vdupq_n_u8(0xF);

    for (int i = 0; i < nb; ++i) {
        const float d    = fp16_to_fp32_lookup(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32_lookup(x[i].dmin) * y[i].d;

        const uint8_t *q2 = x[i].qs;
        const int8_t  *q8 = y[i].qs;
        const uint8_t *sc = x[i].scales;

        const uint8x16_t mins_and_scales = vld1q_u8(sc);
        const uint8x16_t scales_v = vandq_u8(mins_and_scales, m4);
        const int8x16_t  scales_s8 = vreinterpretq_s8_u8(scales_v);

        const uint8x16_t mins_v = vshrq_n_u8(mins_and_scales, 4);
        const int16x4_t b0 = vld1_s16(y[i].bsums);
        const int16x4_t b1 = vld1_s16(y[i].bsums + 4);
        const int16x4_t b2 = vld1_s16(y[i].bsums + 8);
        const int16x4_t b3 = vld1_s16(y[i].bsums + 12);
        const int32x4_t mm0 = vmull_s16(vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins_v)))), b0);
        const int32x4_t mm1 = vmull_s16(vget_high_s16(vreinterpretq_s16_u16(vmovl_u8(vget_low_u8(mins_v)))), b1);
        const int32x4_t mm2 = vmull_s16(vget_low_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins_v)))), b2);
        const int32x4_t mm3 = vmull_s16(vget_high_s16(vreinterpretq_s16_u16(vmovl_u8(vget_high_u8(mins_v)))), b3);
        const int32x4_t msum = vaddq_s32(vaddq_s32(mm0, mm1), vaddq_s32(mm2, mm3));
        const int summs = vaddvq_s32(msum);

        int isum = 0;
        int is = 0;
        for (int chunk = 0; chunk < 2; ++chunk) {
            uint8x16_t q2a = vld1q_u8(q2);
            uint8x16_t q2b = vld1q_u8(q2 + 16);
            q2 += 32;

            for (int shift_i = 0; shift_i < 4; ++shift_i) {
                const int8x16_t qa = vreinterpretq_s8_u8(vandq_u8(q2a, m3));
                const int8x16_t qb = vreinterpretq_s8_u8(vandq_u8(q2b, m3));
                q2a = vshrq_n_u8(q2a, 2);
                q2b = vshrq_n_u8(q2b, 2);

                const int8x16_t q8a = vld1q_s8(q8);
                const int8x16_t q8b = vld1q_s8(q8 + 16);
                q8 += 32;

                const int16x8_t p0a = vmull_s8(vget_low_s8(qa), vget_low_s8(q8a));
                const int16x8_t p1a = vmull_s8(vget_high_s8(qa), vget_high_s8(q8a));
                const int32x4_t s0a = vaddq_s32(vpaddlq_s16(p0a), vpaddlq_s16(p1a));
                int dot_a = vaddvq_s32(s0a);

                const int16x8_t p0b = vmull_s8(vget_low_s8(qb), vget_low_s8(q8b));
                const int16x8_t p1b = vmull_s8(vget_high_s8(qb), vget_high_s8(q8b));
                const int32x4_t s0b = vaddq_s32(vpaddlq_s16(p0b), vpaddlq_s16(p1b));
                int dot_b = vaddvq_s32(s0b);

                isum += dot_a * (int)scales_s8[is] + dot_b * (int)scales_s8[is + 1];
                is += 2;
            }
        }

        sumf += d * (float)isum - dmin * (float)summs;
    }

#elif defined(PICOLM_AVX2)
    /* AVX2 path: 256-bit SIMD for Q2_K dot product.
     * Extracts 4 shifts of 2-bit quants (0,2,4,6) from 32 bytes per iteration,
     * processes with maddubs+madd_epi16. Adapted from llama.cpp. */
    {
        const __m256i m3 = _mm256_set1_epi8(3);
        const __m128i m4 = _mm_set1_epi8(0xF);

        __m256 acc = _mm256_setzero_ps();

        for (int i = 0; i < nb; ++i) {
            const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
            const float dmin = -y[i].d * fp16_to_fp32_lookup(x[i].dmin);

            const uint8_t *q2 = x[i].qs;
            const int8_t  *q8 = y[i].qs;

            /* Load all 16 scale+min bytes at once */
            const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*)x[i].scales);
            const __m128i scales8 = _mm_and_si128(mins_and_scales, m4);
            const __m128i mins8   = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);

            /* Min correction: dmin * sum(bsums[j] * mins[j]) */
            const __m256i mins = _mm256_cvtepi8_epi16(mins8);
            const __m256i prod = _mm256_madd_epi16(mins, _mm256_loadu_si256((const __m256i*)y[i].bsums));
            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&dmin), _mm256_cvtepi32_ps(prod), acc);

            /* Prepare scales: convert 16 scale bytes to 16 int16, split into
             * low 8 and high 8, each duplicated into a __m256i for shuffling. */
            const __m256i all_scales = _mm256_cvtepi8_epi16(scales8);
            const __m128i l_scales = _mm256_extracti128_si256(all_scales, 0);
            const __m128i h_scales = _mm256_extracti128_si256(all_scales, 1);
            const __m256i scales[2] = {
                _mm256_set_m128i(l_scales, l_scales),
                _mm256_set_m128i(h_scales, h_scales),
            };

            __m256i sumi = _mm256_setzero_si256();

            /* 256 q2 values = 64 bytes = 2 chunks of 32 bytes.
             * Each chunk: 4 shifts (bits 0,2,4,6), 32 q2 values per shift. */
            for (int j = 0; j < 2; ++j) {
                const __m256i q2bits = _mm256_loadu_si256((const __m256i*)q2);
                q2 += 32;

                const __m256i q8_0 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                const __m256i q8_1 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                const __m256i q8_2 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;
                const __m256i q8_3 = _mm256_loadu_si256((const __m256i*)q8); q8 += 32;

                const __m256i q2_0 = _mm256_and_si256(q2bits, m3);
                const __m256i q2_1 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 2), m3);
                const __m256i q2_2 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 4), m3);
                const __m256i q2_3 = _mm256_and_si256(_mm256_srli_epi16(q2bits, 6), m3);

                __m256i p0 = _mm256_maddubs_epi16(q2_0, q8_0);
                __m256i p1 = _mm256_maddubs_epi16(q2_1, q8_1);
                __m256i p2 = _mm256_maddubs_epi16(q2_2, q8_2);
                __m256i p3 = _mm256_maddubs_epi16(q2_3, q8_3);

                /* Shuffle scales: same pattern for both chunks, indexed by shift only.
                 * Each shift uses 2 consecutive scales (one per 16-element half). */
                p0 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q2k(0)), p0);
                p1 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q2k(1)), p1);
                p2 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q2k(2)), p2);
                p3 = _mm256_madd_epi16(_mm256_shuffle_epi8(scales[j], get_scale_shuffle_q2k(3)), p3);

                p0 = _mm256_add_epi32(p0, p1);
                p2 = _mm256_add_epi32(p2, p3);
                sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p0, p2));
            }

            acc = _mm256_fmadd_ps(_mm256_broadcast_ss(&d), _mm256_cvtepi32_ps(sumi), acc);
        }

        sumf = hsum_avx(acc);
    }

#elif defined(PICOLM_AVX)
    /* AVX1 path: 128-bit integer + 256-bit float accumulation.
     * Processes 16 q2 bytes per iteration (8 shifts of 2-bit quants).
     * Adapted from llama.cpp. */
    {
        const __m128i m3 = _mm_set1_epi8(0x3);
        const __m128i m4 = _mm_set1_epi8(0xF);
        const __m128i m2 = _mm_set1_epi8(0x2);

        __m256 acc = _mm256_setzero_ps();

        for (int i = 0; i < nb; ++i) {
            const float dall = y[i].d * fp16_to_fp32_lookup(x[i].d);
            const float dmin = -y[i].d * fp16_to_fp32_lookup(x[i].dmin);

            const uint8_t *q2 = x[i].qs;
            const int8_t  *q8 = y[i].qs;

            /* Min correction */
            const __m128i mins_and_scales = _mm_loadu_si128((const __m128i*)x[i].scales);
            const __m128i scales16 = _mm_and_si128(mins_and_scales, m4);
            const __m128i mins16 = _mm_and_si128(_mm_srli_epi16(mins_and_scales, 4), m4);
            const __m128i mins_0 = _mm_cvtepi8_epi16(mins16);
            const __m128i mins_1 = _mm_cvtepi8_epi16(_mm_unpackhi_epi64(mins16, mins16));
            const __m128i summs_0 = _mm_madd_epi16(mins_0, _mm_loadu_si128((const __m128i*)&y[i].bsums[0]));
            const __m128i summs_1 = _mm_madd_epi16(mins_1, _mm_loadu_si128((const __m128i*)&y[i].bsums[8]));
            acc = _mm256_add_ps(_mm256_mul_ps(_mm256_broadcast_ss(&dmin),
                    _mm256_cvtepi32_ps(_mm256_set_m128i(summs_1, summs_0))), acc);

            /* Prepare scales */
            const __m128i scales_0 = _mm_cvtepi8_epi16(scales16);
            const __m128i scales_1 = _mm_cvtepi8_epi16(_mm_unpackhi_epi64(scales16, scales16));
            const __m128i scales[2] = {scales_0, scales_1};

            __m128i sumi_0 = _mm_setzero_si128();
            __m128i sumi_1 = _mm_setzero_si128();

            for (int j = 0; j < 2; ++j) {
                /* Load 32 q2 bytes as 2x16, extract 8 shifts total */
                __m128i q2bits = _mm_loadu_si128((const __m128i*)q2); q2 += 16;
                const __m128i q2_0 = _mm_and_si128(q2bits, m3);
                const __m128i q2_2 = _mm_and_si128(_mm_srli_epi16(q2bits, 2), m3);
                const __m128i q2_4 = _mm_and_si128(_mm_srli_epi16(q2bits, 4), m3);
                const __m128i q2_6 = _mm_and_si128(_mm_srli_epi16(q2bits, 6), m3);
                q2bits = _mm_loadu_si128((const __m128i*)q2); q2 += 16;
                const __m128i q2_1 = _mm_and_si128(q2bits, m3);
                const __m128i q2_3 = _mm_and_si128(_mm_srli_epi16(q2bits, 2), m3);
                const __m128i q2_5 = _mm_and_si128(_mm_srli_epi16(q2bits, 4), m3);
                const __m128i q2_7 = _mm_and_si128(_mm_srli_epi16(q2bits, 6), m3);

                /* Load 8x16 q8 bytes */
                const __m128i q8_0 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
                const __m128i q8_1 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
                const __m128i q8_2 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
                const __m128i q8_3 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
                const __m128i q8_4 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
                const __m128i q8_5 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
                const __m128i q8_6 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;
                const __m128i q8_7 = _mm_loadu_si128((const __m128i*)q8); q8 += 16;

                __m128i p0 = _mm_maddubs_epi16(q2_0, q8_0);
                __m128i p1 = _mm_maddubs_epi16(q2_1, q8_1);
                __m128i p2 = _mm_maddubs_epi16(q2_2, q8_2);
                __m128i p3 = _mm_maddubs_epi16(q2_3, q8_3);
                __m128i p4 = _mm_maddubs_epi16(q2_4, q8_4);
                __m128i p5 = _mm_maddubs_epi16(q2_5, q8_5);
                __m128i p6 = _mm_maddubs_epi16(q2_6, q8_6);
                __m128i p7 = _mm_maddubs_epi16(q2_7, q8_7);

                /* Shuffle scales: 0x0100 pattern, stepping by 0x0200 */
                __m128i shuffle = _mm_set1_epi16(0x0100);
                p0 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p0);
                shuffle = _mm_add_epi16(shuffle, m2);
                p1 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p1);
                shuffle = _mm_add_epi16(shuffle, m2);
                p2 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p2);
                shuffle = _mm_add_epi16(shuffle, m2);
                p3 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p3);
                shuffle = _mm_add_epi16(shuffle, m2);
                p4 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p4);
                shuffle = _mm_add_epi16(shuffle, m2);
                p5 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p5);
                shuffle = _mm_add_epi16(shuffle, m2);
                p6 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p6);
                shuffle = _mm_add_epi16(shuffle, m2);
                p7 = _mm_madd_epi16(_mm_shuffle_epi8(scales[j], shuffle), p7);

                p0 = _mm_add_epi32(p0, p1);
                p2 = _mm_add_epi32(p2, p3);
                p4 = _mm_add_epi32(p4, p5);
                p6 = _mm_add_epi32(p6, p7);

                sumi_0 = _mm_add_epi32(sumi_0, _mm_add_epi32(p0, p2));
                sumi_1 = _mm_add_epi32(sumi_1, _mm_add_epi32(p4, p6));
            }

            __m256i sumi = _mm256_set_m128i(sumi_1, sumi_0);
            acc = _mm256_add_ps(_mm256_mul_ps(_mm256_broadcast_ss(&dall),
                    _mm256_cvtepi32_ps(sumi)), acc);
        }

        sumf = hsum_avx(acc);
    }

#else
    /* Scalar fallback (mirrors llama.cpp generic path) */
    for (int i = 0; i < nb; ++i) {
        const uint8_t *q2 = x[i].qs;
        const int8_t  *q8 = y[i].qs;
        const uint8_t *sc = x[i].scales;

        int summs = 0;
        for (int j = 0; j < 16; ++j) {
            summs += y[i].bsums[j] * (int)(sc[j] >> 4);
        }

        const float d    = fp16_to_fp32_lookup(x[i].d)    * y[i].d;
        const float dmin = fp16_to_fp32_lookup(x[i].dmin) * y[i].d;

        int isum = 0;
        int is = 0;
        for (int chunk = 0; chunk < 2; ++chunk) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                int s = sc[is++] & 0xF;
                int isuml = 0;
                for (int l = 0; l < 16; ++l) isuml += q8[l] * ((q2[l] >> shift) & 3);
                isum += s * isuml;

                s = sc[is++] & 0xF;
                isuml = 0;
                for (int l = 0; l < 16; ++l) isuml += q8[l + 16] * ((q2[l + 16] >> shift) & 3);
                isum += s * isuml;

                shift += 2;
                q8 += 32;
            }
            q2 += 32;
        }

        sumf += d * (float)isum - dmin * (float)summs;
    }
#endif
    return sumf;
}

/* ================================================================
 * vec_dot_q2_K_f32: Q2_K weights x float32 activations
 * Pre-quantizes activations to Q8_K and delegates to vec_dot_q2_K_q8_K.
 * ================================================================ */
float vec_dot_q2_K_f32(const void *src, const float *x, int n) {
    /* Pre-quantize x to Q8_K and delegate to vec_dot_q2_K_q8_K.
     * For small n, quantization overhead dominates; fall back to scalar. */
    if (n >= 256 && n % 256 == 0) {
        size_t nq8 = (size_t)(n / 256) * sizeof(block_q8_K);
        /* Use stack buffer for small sizes to avoid malloc overhead */
        block_q8_K qx_buf[2];
        block_q8_K *qx;
        int qx_owned = 0;

        if (nq8 <= sizeof(qx_buf)) {
            qx = qx_buf;
        } else {
            qx = (block_q8_K *)malloc(nq8);
            if (!qx) goto scalar_path;
            qx_owned = 1;
        }
        quantize_row_q8_K(x, qx, n);
        float result = vec_dot_q2_K_q8_K(src, qx, n);
        if (qx_owned) free(qx);
        return result;

    scalar_path:
        ;
    }

    /* Scalar fallback: dequantize Q2_K to float, then dot */
    const block_q2_K *blocks = (const block_q2_K *)src;
    int nb = n / 256;
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        float d    = fp16_to_fp32_lookup(blocks[i].d);
        float dmin = fp16_to_fp32_lookup(blocks[i].dmin);
        const uint8_t *q = blocks[i].qs;
        const float *xp = x + i * 256;
        float block_sum = 0.0f;
        int is = 0;
        float dl, ml;
        for (int chunk = 0; chunk < 256; chunk += 128) {
            int shift = 0;
            for (int j = 0; j < 4; ++j) {
                uint8_t sc = blocks[i].scales[is++];
                dl = d * (sc & 0xF); ml = dmin * (sc >> 4);
                for (int l = 0; l < 16; ++l) block_sum += (dl * (int8_t)((q[l] >> shift) & 3) - ml) * xp[l];
                sc = blocks[i].scales[is++];
                dl = d * (sc & 0xF); ml = dmin * (sc >> 4);
                for (int l = 0; l < 16; ++l) block_sum += (dl * (int8_t)((q[l+16] >> shift) & 3) - ml) * xp[l + 16];
                shift += 2;
                xp += 32;
            }
            q += 32;
        }
        sumf += block_sum;
    }
    return sumf;
}

/* ---- Generic dispatch ---- */

/* Row-aware vec_dot: see quant.h. Only row 0 of a block group is reachable
 * through plain vec_dot(), so interleaved types are dequantized row-wise. */
float vec_dot_row(const void *base, const float *x, int n, gguf_type_t type, int row) {
    const int rpb = gguf_type_rows_per_block(type);
    /* Non-interleaved types: row `row` starts at base + row * row_size. The old
     * `if (rpb <= 1) return vec_dot(base, x, n, type);` dropped `row` entirely and
     * dotted against ROW 0 for every row. That silently returned the same value
     * for all heads in the SSM alpha/beta path on IQ6_K (measured: six different
     * heads all gave -0.609824), i.e. every token got head 0's alpha and beta. */
    if (rpb <= 1) {
        const char *r = (const char *)base + (size_t)row * gguf_type_row_size(type, n);
        return vec_dot(r, x, n, type);
    }
    const int rin = row % rpb;
    const void *blk = gguf_type_row_ptr(base, type, gguf_type_row_size(type, n), row);
    switch (type) {
    case GGUF_TYPE_IQ3_XXS_R4: {
        float *tmp = (float *)malloc((size_t)n * sizeof(float));
        if (!tmp) return 0.0f;
        dequantize_row_iq3_xxs_r4_single((const block_iq3_xxs_r4 *)blk, tmp, n, rin);
        float r = vec_dot_f32_f32(tmp, x, n);
        free(tmp);
        return r;
    }
    case GGUF_TYPE_IQ4_XS_R8: {
        float *tmp = (float *)malloc((size_t)n * sizeof(float));
        if (!tmp) return 0.0f;
        dequantize_row_iq4_xs_r8_single((const block_iq4_xs_r8 *)blk, tmp, n, rin);
        float r = vec_dot_f32_f32(tmp, x, n);
        free(tmp);
        return r;
    }
    case GGUF_TYPE_Q5_K_R4: {
        float *tmp = (float *)malloc((size_t)n * sizeof(float));
        if (!tmp) return 0.0f;
        dequantize_row_q5_k_r4_single((const block_q5_k_r4 *)blk, tmp, n, rin);
        float r = vec_dot_f32_f32(tmp, x, n);
        free(tmp);
        return r;
    }
    case GGUF_TYPE_IQ4_NL_R4: {
        float *tmp = (float *)malloc((size_t)n * sizeof(float));
        if (!tmp) return 0.0f;
        dequantize_row_iq4_nl_r4_single((const block_iq4_nl_r4 *)blk, tmp, n, rin);
        float r = vec_dot_f32_f32(tmp, x, n);
        free(tmp);
        return r;
    }
    case GGUF_TYPE_Q8_0_R8: {
        float *tmp = (float *)malloc((size_t)n * sizeof(float));
        if (!tmp) return 0.0f;
        dequantize_row_q8_0_r8_single(blk, tmp, n, rin);
        float r = vec_dot_f32_f32(tmp, x, n);
        free(tmp);
        return r;
    }
    default:
        /* Only IQ4_NL_R4 has a single-row dequantizer wired up so far. For the
         * other interleaved types the previous "dequantize the group base and
         * use the plain path" behaviour returns ROW 0 for every row, which is
         * exactly BUG A relocated -- silently the wrong answer. Refuse instead:
         * a loud abort at the call site beats a plausible wrong number. Wire up
         * a per-row dequantizer here when one of these types is actually used. */
        fprintf(stderr,
                "FATAL: vec_dot_row(): row %d of interleaved type %d is not supported.\n"
                "       Hook a single-row dequantizer into quant.c:vec_dot_row(), or\n"
                "       use the type's 4/8-row GEMV (ti->fn_gemv) instead.\n",
                row, (int)type);
        abort();
    }
}

float vec_dot(const void *src, const float *x, int n, gguf_type_t type) {
    /* Row-interleaved types hold 4 or 8 logical rows per block, but this
     * function can only ever return ROW 0 of the block it is handed. Any caller
     * that walks rows by a single row stride therefore gets the correct answer
     * only for rows that happen to be 0 mod 4 (or 8), and a misaligned block
     * for the rest -- which is how a whole model ended up emitting NaN and then
     * all-zero logits (see notes/picolm/qwen3.6_iq4_nl_r4_garbage_*).
     *
     * The contract mismatch is undetectable here, so refuse: use vec_dot_row()
     * when you know which row you want, or the type's fn_gemv (which returns
     * all rpb rows at once). Same policy as sgemm_iq4_nl_r4.c, which aborts if
     * its AVX2 symbol is called from a build without AVX2. */
    if (gguf_type_rows_per_block(type) > 1) {
        fprintf(stderr,
                "FATAL: vec_dot() called for row-interleaved type %d.\n"
                "       It can only return ROW 0 of a block, which is wrong for %d of every\n"
                "       %d rows. Use vec_dot_row(base, x, n, type, row) if you know the row\n"
                "       index, or ti->fn_gemv(base, x, n, out, rpb) for all rows at once.\n",
                (int)type, gguf_type_rows_per_block(type) - 1,
                gguf_type_rows_per_block(type));
        abort();
    }
    switch (type) {
        case GGUF_TYPE_Q4_K: return vec_dot_q4_K_f32(src, x, n);
        case GGUF_TYPE_Q5_K: {
            /* Scalar fallback: dequantize to float, then dot.
             * Only nb*256 values are dequantized (complete blocks).
             * For non-block-aligned n, pass the aligned count. */
            const int nb5 = n / 256;
            const int n5 = nb5 * 256;
static PICOLM_TLS float q5_tmp[4096];
            if (n5 > 4096) {
                float *tmp = (float *)malloc((size_t)n5 * sizeof(float));
                float r;
                dequantize_row_q5_K(src, tmp, n);
                r = vec_dot_f32_f32(tmp, x, n5);
                free(tmp);
                return r;
            }
            dequantize_row_q5_K(src, q5_tmp, n);
            return vec_dot_f32_f32(q5_tmp, x, n5);
        }
        case GGUF_TYPE_Q6_K: return vec_dot_q6_K_f32(src, x, n);
        case GGUF_TYPE_Q6_0: return vec_dot_q6_0_f32(src, x, n);
        case GGUF_TYPE_F32:  return vec_dot_f32_f32(src, x, n);
        case GGUF_TYPE_Q8_0: return vec_dot_q8_0_f32(src, x, n);
        case GGUF_TYPE_Q4_0: return vec_dot_q4_0_f32(src, x, n);
        case GGUF_TYPE_IQ4_NL: return vec_dot_iq4_nl_f32(src, x, n);
        case GGUF_TYPE_MXFP4:  return vec_dot_mxfp4_f32(src, x, n);
        case GGUF_TYPE_IQ4_XS: return vec_dot_iq4_xs_f32(src, x, n);
        case GGUF_TYPE_Q4_1: return vec_dot_q4_1_f32(src, x, n);
        case GGUF_TYPE_Q5_0: return vec_dot_q5_0_f32(src, x, n);
        case GGUF_TYPE_Q5_1: return vec_dot_q5_1_f32(src, x, n);
        case GGUF_TYPE_Q1_0: return vec_dot_q1_0_f32(src, x, n);
        case GGUF_TYPE_Q2_0: return vec_dot_q2_0_f32(src, x, n);
        case GGUF_TYPE_Q2_K:  return vec_dot_q2_K_f32(src, x, n);
        case GGUF_TYPE_Q4_0_4_4: return vec_dot_q4_0_4_4_f32(src, x, n);
        case GGUF_TYPE_Q4_0_4_8: return vec_dot_q4_0_4_8_f32(src, x, n);
        case GGUF_TYPE_Q4_0_8_8: return vec_dot_q4_0_8_8_f32(src, x, n);
        case GGUF_TYPE_Q4I_0_8_8: {
            /* Q4I: dequantize row 0 of the group, then f32 dot.
             * For rows 1-7, the caller must use the 8-row group path. */
            float q4i_tmp[256];
            dequantize_row_q4i_0_8_8(src, q4i_tmp, n > 256 ? 256 : n);
            return vec_dot_f32_f32(q4i_tmp, x, n > 256 ? 256 : n);
        }
case GGUF_TYPE_Q4_0_R8: {
            /* Q4_0_R8: dequantize row 0 of the 8-row group, then f32 dot.
             * For rows 1-7, the caller must use the 8-row group path.
             * Use malloc since dequantize_row_q4_0_r8_single writes n floats. */
            float *q4r_tmp = malloc(n * sizeof(float));
            if (q4r_tmp) {
                dequantize_row_q4_0_r8_single(src, q4r_tmp, n, 0);
                float result = vec_dot_f32_f32(q4r_tmp, x, n);
                free(q4r_tmp);
                return result;
            }
            return 0.0f;
        }
        case GGUF_TYPE_Q8_K_R8: {
            /* Q8_K_R8: dequantize row 0 of the 8-row group, then f32 dot.
             * dequantize_row_q8_k_r8 writes 8*n floats (all 8 rows).
             * We only need row 0, which starts at offset 0 in dst.
             * Use malloc since n can be large. */
            float *q8r_tmp = malloc(n * sizeof(float));
            if (q8r_tmp) {
                const block_q8_k_r8 *b = (const block_q8_k_r8 *)src;
                int nb = n / QK_K;
                for (int ibl = 0; ibl < nb; ibl++) {
                    float d = fp16_to_fp32(b[ibl].d[0]);
                    for (int ib = 0; ib < QK_K / 4; ib++) {
                        for (int j = 0; j < 4; j++) {
                            q8r_tmp[ibl * QK_K + 4 * ib + j] = b[ibl].qs[32 * ib + 0 + j] * d;
                        }
                    }
                }
                float result = vec_dot_f32_f32(q8r_tmp, x, n);
                free(q8r_tmp);
                return result;
            }
            /* malloc failed */
            return 0.0f;
        }
        case GGUF_TYPE_IQ2_K_R4: {
            /* IQ2_K_R4: 4-row interleaved. This vec_dot path is for single-row
             * decode (matmul). The weight pointer is already at the right block
             * (the caller uses i/4 * row_bytes). We dequantize row (i%4).
             * But vec_dot() doesn't know i%4. The matmul() caller handles this
             * by using the batch4 path below. For fallback, dequantize row 0. */
            float iq2_tmp[1024];
            dequantize_row_iq2_k_r4_single((const block_iq2_k_r4 *)src, iq2_tmp, n, 0);
            return vec_dot_f32_f32(iq2_tmp, x, n);
        }
        case GGUF_TYPE_IQ3_K_R4: {
            /* IQ3_K_R4: 4-row interleaved. Same convention as IQ2_K_R4.
             * Fallback: dequantize row 0, then f32 dot. */
            float iq3_tmp[1024];
            dequantize_row_iq3_k_r4_single((const block_iq3_k_r4 *)src, iq3_tmp, n, 0);
            return vec_dot_f32_f32(iq3_tmp, x, n);
        }
        case GGUF_TYPE_IQ4_K: {
            /* IQ4_K plain: fallback dequantize, then f32 dot. */
            float *iq4_tmp = (float *)malloc((size_t)n * sizeof(float));
            dequantize_row_iq4_k(src, iq4_tmp, n);
            float result = vec_dot_f32_f32(iq4_tmp, x, n);
            free(iq4_tmp);
            return result;
        }
        case GGUF_TYPE_IQ6_K: {
            /* IQ6_K plain: fallback dequantize per block on the stack, then f32 dot. */
            float iq6_tmp[QK_K];
            float r = 0.0f;
            for (int off = 0; off + QK_K <= n; off += QK_K) {
                dequantize_row_iq6_k((const char *)src + (size_t)(off / QK_K) * sizeof(block_iq6_k),
                                     iq6_tmp, QK_K);
                r += vec_dot_f32_f32(iq6_tmp, x + off, QK_K);
            }
            return r;
        }
        case GGUF_TYPE_IQ5_K: {
            /* IQ5_K plain: fallback dequantize per block on the stack, then f32 dot. */
            float iq5_tmp[QK_K];
            float r = 0.0f;
            for (int off = 0; off + QK_K <= n; off += QK_K) {
                dequantize_row_iq5_k((const char *)src + (size_t)(off / QK_K) * sizeof(block_iq5_k),
                                    iq5_tmp, QK_K);
                r += vec_dot_f32_f32(iq5_tmp, x + off, QK_K);
            }
            return r;
        }
        case GGUF_TYPE_IQ4_K_R4: {
            /* IQ4_K_R4: 4-row interleaved. Fallback: dequantize row 0, then f32 dot. */
            float *iq4_tmp = (float *)malloc((size_t)n * sizeof(float));
            dequantize_row_iq4_k_r4_single((const block_iq4_k_r4 *)src, iq4_tmp, n, 0);
            float result = vec_dot_f32_f32(iq4_tmp, x, n);
            free(iq4_tmp);
            return result;
        }
        case GGUF_TYPE_IQ5_K_R4: {
            /* IQ5_K_R4: 4-row interleaved. Fallback: dequantize row 0, then f32 dot. */
            float *iq5_tmp = (float *)malloc((size_t)n * sizeof(float));
            dequantize_row_iq5_k_r4_single((const block_iq5_k_r4 *)src, iq5_tmp, n, 0);
            float result = vec_dot_f32_f32(iq5_tmp, x, n);
            free(iq5_tmp);
            return result;
        }
        case GGUF_TYPE_Q4_K_R4: {
            /* Q4_K_R4: 4-row interleaved. Fallback: dequantize row 0, then f32 dot. */
            float q4k_tmp[1024];
            dequantize_row_q4_k_r4_single((const block_q4_k_r4 *)src, q4k_tmp, n, 0);
            return vec_dot_f32_f32(q4k_tmp, x, n);
        }
        case GGUF_TYPE_Q2_K_R4: {
            /* Q2_K_R4: 4-row interleaved, same convention as Q4_K_R4.
             * n is the full row length (up to many thousands), so use the
             * stack buffer only when it fits and malloc otherwise. */
            float q2k_stack[1024];
            float *q2k_tmp = (n <= 1024) ? q2k_stack
                                         : (float *)malloc((size_t)n * sizeof(float));
            if (!q2k_tmp) return 0.0f;
            dequantize_row_q2_k_r4_single((const block_q2_k_r4 *)src, q2k_tmp, n, 0);
            float r2 = vec_dot_f32_f32(q2k_tmp, x, n);
            if (q2k_tmp != q2k_stack) free(q2k_tmp);
            return r2;
        }
        case GGUF_TYPE_IQ3_XXS: {
            float tmp[QK_K];
            const int nb = n / QK_K;
            float sumf = 0.0f;
            for (int ib = 0; ib < nb; ++ib) {
                dequantize_row_iq3_xxs((const uint8_t *)src + (size_t)ib * sizeof(block_iq3_xxs), tmp, QK_K);
                sumf += vec_dot_f32_f32(tmp, x + (size_t)ib * QK_K, QK_K);
            }
            return sumf;
        }
        case GGUF_TYPE_Q6_K_R4: {
            /* Q6_K_R4: dequantize row 0 of the 4-row group, then f32 dot.
             * For rows 1-3, the caller must use the 4-row group path
             * (vec_dot_q6_K_R4_q8_K / sgemm_q6_k_r4_q8_k) -- this generic
             * entry only exists as a safe fallback for row 0 / F32
             * activations, same convention as Q4_0_R8 and Q8_K_R8 above.
             * dequantize_row_q6_K_R4 writes all 4 interleaved rows
             * (4*n floats, row k at buf+k*n); only row 0 (buf[0..n-1])
             * is used here. */
            float q6r_tmp[1024];
            float *buf = ((size_t)4 * n <= 1024) ? q6r_tmp : (float *)malloc((size_t)4 * n * sizeof(float));
            dequantize_row_q6_K_R4(src, buf, n);
            float r = vec_dot_f32_f32(buf, x, n);
            if (buf != q6r_tmp) free(buf);
            return r;
        }
        case GGUF_TYPE_F16:  return vec_dot_f16_f32(src, x, n);
        case GGUF_TYPE_BF16: return vec_dot_bf16_f32(src, x, n);
        default: {
            /* Fallback: dequantize to temp buffer, then dot.
             * For block-based quants (K types, Q4_0, etc.), the dequantize
             * function only processes nb = n/bs complete blocks. Pass the
             * aligned count to vec_dot_f32_f32 to avoid reading garbage. */
            const int bs = gguf_type_block_size(type);
            const int n_aligned = (bs > 1) ? ((n / bs) * bs) : n;
            float tmp[8192];
            float *buf = (n <= 8192) ? tmp : (float *)malloc((size_t)n * sizeof(float));
            dequantize_row(src, buf, n, type);

            float sum = vec_dot_f32_f32(buf, x, n_aligned);
            if (buf != tmp) free(buf);
            return sum;
        }
    }
}

/* ---- repack_q4_0_to_q4_0x8: Standard Q4_0 -> Q4_0_8x8 interleaved (for AVX2) ----
 * Ported from ggml's make_block_q4_0x8() (ggml/src/ggml-cpu/repack.cpp), verified
 * against the real algorithm rather than reconstructed from memory: for chunk
 * index i in 0..15, src_id = i%8 selects which of the 8 source rows, src_offset
 * = (i/8)*8 selects the first or second half of that row's 16-byte qs, and the
 * resulting 8 bytes are copied to out.qs[i*8 .. i*8+8), XOR'd with 0x88.
 *
 * XOR 0x88 flips bit 3 of each nibble (v -> v^8), which combined with the
 * signextendlut used by the dot-product kernel (LUT[v] = v for v<8, v-16 for
 * v>=8) reproduces Q4_0's (nibble-8) dequant exactly: LUT[v^8] = v-8 for all
 * v in 0..15. Confirmed algebraically before use, not just copied.
 *
 * Precondition: nrows % 8 == 0, ncols % 32 == 0.
 * ================================================================ */
void repack_q4_0_to_q4_0x8(const void *src, void *dst, int nrows, int ncols) {
    const block_q4_0 *s = (const block_q4_0 *)src;
    block_q4_0x8 *d = (block_q4_0x8 *)dst;
    int nb = ncols / 32;  /* blocks per row */
    const uint64_t xor_mask = 0x8888888888888888ULL;

    for (int row8 = 0; row8 < nrows; row8 += 8) {
        for (int b = 0; b < nb; b++) {
            const block_q4_0 *in = s + row8 * nb + b; /* in[r] = row (row8+r)'s block b, stride nb */
            for (int r = 0; r < 8; r++) {
                d->d[r] = in[r * nb].d;
            }
            for (int i = 0; i < 16; i++) {
                int src_id = i % 8;
                int src_offset = (i / 8) * 8;
                uint64_t elems;
                memcpy(&elems, &in[src_id * nb].qs[src_offset], sizeof(uint64_t));
                elems ^= xor_mask;
                memcpy(&d->qs[i * 8], &elems, sizeof(uint64_t));
            }
            d++;
        }
    }
}

/* ---- repack_q4_0_to_q4_0x4: Standard Q4_0 -> Q4_0_4x4 interleaved ----
 * Same as 8x8 but with 4 rows and blocklen=4.
 * ================================================================ */
void repack_q4_0_to_q4_0x4(const void *src, void *dst, int nrows, int ncols) {
    const block_q4_0 *s = (const block_q4_0 *)src;
    block_q4_0x4 *d = (block_q4_0x4 *)dst;
    int nb = ncols / 32;

    for (int row4 = 0; row4 < nrows; row4 += 4) {
        for (int b = 0; b < nb; b++) {
            for (int r = 0; r < 4; r++) {
                d->d[r] = s[b + (row4 + r) * nb].d;
            }
            for (int k = 0; k < 4; k++) {
                for (int r = 0; r < 4; r++) {
                    const uint8_t *src_qs = ((const block_q4_0 *)(s + b + (row4 + r) * nb))->qs;
                    for (int j = 0; j < 4; j++) {
                        d->qs[k * 16 + r * 4 + j] = src_qs[k * 4 + j] ^ 0x88;
                    }
                }
            }
            d++;
        }
    }
}

/* ---- vec_dot_q4_0x8_q8_0_avx2: Q4_0_8x8 interleaved x Q8_0 (AVX2) ----
 * Processes 8 output rows simultaneously using 256-bit AVX2 registers.
 * Adapted from llama.cpp's gemv_q4_b32_8x8_q8_0_lut_avx.
 *
 * Uses a lookup table to convert 4-bit nibbles to signed 8-bit values via
 * _mm256_shuffle_epi8 (PSHUFB), avoiding manual bit manipulation.
 *
 * Precondition: nrows % 8 == 0. Remaining rows handled by scalar fallback.
 * ================================================================ */
void vec_dot_q4_0x8_q8_0_avx2(const void *vx, const void *wy, int n, float *out, int nrows) {
#ifdef PICOLM_AVX2
    const block_q4_0x8 *b_ptr_start = (const block_q4_0x8 *)vx;
    const block_q8_0 *a_ptr = (const block_q8_0 *)wy;
    int nb = n / 32;

    /* Lookup table: maps 4-bit nibble to signed byte [-8..7] */
    __m256i signextendlut = _mm256_castsi128_si256(
        _mm_set_epi8(-1, -2, -3, -4, -5, -6, -7, -8, 7, 6, 5, 4, 3, 2, 1, 0));
    signextendlut = _mm256_permute2f128_si256(signextendlut, signextendlut, 0);

    /* Final permute to reorder output lanes to correct row order */
    __m256i finalpermutemask = _mm256_set_epi32(7, 5, 3, 1, 6, 4, 2, 0);
    const __m256i m4b = _mm256_set1_epi8(0x0F);

    /* Rearrange mask for loading 8 FP16 deltas in the correct order */
    const __m128i changemask = _mm_set_epi8(15, 14, 7, 6, 13, 12, 5, 4,
                                             11, 10, 3, 2, 9, 8, 1, 0);

    /* Process groups of 8 output rows */
    for (int y = 0; y < nrows / 8; y++) {
        const block_q4_0x8 *b_ptr = b_ptr_start + y * nb;

        /* Accumulate all 8 rows simultaneously into one __m256 */
        __m256 acc = _mm256_setzero_ps();

        for (int b = 0; b < nb; b++) {
            /* Load 4x256-bit chunks of interleaved qs (8 rows x 32 nibbles) */
            const __m256i rhs0_0 = _mm256_loadu_si256((const __m256i *)b_ptr[b].qs);
            const __m256i rhs1_0 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs + 32));
            const __m256i rhs0_1 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs + 64));
            const __m256i rhs1_1 = _mm256_loadu_si256((const __m256i *)(b_ptr[b].qs + 96));

            /* Low nibbles via LUT (4-bit -> signed 8-bit) */
            const __m256i r00 = _mm256_shuffle_epi8(signextendlut, _mm256_and_si256(rhs0_0, m4b));
            const __m256i r10 = _mm256_shuffle_epi8(signextendlut, _mm256_and_si256(rhs1_0, m4b));
            const __m256i r01 = _mm256_shuffle_epi8(signextendlut, _mm256_and_si256(rhs0_1, m4b));
            const __m256i r11 = _mm256_shuffle_epi8(signextendlut, _mm256_and_si256(rhs1_1, m4b));

            /* High nibbles via right-shift + LUT */
            const __m256i r02 = _mm256_shuffle_epi8(signextendlut,
                _mm256_and_si256(_mm256_srli_epi16(rhs0_0, 4), m4b));
            const __m256i r12 = _mm256_shuffle_epi8(signextendlut,
                _mm256_and_si256(_mm256_srli_epi16(rhs1_0, 4), m4b));
            const __m256i r03 = _mm256_shuffle_epi8(signextendlut,
                _mm256_and_si256(_mm256_srli_epi16(rhs0_1, 4), m4b));
            const __m256i r13 = _mm256_shuffle_epi8(signextendlut,
                _mm256_and_si256(_mm256_srli_epi16(rhs1_1, 4), m4b));

            /* Load 8 column scales (FP16 -> FP32), rearranged for AVX2 lanes */
            __m256 col_scales = _mm256_cvtph_ps(
                _mm_shuffle_epi8(_mm_loadu_si128((const __m128i *)b_ptr[b].d), changemask));

            /* Load Q8_0 input: duplicate to fill 256-bit (a0=a[0..15], a1=a[16..31]) */
            __m256i a0 = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)a_ptr[b].qs));
            __m256i a1 = _mm256_castsi128_si256(_mm_loadu_si128((const __m128i *)(a_ptr[b].qs + 16)));
            a0 = _mm256_permute2f128_si256(a0, a0, 0);
            a1 = _mm256_permute2f128_si256(a1, a1, 0);

            /* Row scale (Q8_0 delta) */
            __m256 row_scale = _mm256_set1_ps(fp16_to_fp32_lookup(a_ptr[b].d));

            /* Combine column and row scales */
            __m256 sd = _mm256_mul_ps(col_scales, row_scale);

            /* Int32 accumulator for 8 rows */
            __m256i iacc = _mm256_setzero_si256();

            /* Signed x signed int8 dot-product-and-widen, matching ggml's
             * mul_sum_i8_pairs_acc_int32x8: maddubs needs an unsigned first
             * operand, so take abs(weight-nibble) and copy weight's sign
             * onto the activation byte first, then reduce 16-bit pairs to
             * int32 via madd_epi16 with a vector of ones. (The previous
             * version of this kernel skipped the abs/sign step entirely --
             * passing signed nibbles straight into maddubs, which requires
             * an unsigned first operand -- and then tried to recover
             * correct int32 sums via an ad hoc hi/lo 16-bit shift-and-add
             * that doesn't correspond to any real reduction of maddubs'
             * actual output width. That's what produced all-zero results.) */
            #define Q4_0X8_MULSUM(bvec, avec) \
                _mm256_add_epi32(iacc, _mm256_madd_epi16(_mm256_set1_epi16(1), \
                    _mm256_maddubs_epi16(_mm256_sign_epi8(bvec, bvec), _mm256_sign_epi8(avec, bvec))))

            /* Low nibbles: interleave 8 rows' nibbles with a0[0..7] and a0[8..15] */
            {
                __m256i bl = _mm256_blend_epi32(r00, _mm256_shuffle_epi32(r10, 177), 170);
                __m256i bh = _mm256_blend_epi32(_mm256_shuffle_epi32(r00, 177), r10, 170);
                iacc = Q4_0X8_MULSUM(bl, _mm256_shuffle_epi32(a0, 0));
                iacc = Q4_0X8_MULSUM(bh, _mm256_shuffle_epi32(a0, 85));

                bl = _mm256_blend_epi32(r01, _mm256_shuffle_epi32(r11, 177), 170);
                bh = _mm256_blend_epi32(_mm256_shuffle_epi32(r01, 177), r11, 170);
                iacc = Q4_0X8_MULSUM(bl, _mm256_shuffle_epi32(a0, 170));
                iacc = Q4_0X8_MULSUM(bh, _mm256_shuffle_epi32(a0, 255));
            }
            /* High nibbles: interleave 8 rows' nibbles with a1[0..7] and a1[8..15] */
            {
                __m256i bl = _mm256_blend_epi32(r02, _mm256_shuffle_epi32(r12, 177), 170);
                __m256i bh = _mm256_blend_epi32(_mm256_shuffle_epi32(r02, 177), r12, 170);
                iacc = Q4_0X8_MULSUM(bl, _mm256_shuffle_epi32(a1, 0));
                iacc = Q4_0X8_MULSUM(bh, _mm256_shuffle_epi32(a1, 85));

                bl = _mm256_blend_epi32(r03, _mm256_shuffle_epi32(r13, 177), 170);
                bh = _mm256_blend_epi32(_mm256_shuffle_epi32(r03, 177), r13, 170);
                iacc = Q4_0X8_MULSUM(bl, _mm256_shuffle_epi32(a1, 170));
                iacc = Q4_0X8_MULSUM(bh, _mm256_shuffle_epi32(a1, 255));
            }
            #undef Q4_0X8_MULSUM

            /* Scale and accumulate */
            acc = _mm256_fmadd_ps(_mm256_cvtepi32_ps(iacc), sd, acc);
        }

        /* Permute to correct order and store */
        __m256 result = _mm256_permutevar8x32_ps(acc, finalpermutemask);
        _mm256_storeu_ps(out + y * 8, result);
    }

    /* Scalar fallback for remaining rows (nrows % 8 != 0) */
    {
        int aligned = (nrows / 8) * 8;
        for (int row = aligned; row < nrows; row++) {
            int group = row / 8;
            int r = row % 8;
            float sumf = 0.0f;
            for (int b = 0; b < nb; b++) {
                const block_q4_0x8 *bp = &((const block_q4_0x8 *)vx)[b + group * nb];
                float dd = fp16_to_fp32_lookup(bp->d[r]) * fp16_to_fp32_lookup(a_ptr[b].d);
                int sumi = 0;
                /* Row r's original 16-byte qs is split across this block's
                 * qs[r*8 .. r*8+8) (original bytes 0-7) and
                 * qs[64+r*8 .. 64+r*8+8) (original bytes 8-15) -- see
                 * repack_q4_0_to_q4_0x8. Standard Q4_0 packing: byte j's low
                 * nibble is value[j], high nibble is value[j+16]. So the
                 * first half's low/high nibbles are value[0..7]/value[16..23],
                 * and the second half's are value[8..15]/value[24..31] --
                 * NOT value[i]/value[i+8] as a naive reading might suggest. */
                for (int i = 0; i < 8; i++) {
                    uint8_t byte = bp->qs[r * 8 + i];
                    int v0 = (int8_t)(byte << 4) >> 4; /* low nibble, sign-extended: value[i] */
                    int v1 = (int8_t)(byte & 0xF0) >> 4; /* high nibble, sign-extended: value[i+16] */
                    sumi += v0 * a_ptr[b].qs[i] + v1 * a_ptr[b].qs[i + 16];
                }
                for (int i = 0; i < 8; i++) {
                    uint8_t byte = bp->qs[64 + r * 8 + i];
                    int v0 = (int8_t)(byte << 4) >> 4; /* value[8+i] */
                    int v1 = (int8_t)(byte & 0xF0) >> 4; /* value[24+i] */
                    sumi += v0 * a_ptr[b].qs[8 + i] + v1 * a_ptr[b].qs[24 + i];
                }
                sumf += (float)sumi * dd;
            }
            out[row] = sumf;
        }
    }
#else
    /* Non-AVX2: scalar fallback processing all rows from Q4_0x8 data.
     * See the AVX2 branch's remainder-tail comment for the nibble/activation
     * index pairing derivation (row's first-half byte -> value[i]/value[i+16],
     * second-half byte -> value[8+i]/value[24+i]). */
    {
        const block_q4_0x8 *b_ptr = (const block_q4_0x8 *)vx;
        const block_q8_0 *a_ptr = (const block_q8_0 *)wy;
        int nb = n / 32;
        if (getenv("PICOLM_Q4088_DBG")) {
            fprintf(stderr, "[Q4088] nb=%d nrows=%d d[0]=%04x a[0].d=%04x qs[0..3]=%02x %02x %02x %02x\n",
                    nb, nrows, b_ptr[0].d[0], a_ptr[0].d,
                    (unsigned)b_ptr[0].qs[0], (unsigned)b_ptr[0].qs[1],
                    (unsigned)b_ptr[0].qs[2], (unsigned)b_ptr[0].qs[3]);
        }
        for (int row = 0; row < nrows; row++) {
            int group = row / 8;
            int r = row % 8;
            float sumf = 0.0f;
            for (int b = 0; b < nb; b++) {
                float dd = fp16_to_fp32_lookup(b_ptr[group * nb + b].d[r]) *
                            fp16_to_fp32_lookup(a_ptr[b].d);
                int sumi = 0;
                for (int i = 0; i < 8; i++) {
                    uint8_t byte = b_ptr[group * nb + b].qs[r * 8 + i];
                    int v0 = (int8_t)(byte << 4) >> 4;   /* value[i] */
                    int v1 = (int8_t)(byte & 0xF0) >> 4; /* value[i+16] */
                    sumi += v0 * a_ptr[b].qs[i] + v1 * a_ptr[b].qs[i + 16];
                }
                for (int i = 0; i < 8; i++) {
                    uint8_t byte = b_ptr[group * nb + b].qs[64 + r * 8 + i];
                    int v0 = (int8_t)(byte << 4) >> 4;   /* value[8+i] */
                    int v1 = (int8_t)(byte & 0xF0) >> 4; /* value[24+i] */
                    sumi += v0 * a_ptr[b].qs[8 + i] + v1 * a_ptr[b].qs[24 + i];
                }
                sumf += (float)sumi * dd;
            }
            out[row] = sumf;
        }
        }
#endif
}

/* ---- vec_dot_q4i_0x8_q8_0: Q4I_0_8_8 pre-dequantized int8 x Q8_0 ----
 * Processes 8 output rows from one interleaved group.
 * Q4I layout per block (272 bytes):
 *   d[8]      - 8 FP16 scales (one per row)
 *   qs[256]   - pre-dequantized int8 values:
 *     even rows {0,1,4,5}: qs[k*32 + ri*8 + v] = row ri's value at index k*8+v
 *     odd rows  {2,3,6,7}: qs[128 + k*32 + ri*8 + v] = same
 *
 * Precondition: nrows == 8 (full group). Caller handles tails.
 */
void vec_dot_q4i_0x8_q8_0(const void *vx, const void *wy, int n, float *out, int nrows) {
#if defined(__AVX512VNNI__) && defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512F__)
    /* AVX-512 VNNI path: 256-bit dpbusd per chunk (4 rows x 8 values).
     * Sign trick: dpbusd needs unsigned first operand. Use |act| * sign(wgt,act) = act*wgt.
     * Per chunk: broadcast 8-byte activation chunk to 32 bytes, dpbusd with 32-byte weight chunk.
     * Accumulate int32 across all 4 chunks, then extract + scale per block (d_act varies). */
    const block_q4i_0x8 *bp = (const block_q4i_0x8 *)vx;
    const block_q8_0 *ap = (const block_q8_0 *)wy;
    int nb = n / 32;

    float row_acc[8] = {0,0,0,0,0,0,0,0};
    static const int even_rows[4] = {0, 1, 4, 5};
    static const int odd_rows[4] = {2, 3, 6, 7};

    /* 2-way block unrolling: independent accumulator pairs break the
     * dpbusd dependency chain (4-deep per block -> 2 parallel chains). */
    int nb2 = nb & ~1;  /* even count for unrolled loop */
    int b = 0;
    for (; b < nb2; b += 2) {
        /* Two independent block chains (b, b+1) double dpbusd ILP */
        const block_q4i_0x8 *blk0 = bp + b;
        const block_q4i_0x8 *blk1 = bp + b + 1;
        const block_q8_0 *ablk0 = ap + b;
        const block_q8_0 *ablk1 = ap + b + 1;

        /* Pre-broadcast activation chunks for both blocks */
        __m256i act_bc0[4], act_abs0[4];
        __m256i act_bc1[4], act_abs1[4];
        for (int k = 0; k < 4; k++) {
            int64_t a0 = *(const int64_t *)(ablk0->qs + k * 8);
            int64_t a1 = *(const int64_t *)(ablk1->qs + k * 8);
            act_bc0[k] = _mm256_set1_epi64x(a0);
            act_bc1[k] = _mm256_set1_epi64x(a1);
            act_abs0[k] = _mm256_sign_epi8(act_bc0[k], act_bc0[k]);  /* |act| */
            act_abs1[k] = _mm256_sign_epi8(act_bc1[k], act_bc1[k]);
        }

        /* Chain 0: even group, block b */
        __m256i acc_ev0 = _mm256_setzero_si256();
        __m256i acc_od0 = _mm256_setzero_si256();
        /* Chain 1: even group, block b+1 */
        __m256i acc_ev1 = _mm256_setzero_si256();
        __m256i acc_od1 = _mm256_setzero_si256();
        for (int k = 0; k < 4; k++) {
            __m256i wgt0 = _mm256_loadu_si256((const __m256i *)(blk0->qs + k * 32));
            __m256i wgt0_s = _mm256_sign_epi8(wgt0, act_bc0[k]);
            acc_ev0 = _mm256_dpbusd_epi32(acc_ev0, act_abs0[k], wgt0_s);
            __m256i wgt1 = _mm256_loadu_si256((const __m256i *)(blk1->qs + k * 32));
            __m256i wgt1_s = _mm256_sign_epi8(wgt1, act_bc1[k]);
            acc_ev1 = _mm256_dpbusd_epi32(acc_ev1, act_abs1[k], wgt1_s);
            /* Odd group (offset 128) */
            __m256i wgt0o = _mm256_loadu_si256((const __m256i *)(blk0->qs + 128 + k * 32));
            __m256i wgt0o_s = _mm256_sign_epi8(wgt0o, act_bc0[k]);
            acc_od0 = _mm256_dpbusd_epi32(acc_od0, act_abs0[k], wgt0o_s);
            __m256i wgt1o = _mm256_loadu_si256((const __m256i *)(blk1->qs + 128 + k * 32));
            __m256i wgt1o_s = _mm256_sign_epi8(wgt1o, act_bc1[k]);
            acc_od1 = _mm256_dpbusd_epi32(acc_od1, act_abs1[k], wgt1o_s);
        }

        /* Extract and accumulate per-block deltas (F16C batch conversion) */
        int32_t ev0[8], od0[8], ev1[8], od1[8];
        _mm256_storeu_si256((__m256i *)ev0, acc_ev0);
        _mm256_storeu_si256((__m256i *)od0, acc_od0);
        _mm256_storeu_si256((__m256i *)ev1, acc_ev1);
        _mm256_storeu_si256((__m256i *)od1, acc_od1);

        __m128 dlo0 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk0->d));
        __m128 dhi0 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(blk0->d + 4)));
        __m128 dlo1 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk1->d));
        __m128 dhi1 = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(blk1->d + 4)));
        float dv0[8], dv1[8];
        _mm_storeu_ps(dv0, dlo0);
        _mm_storeu_ps(dv0 + 4, dhi0);
        _mm_storeu_ps(dv1, dlo1);
        _mm_storeu_ps(dv1 + 4, dhi1);
        float d_act0 = fp16_to_fp32_table[ablk0->d];
        float d_act1 = fp16_to_fp32_table[ablk1->d];

        for (int ri = 0; ri < 4; ri++) {
            int er = even_rows[ri], orr = odd_rows[ri];
            row_acc[er] += dv0[er] * d_act0 * (float)(ev0[2*ri] + ev0[2*ri+1]);
            row_acc[orr] += dv0[orr] * d_act0 * (float)(od0[2*ri] + od0[2*ri+1]);
            row_acc[er] += dv1[er] * d_act1 * (float)(ev1[2*ri] + ev1[2*ri+1]);
            row_acc[orr] += dv1[orr] * d_act1 * (float)(od1[2*ri] + od1[2*ri+1]);
        }
    }
    /* Tail: odd block count */
    for (; b < nb; b++) {
        const block_q4i_0x8 *blk = bp + b;
        const block_q8_0 *ablk = ap + b;
        __m256i act_bc[4], act_abs[4];
        for (int k = 0; k < 4; k++) {
            int64_t a = *(const int64_t *)(ablk->qs + k * 8);
            act_bc[k] = _mm256_set1_epi64x(a);
            act_abs[k] = _mm256_sign_epi8(act_bc[k], act_bc[k]);
        }
        __m256i acc_ev = _mm256_setzero_si256();
        __m256i acc_od = _mm256_setzero_si256();
        for (int k = 0; k < 4; k++) {
            __m256i wgt = _mm256_loadu_si256((const __m256i *)(blk->qs + k * 32));
            acc_ev = _mm256_dpbusd_epi32(acc_ev, act_abs[k], _mm256_sign_epi8(wgt, act_bc[k]));
            __m256i wgt_o = _mm256_loadu_si256((const __m256i *)(blk->qs + 128 + k * 32));
            acc_od = _mm256_dpbusd_epi32(acc_od, act_abs[k], _mm256_sign_epi8(wgt_o, act_bc[k]));
        }
        int32_t ev[8], od[8];
        _mm256_storeu_si256((__m256i *)ev, acc_ev);
        _mm256_storeu_si256((__m256i *)od, acc_od);
        __m128 dlo = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)blk->d));
        __m128 dhi = _mm_cvtph_ps(_mm_loadl_epi64((const __m128i *)(blk->d + 4)));
        float dvals[8];
        _mm_storeu_ps(dvals, dlo);
        _mm_storeu_ps(dvals + 4, dhi);
        float d_act = fp16_to_fp32_table[ablk->d];
        for (int ri = 0; ri < 4; ri++) {
            row_acc[even_rows[ri]] += dvals[even_rows[ri]] * d_act * (float)(ev[2*ri] + ev[2*ri+1]);
            row_acc[odd_rows[ri]]  += dvals[odd_rows[ri]] * d_act * (float)(od[2*ri] + od[2*ri+1]);
        }
    }

    for (int row = 0; row < 8 && row < nrows; row++)
        out[row] = row_acc[row];
    return;

#elif defined(__AVX512BW__) && defined(__AVX512DQ__) && defined(__AVX512F__)
    /* AVX-512 without VNNI: same layout, use maddubs + madd */
    const block_q4i_0x8 *bp = (const block_q4i_0x8 *)vx;
    const block_q8_0 *ap = (const block_q8_0 *)wy;
    int nb = n / 32;

    float row_acc[8] = {0,0,0,0,0,0,0,0};
    static const int even_rows[4] = {0, 1, 4, 5};
    static const int odd_rows[4] = {2, 3, 6, 7};
    const __m256i ones = _mm256_set1_epi16(1);

    for (int b = 0; b < nb; b++) {
        const block_q4i_0x8 *blk = bp + b;
        const block_q8_0 *ablk = ap + b;

        __m256i act_bc[4];
        __m256i act_abs[4];
        for (int k = 0; k < 4; k++) {
            int64_t a = *(const int64_t *)(ablk->qs + k * 8);
            act_bc[k] = _mm256_set1_epi64x(a);
            act_abs[k] = _mm256_sign_epi8(act_bc[k], act_bc[k]);
        }

        __m256i acc_ev = _mm256_setzero_si256();
        __m256i acc_od = _mm256_setzero_si256();
        for (int k = 0; k < 4; k++) {
            __m256i wgt_ev = _mm256_loadu_si256((const __m256i *)(blk->qs + k * 32));
            __m256i wgt_od = _mm256_loadu_si256((const __m256i *)(blk->qs + 128 + k * 32));
            __m256i wgt_ev_s = _mm256_sign_epi8(wgt_ev, act_bc[k]);
            __m256i wgt_od_s = _mm256_sign_epi8(wgt_od, act_bc[k]);
            __m256i dot_ev = _mm256_maddubs_epi16(act_abs[k], wgt_ev_s);
            __m256i dot_od = _mm256_maddubs_epi16(act_abs[k], wgt_od_s);
            acc_ev = _mm256_add_epi32(acc_ev, _mm256_madd_epi16(ones, dot_ev));
            acc_od = _mm256_add_epi32(acc_od, _mm256_madd_epi16(ones, dot_od));
        }

        int32_t ev[8], od[8];
        _mm256_storeu_si256((__m256i *)ev, acc_ev);
        _mm256_storeu_si256((__m256i *)od, acc_od);
        float d_act = fp16_to_fp32_lookup(ablk->d);
        float wd_ev[4], wd_od[4];
        for (int ri = 0; ri < 4; ri++) {
            wd_ev[ri] = fp16_to_fp32_lookup(blk->d[even_rows[ri]]) * d_act;
            wd_od[ri] = fp16_to_fp32_lookup(blk->d[odd_rows[ri]]) * d_act;
        }
        for (int ri = 0; ri < 4; ri++) {
            row_acc[even_rows[ri]] += wd_ev[ri] * (float)(ev[2*ri] + ev[2*ri+1]);
            row_acc[odd_rows[ri]]  += wd_od[ri] * (float)(od[2*ri] + od[2*ri+1]);
        }
    }

    for (int row = 0; row < 8 && row < nrows; row++)
        out[row] = row_acc[row];
    return;

#elif defined(__AVX2__)
    /* AVX2 int8 MAC: maddubs + madd, sign-trick strategy.
     * Same layout as AVX-512 path but 256-bit registers.
     * Process 1 row at a time, 4 chunks of 8 values per block. */
    {
    const block_q4i_0x8 *bp = (const block_q4i_0x8 *)vx;
    const block_q8_0 *ap = (const block_q8_0 *)wy;
    int nb = n / 32;
    const __m256i ones = _mm256_set1_epi16(1);
    static const int group_rows[2][4] = {{0, 1, 4, 5}, {2, 3, 6, 7}};

    for (int row = 0; row < nrows && row < 8; row++) {
        int is_even = (row == 0 || row == 1 || row == 4 || row == 5);
        int group_off = is_even ? 0 : 128;
        int ri = -1;
        for (int r = 0; r < 4; r++) if (group_rows[is_even ? 0 : 1][r] == row) { ri = r; break; }
        float wd = fp16_to_fp32_lookup(bp[0].d[row]);
        float sumf = 0.0f;
        for (int b = 0; b < nb; b++) {
            float ad = fp16_to_fp32_lookup(ap[b].d);
            int64_t a = *(const int64_t *)(ap[b].qs + ri * 8);
            __m256i act_bc = _mm256_set1_epi64x(a);
            __m256i act_abs = _mm256_sign_epi8(act_bc, act_bc);
            __m256i acc_b = _mm256_setzero_si256();
            for (int k = 0; k < 4; k++) {
                __m256i wgt = _mm256_loadu_si256((const __m256i *)(bp[b].qs + group_off + k * 32 + ri * 8));
                __m256i wgt_s = _mm256_sign_epi8(wgt, act_bc);
                __m256i dot = _mm256_maddubs_epi16(act_abs, wgt_s);
                acc_b = _mm256_add_epi32(acc_b, _mm256_madd_epi16(ones, dot));
            }
            int32_t r2[8];
            _mm256_storeu_si256((__m256i *)r2, acc_b);
            int32_t sumi = r2[0] + r2[1] + r2[2] + r2[3];
            sumf += wd * ad * (float)sumi;
        }
        out[row] = sumf;
    }
    }

#elif defined(PICOLM_NEON)
    /* NEON int8 MAC: vmlal_s8 for 8x8 -> 4x2 int32 accumulate.
     * Process one row at a time. Each row: 4 chunks of 8 values per block.
     * Two vmlal_s8 per chunk (split 8 into 4+4). */
    {
    const block_q4i_0x8 *bp = (const block_q4i_0x8 *)vx;
    const block_q8_0 *ap = (const block_q8_0 *)wy;
    int nb = n / 32;
    static const int group_rows[2][4] = {{0, 1, 4, 5}, {2, 3, 6, 7}};

    for (int row = 0; row < nrows && row < 8; row++) {
        int is_even = (row == 0 || row == 1 || row == 4 || row == 5);
        const int *rows = group_rows[is_even ? 0 : 1];
        int ri = -1;
        for (int r = 0; r < 4; r++) if (rows[r] == row) { ri = r; break; }
        int group_off = is_even ? 0 : 128;
        float sumf = 0.0f;
        for (int b = 0; b < nb; b++) {
            float wd = fp16_to_fp32_lookup(bp[b].d[row]);
            float ad = fp16_to_fp32_lookup(ap[b].d);
            const int8_t *wp = bp[b].qs + group_off;
            const int8_t *aq = ap[b].qs;
            int16x8_t acc16 = vdupq_n_s16(0);
            for (int k = 0; k < 4; k++) {
                const int8_t *wv = wp + k * 32 + ri * 8;
                const int8_t *av = aq + k * 8;
                int8x8_t w0 = vld1_s8(wv);
                int8x8_t a0 = vld1_s8(av);
                acc16 = vmlal_s8(acc16, w0, a0);
            }
            /* Horizontal sum: widen to int32 first to avoid int16 overflow */
            int32x4_t lo32 = vmovl_s16(vget_low_s16(acc16));
            int32x4_t hi32 = vmovl_s16(vget_high_s16(acc16));
            int32x4_t sum32 = vaddq_s32(lo32, hi32);
            int32x2_t h16 = vpadd_s32(vget_low_s32(sum32), vget_high_s32(sum32));
            int32_t sumi = vget_lane_s32(vpadd_s32(h16, h16), 0);
            sumf += wd * ad * (float)sumi;
        }
        out[row] = sumf;
    }
    }

#else
    /* Scalar fallback */
    const block_q4i_0x8 *bp = (const block_q4i_0x8 *)vx;
    const block_q8_0 *ap = (const block_q8_0 *)wy;
    int nb = n / 32;
    static const int group_rows[2][4] = {{0, 1, 4, 5}, {2, 3, 6, 7}};

    for (int row = 0; row < nrows && row < 8; row++) {
        int is_even = (row == 0 || row == 1 || row == 4 || row == 5);
        const int *rows = group_rows[is_even ? 0 : 1];
        int ri = -1;
        for (int r = 0; r < 4; r++) if (rows[r] == row) { ri = r; break; }
        int group_off = is_even ? 0 : 128;
        float sumf = 0.0f;
        for (int b = 0; b < nb; b++) {
            float wd = fp16_to_fp32_lookup(bp[b].d[row]);
            float ad = fp16_to_fp32_lookup(ap[b].d);
            const int8_t *wp = bp[b].qs + group_off;
            const int8_t *aq = ap[b].qs;
            int32_t sumi = 0;
            for (int k = 0; k < 4; k++) {
                const int8_t *wv = wp + k * 32 + ri * 8;
                const int8_t *av = aq + k * 8;
                for (int v = 0; v < 8; v++)
                    sumi += (int32_t)wv[v] * (int32_t)av[v];
            }
            sumf += wd * ad * (float)sumi;
        }
        out[row] = sumf;
    }
#endif
}

/* ---- quantize_row_q4_0: FP32 -> Q4_0 blocks ----
 * Clamps each quantized value to [0, 15] to prevent 4-bit overflow.
 * Matches llama.cpp's MIN(15, ...) clamping in quantize_row_q4_0_ref. */
void quantize_row_q4_0(const float *x, void *dst, int n) {
    block_q4_0 *blocks = (block_q4_0 *)dst;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        const float *b = x + i * 32;
        float amax = 0.0f;
        for (int j = 0; j < 32; j++) {
            float v = b[j] < 0 ? -b[j] : b[j];
            if (v > amax) amax = v;
        }
        float d = amax / 8.0f;
        blocks[i].d = fp32_to_fp16(d);
        float id = (amax != 0.0f) ? 8.0f / amax : 0.0f;
        uint8_t *q = blocks[i].qs;
        /* GGUF Q4_0: qs[j] = {b[j] low nibble, b[j+16] high nibble} */
        for (int j = 0; j < 16; j++) {
            uint8_t v0 = (uint8_t)(b[j] * id + 8.5f);
            uint8_t v1 = (uint8_t)(b[j + 16] * id + 8.5f);
            if (v0 > 15) v0 = 15;
            if (v1 > 15) v1 = 15;
            q[j] = (uint8_t)(v0 | (v1 << 4));
        }
    }
}

/* ---- quantize_row_iq4_nl: Float32 -> IQ4_NL (Lloyd-Max non-linear 4-bit) ----
 * Lloyd-Max quantization using the 16-entry kvalues_iq4nl LUT.
 * Ported from llama.cpp quantize_row_iq4_nl_ref.
 *
 * For each 32-value block: find optimal scale d and 16-bit LUT index per value
 * by minimizing weighted squared error. Uses weighted least-squares with
 * w[j] = x[j]^2 as the weight. The scale is found via a few iterations of
 * re-optimization around the initial guess.
 * ================================================================ */
void quantize_row_iq4_nl(const float *x, void *dst, int n) {
    block_iq4_nl *blocks = (block_iq4_nl *)dst;
    int nb = n / 32;
    const int8_t *lut = kvalues_iq4nl;

    for (int i = 0; i < nb; i++) {
        const float *xb = x + i * 32;
        uint8_t *q = blocks[i].qs;
        float d;

        /* Find initial scale: max(|x|) / max(|lut|) */
        float amax = 0;
        for (int j = 0; j < 32; j++) {
            float v = xb[j] < 0 ? -xb[j] : xb[j];
            if (v > amax) amax = v;
        }
        d = amax / (float)127;  /* max |kvalues_iq4nl| = 127 */
        if (d < 1e-10f) {
            d = 0;
            memset(q, 0, 16);
            blocks[i].d = fp32_to_fp16(0);
            continue;
        }

        /* Assign LUT indices with initial scale */
        float id = 1.0f / d;
        uint8_t L[32];
        for (int j = 0; j < 32; j++) {
            float al = xb[j] * id;
            /* Binary search for nearest LUT entry */
            int lo = 0, hi = 15;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (al < (float)lut[mid]) hi = mid; else lo = mid + 1;
            }
            if (lo > 0 && al - (float)lut[lo-1] < (float)lut[lo] - al) lo--;
            if (lo < 0) lo = 0;
            if (lo > 15) lo = 15;
            L[j] = (uint8_t)lo;
        }

        /* Optimize scale via weighted least squares (1 iteration) */
        float sumqx = 0, sumq2 = 0;
        for (int j = 0; j < 32; j++) {
            float w = xb[j] * xb[j];
            float qv = (float)lut[L[j]];
            sumqx += w * qv * xb[j];
            sumq2 += w * qv * qv;
        }
        if (sumq2 > 0) d = sumqx / sumq2;

        /* Try a few perturbations of the scale for robustness */
        float best_err = 1e30f;
        float best_d = d;
        for (int itry = -2; itry <= 2; itry++) {
            float dtry = d * (1.0f + itry * 0.01f);
            if (dtry <= 0) continue;
            float idtry = 1.0f / dtry;
            float err = 0;
            for (int j = 0; j < 32; j++) {
                float al = xb[j] * idtry;
                int lo = 0, hi = 15;
                while (lo < hi) {
                    int mid = (lo + hi) / 2;
                    if (al < (float)lut[mid]) hi = mid; else lo = mid + 1;
                }
                if (lo > 0 && al - (float)lut[lo-1] < (float)lut[lo] - al) lo--;
                if (lo < 0) lo = 0;
                if (lo > 15) lo = 15;
                float w = xb[j] * xb[j];
                float qv = (float)lut[lo] * dtry;
                err += w * (xb[j] - qv) * (xb[j] - qv);
            }
            if (err < best_err) { best_err = err; best_d = dtry; }
        }

        d = best_d;
        id = 1.0f / d;

        /* Final assignment */
        for (int j = 0; j < 32; j++) {
            float al = xb[j] * id;
            int lo = 0, hi = 15;
            while (lo < hi) {
                int mid = (lo + hi) / 2;
                if (al < (float)lut[mid]) hi = mid; else lo = mid + 1;
            }
            if (lo > 0 && al - (float)lut[lo-1] < (float)lut[lo] - al) lo--;
            if (lo < 0) lo = 0;
            if (lo > 15) lo = 15;
            L[j] = (uint8_t)lo;
        }

        /* Pack nibbles */
        for (int j = 0; j < 16; j++) {
            q[j] = (uint8_t)(L[j] | (L[j + 16] << 4));
        }
        blocks[i].d = fp32_to_fp16(d);
    }
}

/* ---- scale_add_q8_0_f32: dst[i] += scale * dequant(q8_0[i]) ----
 * dequant(q8_0[i]) = qs[i] * d (per-block)
 * So: dst[i] += scale * qs[i] * d = (scale*d) * qs[i] */

void scale_add_q8_0_f32(float *dst, float scale, const void *src, int n) {
    const block_q8_0 *blocks = (const block_q8_0 *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        const block_q8_0 *b = &blocks[i];
        float sd = fp16_to_fp32_lookup(b->d) * scale;
        const int8_t *qs = b->qs;
        float *dp = dst + i * 32;

#ifdef PICOLM_AVX
        __m256 sd_v = _mm256_set1_ps(sd);

        for (int j = 0; j < 32; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(qs + j));
            __m128i q16 = _mm_srai_epi16(_mm_unpacklo_epi8(_mm_setzero_si128(), q8), 8);
            __m128i q32lo = _mm_srai_epi32(_mm_unpacklo_epi16(_mm_setzero_si128(), q16), 16);
            __m128i q32hi = _mm_srai_epi32(_mm_unpackhi_epi16(_mm_setzero_si128(), q16), 16);
            __m256 qf = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi, q32lo));
            __m256 scaled = _mm256_mul_ps(qf, sd_v);
            __m256 acc = _mm256_loadu_ps(dp + j);
            _mm256_storeu_ps(dp + j, _mm256_add_ps(acc, scaled));
        }
#elif defined(PICOLM_SSE2)
        __m128 sd_v = _mm_set1_ps(sd);
        for (int j = 0; j < 32; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(qs + j));
            __m128i q16 = _mm_srai_epi16(_mm_unpacklo_epi8(_mm_setzero_si128(), q8), 8);
            __m128i q32lo = _mm_srai_epi32(_mm_unpacklo_epi16(_mm_setzero_si128(), q16), 16);
            __m128i q32hi = _mm_srai_epi32(_mm_unpackhi_epi16(_mm_setzero_si128(), q16), 16);
            __m128 qf = _mm_cvtepi32_ps(q32lo);
            __m128 scaled = _mm_mul_ps(qf, sd_v);
            __m128 acc = _mm_loadu_ps(dp + j);
            _mm_storeu_ps(dp + j, _mm_add_ps(acc, scaled));

            qf = _mm_cvtepi32_ps(q32hi);
            scaled = _mm_mul_ps(qf, sd_v);
            acc = _mm_loadu_ps(dp + j + 4);
            _mm_storeu_ps(dp + j + 4, _mm_add_ps(acc, scaled));
        }
#elif defined(PICOLM_NEON)
        float32x4_t sd_v = vdupq_n_f32(sd);
        for (int j = 0; j < 32; j += 8) {
            int8x8_t q8 = vld1_s8(qs + j);
            int16x8_t q16 = vmovl_s8(q8);
            float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t acc = vld1q_f32(dp + j);
            vst1q_f32(dp + j, vmlaq_f32(acc, qf0, sd_v));

            float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            acc = vld1q_f32(dp + j + 4);
            vst1q_f32(dp + j + 4, vmlaq_f32(acc, qf1, sd_v));
        }
#elif defined(PICOLM_PS)
        /* PowerPC paired-singles: psq_l int8->float + ps_madds0 with scale.
         * dst[i] += sd * qs[i], 8 elements per iteration. */
        ps_axpy_s8(dp, qs, sd, 4);
#else
        for (int j = 0; j < 32; j++) {
            dp[j] += qs[j] * sd;
        }
#endif
    }
}

/* ---- scale_add_q4_0_f32: dst[i] += scale * dequant(q4_0[i]) ---- */
void scale_add_q4_0_f32(float *dst, float scale, const void *src, int n) {
    const block_q4_0 *blocks = (const block_q4_0 *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        const block_q4_0 *b = &blocks[i];
        float sd = fp16_to_fp32_lookup(b->d) * scale;
        const uint8_t *qs = b->qs;
        float *dp = dst + i * 32;

        for (int j = 0; j < 16; j++) {
            dp[j]      += ((float)((qs[j] & 0xF) - 8)) * sd;
            dp[j + 16] += ((float)((qs[j] >> 4) - 8)) * sd;
        }
    }
}

/* ---- fma_scale_q8_0_f32: dst[i] = dst[i] * correction + dequant(q8_0[i]) ---- */
void fma_scale_q8_0_f32(float *dst, float correction, const void *src, int n) {
    const block_q8_0 *blocks = (const block_q8_0 *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        const block_q8_0 *b = &blocks[i];
        float d = fp16_to_fp32_lookup(b->d);
        const int8_t *qs = b->qs;
        float *dptr = dst + i * 32;

#ifdef PICOLM_AVX
        __m256 corr = _mm256_set1_ps(correction);
        __m256 df = _mm256_set1_ps(d);

        for (int j = 0; j < 32; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(qs + j));
            __m128i q16 = _mm_srai_epi16(_mm_unpacklo_epi8(_mm_setzero_si128(), q8), 8);
            __m128i q32lo = _mm_srai_epi32(_mm_unpacklo_epi16(_mm_setzero_si128(), q16), 16);
            __m128i q32hi = _mm_srai_epi32(_mm_unpackhi_epi16(_mm_setzero_si128(), q16), 16);
            __m256 qf = _mm256_cvtepi32_ps(_mm256_set_m128i(q32hi, q32lo));
            __m256 scaled = _mm256_mul_ps(qf, df);
            __m256 acc = _mm256_loadu_ps(dptr + j);
#ifdef __FMA__
            _mm256_storeu_ps(dptr + j, _mm256_fmadd_ps(acc, corr, scaled));
#else
            _mm256_storeu_ps(dptr + j, _mm256_add_ps(_mm256_mul_ps(acc, corr), scaled));
#endif
        }
#elif defined(PICOLM_SSE2)
        __m128 corr = _mm_set1_ps(correction);
        __m128 df = _mm_set1_ps(d);
        for (int j = 0; j < 32; j += 8) {
            __m128i q8 = _mm_loadl_epi64((const __m128i *)(qs + j));
            __m128i q16 = _mm_srai_epi16(_mm_unpacklo_epi8(_mm_setzero_si128(), q8), 8);
            __m128i q32lo = _mm_srai_epi32(_mm_unpacklo_epi16(_mm_setzero_si128(), q16), 16);
            __m128i q32hi = _mm_srai_epi32(_mm_unpackhi_epi16(_mm_setzero_si128(), q16), 16);
            __m128 qf = _mm_cvtepi32_ps(q32lo);
            __m128 scaled = _mm_mul_ps(qf, df);
            __m128 acc = _mm_loadu_ps(dptr + j);
            _mm_storeu_ps(dptr + j, _mm_add_ps(_mm_mul_ps(acc, corr), scaled));

            qf = _mm_cvtepi32_ps(q32hi);
            scaled = _mm_mul_ps(qf, df);
            acc = _mm_loadu_ps(dptr + j + 4);
            _mm_storeu_ps(dptr + j + 4, _mm_add_ps(_mm_mul_ps(acc, corr), scaled));
        }
#elif defined(PICOLM_NEON)
        float32x4_t corr = vdupq_n_f32(correction);
        float32x4_t df = vdupq_n_f32(d);
        for (int j = 0; j < 32; j += 8) {
            int8x8_t q8 = vld1_s8(qs + j);
            int16x8_t q16 = vmovl_s8(q8);
            float32x4_t qf0 = vcvtq_f32_s32(vmovl_s16(vget_low_s16(q16)));
            float32x4_t scaled = vmulq_f32(qf0, df);
            float32x4_t acc = vld1q_f32(dptr + j);
            vst1q_f32(dptr + j, vaddq_f32(vmulq_f32(acc, corr), scaled));

            float32x4_t qf1 = vcvtq_f32_s32(vmovl_s16(vget_high_s16(q16)));
            scaled = vmulq_f32(qf1, df);
            acc = vld1q_f32(dptr + j + 4);
            vst1q_f32(dptr + j + 4, vaddq_f32(vmulq_f32(acc, corr), scaled));
        }
#else
        for (int j = 0; j < 32; j++) {
            dptr[j] = dptr[j] * correction + qs[j] * d;
        }
#endif
    }
}

/* ---- fma_scale_q4_0_f32: dst[i] = dst[i] * correction + dequant(q4_0[i]) ---- */
void fma_scale_q4_0_f32(float *dst, float correction, const void *src, int n) {
    const block_q4_0 *blocks = (const block_q4_0 *)src;
    int nb = n / 32;

    for (int i = 0; i < nb; i++) {
        const block_q4_0 *b = &blocks[i];
        float d = fp16_to_fp32_lookup(b->d);
        const uint8_t *qs = b->qs;
        float *dptr = dst + i * 32;

        for (int j = 0; j < 16; j++) {
            dptr[j]      = dptr[j] * correction + ((float)((qs[j] & 0xF) - 8)) * d;
            dptr[j + 16] = dptr[j + 16] * correction + ((float)((qs[j] >> 4) - 8)) * d;
        }
    }
}

/* ==================================================================
 * Walsh-Hadamard Transform (for KV cache rotation)
 *
 * Applies an in-place orthonormal Walsh-Hadamard transform.
 * Self-inverting: fast_ht(x, n) applied twice returns x to its original
 * values (up to float precision). This property (H * H = I) enables
 * dot-product preservation: (H*q) . (H*k) = q . k.
 *
 * From ik_llama's fast_ht() reference implementation.
 *
 * 'signs' parameter: if non-NULL, apply deterministic sign flips before the
 * butterfly stages. This breaks positional correlation in structured outliers,
 * improving KV cache quantization accuracy. See MNN TurboQuant tq3_wht_forward_32.
 * If signs is NULL and 'signs' is true, generate golden-ratio signs inline.
 * ================================================================== */
void picolm_fast_ht(float *x, int n, const float *signs) {
    /* n must be a power of 2 */
    assert((n > 0) && ((n & (n - 1)) == 0));

    /* Step 0: Apply deterministic sign flips before butterfly stages.
     * This randomizes structured outliers so the Hadamard transform
     * distributes energy more uniformly. */
    if (signs) {
        for (int i = 0; i < n; i++) x[i] *= signs[i];
    }

    const float ksqrt2 = 0.707106781f;
    float scale = 1.0f;

    for (int h = 1; h < n; h <<= 1) {
        for (int i = 0; i < n; i += 2 * h) {
            for (int j = i; j < i + h; ++j) {
                float a = x[j];
                float b = x[j + h];
                x[j + 0] = a + b;
                x[j + h] = a - b;
            }
        }
        scale *= ksqrt2;
    }
    for (int i = 0; i < n; ++i) x[i] *= scale;
}

/* Deterministic sign pattern for WHT randomization (golden ratio hash).
 * signs[i] = ((i * 0x9E3779B9) >> 31) ? -1.0f : 1.0f
 * From MNN TurboQuant: breaks positional correlation before Hadamard rotation. */
static const float picolm_wht_signs_32[32] = {
    1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f,
   -1.0f,-1.0f, 1.0f,-1.0f, 1.0f, 1.0f,-1.0f, 1.0f,
   -1.0f,-1.0f, 1.0f,-1.0f, 1.0f,-1.0f,-1.0f, 1.0f,
   -1.0f, 1.0f, 1.0f,-1.0f, 1.0f,-1.0f,-1.0f, 1.0f,
};

void picolm_hadamard_transform(float *x, int head_dim, int nrot) {
    /* Apply fast_ht to each nrot-sized block within head_dim */
    assert(head_dim > 0 && head_dim % nrot == 0);
    int nblocks = head_dim / nrot;
    for (int b = 0; b < nblocks; b++) {
        const float *signs = (nrot == 32) ? picolm_wht_signs_32 : NULL;
        picolm_fast_ht(x + b * nrot, nrot, signs);
    }
}

/* ================================================================
 * TurboQuant TQ3: 3-bit Lloyd-Max codebook KV cache quantization
 *
 * Based on MNN's TurboQuant.hpp (Alibaba, 2024)
 * Algorithm: RMS normalize -> WHT forward (sign-randomized) ->
 *            Lloyd-Max 3-bit scalar quantization -> 14 bytes/block
 *
 * Block layout: [2 bytes fp16 RMS scale] [12 bytes packed 3-bit indices]
 * 32 values -> 14 bytes = 3.5 bits/value (vs Q4_0: 4.25 bits/value)
 *
 * The WHT used here is block_size=32 with deterministic sign flips
 * (golden ratio hash). This is the same transform as picolm_fast_ht
 * with signs=picolm_wht_signs_32, but TQ3 hardcodes block=32.
 * ================================================================ */

const float tq3_codebook[8] = TQ3_CODEBOOK_8;
const float tq3_boundaries[7] = TQ3_BOUNDARIES_7;
const float tq3_signs[32] = TQ3_SIGNS_32;

/* Pack 8 3-bit indices into 3 bytes */
static inline void tq3_pack_3bit_8(uint8_t *dst, const uint8_t *idx) {
    dst[0] = (uint8_t)(idx[0] | (idx[1] << 3) | (idx[2] << 6));
    dst[1] = (uint8_t)((idx[2] >> 2) | (idx[3] << 1) | (idx[4] << 4) | (idx[5] << 7));
    dst[2] = (uint8_t)((idx[5] >> 1) | (idx[6] << 2) | (idx[7] << 5));
}
/* tq3_unpack_3bit_8 is declared in quant.h as static inline for use in model.c */

/* Find nearest TQ3 codebook index (scalar) */
static inline uint8_t tq3_find_nearest(float val) {
    uint8_t idx = 0;
    for (int b = 0; b < 7; b++) {
        if (val > tq3_boundaries[b]) idx = (uint8_t)(b + 1);
    }
    return idx;
}

/* WHT forward for TQ3 block (32 elements, in-place)
 * Uses the same butterfly as picolm_fast_ht but with TQ3 signs hardcoded. */
static void tq3_wht_forward_32(float *out, const float *in) {
    /* Step 1: Apply sign flips */
    for (int i = 0; i < 32; i++) out[i] = in[i] * tq3_signs[i];

    /* Step 2: Butterfly stages (log2(32) = 5) */
    for (int step = 1; step < 32; step <<= 1) {
        for (int i = 0; i < 32; i += step << 1) {
            for (int j = i; j < i + step; j++) {
                float a = out[j];
                float b = out[j + step];
                out[j] = a + b;
                out[j + step] = a - b;
            }
        }
    }

    /* Step 3: Normalize by 1/sqrt(32) */
    const float norm = 1.0f / sqrtf(32.0f);
    for (int i = 0; i < 32; i++) out[i] *= norm;
}

/* WHT inverse for TQ3 block (32 elements, out-of-place)
 * Applies butterfly + normalize + undo sign flips. */
static void tq3_wht_inverse_32(float *out, const float *in) {
    /* Step 1: Copy input */
    for (int i = 0; i < 32; i++) out[i] = in[i];

    /* Step 2: Butterfly stages (self-inverse up to scaling) */
    for (int step = 1; step < 32; step <<= 1) {
        for (int i = 0; i < 32; i += step << 1) {
            for (int j = i; j < i + step; j++) {
                float a = out[j];
                float b = out[j + step];
                out[j] = a + b;
                out[j + step] = a - b;
            }
        }
    }

    /* Step 3: Normalize and undo sign flips */
    const float norm = 1.0f / sqrtf(32.0f);
    for (int i = 0; i < 32; i++) out[i] *= norm * tq3_signs[i];
}

/* ---- quantize_row_tq3: float32 -> TQ3 blocks ---- */
void quantize_row_tq3(const float *x, void *dst, int n) {
    assert(n > 0 && (n % TQ3_BLOCK_SIZE) == 0);
    block_tq3 *blocks = (block_tq3 *)dst;
    int nb = n / TQ3_BLOCK_SIZE;

    for (int bi = 0; bi < nb; bi++) {
        const float *src = x + bi * TQ3_BLOCK_SIZE;

        /* Step 1: Compute RMS scale */
        float sumSq = 0.0f;
        for (int i = 0; i < TQ3_BLOCK_SIZE; i++)
            sumSq += src[i] * src[i];
        float rms = sqrtf(sumSq / TQ3_BLOCK_SIZE);
        if (rms < 1e-10f) rms = 1e-10f;

        blocks[bi].d = fp32_to_fp16(rms);

        /* Step 2: Normalize by RMS */
        float normalized[TQ3_BLOCK_SIZE];
        float invRms = 1.0f / rms;
        for (int i = 0; i < TQ3_BLOCK_SIZE; i++)
            normalized[i] = src[i] * invRms;

        /* Step 3: WHT forward with sign pattern */
        float rotated[TQ3_BLOCK_SIZE];
        tq3_wht_forward_32(rotated, normalized);

        /* Step 4: Find nearest codebook index per element */
        uint8_t indices[TQ3_BLOCK_SIZE];
        for (int i = 0; i < TQ3_BLOCK_SIZE; i++)
            indices[i] = tq3_find_nearest(rotated[i]);

        /* Step 5: Pack 3-bit indices (4 groups of 8 -> 12 bytes) */
        for (int g = 0; g < 4; g++)
            tq3_pack_3bit_8(blocks[bi].qs + g * 3, indices + g * 8);
    }
}

/* ---- vec_dot_tq3_f32: TQ3-encoded K dot float32 pre-rotated Q ----
 *
 * The Q input must already be WHT-forward rotated (block=32) with
 * the TQ3 sign pattern. This is the same rotation applied during
 * quantization, so the dot product simplifies to:
 *   dot = scale * sum(q_rotated[i] * codebook[idx[i]])
 * No inverse WHT needed. */
float vec_dot_tq3_f32(const void *src, const float *q_rotated, int n) {
    assert(n > 0 && (n % TQ3_BLOCK_SIZE) == 0);
    const block_tq3 *blocks = (const block_tq3 *)src;
    int nb = n / TQ3_BLOCK_SIZE;
    float sumf = 0.0f;

    for (int bi = 0; bi < nb; bi++) {
        float scale = fp16_to_fp32(blocks[bi].d);
        const uint8_t *packed = blocks[bi].qs;
        const float *qr = q_rotated + bi * TQ3_BLOCK_SIZE;
        float dot = 0.0f;

        for (int g = 0; g < 4; g++) {
            uint8_t indices[8];
            tq3_unpack_3bit_8(indices, packed + g * 3);
            for (int k = 0; k < 8; k++) {
                dot += qr[g * 8 + k] * tq3_codebook[indices[k]];
            }
        }
        sumf += dot * scale;
    }
    return sumf;
}

/* ---- scale_add_tq3_f32: dst[i] += scale * tq3_dequant(src[i]) ----
 *
 * Full dequantization path: unpack -> codebook lookup -> WHT inverse ->
 * scale multiply -> add to destination. The inverse WHT is applied per
 * TQ3 block (32 elements) before writing to dst. */
void scale_add_tq3_f32(float *dst, float scale, const void *src, int n) {
    assert(n > 0 && (n % TQ3_BLOCK_SIZE) == 0);
    const block_tq3 *blocks = (const block_tq3 *)src;
    int nb = n / TQ3_BLOCK_SIZE;

    for (int bi = 0; bi < nb; bi++) {
        float block_scale = scale * fp16_to_fp32(blocks[bi].d);
        const uint8_t *packed = blocks[bi].qs;

        /* Unpack indices and look up codebook values -> rotated domain */
        float rotated[TQ3_BLOCK_SIZE];
        for (int g = 0; g < 4; g++) {
            uint8_t indices[8];
            tq3_unpack_3bit_8(indices, packed + g * 3);
            for (int k = 0; k < 8; k++)
                rotated[g * 8 + k] = tq3_codebook[indices[k]];
        }

        /* WHT inverse -> original domain, then scale + add */
        float reconstructed[TQ3_BLOCK_SIZE];
        tq3_wht_inverse_32(reconstructed, rotated);
        for (int i = 0; i < TQ3_BLOCK_SIZE; i++)
            dst[bi * TQ3_BLOCK_SIZE + i] += reconstructed[i] * block_scale;
    }
}

/* ---- fma_scale_tq3_f32: dst[i] = dst[i] * correction + tq3_dequant(src[i]) ----
 *
 * Used for the online softmax "new max" path in attention.
 * correction = exp(old_max - new_max), dst *= correction, then add dequant. */
void fma_scale_tq3_f32(float *dst, float correction, const void *src, int n) {
    assert(n > 0 && (n % TQ3_BLOCK_SIZE) == 0);
    const block_tq3 *blocks = (const block_tq3 *)src;
    int nb = n / TQ3_BLOCK_SIZE;

    for (int bi = 0; bi < nb; bi++) {
        float block_scale = fp16_to_fp32(blocks[bi].d);
        const uint8_t *packed = blocks[bi].qs;
        float *dptr = dst + bi * TQ3_BLOCK_SIZE;

        /* Unpack indices and look up codebook values */
        float rotated[TQ3_BLOCK_SIZE];
        for (int g = 0; g < 4; g++) {
            uint8_t indices[8];
            tq3_unpack_3bit_8(indices, packed + g * 3);
            for (int k = 0; k < 8; k++)
                rotated[g * 8 + k] = tq3_codebook[indices[k]];
        }

        /* WHT inverse -> original domain */
        float reconstructed[TQ3_BLOCK_SIZE];
        tq3_wht_inverse_32(reconstructed, rotated);

        /* FMA: dst[i] = dst[i] * correction + reconstructed[i] * scale */
        for (int i = 0; i < TQ3_BLOCK_SIZE; i++)
            dptr[i] = dptr[i] * correction + reconstructed[i] * block_scale;
    }
}

/* ================================================================
 * TQ4: 4-bit TurboQuant (4.5 bits/value)
 *
 * Same WHT rotation as TQ3, but 16-entry Lloyd-Max codebook with
 * nibble (4-bit) packing. D_mse ~0.0095 (vs TQ3 ~0.032).
 * Block layout: 2 bytes fp16 RMS scale + 16 bytes packed indices = 18 bytes.
 * ================================================================ */

const float tq4_codebook[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f,
};

const float tq4_boundaries[15] = {
    -2.4008f, -1.8435f, -1.4371f, -1.0993f, -0.7995f, -0.5224f, -0.2582f, 0.0000f,
     0.2582f,  0.5224f,  0.7995f,  1.0993f,  1.4371f,  1.8435f,  2.4008f,
};

/* Find nearest TQ4 codebook index for a value */
static uint8_t tq4_find_nearest(float val) {
    uint8_t idx = 0;
    for (int b = 0; b < 15; b++) {
        if (val > tq4_boundaries[b]) idx = (uint8_t)(b + 1);
    }
    return idx;
}

/* Pack 8 4-bit indices into 4 bytes (nibble packing) */
static void tq4_pack_4bit_8(uint8_t *dst, const uint8_t *idx) {
    dst[0] = (uint8_t)(idx[0] | (idx[1] << 4));
    dst[1] = (uint8_t)(idx[2] | (idx[3] << 4));
    dst[2] = (uint8_t)(idx[4] | (idx[5] << 4));
    dst[3] = (uint8_t)(idx[6] | (idx[7] << 4));
}

/* ---- quantize_row_tq4: float32 -> TQ4 blocks ---- */
void quantize_row_tq4(const float *x, void *dst, int n) {
    assert(n > 0 && (n % TQ4_BLOCK_SIZE) == 0);
    block_tq4 *blocks = (block_tq4 *)dst;

    for (int bi = 0; bi < n / TQ4_BLOCK_SIZE; bi++) {
        const float *src = x + bi * TQ4_BLOCK_SIZE;

        /* Step 1: RMS normalization */
        float rms = 0.0f;
        for (int i = 0; i < TQ4_BLOCK_SIZE; i++) rms += src[i] * src[i];
        rms = sqrtf(rms / TQ4_BLOCK_SIZE);
        if (rms < 1e-10f) rms = 1e-10f;
        blocks[bi].d = fp32_to_fp16(rms);

        /* Step 2: Normalize by RMS */
        float normalized[TQ4_BLOCK_SIZE];
        float invRms = 1.0f / rms;
        for (int i = 0; i < TQ4_BLOCK_SIZE; i++)
            normalized[i] = src[i] * invRms;

        /* Step 3: WHT forward with sign pattern (reuses TQ3's WHT) */
        float rotated[TQ4_BLOCK_SIZE];
        tq3_wht_forward_32(rotated, normalized);

        /* Step 4: Find nearest codebook index per element */
        uint8_t indices[TQ4_BLOCK_SIZE];
        for (int i = 0; i < TQ4_BLOCK_SIZE; i++)
            indices[i] = tq4_find_nearest(rotated[i]);

        /* Step 5: Pack 4-bit indices (4 groups of 8 -> 16 bytes) */
        for (int g = 0; g < 4; g++)
            tq4_pack_4bit_8(blocks[bi].qs + g * 4, indices + g * 8);
    }
}

/* ---- vec_dot_tq4_f32: TQ4-encoded K dot float32 pre-rotated Q ---- */
float vec_dot_tq4_f32(const void *src, const float *q_rotated, int n) {
    assert(n > 0 && (n % TQ4_BLOCK_SIZE) == 0);
    const block_tq4 *blocks = (const block_tq4 *)src;
    int nb = n / TQ4_BLOCK_SIZE;
    float sumf = 0.0f;

    for (int bi = 0; bi < nb; bi++) {
        float scale = fp16_to_fp32(blocks[bi].d);
        const uint8_t *packed = blocks[bi].qs;
        const float *qr = q_rotated + bi * TQ4_BLOCK_SIZE;
        float dot = 0.0f;

        for (int g = 0; g < 4; g++) {
            uint8_t indices[8];
            tq4_unpack_4bit_8(indices, packed + g * 4);
            for (int k = 0; k < 8; k++) {
                dot += qr[g * 8 + k] * tq4_codebook[indices[k]];
            }
        }
        sumf += dot * scale;
    }
    return sumf;
}

/* ---- scale_add_tq4_f32: dst[i] += scale * tq4_dequant(src[i]) ---- */
void scale_add_tq4_f32(float *dst, float scale, const void *src, int n) {
    assert(n > 0 && (n % TQ4_BLOCK_SIZE) == 0);
    const block_tq4 *blocks = (const block_tq4 *)src;
    int nb = n / TQ4_BLOCK_SIZE;

    for (int bi = 0; bi < nb; bi++) {
        float block_scale = scale * fp16_to_fp32(blocks[bi].d);
        const uint8_t *packed = blocks[bi].qs;

        /* Unpack indices and look up codebook values -> rotated domain */
        float rotated[TQ4_BLOCK_SIZE];
        for (int g = 0; g < 4; g++) {
            uint8_t indices[8];
            tq4_unpack_4bit_8(indices, packed + g * 4);
            for (int k = 0; k < 8; k++)
                rotated[g * 8 + k] = tq4_codebook[indices[k]];
        }

        /* WHT inverse -> original domain, then scale + add */
        float reconstructed[TQ4_BLOCK_SIZE];
        tq3_wht_inverse_32(reconstructed, rotated);
        for (int i = 0; i < TQ4_BLOCK_SIZE; i++)
            dst[bi * TQ4_BLOCK_SIZE + i] += reconstructed[i] * block_scale;
    }
}

/* ---- fma_scale_tq4_f32: dst[i] = dst[i] * correction + tq4_dequant(src[i]) ---- */
void fma_scale_tq4_f32(float *dst, float correction, const void *src, int n) {
    assert(n > 0 && (n % TQ4_BLOCK_SIZE) == 0);
    const block_tq4 *blocks = (const block_tq4 *)src;
    int nb = n / TQ4_BLOCK_SIZE;

    for (int bi = 0; bi < nb; bi++) {
        float block_scale = fp16_to_fp32(blocks[bi].d);
        const uint8_t *packed = blocks[bi].qs;
        float *dptr = dst + bi * TQ4_BLOCK_SIZE;

        /* Unpack indices and look up codebook values */
        float rotated[TQ4_BLOCK_SIZE];
        for (int g = 0; g < 4; g++) {
            uint8_t indices[8];
            tq4_unpack_4bit_8(indices, packed + g * 4);
            for (int k = 0; k < 8; k++)
                rotated[g * 8 + k] = tq4_codebook[indices[k]];
        }

        /* WHT inverse -> original domain */
        float reconstructed[TQ4_BLOCK_SIZE];
        tq3_wht_inverse_32(reconstructed, rotated);

        /* FMA: dst[i] = dst[i] * correction + reconstructed[i] * scale */
        for (int i = 0; i < TQ4_BLOCK_SIZE; i++)
            dptr[i] = dptr[i] * correction + reconstructed[i] * block_scale;
    }
}

/* ================================================================
 * GELU lookup table (mirrors llama.cpp approach)
 * ================================================================ */
uint16_t picolm_gelu_table[65536];

static float gelu_f32_scalar(float x) {
    return 0.5f * x * (1.0f + tanhf(0.79788456f * (x + 0.044715f * x * x * x)));
}

/* ---- Vectorised GELU (tanh approximation) ----
 *
 * This is on the prefill hot path: a 28-layer 1.7B model at 103 tokens evaluates
 * 19.2M GELUs per prefill (28 * 103 * 6656), and the scalar tanhf() version costs
 * ~11 ns/element = ~215 ms, i.e. ~19% of a 1142 ms prefill. It showed up as an
 * unexplained gap between the FFN block time and the sum of its three GEMMs.
 *
 * tanh(z) is evaluated as 1 - 2/(exp(2z)+1), and exp via the usual
 * "split into 2^n * 2^frac, polynomial for 2^frac" trick, so no libm calls.
 * Max error vs tanhf() is ~1e-7 relative, which is far below the fp16 GELU table
 * the slower path used to consult, so outputs are unchanged for all practical
 * purposes (PICOLM_GELU_F32=0 selects the old scalar path for exact-output tests).
 *
 * GELU is pointwise, so SIMD here changes no accumulation order: results are
 * bit-identical between thread counts and between the SIMD and scalar paths
 * modulo the polynomial's own rounding. */
#if (defined(PICOLM_AVX512) || defined(PICOLM_AVX2)) && defined(__FMA__)
/* exp(x) for 8 floats: x = 2^n * exp(f) with n = round(x/ln2) and |f| <= ln2/2,
 * exp(f) from a 5th-order Horner polynomial (abs err < 1e-7, well inside fp32) and
 * 2^n formed by inserting the exponent field.
 *
 * The clamp is on the range that keeps n + 127 inside [1, 254], i.e. |x| <= ~88. It
 * must NOT be a clamp of x to +-126: GELU feeds this 2*z where z reaches ~1e3, and
 * round(-126/ln2) = -182 gives a negative exponent field, i.e. garbage (that bug made
 * GELU(-30) return -30 instead of 0). Clamping here also makes exp() saturate instead
 * of overflowing, which is what tanhf() does in float. */
__m256 picolm_exp256_ps(__m256 x) {
    const __m256 ln2 = _mm256_set1_ps(0.6931471805599453f);
    x = _mm256_min_ps(_mm256_max_ps(x, _mm256_set1_ps(-87.0f)), _mm256_set1_ps(88.0f));
    __m256 n = _mm256_round_ps(_mm256_div_ps(x, ln2), _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
    __m256 f = _mm256_fnmadd_ps(n, ln2, x);          /* f = x - n*ln2, |f| <= ln2/2 */
    __m256 q = _mm256_set1_ps(1.0f / 120.0f);
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(1.0f / 24.0f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(1.0f / 6.0f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(0.5f));
    q = _mm256_fmadd_ps(q, f, _mm256_set1_ps(1.0f));
    __m256 r = _mm256_fmadd_ps(q, f, _mm256_set1_ps(1.0f));
    __m256i ni = _mm256_cvtps_epi32(n);
    __m256i e = _mm256_slli_epi32(_mm256_add_epi32(ni, _mm256_set1_epi32(127)), 23);
    return _mm256_mul_ps(r, _mm256_castsi256_ps(e));
}

/* tanh(z) = 1 - 2/(exp(2z)+1)  (no overflow: exp clamps, and the result saturates
 * to +-1 for |z| > ~44 which is exactly what tanhf does in float) */
static inline __m256 tanh256_ps(__m256 z) {
    __m256 e = picolm_exp256_ps(_mm256_add_ps(z, z));
    return _mm256_sub_ps(_mm256_set1_ps(1.0f),
           _mm256_div_ps(_mm256_set1_ps(2.0f), _mm256_add_ps(e, _mm256_set1_ps(1.0f))));
}

static inline __m256 gelu256_ps(__m256 x) {
    /* 0.5*x*(1+tanh(0.79788456*(x + 0.044715*x^3))) */
    __m256 x2 = _mm256_mul_ps(x, x);
    __m256 inner = _mm256_fmadd_ps(_mm256_set1_ps(0.044715f), _mm256_mul_ps(x2, x), x);
    inner = _mm256_mul_ps(_mm256_set1_ps(0.79788456f), inner);
    __m256 t = tanh256_ps(inner);
    return _mm256_mul_ps(_mm256_mul_ps(_mm256_set1_ps(0.5f), x),
                         _mm256_add_ps(_mm256_set1_ps(1.0f), t));
}
#endif

void picolm_gelu_f32(float *x, int size) {
    static int mode = -1;
    if (mode < 0) {
        const char *e = getenv("PICOLM_GELU_F32");
        mode = (e && e[0] == '0') ? 0 : 1;   /* 0 = scalar tanhf, 1 = vectorised */
    }
    if (mode) {
#if (defined(PICOLM_AVX512) || defined(PICOLM_AVX2)) && defined(__FMA__)
        int i = 0;
        for (; i + 7 < size; i += 8) {
            _mm256_storeu_ps(x + i, gelu256_ps(_mm256_loadu_ps(x + i)));
        }
        for (; i < size; i++) x[i] = gelu_f32_scalar(x[i]);
        return;
#elif defined(PICOLM_NEON)
        /* NEON: exp via the same 2^n split, 4 lanes at a time */
        int i = 0;
        const float32x4_t one = vdupq_n_f32(1.0f), two = vdupq_n_f32(2.0f);
        for (; i + 3 < size; i += 4) {
            float32x4_t xv = vld1q_f32(x + i);
            float32x4_t x2 = vmulq_f32(xv, xv);
            float32x4_t inner = vfmaq_f32(xv, vdupq_n_f32(0.044715f), vmulq_f32(x2, xv));
            inner = vmulq_f32(vdupq_n_f32(0.79788456f), inner);
            /* exp(2*inner) via 2^n split: exp(z) = 2^n * exp(frac), n = round(z/ln2) */
            float32x4_t z = vmulq_f32(two, inner);
            /* clamp so the 2^n exponent field stays positive (n+127 in [1,254]) */
            z = vminq_f32(vmaxq_f32(z, vdupq_n_f32(-87.0f)), vdupq_n_f32(88.0f));
            float32x4_t nf = vrndnq_f32(vmulq_f32(z, vdupq_n_f32(1.0f / 0.6931471805599453f))); /* round(z/ln2) */
            float32x4_t f = vsubq_f32(z, vmulq_f32(nf, vdupq_n_f32(0.6931471805599453f)));   /* z - n*ln2 */
            float32x4_t q = vdupq_n_f32(1.0f / 120.0f);
            q = vfmaq_f32(vdupq_n_f32(1.0f / 24.0f), q, f);
            q = vfmaq_f32(vdupq_n_f32(1.0f / 6.0f),  q, f);
            q = vfmaq_f32(vdupq_n_f32(0.5f),         q, f);
            q = vfmaq_f32(one,                       q, f);
            float32x4_t e = vfmaq_f32(one, q, f);
            int32x4_t ni = vcvtq_s32_f32(nf);
            int32x4_t ei = vshlq_n_s32(vaddq_s32(ni, vdupq_n_s32(127)), 23);
            e = vmulq_f32(e, vreinterpretq_f32_s32(ei));
            float32x4_t t = vsubq_f32(one, vdivq_f32(two, vaddq_f32(e, one)));
            vst1q_f32(x + i, vmulq_f32(vmulq_f32(vdupq_n_f32(0.5f), xv), vaddq_f32(one, t)));
        }
        for (; i < size; i++) x[i] = gelu_f32_scalar(x[i]);
        return;
#else
        (void)0;
#endif
    }
    for (int i = 0; i < size; i++) x[i] = gelu_f32_scalar(x[i]);
}

void picolm_init_gelu_table(void) {
    for (int i = 0; i < 65536; i++) {
        float f = fp16_to_fp32_lookup(i);
        float g = gelu_f32_scalar(f);
        picolm_gelu_table[i] = fp32_to_fp16(g);
    }
}

void picolm_gelu_table_f32(float *x, int size) {
#ifdef PICOLM_NEON
    int i;
    for (i = 0; i + 3 < size; i += 4) {
        uint16_t t0 = fp32_to_fp16(x[i]);
        uint16_t t1 = fp32_to_fp16(x[i+1]);
        uint16_t t2 = fp32_to_fp16(x[i+2]);
        uint16_t t3 = fp32_to_fp16(x[i+3]);
        x[i]   = fp16_to_fp32_lookup(picolm_gelu_table[t0]);
        x[i+1] = fp16_to_fp32_lookup(picolm_gelu_table[t1]);
        x[i+2] = fp16_to_fp32_lookup(picolm_gelu_table[t2]);
        x[i+3] = fp16_to_fp32_lookup(picolm_gelu_table[t3]);
    }
    for (; i < size; i++) {
        uint16_t t = fp32_to_fp16(x[i]);
        x[i] = fp16_to_fp32_lookup(picolm_gelu_table[t]);
    }
#else
    for (int i = 0; i < size; i++) {
        uint16_t t = fp32_to_fp16(x[i]);
        x[i] = fp16_to_fp32_lookup(picolm_gelu_table[t]);
    }
#endif
}

/* ================================================================
 * Q8_2 block: Q8_0 with int16 row sum for delta-based GEMM.
 * ================================================================ */

/* Quantize 4 rows of F32 to Q8_2_x4 interleaved format.
 * x is row-major with row_stride floats per row.
 * dst has (n/32) block_q8_2_x4 blocks. */
void quantize_mat_q8_2_x4(const float *x, void *dst, int n, int row_stride) {
    int nb = n / 32;
    block_q8_2_x4 *b = (block_q8_2_x4 *)dst;
    const int qk = 32;
    for (int i = 0; i < nb; i++) {
        for (int r = 0; r < 4; r++) {
            const float *x0 = x + r * row_stride + i * qk;
            float am = 0;
            for (int j = 0; j < qk; j++) {
                float v = x0[j];
                if (v > am) am = v;
                else if (-v > am) am = -v;
            }
            float d = am / 127.f;
            if (d == 0.f) d = 1e-30f;
            float id = 1.f / d;
            b[i].d[r] = fp32_to_fp16(d);
            for (int j = 0; j < qk; j++) {
                int vi = (int)(x0[j] * id);
                if (vi > 127) vi = 127;
                else if (vi < -128) vi = -128;
                b[i].qs[r * qk + j] = (int8_t)vi;
            }
        }
    }
}

/* ================================================================
 * IQ2_K plain: single-row 2-bit non-linear quantization
 * GGUF type 137. Ported from llama.cpp iqk_quantize.cpp
 * ================================================================ */

/* Scalar dequantize for IQ2_K plain (single row). */
void dequantize_row_iq2_k(const void *src, float *dst, int n) {
    const block_iq2_k *x = (const block_iq2_k *)src;
    const int nb = n / QK_K;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;
        uint16_t extra = x[i].extra;

        int shift = 0;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            float dl1 = d * ((x[i].scales[ib32] & 0xf) - 8);
            float dl2 = d * ((x[i].scales[ib32] >> 4) - 8);
            const int8_t *values1 = extra & 1 ? iq2nl_values + 4 : iq2nl_values;
            const int8_t *values2 = extra & 2 ? iq2nl_values + 4 : iq2nl_values;
            extra >>= 2;
            for (int j = 0; j < 16; ++j) {
                dst[j + 0]  = dl1 * values1[(qs[j + 0] >> shift) & 3];
                dst[j + 16] = dl2 * values2[(qs[j + 16] >> shift) & 3];
            }
            dst += 32;
            shift += 2;
            if (shift == 8) { qs += 32; shift = 0; }
        }
    }
}

/* IQ2_K plain x Q8_K AVX2 GEMV (declared in sgemm_iq2_k.c) */
extern void vec_dot_iq2_k_q8_k_avx2(const void *vx, const void *wy, int n, float *out);
/* IQ2_K plain x Q8_K ARM NEON GEMV (declared in sgemm_iq2_k.c) */
extern void vec_dot_iq2_k_q8_k_neon(const void *vx, const void *wy, int n, float *out);

float vec_dot_iq2_k_q8_k(const void *vx, const void *wy, int n) {
#if defined(PICOLM_AVX2)
    float result;
    vec_dot_iq2_k_q8_k_avx2(vx, wy, n, &result);
    return result;
#elif defined(PICOLM_NEON)
    float result;
    vec_dot_iq2_k_q8_k_neon(vx, wy, n, &result);
    return result;
#endif
    /* Scalar fallback */
    const block_iq2_k *x = (const block_iq2_k *)vx;
    const block_q8_K *y = (const block_q8_K *)wy;
    const int nb = n / QK_K;

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;
        const int8_t *q8 = y[i].qs;
        uint16_t extra = x[i].extra;
        float q8_scale = y[i].d;
        float sumi = 0.0f;

        int shift = 0;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            float dl1 = d * ((x[i].scales[ib32] & 0xf) - 8);
            float dl2 = d * ((x[i].scales[ib32] >> 4) - 8);
            const int8_t *values1 = extra & 1 ? iq2nl_values + 4 : iq2nl_values;
            const int8_t *values2 = extra & 2 ? iq2nl_values + 4 : iq2nl_values;
            extra >>= 2;
            for (int j = 0; j < 16; ++j) {
                sumi += dl1 * values1[(qs[j + 0] >> shift) & 3] * q8[j + 0];
                sumi += dl2 * values2[(qs[j + 16] >> shift) & 3] * q8[j + 16];
            }
            q8 += 32;
            shift += 2;
            if (shift == 8) { qs += 32; shift = 0; }
        }
        sumf += sumi * q8_scale;
    }
    return sumf;
}

/* ================================================================
 * IQ3_K plain: single-row 3-bit non-linear quantization
 * GGUF type 138. Ported from llama.cpp iqk_quantize.cpp
 * ================================================================ */

/* Scalar reference dequantize for IQ3_K plain (single row). */
void dequantize_row_iq3_k(const void *src, float *dst, int n) {
    const block_iq3_k *x = (const block_iq3_k *)src;
    const int nb = n / QK_K;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;

        uint16_t sh = x[i].scales_h;
        uint16_t extra = x[i].extra;

        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            float dl1 = d * ((2 * (x[i].scales_l[ib32] & 0xf) + 1) * ((sh & 1) ? -1 : 1));
            float dl2 = d * ((2 * (x[i].scales_l[ib32] >> 4) + 1) * ((sh & 2) ? -1 : 1));
            sh >>= 2;
            const int8_t *values1 = extra & 1 ? iq3nl_values + 8 : iq3nl_values;
            const int8_t *values2 = extra & 2 ? iq3nl_values + 8 : iq3nl_values;
            extra >>= 2;
            int shift_l = 2 * (ib32 % 4);
            int shift_h = ib32 % 8;
            for (int j = 0; j < 16; ++j) {
                dst[j + 0]  = dl1 * values1[((qs[j + 0] >> shift_l) & 3) | (((qh[j + 0] >> shift_h) & 1) << 2)];
                dst[j + 16] = dl2 * values2[((qs[j + 16] >> shift_l) & 3) | (((qh[j + 16] >> shift_h) & 1) << 2)];
            }
            dst += 32;
            if (shift_l == 6) qs += 32;
        }
    }
}

/* IQ3_K plain x Q8_K AVX2 GEMV (declared in sgemm_iq3_k.c) */
extern void vec_dot_iq3_k_q8_k_avx2(const void *vx, const void *wy, int n, float *out);
extern void vec_dot_iq3_k_q8_k_neon(const void *vx, const void *wy, int n, float *out);

float vec_dot_iq3_k_q8_k(const void *vx, const void *wy, int n) {
#if defined(PICOLM_AVX2) && defined(__AVX2__) && !defined(PICOLM_FORCE_SCALAR)
    float result;
    vec_dot_iq3_k_q8_k_avx2(vx, wy, n, &result);
    return result;
#elif defined(PICOLM_NEON)
    float result;
    vec_dot_iq3_k_q8_k_neon(vx, wy, n, &result);
    return result;
#else
    /* Scalar fallback */
    const block_iq3_k *x = (const block_iq3_k *)vx;
    const block_q8_K *y = (const block_q8_K *)wy;
    const int nb = n / QK_K;

    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const int8_t *q8 = y[i].qs;
        uint16_t sh = x[i].scales_h;
        uint16_t extra = x[i].extra;
        float q8_scale = y[i].d;
        float sumi = 0.0f;

        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            float dl1 = d * ((2 * (x[i].scales_l[ib32] & 0xf) + 1) * ((sh & 1) ? -1 : 1));
            float dl2 = d * ((2 * (x[i].scales_l[ib32] >> 4) + 1) * ((sh & 2) ? -1 : 1));
            sh >>= 2;
            const int8_t *values1 = extra & 1 ? iq3nl_values + 8 : iq3nl_values;
            const int8_t *values2 = extra & 2 ? iq3nl_values + 8 : iq3nl_values;
            extra >>= 2;
            int shift_l = 2 * (ib32 % 4);
            int shift_h = ib32 % 8;
            for (int j = 0; j < 16; ++j) {
                int idx1 = ((qs[j + 0] >> shift_l) & 3) | (((qh[j + 0] >> shift_h) & 1) << 2);
                int idx2 = ((qs[j + 16] >> shift_l) & 3) | (((qh[j + 16] >> shift_h) & 1) << 2);
                sumi += dl1 * values1[idx1] * q8[j + 0];
                sumi += dl2 * values2[idx2] * q8[j + 16];
            }
            q8 += 32;
            if (shift_l == 6) qs += 32;
        }
        sumf += sumi * q8_scale;
    }
    return sumf;
#endif
}

/* ================================================================
 * IQ2_K_R4: 4-row interleaved 2-bit non-linear quantization
 * GGUF type 337. Ported from llama.cpp iqk_gemm_iqk_quants.cpp
 * ================================================================ */

/* Scalar reference dequantize for a single row from IQ2_K_R4 block. */
void dequantize_row_iq2_k_r4_single(const block_iq2_k_r4 *x, float *dst, int n, int row) {
    const int nblocks = n / QK_K;
    for (int ibl = 0; ibl < nblocks; ibl++) {
        const float d = fp16_to_fp32_lookup(x[ibl].d[row]);
        const uint8_t *ql = x[ibl].qs;
        for (int ib = 0; ib < QK_K / 32; ib++) {
            int is = 8 * ib + row;
            const float dl1 = d * (((x[ibl].scales[is % 32] >> (4 * (is / 32))) & 0xf) - 8);
            int is2 = is + 4;
            const float dl2 = d * (((x[ibl].scales[is2 % 32] >> (4 * (is2 / 32))) & 0xf) - 8);
            const int8_t *values1 = iq2nl_values + (x[ibl].extra[row + 0] & (1 << ib) ? 4 : 0);
            const int8_t *values2 = iq2nl_values + (x[ibl].extra[row + 4] & (1 << ib) ? 4 : 0);
            /* qs layout: 4 bytes per row per sub-block, 8 sub-blocks = 32 bytes per row.
             * Each byte has 4 2-bit values. 4 bytes = 16 values per half.
             * Bytes 0-3: row0, 4-7: row1, 8-11: row2, 12-15: row3 (first half)
             * Bytes 16-19: row0, 20-23: row1, 24-27: row2, 28-31: row3 (second half) */
            for (int i = 0; i < 4; i++) {
                uint8_t b0 = ql[4 * row + i + 0];
                uint8_t b1 = ql[4 * row + i + 16];
                dst[QK_K * ibl + 32 * ib + i +  0] = dl1 * values1[(b0 >> 0) & 3];
                dst[QK_K * ibl + 32 * ib + i +  4] = dl1 * values1[(b0 >> 2) & 3];
                dst[QK_K * ibl + 32 * ib + i +  8] = dl1 * values1[(b0 >> 4) & 3];
                dst[QK_K * ibl + 32 * ib + i + 12] = dl1 * values1[(b0 >> 6) & 3];
                dst[QK_K * ibl + 32 * ib + i + 16] = dl2 * values2[(b1 >> 0) & 3];
                dst[QK_K * ibl + 32 * ib + i + 20] = dl2 * values2[(b1 >> 2) & 3];
                dst[QK_K * ibl + 32 * ib + i + 24] = dl2 * values2[(b1 >> 4) & 3];
                dst[QK_K * ibl + 32 * ib + i + 28] = dl2 * values2[(b1 >> 6) & 3];
            }
            ql += 32;
        }
    }
}

/* ================================================================
 * IQ3_K_R4: 4-row interleaved 3-bit non-linear quantization
 * GGUF type 338. Ported from llama.cpp iqk_gemm_iqk_quants.cpp / iqk_quantize.cpp
 * ================================================================ */

/* Scalar reference dequantize for a single row from IQ3_K_R4 block.
 * n = total values per row (must be multiple of QK_K=256).
 * row = which of the 4 interleaved rows (0..3) to dequantize. */
void dequantize_row_iq3_k_r4_single(const block_iq3_k_r4 *x, float *dst, int n, int row) {
    const int nblocks = n / QK_K;
    for (int ibl = 0; ibl < nblocks; ibl++) {
        const float d = fp16_to_fp32_lookup(x[ibl].d[row]);
        const uint8_t *ql = x[ibl].qs;
        const uint8_t *qh = x[ibl].qh;
        for (int ib = 0; ib < QK_K / 32; ib++) {
            int is = 8 * ib + row;
            const float dl1 = d * (2 * ((x[ibl].scales_l[is % 32] >> (4 * (is / 32))) & 0xf) + 1)
                * ((x[ibl].scales_h[is % 8] >> (is / 8)) & 1 ? -1 : 1);
            int is2 = is + 4;
            const float dl2 = d * (2 * ((x[ibl].scales_l[is2 % 32] >> (4 * (is2 / 32))) & 0xf) + 1)
                * ((x[ibl].scales_h[is2 % 8] >> (is2 / 8)) & 1 ? -1 : 1);
            const int8_t *values1 = iq3nl_values + (x[ibl].extra[row + 0] & (1 << ib) ? 8 : 0);
            const int8_t *values2 = iq3nl_values + (x[ibl].extra[row + 4] & (1 << ib) ? 8 : 0);
            for (int i = 0; i < 4; i++) {
                dst[QK_K * ibl + 32 * ib + i + 0]  = dl1 * values1[((ql[4 * row + i + 0] >> 0) & 3) | ((qh[4 * row + i] << 2) & 4)];
                dst[QK_K * ibl + 32 * ib + i + 4]  = dl1 * values1[((ql[4 * row + i + 0] >> 2) & 3) | ((qh[4 * row + i] << 1) & 4)];
                dst[QK_K * ibl + 32 * ib + i + 8]  = dl1 * values1[((ql[4 * row + i + 0] >> 4) & 3) | ((qh[4 * row + i] << 0) & 4)];
                dst[QK_K * ibl + 32 * ib + i + 12] = dl1 * values1[((ql[4 * row + i + 0] >> 6) & 3) | ((qh[4 * row + i] >> 1) & 4)];
                dst[QK_K * ibl + 32 * ib + i + 16] = dl2 * values2[((ql[4 * row + i + 16] >> 0) & 3) | ((qh[4 * row + i] >> 2) & 4)];
                dst[QK_K * ibl + 32 * ib + i + 20] = dl2 * values2[((ql[4 * row + i + 16] >> 2) & 3) | ((qh[4 * row + i] >> 3) & 4)];
                dst[QK_K * ibl + 32 * ib + i + 24] = dl2 * values2[((ql[4 * row + i + 16] >> 4) & 3) | ((qh[4 * row + i] >> 4) & 4)];
                dst[QK_K * ibl + 32 * ib + i + 28] = dl2 * values2[((ql[4 * row + i + 16] >> 6) & 3) | ((qh[4 * row + i] >> 5) & 4)];
            }
            ql += 32;
            qh += 16;
        }
    }
}

void dequantize_row_iq3_k_r4(const void *src, float *dst, int n) {
    dequantize_row_iq3_k_r4_single((const block_iq3_k_r4 *)src, dst, n, 0);
}

float vec_dot_iq3_k_r4_q8_k(const void *vx, const void *vy, int n) {
    float result;
    vec_dot_iq3_k_r4_q8_k_batch4(vx, vy, n, &result);
    return result;
}

void vec_dot_iq3_k_r4_q8_k_batch4(const void *vx, const void *vy, int n, float *out) {
#if defined(PICOLM_AVX2)
    /* AVX2 path: call the optimized kernel from sgemm_iq3_k_r4.c */
    vec_dot_iq3_k_r4_q8_k_avx2(vx, vy, n, out, 4);
#elif defined(PICOLM_NEON) && !defined(PICOLM_FORCE_SCALAR)
    /* The fused *_neon R4 kernel does not agree with its own dequantizer
     * (measured 1e2-1e3 error on random blocks; dequant+F32 matches vec_dot
     * on known-good types to ~1e-4). Use the verified dequant path until
     * that kernel is fixed. */
    vec_dot_r4_q8_k_dequant_ref(vx, vy, n, out, 4,
        (void (*)(const void *, float *, int, int))dequantize_row_iq3_k_r4_single,
        sizeof(block_iq3_k_r4));
#else
    /* Scalar fallback: dequantize each row, F32 dot with dequantized Q8_K activations */
    {
        float *w_tmp = (float *)malloc((size_t)n * sizeof(float));
        float *a_tmp = (float *)malloc((size_t)n * sizeof(float));
        if (w_tmp && a_tmp) {
            /* Dequantize Q8_K activations once: x = qs * d */
            for (int i = 0; i < n; i++) {
                int ib = i / 256;
                int io = i % 256;
                const block_q8_K *blk = ((const block_q8_K *)vy) + ib;
                a_tmp[i] = (float)blk->qs[io] * blk->d;
            }
            for (int r = 0; r < 4; r++) {
                dequantize_row_iq3_k_r4_single((const block_iq3_k_r4 *)vx, w_tmp, n, r);
                out[r] = vec_dot_f32_f32(w_tmp, a_tmp, n);
            }
        } else {
            memset(out, 0, 4 * sizeof(float));
        }
        free(w_tmp);
        free(a_tmp);
    }
#endif
}

/* ================================================================
 * IQ4_K plain: single-row 4-bit non-linear quantization
 * GGUF type 139. Ported from llama.cpp iqk_quantize.cpp
 * ================================================================ */

/* Scalar reference dequantize for IQ4_K plain (single row). */
void dequantize_row_iq4_k(const void *src, float *dst, int n) {
    const block_iq4_k *x = (const block_iq4_k *)src;
    const int nb = n / QK_K;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;
        uint16_t extra = x[i].extra;

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const uint8_t sh = x[i].scales_h[ib/2] >> (4 * (ib%2));
            const float dl1 = d * (((x[i].scales_l[ib] & 0xf) | ((sh << 4) & 0x30)) - 32);
            const float dl2 = d * (((x[i].scales_l[ib] >> 4) | ((sh << 2) & 0x30)) - 32);
            const int8_t *values1 = extra & 1 ? iq4k_values + 16 : iq4k_values;
            const int8_t *values2 = extra & 2 ? iq4k_values + 16 : iq4k_values;
            extra >>= 2;
            for (int j = 0; j < 16; ++j) {
                dst[j + 0]  = dl1 * values1[qs[j] & 0xf];
                dst[j + 16] = dl2 * values2[qs[j] >> 4];
            }
            dst += 32;
            qs += 16;
        }
    }
}

extern void vec_dot_iq4_k_q8_k_avx2(const void *vx, const void *wy, int n, float *out);
extern void vec_dot_iq4_k_q8_k_neon(const void *vx, const void *wy, int n, float *out);

/* IQ4_K plain x Q8_K dispatcher */
float vec_dot_iq4_k_q8_k(const void *vx, const void *wy, int n) {
#if defined(PICOLM_AVX2)
    float result;
    vec_dot_iq4_k_q8_k_avx2(vx, wy, n, &result);
    return result;
#elif defined(PICOLM_NEON)
    float result;
    vec_dot_iq4_k_q8_k_neon(vx, wy, n, &result);
    return result;
#else
    /* Scalar fallback */
    const block_iq4_k *x = (const block_iq4_k *)vx;
    const block_q8_K *y = (const block_q8_K *)wy;
    const int nb = n / QK_K;

    float sumf = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d = fp16_to_fp32_lookup(x[ibl].d);
        const uint8_t *qs = x[ibl].qs;
        const int8_t *q8 = y[ibl].qs;
        uint16_t extra = x[ibl].extra;
        float q8_scale = y[ibl].d;
        float sumi = 0.0f;

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const uint8_t sh = x[ibl].scales_h[ib/2] >> (4 * (ib%2));
            const float dl1 = d * (((x[ibl].scales_l[ib] & 0xf) | ((sh << 4) & 0x30)) - 32);
            const float dl2 = d * (((x[ibl].scales_l[ib] >> 4) | ((sh << 2) & 0x30)) - 32);
            const int8_t *values1 = extra & 1 ? iq4k_values + 16 : iq4k_values;
            const int8_t *values2 = extra & 2 ? iq4k_values + 16 : iq4k_values;
            extra >>= 2;
            for (int j = 0; j < 16; ++j) {
                sumi += dl1 * values1[qs[j] & 0xf] * q8[j];
                sumi += dl2 * values2[qs[j] >> 4] * q8[j + 16];
            }
            q8 += 32;
            qs += 16;
        }
        sumf += sumi * q8_scale;
    }
    return sumf;
#endif
}

/* ================================================================
 * IQ4_K_R4: 4-row interleaved IQ4_K
 * GGUF type 339. Ported from llama.cpp iqk_quantize.cpp
 * ================================================================ */

void dequantize_row_iq4_k_r4_single(const block_iq4_k_r4 *x, float *dst, int n, int row) {
    const int n_per_row = n;  /* n is already per-row for R4 types */
    const int nblock = n_per_row / QK_K;

    for (int ibl = 0; ibl < nblock; ++ibl) {
        const float d = fp16_to_fp32_lookup(x[ibl].d[row]);
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            int is = 8 * ib + row;
            float dl1 = d * ((((x[ibl].scales_l[is % 32] >> (4 * (is / 32))) & 0xf) |
                              (((x[ibl].scales_h[is % 16] >> (2 * (is / 16))) & 3) << 4)) - 32);
            is += 4;
            float dl2 = d * ((((x[ibl].scales_l[is % 32] >> (4 * (is / 32))) & 0xf) |
                              (((x[ibl].scales_h[is % 16] >> (2 * (is / 16))) & 3) << 4)) - 32);
            const int8_t *values1 = iq4k_values + (x[ibl].extra[row + 0] & (1 << ib) ? 16 : 0);
            const int8_t *values2 = iq4k_values + (x[ibl].extra[row + 4] & (1 << ib) ? 16 : 0);
            for (int i = 0; i < 4; ++i) {
                dst[QK_K * ibl + 32 * ib + i +  0] = dl1 * values1[x[ibl].qs[64 * ib + 4 * row + i +  0] & 0xf];
                dst[QK_K * ibl + 32 * ib + i +  8] = dl1 * values1[x[ibl].qs[64 * ib + 4 * row + i +  0] >>  4];
                dst[QK_K * ibl + 32 * ib + i + 16] = dl2 * values2[x[ibl].qs[64 * ib + 4 * row + i + 16] & 0xf];
                dst[QK_K * ibl + 32 * ib + i + 24] = dl2 * values2[x[ibl].qs[64 * ib + 4 * row + i + 16] >>  4];
                dst[QK_K * ibl + 32 * ib + i +  4] = dl1 * values1[x[ibl].qs[64 * ib + 4 * row + i + 32] & 0xf];
                dst[QK_K * ibl + 32 * ib + i + 12] = dl1 * values1[x[ibl].qs[64 * ib + 4 * row + i + 32] >>  4];
                dst[QK_K * ibl + 32 * ib + i + 20] = dl2 * values2[x[ibl].qs[64 * ib + 4 * row + i + 48] & 0xf];
                dst[QK_K * ibl + 32 * ib + i + 28] = dl2 * values2[x[ibl].qs[64 * ib + 4 * row + i + 48] >>  4];
            }
        }
    }
}

void dequantize_row_iq4_k_r4(const void *src, float *dst, int n) {
    dequantize_row_iq4_k_r4_single((const block_iq4_k_r4 *)src, dst, n, 0);
}

/* ================================================================
 * IQ5_K_R4: 4-row interleaved IQ5_K
 * GGUF type 340. Ported from ik_llama.cpp iqk_quantize.cpp
 * dequantize_row_iq5_k_r4 (single-row extraction).
 * ================================================================ */
void dequantize_row_iq5_k_r4_single(const block_iq5_k_r4 *x, float *dst, int n, int row) {
    const int nblock = n / QK_K;
    for (int ibl = 0; ibl < nblock; ++ibl) {
        const float d = fp16_to_fp32_lookup(x[ibl].d[row]);
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            int is = 8 * ib + row;
            float dl1 = d * ((((x[ibl].scales_l[is % 32] >> (4 * (is / 32))) & 0xf) |
                              (((x[ibl].scales_h[is % 16] >> (2 * (is / 16))) & 3) << 4)) - 32);
            is += 4;
            float dl2 = d * ((((x[ibl].scales_l[is % 32] >> (4 * (is / 32))) & 0xf) |
                              (((x[ibl].scales_h[is % 16] >> (2 * (is / 16))) & 3) << 4)) - 32);
            const int8_t *values1 = iq5nl_values + (x[ibl].extra[row + 0] & (1 << ib) ? 32 : 0);
            const int8_t *values2 = iq5nl_values + (x[ibl].extra[row + 4] & (1 << ib) ? 32 : 0);
            for (int i = 0; i < 4; ++i) {
                dst[QK_K * ibl + 32 * ib + i +  0] = dl1 * values1[(x[ibl].qs[64 * ib + 4 * row + i +  0] & 0xf) | (((x[ibl].qh[16 * ib + 4 * row + i] >> 0) & 1) << 4)];
                dst[QK_K * ibl + 32 * ib + i +  8] = dl1 * values1[(x[ibl].qs[64 * ib + 4 * row + i +  0] >>  4) | (((x[ibl].qh[16 * ib + 4 * row + i] >> 1) & 1) << 4)];
                dst[QK_K * ibl + 32 * ib + i + 16] = dl2 * values2[(x[ibl].qs[64 * ib + 4 * row + i + 16] & 0xf) | (((x[ibl].qh[16 * ib + 4 * row + i] >> 2) & 1) << 4)];
                dst[QK_K * ibl + 32 * ib + i + 24] = dl2 * values2[(x[ibl].qs[64 * ib + 4 * row + i + 16] >>  4) | (((x[ibl].qh[16 * ib + 4 * row + i] >> 3) & 1) << 4)];
                dst[QK_K * ibl + 32 * ib + i +  4] = dl1 * values1[(x[ibl].qs[64 * ib + 4 * row + i + 32] & 0xf) | (((x[ibl].qh[16 * ib + 4 * row + i] >> 4) & 1) << 4)];
                dst[QK_K * ibl + 32 * ib + i + 12] = dl1 * values1[(x[ibl].qs[64 * ib + 4 * row + i + 32] >>  4) | (((x[ibl].qh[16 * ib + 4 * row + i] >> 5) & 1) << 4)];
                dst[QK_K * ibl + 32 * ib + i + 20] = dl2 * values2[(x[ibl].qs[64 * ib + 4 * row + i + 48] & 0xf) | (((x[ibl].qh[16 * ib + 4 * row + i] >> 6) & 1) << 4)];
                dst[QK_K * ibl + 32 * ib + i + 28] = dl2 * values2[(x[ibl].qs[64 * ib + 4 * row + i + 48] >>  4) | (((x[ibl].qh[16 * ib + 4 * row + i] >> 7) & 1) << 4)];
            }
        }
    }
}

void dequantize_row_iq5_k_r4(const void *src, float *dst, int n) {
    dequantize_row_iq5_k_r4_single((const block_iq5_k_r4 *)src, dst, n, 0);
}

/* IQ4_K_R4 x Q8_K scalar vec_dot (single row) */
float vec_dot_iq4_k_r4_q8_k(const void *vx, const void *vy, int n) {
    const block_iq4_k_r4 *x = (const block_iq4_k_r4 *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nblock = n / QK_K;

    float sumf = 0.0f;
    for (int ibl = 0; ibl < nblock; ++ibl) {
        const float d = fp16_to_fp32_lookup(x[ibl].d[0]);
        const int8_t *q8 = y[ibl].qs;
        float q8_scale = y[ibl].d;
        float sumi = 0.0f;

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            int is = 8 * ib;  /* row 0 */
            float dl1 = d * ((((x[ibl].scales_l[is % 32] >> (4 * (is / 32))) & 0xf) |
                              (((x[ibl].scales_h[is % 16] >> (2 * (is / 16))) & 3) << 4)) - 32);
            is += 4;
            float dl2 = d * ((((x[ibl].scales_l[is % 32] >> (4 * (is / 32))) & 0xf) |
                              (((x[ibl].scales_h[is % 16] >> (2 * (is / 16))) & 3) << 4)) - 32);
            const int8_t *values1 = iq4k_values + (x[ibl].extra[0] & (1 << ib) ? 16 : 0);
            const int8_t *values2 = iq4k_values + (x[ibl].extra[4] & (1 << ib) ? 16 : 0);
            for (int i = 0; i < 4; ++i) {
                sumi += dl1 * values1[x[ibl].qs[64 * ib + i + 0] & 0xf] * q8[i + 0];
                sumi += dl1 * values1[x[ibl].qs[64 * ib + i + 0] >> 4] * q8[i + 8];
                sumi += dl2 * values2[x[ibl].qs[64 * ib + i + 16] & 0xf] * q8[i + 16];
                sumi += dl2 * values2[x[ibl].qs[64 * ib + i + 16] >> 4] * q8[i + 24];
                sumi += dl1 * values1[x[ibl].qs[64 * ib + i + 32] & 0xf] * q8[i + 4];
                sumi += dl1 * values1[x[ibl].qs[64 * ib + i + 32] >> 4] * q8[i + 12];
                sumi += dl2 * values2[x[ibl].qs[64 * ib + i + 48] & 0xf] * q8[i + 20];
                sumi += dl2 * values2[x[ibl].qs[64 * ib + i + 48] >> 4] * q8[i + 28];
            }
            q8 += 32;
        }
        sumf += sumi * q8_scale;
    }
    return sumf;
}

/* vec_dot_iq4_k_r4_q8_k_avx2 declared in sgemm_iq4_k.c */
extern void vec_dot_iq4_k_r4_q8_k_avx2(const void *vx, const void *wy, int n, float *out, int nrows);

/* ================================================================
 * IQ6_K (GGUF type 141): 6-bit non-linear quant, 212-byte blocks.
 *
 * Layout per block (256 values):
 *   d:       FP16 global scale
 *   extra:   uint16_t, 1 sign bit per 64-value subblock (4 subblocks)
 *   scales:  int8_t[16], signed per-subblock scales (4 per subblock)
 *   qs:      128 bytes, 4-bit low values (2 per byte)
 *   qh:      64 bytes, 2-bit high values (4 per byte)
 *
 * Dequantized value = d * scales[4*ib64+j] * (lut[q6] - 128 + m)
 * where lut[] is the 64-entry iq6nl table (uint8, offset by 128),
 * q6 = 4-bit low | 2-bit high << 4, and m is the subblock sign bit.
 * ================================================================ */

const uint8_t iq6nl_lut[64] = {
       1,    7,   13,   19,   24,   30,   35,   40,   44,   49,   54,   58,   62,   66,   70,   74,
      77,   81,   84,   88,   91,   94,   97,  100,  103,  106,  109,  112,  115,  117,  120,  123,
     126,  128,  131,  134,  137,  140,  142,  145,  148,  151,  155,  158,  161,  164,  168,  172,
     175,  179,  183,  187,  191,  196,  200,  205,  210,  215,  220,  226,  231,  237,  243,  249,
};

void dequantize_row_iq6_k(const void *src, float *dst, int n) {
    const block_iq6_k *x = (const block_iq6_k *)src;
    const int nb = n / QK_K;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const int8_t *sl = x[i].scales;
        uint16_t extra = x[i].extra;

        int shift = 0;
        for (int ib64 = 0; ib64 < QK_K / 64; ++ib64) {
            float dl[4];
            float m[4];
            for (int j = 0; j < 4; j++) {
                dl[j] = d * sl[4*ib64 + j];
                m[j] = (extra >> j) & 1;
            }
            for (int j = 0; j < 16; ++j) {
                int q1 = ((qs[j+ 0] & 0xf) | (((qh[j+ 0] >> shift) & 0x03) << 4));
                int q2 = ((qs[j+16] & 0xf) | (((qh[j+16] >> shift) & 0x03) << 4));
                int q3 = ((qs[j+ 0] >>  4) | (((qh[j+ 0] >> shift) & 0x0c) << 2));
                int q4 = ((qs[j+16] >>  4) | (((qh[j+16] >> shift) & 0x0c) << 2));
                dst[j+ 0] = dl[0] * (iq6nl_lut[q1] - 128 + m[0]);
                dst[j+16] = dl[1] * (iq6nl_lut[q2] - 128 + m[1]);
                dst[j+32] = dl[2] * (iq6nl_lut[q3] - 128 + m[2]);
                dst[j+48] = dl[3] * (iq6nl_lut[q4] - 128 + m[3]);
            }
            dst += 64;
            qs += 32;
            extra >>= 4;
            shift += 4;
            if (shift == 8) { qh += 32; shift = 0; }
        }
    }
}

/* ================================================================
 * IQ5_K plain: single-row 5-bit non-linear quantization
 * GGUF type 140. Ported from ik_llama.cpp iqk/iqk_quantize.cpp
 * (dequantize_row_iq5_k / vec_dot_iq5_k_q8_k / quantize_row_iq5_k_impl,
 * scalar branches only).
 * ================================================================ */

/* Scalar reference dequantize for IQ5_K plain (single row). */
void dequantize_row_iq5_k(const void *src, float *dst, int n) {
    const block_iq5_k *x = (const block_iq5_k *)src;
    const int nb = n / QK_K;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const uint8_t *sl = x[i].scales_l;
        const uint8_t *sh = x[i].scales_h;
        uint16_t extra = x[i].extra;

        int shift = 0;
        for (int ib64 = 0; ib64 < QK_K / 64; ++ib64) {
            float dl1 = d * (((sl[2*ib64+0] & 0xf) | ((sh[ib64] << 4) & 0x30)) - 32);
            float dl2 = d * (((sl[2*ib64+0] >>  4) | ((sh[ib64] << 2) & 0x30)) - 32);
            float dl3 = d * (((sl[2*ib64+1] & 0xf) | ((sh[ib64] >> 0) & 0x30)) - 32);
            float dl4 = d * (((sl[2*ib64+1] >>  4) | ((sh[ib64] >> 2) & 0x30)) - 32);
            const int8_t *values1 = iq5nl_values + ((extra & 1) << 5);
            const int8_t *values2 = iq5nl_values + ((extra & 2) << 4);
            const int8_t *values3 = iq5nl_values + ((extra & 4) << 3);
            const int8_t *values4 = iq5nl_values + ((extra & 8) << 2);
            for (int j = 0; j < 16; ++j) {
                dst[j+ 0] = dl1 * values1[(qs[j+ 0] & 0xf) | (((qh[j+ 0] >> shift) & 1) << 4)];
                dst[j+16] = dl2 * values2[(qs[j+16] & 0xf) | (((qh[j+16] >> shift) & 1) << 4)];
                dst[j+32] = dl3 * values3[(qs[j+ 0] >>  4) | (((qh[j+ 0] >> shift) & 2) << 3)];
                dst[j+48] = dl4 * values4[(qs[j+16] >>  4) | (((qh[j+16] >> shift) & 2) << 3)];
            }
            dst += 64;
            qs += 32;
            extra >>= 4;
            shift += 2;
            if (shift == 8) { qh += 32; shift = 0; }
        }
    }
}

extern void vec_dot_iq5_k_q8_k_avx2(const void *vx, const void *wy, int n, float *out);
extern void vec_dot_iq5_k_q8_k_avx512(const void *vx, const void *wy, int n, float *out);
extern void vec_dot_iq5_k_q8_k_neon(const void *vx, const void *wy, int n, float *out);

/* IQ5_K plain x Q8_K dispatcher. The SIMD kernels live in sgemm_iq5_k.c;
 * until they are built the scalar path below is used everywhere. */
float vec_dot_iq5_k_q8_k(const void *vx, const void *wy, int n) {
#if defined(PICOLM_AVX512) && defined(__AVX512F__) && !defined(PICOLM_FORCE_SCALAR)
    float result;
    vec_dot_iq5_k_q8_k_avx512(vx, wy, n, &result);
    return result;
#elif defined(PICOLM_AVX2) && defined(__AVX2__) && !defined(PICOLM_FORCE_SCALAR)
    float result;
    vec_dot_iq5_k_q8_k_avx2(vx, wy, n, &result);
    return result;
#elif defined(PICOLM_NEON) && !defined(PICOLM_FORCE_SCALAR)
    float result;
    vec_dot_iq5_k_q8_k_neon(vx, wy, n, &result);
    return result;
#else
    /* Scalar reference (ik_llama vec_dot_iq5_k_q8_k, scalar branch). */
    const block_iq5_k *x = (const block_iq5_k *)vx;
    const block_q8_K *y = (const block_q8_K *)wy;
    const int nb = n / QK_K;

    float sumf = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d = fp16_to_fp32_lookup(x[ibl].d) * y[ibl].d;
        const uint8_t *qs = x[ibl].qs;
        const uint8_t *qh = x[ibl].qh;
        const uint8_t *sl = x[ibl].scales_l;
        const uint8_t *sh = x[ibl].scales_h;
        const int8_t *q8 = y[ibl].qs;
        uint16_t extra = x[ibl].extra;

        int shift = 0;
        int sumb = 0;
        for (int ib64 = 0; ib64 < QK_K / 64; ++ib64) {
            int dl1 = (((sl[2*ib64+0] & 0xf) | ((sh[ib64] << 4) & 0x30)) - 32);
            int dl2 = (((sl[2*ib64+0] >>  4) | ((sh[ib64] << 2) & 0x30)) - 32);
            int dl3 = (((sl[2*ib64+1] & 0xf) | ((sh[ib64] >> 0) & 0x30)) - 32);
            int dl4 = (((sl[2*ib64+1] >>  4) | ((sh[ib64] >> 2) & 0x30)) - 32);
            const int8_t *values1 = iq5nl_values + ((extra & 1) << 5);
            const int8_t *values2 = iq5nl_values + ((extra & 2) << 4);
            const int8_t *values3 = iq5nl_values + ((extra & 4) << 3);
            const int8_t *values4 = iq5nl_values + ((extra & 8) << 2);
            int sumi1 = 0, sumi2 = 0, sumi3 = 0, sumi4 = 0;
            for (int j = 0; j < 16; ++j) {
                sumi1 += q8[j+ 0] * values1[(qs[j+ 0] & 0xf) | (((qh[j+ 0] >> shift) & 1) << 4)];
                sumi2 += q8[j+16] * values2[(qs[j+16] & 0xf) | (((qh[j+16] >> shift) & 1) << 4)];
                sumi3 += q8[j+32] * values3[(qs[j+ 0] >>  4) | (((qh[j+ 0] >> shift) & 2) << 3)];
                sumi4 += q8[j+48] * values4[(qs[j+16] >>  4) | (((qh[j+16] >> shift) & 2) << 3)];
            }
            sumb += dl1 * sumi1 + dl2 * sumi2 + dl3 * sumi3 + dl4 * sumi4;
            q8 += 64;
            qs += 32;
            extra >>= 4;
            shift += 2;
            if (shift == 8) { qh += 32; shift = 0; }
        }
        sumf += d * (float)sumb;
    }
    return sumf;
#endif
}

/* Nearest integer to x (ik_llama nearest_int). */
static int iq5_nearest_int(float x) { return (int)floorf(x + 0.5f); }

/* ik_llama best_index_iq5nl: index into a 32-entry LUT half (values[]).
 * Ported with the iq5nl_index table from iqk_quantize.cpp. */
static const int8_t iq5nl_index[248] = {
     0,  0,  0,  0,  0,  0, 32,  1,  1,  1,  1,  1,  1,  1,  1,  1, 33, 33,  2,  2,  2,  2,  2,  2,  2,  2,  2, 34, 34,  3,  3,
     3,  3,  3,  3,  3,  3, 35, 35,  4,  4,  4,  4,  4,  4,  4, 36, 36,  5,  5,  5,  5,  5,  5,  5, 37, 37,  6,  6,  6,  6,  6,  6,
     6, 38,  7,  7,  7,  7,  7,  7, 39, 39,  8,  8,  8,  8,  8, 40, 40,  9,  9,  9,  9,  9, 41, 41, 10, 10, 10, 10, 10, 42, 11, 11,
    11, 11, 11, 43, 12, 12, 12, 12, 12, 44, 13, 13, 13, 13, 13, 45, 14, 14, 14, 14, 14, 46, 15, 15, 15, 15, 47, 47, 16, 16, 16, 16,
    48, 17, 17, 17, 17, 17, 49, 18, 18, 18, 18, 18, 50, 19, 19, 19, 19, 19, 51, 20, 20, 20, 20, 20, 52, 21, 21, 21, 21, 21, 53, 53,
    22, 22, 22, 22, 22, 54, 54, 23, 23, 23, 23, 23, 23, 55, 24, 24, 24, 24, 24, 24, 24, 56, 25, 25, 25, 25, 25, 25, 25, 57, 57, 26,
    26, 26, 26, 26, 26, 26, 58, 58, 27, 27, 27, 27, 27, 27, 27, 27, 59, 28, 28, 28, 28, 28, 28, 28, 28, 28, 60, 29, 29, 29, 29, 29,
    29, 29, 29, 29, 29, 61, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 30, 62, 31, 31, 31, 31, 31, 31
};
static int iq5_best_index(const int8_t *values, float x) {
    int ix = (int)x - values[0];
    if (ix < 0 || ix >= 247) return ix < 0 ? 0 : 31;
    ix = iq5nl_index[ix];
    return ix < 32 ? ix : (x - values[ix-32] < values[ix-31] - x ? ix-32 : ix-31);
}

/* Quantize f32 row(s) to IQ5_K (scalar port of ik_llama quantize_row_iq5_k_impl,
 * scalar branch; no imatrix). n must be a multiple of QK_K. */
void quantize_row_iq5_k(const float *x, void *vy, int n) {
    const int ntry = 5;
    block_iq5_k *y = (block_iq5_k *)vy;
    float scales[QK_K / 16];
    float weight[16];
    const int8_t *shifted_values = iq5nl_values + 32;

    for (int ibl = 0; ibl < n / QK_K; ++ibl) {
        memset(&y[ibl], 0, sizeof(block_iq5_k));
        const float *xbl = x + ibl * QK_K;
        float sumx2 = 0;
        for (int j = 0; j < QK_K; ++j) sumx2 += xbl[j] * xbl[j];
        const float sigma2 = 2 * sumx2 / QK_K;
        float max_scale = 0, max_abs_scale = 0;
        uint16_t extra = 0;

        for (int ib = 0; ib < QK_K / 16; ++ib) {
            const float *xb = xbl + 16 * ib;
            for (int j = 0; j < 16; ++j) weight[j] = 0.25f * sigma2 + xb[j] * xb[j];
            float amax = 0, max = 0;
            for (int j = 0; j < 16; ++j) {
                float ax = fabsf(xb[j]);
                if (ax > amax) { amax = ax; max = xb[j]; }
            }
            if (amax < 1e-16f) { scales[ib] = 0; continue; }
            float d = ntry > 0 ? -max / iq5nl_values[0] : max / iq5nl_values[0];
            float id = 1 / d;
            float sumqx_p = 0, sumq2_p = 0, sumqx_m = 0, sumq2_m = 0;
            for (int j = 0; j < 16; ++j) {
                float w = weight[j], al = id * xb[j];
                float q = iq5nl_values[iq5_best_index(iq5nl_values, al)];
                sumqx_p += w * q * xb[j]; sumq2_p += w * q * q;
                q = iq5nl_values[iq5_best_index(iq5nl_values, -al)];
                sumqx_m += w * q * xb[j]; sumq2_m += w * q * q;
            }
            d = sumqx_p / sumq2_p;
            float best = d * sumqx_p;
            if (sumq2_m > 0 && sumqx_m * sumqx_m > best * sumq2_m) {
                d = sumqx_m / sumq2_m; best = d * sumqx_m;
            }
            bool is_shifted = false;
            for (int itry = -ntry; itry <= ntry; ++itry) {
                id = (itry * 1.f + iq5nl_values[0]) / max;
                sumqx_p = sumq2_p = sumqx_m = sumq2_m = 0;
                for (int j = 0; j < 16; ++j) {
                    float w = weight[j], al = id * xb[j];
                    float q = iq5nl_values[iq5_best_index(iq5nl_values, al)];
                    sumqx_p += w * q * xb[j]; sumq2_p += w * q * q;
                    q = iq5nl_values[iq5_best_index(iq5nl_values, -al)];
                    sumqx_m += w * q * xb[j]; sumq2_m += w * q * q;
                }
                if (sumq2_p > 0 && sumqx_p * sumqx_p > best * sumq2_p) {
                    d = sumqx_p / sumq2_p; best = d * sumqx_p; is_shifted = false;
                }
                if (sumq2_m > 0 && sumqx_m * sumqx_m > best * sumq2_m) {
                    d = sumqx_m / sumq2_m; best = d * sumqx_m; is_shifted = false;
                }
                id = (itry * 1.f + shifted_values[0]) / max;
                sumqx_p = sumq2_p = sumqx_m = sumq2_m = 0;
                for (int j = 0; j < 16; ++j) {
                    float w = weight[j], al = id * xb[j];
                    float q = shifted_values[iq5_best_index(shifted_values, al)];
                    sumqx_p += w * q * xb[j]; sumq2_p += w * q * q;
                    q = shifted_values[iq5_best_index(shifted_values, -al)];
                    sumqx_m += w * q * xb[j]; sumq2_m += w * q * q;
                }
                if (sumq2_p > 0 && sumqx_p * sumqx_p > best * sumq2_p) {
                    d = sumqx_p / sumq2_p; best = d * sumqx_p; is_shifted = true;
                }
                if (sumq2_m > 0 && sumqx_m * sumqx_m > best * sumq2_m) {
                    d = sumqx_m / sumq2_m; best = d * sumqx_m; is_shifted = true;
                }
            }
            if (d) {
                const int8_t *bv = is_shifted ? shifted_values : iq5nl_values;
                float sumqx = 0, sumq2 = 0;
                id = 1 / d;
                for (int j = 0; j < 16; ++j) {
                    float w = weight[j], al = id * xb[j];
                    float q = bv[iq5_best_index(bv, al)];
                    sumqx += w * q * xb[j]; sumq2 += w * q * q;
                }
                if (sumq2 > 0) d = sumqx / sumq2;
            }
            scales[ib] = d;
            if (is_shifted) extra |= (uint16_t)(1u << ib);
            float abs_scale = fabsf(scales[ib]);
            if (abs_scale > max_abs_scale) { max_abs_scale = abs_scale; max_scale = scales[ib]; }
        }

        if (!max_abs_scale) continue;
        float d = -max_scale / 32;
        y[ibl].d = fp32_to_fp16(d);
        y[ibl].extra = extra;
        float id = 1 / d;
        float sumqx = 0, sumq2 = 0;
        for (int ib = 0; ib < QK_K / 16; ++ib) {
            int ls = iq5_nearest_int(id * scales[ib]);
            ls = ls < -32 ? -32 : (ls > 31 ? 31 : ls);
            int uls = ls + 32;
            y[ibl].scales_l[ib / 2] |= (uint8_t)((uls & 0xf) << (4 * (ib % 2)));
            y[ibl].scales_h[ib / 4] |= (uint8_t)(((uls >> 4) << (2 * (ib % 4))));
            float dl = d * ls;
            if (dl) {
                const int8_t *bv = (extra & (1u << ib)) ? shifted_values : iq5nl_values;
                const float *xb = xbl + 16 * ib;
                for (int j = 0; j < 16; ++j) weight[j] = 0.25f * sigma2 + xb[j] * xb[j];
                float idl = 1 / dl;
                int ib32 = ib / 2;
                int offset = 16 * (ib % 2);
                uint8_t *qs = y[ibl].qs + 32 * (ib32 / 2) + offset;
                uint8_t *qh = y[ibl].qh + 32 * (ib32 / 8) + offset;
                for (int j = 0; j < 16; ++j) {
                    int ibest = iq5_best_index(bv, idl * xb[j]);
                    qs[j] |= (uint8_t)((ibest & 0xf) << (4 * (ib32 % 2)));
                    qh[j] |= (uint8_t)(((ibest >> 4) << (ib32 % 8)));
                    float w = weight[j];
                    float q = bv[ibest] * ls;
                    sumqx += w * q * xb[j];
                    sumq2 += w * q * q;
                }
            }
        }
        if (sumq2 > 0) y[ibl].d = fp32_to_fp16(sumqx / sumq2);
    }
}

/* IQ6_K x Q8_K AVX2 GEMV (implemented in sgemm_iq6_k.c). */
extern void vec_dot_iq6_k_q8_k_avx2(const void *vx, const void *wy, int n, float *out);

/* IQ6_K x Q8_K scalar vec_dot (reference implementation). */
float vec_dot_iq6_k_q8_k(const void *vx, const void *wy, int n) {
    /* The VNNI variant does 16 scalar float fixups per block and measured ~2x slower than the
     * AVX2 dot (L2-resident, k=4096), which showed up as slower decode in AVX-512 builds.
     * Opt back in with -DPICOLM_IQ6K_PREFER_VNNI. */
#if defined(PICOLM_VNNI) && defined(PICOLM_IQ6K_PREFER_VNNI) && !defined(PICOLM_FORCE_SCALAR)
    float result;
    vec_dot_iq6_k_q8_k_vnni(vx, wy, n, &result);
    return result;
#elif defined(PICOLM_AVX2) && defined(__AVX2__) && !defined(PICOLM_FORCE_SCALAR)
    float result;
    vec_dot_iq6_k_q8_k_avx2(vx, wy, n, &result);
    return result;
#elif defined(PICOLM_NEON) && !defined(PICOLM_FORCE_SCALAR)
    float result;
    vec_dot_iq6_k_q8_k_neon(vx, wy, n, &result);
    return result;
#else
    const block_iq6_k *x = (const block_iq6_k *)vx;
    const block_q8_K *y = (const block_q8_K *)wy;
    const int nb = n / QK_K;

    float sumf = 0.0f;
    for (int ibl = 0; ibl < nb; ++ibl) {
        const float d = fp16_to_fp32(x[ibl].d);
        const uint8_t *qs = x[ibl].qs;
        const uint8_t *qh = x[ibl].qh;
        const int8_t *sl = x[ibl].scales;
        uint16_t extra = x[ibl].extra;
        const int8_t *q8 = y[ibl].qs;
        const float q8_scale = y[ibl].d;

        int shift = 0;
        for (int ib64 = 0; ib64 < QK_K / 64; ++ib64) {
            int32_t s[4] = {0, 0, 0, 0};
            int8_t mn[4];
            for (int j = 0; j < 4; j++) {
                mn[j] = (extra >> j) & 1;
            }
            for (int j = 0; j < 16; ++j) {
                int q1 = ((qs[j+ 0] & 0xf) | (((qh[j+ 0] >> shift) & 0x03) << 4));
                int q2 = ((qs[j+16] & 0xf) | (((qh[j+16] >> shift) & 0x03) << 4));
                int q3 = ((qs[j+ 0] >>  4) | (((qh[j+ 0] >> shift) & 0x0c) << 2));
                int q4 = ((qs[j+16] >>  4) | (((qh[j+16] >> shift) & 0x0c) << 2));
                s[0] += (iq6nl_lut[q1] - 128 + mn[0]) * q8[j+ 0];
                s[1] += (iq6nl_lut[q2] - 128 + mn[1]) * q8[j+16];
                s[2] += (iq6nl_lut[q3] - 128 + mn[2]) * q8[j+32];
                s[3] += (iq6nl_lut[q4] - 128 + mn[3]) * q8[j+48];
            }
            /* Apply per-group scale: d * sl[g], then accumulate.
             * q8_scale applied once per block at the end. */
            sumf += (float)s[0] * d * sl[4*ib64] * q8_scale;
            sumf += (float)s[1] * d * sl[4*ib64+1] * q8_scale;
            sumf += (float)s[2] * d * sl[4*ib64+2] * q8_scale;
            sumf += (float)s[3] * d * sl[4*ib64+3] * q8_scale;

            q8 += 64;
            qs += 32;
            extra >>= 4;
            shift += 4;
            if (shift == 8) { qh += 32; shift = 0; }
        }
    }
    return sumf;
#endif
}

/* IQ6_K x Q8_K, one weight row against ncols activation rows.
 * Activation row c starts at (const char *)wy + c * y_stride bytes. */
void vec_dot_iq6_k_q8_k_batch(const void *vx, const void *wy, size_t y_stride,
                              int n, int ncols, float *out) {
#if defined(PICOLM_AVX2) && defined(__AVX2__) && !defined(PICOLM_FORCE_SCALAR)
    vec_dot_iq6_k_q8_k_avx2_batch(vx, wy, y_stride, n, ncols, out);
#elif defined(PICOLM_NEON) && !defined(PICOLM_FORCE_SCALAR)
    vec_dot_iq6_k_q8_k_neon_batch(vx, wy, y_stride, n, ncols, out);
#else
    for (int c = 0; c < ncols; c++)
        out[c] = vec_dot_iq6_k_q8_k(vx, (const char *)wy + (size_t)c * y_stride, n);
#endif
}

#if defined(PICOLM_NEON)
extern void vec_dot_iq4_k_r4_q8_k_neon(const void *vx, const void *wy, int n, float *out, int nrows);
#endif

/* IQ4_K_R4 x Q8_K batched GEMV: 4 weight rows x 1 activation row.
 * out: 4 output floats. n must be multiple of 256. */
void vec_dot_iq4_k_r4_q8_k_batch4(const void *vx, const void *vy, int n, float *out) {
#if defined(PICOLM_AVX2) && !defined(PICOLM_FORCE_SCALAR)
    vec_dot_iq4_k_r4_q8_k_avx2(vx, vy, n, out, 4);
#elif defined(PICOLM_NEON) && !defined(PICOLM_FORCE_SCALAR)
    /* The fused *_neon R4 kernel does not agree with its own dequantizer
     * (measured 1e2-1e3 error on random blocks; dequant+F32 matches vec_dot
     * on known-good types to ~1e-4). Use the verified dequant path until
     * that kernel is fixed. */
    vec_dot_r4_q8_k_dequant_ref(vx, vy, n, out, 4,
        (void (*)(const void *, float *, int, int))dequantize_row_iq4_k_r4_single,
        sizeof(block_iq4_k_r4));
#else
    /* Scalar fallback: dequantize each row, F32 dot with dequantized Q8_K activations */
    {
        float *w_tmp = (float *)malloc((size_t)n * sizeof(float));
        float *a_tmp = (float *)malloc((size_t)n * sizeof(float));
        if (w_tmp && a_tmp) {
            /* Dequantize Q8_K activations once: x = qs * d */
            for (int i = 0; i < n; i++) {
                int ib = i / 256;
                int io = i % 256;
                const block_q8_K *blk = ((const block_q8_K *)vy) + ib;
                a_tmp[i] = (float)blk->qs[io] * blk->d;
            }
            for (int r = 0; r < 4; r++) {
                dequantize_row_iq4_k_r4_single((const block_iq4_k_r4 *)vx, w_tmp, n, r);
                out[r] = vec_dot_f32_f32(w_tmp, a_tmp, n);
            }
        } else {
            memset(out, 0, 4 * sizeof(float));
        }
        free(w_tmp);
        free(a_tmp);
    }
#endif
}

/* IQ5_K_R4 x Q8_K batched GEMV: 4 weight rows x 1 activation row.
 * out: 4 output floats. n must be multiple of 256. */
void vec_dot_iq5_k_r4_q8_k_batch4(const void *vx, const void *vy, int n, float *out) {
#if defined(PICOLM_AVX2) && !defined(PICOLM_FORCE_SCALAR)
    vec_dot_iq5_k_r4_q8_k_avx2(vx, vy, n, out, 4);
#else
    vec_dot_r4_q8_k_dequant_ref(vx, vy, n, out, 4,
        (void (*)(const void *, float *, int, int))dequantize_row_iq5_k_r4_single,
        sizeof(block_iq5_k_r4));
#endif
}

/* ================================================================
 * Q4_0_R8 (GGUF type 202): 8-row interleaved Q4_0.
 * Layout is identical to block_q4_0x8 (already defined).
 * ================================================================ */

/* Quantize 8 rows of F32 to Q4_0_R8 interleaved format.
 * x is row-major with row_stride = n floats per row.
 * dst has (n/32) block_q4_0x8 blocks (8 scales + 128 interleaved qs per block).
 * n must be a multiple of 32. */
void quantize_row_q4_0_r8(const float *x, void *dst, int n) {
    /* Q4_0_R8: 8-row interleaved Q4_0.
     * Layout matches ik_llama's block_iq4_nl_r8 / block_q4_0x8.
     * 4 chunks of 32 bytes. Each chunk: rows interleaved by 4 bytes.
     * qs[32*l + 4*r + j] = row r, byte j (lo=first val, hi=second val)
     * Nibbles stored as unsigned [0..15] (no XOR, unlike Q4_0_8_8). */
    int nb = n / 32;
    block_q4_0x8 *b = (block_q4_0x8 *)dst;
    for (int ib = 0; ib < nb; ib++) {
        for (int r = 0; r < 8; r++) {
            const float *x0 = x + r * n + ib * 32;
            float am = 0;
            for (int j = 0; j < 32; j++) {
                float v = x0[j];
                if (v > am) am = v;
                else if (-v > am) am = -v;
            }
            float d = am / 8.f;
            if (d == 0.f) d = 1e-30f;
            float id = 1.f / d;
            b[ib].d[r] = fp32_to_fp16(d);
            /* ik_llama layout: lo nibbles at positions 0..15, hi at 16..31 */
            for (int l = 0; l < 4; l++) {
                for (int j = 0; j < 4; j++) {
                    uint8_t lo = (int)(x0[4 * l + j] * id + 8.f);
                    uint8_t hi = (int)(x0[4 * l + j + 16] * id + 8.f);
                    if (lo > 15) lo = 15;
                    if (hi > 15) hi = 15;
                    b[ib].qs[32 * l + 4 * r + j] = lo | (hi << 4);
                }
            }
        }
    }
}

/* Q4_0_R8: dequantize a single row from the 8-row interleaved group.
 * Used by scalar fallback paths in matmul() and matmul_worker_f() where
 * the caller needs one specific row from an interleaved block.
 * Layout matches ik_llama's dequantize_row_q4_0_r8:
 *   lo nibbles at positions 0..15, hi nibbles at positions 16..31. */
void dequantize_row_q4_0_r8_single(const void *src, float *dst, int n, int row) {
    int nb = n / 32;
    const block_q4_0x8 *b = (const block_q4_0x8 *)src;
    for (int ib = 0; ib < nb; ib++) {
        float d = fp16_to_fp32(b[ib].d[row]);
        float *d0 = dst + ib * 32;
        for (int l = 0; l < 4; l++) {
            for (int j = 0; j < 4; j++) {
                uint8_t v = b[ib].qs[32 * l + 4 * row + j];
                d0[4 * l + j]      = ((int)(v & 0xf) - 8) * d;
                d0[4 * l + j + 16] = ((int)(v >> 4) - 8) * d;
            }
        }
    }
}

/* Dequantize 8 rows of Q4_0_R8 to F32.
 * src has (n/32) block_q4_0x8 blocks.
 * dst must hold 8*n floats, row-major.
 * Layout matches ik_llama's dequantize_row_q4_0_r8:
 *   lo nibbles at positions 0..15, hi nibbles at positions 16..31. */
void dequantize_row_q4_0_r8(const void *src, float *dst, int n) {
    int nb = n / 32;
    const block_q4_0x8 *b = (const block_q4_0x8 *)src;
    for (int ib = 0; ib < nb; ib++) {
        for (int r = 0; r < 8; r++) {
            float d = fp16_to_fp32(b[ib].d[r]);
            float *d0 = dst + r * n + ib * 32;
            for (int l = 0; l < 4; l++) {
                for (int j = 0; j < 4; j++) {
                    uint8_t v = b[ib].qs[32 * l + 4 * r + j];
                    d0[4 * l + j]      = ((int)(v & 0xf) - 8) * d;
                    d0[4 * l + j + 16] = ((int)(v >> 4) - 8) * d;
                }
            }
        }
    }
}

/* ================================================================
 * Q8_0_R8 (GGUF type 203): 8-row interleaved Q8_0.
 * ================================================================ */

/* Quantize 8 rows of F32 to Q8_0_R8 interleaved format (ik_llama layout).
 * x is row-major with row_stride = n floats per row.
 * dst has (n/32) block_q8_0_r8 blocks.
 *
 * Layout (matches ik_llama repack_q8_0):
 *   d[8]: one FP16 scale per row.
 *   qs[256]: for l=0..3, k=0..7, i=0..3:
 *     qs[32*l + 4*k + i     ] = row k, value 4*l + i      (values 0-15)
 *     qs[32*l + 4*k + i +128] = row k, value 16 + 4*l + i  (values 16-31)
 * I.e. within each 32-byte chunk l, row k occupies bytes [4*k, 4*k+3]
 * holding values 4*l .. 4*l+3 of that row. */
void quantize_row_q8_0_r8(const float *x, void *dst, int n) {
    int nb = n / 32;
    block_q8_0_r8 *b = (block_q8_0_r8 *)dst;
    /* First quantize each row to temporary plain Q8_0 blocks */
    int8_t tmp_qs[8 * 32];
    for (int ib = 0; ib < nb; ib++) {
        for (int r = 0; r < 8; r++) {
            const float *x0 = x + r * n + ib * 32;
            float am = 0;
            for (int j = 0; j < 32; j++) {
                float v = x0[j];
                if (v > am) am = v;
                else if (-v > am) am = -v;
            }
            float d = am / 127.f;
            if (d == 0.f) d = 1e-30f;
            float id = 1.f / d;
            b[ib].d[r] = fp32_to_fp16(d);
            for (int j = 0; j < 32; j++) {
                int vi = (int)(x0[j] * id);
                if (vi > 127) vi = 127;
                else if (vi < -128) vi = -128;
                tmp_qs[r * 32 + j] = (int8_t)vi;
            }
        }
        /* Transpose: plain qs[r*32+j] -> R8 qs[32*l + 4*k + i (+128)] */
        for (int l = 0; l < 4; l++) {
            for (int k = 0; k < 8; k++) {
                for (int i = 0; i < 4; i++) {
                    b[ib].qs[32*l + 4*k + i     ] = tmp_qs[k*32 + 4*l + i     ];
                    b[ib].qs[32*l + 4*k + i +128] = tmp_qs[k*32 + 4*l + i + 16];
                }
            }
        }
    }
}

/* Dequantize 8 rows of Q8_0_R8 to F32 (ik_llama transposed layout). */
void dequantize_row_q8_0_r8(const void *src, float *dst, int n) {
    int nb = n / 32;
    const block_q8_0_r8 *b = (const block_q8_0_r8 *)src;
    for (int ib = 0; ib < nb; ib++) {
        for (int r = 0; r < 8; r++) {
            float d = fp16_to_fp32(b[ib].d[r]);
            float *d0 = dst + r * n + ib * 32;
            for (int l = 0; l < 4; l++) {
                const int8_t *qs = b[ib].qs + 32*l + 4*r;
                for (int i = 0; i < 4; i++) {
                    d0[4*l + i     ] = qs[i     ] * d;
                    d0[4*l + i + 16] = qs[i +128] * d;
                }
            }
        }
    }
}

/* Dequantize a single row from a Q8_0_R8 block group.
 * src: pointer to one block_q8_0_r8 group (n/32 blocks for 8 rows).
 * dst: n floats for the requested row.
 * row: row index 0-7 within the interleaved group. */
void dequantize_row_q8_0_r8_single(const void *src, float *dst, int n, int row) {
    int nb = n / 32;
    const block_q8_0_r8 *b = (const block_q8_0_r8 *)src;
    for (int ib = 0; ib < nb; ib++) {
        float d = fp16_to_fp32(b[ib].d[row]);
        float *d0 = dst + ib * 32;
        for (int l = 0; l < 4; l++) {
            const int8_t *qs = b[ib].qs + 32*l + 4*row;
            for (int i = 0; i < 4; i++) {
                d0[4*l + i     ] = qs[i     ] * d;
                d0[4*l + i + 16] = qs[i +128] * d;
            }
        }
    }
}

/* ================================================================
 * Q8_K_R8 quantization and dequantization
 * ================================================================ */

/* Quantize 8 rows of F32 to Q8_K_R8 interleaved format.
 * x is 8 row-major rows, each n floats (n must be multiple of 256).
 * dst: block_q8_k_r8 pointer, (n/256) blocks per row group.
 *
 * Layout: d[8] FP16 scales + qs[2048] interleaved int8.
 * qs[32*ib + 4*k + j] = row k, value 4*ib+j (ib=0..63, k=0..7, j=0..3)
 */
void quantize_row_q8_k_r8(const float *x, void *dst, int n) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;

    /* First quantize each of 8 rows to Q8_K individually (in a temp buffer) */
    size_t qk_row_size = (size_t)nb * sizeof(block_q8_K);
    size_t qk_buf_size = 8 * qk_row_size;
    void *qk_buf = malloc(qk_buf_size);
    if (!qk_buf) return;

    for (int r = 0; r < 8; r++) {
        quantize_row_q8_K(x + r * n, (char *)qk_buf + r * qk_row_size, n);
    }

    /* Repack: extract scales and interleaved qs from 8 consecutive Q8_K rows */
    block_q8_k_r8 *y = (block_q8_k_r8 *)dst;
    const block_q8_K *x8[8];
    for (int r = 0; r < 8; r++) {
        x8[r] = (const block_q8_K *)((const char *)qk_buf + r * qk_row_size);
    }
    for (int ibl = 0; ibl < nb; ibl++) {
        /* Store 8 FP16 scales */
        for (int r = 0; r < 8; r++) {
            y[ibl].d[r] = fp32_to_fp16(x8[r][ibl].d);
        }
        /* Interleave qs: 64 chunks of 32 bytes each */
        for (int ib = 0; ib < QK_K / 4; ib++) {
            for (int r = 0; r < 8; r++) {
                for (int j = 0; j < 4; j++) {
                    y[ibl].qs[32 * ib + 4 * r + j] = x8[r][ibl].qs[4 * ib + j];
                }
            }
        }
    }

    free(qk_buf);
}

/* Dequantize 8 rows of Q8_K_R8 to F32.
 * src: block_q8_k_r8 pointer (n/256 blocks).
 * dst: 8*n floats, row-major. */
/* Q8_K_R8: dequantize a single row from the 8-row interleaved group.
 * Used by scalar fallback paths in matmul() and matmul_worker_f(). */
void dequantize_row_q8_k_r8_single(const void *src, float *dst, int n, int row) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const block_q8_k_r8 *b = (const block_q8_k_r8 *)src;
    for (int ibl = 0; ibl < nb; ibl++) {
        float d = fp16_to_fp32(b[ibl].d[row]);
        float *d0 = dst + ibl * QK_K;
        for (int ib = 0; ib < QK_K / 4; ib++) {
            for (int j = 0; j < 4; j++) {
                d0[4 * ib + j] = b[ibl].qs[32 * ib + 4 * row + j] * d;
            }
        }
    }
}

void dequantize_row_q8_k_r8(const void *src, float *dst, int n) {
    assert(n % QK_K == 0);
    const int nb = n / QK_K;
    const block_q8_k_r8 *b = (const block_q8_k_r8 *)src;

    for (int ibl = 0; ibl < nb; ibl++) {
        for (int r = 0; r < 8; r++) {
            float d = fp16_to_fp32(b[ibl].d[r]);
            float *d0 = dst + r * n + ibl * QK_K;
            /* Layout: qs[32*ib + 4*r + j] = row r's value at position ib*4+j */
            for (int ib = 0; ib < QK_K / 4; ib++) {
                for (int j = 0; j < 4; j++) {
                    d0[4 * ib + j] = b[ibl].qs[32 * ib + 4 * r + j] * d;
                }
            }
        }
    }
}

void dequantize_row_iq2_k_r4(const void *src, float *dst, int n) {
    dequantize_row_iq2_k_r4_single((const block_iq2_k_r4 *)src, dst, n, 0);
}

float vec_dot_iq2_k_r4_q8_k(const void *vx, const void *vy, int n) {
    float result;
    vec_dot_iq2_k_r4_q8_k_batch4(vx, vy, n, &result);
    return result;
}

void vec_dot_iq2_k_r4_q8_k_batch4(const void *vx, const void *vy, int n, float *out) {
#if defined(PICOLM_AVX2)
    /* AVX2 path: call the optimized kernel from sgemm_iq2_k_r4.c */
    vec_dot_iq2_k_r4_q8_k_avx2(vx, vy, n, out, 4);
#elif defined(PICOLM_NEON) && !defined(PICOLM_FORCE_SCALAR)
    /* NEON path: call the optimized kernel from sgemm_iq2_k_r4.c */
    vec_dot_iq2_k_r4_q8_k_neon(vx, vy, n, out, 4);
#else
    /* Scalar fallback: each row processes independently. */
    const block_iq2_k_r4 *iq2 = (const block_iq2_k_r4 *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nblocks = n / QK_K;

    for (int iy = 0; iy < 4; iy++) {
        float sumf = 0.0f;
        for (int ibl = 0; ibl < nblocks; ibl++) {
            float d = fp16_to_fp32_lookup(iq2[ibl].d[iy]);
            float q8_scale = y[ibl].d;
            const uint8_t *ql = iq2[ibl].qs;
            const int8_t *q8 = y[ibl].qs;
            float sumi = 0.0f;
            for (int ib = 0; ib < QK_K / 32; ib++) {
                int is1 = 8 * ib + iy;
                int is2 = is1 + 4;
                int8_t s1 = (int8_t)((iq2[ibl].scales[is1 % 32] >> (4 * (is1 / 32))) & 0xf) - 8;
                int8_t s2 = (int8_t)((iq2[ibl].scales[is2 % 32] >> (4 * (is2 / 32))) & 0xf) - 8;
                float dl1 = d * s1;
                float dl2 = d * s2;
                const int8_t *values1 = iq2nl_values + (iq2[ibl].extra[iy + 0] & (1 << ib) ? 4 : 0);
                const int8_t *values2 = iq2nl_values + (iq2[ibl].extra[iy + 4] & (1 << ib) ? 4 : 0);

                /* qs layout: 4 bytes per row per sub-block.
                 * Bytes 0-3: row0, 4-7: row1, 8-11: row2, 12-15: row3 (first half, 16 vals)
                 * Bytes 16-19: row0, 20-23: row1, 24-27: row2, 28-31: row3 (second half, 16 vals) */
                for (int i = 0; i < 4; i++) {
                    uint8_t b0 = ql[4 * iy + i + 0];
                    uint8_t b1 = ql[4 * iy + i + 16];
                    int base = 32 * ib + i;
                    sumi += dl1 * values1[(b0 >> 0) & 3] * q8[base +  0];
                    sumi += dl1 * values1[(b0 >> 2) & 3] * q8[base +  4];
                    sumi += dl1 * values1[(b0 >> 4) & 3] * q8[base +  8];
                    sumi += dl1 * values1[(b0 >> 6) & 3] * q8[base + 12];
                    sumi += dl2 * values2[(b1 >> 0) & 3] * q8[base + 16];
                    sumi += dl2 * values2[(b1 >> 2) & 3] * q8[base + 20];
                    sumi += dl2 * values2[(b1 >> 4) & 3] * q8[base + 24];
                    sumi += dl2 * values2[(b1 >> 6) & 3] * q8[base + 28];
                }
                ql += 32;
            }
            sumf += sumi * q8_scale;
        }
        out[iy] += sumf;
    }
#endif
}

/* ================================================================
 * Q4_K_R4: 4-row interleaved Q4_K (GGUF type 212, 576 bytes per block)
 * ================================================================
 *
 * Scale encoding: 6-bit unsigned
 *   scale = (scales_l[is] & 0xf) | ((scales_h[is%16] >> 4*(is/16)) & 0x03) << 4
 *   min   = (scales_l[is] >> 4)  | ((scales_h[is%16] >> 4*(is/16)) & 0x0c) << 2
 *   where is = 4*ib + row (ib=0..7 subblocks, row=0..3)
 *   Each subblock (32 values) has ONE scale and ONE min per row.
 *
 * Dequant: val = d[row] * scale * q - m[row] * min
 * No LUT (raw 4-bit values 0..15).
 */

/* Scalar dequantize: one row from the 4-row interleaved block */
void dequantize_row_q4_k_r4_single(const block_q4_k_r4 *x, float *dst, int n, int row) {
    const int nblock = n / QK_K;

    for (int ibl = 0; ibl < nblock; ++ibl) {
        const float d = fp16_to_fp32_lookup(x[ibl].d[row]);
        const float m = fp16_to_fp32_lookup(x[ibl].d[row + 4]);
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            int is = 4 * ib + row;
            float dl = d * ((x[ibl].scales_l[is] & 0xf) |
                            ((x[ibl].scales_h[is % 16] >> (4 * (is / 16))) & 0x03) << 4);
            float ml = m * ((x[ibl].scales_l[is] >> 4) |
                            ((x[ibl].scales_h[is % 16] >> (4 * (is / 16))) & 0x0c) << 2);
            for (int i = 0; i < 4; ++i) {
                dst[QK_K * ibl + 32 * ib + i +  0] = dl * (x[ibl].qs[64 * ib + 4 * row + i +  0] & 0xf) - ml;
                dst[QK_K * ibl + 32 * ib + i +  8] = dl * (x[ibl].qs[64 * ib + 4 * row + i +  0] >> 4) - ml;
                dst[QK_K * ibl + 32 * ib + i + 16] = dl * (x[ibl].qs[64 * ib + 4 * row + i + 16] & 0xf) - ml;
                dst[QK_K * ibl + 32 * ib + i + 24] = dl * (x[ibl].qs[64 * ib + 4 * row + i + 16] >> 4) - ml;
                dst[QK_K * ibl + 32 * ib + i +  4] = dl * (x[ibl].qs[64 * ib + 4 * row + i + 32] & 0xf) - ml;
                dst[QK_K * ibl + 32 * ib + i + 12] = dl * (x[ibl].qs[64 * ib + 4 * row + i + 32] >> 4) - ml;
                dst[QK_K * ibl + 32 * ib + i + 20] = dl * (x[ibl].qs[64 * ib + 4 * row + i + 48] & 0xf) - ml;
                dst[QK_K * ibl + 32 * ib + i + 28] = dl * (x[ibl].qs[64 * ib + 4 * row + i + 48] >> 4) - ml;
            }
        }
    }
}

/* Generic dequantize: dequantize row 0 */
void dequantize_row_q4_k_r4(const void *src, float *dst, int n) {
    dequantize_row_q4_k_r4_single((const block_q4_k_r4 *)src, dst, n, 0);
}

/* Q5_K_R4 (ik_llama GGML type 213): extract one logical row.
 * Same 6-bit scale/min packing and row-interleaved nibbles as Q4_K_R4, plus a
 * 5th bit from qh. From ik_llama repack_q5_k(), the value at sub-block ib,
 * position p has
 *   low nibble -> qs[64*ib + 4*row + (byte) + (half)]
 *   high bit   -> qh[16*ib + 4*row + i], bit ((8*pos_in_32) >> 3)
 * and q = low | (high << 4). */
void dequantize_row_q5_k_r4_single(const block_q5_k_r4 *x, float *dst, int n, int row) {
    const int nblock = n / QK_K;

    for (int ibl = 0; ibl < nblock; ++ibl) {
        const float d = fp16_to_fp32_lookup(x[ibl].d[row]);
        const float m = fp16_to_fp32_lookup(x[ibl].d[row + 4]);
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int is = 4 * ib + row;
            const float dl = d * (float)((x[ibl].scales_l[is] & 0xf) |
                            (((x[ibl].scales_h[is % 16] >> (4 * (is / 16))) & 0x03) << 4));
            const float ml = m * (float)((x[ibl].scales_l[is] >> 4) |
                            (((x[ibl].scales_h[is % 16] >> (4 * (is / 16))) & 0x0c) << 2));
            float *y = dst + QK_K * ibl + 32 * ib;
            /* Exactly the inverse of ik_llama's repack_q5_k() loop body:
             *   qs[64*ib+4*row+i+ 0] = L[i+ 0] | L[i+ 8]<<4
             *   qs[64*ib+4*row+i+16] = L[i+16] | L[i+24]<<4
             *   qs[64*ib+4*row+i+32] = L[i+ 4] | L[i+12]<<4
             *   qs[64*ib+4*row+i+48] = L[i+20] | L[i+28]<<4
             *   qh[16*ib+4*row+i] = L[i+0],L[i+8],L[i+4],L[i+12],
             *                       L[i+16],L[i+24],L[i+20],L[i+28] high bits
             *                       in bit positions 0..7 respectively,
             * where L[] holds the full 5-bit values 0..31. */
            for (int i = 0; i < 4; ++i) {
                const uint8_t hb = x[ibl].qh[16 * ib + 4 * row + i];
                const uint8_t b0 = x[ibl].qs[64 * ib + 4 * row + i +  0];
                const uint8_t b1 = x[ibl].qs[64 * ib + 4 * row + i + 16];
                const uint8_t b2 = x[ibl].qs[64 * ib + 4 * row + i + 32];
                const uint8_t b3 = x[ibl].qs[64 * ib + 4 * row + i + 48];
                /* (low nibble, qh bit) pairs, in L[] order 0,8,4,12,16,24,20,28 */
                const int q0 = (b0 & 0xf) | (((hb >> 0) & 1) << 4);
                const int q8 = (b0 >> 4)  | (((hb >> 1) & 1) << 4);
                const int q4 = (b2 & 0xf) | (((hb >> 2) & 1) << 4);
                const int q12= (b2 >> 4)  | (((hb >> 3) & 1) << 4);
                const int q16= (b1 & 0xf) | (((hb >> 4) & 1) << 4);
                const int q24= (b1 >> 4)  | (((hb >> 5) & 1) << 4);
                const int q20= (b3 & 0xf) | (((hb >> 6) & 1) << 4);
                const int q28= (b3 >> 4)  | (((hb >> 7) & 1) << 4);
                y[i +  0] = dl * (float)q0  - ml;
                y[i +  8] = dl * (float)q8  - ml;
                y[i +  4] = dl * (float)q4  - ml;
                y[i + 12] = dl * (float)q12 - ml;
                y[i + 16] = dl * (float)q16 - ml;
                y[i + 24] = dl * (float)q24 - ml;
                y[i + 20] = dl * (float)q20 - ml;
                y[i + 28] = dl * (float)q28 - ml;
            }
        }
    }
}

void dequantize_row_q5_k_r4(const void *src, float *dst, int n) {
    dequantize_row_q5_k_r4_single((const block_q5_k_r4 *)src, dst, n, 0);
}

/* Scalar vec_dot: Q4_K_R4 weight (row 0) x Q8_K activation.
 * Uses process_min_r4_b32 pattern: -ml * bsums for bias correction.
 * Each subblock (32 values) has ONE scale and ONE min. */
float vec_dot_q4_k_r4_q8_k(const void *vx, const void *vy, int n) {
    const block_q4_k_r4 *x = (const block_q4_k_r4 *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nblock = n / QK_K;

    float sumf = 0.0f;
    for (int ibl = 0; ibl < nblock; ++ibl) {
        const float d = fp16_to_fp32_lookup(x[ibl].d[0]);
        const float m = fp16_to_fp32_lookup(x[ibl].d[4]);
        const int8_t *q8 = y[ibl].qs;
        const float q8_scale = y[ibl].d;
        float sumi = 0.0f;
        float bsum = 0.0f;

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            int is = 4 * ib;  /* row 0 */
            float dl = d * ((x[ibl].scales_l[is] & 0xf) |
                            ((x[ibl].scales_h[is % 16] >> (4 * (is / 16))) & 0x03) << 4);
            float ml = m * ((x[ibl].scales_l[is] >> 4) |
                            ((x[ibl].scales_h[is % 16] >> (4 * (is / 16))) & 0x0c) << 2);

            /* Bias correction: ml * bsums for this subblock's two 16-value halves */
            bsum += ml * (y[ibl].bsums[ib * 2 + 0] + y[ibl].bsums[ib * 2 + 1]);

            for (int i = 0; i < 4; ++i) {
                sumi += dl * (x[ibl].qs[64 * ib + i +  0] & 0xf) * q8[i +  0];
                sumi += dl * (x[ibl].qs[64 * ib + i +  0] >> 4) * q8[i +  8];
                sumi += dl * (x[ibl].qs[64 * ib + i + 16] & 0xf) * q8[i + 16];
                sumi += dl * (x[ibl].qs[64 * ib + i + 16] >> 4) * q8[i + 24];
                sumi += dl * (x[ibl].qs[64 * ib + i + 32] & 0xf) * q8[i +  4];
                sumi += dl * (x[ibl].qs[64 * ib + i + 32] >> 4) * q8[i + 12];
                sumi += dl * (x[ibl].qs[64 * ib + i + 48] & 0xf) * q8[i + 20];
                sumi += dl * (x[ibl].qs[64 * ib + i + 48] >> 4) * q8[i + 28];
            }
            q8 += 32;
        }
        sumf += (sumi - bsum) * q8_scale;
    }
    return sumf;
}

/* Q4_K_R4 x Q8_K batch4 vec_dot: computes 4 row dot products at once.
 * AVX2 has a proper implementation; NEON fallback uses portable scalar C below.
 * TODO: implement vec_dot_q4_k_r4_q8_k_neon in sgemm_q4_k_r4.c */
void vec_dot_q4_k_r4_q8_k_batch4(const void *vx, const void *vy, int n, float *out) {
#if defined(PICOLM_AVX2)
    vec_dot_q4_k_r4_q8_k_avx2(vx, vy, n, out, 4);
    return;
#endif
#if defined(PICOLM_NEON) && !defined(PICOLM_FORCE_SCALAR)
    /* The fused *_neon R4 kernel does not agree with its own dequantizer
     * (measured 1e2-1e3 error on random blocks; dequant+F32 matches vec_dot
     * on known-good types to ~1e-4). Use the verified dequant path until
     * that kernel is fixed. */
    vec_dot_r4_q8_k_dequant_ref(vx, vy, n, out, 4,
        (void (*)(const void *, float *, int, int))dequantize_row_q4_k_r4_single,
        sizeof(block_q4_k_r4));
    return;
#endif

    const block_q4_k_r4 *x = (const block_q4_k_r4 *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nblock = n / QK_K;

    out[0] = out[1] = out[2] = out[3] = 0.0f;

    for (int ibl = 0; ibl < nblock; ++ibl) {
        const block_q4_k_r4 *b = &x[ibl];
        const block_q8_K *q = &y[ibl];
        const float q8_scale = q->d;
        const int8_t *q8 = q->qs;
        float sumi[4] = {0, 0, 0, 0};
        float bsum[4] = {0, 0, 0, 0};

        for (int ib = 0; ib < QK_K / 32; ++ib) {
            for (int k = 0; k < 4; k++) {
                const float d = fp16_to_fp32_lookup(b->d[k]);
                const float m = fp16_to_fp32_lookup(b->d[k + 4]);

                int is = 4 * ib + k;
                float dl = d * ((b->scales_l[is] & 0xf) |
                                ((b->scales_h[is % 16] >> (4 * (is / 16))) & 0x03) << 4);
                float ml = m * ((b->scales_l[is] >> 4) |
                                ((b->scales_h[is % 16] >> (4 * (is / 16))) & 0x0c) << 2);

                /* Bias correction */
                bsum[k] += ml * (q->bsums[ib * 2 + 0] + q->bsums[ib * 2 + 1]);

                for (int i = 0; i < 4; ++i) {
                    sumi[k] += dl * (b->qs[64 * ib + 4 * k + i +  0] & 0xf) * q8[i +  0];
                    sumi[k] += dl * (b->qs[64 * ib + 4 * k + i +  0] >> 4) * q8[i +  8];
                    sumi[k] += dl * (b->qs[64 * ib + 4 * k + i + 16] & 0xf) * q8[i + 16];
                    sumi[k] += dl * (b->qs[64 * ib + 4 * k + i + 16] >> 4) * q8[i + 24];
                    sumi[k] += dl * (b->qs[64 * ib + 4 * k + i + 32] & 0xf) * q8[i +  4];
                    sumi[k] += dl * (b->qs[64 * ib + 4 * k + i + 32] >> 4) * q8[i + 12];
                    sumi[k] += dl * (b->qs[64 * ib + 4 * k + i + 48] & 0xf) * q8[i + 20];
                    sumi[k] += dl * (b->qs[64 * ib + 4 * k + i + 48] >> 4) * q8[i + 28];
                }
            }
            q8 += 32;
        }
        for (int k = 0; k < 4; k++)
            out[k] += (sumi[k] - bsum[k]) * q8_scale;
    }
}
/* Tables for IQ3_XXS (ggml type 18). Values copied verbatim from
 * ik_llama.cpp ggml/src/ggml-common.h (iq3xxs_grid, ksigns_iq2xs,
 * kmask_iq2xs), which are in turn the llama.cpp/ggml reference tables. */
static const uint32_t iq3xxs_grid[256] = {
    0x04040404, 0x04040414, 0x04040424, 0x04040c0c, 0x04040c1c, 0x04040c3e, 0x04041404, 0x04041414,
    0x04041c0c, 0x04042414, 0x04043e1c, 0x04043e2c, 0x040c040c, 0x040c041c, 0x040c0c04, 0x040c0c14,
    0x040c140c, 0x040c142c, 0x040c1c04, 0x040c1c14, 0x040c240c, 0x040c2c24, 0x040c3e04, 0x04140404,
    0x04140414, 0x04140424, 0x04140c0c, 0x04141404, 0x04141414, 0x04141c0c, 0x04141c1c, 0x04141c3e,
    0x04142c0c, 0x04142c3e, 0x04143e2c, 0x041c040c, 0x041c043e, 0x041c0c04, 0x041c0c14, 0x041c142c,
    0x041c3e04, 0x04240c1c, 0x04241c3e, 0x04242424, 0x04242c3e, 0x04243e1c, 0x04243e2c, 0x042c040c,
    0x042c043e, 0x042c1c14, 0x042c2c14, 0x04341c2c, 0x04343424, 0x043e0c04, 0x043e0c24, 0x043e0c34,
    0x043e241c, 0x043e340c, 0x0c04040c, 0x0c04041c, 0x0c040c04, 0x0c040c14, 0x0c04140c, 0x0c04141c,
    0x0c041c04, 0x0c041c14, 0x0c041c24, 0x0c04243e, 0x0c042c04, 0x0c0c0404, 0x0c0c0414, 0x0c0c0c0c,
    0x0c0c1404, 0x0c0c1414, 0x0c14040c, 0x0c14041c, 0x0c140c04, 0x0c140c14, 0x0c14140c, 0x0c141c04,
    0x0c143e14, 0x0c1c0404, 0x0c1c0414, 0x0c1c1404, 0x0c1c1c0c, 0x0c1c2434, 0x0c1c3434, 0x0c24040c,
    0x0c24042c, 0x0c242c04, 0x0c2c1404, 0x0c2c1424, 0x0c2c2434, 0x0c2c3e0c, 0x0c34042c, 0x0c3e1414,
    0x0c3e2404, 0x14040404, 0x14040414, 0x14040c0c, 0x14040c1c, 0x14041404, 0x14041414, 0x14041434,
    0x14041c0c, 0x14042414, 0x140c040c, 0x140c041c, 0x140c042c, 0x140c0c04, 0x140c0c14, 0x140c140c,
    0x140c1c04, 0x140c341c, 0x140c343e, 0x140c3e04, 0x14140404, 0x14140414, 0x14140c0c, 0x14140c3e,
    0x14141404, 0x14141414, 0x14141c3e, 0x14142404, 0x14142c2c, 0x141c040c, 0x141c0c04, 0x141c0c24,
    0x141c3e04, 0x141c3e24, 0x14241c2c, 0x14242c1c, 0x142c041c, 0x142c143e, 0x142c240c, 0x142c3e24,
    0x143e040c, 0x143e041c, 0x143e0c34, 0x143e242c, 0x1c04040c, 0x1c040c04, 0x1c040c14, 0x1c04140c,
    0x1c04141c, 0x1c042c04, 0x1c04342c, 0x1c043e14, 0x1c0c0404, 0x1c0c0414, 0x1c0c1404, 0x1c0c1c0c,
    0x1c0c2424, 0x1c0c2434, 0x1c14040c, 0x1c14041c, 0x1c140c04, 0x1c14142c, 0x1c142c14, 0x1c143e14,
    0x1c1c0c0c, 0x1c1c1c1c, 0x1c241c04, 0x1c24243e, 0x1c243e14, 0x1c2c0404, 0x1c2c0434, 0x1c2c1414,
    0x1c2c2c2c, 0x1c340c24, 0x1c341c34, 0x1c34341c, 0x1c3e1c1c, 0x1c3e3404, 0x24040424, 0x24040c3e,
    0x24041c2c, 0x24041c3e, 0x24042c1c, 0x24042c3e, 0x240c3e24, 0x24141404, 0x24141c3e, 0x24142404,
    0x24143404, 0x24143434, 0x241c043e, 0x241c242c, 0x24240424, 0x24242c0c, 0x24243424, 0x242c142c,
    0x242c241c, 0x242c3e04, 0x243e042c, 0x243e0c04, 0x243e0c14, 0x243e1c04, 0x2c040c14, 0x2c04240c,
    0x2c043e04, 0x2c0c0404, 0x2c0c0434, 0x2c0c1434, 0x2c0c2c2c, 0x2c140c24, 0x2c141c14, 0x2c143e14,
    0x2c1c0414, 0x2c1c2c1c, 0x2c240c04, 0x2c24141c, 0x2c24143e, 0x2c243e14, 0x2c2c0414, 0x2c2c1c0c,
    0x2c342c04, 0x2c3e1424, 0x2c3e2414, 0x34041424, 0x34042424, 0x34042434, 0x34043424, 0x340c140c,
    0x340c340c, 0x34140c3e, 0x34143424, 0x341c1c04, 0x341c1c34, 0x34242424, 0x342c042c, 0x342c2c14,
    0x34341c1c, 0x343e041c, 0x343e140c, 0x3e04041c, 0x3e04042c, 0x3e04043e, 0x3e040c04, 0x3e041c14,
    0x3e042c14, 0x3e0c1434, 0x3e0c2404, 0x3e140c14, 0x3e14242c, 0x3e142c14, 0x3e1c0404, 0x3e1c0c2c,
    0x3e1c1c1c, 0x3e1c3404, 0x3e24140c, 0x3e24240c, 0x3e2c0404, 0x3e2c0414, 0x3e2c1424, 0x3e341c04,
};
static const uint8_t ksigns_iq2xs[128] = {
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};
static const uint8_t kmask_iq2xs[8] = { 1, 2, 4, 8, 16, 32, 64, 128 };

/* Accessors so other translation units (sgemm_iq6_k.c) can share the tables
 * above without a second copy in the binary or a header every DOS/MSVC build
 * would have to drag in. */
const uint32_t *picolm_iq3xxs_grid(void) { return iq3xxs_grid; }
static const uint32_t iq3s_grid[512];
const uint32_t *picolm_iq3s_grid(void)   { return iq3s_grid; }
const uint8_t  *picolm_iq3xxs_ksigns(void) { return ksigns_iq2xs; }
const uint8_t  *picolm_iq3xxs_kmask(void) { return kmask_iq2xs; }

/**
 * IQ3_XXS_R4 (GGML type 218): extract logical row `row` (0..3) of a 4-row
 * interleaved block group, dequantized to f32.
 *
 * Follows ik_llama's dequantize_row_iq3_xxs_r4() exactly. Per 256-value block,
 * for row k, the row's 32-bit word is  sas32[(ibl * 8) + 4*ib + k]  (ik_llama
 * indexes it as uint32 ysas[4*ib + k]). In it:
 *   - bit 0 of each of the 4 bytes is one bit of the 4-bit sub-block scale
 *   - the remaining 7 bits of each byte are the 8-value sign mask, in a
 *     SCRAMBLED order that is undone with  aux &= 0xfefefefe; aux ^= aux >> 1
 *     and then consumed 4 bits (one grid word) at a time.
 * Grid indices are qs[32*ib + 8*k + i] for i = 0..7, and each index yields 4
 * consecutive values (not 8 like plain IQ3_XXS).
 */
void dequantize_row_iq3_xxs_r4_single(const void *src, float *dst, int n, int row) {
    const block_iq3_xxs_r4 *g = (const block_iq3_xxs_r4 *)src;
    const int nb = n / QK_K;
    for (int i = 0; i < nb; ++i) {
        /* Reference: ik_llama dequantize_row_iq3_xxs_r4().
         *   d  = 0.25 * fp16;  dl = d * (2*scale+1)
         *   scale = low bit of each of the 4 bytes of the row's word
         *   signs: (aux32 & 0xfefefefe) ^ ((aux32 & 0xfefefefe) >> 1), then
         *          4 bits consumed per grid index, low nibble first
         *   values: index qs[32*ib + 8*k + i] yields 4 consecutive values */
        const float d = 0.25f * fp16_to_fp32_lookup(g[i].d[row]);
        float *y = dst + (size_t)i * QK_K;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            /* sas is 128 bytes = 32 words per group: [4*ib + row]. Take it
             * from THIS group (g[i]); indexing a group-0 base pointer with an
             * extra i*32 walks into the next field and desyncs block >= 1. */
            uint32_t aux32 = ((const uint32_t *)g[i].sas)[4 * ib + row];
            uint32_t s32 = aux32 & 0x01010101u;
            const uint8_t *s8 = (const uint8_t *)&s32;
            const uint32_t scale = (uint32_t)s8[0] | ((uint32_t)s8[1] << 1)
                                 | ((uint32_t)s8[2] << 2) | ((uint32_t)s8[3] << 3);
            const float dl = d * (float)(2 * scale + 1);
            aux32 &= 0xfefefefeu;
            aux32 ^= aux32 >> 1;
            const uint8_t *q3 = g[i].qs + 32 * ib + 8 * row;
            for (int j = 0; j < 8; ++j) {
                const int8_t *val = (const int8_t *)&iq3xxs_grid[q3[j]];
                for (int m = 0; m < 4; ++m)
                    y[4 * j + m] = dl * (float)val[m] * ((aux32 & (1u << m)) ? -1.0f : 1.0f);
                aux32 >>= 4;
            }
            y += 32;
        }
    }
}

void dequantize_row_iq3_xxs_r4(const void *src, float *dst, int n) {
    /* Full-group form: 4 rows -> 4 * n floats, row-major by row. */
    for (int r = 0; r < 4; ++r)
        dequantize_row_iq3_xxs_r4_single(src, dst + (size_t)r * n, n, r);
}

/**
 * IQ4_XS_R8 (GGML type 223): extract logical row `row` (0..7) of an 8-row
 * interleaved block group, dequantized to f32.
 *
 * Inverse of ik_llama's repack_iq4_xs(). For value-index i = 8*ib + k:
 *   sl = (scales_l[i % 32] >> 4*(i/32)) & 0xf
 *   sh = (scales_h[i % 16] >> 2*(i/16)) & 3
 * and row k's nibbles live at qs[128*ib + 4*k + j + {0,32,64,96}].
 */
void dequantize_row_iq4_xs_r8_single(const void *src, float *dst, int n, int row) {
    const block_iq4_xs_r8 *g = (const block_iq4_xs_r8 *)src;
    const int nb = n / QK_K;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32_lookup(g[i].d[row]);
        float *y = dst + (size_t)i * QK_K;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const int idx = 8 * ib + row;
            const int sl = (g[i].scales_l[idx % 32] >> (4 * (idx / 32))) & 0xf;
            const int sh = (g[i].scales_h[idx % 16] >> (2 * (idx / 16))) & 3;
            const float dl = d * (float)((sl | (sh << 4)) - 32);
            const uint8_t *qs = g[i].qs + 128 * ib + 4 * row;
            /* +0 : lo(0..3) | lo(4..7)<<4   -> values 0..7
             * +32: lo(8..11)| lo(12..15)<<4 -> values 8..15
             * +64: hi(0..3) | hi(4..7)<<4   -> values 16..23
             * +96: hi(8..11)| hi(12..15)<<4 -> values 24..31 */
            for (int j = 0; j < 4; ++j) {
                const uint8_t b0 = qs[j];
                y[j]      = dl * (float)kvalues_iq4nl[b0 & 0xf];
                y[j + 4]  = dl * (float)kvalues_iq4nl[b0 >> 4];
            }
            for (int j = 0; j < 4; ++j) {
                const uint8_t b1 = qs[32 + j];
                y[j + 8]  = dl * (float)kvalues_iq4nl[b1 & 0xf];
                y[j + 12] = dl * (float)kvalues_iq4nl[b1 >> 4];
            }
            for (int j = 0; j < 4; ++j) {
                const uint8_t b2 = qs[64 + j];
                y[j + 16] = dl * (float)kvalues_iq4nl[b2 & 0xf];
                y[j + 20] = dl * (float)kvalues_iq4nl[b2 >> 4];
            }
            for (int j = 0; j < 4; ++j) {
                const uint8_t b3 = qs[96 + j];
                y[j + 24] = dl * (float)kvalues_iq4nl[b3 & 0xf];
                y[j + 28] = dl * (float)kvalues_iq4nl[b3 >> 4];
            }
            y += 32;
        }
    }
}

void dequantize_row_iq4_xs_r8(const void *src, float *dst, int n) {
    for (int r = 0; r < 8; ++r)
        dequantize_row_iq4_xs_r8_single(src, dst + (size_t)r * n, n, r);
}


/* ================================================================
 * IQ3_XXS_R4 / IQ4_XS_R8 GEMV: 4 (or 8) weight rows x 1 activation row.
 *
 * Implemented as "dequantize the row, then dot against Q8_K" using the
 * dequantizers above, which are validated against the F16 source. That reuses
 * one proven decode path instead of duplicating the grid/sign maths a second
 * time in a hand-unrolled kernel, at the cost of a float staging buffer.
 * A fused SIMD version is the obvious follow-up once an R4/R8 model is the
 * default; correctness first.
 * `out` receives 4 (IQ3_XXS_R4) or 8 (IQ4_XS_R8) floats.
 * ================================================================ */



/* ================================================================
 * Q2_K_R4 (GGUF type 210): 4-row interleaved Q2_K.
 * ================================================================ */

void dequantize_row_q2_k_r4_single(const block_q2_k_r4 *x, float *dst, int n, int row) {
    /* Element layout verified against ik_llama.cpp dequantize_row_q2_k_r4():
     *   scales[8*ib + row + 0] -> first 16 values of sub-block ib
     *   scales[8*ib + row + 4] -> second 16 values
     *   qs advances 32 bytes per (ib, row); within it the 4 bytes for this row
     *   live at 4*row + i, and the four 2-bit fields (shifts 0,2,4,6) are the
     *   elements i, i+4, i+8, i+12 (then +16 for the second half). */
    const int nblock = n / QK_K;
    for (int ibl = 0; ibl < nblock; ++ibl) {
        const float d    = fp16_to_fp32_lookup(x[ibl].d[row + 0]);
        const float dmin = fp16_to_fp32_lookup(x[ibl].d[row + 4]);
        float *y = dst + (size_t)ibl * QK_K;
        const uint8_t *ql = x[ibl].qs;
        for (int ib = 0; ib < QK_K / 32; ++ib) {
            const float dl1 = d    * (float)(x[ibl].scales[8 * ib + row + 0] & 0x0F);
            const float ml1 = dmin * (float)(x[ibl].scales[8 * ib + row + 0] >> 4);
            const float dl2 = d    * (float)(x[ibl].scales[8 * ib + row + 4] & 0x0F);
            const float ml2 = dmin * (float)(x[ibl].scales[8 * ib + row + 4] >> 4);
            for (int i = 0; i < 4; ++i) {
                const uint8_t b0 = ql[4 * row + i + 0];
                const uint8_t b1 = ql[4 * row + i + 16];
                y[32 * ib + i +  0] = dl1 * (float)((b0 >> 0) & 3) - ml1;
                y[32 * ib + i +  4] = dl1 * (float)((b0 >> 2) & 3) - ml1;
                y[32 * ib + i +  8] = dl1 * (float)((b0 >> 4) & 3) - ml1;
                y[32 * ib + i + 12] = dl1 * (float)((b0 >> 6) & 3) - ml1;
                y[32 * ib + i + 16] = dl2 * (float)((b1 >> 0) & 3) - ml2;
                y[32 * ib + i + 20] = dl2 * (float)((b1 >> 2) & 3) - ml2;
                y[32 * ib + i + 24] = dl2 * (float)((b1 >> 4) & 3) - ml2;
                y[32 * ib + i + 28] = dl2 * (float)((b1 >> 6) & 3) - ml2;
            }
            ql += 32;
        }
    }
}

void dequantize_row_q2_k_r4(const void *src, float *dst, int n) {
    dequantize_row_q2_k_r4_single((const block_q2_k_r4 *)src, dst, n, 0);
}

/* Single-row Q2_K_R4 x Q8_K, with the min term folded into bsums. */
/* 4-row variant matching the r4_vecdot4_fn ABI (out[0..3] = rows 0..3). */
void vec_dot_q2_k_r4_q8_k_batch4(const void *vx, const void *vy, int n, float *out, int nrows) {
    const block_q2_k_r4 *x = (const block_q2_k_r4 *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nblock = n / QK_K;
    for (int row = 0; row < 4 && row < nrows; ++row) {
        float sumf = 0.0f;
        for (int ibl = 0; ibl < nblock; ++ibl) {
            const float d    = fp16_to_fp32_lookup(x[ibl].d[row + 0]);
            const float dmin = fp16_to_fp32_lookup(x[ibl].d[row + 4]);
            const int8_t *q8 = y[ibl].qs;
            const uint8_t *ql = x[ibl].qs;
            int isum = 0, summs = 0;
            for (int ib = 0; ib < QK_K / 32; ++ib) {
                const int s1 = x[ibl].scales[8 * ib + row + 0];
                const int s2 = x[ibl].scales[8 * ib + row + 4];
                int dot1 = 0, dot2 = 0, bs1 = 0, bs2 = 0;
                for (int i = 0; i < 4; ++i) {
                    const uint8_t b0 = ql[4 * row + i + 0];
                    const uint8_t b1 = ql[4 * row + i + 16];
                    const int base = 32 * ib;
                    const int a0 = (int)q8[base + i +  0], a1 = (int)q8[base + i +  4];
                    const int a2 = (int)q8[base + i +  8], a3 = (int)q8[base + i + 12];
                    dot1 += a0 * ((b0 >> 0) & 3) + a1 * ((b0 >> 2) & 3)
                          + a2 * ((b0 >> 4) & 3) + a3 * ((b0 >> 6) & 3);
                    bs1  += a0 + a1 + a2 + a3;
                    const int c0 = (int)q8[base + i + 16], c1 = (int)q8[base + i + 20];
                    const int c2 = (int)q8[base + i + 24], c3 = (int)q8[base + i + 28];
                    dot2 += c0 * ((b1 >> 0) & 3) + c1 * ((b1 >> 2) & 3)
                          + c2 * ((b1 >> 4) & 3) + c3 * ((b1 >> 6) & 3);
                    bs2  += c0 + c1 + c2 + c3;
                }
                isum  += dot1 * (s1 & 0x0F) + dot2 * (s2 & 0x0F);
                summs += bs1 * (s1 >> 4)     + bs2 * (s2 >> 4);
            }
            sumf += y[ibl].d * (d * (float)isum - dmin * (float)summs);
            ql += 0;
        }
        out[row] = sumf;
    }
}

/* Single-row entry (row 0), kept for the generic vec_dot() dispatcher. */
float vec_dot_q2_k_r4_q8_k(const void *vx, const void *vy, int n) {
    float o[4] = {0, 0, 0, 0};
    vec_dot_q2_k_r4_q8_k_batch4(vx, vy, n, o, 4);
    return o[0];
}


/* ================================================================
 * IQ3_XXS (ggml type 18)
 * ================================================================ */

void dequantize_row_iq3_xxs(const void *src, float *dst, int n) {
    const block_iq3_xxs *x = (const block_iq3_xxs *)src;
    const int nb = n / QK_K;
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;                       /* grid indices, 64 bytes */
        const uint8_t *scales_and_signs = qs + QK_K / 4;   /* 32 bytes */
        float *y = dst + (size_t)i * QK_K;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            uint32_t aux32;
            memcpy(&aux32, scales_and_signs + 4 * ib32, sizeof(uint32_t));
            const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                const uint8_t *grid1 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 0]);
                const uint8_t *grid2 = (const uint8_t *)(iq3xxs_grid + qs[2 * l + 1]);
                for (int j = 0; j < 4; ++j) {
                    y[j + 0] = db * (float)grid1[j] * ((signs & kmask_iq2xs[j + 0]) ? -1.0f : 1.0f);
                    y[j + 4] = db * (float)grid2[j] * ((signs & kmask_iq2xs[j + 4]) ? -1.0f : 1.0f);
                }
                y += 8;
            }
            qs += 8;
        }
    }
}

/* ================================================================
 * IQ3_XXS x Q8_K: SIMD vec_dot (decode GEMV)
 * ================================================================
 * block_iq3_xxs holds, per 256 values: d (fp16), 64 bytes of grid indices
 * (qs[0..63]) and 32 bytes scales_and_signs (qs[64..95]). Per 32-value
 * sub-block ib32:
 *   aux32 = sas[4*ib32..+3]; db = 0.25 * d * (2*(aux32>>28) + 1)
 *   for l in 0..3: signs = ksigns_iq2xs[(aux32 >> 7*l) & 127]
 *                  g1 = iq3xxs_grid[qs[2*l+0]], g2 = iq3xxs_grid[qs[2*l+1]]
 *                  8 values = four from g1 then four from g2, each negated
 *                  where the matching `signs` bit is set
 *
 * The grid entries are u8 lanes in 0x04..0x3e, i.e. small enough to serve as
 * the UNSIGNED operand of maddubs (u8 * s8). The sign mask is therefore applied
 * to the Q8_K ACTIVATIONS (sign_epi8(q8, +-1)) instead of the weights, which
 * keeps the grid values unsigned and lets the whole block be an exact integer
 * dot. The per-sub-block scale (2*ls+1) is folded in by the madd_epi16 that
 * widens the products, and the 0.25*d*(...) factor via the float accumulator.
 *
 * Ported from ik_llama.cpp's ggml_vec_dot_iq3_xxs_q8_K (AVX2 + NEON forms).
 * ================================================================ */

/* +-1 sign mask per value, derived from ksigns_iq2xs: byte j of the mask for
 * index i is -1 when bit j of ksigns_iq2xs[i] is set. Built once on first use
 * (no extra 1 KB table, keeps the binary small and the code portable). */
static int8_t iq3xxs_sign_tab[128][8];
static int iq3xxs_sign_tab_ready = 0;
static void iq3xxs_sign_init(void) {
    if (iq3xxs_sign_tab_ready) return;
    for (int i = 0; i < 128; ++i)
        for (int j = 0; j < 8; ++j)
            iq3xxs_sign_tab[i][j] = (int8_t)((ksigns_iq2xs[i] & kmask_iq2xs[j]) ? -1 : 1);
    /* Benign race: every writer stores the same bytes. */
    iq3xxs_sign_tab_ready = 1;
}

/* ---- Portable f32 x Q8_K block dot (used by the R4/R8 GEMVs) ----
 * Kept outside the #if defined(__AVX2__) region below so the R4/R8 GEMVs,
 * which are always compiled, can call it on every target. The AVX2 body is
 * selected per-architecture inside the function; the scalar body is what
 * DJGPP/ARM/PPC builds and the strict-C99 build get.
 */
/* Dot of a float row against one Q8_K block (256 values), AVX2.
 *
 * NOTE on the two int8->int32 widenings below: each FMA consumes 8 float
 * weights, so the second one needs activation bytes i+8..i+15. Taking them
 * with _mm_srli_si128(lo, 8) is REQUIRED -- using the high 128-bit lane
 * (_mm256_extracti128_si256(qi, 1)) instead reads bytes i+16..i+23, which
 * both skips 8 activations per 16 and double-counts the first 8. That mistake
 * was present here and made every R4/R8 GEMV produce garbage while still
 * looking plausible (the products stay correlated in magnitude). Verified
 * against a scalar double loop: 0 mismatches after the fix, ~1e2 error before. */
static float r4_f32_q8k_dot(const float *w, const block_q8_K *y) {
    const int8_t *q8 = y->qs;
#if defined(__AVX2__)
    __m256 acc = _mm256_setzero_ps();
    for (int i = 0; i < QK_K; i += 16) {
        const __m128i lo = _mm_loadu_si128((const __m128i *)(q8 + i));
        const __m256 wl = _mm256_loadu_ps(w + i);
        const __m256 wh = _mm256_loadu_ps(w + i + 8);
        acc = _mm256_fmadd_ps(wl, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(lo)), acc);
        acc = _mm256_fmadd_ps(wh, _mm256_cvtepi32_ps(_mm256_cvtepi8_epi32(_mm_srli_si128(lo, 8))), acc);
    }
    {   /* local hsum: iq3xxs_hsum() lives inside the AVX2-only block below,
         * and this function must compile on every target. */
        __m128 hs = _mm_add_ps(_mm256_castps256_ps128(acc), _mm256_extractf128_ps(acc, 1));
        hs = _mm_add_ps(hs, _mm_movehl_ps(hs, hs));
        hs = _mm_add_ss(hs, _mm_shuffle_ps(hs, hs, 0x55));
        return _mm_cvtss_f32(hs) * y->d;
    }
#else
    float s = 0.0f;
    for (int i = 0; i < QK_K; ++i) s += w[i] * (float)q8[i];
    return s * y->d;
#endif
}

#if defined(__AVX2__)
/* hsum of 8 floats */
static inline float iq3xxs_hsum(__m256 v) {
    __m128 s = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    s = _mm_add_ps(s, _mm_movehl_ps(s, s));
    s = _mm_add_ss(s, _mm_shuffle_ps(s, s, 0x55));
    return _mm_cvtss_f32(s);
}
/* Four grid u32 entries -> one __m256i of 32 u8 values. */
static inline __m256i iq3xxs_grid8(const uint8_t *q) {
    return _mm256_set_epi32((int)iq3xxs_grid[q[7]], (int)iq3xxs_grid[q[6]],
                            (int)iq3xxs_grid[q[5]], (int)iq3xxs_grid[q[4]],
                            (int)iq3xxs_grid[q[3]], (int)iq3xxs_grid[q[2]],
                            (int)iq3xxs_grid[q[1]], (int)iq3xxs_grid[q[0]]);
}

/* One 32-bit aux32 (4 sign masks) -> __m256i of 32 +-1 int8 values. */
static inline __m256i iq3xxs_signs(const uint32_t aux32) {
    const int8_t *s = (const int8_t *)iq3xxs_sign_tab;
    return _mm256_set_epi64x(
        (long long)(*(const int64_t *)(s + 8 * (size_t)((aux32 >> 21) & 127))),
        (long long)(*(const int64_t *)(s + 8 * (size_t)((aux32 >> 14) & 127))),
        (long long)(*(const int64_t *)(s + 8 * (size_t)((aux32 >>  7) & 127))),
        (long long)(*(const int64_t *)(s + 8 * (size_t)((aux32 >>  0) & 127))));
}
#endif /* __AVX2__ */

#if defined(__AVX2__)
static float vec_dot_iq3_xxs_q8_k_avx2(const void *vx, const void *vy, int n) {
    const block_iq3_xxs *x = (const block_iq3_xxs *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    __m256 accumf = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32_lookup(x[i].d) * y[i].d;
        const uint8_t *q3 = x[i].qs;                    /* 64 grid indices */
        const uint8_t *gas = x[i].qs + QK_K / 4;        /* 32 scales_and_signs */
        const int8_t *q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q2_1 = iq3xxs_grid8(q3); q3 += 8;
            const __m256i q2_2 = iq3xxs_grid8(q3); q3 += 8;
            uint32_t aux32[2];
            memcpy(aux32, gas, 8); gas += 8;
            const __m256i q8s_1 = _mm256_sign_epi8(q8_1, iq3xxs_signs(aux32[0]));
            const __m256i q8s_2 = _mm256_sign_epi8(q8_2, iq3xxs_signs(aux32[1]));
            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const int ls1 = (int)(aux32[0] >> 28);
            const int ls2 = (int)(aux32[1] >> 28);
            /* |sum| <= 2 * 62 * 254 * 16 = 503k, fits int32 comfortably. */
            sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(dot1, _mm256_set1_epi16((short)(2 * ls1 + 1))));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(dot2, _mm256_set1_epi16((short)(2 * ls2 + 1))));
        }
        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d),
                                 _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }
    /* db carried 0.25 * (2*ls+1) but the grid part already used 2*ls+1, so
     * scale by 0.25 here (matches ik_llama's `0.25f * hsum`). */
    return 0.25f * iq3xxs_hsum(accumf);
}
#endif /* __AVX2__ */

#if defined(__ARM_NEON)
/* Build a uint32x4_t from 4 indexed grid lookups. */
static inline uint32x4_t iq3xxs_grid_vec_neon(const uint8_t *q, int off) {
    uint32x4_t v = vld1q_dup_u32((const uint32_t *)&iq3xxs_grid[q[off]]);
    v = vsetq_lane_u32(iq3xxs_grid[q[off+1]], v, 1);
    v = vsetq_lane_u32(iq3xxs_grid[q[off+2]], v, 2);
    v = vsetq_lane_u32(iq3xxs_grid[q[off+3]], v, 3);
    return v;
}

static float vec_dot_iq3_xxs_q8_k_neon(const void *vx, const void *vy, int n) {
    const block_iq3_xxs *x = (const block_iq3_xxs *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32_lookup(x[i].d) * y[i].d;
        const uint8_t *q3 = x[i].qs;
        const uint8_t *gas = x[i].qs + QK_K / 4;
        const int8_t *q8 = y[i].qs;
        float sumf1 = 0.0f, sumf2 = 0.0f;

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const int8x16_t q8a = vld1q_s8(q8 +  0), q8b = vld1q_s8(q8 + 16);
            const int8x16_t q8c = vld1q_s8(q8 + 32), q8d = vld1q_s8(q8 + 48);
            q8 += 64;
            uint32_t aux32[2];
            memcpy(aux32, gas, 8); gas += 8;
            /* Grid -> u8 values held in an s8 register, then multiply by the
             * +-1 sign mask (vmulq_s8 is exact for these small magnitudes). */
            /* 16 grid lookups -> 4 x uint32x4_t, each covering 16 grid values.
             * s0..s3 each have 16 sign bytes; the grids must match 1:1. */
            const uint32x4_t g0 = iq3xxs_grid_vec_neon(q3, 0);
            const uint32x4_t g1 = iq3xxs_grid_vec_neon(q3, 4);
            const uint32x4_t g2 = iq3xxs_grid_vec_neon(q3, 8);
            const uint32x4_t g3 = iq3xxs_grid_vec_neon(q3, 12);
            q3 += 16;
            const int8_t *s = (const int8_t *)iq3xxs_sign_tab;
            int8x16_t s0 = vcombine_s8(vld1_s8(s + 8 * (size_t)((aux32[0] >>  0) & 127)),
                                       vld1_s8(s + 8 * (size_t)((aux32[0] >>  7) & 127)));
            int8x16_t s1 = vcombine_s8(vld1_s8(s + 8 * (size_t)((aux32[0] >> 14) & 127)),
                                       vld1_s8(s + 8 * (size_t)((aux32[0] >> 21) & 127)));
            int8x16_t s2 = vcombine_s8(vld1_s8(s + 8 * (size_t)((aux32[1] >>  0) & 127)),
                                       vld1_s8(s + 8 * (size_t)((aux32[1] >>  7) & 127)));
            int8x16_t s3 = vcombine_s8(vld1_s8(s + 8 * (size_t)((aux32[1] >> 14) & 127)),
                                       vld1_s8(s + 8 * (size_t)((aux32[1] >> 21) & 127)));
            const int8x16_t w0 = vmulq_s8(s0, vreinterpretq_s8_u32(g0));
            const int8x16_t w1 = vmulq_s8(s1, vreinterpretq_s8_u32(g1));
            const int8x16_t w2 = vmulq_s8(s2, vreinterpretq_s8_u32(g2));
            const int8x16_t w3 = vmulq_s8(s3, vreinterpretq_s8_u32(g3));
#if defined(__ARM_FEATURE_DOTPROD) || defined(__ARM_FEATURE_MATMUL_INT8)
            int32x4_t p1 = vdotq_s32(vdupq_n_s32(0), w0, q8a);
            p1 = vdotq_s32(p1, w1, q8b);
            int32x4_t p2 = vdotq_s32(vdupq_n_s32(0), w2, q8c);
            p2 = vdotq_s32(p2, w3, q8d);
            const int32_t r1 = vaddvq_s32(p1), r2 = vaddvq_s32(p2);
#else
            /* Portable fallback: widen to int16 pairs and sum manually. */
            int32_t r1 = 0, r2 = 0;
            const int8_t *wp[4] = { (const int8_t *)&w0, (const int8_t *)&w1,
                                    (const int8_t *)&w2, (const int8_t *)&w3 };
            const int8_t *yp[4] = { (const int8_t *)&q8a, (const int8_t *)&q8b,
                                    (const int8_t *)&q8c, (const int8_t *)&q8d };
            for (int t = 0; t < 2; ++t)
                for (int j = 0; j < 16; ++j) r1 += (int32_t)wp[t][j] * (int32_t)yp[t][j];
            for (int t = 2; t < 4; ++t)
                for (int j = 0; j < 16; ++j) r2 += (int32_t)wp[t][j] * (int32_t)yp[t][j];
#endif
            sumf1 += (float)r1 * (float)(2 * (int)(aux32[0] >> 28) + 1);
            sumf2 += (float)r2 * (float)(2 * (int)(aux32[1] >> 28) + 1);
        }
        sumf += d * (sumf1 + sumf2);
    }
    /* d is 0.25 * fp16_d * y.d, and the grid sums used (2*ls+1): net 0.25. */
    return 0.25f * sumf;
}
#endif /* __ARM_NEON */

/* Portable scalar reference / fallback: exact same integer arithmetic as the
 * SIMD kernels above, so it doubles as the validation oracle for them. */
static float vec_dot_iq3_xxs_q8_k_scalar(const void *vx, const void *vy, int n) {
    const block_iq3_xxs *x = (const block_iq3_xxs *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float sumf = 0.0f;

    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32_lookup(x[i].d) * y[i].d;
        const uint8_t *qs = x[i].qs;
        const uint8_t *sas = qs + QK_K / 4;
        const int8_t *q8 = y[i].qs;
        float blk = 0.0f;
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            uint32_t aux32;
            memcpy(&aux32, sas + 4 * ib32, sizeof aux32);
            int32_t isum = 0;
            for (int l = 0; l < 4; ++l) {
                const uint8_t signs = ksigns_iq2xs[(aux32 >> (7 * l)) & 127];
                const uint8_t *g1 = (const uint8_t *)&iq3xxs_grid[qs[2 * l + 0]];
                const uint8_t *g2 = (const uint8_t *)&iq3xxs_grid[qs[2 * l + 1]];
                for (int j = 0; j < 4; ++j)
                    isum += (int32_t)g1[j] * ((signs & kmask_iq2xs[j]) ? -q8[j] : q8[j]);
                for (int j = 0; j < 4; ++j)
                    isum += (int32_t)g2[j] * ((signs & kmask_iq2xs[j + 4]) ? -q8[j + 4] : q8[j + 4]);
                q8 += 8;
            }
            blk += (float)isum * (float)(2 * (int)(aux32 >> 28) + 1);
            qs += 8;
        }
        sumf += d * blk;
    }
    /* 0.25 from db = d * 0.5 * (0.5 + ls) = 0.25 * d * (2*ls+1) */
    return 0.25f * sumf;
}

/* Public GEMV entry point: pick the widest available kernel. */
#if defined(__AVX2__)
/* R4 sign mask for ONE 8-value run j: 4 bits -> 4 bytes of +-1.
 * Mirrors the plain kernel's iq3xxs_signs(), except that the R4 word stores
 * its 7-bit sign code scrambled, so the caller passes the already-unscrambled
 * nibble. Replicated to both 128-bit halves so it lines up with the q2 vector,
 * whose 8 grid words occupy 32 bytes in index order q[0..7]. */
static inline __m256i iq3xxs_r4_sign_nibble(unsigned nib) {
    const __m128i m = _mm_setr_epi8(
        (char)((nib & 1) ? -1 : 1), (char)((nib & 1) ? -1 : 1),
        (char)((nib & 1) ? -1 : 1), (char)((nib & 1) ? -1 : 1),
        (char)((nib & 2) ? -1 : 1), (char)((nib & 2) ? -1 : 1),
        (char)((nib & 2) ? -1 : 1), (char)((nib & 2) ? -1 : 1),
        (char)((nib & 4) ? -1 : 1), (char)((nib & 4) ? -1 : 1),
        (char)((nib & 4) ? -1 : 1), (char)((nib & 4) ? -1 : 1),
        (char)((nib & 8) ? -1 : 1), (char)((nib & 8) ? -1 : 1),
        (char)((nib & 8) ? -1 : 1), (char)((nib & 8) ? -1 : 1));
    return _mm256_set_m128i(m, m);
}
#endif

/* IQ3_XXS_R4 x Q8_K GEMV: 4 interleaved weight rows x 1 activation row.
 *
 * Dequantize each of the 4 rows with dequantize_row_iq3_xxs_r4_single() (which is
 * bit-exact against the plain IQ3_XXS file) into a stack buffer, then run a
 * vectorised float dot. One trusted decode path, vectorised arithmetic -- rather
 * than a second fused integer kernel that has to be re-verified against it.
 * PICOLM_R4_SELFCHECK=1 validates the result against the generic dequant ref.
 */
void vec_dot_iq3_xxs_r4_q8_k(const void *vx, const void *vy, int n, float *out, int nrows) {
    const char *wp = (const char *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    /* Interleaved group stride: one block of the group holds ALL rpb rows,
     * so consecutive blocks sit sizeof(block) apart in memory but only
     * sizeof(block)/rpb apart per logical row. Advance by the byte stride;
     * `blocks + i` would step rpb times too far. */
    const size_t block_stride = sizeof(block_iq3_xxs_r4);
    const int nr = (nrows > 0 && nrows < 4) ? nrows : 4;
    float wbuf[QK_K];
    for (int r = 0; r < nr; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < nb; ++i) {
            dequantize_row_iq3_xxs_r4_single((const block_iq3_xxs_r4 *)(wp + (size_t)i * block_stride),
                                             wbuf, QK_K, r);
            acc += r4_f32_q8k_dot(wbuf, &y[i]);
        }
        out[r] = acc;
    }
#if defined(PICOLM_R4_SELFCHECK_BUILD)
    {
        float ref[4];
        vec_dot_r4_q8_k_dequant_ref(vx, vy, n, ref, nr,
            (void (*)(const void *, float *, int, int))dequantize_row_iq3_xxs_r4_single,
            sizeof(block_iq3_xxs_r4));
        for (int r = 0; r < nr; ++r) {
            double e = fabs((double)ref[r] - (double)out[r]);
            double m = fabs((double)ref[r]) > 1e-6 ? fabs((double)ref[r]) : 1.0;
            if (e > 1e-4 * m)
                fprintf(stderr, "R4 SELFCHECK FAIL row %d got=%.6f ref=%.6f rel=%.2e\n",
                        r, (double)out[r], (double)ref[r], e / m);
        }
    }
#endif
}

void vec_dot_iq4_xs_r8_q8_k(const void *vx, const void *vy, int n, float *out, int nrows) {
    const int nb = n / QK_K;
    const char *wp = (const char *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    /* See vec_dot_iq3_xxs_r4_q8_k: byte stride, not pointer arithmetic, and
     * honour nrows (8 rows here, not 4). */
    const size_t block_stride = sizeof(block_iq4_xs_r8);
    const int nr = (nrows > 0 && nrows < 8) ? nrows : 8;
    float wbuf[QK_K];
    for (int r = 0; r < nr; ++r) {
        float acc = 0.0f;
        for (int i = 0; i < nb; ++i) {
            dequantize_row_iq4_xs_r8_single((const block_iq4_xs_r8 *)(wp + (size_t)i * block_stride),
                                             wbuf, QK_K, r);
            acc += r4_f32_q8k_dot(wbuf, &y[i]);
        }
        out[r] = acc;
    }
}

float vec_dot_iq3_xxs_q8_k(const void *vx, const void *vy, int n) {
    if (n % QK_K) return vec_dot_iq3_xxs_q8_k_scalar(vx, vy, n);
    iq3xxs_sign_init();
#if defined(__AVX2__)
    return vec_dot_iq3_xxs_q8_k_avx2(vx, vy, n);
#elif defined(__ARM_NEON)
    return vec_dot_iq3_xxs_q8_k_neon(vx, vy, n);
#else
    return vec_dot_iq3_xxs_q8_k_scalar(vx, vy, n);
#endif
}

/* ---- Multi-column IQ3_XXS dot: decode each weight block ONCE, apply to NC columns ----
 *
 * vec_dot_iq3_xxs_q8_k() above redoes the expensive part (8 scalar grid loads, 4
 * sign-table loads, per 64 weights) for every activation column. In MoE prefill each
 * expert only sees a handful of rows, which is below the decode-once R8 engine's gate
 * (its repack costs ~5x the per-weight decode of this dot, so it only pays from about
 * 6 columns up), so the table GEMM ran this single-column dot ncols times:
 * flat ~1.6 ms per column for a 2048x7168 matrix, no amortisation at all.
 *
 * This kernel does the same integer work per column, in the same order, with the same
 * float accumulation (per-column accumulator, fmadd(d_w*d_y, sumi) per block, hsum,
 * *0.25), so results are BIT-IDENTICAL to calling vec_dot_iq3_xxs_q8_k per column:
 * the integer part is exact (maddubs cannot saturate here: grid <= 62, |q8| <= 127)
 * and folding sumi1/sumi2 into one accumulator only reorders exact int32 additions.
 * Columns are processed 8/4/2/1 at a time; ystride is the byte stride between
 * activation columns (nb * sizeof(block_q8_K)). */
#if defined(__AVX2__)
/* s += d1*sc1 + d2*sc2 (int16 pairs -> int32). With AVX512-VNNI+VL the madd and the add
 * fuse into one dpwssd; same exact int32 sums, one fewer uop per 32 weights. */
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
#define IQ3_MADD2(s_, d1_, sc1_, d2_, sc2_) \
    (s_) = _mm256_dpwssd_epi32(_mm256_dpwssd_epi32((s_), (d1_), (sc1_)), (d2_), (sc2_));
#else
#define IQ3_MADD2(s_, d1_, sc1_, d2_, sc2_) \
    (s_) = _mm256_add_epi32((s_), _mm256_add_epi32(_mm256_madd_epi16((d1_), (sc1_)), \
                                                   _mm256_madd_epi16((d2_), (sc2_))));
#endif
#define IQ3_INIT(c) if ((c) < nc_) { accf[c] = _mm256_setzero_ps(); yp[c] = (const block_q8_K *)(yb + (size_t)(c) * ys); }
#define IQ3_ZERO(c) if ((c) < nc_) { s[c] = _mm256_setzero_si256(); q8p[c] = yp[c][i].qs; }
#define IQ3_ACC(c) if ((c) < nc_) {                                                           \
        const __m256i a1 = _mm256_loadu_si256((const __m256i *)q8p[c]);                       \
        const __m256i a2 = _mm256_loadu_si256((const __m256i *)(q8p[c] + 32)); q8p[c] += 64;   \
        const __m256i d1 = _mm256_maddubs_epi16(q2_1, _mm256_sign_epi8(a1, sg1));             \
        const __m256i d2 = _mm256_maddubs_epi16(q2_2, _mm256_sign_epi8(a2, sg2));             \
        IQ3_MADD2(s[c], d1, sc1, d2, sc2) }
#define IQ3_FIN(c) if ((c) < nc_) accf[c] = _mm256_fmadd_ps(_mm256_set1_ps(dw * yp[c][i].d),   \
                                          _mm256_cvtepi32_ps(s[c]), accf[c]);
#define IQ3_OUT(c) if ((c) < nc_) res[c] = 0.25f * iq3xxs_hsum(accf[c]);
#define IQ3_ALL(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#define IQ3_DOTN_DEF(NC)                                                                     \
static void iq3xxs_dotn_##NC(const block_iq3_xxs *x, const char *yb, size_t ys, int nb,       \
                             float *res) {                                                   \
    const int nc_ = NC; __m256 accf[8]; __m256i s[8]; const block_q8_K *yp[8]; const int8_t *q8p[8];             \
    IQ3_ALL(IQ3_INIT)                                                                        \
    for (int i = 0; i < nb; ++i) {                                                           \
        const float dw = fp16_to_fp32_lookup(x[i].d);                                        \
        const uint8_t *q3 = x[i].qs, *gas = x[i].qs + QK_K / 4;                              \
        IQ3_ALL(IQ3_ZERO)                                                                    \
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {                                    \
            const __m256i q2_1 = iq3xxs_grid8(q3); q3 += 8;                                  \
            const __m256i q2_2 = iq3xxs_grid8(q3); q3 += 8;                                  \
            uint32_t aux32[2]; memcpy(aux32, gas, 8); gas += 8;                              \
            const __m256i sg1 = iq3xxs_signs(aux32[0]), sg2 = iq3xxs_signs(aux32[1]);        \
            const __m256i sc1 = _mm256_set1_epi16((short)(2 * (int)(aux32[0] >> 28) + 1));   \
            const __m256i sc2 = _mm256_set1_epi16((short)(2 * (int)(aux32[1] >> 28) + 1));   \
            IQ3_ALL(IQ3_ACC)                                                                 \
        }                                                                                    \
        IQ3_ALL(IQ3_FIN)                                                                     \
    }                                                                                        \
    IQ3_ALL(IQ3_OUT)                                                                         \
}
IQ3_DOTN_DEF(1)
IQ3_DOTN_DEF(2)
IQ3_DOTN_DEF(3)
IQ3_DOTN_DEF(4)
IQ3_DOTN_DEF(5)
IQ3_DOTN_DEF(6)
IQ3_DOTN_DEF(7)
IQ3_DOTN_DEF(8)
#undef IQ3_DOTN_DEF
#undef IQ3_ALL
#undef IQ3_OUT
#undef IQ3_FIN
#undef IQ3_ACC
#undef IQ3_ZERO
#undef IQ3_INIT
#undef IQ3_MADD2
#endif /* __AVX2__ */

/* ---- AVX-512 VNNI flavour of the multi-column kernel -----------------------------------
 *
 * Same decode-once structure, but a 64-weight tile is ONE zmm of grid bytes plus a 64-bit
 * sign mask, and per column the MAC part is: mask-negate the activations where the weight
 * is negative, dpbusd (u8 grid x s8 act -> 16 int32, each a 4-product partial), and
 * dpwssd with the per-32-group scale (2*ls+1) folded in (lanes 0-7 = first group, 8-15 =
 * second). That is 3 ALU uops per 64 MACs per column against 8 for the 256-bit kernel.
 * Integer-exact (|partial| <= 4*62*127 fits the int16 view dpwssd takes); the two zmm
 * halves are folded to the 8-lane layout the single-column dot accumulates in, so the
 * float accumulation order -- and therefore every output bit -- is unchanged. */
#if defined(__AVX2__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
static inline uint32_t iq3xxs_mask32(const uint32_t a) {
    return (uint32_t)ksigns_iq2xs[a & 127] | ((uint32_t)ksigns_iq2xs[(a >> 7) & 127] << 8) |
           ((uint32_t)ksigns_iq2xs[(a >> 14) & 127] << 16) | ((uint32_t)ksigns_iq2xs[(a >> 21) & 127] << 24);
}
static inline uint64_t iq3xxs_mask64(const uint32_t a0, const uint32_t a1) {
    /* (A gather + pack version of this measured SLOWER than 8 scalar table loads.) */
    return (uint64_t)iq3xxs_mask32(a0) | ((uint64_t)iq3xxs_mask32(a1) << 32);
}
#define IQZ_INIT(c) if ((c) < nc_) { accf[c] = _mm256_setzero_ps(); yp[c] = (const block_q8_K *)(yb + (size_t)(c) * ys); }
#define IQZ_ZERO(c) if ((c) < nc_) { s[c] = _mm512_setzero_si512(); q8p[c] = yp[c][i].qs; }
#define IQZ_ACC(c) if ((c) < nc_) {                                                          \
        const __m512i a_ = _mm512_loadu_si512((const void *)q8p[c]); q8p[c] += 64;            \
        const __m512i as_ = _mm512_mask_sub_epi8(a_, kmask, zero, a_);                        \
        const __m512i t_ = _mm512_dpbusd_epi32(zero, G, as_);                                 \
        s[c] = _mm512_dpwssd_epi32(s[c], t_, scv); }
#define IQZ_FIN(c) if ((c) < nc_) {                                                          \
        const __m256i s8_ = _mm256_add_epi32(_mm512_castsi512_si256(s[c]),                    \
                                             _mm512_extracti64x4_epi64(s[c], 1));             \
        accf[c] = _mm256_fmadd_ps(_mm256_set1_ps(dw * yp[c][i].d), _mm256_cvtepi32_ps(s8_), accf[c]); }
#define IQZ_OUT(c) if ((c) < nc_) res[c] = 0.25f * iq3xxs_hsum(accf[c]);
#define IQZ_ALL(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#define IQZ_DOTN_DEF(NC)                                                                     \
static void iq3xxs_dotz_##NC(const block_iq3_xxs *x, const char *yb, size_t ys, int nb,       \
                             float *res) {                                                   \
    const int nc_ = NC; __m256 accf[8]; __m512i s[8];                                        \
    const block_q8_K *yp[8]; const int8_t *q8p[8];                                           \
    const __m512i zero = _mm512_setzero_si512();                                             \
    IQZ_ALL(IQZ_INIT)                                                                        \
    for (int i = 0; i < nb; ++i) {                                                           \
        const float dw = fp16_to_fp32_lookup(x[i].d);                                        \
        const uint8_t *q3 = x[i].qs, *gas = x[i].qs + QK_K / 4;                              \
        IQZ_ALL(IQZ_ZERO)                                                                    \
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {                                    \
            const __m512i G = _mm512_i32gather_epi32(                                        \
                    _mm512_cvtepu8_epi32(_mm_loadu_si128((const __m128i *)q3)),              \
                    (const void *)iq3xxs_grid, 4);                                           \
            q3 += 16;                                                                        \
            uint32_t aux32[2]; memcpy(aux32, gas, 8); gas += 8;                              \
            const __mmask64 kmask = _cvtu64_mask64(iq3xxs_mask64(aux32[0], aux32[1]));       \
            const __m512i scv = _mm512_mask_blend_epi32((__mmask16)0xFF00,                   \
                    _mm512_set1_epi32(2 * (int)(aux32[0] >> 28) + 1),                        \
                    _mm512_set1_epi32(2 * (int)(aux32[1] >> 28) + 1));                       \
            IQZ_ALL(IQZ_ACC)                                                                 \
        }                                                                                    \
        IQZ_ALL(IQZ_FIN)                                                                     \
    }                                                                                        \
    IQZ_ALL(IQZ_OUT)                                                                         \
}
IQZ_DOTN_DEF(1)
IQZ_DOTN_DEF(2)
IQZ_DOTN_DEF(3)
IQZ_DOTN_DEF(4)
IQZ_DOTN_DEF(5)
IQZ_DOTN_DEF(6)
IQZ_DOTN_DEF(7)
IQZ_DOTN_DEF(8)
#undef IQZ_DOTN_DEF
#undef IQZ_ALL
#undef IQZ_OUT
#undef IQZ_FIN
#undef IQZ_ACC
#undef IQZ_ZERO
#undef IQZ_INIT
#define IQ3_HAVE_Z 1
#endif

/* Column count from which the decode-once R8 engine beats the fused multi-column dot, measured
 * single-thread on the MoE shapes (2048x7168, 7168x2048):
 *   vector R8 decode (default):  AVX-512 VNNI fused kernel 16, 256-bit fused kernel / AVX2 R8t 10
 *   reference scalar decode:     32 / 18  (its ~7 ms fixed decode cost per matrix is what pushed
 *                                          the crossover out; PICOLM_IQ3_VDEC=0)
 * PICOLM_IQ3_Z=0 selects the 256-bit fused kernel. */
int picolm_iq3xxs_cols_gate(void)
{
    const int vdec = picolm_iq3xxs_vdec_enabled();
#if defined(IQ3_HAVE_Z)
    const char *e = getenv("PICOLM_IQ3_Z");
    const int z = !(e && atoi(e) == 0);
    return z ? (vdec ? 16 : 32) : (vdec ? 10 : 18);
#else
    return vdec ? 10 : 18;
#endif
}

void vec_dot_iq3_xxs_q8_k_cols(const void *vx, const void *vy, size_t ystride, int nc, int n,
                               float *res)
{
#if defined(__AVX2__)
    if (n % QK_K == 0) {
        iq3xxs_sign_init();
        const block_iq3_xxs *x = (const block_iq3_xxs *)vx;
        const char *y = (const char *)vy;
        const int nb = n / QK_K;
        /* One decode per group of up to 8 columns: remainders get their own exact-NC kernel. */
#if defined(IQ3_HAVE_Z)
        static int use_z = -1;                 /* PICOLM_IQ3_Z=0: 256-bit kernels, for A/B timing */
        if (use_z < 0) { const char *e = getenv("PICOLM_IQ3_Z"); use_z = !(e && atoi(e) == 0); }
        if (use_z) {
            int c = 0;
            while (c < nc) {
                const int g = (nc - c >= 8) ? 8 : (nc - c);
                const char *yc = y + (size_t)c * ystride; float *rc = res + c;
                switch (g) {
                case 8: iq3xxs_dotz_8(x, yc, ystride, nb, rc); break;
                case 7: iq3xxs_dotz_7(x, yc, ystride, nb, rc); break;
                case 6: iq3xxs_dotz_6(x, yc, ystride, nb, rc); break;
                case 5: iq3xxs_dotz_5(x, yc, ystride, nb, rc); break;
                case 4: iq3xxs_dotz_4(x, yc, ystride, nb, rc); break;
                case 3: iq3xxs_dotz_3(x, yc, ystride, nb, rc); break;
                case 2: iq3xxs_dotz_2(x, yc, ystride, nb, rc); break;
                default: iq3xxs_dotz_1(x, yc, ystride, nb, rc); break;
                }
                c += g;
            }
            return;
        }
#endif
        int c = 0;
        while (c < nc) {
            const int g = (nc - c >= 8) ? 8 : (nc - c);
            const char *yc = y + (size_t)c * ystride; float *rc = res + c;
            switch (g) {
            case 8: iq3xxs_dotn_8(x, yc, ystride, nb, rc); break;
            case 7: iq3xxs_dotn_7(x, yc, ystride, nb, rc); break;
            case 6: iq3xxs_dotn_6(x, yc, ystride, nb, rc); break;
            case 5: iq3xxs_dotn_5(x, yc, ystride, nb, rc); break;
            case 4: iq3xxs_dotn_4(x, yc, ystride, nb, rc); break;
            case 3: iq3xxs_dotn_3(x, yc, ystride, nb, rc); break;
            case 2: iq3xxs_dotn_2(x, yc, ystride, nb, rc); break;
            default: iq3xxs_dotn_1(x, yc, ystride, nb, rc); break;
            }
            c += g;
        }
        return;
    }
#endif
    for (int c = 0; c < nc; ++c)
        res[c] = vec_dot_iq3_xxs_q8_k(vx, (const char *)vy + (size_t)c * ystride, n);
}

/* Scalars exposed for the kernel checker (tests/kq_gemm_check.c). */
float vec_dot_iq3_xxs_q8_k_ref(const void *vx, const void *vy, int n) {
    iq3xxs_sign_init();
    return vec_dot_iq3_xxs_q8_k_scalar(vx, vy, n);
}

/* ================================================================
 * Standard GGUF IQ grid quants: IQ2_XXS, IQ2_XS, IQ1_S, IQ3_S, IQ2_S, IQ1_M
 * (256-value blocks, ids 16/17/19/21/22/29)
 *
 * Ported from ggml-org/llama.cpp ggml/src/ggml-quants.c + ggml-common.h
 * (MIT license, Copyright (c) 2024-2025 llama.cpp authors). Grid tables and
 * decode loops are verbatim; GGML_FP16_TO_FP32 is mapped to
 * fp16_to_fp32_lookup(), GGML_RESTRICT dropped.
 *
 * ksigns_iq2xs[] / kmask_iq2xs[] are NOT redeclared here -- the IQ3_XXS code
 * above already defines them, and the tables are identical.
 *
 * Portability: plain C99 only. No __builtin_*, no intrinsics, no compiler
 * attributes, no 128-bit types. The uint64_t grid tables need a 64-bit
 * integer type, which every target (DJGPP, gcc 3.3, MSVC, 32-bit ARM) has via
 * <stdint.h>; nothing here assumes 64-bit alignment of them beyond what the
 * compiler guarantees for the array type. Only the dequantizers and the scalar
 * GEMV dispatchers live here; the vectorised paths belong with the other SIMD
 * code.
 *
 * The vec_dot_iq*_q8_k() below are deliberately the simple
 * dequantize-then-float-dot form. They are correct, and slow: no fused
 * integer MAC, and a 256-float staging buffer per block. A fused kernel or a
 * tiled GEMM is a separate, measurable change -- validate any replacement
 * against these, they are the reference.
 * ================================================================ */


/* ================= constant tables (ggml-common.h, verbatim) ================ */


/* ---- Full IQ grid lookup tables (ggml-common.h, verbatim packed format) ----

 * Keep packed types (uint64_t/uint32_t) so ggml pointer arithmetic

 * (grid + idx) advances the correct number of bytes. */

static const uint64_t iq2xxs_grid[256] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08, 0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x08080808082b0808,
    0x08080808082b082b, 0x08080808082b2b08, 0x08080808082b2b2b, 0x0808080819080819, 0x0808080819081908, 0x0808080819190808, 0x0808080819192b08, 0x08080808192b0819,
    0x08080808192b1908, 0x080808082b080808, 0x080808082b08082b, 0x080808082b082b2b, 0x080808082b2b082b, 0x0808081908080819, 0x0808081908081908, 0x0808081908190808,
    0x0808081908191919, 0x0808081919080808, 0x080808192b081908, 0x080808192b192b08, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b082b082b, 0x0808082b2b08082b,
    0x0808190808080819, 0x0808190808081908, 0x0808190808190808, 0x08081908082b0819, 0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819082b08,
    0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908082b08,
    0x08081919082b0808, 0x080819191908192b, 0x08081919192b2b19, 0x080819192b080808, 0x080819192b190819, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b19080808,
    0x0808192b2b081908, 0x0808192b2b2b1908, 0x08082b0808080808, 0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808191908, 0x08082b08082b2b08, 0x08082b0819080819,
    0x08082b0819081908, 0x08082b0819190808, 0x08082b081919082b, 0x08082b082b082b08, 0x08082b1908081908, 0x08082b1919080808, 0x08082b2b0808082b, 0x08082b2b08191908,
    0x0819080808080819, 0x0819080808081908, 0x0819080808190808, 0x08190808082b0819, 0x0819080819080808, 0x08190808192b0808, 0x081908082b081908, 0x081908082b190808,
    0x081908082b191919, 0x0819081908080808, 0x0819081908082b08, 0x08190819082b0808, 0x0819081919190808, 0x0819081919192b2b, 0x081908192b080808, 0x0819082b082b1908,
    0x0819082b19081919, 0x0819190808080808, 0x0819190808082b08, 0x08191908082b0808, 0x08191908082b1919, 0x0819190819082b19, 0x081919082b080808, 0x0819191908192b08,
    0x08191919192b082b, 0x0819192b08080808, 0x0819192b0819192b, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808, 0x08192b0819080808, 0x08192b082b080819,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b192b2b0808, 0x08192b2b19190819, 0x082b080808080808, 0x082b08080808082b, 0x082b080808082b2b, 0x082b080819081908,
    0x082b0808192b0819, 0x082b08082b080808, 0x082b08082b08082b, 0x082b0819082b2b19, 0x082b081919082b08, 0x082b082b08080808, 0x082b082b0808082b, 0x082b190808080819,
    0x082b190808081908, 0x082b190808190808, 0x082b190819080808, 0x082b19081919192b, 0x082b191908080808, 0x082b191919080819, 0x082b1919192b1908, 0x082b192b2b190808,
    0x082b2b0808082b08, 0x082b2b08082b0808, 0x082b2b082b191908, 0x082b2b2b19081908, 0x1908080808080819, 0x1908080808081908, 0x1908080808190808, 0x1908080808192b08,
    0x19080808082b0819, 0x19080808082b1908, 0x1908080819080808, 0x1908080819082b08, 0x190808081919192b, 0x19080808192b0808, 0x190808082b080819, 0x190808082b081908,
    0x190808082b190808, 0x1908081908080808, 0x19080819082b0808, 0x19080819192b0819, 0x190808192b080808, 0x190808192b081919, 0x1908082b08080819, 0x1908082b08190808,
    0x1908082b19082b08, 0x1908082b1919192b, 0x1908082b192b2b08, 0x1908190808080808, 0x1908190808082b08, 0x19081908082b0808, 0x190819082b080808, 0x190819082b192b19,
    0x190819190819082b, 0x19081919082b1908, 0x1908192b08080808, 0x19082b0808080819, 0x19082b0808081908, 0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919,
    0x19082b1908080808, 0x19082b1919192b08, 0x19082b19192b0819, 0x19082b192b08082b, 0x19082b2b19081919, 0x19082b2b2b190808, 0x1919080808080808, 0x1919080808082b08,
    0x1919080808190819, 0x1919080808192b19, 0x19190808082b0808, 0x191908082b080808, 0x191908082b082b08, 0x1919081908081908, 0x191908191908082b, 0x191908192b2b1908,
    0x1919082b2b190819, 0x191919082b190808, 0x191919082b19082b, 0x1919191908082b2b, 0x1919192b08080819, 0x1919192b19191908, 0x19192b0808080808, 0x19192b0808190819,
    0x19192b0808192b19, 0x19192b08192b1908, 0x19192b1919080808, 0x19192b2b08082b08, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b0808192b2b08,
    0x192b081908080808, 0x192b081919191919, 0x192b082b08192b08, 0x192b082b192b0808, 0x192b190808080808, 0x192b190808081919, 0x192b191908190808, 0x192b19190819082b,
    0x192b19192b081908, 0x192b2b081908082b, 0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808082b2b, 0x2b08080819080819, 0x2b0808082b08082b, 0x2b08081908081908,
    0x2b08081908192b08, 0x2b08081919080808, 0x2b08082b08190819, 0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b08190808191919, 0x2b08190819080808,
    0x2b081908192b0808, 0x2b08191908080808, 0x2b0819191908192b, 0x2b0819192b191908, 0x2b08192b08082b19, 0x2b08192b19080808, 0x2b08192b192b0808, 0x2b082b080808082b,
    0x2b082b1908081908, 0x2b082b2b08190819, 0x2b19080808081908, 0x2b19080808190808, 0x2b190808082b1908, 0x2b19080819080808, 0x2b1908082b2b0819, 0x2b1908190819192b,
    0x2b1908192b080808, 0x2b19082b19081919, 0x2b19190808080808, 0x2b191908082b082b, 0x2b19190819081908, 0x2b19191919190819, 0x2b192b082b080819, 0x2b192b19082b0808,
    0x2b2b08080808082b, 0x2b2b080819190808, 0x2b2b08082b081919, 0x2b2b081908082b19, 0x2b2b082b08080808, 0x2b2b190808192b08, 0x2b2b2b0819190808, 0x2b2b2b1908081908,
};

static const uint64_t iq2xs_grid[512] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08, 0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919, 0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919, 0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x080808082b080808,
    0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819, 0x080808082b191908, 0x080808082b192b19, 0x080808082b2b0808, 0x0808081908080819,
    0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808, 0x080808190819082b, 0x0808081908191919, 0x0808081908192b08, 0x0808081908192b2b,
    0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b, 0x0808081919081919, 0x0808081919082b08, 0x0808081919190819, 0x0808081919191908,
    0x08080819192b0808, 0x08080819192b2b08, 0x080808192b080819, 0x080808192b081908, 0x080808192b190808, 0x0808082b08080808, 0x0808082b0808082b, 0x0808082b08081919,
    0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808, 0x0808082b19080819, 0x0808082b19081908, 0x0808082b19190808, 0x0808082b19191919,
    0x0808082b2b080808, 0x0808082b2b082b2b, 0x0808190808080819, 0x0808190808081908, 0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b,
    0x0808190808191919, 0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908, 0x0808190819080808, 0x080819081908082b, 0x0808190819081919, 0x0808190819082b08,
    0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x08081908192b0808, 0x080819082b080819, 0x080819082b081908, 0x080819082b190808, 0x0808191908080808,
    0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908190819, 0x0808191908191908, 0x08081919082b0808, 0x0808191919080819, 0x0808191919081908,
    0x0808191919190808, 0x08081919192b0819, 0x080819192b080808, 0x0808192b08080819, 0x0808192b08081908, 0x0808192b08190808, 0x0808192b082b192b, 0x0808192b19080808,
    0x0808192b1908082b, 0x0808192b2b081908, 0x08082b0808080808, 0x08082b080808082b, 0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808082b2b, 0x08082b0808190819,
    0x08082b0808191908, 0x08082b08082b0808, 0x08082b08082b1919, 0x08082b0819080819, 0x08082b0819081908, 0x08082b0819190808, 0x08082b0819192b08, 0x08082b082b080808,
    0x08082b082b2b0808, 0x08082b082b2b2b2b, 0x08082b1908080819, 0x08082b1908081908, 0x08082b1908190808, 0x08082b1919080808, 0x08082b192b080819, 0x08082b192b082b19,
    0x08082b2b08080808, 0x08082b2b082b0808, 0x08082b2b082b2b08, 0x08082b2b2b19192b, 0x08082b2b2b2b0808, 0x0819080808080819, 0x0819080808081908, 0x081908080808192b,
    0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919, 0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908, 0x0819080819080808,
    0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819, 0x0819080819191908, 0x08190808192b0808, 0x08190808192b2b2b, 0x081908082b080819,
    0x081908082b081908, 0x081908082b190808, 0x0819081908080808, 0x081908190808082b, 0x0819081908081919, 0x0819081908082b08, 0x0819081908190819, 0x0819081908191908,
    0x08190819082b0808, 0x0819081919080819, 0x0819081919081908, 0x0819081919190808, 0x081908192b080808, 0x081908192b191908, 0x081908192b19192b, 0x0819082b08080819,
    0x0819082b08081908, 0x0819082b0808192b, 0x0819082b08190808, 0x0819082b19080808, 0x0819082b192b0808, 0x0819190808080808, 0x081919080808082b, 0x0819190808081919,
    0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x08191908082b0808, 0x0819190819080819, 0x0819190819081908, 0x0819190819082b19, 0x0819190819190808,
    0x08191908192b1908, 0x081919082b080808, 0x0819191908080819, 0x0819191908081908, 0x0819191908190808, 0x0819191919080808, 0x0819192b08080808, 0x0819192b08191908,
    0x0819192b19082b19, 0x08192b0808080819, 0x08192b0808081908, 0x08192b0808190808, 0x08192b080819082b, 0x08192b0819080808, 0x08192b0819191908, 0x08192b082b08192b,
    0x08192b1908080808, 0x08192b1908081919, 0x08192b19192b192b, 0x08192b2b19190819, 0x08192b2b2b2b2b19, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919,
    0x082b080808082b08, 0x082b080808082b2b, 0x082b080808190819, 0x082b080808191908, 0x082b0808082b0808, 0x082b080819080819, 0x082b080819081908, 0x082b080819190808,
    0x082b08082b080808, 0x082b08082b2b0808, 0x082b081908080819, 0x082b081908081908, 0x082b081908190808, 0x082b081919080808, 0x082b081919082b08, 0x082b0819192b1919,
    0x082b082b08080808, 0x082b082b082b082b, 0x082b082b2b080808, 0x082b082b2b2b2b08, 0x082b190808080819, 0x082b190808081908, 0x082b190808190808, 0x082b1908082b2b19,
    0x082b190819080808, 0x082b191908080808, 0x082b191919080819, 0x082b19191919082b, 0x082b19192b192b19, 0x082b192b08080819, 0x082b192b08192b2b, 0x082b192b2b2b192b,
    0x082b2b0808080808, 0x082b2b0808082b08, 0x082b2b0808082b2b, 0x082b2b08082b0808, 0x082b2b0819191919, 0x082b2b082b082b08, 0x082b2b082b2b082b, 0x082b2b19192b2b08,
    0x082b2b192b190808, 0x082b2b2b08082b08, 0x082b2b2b082b0808, 0x082b2b2b2b08082b, 0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819, 0x1908080808081908,
    0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b, 0x1908080808191919, 0x1908080808192b08, 0x19080808082b0819, 0x19080808082b1908,
    0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08, 0x1908080819082b2b, 0x1908080819190819, 0x1908080819191908, 0x19080808192b0808,
    0x19080808192b1919, 0x190808082b080819, 0x190808082b081908, 0x190808082b190808, 0x1908081908080808, 0x190808190808082b, 0x1908081908081919, 0x1908081908082b08,
    0x1908081908190819, 0x1908081908191908, 0x19080819082b0808, 0x1908081919080819, 0x1908081919081908, 0x1908081919190808, 0x190808192b080808, 0x190808192b081919,
    0x190808192b2b082b, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808, 0x1908082b0819082b, 0x1908082b082b2b19, 0x1908082b19080808, 0x1908190808080808,
    0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808190819, 0x1908190808191908, 0x1908190808192b19, 0x19081908082b0808, 0x1908190819080819,
    0x1908190819081908, 0x1908190819190808, 0x190819082b080808, 0x190819082b191908, 0x1908191908080819, 0x1908191908081908, 0x1908191908190808, 0x19081919082b1908,
    0x1908191919080808, 0x190819192b192b2b, 0x1908192b08080808, 0x1908192b08082b2b, 0x1908192b19081908, 0x1908192b19190808, 0x19082b0808080819, 0x19082b0808081908,
    0x19082b0808190808, 0x19082b0819080808, 0x19082b0819081919, 0x19082b0819191908, 0x19082b08192b082b, 0x19082b1908080808, 0x19082b1908190819, 0x19082b1919081908,
    0x19082b1919190808, 0x19082b19192b2b19, 0x19082b2b08081908, 0x1919080808080808, 0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819,
    0x1919080808191908, 0x19190808082b0808, 0x19190808082b2b08, 0x1919080819080819, 0x1919080819081908, 0x1919080819190808, 0x191908082b080808, 0x1919081908080819,
    0x1919081908081908, 0x1919081908190808, 0x1919081908191919, 0x1919081919080808, 0x191908191908082b, 0x1919082b08080808, 0x1919082b19081908, 0x1919082b2b2b2b2b,
    0x1919190808080819, 0x1919190808081908, 0x1919190808190808, 0x19191908082b0819, 0x1919190819080808, 0x19191908192b0808, 0x191919082b080819, 0x191919082b2b0819,
    0x1919191908080808, 0x1919191908082b08, 0x191919192b080808, 0x191919192b082b08, 0x1919192b082b0819, 0x1919192b192b2b08, 0x1919192b2b2b0819, 0x19192b0808080808,
    0x19192b0808191908, 0x19192b0819080819, 0x19192b0819190808, 0x19192b082b192b19, 0x19192b1908192b2b, 0x19192b1919080808, 0x19192b191908082b, 0x19192b2b2b081919,
    0x192b080808080819, 0x192b080808081908, 0x192b080808190808, 0x192b080819080808, 0x192b080819191908, 0x192b0808192b082b, 0x192b08082b08192b, 0x192b08082b2b2b19,
    0x192b081908080808, 0x192b082b082b1908, 0x192b082b19082b2b, 0x192b082b2b19082b, 0x192b190808080808, 0x192b19080819192b, 0x192b191908190808, 0x192b191919080808,
    0x192b191919081919, 0x192b19192b2b1908, 0x192b2b0808080819, 0x192b2b08192b2b2b, 0x192b2b19082b1919, 0x192b2b2b0808192b, 0x192b2b2b19191908, 0x192b2b2b192b082b,
    0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08, 0x2b08080808190819, 0x2b08080808191908, 0x2b080808082b0808, 0x2b080808082b2b2b,
    0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808082b080808, 0x2b0808082b08082b, 0x2b0808082b2b2b08, 0x2b0808082b2b2b2b, 0x2b08081908080819,
    0x2b08081908081908, 0x2b0808190808192b, 0x2b08081908190808, 0x2b08081919080808, 0x2b08081919190819, 0x2b08081919192b19, 0x2b08082b08080808, 0x2b08082b082b0808,
    0x2b08082b2b080808, 0x2b08082b2b08082b, 0x2b08082b2b2b0808, 0x2b08082b2b2b2b08, 0x2b08190808080819, 0x2b08190808081908, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190819080808, 0x2b081908192b0808, 0x2b0819082b082b19, 0x2b08191908080808, 0x2b08191919081908, 0x2b0819192b2b1919, 0x2b08192b08192b08,
    0x2b08192b192b2b2b, 0x2b082b0808080808, 0x2b082b0808082b08, 0x2b082b08082b1919, 0x2b082b0819192b2b, 0x2b082b082b080808, 0x2b082b082b08082b, 0x2b082b082b2b2b08,
    0x2b082b190808192b, 0x2b082b2b082b082b, 0x2b082b2b2b080808, 0x2b082b2b2b082b08, 0x2b082b2b2b19192b, 0x2b082b2b2b2b2b08, 0x2b19080808080819, 0x2b19080808081908,
    0x2b19080808190808, 0x2b19080819080808, 0x2b1908081919192b, 0x2b1908082b081908, 0x2b19081908080808, 0x2b190819082b082b, 0x2b190819192b1908, 0x2b19082b1919192b,
    0x2b19082b2b082b19, 0x2b19190808080808, 0x2b19190808081919, 0x2b19190819081908, 0x2b19190819190808, 0x2b19190819192b08, 0x2b191919082b2b19, 0x2b1919192b190808,
    0x2b1919192b19082b, 0x2b19192b19080819, 0x2b192b0819190819, 0x2b192b082b2b192b, 0x2b192b1919082b19, 0x2b192b2b08191919, 0x2b192b2b192b0808, 0x2b2b080808080808,
    0x2b2b08080808082b, 0x2b2b080808082b08, 0x2b2b080808082b2b, 0x2b2b0808082b0808, 0x2b2b0808082b2b2b, 0x2b2b08082b2b0808, 0x2b2b081919190819, 0x2b2b081919192b19,
    0x2b2b08192b2b192b, 0x2b2b082b08080808, 0x2b2b082b0808082b, 0x2b2b082b08082b08, 0x2b2b082b082b2b2b, 0x2b2b082b2b080808, 0x2b2b082b2b2b0808, 0x2b2b190819080808,
    0x2b2b19082b191919, 0x2b2b192b192b1919, 0x2b2b192b2b192b08, 0x2b2b2b0808082b2b, 0x2b2b2b08082b0808, 0x2b2b2b08082b082b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b0808,
    0x2b2b2b082b2b2b08, 0x2b2b2b1908081908, 0x2b2b2b192b081908, 0x2b2b2b192b08192b, 0x2b2b2b2b082b2b08, 0x2b2b2b2b082b2b2b, 0x2b2b2b2b2b190819, 0x2b2b2b2b2b2b2b2b,
};

static const uint64_t iq2s_grid[1024] = {
    0x0808080808080808, 0x080808080808082b, 0x0808080808081919, 0x0808080808082b08, 0x0808080808082b2b, 0x0808080808190819, 0x0808080808191908, 0x080808080819192b,
    0x0808080808192b19, 0x08080808082b0808, 0x08080808082b082b, 0x08080808082b1919, 0x08080808082b2b08, 0x0808080819080819, 0x0808080819081908, 0x080808081908192b,
    0x0808080819082b19, 0x0808080819190808, 0x080808081919082b, 0x0808080819191919, 0x0808080819192b08, 0x08080808192b0819, 0x08080808192b1908, 0x08080808192b192b,
    0x08080808192b2b19, 0x080808082b080808, 0x080808082b08082b, 0x080808082b081919, 0x080808082b082b08, 0x080808082b190819, 0x080808082b191908, 0x080808082b2b0808,
    0x080808082b2b1919, 0x080808082b2b2b2b, 0x0808081908080819, 0x0808081908081908, 0x080808190808192b, 0x0808081908082b19, 0x0808081908190808, 0x080808190819082b,
    0x0808081908191919, 0x0808081908192b08, 0x08080819082b0819, 0x08080819082b1908, 0x0808081919080808, 0x080808191908082b, 0x0808081919081919, 0x0808081919082b08,
    0x0808081919190819, 0x0808081919191908, 0x080808191919192b, 0x0808081919192b19, 0x08080819192b0808, 0x08080819192b1919, 0x08080819192b2b08, 0x080808192b080819,
    0x080808192b081908, 0x080808192b190808, 0x080808192b19082b, 0x080808192b191919, 0x080808192b2b0819, 0x080808192b2b1908, 0x0808082b08080808, 0x0808082b0808082b,
    0x0808082b08081919, 0x0808082b08082b08, 0x0808082b08190819, 0x0808082b08191908, 0x0808082b082b0808, 0x0808082b082b2b2b, 0x0808082b19080819, 0x0808082b19081908,
    0x0808082b1908192b, 0x0808082b19082b19, 0x0808082b19190808, 0x0808082b19191919, 0x0808082b2b080808, 0x0808082b2b081919, 0x0808082b2b082b2b, 0x0808082b2b191908,
    0x0808082b2b2b082b, 0x0808190808080819, 0x0808190808081908, 0x080819080808192b, 0x0808190808082b19, 0x0808190808190808, 0x080819080819082b, 0x0808190808191919,
    0x0808190808192b08, 0x08081908082b0819, 0x08081908082b1908, 0x08081908082b192b, 0x08081908082b2b19, 0x0808190819080808, 0x080819081908082b, 0x0808190819081919,
    0x0808190819082b08, 0x0808190819082b2b, 0x0808190819190819, 0x0808190819191908, 0x080819081919192b, 0x0808190819192b19, 0x08081908192b0808, 0x08081908192b082b,
    0x08081908192b1919, 0x080819082b080819, 0x080819082b081908, 0x080819082b08192b, 0x080819082b082b19, 0x080819082b190808, 0x080819082b191919, 0x080819082b192b08,
    0x080819082b2b0819, 0x080819082b2b1908, 0x0808191908080808, 0x080819190808082b, 0x0808191908081919, 0x0808191908082b08, 0x0808191908082b2b, 0x0808191908190819,
    0x0808191908191908, 0x080819190819192b, 0x0808191908192b19, 0x08081919082b0808, 0x08081919082b1919, 0x08081919082b2b08, 0x0808191919080819, 0x0808191919081908,
    0x080819191908192b, 0x0808191919082b19, 0x0808191919190808, 0x080819191919082b, 0x0808191919191919, 0x0808191919192b08, 0x08081919192b0819, 0x08081919192b1908,
    0x080819192b080808, 0x080819192b08082b, 0x080819192b081919, 0x080819192b082b08, 0x080819192b190819, 0x080819192b191908, 0x080819192b2b0808, 0x0808192b08080819,
    0x0808192b08081908, 0x0808192b0808192b, 0x0808192b08082b19, 0x0808192b08190808, 0x0808192b08191919, 0x0808192b19080808, 0x0808192b19081919, 0x0808192b19082b08,
    0x0808192b19190819, 0x0808192b19191908, 0x0808192b192b0808, 0x0808192b2b080819, 0x0808192b2b081908, 0x0808192b2b190808, 0x08082b0808080808, 0x08082b080808082b,
    0x08082b0808081919, 0x08082b0808082b08, 0x08082b0808190819, 0x08082b0808191908, 0x08082b080819192b, 0x08082b0808192b19, 0x08082b08082b0808, 0x08082b08082b1919,
    0x08082b08082b2b2b, 0x08082b0819080819, 0x08082b0819081908, 0x08082b081908192b, 0x08082b0819082b19, 0x08082b0819190808, 0x08082b081919082b, 0x08082b0819191919,
    0x08082b0819192b08, 0x08082b08192b0819, 0x08082b08192b1908, 0x08082b082b080808, 0x08082b082b081919, 0x08082b082b191908, 0x08082b082b2b2b2b, 0x08082b1908080819,
    0x08082b1908081908, 0x08082b1908190808, 0x08082b190819082b, 0x08082b1908191919, 0x08082b1908192b08, 0x08082b19082b0819, 0x08082b1919080808, 0x08082b1919081919,
    0x08082b1919082b08, 0x08082b1919190819, 0x08082b1919191908, 0x08082b19192b0808, 0x08082b192b080819, 0x08082b192b190808, 0x08082b2b08080808, 0x08082b2b08190819,
    0x08082b2b08191908, 0x08082b2b082b082b, 0x08082b2b082b2b08, 0x08082b2b082b2b2b, 0x08082b2b19190808, 0x08082b2b2b192b19, 0x0819080808080819, 0x0819080808081908,
    0x081908080808192b, 0x0819080808082b19, 0x0819080808190808, 0x081908080819082b, 0x0819080808191919, 0x0819080808192b08, 0x08190808082b0819, 0x08190808082b1908,
    0x08190808082b192b, 0x0819080819080808, 0x081908081908082b, 0x0819080819081919, 0x0819080819082b08, 0x0819080819190819, 0x0819080819191908, 0x081908081919192b,
    0x0819080819192b19, 0x08190808192b0808, 0x08190808192b082b, 0x08190808192b1919, 0x08190808192b2b08, 0x081908082b080819, 0x081908082b081908, 0x081908082b08192b,
    0x081908082b190808, 0x081908082b191919, 0x081908082b192b08, 0x081908082b2b0819, 0x081908082b2b1908, 0x0819081908080808, 0x081908190808082b, 0x0819081908081919,
    0x0819081908082b08, 0x0819081908082b2b, 0x0819081908190819, 0x0819081908191908, 0x081908190819192b, 0x0819081908192b19, 0x08190819082b0808, 0x08190819082b082b,
    0x08190819082b1919, 0x08190819082b2b08, 0x0819081919080819, 0x0819081919081908, 0x081908191908192b, 0x0819081919082b19, 0x0819081919190808, 0x081908191919082b,
    0x0819081919191919, 0x0819081919192b08, 0x08190819192b0819, 0x08190819192b1908, 0x081908192b080808, 0x081908192b08082b, 0x081908192b081919, 0x081908192b082b08,
    0x081908192b190819, 0x081908192b191908, 0x0819082b08080819, 0x0819082b08081908, 0x0819082b08082b19, 0x0819082b08190808, 0x0819082b08191919, 0x0819082b082b0819,
    0x0819082b082b1908, 0x0819082b19080808, 0x0819082b19081919, 0x0819082b19190819, 0x0819082b19191908, 0x0819082b2b080819, 0x0819082b2b081908, 0x0819082b2b190808,
    0x0819190808080808, 0x081919080808082b, 0x0819190808081919, 0x0819190808082b08, 0x0819190808190819, 0x0819190808191908, 0x081919080819192b, 0x0819190808192b19,
    0x08191908082b0808, 0x08191908082b1919, 0x08191908082b2b08, 0x0819190819080819, 0x0819190819081908, 0x081919081908192b, 0x0819190819082b19, 0x0819190819190808,
    0x081919081919082b, 0x0819190819191919, 0x0819190819192b08, 0x08191908192b0819, 0x08191908192b1908, 0x081919082b080808, 0x081919082b08082b, 0x081919082b081919,
    0x081919082b082b08, 0x081919082b190819, 0x081919082b191908, 0x081919082b2b0808, 0x0819191908080819, 0x0819191908081908, 0x081919190808192b, 0x0819191908082b19,
    0x0819191908190808, 0x081919190819082b, 0x0819191908191919, 0x0819191908192b08, 0x08191919082b0819, 0x08191919082b1908, 0x0819191919080808, 0x081919191908082b,
    0x0819191919081919, 0x0819191919082b08, 0x0819191919190819, 0x0819191919191908, 0x08191919192b0808, 0x081919192b080819, 0x081919192b081908, 0x081919192b190808,
    0x0819192b08080808, 0x0819192b08081919, 0x0819192b08082b08, 0x0819192b08190819, 0x0819192b08191908, 0x0819192b082b0808, 0x0819192b19080819, 0x0819192b19081908,
    0x0819192b19190808, 0x0819192b2b080808, 0x0819192b2b2b2b2b, 0x08192b0808080819, 0x08192b0808081908, 0x08192b080808192b, 0x08192b0808082b19, 0x08192b0808190808,
    0x08192b0808191919, 0x08192b0808192b08, 0x08192b08082b0819, 0x08192b0819080808, 0x08192b081908082b, 0x08192b0819081919, 0x08192b0819082b08, 0x08192b0819190819,
    0x08192b0819191908, 0x08192b08192b0808, 0x08192b082b080819, 0x08192b082b081908, 0x08192b1908080808, 0x08192b190808082b, 0x08192b1908081919, 0x08192b1908082b08,
    0x08192b1908190819, 0x08192b1908191908, 0x08192b19082b0808, 0x08192b1919080819, 0x08192b1919081908, 0x08192b1919190808, 0x08192b19192b2b19, 0x08192b192b2b082b,
    0x08192b2b08081908, 0x08192b2b08190808, 0x08192b2b19080808, 0x08192b2b1919192b, 0x082b080808080808, 0x082b08080808082b, 0x082b080808081919, 0x082b080808082b08,
    0x082b080808190819, 0x082b080808191908, 0x082b08080819192b, 0x082b080808192b19, 0x082b0808082b0808, 0x082b0808082b1919, 0x082b0808082b2b2b, 0x082b080819080819,
    0x082b080819081908, 0x082b080819190808, 0x082b08081919082b, 0x082b080819191919, 0x082b0808192b1908, 0x082b08082b080808, 0x082b08082b082b2b, 0x082b08082b191908,
    0x082b08082b2b2b2b, 0x082b081908080819, 0x082b081908081908, 0x082b081908190808, 0x082b08190819082b, 0x082b081908191919, 0x082b0819082b0819, 0x082b081919080808,
    0x082b08191908082b, 0x082b081919081919, 0x082b081919190819, 0x082b081919191908, 0x082b0819192b0808, 0x082b08192b080819, 0x082b08192b081908, 0x082b08192b190808,
    0x082b082b08080808, 0x082b082b08082b2b, 0x082b082b082b082b, 0x082b082b082b2b08, 0x082b082b082b2b2b, 0x082b082b19081908, 0x082b082b19190808, 0x082b082b2b082b08,
    0x082b082b2b082b2b, 0x082b082b2b2b2b08, 0x082b190808080819, 0x082b190808081908, 0x082b19080808192b, 0x082b190808082b19, 0x082b190808190808, 0x082b190808191919,
    0x082b190808192b08, 0x082b1908082b0819, 0x082b1908082b1908, 0x082b190819080808, 0x082b19081908082b, 0x082b190819081919, 0x082b190819082b08, 0x082b190819190819,
    0x082b190819191908, 0x082b1908192b0808, 0x082b19082b080819, 0x082b19082b081908, 0x082b19082b190808, 0x082b191908080808, 0x082b191908081919, 0x082b191908082b08,
    0x082b191908190819, 0x082b191908191908, 0x082b1919082b0808, 0x082b191919080819, 0x082b191919081908, 0x082b191919190808, 0x082b1919192b192b, 0x082b19192b080808,
    0x082b192b08080819, 0x082b192b08081908, 0x082b192b08190808, 0x082b192b19080808, 0x082b192b19192b19, 0x082b2b0808080808, 0x082b2b0808081919, 0x082b2b0808190819,
    0x082b2b0808191908, 0x082b2b0819080819, 0x082b2b0819081908, 0x082b2b0819190808, 0x082b2b082b082b2b, 0x082b2b082b2b2b2b, 0x082b2b1908080819, 0x082b2b1908081908,
    0x082b2b1908190808, 0x082b2b192b191919, 0x082b2b2b08082b2b, 0x082b2b2b082b082b, 0x082b2b2b192b1908, 0x082b2b2b2b082b08, 0x082b2b2b2b082b2b, 0x1908080808080819,
    0x1908080808081908, 0x190808080808192b, 0x1908080808082b19, 0x1908080808190808, 0x190808080819082b, 0x1908080808191919, 0x1908080808192b08, 0x1908080808192b2b,
    0x19080808082b0819, 0x19080808082b1908, 0x19080808082b192b, 0x1908080819080808, 0x190808081908082b, 0x1908080819081919, 0x1908080819082b08, 0x1908080819082b2b,
    0x1908080819190819, 0x1908080819191908, 0x190808081919192b, 0x1908080819192b19, 0x19080808192b0808, 0x19080808192b082b, 0x19080808192b1919, 0x190808082b080819,
    0x190808082b081908, 0x190808082b190808, 0x190808082b191919, 0x190808082b192b08, 0x190808082b2b0819, 0x190808082b2b1908, 0x1908081908080808, 0x190808190808082b,
    0x1908081908081919, 0x1908081908082b08, 0x1908081908190819, 0x1908081908191908, 0x190808190819192b, 0x1908081908192b19, 0x19080819082b0808, 0x19080819082b082b,
    0x19080819082b1919, 0x1908081919080819, 0x1908081919081908, 0x190808191908192b, 0x1908081919082b19, 0x1908081919190808, 0x190808191919082b, 0x1908081919191919,
    0x1908081919192b08, 0x19080819192b0819, 0x19080819192b1908, 0x190808192b080808, 0x190808192b08082b, 0x190808192b081919, 0x190808192b082b08, 0x190808192b190819,
    0x190808192b191908, 0x190808192b2b0808, 0x1908082b08080819, 0x1908082b08081908, 0x1908082b08190808, 0x1908082b0819082b, 0x1908082b08191919, 0x1908082b08192b08,
    0x1908082b082b1908, 0x1908082b19080808, 0x1908082b19081919, 0x1908082b19082b08, 0x1908082b19190819, 0x1908082b19191908, 0x1908082b192b0808, 0x1908082b2b080819,
    0x1908082b2b081908, 0x1908190808080808, 0x190819080808082b, 0x1908190808081919, 0x1908190808082b08, 0x1908190808082b2b, 0x1908190808190819, 0x1908190808191908,
    0x190819080819192b, 0x1908190808192b19, 0x19081908082b0808, 0x19081908082b082b, 0x19081908082b1919, 0x19081908082b2b08, 0x1908190819080819, 0x1908190819081908,
    0x190819081908192b, 0x1908190819082b19, 0x1908190819190808, 0x190819081919082b, 0x1908190819191919, 0x1908190819192b08, 0x19081908192b0819, 0x19081908192b1908,
    0x190819082b080808, 0x190819082b08082b, 0x190819082b081919, 0x190819082b082b08, 0x190819082b190819, 0x190819082b191908, 0x190819082b2b0808, 0x1908191908080819,
    0x1908191908081908, 0x190819190808192b, 0x1908191908082b19, 0x1908191908190808, 0x190819190819082b, 0x1908191908191919, 0x1908191908192b08, 0x19081919082b0819,
    0x19081919082b1908, 0x1908191919080808, 0x190819191908082b, 0x1908191919081919, 0x1908191919082b08, 0x1908191919190819, 0x1908191919191908, 0x19081919192b0808,
    0x19081919192b2b2b, 0x190819192b080819, 0x190819192b081908, 0x190819192b190808, 0x1908192b08080808, 0x1908192b0808082b, 0x1908192b08081919, 0x1908192b08082b08,
    0x1908192b08190819, 0x1908192b08191908, 0x1908192b082b0808, 0x1908192b19080819, 0x1908192b19081908, 0x1908192b19190808, 0x1908192b2b080808, 0x1908192b2b2b1919,
    0x19082b0808080819, 0x19082b0808081908, 0x19082b0808082b19, 0x19082b0808190808, 0x19082b080819082b, 0x19082b0808191919, 0x19082b0808192b08, 0x19082b08082b0819,
    0x19082b08082b1908, 0x19082b0819080808, 0x19082b081908082b, 0x19082b0819081919, 0x19082b0819082b08, 0x19082b0819190819, 0x19082b0819191908, 0x19082b08192b0808,
    0x19082b082b081908, 0x19082b082b190808, 0x19082b1908080808, 0x19082b190808082b, 0x19082b1908081919, 0x19082b1908082b08, 0x19082b1908190819, 0x19082b1908191908,
    0x19082b19082b0808, 0x19082b1919080819, 0x19082b1919081908, 0x19082b1919190808, 0x19082b192b080808, 0x19082b192b19192b, 0x19082b2b08080819, 0x19082b2b08081908,
    0x19082b2b08190808, 0x19082b2b19080808, 0x1919080808080808, 0x191908080808082b, 0x1919080808081919, 0x1919080808082b08, 0x1919080808190819, 0x1919080808191908,
    0x191908080819192b, 0x1919080808192b19, 0x19190808082b0808, 0x19190808082b082b, 0x19190808082b1919, 0x19190808082b2b08, 0x1919080819080819, 0x1919080819081908,
    0x191908081908192b, 0x1919080819082b19, 0x1919080819190808, 0x191908081919082b, 0x1919080819191919, 0x1919080819192b08, 0x19190808192b0819, 0x19190808192b1908,
    0x191908082b080808, 0x191908082b08082b, 0x191908082b081919, 0x191908082b082b08, 0x191908082b190819, 0x191908082b191908, 0x1919081908080819, 0x1919081908081908,
    0x191908190808192b, 0x1919081908082b19, 0x1919081908190808, 0x191908190819082b, 0x1919081908191919, 0x1919081908192b08, 0x19190819082b0819, 0x19190819082b1908,
    0x1919081919080808, 0x191908191908082b, 0x1919081919081919, 0x1919081919082b08, 0x1919081919190819, 0x1919081919191908, 0x19190819192b0808, 0x191908192b080819,
    0x191908192b081908, 0x191908192b190808, 0x1919082b08080808, 0x1919082b08081919, 0x1919082b08082b08, 0x1919082b08190819, 0x1919082b08191908, 0x1919082b082b0808,
    0x1919082b19080819, 0x1919082b19081908, 0x1919082b19190808, 0x1919082b192b2b19, 0x1919082b2b080808, 0x1919190808080819, 0x1919190808081908, 0x191919080808192b,
    0x1919190808082b19, 0x1919190808190808, 0x191919080819082b, 0x1919190808191919, 0x1919190808192b08, 0x19191908082b0819, 0x19191908082b1908, 0x1919190819080808,
    0x191919081908082b, 0x1919190819081919, 0x1919190819082b08, 0x1919190819190819, 0x1919190819191908, 0x19191908192b0808, 0x191919082b080819, 0x191919082b081908,
    0x191919082b190808, 0x1919191908080808, 0x191919190808082b, 0x1919191908081919, 0x1919191908082b08, 0x1919191908190819, 0x1919191908191908, 0x19191919082b0808,
    0x1919191919080819, 0x1919191919081908, 0x1919191919190808, 0x191919192b080808, 0x1919192b08080819, 0x1919192b08081908, 0x1919192b08190808, 0x1919192b082b192b,
    0x1919192b19080808, 0x19192b0808080808, 0x19192b080808082b, 0x19192b0808081919, 0x19192b0808082b08, 0x19192b0808190819, 0x19192b0808191908, 0x19192b08082b0808,
    0x19192b0819080819, 0x19192b0819081908, 0x19192b0819190808, 0x19192b0819192b2b, 0x19192b082b080808, 0x19192b1908080819, 0x19192b1908081908, 0x19192b1908190808,
    0x19192b1919080808, 0x19192b2b08080808, 0x19192b2b08192b19, 0x19192b2b2b081919, 0x19192b2b2b2b2b08, 0x192b080808080819, 0x192b080808081908, 0x192b08080808192b,
    0x192b080808190808, 0x192b08080819082b, 0x192b080808191919, 0x192b080808192b08, 0x192b0808082b0819, 0x192b0808082b1908, 0x192b080819080808, 0x192b080819081919,
    0x192b080819082b08, 0x192b080819190819, 0x192b080819191908, 0x192b0808192b0808, 0x192b08082b081908, 0x192b08082b190808, 0x192b081908080808, 0x192b08190808082b,
    0x192b081908081919, 0x192b081908082b08, 0x192b081908190819, 0x192b081908191908, 0x192b0819082b0808, 0x192b081919080819, 0x192b081919081908, 0x192b081919190808,
    0x192b08192b080808, 0x192b08192b192b19, 0x192b082b08081908, 0x192b082b08190808, 0x192b082b19080808, 0x192b082b1919192b, 0x192b082b2b2b0819, 0x192b190808080808,
    0x192b190808081919, 0x192b190808082b08, 0x192b190808190819, 0x192b190808191908, 0x192b1908082b0808, 0x192b190819080819, 0x192b190819081908, 0x192b190819190808,
    0x192b19082b080808, 0x192b191908080819, 0x192b191908081908, 0x192b191908190808, 0x192b191919080808, 0x192b191919082b2b, 0x192b1919192b2b08, 0x192b19192b19082b,
    0x192b192b08080808, 0x192b192b2b191908, 0x192b2b0808080819, 0x192b2b0808081908, 0x192b2b0808190808, 0x192b2b08192b1919, 0x192b2b082b192b08, 0x192b2b1908080808,
    0x192b2b19082b2b2b, 0x192b2b2b1908082b, 0x192b2b2b2b2b0819, 0x2b08080808080808, 0x2b0808080808082b, 0x2b08080808081919, 0x2b08080808082b08, 0x2b08080808190819,
    0x2b08080808191908, 0x2b08080808192b19, 0x2b080808082b0808, 0x2b080808082b1919, 0x2b08080819080819, 0x2b08080819081908, 0x2b08080819190808, 0x2b0808081919082b,
    0x2b08080819191919, 0x2b08080819192b08, 0x2b080808192b0819, 0x2b0808082b080808, 0x2b0808082b081919, 0x2b0808082b190819, 0x2b0808082b191908, 0x2b08081908080819,
    0x2b08081908081908, 0x2b08081908082b19, 0x2b08081908190808, 0x2b0808190819082b, 0x2b08081908191919, 0x2b08081908192b08, 0x2b080819082b0819, 0x2b080819082b1908,
    0x2b08081919080808, 0x2b0808191908082b, 0x2b08081919081919, 0x2b08081919082b08, 0x2b08081919190819, 0x2b08081919191908, 0x2b0808192b080819, 0x2b0808192b081908,
    0x2b0808192b190808, 0x2b0808192b2b2b19, 0x2b08082b08080808, 0x2b08082b08081919, 0x2b08082b08082b2b, 0x2b08082b08190819, 0x2b08082b08191908, 0x2b08082b19080819,
    0x2b08082b19081908, 0x2b08082b19190808, 0x2b08190808080819, 0x2b08190808081908, 0x2b0819080808192b, 0x2b08190808082b19, 0x2b08190808190808, 0x2b0819080819082b,
    0x2b08190808191919, 0x2b08190808192b08, 0x2b081908082b0819, 0x2b08190819080808, 0x2b0819081908082b, 0x2b08190819081919, 0x2b08190819082b08, 0x2b08190819190819,
    0x2b08190819191908, 0x2b081908192b0808, 0x2b0819082b080819, 0x2b0819082b081908, 0x2b0819082b190808, 0x2b08191908080808, 0x2b0819190808082b, 0x2b08191908081919,
    0x2b08191908082b08, 0x2b08191908190819, 0x2b08191908191908, 0x2b081919082b0808, 0x2b08191919080819, 0x2b08191919081908, 0x2b08191919190808, 0x2b0819192b080808,
    0x2b0819192b082b2b, 0x2b08192b08080819, 0x2b08192b08081908, 0x2b08192b08190808, 0x2b08192b082b2b19, 0x2b08192b19080808, 0x2b082b0808080808, 0x2b082b0808081919,
    0x2b082b0808190819, 0x2b082b0808191908, 0x2b082b0819080819, 0x2b082b0819081908, 0x2b082b0819190808, 0x2b082b082b2b082b, 0x2b082b1908080819, 0x2b082b1908081908,
    0x2b082b1919080808, 0x2b082b19192b1919, 0x2b082b2b082b082b, 0x2b082b2b19192b08, 0x2b082b2b19192b2b, 0x2b082b2b2b08082b, 0x2b082b2b2b2b082b, 0x2b19080808080819,
    0x2b19080808081908, 0x2b19080808082b19, 0x2b19080808190808, 0x2b1908080819082b, 0x2b19080808191919, 0x2b19080808192b08, 0x2b190808082b1908, 0x2b19080819080808,
    0x2b1908081908082b, 0x2b19080819081919, 0x2b19080819082b08, 0x2b19080819190819, 0x2b19080819191908, 0x2b190808192b0808, 0x2b1908082b080819, 0x2b1908082b081908,
    0x2b1908082b190808, 0x2b19081908080808, 0x2b19081908081919, 0x2b19081908190819, 0x2b19081908191908, 0x2b19081919080819, 0x2b19081919081908, 0x2b19081919190808,
    0x2b19081919192b2b, 0x2b19082b08080819, 0x2b19082b08081908, 0x2b19082b08190808, 0x2b19082b19080808, 0x2b19082b2b2b192b, 0x2b19190808080808, 0x2b1919080808082b,
    0x2b19190808081919, 0x2b19190808082b08, 0x2b19190808190819, 0x2b19190808191908, 0x2b191908082b0808, 0x2b19190819080819, 0x2b19190819081908, 0x2b19190819190808,
    0x2b1919082b080808, 0x2b1919082b19192b, 0x2b19191908080819, 0x2b19191908081908, 0x2b19191908190808, 0x2b19191919080808, 0x2b1919192b192b08, 0x2b1919192b2b0819,
    0x2b19192b08080808, 0x2b19192b1908192b, 0x2b19192b192b1908, 0x2b192b0808080819, 0x2b192b0808081908, 0x2b192b0808190808, 0x2b192b08082b192b, 0x2b192b0819080808,
    0x2b192b082b2b2b19, 0x2b192b1908080808, 0x2b192b1919082b19, 0x2b192b191919082b, 0x2b192b2b2b190808, 0x2b2b080808080808, 0x2b2b080808081919, 0x2b2b080808082b2b,
    0x2b2b080808191908, 0x2b2b0808082b082b, 0x2b2b0808082b2b2b, 0x2b2b080819080819, 0x2b2b080819081908, 0x2b2b080819190808, 0x2b2b08082b2b082b, 0x2b2b08082b2b2b2b,
    0x2b2b081919080808, 0x2b2b0819192b1919, 0x2b2b082b0808082b, 0x2b2b082b08082b2b, 0x2b2b082b082b082b, 0x2b2b082b082b2b08, 0x2b2b082b082b2b2b, 0x2b2b082b2b08082b,
    0x2b2b082b2b082b08, 0x2b2b082b2b082b2b, 0x2b2b082b2b2b2b08, 0x2b2b190808080819, 0x2b2b190808081908, 0x2b2b190808190808, 0x2b2b190819080808, 0x2b2b19082b082b19,
    0x2b2b19082b2b1908, 0x2b2b191908080808, 0x2b2b191908192b19, 0x2b2b192b19190819, 0x2b2b2b0808082b2b, 0x2b2b2b08082b2b08, 0x2b2b2b082b2b082b, 0x2b2b2b1919191908,
    0x2b2b2b192b08192b, 0x2b2b2b2b08082b08, 0x2b2b2b2b08082b2b, 0x2b2b2b2b082b0808, 0x2b2b2b2b082b082b, 0x2b2b2b2b082b2b08, 0x2b2b2b2b2b082b08, 0x2b2b2b2b2b2b2b2b,
};

static const uint32_t iq3s_grid[512] = {
    0x01010101, 0x01010103, 0x01010105, 0x0101010b, 0x0101010f, 0x01010301, 0x01010303, 0x01010305,
    0x01010309, 0x0101030d, 0x01010501, 0x01010503, 0x0101050b, 0x01010707, 0x01010901, 0x01010905,
    0x0101090b, 0x0101090f, 0x01010b03, 0x01010b07, 0x01010d01, 0x01010d05, 0x01010f03, 0x01010f09,
    0x01010f0f, 0x01030101, 0x01030103, 0x01030105, 0x01030109, 0x01030301, 0x01030303, 0x0103030b,
    0x01030501, 0x01030507, 0x0103050f, 0x01030703, 0x0103070b, 0x01030909, 0x01030d03, 0x01030d0b,
    0x01030f05, 0x01050101, 0x01050103, 0x0105010b, 0x0105010f, 0x01050301, 0x01050307, 0x0105030d,
    0x01050503, 0x0105050b, 0x01050701, 0x01050709, 0x01050905, 0x0105090b, 0x0105090f, 0x01050b03,
    0x01050b07, 0x01050f01, 0x01050f07, 0x01070107, 0x01070303, 0x0107030b, 0x01070501, 0x01070505,
    0x01070703, 0x01070707, 0x0107070d, 0x01070909, 0x01070b01, 0x01070b05, 0x01070d0f, 0x01070f03,
    0x01070f0b, 0x01090101, 0x01090307, 0x0109030f, 0x01090503, 0x01090509, 0x01090705, 0x01090901,
    0x01090907, 0x01090b03, 0x01090f01, 0x010b0105, 0x010b0109, 0x010b0501, 0x010b0505, 0x010b050d,
    0x010b0707, 0x010b0903, 0x010b090b, 0x010b090f, 0x010b0d0d, 0x010b0f07, 0x010d010d, 0x010d0303,
    0x010d0307, 0x010d0703, 0x010d0b05, 0x010d0f03, 0x010f0101, 0x010f0105, 0x010f0109, 0x010f0501,
    0x010f0505, 0x010f050d, 0x010f0707, 0x010f0b01, 0x010f0b09, 0x03010101, 0x03010103, 0x03010105,
    0x03010109, 0x03010301, 0x03010303, 0x03010307, 0x0301030b, 0x0301030f, 0x03010501, 0x03010505,
    0x03010703, 0x03010709, 0x0301070d, 0x03010b09, 0x03010b0d, 0x03010d03, 0x03010f05, 0x03030101,
    0x03030103, 0x03030107, 0x0303010d, 0x03030301, 0x03030309, 0x03030503, 0x03030701, 0x03030707,
    0x03030903, 0x03030b01, 0x03030b05, 0x03030f01, 0x03030f0d, 0x03050101, 0x03050305, 0x0305030b,
    0x0305030f, 0x03050501, 0x03050509, 0x03050705, 0x03050901, 0x03050907, 0x03050b0b, 0x03050d01,
    0x03050f05, 0x03070103, 0x03070109, 0x0307010f, 0x03070301, 0x03070307, 0x03070503, 0x0307050f,
    0x03070701, 0x03070709, 0x03070903, 0x03070d05, 0x03070f01, 0x03090107, 0x0309010b, 0x03090305,
    0x03090309, 0x03090703, 0x03090707, 0x03090905, 0x0309090d, 0x03090b01, 0x03090b09, 0x030b0103,
    0x030b0301, 0x030b0307, 0x030b0503, 0x030b0701, 0x030b0705, 0x030b0b03, 0x030d0501, 0x030d0509,
    0x030d050f, 0x030d0909, 0x030d090d, 0x030f0103, 0x030f0107, 0x030f0301, 0x030f0305, 0x030f0503,
    0x030f070b, 0x030f0903, 0x030f0d05, 0x030f0f01, 0x05010101, 0x05010103, 0x05010107, 0x0501010b,
    0x0501010f, 0x05010301, 0x05010305, 0x05010309, 0x0501030d, 0x05010503, 0x05010507, 0x0501050f,
    0x05010701, 0x05010705, 0x05010903, 0x05010907, 0x0501090b, 0x05010b01, 0x05010b05, 0x05010d0f,
    0x05010f01, 0x05010f07, 0x05010f0b, 0x05030101, 0x05030105, 0x05030301, 0x05030307, 0x0503030f,
    0x05030505, 0x0503050b, 0x05030703, 0x05030709, 0x05030905, 0x05030b03, 0x05050103, 0x05050109,
    0x0505010f, 0x05050503, 0x05050507, 0x05050701, 0x0505070f, 0x05050903, 0x05050b07, 0x05050b0f,
    0x05050f03, 0x05050f09, 0x05070101, 0x05070105, 0x0507010b, 0x05070303, 0x05070505, 0x05070509,
    0x05070703, 0x05070707, 0x05070905, 0x05070b01, 0x05070d0d, 0x05090103, 0x0509010f, 0x05090501,
    0x05090507, 0x05090705, 0x0509070b, 0x05090903, 0x05090f05, 0x05090f0b, 0x050b0109, 0x050b0303,
    0x050b0505, 0x050b070f, 0x050b0901, 0x050b0b07, 0x050b0f01, 0x050d0101, 0x050d0105, 0x050d010f,
    0x050d0503, 0x050d0b0b, 0x050d0d03, 0x050f010b, 0x050f0303, 0x050f050d, 0x050f0701, 0x050f0907,
    0x050f0b01, 0x07010105, 0x07010303, 0x07010307, 0x0701030b, 0x0701030f, 0x07010505, 0x07010703,
    0x07010707, 0x0701070b, 0x07010905, 0x07010909, 0x0701090f, 0x07010b03, 0x07010d07, 0x07010f03,
    0x07030103, 0x07030107, 0x0703010b, 0x07030309, 0x07030503, 0x07030507, 0x07030901, 0x07030d01,
    0x07030f05, 0x07030f0d, 0x07050101, 0x07050305, 0x07050501, 0x07050705, 0x07050709, 0x07050b01,
    0x07070103, 0x07070301, 0x07070309, 0x07070503, 0x07070507, 0x0707050f, 0x07070701, 0x07070903,
    0x07070907, 0x0707090f, 0x07070b0b, 0x07070f07, 0x07090107, 0x07090303, 0x0709030d, 0x07090505,
    0x07090703, 0x07090b05, 0x07090d01, 0x07090d09, 0x070b0103, 0x070b0301, 0x070b0305, 0x070b050b,
    0x070b0705, 0x070b0909, 0x070b0b0d, 0x070b0f07, 0x070d030d, 0x070d0903, 0x070f0103, 0x070f0107,
    0x070f0501, 0x070f0505, 0x070f070b, 0x09010101, 0x09010109, 0x09010305, 0x09010501, 0x09010509,
    0x0901050f, 0x09010705, 0x09010903, 0x09010b01, 0x09010f01, 0x09030105, 0x0903010f, 0x09030303,
    0x09030307, 0x09030505, 0x09030701, 0x0903070b, 0x09030907, 0x09030b03, 0x09030b0b, 0x09050103,
    0x09050107, 0x09050301, 0x0905030b, 0x09050503, 0x09050707, 0x09050901, 0x09050b0f, 0x09050d05,
    0x09050f01, 0x09070109, 0x09070303, 0x09070307, 0x09070501, 0x09070505, 0x09070703, 0x0907070b,
    0x09090101, 0x09090105, 0x09090509, 0x0909070f, 0x09090901, 0x09090f03, 0x090b010b, 0x090b010f,
    0x090b0503, 0x090b0d05, 0x090d0307, 0x090d0709, 0x090d0d01, 0x090f0301, 0x090f030b, 0x090f0701,
    0x090f0907, 0x090f0b03, 0x0b010105, 0x0b010301, 0x0b010309, 0x0b010505, 0x0b010901, 0x0b010909,
    0x0b01090f, 0x0b010b05, 0x0b010d0d, 0x0b010f09, 0x0b030103, 0x0b030107, 0x0b03010b, 0x0b030305,
    0x0b030503, 0x0b030705, 0x0b030f05, 0x0b050101, 0x0b050303, 0x0b050507, 0x0b050701, 0x0b05070d,
    0x0b050b07, 0x0b070105, 0x0b07010f, 0x0b070301, 0x0b07050f, 0x0b070909, 0x0b070b03, 0x0b070d0b,
    0x0b070f07, 0x0b090103, 0x0b090109, 0x0b090501, 0x0b090705, 0x0b09090d, 0x0b0b0305, 0x0b0b050d,
    0x0b0b0b03, 0x0b0b0b07, 0x0b0d0905, 0x0b0f0105, 0x0b0f0109, 0x0b0f0505, 0x0d010303, 0x0d010307,
    0x0d01030b, 0x0d010703, 0x0d010707, 0x0d010d01, 0x0d030101, 0x0d030501, 0x0d03050f, 0x0d030d09,
    0x0d050305, 0x0d050709, 0x0d050905, 0x0d050b0b, 0x0d050d05, 0x0d050f01, 0x0d070101, 0x0d070309,
    0x0d070503, 0x0d070901, 0x0d09050b, 0x0d090907, 0x0d090d05, 0x0d0b0101, 0x0d0b0107, 0x0d0b0709,
    0x0d0b0d01, 0x0d0d010b, 0x0d0d0901, 0x0d0f0303, 0x0d0f0307, 0x0f010101, 0x0f010109, 0x0f01010f,
    0x0f010501, 0x0f010505, 0x0f01070d, 0x0f010901, 0x0f010b09, 0x0f010d05, 0x0f030105, 0x0f030303,
    0x0f030509, 0x0f030907, 0x0f03090b, 0x0f050103, 0x0f050109, 0x0f050301, 0x0f05030d, 0x0f050503,
    0x0f050701, 0x0f050b03, 0x0f070105, 0x0f070705, 0x0f07070b, 0x0f070b07, 0x0f090103, 0x0f09010b,
    0x0f090307, 0x0f090501, 0x0f090b01, 0x0f0b0505, 0x0f0b0905, 0x0f0d0105, 0x0f0d0703, 0x0f0f0101,
};

/* Exposed for the unit test in tests/check_iq1_m.c (one source of truth: the
 * grid must not be duplicated there). */
const uint64_t picolm_iq1s_grid[2048] = {
    0xffffffffffffffff, 0xffffffffffffff01, 0xffffffffffff0000, 0xffffffffffff01ff, 0xffffffffffff0101, 0xffffffffff00ff00, 0xffffffffff000000, 0xffffffffff01ffff,
    0xffffffffff01ff01, 0xffffffffff0101ff, 0xffffffffff010101, 0xffffffff00ff0000, 0xffffffff0000ff00, 0xffffffff000000ff, 0xffffffff00000001, 0xffffffff00010000,
    0xffffffff01ffffff, 0xffffffff01ffff01, 0xffffffff01ff01ff, 0xffffffff01ff0101, 0xffffffff01000000, 0xffffffff0101ffff, 0xffffffff0101ff01, 0xffffffff010101ff,
    0xffffffff01010101, 0xffffff00ffff00ff, 0xffffff00ffff0000, 0xffffff00ff00ff00, 0xffffff00ff0000ff, 0xffffff00ff000001, 0xffffff00ff000100, 0xffffff00ff000101,
    0xffffff00ff010000, 0xffffff0000ffff00, 0xffffff0000ff0001, 0xffffff0000ff0100, 0xffffff000000ff01, 0xffffff0000000000, 0xffffff0000000101, 0xffffff000001ff00,
    0xffffff00000100ff, 0xffffff0000010001, 0xffffff00000101ff, 0xffffff0001ff0000, 0xffffff000100ff00, 0xffffff00010000ff, 0xffffff0001000001, 0xffffff0001010000,
    0xffffff01ffffffff, 0xffffff01ffffff01, 0xffffff01ffff01ff, 0xffffff01ffff0101, 0xffffff01ff000000, 0xffffff01ff01ffff, 0xffffff01ff01ff01, 0xffffff01ff0101ff,
    0xffffff01ff010101, 0xffffff0100ff0000, 0xffffff010000ff00, 0xffffff0100000100, 0xffffff01000100ff, 0xffffff0100010100, 0xffffff0101ffffff, 0xffffff0101ffff01,
    0xffffff0101ff01ff, 0xffffff0101ff0101, 0xffffff010100ff00, 0xffffff0101000000, 0xffffff0101000100, 0xffffff010101ffff, 0xffffff010101ff01, 0xffffff01010101ff,
    0xffffff0101010101, 0xffff00ffff00ff00, 0xffff00ffff0000ff, 0xffff00ffff000001, 0xffff00ffff010000, 0xffff00ff00ffff00, 0xffff00ff00ff0100, 0xffff00ff00000000,
    0xffff00ff00000101, 0xffff00ff000100ff, 0xffff00ff00010000, 0xffff00ff0100ff00, 0xffff00ff01000100, 0xffff00ff01010000, 0xffff0000ffffff00, 0xffff0000ffff00ff,
    0xffff0000ffff0000, 0xffff0000ffff0001, 0xffff0000ff000000, 0xffff0000ff0001ff, 0xffff0000ff000101, 0xffff0000ff010100, 0xffff000000ffffff, 0xffff000000ff0000,
    0xffff000000ff0101, 0xffff00000000ffff, 0xffff00000000ff00, 0xffff0000000000ff, 0xffff000000000000, 0xffff000000000001, 0xffff000000000100, 0xffff00000001ffff,
    0xffff00000001ff01, 0xffff000000010000, 0xffff0000000101ff, 0xffff000000010101, 0xffff000001ffff00, 0xffff00000100ff00, 0xffff000001000000, 0xffff0000010001ff,
    0xffff000001000101, 0xffff00000101ff00, 0xffff0000010100ff, 0xffff000001010000, 0xffff000001010001, 0xffff000001010100, 0xffff0001ff0000ff, 0xffff0001ff000100,
    0xffff000100ffff00, 0xffff000100ff00ff, 0xffff00010000ffff, 0xffff00010000ff01, 0xffff000100000000, 0xffff0001000001ff, 0xffff00010001ffff, 0xffff00010001ff00,
    0xffff000100010001, 0xffff000100010100, 0xffff000101ff0000, 0xffff00010100ff00, 0xffff0001010000ff, 0xffff000101000100, 0xffff01ffffffffff, 0xffff01ffffffff01,
    0xffff01ffffff01ff, 0xffff01ffffff0101, 0xffff01ffff000000, 0xffff01ffff01ffff, 0xffff01ffff01ff01, 0xffff01ffff0101ff, 0xffff01ffff010101, 0xffff01ff00ff0000,
    0xffff01ff0000ff00, 0xffff01ff00000001, 0xffff01ff00010000, 0xffff01ff01ffffff, 0xffff01ff01ffff01, 0xffff01ff01ff01ff, 0xffff01ff01ff0101, 0xffff01ff01000000,
    0xffff01ff0101ffff, 0xffff01ff0101ff01, 0xffff01ff010101ff, 0xffff01ff01010101, 0xffff0100ffff0000, 0xffff0100ff00ff00, 0xffff0100ff0000ff, 0xffff0100ff000100,
    0xffff0100ff0100ff, 0xffff0100ff010000, 0xffff010000ffff00, 0xffff01000000ffff, 0xffff01000000ff00, 0xffff010000000000, 0xffff01000001ff00, 0xffff0100000100ff,
    0xffff010000010100, 0xffff01000100ff00, 0xffff0100010000ff, 0xffff010001000001, 0xffff010001000100, 0xffff010001010000, 0xffff0101ffffffff, 0xffff0101ffffff01,
    0xffff0101ffff01ff, 0xffff0101ffff0101, 0xffff0101ff000000, 0xffff0101ff01ffff, 0xffff0101ff01ff01, 0xffff0101ff0101ff, 0xffff0101ff010101, 0xffff010100ff0000,
    0xffff01010000ff00, 0xffff010100000100, 0xffff01010001ff00, 0xffff010100010000, 0xffff010101ffffff, 0xffff010101ffff01, 0xffff010101ff0000, 0xffff010101ff01ff,
    0xffff010101ff0101, 0xffff010101000000, 0xffff01010101ffff, 0xffff01010101ff01, 0xffff0101010101ff, 0xffff010101010101, 0xff00ffffff00ffff, 0xff00ffffff00ff00,
    0xff00ffffff0000ff, 0xff00ffffff000100, 0xff00ffffff0100ff, 0xff00ffffff010000, 0xff00ffff00ffff00, 0xff00ffff00ff00ff, 0xff00ffff0000ffff, 0xff00ffff00000000,
    0xff00ffff000001ff, 0xff00ffff0001ff00, 0xff00ffff000100ff, 0xff00ffff00010000, 0xff00ffff00010100, 0xff00ffff0100ff00, 0xff00ffff010000ff, 0xff00ffff01000001,
    0xff00ffff0101ff00, 0xff00ffff01010000, 0xff00ff00ffffff00, 0xff00ff00ffff00ff, 0xff00ff00ffff0001, 0xff00ff00ffff0100, 0xff00ff00ff00ffff, 0xff00ff00ff00ff01,
    0xff00ff00ff000000, 0xff00ff00ff0001ff, 0xff00ff00ff01ff00, 0xff00ff00ff0100ff, 0xff00ff00ff010100, 0xff00ff0000ff0000, 0xff00ff0000ff0101, 0xff00ff000000ffff,
    0xff00ff000000ff00, 0xff00ff000000ff01, 0xff00ff00000000ff, 0xff00ff0000000000, 0xff00ff0000000001, 0xff00ff0000000100, 0xff00ff000001ffff, 0xff00ff0000010000,
    0xff00ff0001ff00ff, 0xff00ff000100ff01, 0xff00ff0001000000, 0xff00ff000101ff00, 0xff00ff00010100ff, 0xff00ff01ff00ff00, 0xff00ff01ff0000ff, 0xff00ff01ff000001,
    0xff00ff01ff010000, 0xff00ff0100ffffff, 0xff00ff0100ff0001, 0xff00ff0100ff0100, 0xff00ff010000ff01, 0xff00ff0100000000, 0xff00ff01000001ff, 0xff00ff0100000101,
    0xff00ff01000100ff, 0xff00ff0100010001, 0xff00ff0101ff0000, 0xff00ff010100ff00, 0xff00ff01010000ff, 0xff00ff0101000001, 0xff00ff0101010000, 0xff0000ffffffff00,
    0xff0000ffffff0001, 0xff0000ffffff0100, 0xff0000ffff0000ff, 0xff0000ffff000000, 0xff0000ffff0001ff, 0xff0000ffff000100, 0xff0000ffff01ff00, 0xff0000ffff010001,
    0xff0000ff00ffff00, 0xff0000ff00ff0000, 0xff0000ff00ff0001, 0xff0000ff00ff01ff, 0xff0000ff00ff0101, 0xff0000ff0000ff00, 0xff0000ff000000ff, 0xff0000ff00000000,
    0xff0000ff00000001, 0xff0000ff00000100, 0xff0000ff0001ff01, 0xff0000ff00010000, 0xff0000ff000101ff, 0xff0000ff01ff00ff, 0xff0000ff01ff0100, 0xff0000ff0100ffff,
    0xff0000ff010000ff, 0xff0000ff01000000, 0xff0000ff010001ff, 0xff0000ff01000100, 0xff0000ff01000101, 0xff0000ff0101ff00, 0xff0000ff010100ff, 0xff0000ff01010000,
    0xff0000ff01010100, 0xff000000ffffff01, 0xff000000ffff0000, 0xff000000ffff0101, 0xff000000ff00ff00, 0xff000000ff0000ff, 0xff000000ff000000, 0xff000000ff000001,
    0xff000000ff000100, 0xff000000ff01ffff, 0xff000000ff01ff01, 0xff000000ff010000, 0xff000000ff0101ff, 0xff000000ff010101, 0xff00000000ffff00, 0xff00000000ff00ff,
    0xff00000000ff0000, 0xff00000000ff0001, 0xff0000000000ff00, 0xff0000000000ff01, 0xff000000000000ff, 0xff00000000000000, 0xff00000000000001, 0xff00000000000100,
    0xff00000000000101, 0xff0000000001ff00, 0xff000000000100ff, 0xff00000000010000, 0xff00000000010001, 0xff00000000010100, 0xff00000001ffffff, 0xff00000001ffff01,
    0xff00000001ff00ff, 0xff00000001ff0000, 0xff00000001ff01ff, 0xff00000001ff0101, 0xff0000000100ffff, 0xff0000000100ff00, 0xff000000010000ff, 0xff00000001000000,
    0xff00000001000001, 0xff00000001000100, 0xff00000001000101, 0xff0000000101ffff, 0xff0000000101ff01, 0xff00000001010000, 0xff000001ffffff00, 0xff000001ffff00ff,
    0xff000001ffff0000, 0xff000001ffff0001, 0xff000001ff000000, 0xff000001ff000001, 0xff000001ff0001ff, 0xff000001ff000101, 0xff000001ff01ff00, 0xff000001ff010001,
    0xff00000100ffffff, 0xff00000100ffff01, 0xff00000100ff00ff, 0xff00000100ff0000, 0xff00000100ff01ff, 0xff00000100ff0101, 0xff0000010000ff00, 0xff00000100000000,
    0xff00000100000001, 0xff000001000001ff, 0xff00000100000100, 0xff0000010001ff00, 0xff000001000100ff, 0xff00000100010000, 0xff000001000101ff, 0xff00000100010100,
    0xff00000100010101, 0xff00000101ff0001, 0xff00000101ff0101, 0xff0000010100ff01, 0xff00000101000000, 0xff000001010100ff, 0xff00000101010100, 0xff0001ffff00ff00,
    0xff0001ffff000001, 0xff0001ffff010000, 0xff0001ff00ffff00, 0xff0001ff00ff00ff, 0xff0001ff00ff0001, 0xff0001ff00ff0100, 0xff0001ff0000ffff, 0xff0001ff00000000,
    0xff0001ff000001ff, 0xff0001ff00000101, 0xff0001ff0001ffff, 0xff0001ff0001ff00, 0xff0001ff000100ff, 0xff0001ff00010001, 0xff0001ff00010100, 0xff0001ff01ff0000,
    0xff0001ff0100ff00, 0xff0001ff010000ff, 0xff0001ff01010000, 0xff000100ff00ffff, 0xff000100ff00ff01, 0xff000100ff000000, 0xff000100ff000101, 0xff000100ff01ff00,
    0xff000100ff010000, 0xff00010000ffff01, 0xff00010000ff00ff, 0xff00010000ff0000, 0xff00010000ff01ff, 0xff0001000000ff00, 0xff000100000000ff, 0xff00010000000000,
    0xff00010000000001, 0xff00010000000100, 0xff00010000000101, 0xff0001000001ffff, 0xff00010000010000, 0xff00010000010101, 0xff00010001ff0100, 0xff0001000100ff00,
    0xff0001000100ff01, 0xff00010001000000, 0xff000100010001ff, 0xff0001000101ff00, 0xff00010001010001, 0xff00010001010100, 0xff000101ffff0100, 0xff000101ff000001,
    0xff000101ff0100ff, 0xff000101ff010001, 0xff00010100ff00ff, 0xff00010100ff0001, 0xff00010100ff0100, 0xff0001010000ffff, 0xff0001010000ff01, 0xff00010100000000,
    0xff000101000001ff, 0xff0001010001ff00, 0xff00010100010001, 0xff00010100010100, 0xff00010101ff0000, 0xff0001010100ff00, 0xff00010101000001, 0xff00010101000101,
    0xff01ffffffffffff, 0xff01ffffffffff01, 0xff01ffffffff01ff, 0xff01ffffffff0101, 0xff01ffffff000000, 0xff01ffffff01ffff, 0xff01ffffff01ff01, 0xff01ffffff010000,
    0xff01ffffff0101ff, 0xff01ffffff010101, 0xff01ffff00ff0000, 0xff01ffff0000ff00, 0xff01ffff00000100, 0xff01ffff0001ff00, 0xff01ffff00010000, 0xff01ffff01ffffff,
    0xff01ffff01ffff01, 0xff01ffff01ff01ff, 0xff01ffff01ff0101, 0xff01ffff01000000, 0xff01ffff0101ffff, 0xff01ffff0101ff01, 0xff01ffff01010000, 0xff01ffff010101ff,
    0xff01ffff01010101, 0xff01ff00ffff0000, 0xff01ff00ff00ff00, 0xff01ff00ff0000ff, 0xff01ff00ff000100, 0xff01ff00ff010000, 0xff01ff0000ffff01, 0xff01ff0000ff00ff,
    0xff01ff0000ff0100, 0xff01ff0000000000, 0xff01ff00000001ff, 0xff01ff0000000101, 0xff01ff000001ff00, 0xff01ff00000100ff, 0xff01ff0000010000, 0xff01ff0000010001,
    0xff01ff0001ff0000, 0xff01ff000100ffff, 0xff01ff0001000001, 0xff01ff0001000100, 0xff01ff0001010000, 0xff01ff01ffffff00, 0xff01ff01ffff01ff, 0xff01ff01ffff0101,
    0xff01ff01ff00ff00, 0xff01ff01ff000000, 0xff01ff01ff01ffff, 0xff01ff01ff01ff01, 0xff01ff01ff0101ff, 0xff01ff01ff010101, 0xff01ff0100ff0000, 0xff01ff010000ff00,
    0xff01ff0100000001, 0xff01ff0100000100, 0xff01ff0100010000, 0xff01ff0101ffff00, 0xff01ff0101ff01ff, 0xff01ff0101ff0101, 0xff01ff010100ff00, 0xff01ff0101000000,
    0xff01ff010101ffff, 0xff01ff010101ff01, 0xff01ff01010101ff, 0xff01ff0101010101, 0xff0100ffffff0000, 0xff0100ffff0000ff, 0xff0100ffff000001, 0xff0100ffff000100,
    0xff0100ffff010000, 0xff0100ff00ff00ff, 0xff0100ff00ff0000, 0xff0100ff00ff0001, 0xff0100ff00ff0100, 0xff0100ff0000ff01, 0xff0100ff00000000, 0xff0100ff000001ff,
    0xff0100ff00000101, 0xff0100ff00010001, 0xff0100ff01ff0000, 0xff0100ff0100ff00, 0xff0100ff010000ff, 0xff0100ff01000100, 0xff0100ff0101ff00, 0xff0100ff01010000,
    0xff010000ffff0100, 0xff010000ff000000, 0xff010000ff01ff00, 0xff010000ff010100, 0xff01000000ffffff, 0xff01000000ff0000, 0xff01000000ff01ff, 0xff0100000000ff00,
    0xff010000000000ff, 0xff01000000000000, 0xff01000000000100, 0xff0100000001ff01, 0xff01000000010000, 0xff010000000101ff, 0xff01000001ff0100, 0xff0100000100ffff,
    0xff010000010000ff, 0xff01000001000000, 0xff010000010001ff, 0xff01000001000101, 0xff0100000101ff00, 0xff010000010100ff, 0xff01000001010001, 0xff01000001010100,
    0xff010001ffff0000, 0xff010001ff00ffff, 0xff010001ff00ff01, 0xff010001ff000100, 0xff010001ff010000, 0xff01000100ffff00, 0xff01000100ff0100, 0xff01000100000000,
    0xff0100010001ffff, 0xff0100010001ff00, 0xff01000100010100, 0xff01000101ff00ff, 0xff01000101ff0001, 0xff0100010100ffff, 0xff01000101000101, 0xff0101ffffffffff,
    0xff0101ffffffff01, 0xff0101ffffff01ff, 0xff0101ffffff0101, 0xff0101ffff000000, 0xff0101ffff01ffff, 0xff0101ffff01ff01, 0xff0101ffff0101ff, 0xff0101ffff010101,
    0xff0101ff00ff0000, 0xff0101ff0000ff00, 0xff0101ff000000ff, 0xff0101ff00010000, 0xff0101ff01ffffff, 0xff0101ff01ffff01, 0xff0101ff01ff01ff, 0xff0101ff01ff0101,
    0xff0101ff0101ffff, 0xff0101ff0101ff01, 0xff0101ff010101ff, 0xff0101ff01010101, 0xff010100ffff0100, 0xff010100ff00ff00, 0xff010100ff0000ff, 0xff010100ff000100,
    0xff010100ff010000, 0xff01010000ff0001, 0xff01010000ff0100, 0xff0101000000ff01, 0xff01010000000000, 0xff0101000001ff00, 0xff010100000100ff, 0xff01010000010001,
    0xff01010000010100, 0xff01010001ff0000, 0xff0101000100ffff, 0xff01010001000001, 0xff01010001000100, 0xff010100010100ff, 0xff01010001010000, 0xff010101ffffffff,
    0xff010101ffffff01, 0xff010101ffff01ff, 0xff010101ffff0101, 0xff010101ff01ffff, 0xff010101ff01ff01, 0xff010101ff0101ff, 0xff010101ff010101, 0xff01010100ff0000,
    0xff0101010000ff00, 0xff01010100000001, 0xff01010100000100, 0xff01010100010000, 0xff01010101ffffff, 0xff01010101ffff01, 0xff01010101ff01ff, 0xff01010101ff0101,
    0xff01010101000000, 0xff0101010101ffff, 0xff0101010101ff01, 0xff010101010101ff, 0xff01010101010101, 0x00ffffffffff0000, 0x00ffffffff00ff00, 0x00ffffffff000001,
    0x00ffffffff010000, 0x00ffffff00ff0100, 0x00ffffff0000ff01, 0x00ffffff00000000, 0x00ffffff000001ff, 0x00ffffff00000101, 0x00ffffff0001ff00, 0x00ffffff000100ff,
    0x00ffffff00010001, 0x00ffffff010000ff, 0x00ffffff01000100, 0x00ffffff0101ff00, 0x00ffffff01010001, 0x00ffff00ffffffff, 0x00ffff00ffffff00, 0x00ffff00ffff00ff,
    0x00ffff00ffff0001, 0x00ffff00ffff0100, 0x00ffff00ff00ff01, 0x00ffff00ff000000, 0x00ffff00ff000001, 0x00ffff00ff0001ff, 0x00ffff00ff000101, 0x00ffff00ff01ff00,
    0x00ffff00ff010001, 0x00ffff00ff010100, 0x00ffff0000ff0000, 0x00ffff0000ff01ff, 0x00ffff0000ff0101, 0x00ffff000000ff00, 0x00ffff00000000ff, 0x00ffff0000000000,
    0x00ffff0000000001, 0x00ffff0000000100, 0x00ffff0000000101, 0x00ffff0000010000, 0x00ffff00000101ff, 0x00ffff0000010101, 0x00ffff0001ffff00, 0x00ffff0001ff00ff,
    0x00ffff0001ff0001, 0x00ffff000100ffff, 0x00ffff000100ff01, 0x00ffff0001000000, 0x00ffff000101ffff, 0x00ffff000101ff00, 0x00ffff000101ff01, 0x00ffff01ffff0000,
    0x00ffff01ff00ff00, 0x00ffff01ff0000ff, 0x00ffff01ff000001, 0x00ffff01ff010000, 0x00ffff0100ffff00, 0x00ffff010000ff01, 0x00ffff0100000000, 0x00ffff0100000101,
    0x00ffff01000100ff, 0x00ffff0100010100, 0x00ffff0101ff0100, 0x00ffff01010000ff, 0x00ffff0101010000, 0x00ff00ffffffff00, 0x00ff00ffff000000, 0x00ff00ffff000100,
    0x00ff00ffff010100, 0x00ff00ff00ff0000, 0x00ff00ff00ff01ff, 0x00ff00ff00ff0101, 0x00ff00ff0000ff00, 0x00ff00ff000000ff, 0x00ff00ff00000000, 0x00ff00ff00000001,
    0x00ff00ff0001ff00, 0x00ff00ff0001ff01, 0x00ff00ff00010000, 0x00ff00ff000101ff, 0x00ff00ff00010101, 0x00ff00ff01ffff00, 0x00ff00ff01ff0001, 0x00ff00ff01ff0100,
    0x00ff00ff0100ffff, 0x00ff00ff0100ff01, 0x00ff00ff01000000, 0x00ff00ff0101ffff, 0x00ff00ff0101ff00, 0x00ff00ff01010100, 0x00ff0000ffffff00, 0x00ff0000ffffff01,
    0x00ff0000ffff0000, 0x00ff0000ffff0101, 0x00ff0000ff00ff00, 0x00ff0000ff0000ff, 0x00ff0000ff000000, 0x00ff0000ff000001, 0x00ff0000ff000100, 0x00ff0000ff01ffff,
    0x00ff0000ff010000, 0x00ff0000ff010101, 0x00ff000000ffff00, 0x00ff000000ff00ff, 0x00ff000000ff0000, 0x00ff000000ff0001, 0x00ff000000ff0100, 0x00ff00000000ffff,
    0x00ff00000000ff00, 0x00ff0000000000ff, 0x00ff000000000000, 0x00ff000000000001, 0x00ff0000000001ff, 0x00ff000000000100, 0x00ff00000001ff00, 0x00ff0000000100ff,
    0x00ff000000010000, 0x00ff000000010001, 0x00ff000000010100, 0x00ff000001ffff01, 0x00ff000001ff00ff, 0x00ff000001ff0000, 0x00ff000001ff01ff, 0x00ff00000100ff00,
    0x00ff0000010000ff, 0x00ff000001000000, 0x00ff000001000001, 0x00ff000001000100, 0x00ff000001000101, 0x00ff000001010000, 0x00ff0000010101ff, 0x00ff000001010101,
    0x00ff0001ffffff00, 0x00ff0001ffff0000, 0x00ff0001ffff0100, 0x00ff0001ff0000ff, 0x00ff0001ff000000, 0x00ff0001ff0001ff, 0x00ff0001ff000101, 0x00ff0001ff01ff00,
    0x00ff0001ff0100ff, 0x00ff0001ff010100, 0x00ff000100ffffff, 0x00ff000100ffff01, 0x00ff000100ff0000, 0x00ff000100ff01ff, 0x00ff00010000ffff, 0x00ff00010000ff00,
    0x00ff00010000ff01, 0x00ff000100000000, 0x00ff000100000001, 0x00ff000100000100, 0x00ff00010001ff01, 0x00ff000100010000, 0x00ff0001000101ff, 0x00ff000101ffff00,
    0x00ff000101ff0000, 0x00ff000101ff0101, 0x00ff0001010000ff, 0x00ff000101000000, 0x00ff00010101ff00, 0x00ff0001010100ff, 0x00ff000101010001, 0x00ff01ffffff0000,
    0x00ff01ffff00ff00, 0x00ff01ffff000000, 0x00ff01ffff000101, 0x00ff01ffff010000, 0x00ff01ff00ffff01, 0x00ff01ff00ff0100, 0x00ff01ff0000ffff, 0x00ff01ff00000000,
    0x00ff01ff000001ff, 0x00ff01ff0001ff00, 0x00ff01ff000100ff, 0x00ff01ff00010001, 0x00ff01ff00010100, 0x00ff01ff01ff0000, 0x00ff01ff0100ff00, 0x00ff01ff010000ff,
    0x00ff01ff01000001, 0x00ff01ff01000100, 0x00ff01ff01010000, 0x00ff0100ffffff00, 0x00ff0100ffff0000, 0x00ff0100ffff0001, 0x00ff0100ffff0101, 0x00ff0100ff00ffff,
    0x00ff0100ff0000ff, 0x00ff0100ff000000, 0x00ff0100ff0001ff, 0x00ff0100ff01ff00, 0x00ff0100ff0100ff, 0x00ff0100ff010001, 0x00ff010000ffffff, 0x00ff010000ff0000,
    0x00ff010000ff0101, 0x00ff01000000ff00, 0x00ff01000000ff01, 0x00ff0100000000ff, 0x00ff010000000000, 0x00ff010000000001, 0x00ff010000000100, 0x00ff01000001ffff,
    0x00ff01000001ff01, 0x00ff010000010000, 0x00ff010000010001, 0x00ff010000010101, 0x00ff010001ff0001, 0x00ff010001ff0100, 0x00ff01000100ff01, 0x00ff010001000000,
    0x00ff010001000001, 0x00ff0100010001ff, 0x00ff01000101ff00, 0x00ff0100010100ff, 0x00ff010001010001, 0x00ff010001010100, 0x00ff0101ff000001, 0x00ff010100ff00ff,
    0x00ff010100ff0001, 0x00ff010100ff0100, 0x00ff010100000000, 0x00ff0101000001ff, 0x00ff010100000101, 0x00ff0101000100ff, 0x00ff010100010100, 0x00ff0101010000ff,
    0x00ff010101010000, 0x0000ffffffffff00, 0x0000ffffffff00ff, 0x0000ffffffff0000, 0x0000ffffffff0001, 0x0000ffffffff0100, 0x0000ffffff00ff01, 0x0000ffffff000000,
    0x0000ffffff000101, 0x0000ffffff01ff00, 0x0000ffffff0100ff, 0x0000ffffff010100, 0x0000ffff00ffffff, 0x0000ffff00ff0000, 0x0000ffff00ff01ff, 0x0000ffff0000ff00,
    0x0000ffff000000ff, 0x0000ffff00000000, 0x0000ffff00000001, 0x0000ffff00000100, 0x0000ffff00010000, 0x0000ffff000101ff, 0x0000ffff01ff0001, 0x0000ffff01ff0100,
    0x0000ffff01000000, 0x0000ffff010001ff, 0x0000ffff0101ffff, 0x0000ffff0101ff00, 0x0000ffff01010001, 0x0000ffff01010100, 0x0000ff00ffff0000, 0x0000ff00ffff01ff,
    0x0000ff00ffff0100, 0x0000ff00ffff0101, 0x0000ff00ff00ff00, 0x0000ff00ff0000ff, 0x0000ff00ff000000, 0x0000ff00ff000001, 0x0000ff00ff0001ff, 0x0000ff00ff000100,
    0x0000ff00ff01ffff, 0x0000ff00ff010000, 0x0000ff00ff010001, 0x0000ff00ff0101ff, 0x0000ff00ff010101, 0x0000ff0000ffff00, 0x0000ff0000ff00ff, 0x0000ff0000ff0000,
    0x0000ff0000ff0001, 0x0000ff0000ff0100, 0x0000ff000000ffff, 0x0000ff000000ff00, 0x0000ff000000ff01, 0x0000ff00000000ff, 0x0000ff0000000000, 0x0000ff0000000001,
    0x0000ff00000001ff, 0x0000ff0000000100, 0x0000ff0000000101, 0x0000ff000001ff00, 0x0000ff00000100ff, 0x0000ff0000010000, 0x0000ff0000010001, 0x0000ff0000010100,
    0x0000ff0001ffff01, 0x0000ff0001ff0000, 0x0000ff000100ff00, 0x0000ff00010000ff, 0x0000ff0001000000, 0x0000ff0001000001, 0x0000ff0001000100, 0x0000ff000101ffff,
    0x0000ff0001010000, 0x0000ff0001010101, 0x0000ff01ffffff00, 0x0000ff01ffff0001, 0x0000ff01ff00ff01, 0x0000ff01ff000000, 0x0000ff01ff000101, 0x0000ff01ff01ff00,
    0x0000ff01ff0100ff, 0x0000ff0100ffff01, 0x0000ff0100ff0000, 0x0000ff0100ff0101, 0x0000ff010000ff00, 0x0000ff01000000ff, 0x0000ff0100000000, 0x0000ff0100000001,
    0x0000ff0100000100, 0x0000ff010001ff01, 0x0000ff0100010000, 0x0000ff0101ff0000, 0x0000ff010100ffff, 0x0000ff010100ff01, 0x0000ff0101000000, 0x0000ff0101000100,
    0x0000ff0101000101, 0x0000ff01010100ff, 0x000000ffffff00ff, 0x000000ffffff0000, 0x000000ffff00ff00, 0x000000ffff0000ff, 0x000000ffff000000, 0x000000ffff000001,
    0x000000ffff0001ff, 0x000000ffff000100, 0x000000ffff01ff00, 0x000000ffff010000, 0x000000ffff0101ff, 0x000000ffff010101, 0x000000ff00ffff00, 0x000000ff00ff00ff,
    0x000000ff00ff0000, 0x000000ff00ff0001, 0x000000ff00ff0100, 0x000000ff00ff0101, 0x000000ff0000ffff, 0x000000ff0000ff00, 0x000000ff000000ff, 0x000000ff00000000,
    0x000000ff00000001, 0x000000ff000001ff, 0x000000ff00000100, 0x000000ff00000101, 0x000000ff0001ff00, 0x000000ff0001ff01, 0x000000ff000100ff, 0x000000ff00010000,
    0x000000ff00010001, 0x000000ff00010100, 0x000000ff01ffffff, 0x000000ff01ff01ff, 0x000000ff01ff0101, 0x000000ff0100ff00, 0x000000ff010000ff, 0x000000ff01000000,
    0x000000ff01000001, 0x000000ff01000100, 0x000000ff0101ff00, 0x000000ff010100ff, 0x000000ff01010000, 0x000000ff01010101, 0x00000000ffffff00, 0x00000000ffffff01,
    0x00000000ffff00ff, 0x00000000ffff0000, 0x00000000ffff0001, 0x00000000ffff0100, 0x00000000ff00ffff, 0x00000000ff00ff00, 0x00000000ff00ff01, 0x00000000ff0000ff,
    0x00000000ff000000, 0x00000000ff000001, 0x00000000ff000100, 0x00000000ff000101, 0x00000000ff01ff00, 0x00000000ff0100ff, 0x00000000ff010000, 0x00000000ff010001,
    0x00000000ff010100, 0x0000000000ffffff, 0x0000000000ffff00, 0x0000000000ffff01, 0x0000000000ff00ff, 0x0000000000ff0000, 0x0000000000ff0001, 0x0000000000ff01ff,
    0x0000000000ff0100, 0x000000000000ffff, 0x000000000000ff00, 0x000000000000ff01, 0x00000000000000ff, 0x0000000000000000, 0x0000000000000001, 0x00000000000001ff,
    0x0000000000000100, 0x0000000000000101, 0x000000000001ffff, 0x000000000001ff00, 0x00000000000100ff, 0x0000000000010000, 0x0000000000010001, 0x00000000000101ff,
    0x0000000000010100, 0x0000000000010101, 0x0000000001ffff00, 0x0000000001ff00ff, 0x0000000001ff0000, 0x0000000001ff0100, 0x0000000001ff0101, 0x000000000100ffff,
    0x000000000100ff00, 0x00000000010000ff, 0x0000000001000000, 0x0000000001000001, 0x00000000010001ff, 0x0000000001000100, 0x000000000101ff00, 0x00000000010100ff,
    0x0000000001010000, 0x0000000001010001, 0x0000000001010100, 0x00000001ffffffff, 0x00000001ffffff00, 0x00000001ffffff01, 0x00000001ffff00ff, 0x00000001ffff0001,
    0x00000001ffff01ff, 0x00000001ffff0100, 0x00000001ff00ff00, 0x00000001ff0000ff, 0x00000001ff000000, 0x00000001ff0001ff, 0x00000001ff000100, 0x00000001ff01ffff,
    0x00000001ff01ff00, 0x00000001ff01ff01, 0x00000001ff0100ff, 0x00000001ff010000, 0x00000001ff010001, 0x00000001ff0101ff, 0x00000001ff010100, 0x0000000100ffff00,
    0x0000000100ff0000, 0x0000000100ff0001, 0x0000000100ff01ff, 0x0000000100ff0100, 0x0000000100ff0101, 0x000000010000ffff, 0x000000010000ff00, 0x000000010000ff01,
    0x00000001000000ff, 0x0000000100000000, 0x0000000100000001, 0x00000001000001ff, 0x0000000100000100, 0x0000000100000101, 0x000000010001ff00, 0x00000001000100ff,
    0x0000000100010000, 0x0000000100010100, 0x0000000101ffff01, 0x0000000101ff0000, 0x0000000101ff0001, 0x0000000101ff01ff, 0x0000000101ff0100, 0x0000000101ff0101,
    0x000000010100ff00, 0x0000000101000000, 0x0000000101000101, 0x000000010101ff01, 0x0000000101010000, 0x0000000101010001, 0x00000001010101ff, 0x0000000101010100,
    0x000001ffffff00ff, 0x000001ffffff0000, 0x000001ffffff0001, 0x000001ffffff0100, 0x000001ffff00ffff, 0x000001ffff000000, 0x000001ffff0001ff, 0x000001ffff01ff00,
    0x000001ffff010101, 0x000001ff00ff0000, 0x000001ff00ff01ff, 0x000001ff00ff0101, 0x000001ff0000ff00, 0x000001ff000000ff, 0x000001ff00000000, 0x000001ff00000001,
    0x000001ff000001ff, 0x000001ff00000100, 0x000001ff0001ffff, 0x000001ff0001ff01, 0x000001ff000100ff, 0x000001ff00010000, 0x000001ff01ffff01, 0x000001ff01ff0100,
    0x000001ff0100ffff, 0x000001ff0100ff01, 0x000001ff01000000, 0x000001ff010001ff, 0x000001ff0101ff00, 0x000001ff01010100, 0x00000100ffffff00, 0x00000100ffffff01,
    0x00000100ffff0000, 0x00000100ffff0101, 0x00000100ff00ff00, 0x00000100ff0000ff, 0x00000100ff000000, 0x00000100ff000001, 0x00000100ff000100, 0x00000100ff010000,
    0x0000010000ffff00, 0x0000010000ff00ff, 0x0000010000ff0000, 0x0000010000ff0001, 0x0000010000ff0100, 0x000001000000ffff, 0x000001000000ff00, 0x000001000000ff01,
    0x00000100000000ff, 0x0000010000000000, 0x0000010000000001, 0x00000100000001ff, 0x0000010000000100, 0x0000010000000101, 0x000001000001ff00, 0x00000100000100ff,
    0x0000010000010000, 0x0000010000010001, 0x0000010000010100, 0x0000010001ffff00, 0x0000010001ff0000, 0x0000010001ff0100, 0x000001000100ff00, 0x00000100010000ff,
    0x0000010001000000, 0x0000010001000001, 0x00000100010001ff, 0x0000010001000100, 0x0000010001010000, 0x00000101ffff00ff, 0x00000101ffff01ff, 0x00000101ff000000,
    0x00000101ff000101, 0x00000101ff01ffff, 0x00000101ff010000, 0x00000101ff010001, 0x00000101ff010100, 0x0000010100ff0000, 0x0000010100ff01ff, 0x0000010100ff0100,
    0x000001010000ff00, 0x0000010100000000, 0x0000010100000001, 0x00000101000001ff, 0x0000010100000100, 0x000001010001ff01, 0x0000010100010000, 0x00000101000101ff,
    0x0000010100010101, 0x0000010101ffff00, 0x0000010101ff0101, 0x000001010100ff01, 0x0000010101000000, 0x0000010101000001, 0x00000101010001ff, 0x0000010101000101,
    0x000001010101ff00, 0x0001ffffffff0000, 0x0001ffffff0000ff, 0x0001ffffff000001, 0x0001ffffff000100, 0x0001ffffff010000, 0x0001ffff00ff00ff, 0x0001ffff0000ffff,
    0x0001ffff00000000, 0x0001ffff00000001, 0x0001ffff000001ff, 0x0001ffff00000101, 0x0001ffff0001ff00, 0x0001ffff000100ff, 0x0001ffff00010001, 0x0001ffff00010100,
    0x0001ffff01ffff00, 0x0001ffff01000001, 0x0001ffff01010000, 0x0001ff00ffffff00, 0x0001ff00ffff00ff, 0x0001ff00ffff0001, 0x0001ff00ffff0100, 0x0001ff00ff00ff01,
    0x0001ff00ff000000, 0x0001ff00ff01ff00, 0x0001ff00ff01ff01, 0x0001ff00ff010001, 0x0001ff00ff010100, 0x0001ff0000ff0000, 0x0001ff0000ff0100, 0x0001ff000000ff00,
    0x0001ff0000000000, 0x0001ff0000000001, 0x0001ff0000000100, 0x0001ff0000010000, 0x0001ff0000010001, 0x0001ff0000010101, 0x0001ff0001ff00ff, 0x0001ff0001ff0101,
    0x0001ff000100ff01, 0x0001ff0001000000, 0x0001ff000101ff00, 0x0001ff0001010001, 0x0001ff0001010100, 0x0001ff01ff00ff00, 0x0001ff01ff000001, 0x0001ff01ff000100,
    0x0001ff0100ffffff, 0x0001ff0100ffff00, 0x0001ff0100ff0001, 0x0001ff0100000000, 0x0001ff0100000001, 0x0001ff01000001ff, 0x0001ff010001ffff, 0x0001ff0101ff0000,
    0x0001ff010100ff00, 0x0001ff0101000001, 0x0001ff0101010000, 0x000100ffff00ff00, 0x000100ffff00ff01, 0x000100ffff000000, 0x000100ffff000001, 0x000100ffff000101,
    0x000100ffff01ff00, 0x000100ffff010001, 0x000100ffff010100, 0x000100ff00ffffff, 0x000100ff00ffff01, 0x000100ff00ff0000, 0x000100ff00ff01ff, 0x000100ff00ff0101,
    0x000100ff0000ff00, 0x000100ff000000ff, 0x000100ff00000000, 0x000100ff00000001, 0x000100ff00000100, 0x000100ff00000101, 0x000100ff0001ffff, 0x000100ff0001ff01,
    0x000100ff00010000, 0x000100ff01ff00ff, 0x000100ff01ff0000, 0x000100ff01ff0100, 0x000100ff0100ffff, 0x000100ff0100ff01, 0x000100ff010000ff, 0x000100ff01000000,
    0x000100ff01000001, 0x000100ff010001ff, 0x000100ff01000101, 0x000100ff0101ff00, 0x000100ff010100ff, 0x000100ff01010100, 0x00010000ffff0000, 0x00010000ffff01ff,
    0x00010000ffff0101, 0x00010000ff00ff00, 0x00010000ff000000, 0x00010000ff000001, 0x00010000ff000100, 0x0001000000ff00ff, 0x0001000000ff0000, 0x0001000000ff0001,
    0x0001000000ff0100, 0x000100000000ffff, 0x000100000000ff00, 0x00010000000000ff, 0x0001000000000000, 0x0001000000000001, 0x0001000000000100, 0x000100000001ff00,
    0x00010000000100ff, 0x0001000000010000, 0x0001000000010001, 0x0001000000010100, 0x0001000001ff0001, 0x0001000001ff0100, 0x0001000001ff0101, 0x000100000100ff00,
    0x0001000001000000, 0x0001000001000001, 0x0001000001000100, 0x0001000001000101, 0x000100000101ff01, 0x0001000001010000, 0x0001000001010001, 0x00010000010101ff,
    0x00010001ffffff01, 0x00010001ffff0100, 0x00010001ff000000, 0x00010001ff01ffff, 0x00010001ff010001, 0x00010001ff0101ff, 0x00010001ff010100, 0x0001000100ffffff,
    0x0001000100ff0000, 0x0001000100ff01ff, 0x0001000100ff0101, 0x000100010000ff00, 0x00010001000000ff, 0x0001000100000000, 0x0001000100000001, 0x00010001000001ff,
    0x0001000100000101, 0x000100010001ffff, 0x0001000100010000, 0x00010001000101ff, 0x0001000101ffffff, 0x0001000101ffff01, 0x0001000101ff0000, 0x0001000101ff0101,
    0x00010001010000ff, 0x0001000101000001, 0x00010001010001ff, 0x0001000101000100, 0x000100010101ffff, 0x00010001010100ff, 0x0001000101010001, 0x0001000101010101,
    0x000101ffff000001, 0x000101ffff000100, 0x000101ffff010000, 0x000101ff00ffff00, 0x000101ff0000ff01, 0x000101ff00000000, 0x000101ff00000101, 0x000101ff0001ff00,
    0x000101ff00010100, 0x000101ff01ff0000, 0x000101ff0100ff00, 0x000101ff010001ff, 0x000101ff01010001, 0x00010100ffffff00, 0x00010100ffff00ff, 0x00010100ff00ffff,
    0x00010100ff000000, 0x00010100ff01ff00, 0x00010100ff0100ff, 0x00010100ff010001, 0x00010100ff010100, 0x0001010000ffffff, 0x0001010000ffff00, 0x0001010000ff0000,
    0x0001010000ff0001, 0x0001010000ff01ff, 0x000101000000ff00, 0x00010100000000ff, 0x0001010000000000, 0x0001010000000001, 0x0001010000000100, 0x000101000001ffff,
    0x0001010000010000, 0x0001010000010101, 0x0001010001ffff01, 0x0001010001ff00ff, 0x0001010001ff0101, 0x0001010001000000, 0x000101000101ff00, 0x00010100010100ff,
    0x0001010001010000, 0x0001010001010100, 0x00010101ff00ff00, 0x00010101ff000001, 0x00010101ff0001ff, 0x0001010100ffff00, 0x0001010100ff00ff, 0x0001010100ff0100,
    0x000101010000ffff, 0x0001010100000000, 0x00010101000001ff, 0x0001010100000101, 0x00010101000100ff, 0x0001010100010000, 0x0001010100010100, 0x0001010101ff0001,
    0x00010101010000ff, 0x00010101010001ff, 0x0001010101000101, 0x0001010101010001, 0x01ffffffffffffff, 0x01ffffffffffff01, 0x01ffffffffff01ff, 0x01ffffffffff0101,
    0x01ffffffff01ffff, 0x01ffffffff01ff01, 0x01ffffffff0101ff, 0x01ffffffff010101, 0x01ffffff00ff0000, 0x01ffffff0000ffff, 0x01ffffff0000ff00, 0x01ffffff000000ff,
    0x01ffffff00000001, 0x01ffffff00000100, 0x01ffffff00010000, 0x01ffffff01ffffff, 0x01ffffff01ffff01, 0x01ffffff01ff01ff, 0x01ffffff01ff0101, 0x01ffffff01000000,
    0x01ffffff0101ffff, 0x01ffffff0101ff01, 0x01ffffff010101ff, 0x01ffffff01010101, 0x01ffff00ffff0000, 0x01ffff00ff00ff00, 0x01ffff00ff0000ff, 0x01ffff00ff000001,
    0x01ffff00ff000100, 0x01ffff00ff010000, 0x01ffff0000ffff00, 0x01ffff0000ff00ff, 0x01ffff0000ff0100, 0x01ffff000000ffff, 0x01ffff000000ff01, 0x01ffff0000000000,
    0x01ffff0000000001, 0x01ffff00000001ff, 0x01ffff0000000100, 0x01ffff00000100ff, 0x01ffff0000010001, 0x01ffff0000010100, 0x01ffff0001ff0000, 0x01ffff0001ff0100,
    0x01ffff00010000ff, 0x01ffff0001000001, 0x01ffff0001000100, 0x01ffff0001010000, 0x01ffff01ffffffff, 0x01ffff01ffffff01, 0x01ffff01ffff01ff, 0x01ffff01ffff0101,
    0x01ffff01ff000000, 0x01ffff01ff01ffff, 0x01ffff01ff01ff01, 0x01ffff01ff0101ff, 0x01ffff01ff010101, 0x01ffff010000ff00, 0x01ffff01000000ff, 0x01ffff0100000100,
    0x01ffff0100010000, 0x01ffff0101ffffff, 0x01ffff0101ffff01, 0x01ffff0101ff01ff, 0x01ffff0101ff0101, 0x01ffff0101000000, 0x01ffff010101ffff, 0x01ffff010101ff01,
    0x01ffff01010101ff, 0x01ffff0101010101, 0x01ff00ffff0000ff, 0x01ff00ffff000100, 0x01ff00ff00ffff00, 0x01ff00ff00ff00ff, 0x01ff00ff0000ff00, 0x01ff00ff00000000,
    0x01ff00ff00000101, 0x01ff00ff0001ff00, 0x01ff00ff000100ff, 0x01ff00ff00010100, 0x01ff00ff010000ff, 0x01ff00ff01000100, 0x01ff0000ffffff00, 0x01ff0000ffff0100,
    0x01ff0000ff00ff01, 0x01ff0000ff000000, 0x01ff0000ff000101, 0x01ff0000ff010001, 0x01ff0000ff010100, 0x01ff000000ffffff, 0x01ff000000ffff00, 0x01ff000000ff0000,
    0x01ff000000ff01ff, 0x01ff00000000ff00, 0x01ff0000000000ff, 0x01ff000000000000, 0x01ff000000000001, 0x01ff000000000100, 0x01ff000000000101, 0x01ff000000010000,
    0x01ff000000010001, 0x01ff0000000101ff, 0x01ff000000010101, 0x01ff000001ffff00, 0x01ff000001ff00ff, 0x01ff000001ff0001, 0x01ff000001ff0100, 0x01ff00000100ffff,
    0x01ff00000100ff01, 0x01ff000001000000, 0x01ff0000010001ff, 0x01ff000001010001, 0x01ff0001ff00ff00, 0x01ff0001ff000001, 0x01ff0001ff000100, 0x01ff0001ff010000,
    0x01ff000100ffff00, 0x01ff000100ff00ff, 0x01ff000100ff0100, 0x01ff000100ff0101, 0x01ff00010000ffff, 0x01ff000100000000, 0x01ff000100000100, 0x01ff000100000101,
    0x01ff00010001ff00, 0x01ff000100010001, 0x01ff000100010101, 0x01ff000101ff0000, 0x01ff00010100ff00, 0x01ff000101000101, 0x01ff0001010100ff, 0x01ff01ffffffffff,
    0x01ff01ffffffff01, 0x01ff01ffffff01ff, 0x01ff01ffffff0101, 0x01ff01ffff000000, 0x01ff01ffff01ffff, 0x01ff01ffff01ff01, 0x01ff01ffff0101ff, 0x01ff01ffff010101,
    0x01ff01ff00ffff00, 0x01ff01ff00ff0000, 0x01ff01ff0000ff00, 0x01ff01ff000000ff, 0x01ff01ff00000100, 0x01ff01ff00010000, 0x01ff01ff00010100, 0x01ff01ff01ffffff,
    0x01ff01ff01ffff01, 0x01ff01ff01ff01ff, 0x01ff01ff01ff0101, 0x01ff01ff01000000, 0x01ff01ff0101ffff, 0x01ff01ff0101ff01, 0x01ff01ff010101ff, 0x01ff01ff01010101,
    0x01ff0100ffff0000, 0x01ff0100ffff0001, 0x01ff0100ff00ff00, 0x01ff0100ff0000ff, 0x01ff0100ff000001, 0x01ff0100ff010000, 0x01ff010000ffff00, 0x01ff010000ff00ff,
    0x01ff010000ff0001, 0x01ff010000ff0100, 0x01ff01000000ffff, 0x01ff01000000ff01, 0x01ff010000000000, 0x01ff010000000101, 0x01ff01000001ff00, 0x01ff0100000100ff,
    0x01ff010001ff0000, 0x01ff010001000001, 0x01ff010001000100, 0x01ff010001010000, 0x01ff0101ffffffff, 0x01ff0101ffffff01, 0x01ff0101ffff01ff, 0x01ff0101ffff0101,
    0x01ff0101ff000000, 0x01ff0101ff01ffff, 0x01ff0101ff01ff01, 0x01ff0101ff0101ff, 0x01ff0101ff010101, 0x01ff010100ff0000, 0x01ff01010000ff00, 0x01ff0101000000ff,
    0x01ff010100000001, 0x01ff010101ffffff, 0x01ff010101ffff01, 0x01ff010101ff01ff, 0x01ff010101ff0101, 0x01ff010101000000, 0x01ff01010101ffff, 0x01ff01010101ff01,
    0x01ff0101010101ff, 0x01ff010101010101, 0x0100ffffffff0000, 0x0100ffffff00ff00, 0x0100ffffff000001, 0x0100ffffff0001ff, 0x0100ffffff000100, 0x0100ffffff010000,
    0x0100ffff00ffff00, 0x0100ffff00ff0001, 0x0100ffff00ff0100, 0x0100ffff00000000, 0x0100ffff000001ff, 0x0100ffff00000101, 0x0100ffff00010100, 0x0100ffff00010101,
    0x0100ffff01ff0000, 0x0100ffff0100ff00, 0x0100ffff010000ff, 0x0100ffff01000001, 0x0100ffff01000100, 0x0100ffff01010000, 0x0100ff00ffffff00, 0x0100ff00ffff00ff,
    0x0100ff00ffff0001, 0x0100ff00ffff0100, 0x0100ff00ff00ffff, 0x0100ff00ff000000, 0x0100ff00ff0001ff, 0x0100ff00ff000101, 0x0100ff00ff01ff00, 0x0100ff00ff0100ff,
    0x0100ff00ff010001, 0x0100ff00ff010100, 0x0100ff0000ffffff, 0x0100ff0000ff0000, 0x0100ff000000ffff, 0x0100ff000000ff00, 0x0100ff00000000ff, 0x0100ff0000000000,
    0x0100ff0000000001, 0x0100ff0000000100, 0x0100ff000001ff01, 0x0100ff0000010000, 0x0100ff0001ff00ff, 0x0100ff0001ff0001, 0x0100ff000100ff01, 0x0100ff0001000000,
    0x0100ff00010001ff, 0x0100ff000101ff00, 0x0100ff00010100ff, 0x0100ff0001010001, 0x0100ff0001010100, 0x0100ff01ffff0000, 0x0100ff01ff00ff00, 0x0100ff01ff0000ff,
    0x0100ff01ff000100, 0x0100ff01ff010000, 0x0100ff0100ff00ff, 0x0100ff0100ff0001, 0x0100ff0100ff0100, 0x0100ff010000ffff, 0x0100ff010000ff01, 0x0100ff0100000000,
    0x0100ff01000001ff, 0x0100ff0100010001, 0x0100ff0100010100, 0x0100ff0101ff0000, 0x0100ff01010000ff, 0x0100ff0101000001, 0x0100ff0101010100, 0x010000ffffffff00,
    0x010000ffffff00ff, 0x010000ffffff0001, 0x010000ffff00ffff, 0x010000ffff000000, 0x010000ffff0001ff, 0x010000ffff010001, 0x010000ff00ffffff, 0x010000ff00ff0101,
    0x010000ff0000ff00, 0x010000ff000000ff, 0x010000ff00000000, 0x010000ff00000001, 0x010000ff000001ff, 0x010000ff00000100, 0x010000ff0001ffff, 0x010000ff0001ff00,
    0x010000ff0001ff01, 0x010000ff00010000, 0x010000ff01ff00ff, 0x010000ff01ff0001, 0x010000ff0100ff01, 0x010000ff010000ff, 0x010000ff01000000, 0x010000ff010001ff,
    0x010000ff0101ff00, 0x010000ff01010100, 0x01000000ffffffff, 0x01000000ffff0000, 0x01000000ffff01ff, 0x01000000ffff0101, 0x01000000ff00ffff, 0x01000000ff00ff00,
    0x01000000ff0000ff, 0x01000000ff000000, 0x01000000ff000001, 0x01000000ff000100, 0x01000000ff01ff00, 0x01000000ff010000, 0x01000000ff010100, 0x01000000ff010101,
    0x0100000000ffff00, 0x0100000000ff00ff, 0x0100000000ff0000, 0x0100000000ff0001, 0x0100000000ff0100, 0x010000000000ffff, 0x010000000000ff00, 0x010000000000ff01,
    0x01000000000000ff, 0x0100000000000000, 0x0100000000000001, 0x01000000000001ff, 0x0100000000000100, 0x0100000000000101, 0x010000000001ff00, 0x01000000000100ff,
    0x0100000000010000, 0x0100000000010001, 0x0100000000010100, 0x0100000001ffff00, 0x0100000001ff0000, 0x0100000001ff01ff, 0x010000000100ff00, 0x010000000100ff01,
    0x01000000010000ff, 0x0100000001000000, 0x0100000001000001, 0x0100000001000100, 0x0100000001000101, 0x010000000101ffff, 0x010000000101ff01, 0x0100000001010000,
    0x01000000010101ff, 0x0100000001010101, 0x01000001ffffff00, 0x01000001ffff00ff, 0x01000001ff00ffff, 0x01000001ff000000, 0x01000001ff000100, 0x01000001ff01ffff,
    0x01000001ff010001, 0x01000001ff010100, 0x0100000100ff0000, 0x0100000100ff01ff, 0x0100000100ff0100, 0x010000010000ff00, 0x010000010000ff01, 0x0100000100000000,
    0x0100000100000001, 0x0100000100000100, 0x0100000100010000, 0x01000001000101ff, 0x0100000101ffff01, 0x0100000101ff00ff, 0x0100000101ff0100, 0x0100000101ff0101,
    0x010000010100ff01, 0x01000001010000ff, 0x0100000101000000, 0x01000001010100ff, 0x0100000101010001, 0x0100000101010100, 0x010001ffffff0000, 0x010001ffff000001,
    0x010001ffff000100, 0x010001ffff010000, 0x010001ff00ffff00, 0x010001ff00ff0001, 0x010001ff0000ffff, 0x010001ff0000ff01, 0x010001ff00000000, 0x010001ff00000001,
    0x010001ff00000101, 0x010001ff000100ff, 0x010001ff00010000, 0x010001ff01ff0000, 0x010001ff0100ff00, 0x010001ff01000001, 0x010001ff01000100, 0x010001ff01010000,
    0x01000100ffff00ff, 0x01000100ffff0001, 0x01000100ffff0100, 0x01000100ff00ffff, 0x01000100ff00ff01, 0x01000100ff000000, 0x01000100ff0001ff, 0x01000100ff000101,
    0x01000100ff01ffff, 0x01000100ff01ff00, 0x01000100ff0100ff, 0x01000100ff010001, 0x0100010000ffffff, 0x0100010000ffff01, 0x0100010000ff0000, 0x0100010000ff01ff,
    0x0100010000ff0101, 0x010001000000ff00, 0x01000100000000ff, 0x0100010000000000, 0x0100010000000001, 0x0100010000000100, 0x010001000001ff01, 0x0100010000010000,
    0x0100010000010001, 0x0100010000010101, 0x0100010001ffff00, 0x0100010001ff00ff, 0x010001000100ffff, 0x010001000100ff01, 0x0100010001000000, 0x0100010001000101,
    0x010001000101ff00, 0x0100010001010001, 0x01000101ffff0000, 0x01000101ff000000, 0x01000101ff010000, 0x0100010100ff00ff, 0x0100010100ff0001, 0x0100010100ff0100,
    0x010001010000ffff, 0x0100010100000000, 0x01000101000001ff, 0x010001010001ff00, 0x0100010101ff0000, 0x010001010100ff00, 0x01000101010000ff, 0x0100010101000000,
    0x0100010101000001, 0x0101ffffffffffff, 0x0101ffffffffff01, 0x0101ffffffff01ff, 0x0101ffffffff0101, 0x0101ffffff000000, 0x0101ffffff01ffff, 0x0101ffffff01ff01,
    0x0101ffffff0101ff, 0x0101ffffff010101, 0x0101ffff00ff0000, 0x0101ffff0000ff00, 0x0101ffff000000ff, 0x0101ffff00000001, 0x0101ffff00000100, 0x0101ffff01ffffff,
    0x0101ffff01ffff01, 0x0101ffff01ff01ff, 0x0101ffff01ff0101, 0x0101ffff01000000, 0x0101ffff0101ffff, 0x0101ffff0101ff01, 0x0101ffff010101ff, 0x0101ffff01010101,
    0x0101ff00ffff0000, 0x0101ff00ffff0100, 0x0101ff00ff00ff00, 0x0101ff00ff0000ff, 0x0101ff00ff000001, 0x0101ff00ff000100, 0x0101ff00ff000101, 0x0101ff0000ff0001,
    0x0101ff0000ff0100, 0x0101ff000000ff00, 0x0101ff0000000000, 0x0101ff00000001ff, 0x0101ff0000000101, 0x0101ff000001ff00, 0x0101ff00000100ff, 0x0101ff0001ff0000,
    0x0101ff000100ffff, 0x0101ff000100ff01, 0x0101ff0001000001, 0x0101ff0001000100, 0x0101ff01ffffff01, 0x0101ff01ffff01ff, 0x0101ff01ffff0101, 0x0101ff01ff00ffff,
    0x0101ff01ff000100, 0x0101ff01ff01ff01, 0x0101ff01ff0101ff, 0x0101ff01ff010101, 0x0101ff0100ff0000, 0x0101ff010000ff00, 0x0101ff0100000001, 0x0101ff0100000100,
    0x0101ff0100010000, 0x0101ff0101ffffff, 0x0101ff0101ffff01, 0x0101ff0101ff01ff, 0x0101ff0101ff0101, 0x0101ff0101000000, 0x0101ff010101ffff, 0x0101ff010101ff01,
    0x0101ff01010101ff, 0x0101ff0101010101, 0x010100ffff000100, 0x010100ffff010000, 0x010100ff00ffff00, 0x010100ff00ff00ff, 0x010100ff0000ffff, 0x010100ff000000ff,
    0x010100ff00000000, 0x010100ff000001ff, 0x010100ff00000101, 0x010100ff0001ff00, 0x010100ff00010000, 0x010100ff00010001, 0x010100ff000101ff, 0x010100ff00010100,
    0x010100ff01ff0000, 0x01010000ffff0001, 0x01010000ffff0100, 0x01010000ff00ffff, 0x01010000ff00ff01, 0x01010000ff000000, 0x01010000ff0001ff, 0x01010000ff010001,
    0x01010000ff010100, 0x0101000000ffff01, 0x0101000000ff0000, 0x010100000000ff00, 0x01010000000000ff, 0x0101000000000000, 0x0101000000000001, 0x0101000000000100,
    0x0101000000010000, 0x0101000000010101, 0x0101000001ffff00, 0x0101000001ff00ff, 0x0101000001ff0000, 0x0101000001ff0001, 0x0101000001ff0100, 0x010100000100ff01,
    0x0101000001000000, 0x01010000010001ff, 0x01010001ffff0000, 0x01010001ff00ff00, 0x01010001ff000001, 0x01010001ff000101, 0x01010001ff01ff00, 0x01010001ff010000,
    0x0101000100ff00ff, 0x0101000100ff0001, 0x0101000100ff0101, 0x010100010000ff01, 0x0101000100000000, 0x0101000100000001, 0x01010001000001ff, 0x010100010001ffff,
    0x010100010001ff01, 0x0101000101ff0001, 0x010100010100ffff, 0x0101000101000000, 0x0101000101000001, 0x0101000101000100, 0x010100010101ff00, 0x01010001010100ff,
    0x0101000101010001, 0x010101ffffffffff, 0x010101ffffffff01, 0x010101ffffff01ff, 0x010101ffffff0101, 0x010101ffff01ffff, 0x010101ffff01ff01, 0x010101ffff0101ff,
    0x010101ffff010101, 0x010101ff0000ff00, 0x010101ff000000ff, 0x010101ff00000001, 0x010101ff00000100, 0x010101ff01ffffff, 0x010101ff01ffff01, 0x010101ff01ff01ff,
    0x010101ff01ff0101, 0x010101ff01000000, 0x010101ff0101ffff, 0x010101ff0101ff01, 0x010101ff010101ff, 0x010101ff01010101, 0x01010100ffff0000, 0x01010100ff0000ff,
    0x01010100ff000100, 0x01010100ff01ff00, 0x01010100ff010000, 0x0101010000ffff00, 0x010101000000ffff, 0x0101010000000000, 0x0101010000000101, 0x010101000001ff00,
    0x0101010000010001, 0x0101010000010100, 0x010101000100ffff, 0x0101010001000001, 0x01010101ffffffff, 0x01010101ffffff01, 0x01010101ffff01ff, 0x01010101ffff0101,
    0x01010101ff01ffff, 0x01010101ff01ff01, 0x01010101ff0101ff, 0x01010101ff010101, 0x010101010000ff00, 0x01010101000000ff, 0x0101010100000001, 0x0101010101ffffff,
    0x0101010101ffff01, 0x0101010101ff01ff, 0x0101010101ff0101, 0x0101010101000000, 0x010101010101ffff, 0x010101010101ff01, 0x01010101010101ff, 0x0101010101010101,
};
/* ================= dequantization (ggml-quants.c, verbatim) ================= */

#define IQ1S_DELTA PICOLM_IQ1S_DELTA

void dequantize_row_iq2_xxs(const void *src, float *dst, int n) {
    const block_iq2_xxs *x = (const block_iq2_xxs *)src;
    const int nb = n / QK_K;

    uint32_t aux32[2];
    const uint8_t *aux8 = (const uint8_t *)aux32;
    float *y = dst;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            memcpy(aux32, x[i].qs + 4*ib32, 2*sizeof(uint32_t));
            const float db = d * (0.5f + (aux32[1] >> 28)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t *grid = (const uint8_t *)(iq2xxs_grid + aux8[l]);
                const uint8_t signs = ksigns_iq2xs[(aux32[1] >> 7*l) & 127];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

void dequantize_row_iq2_xs(const void *src, float *dst, int n) {
    const block_iq2_xs *x = (const block_iq2_xs *)src;
    const int nb = n / QK_K;

    float db[2];
    float *y = dst;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const uint8_t *grid = (const uint8_t *)(iq2xs_grid + (x[i].qs[4*ib32 + l] & 511));
                const uint8_t signs = ksigns_iq2xs[x[i].qs[4*ib32 + l] >> 9];
                for (int j = 0; j < 8; ++j) {
                    y[j] = db[l/2] * grid[j] * (signs & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                y += 8;
            }
        }
    }
}

void dequantize_row_iq2_s(const void *src, float *dst, int n) {
    const block_iq2_s *x = (const block_iq2_s *)src;
    const int nb = n / QK_K;

    float db[2];
    float *y = dst;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const uint8_t *signs = qs + QK_K/8;
        for (int ib32 = 0; ib32 < QK_K/32; ++ib32) {
            db[0] = d * (0.5f + (x[i].scales[ib32] & 0xf)) * 0.25f;
            db[1] = d * (0.5f + (x[i].scales[ib32] >>  4)) * 0.25f;
            for (int l = 0; l < 4; ++l) {
                const float dl = db[l/2];
                const uint8_t *grid = (const uint8_t *)(iq2s_grid + (qs[l] | (qh[ib32] << (8-2*l) & 0x300)));
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * grid[j] * (signs[l] & kmask_iq2xs[j] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 4;
            signs += 4;
        }
    }
}

void dequantize_row_iq3_s(const void *src, float *dst, int n) {
    const block_iq3_s *x = (const block_iq3_s *)src;
    const int nb = n / QK_K;

    float *y = dst;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const uint8_t *signs = x[i].signs;
        for (int ib32 = 0; ib32 < QK_K/32; ib32 += 2) {
            const float db1 = d * (1 + 2*(x[i].scales[ib32/2] & 0xf));
            const float db2 = d * (1 + 2*(x[i].scales[ib32/2] >>  4));
            for (int l = 0; l < 4; ++l) {
                const uint8_t *grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[0] << (8-2*l)) & 256)));
                const uint8_t *grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[0] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j+0] = db1 * grid1[j] * (signs[l] & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    y[j+4] = db1 * grid2[j] * (signs[l] & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qs += 8;
            signs += 4;
            for (int l = 0; l < 4; ++l) {
                const uint8_t *grid1 = (const uint8_t *)(iq3s_grid + (qs[2*l+0] | ((qh[1] << (8-2*l)) & 256)));
                const uint8_t *grid2 = (const uint8_t *)(iq3s_grid + (qs[2*l+1] | ((qh[1] << (7-2*l)) & 256)));
                for (int j = 0; j < 4; ++j) {
                    y[j+0] = db2 * grid1[j] * (signs[l] & kmask_iq2xs[j+0] ? -1.f : 1.f);
                    y[j+4] = db2 * grid2[j] * (signs[l] & kmask_iq2xs[j+4] ? -1.f : 1.f);
                }
                y += 8;
            }
            qh += 2;
            qs += 8;
            signs += 4;
        }
    }
}

void dequantize_row_iq1_s(const void *src, float *dst, int n) {
    const block_iq1_s *x = (const block_iq1_s *)src;
    const int nb = n / QK_K;

    float *y = dst;

    for (int i = 0; i < nb; i++) {
        const float d = fp16_to_fp32_lookup(x[i].d);
        const uint8_t  *qs = x[i].qs;
        const uint16_t *qh = x[i].qh;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const float dl = d * (2*((qh[ib] >> 12) & 7) + 1);
            const float delta = qh[ib] & 0x8000 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 4; ++l) {
                const int8_t *grid = (const int8_t *)(picolm_iq1s_grid + (qs[l] | (((qh[ib] >> 3*l) & 7) << 8)));
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl * (grid[j] + delta);
                }
                y += 8;
            }
            qs += 4;
        }
    }
}

void dequantize_row_iq1_m(const void *src, float *dst, int n) {
    const block_iq1_m *x = (const block_iq1_m *)src;
    const int nb = n / QK_K;

    float *y = dst;
    float delta[4];
    uint16_t idx[4];
    uint16_t d_raw;

    for (int i = 0; i < nb; i++) {
        const uint16_t *sc = (const uint16_t *)x[i].scales;
        d_raw = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) | ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
        const float d = fp16_to_fp32_lookup(d_raw);
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        for (int ib = 0; ib < QK_K/32; ++ib) {
            const float dl1 = d * (2*((sc[ib/2] >> (6*(ib%2)+0)) & 0x7) + 1);
            const float dl2 = d * (2*((sc[ib/2] >> (6*(ib%2)+3)) & 0x7) + 1);
            idx[0] = qs[0] | ((qh[0] << 8) & 0x700);
            idx[1] = qs[1] | ((qh[0] << 4) & 0x700);
            idx[2] = qs[2] | ((qh[1] << 8) & 0x700);
            idx[3] = qs[3] | ((qh[1] << 4) & 0x700);
            delta[0] = qh[0] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[1] = qh[0] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[2] = qh[1] & 0x08 ? -IQ1S_DELTA : IQ1S_DELTA;
            delta[3] = qh[1] & 0x80 ? -IQ1S_DELTA : IQ1S_DELTA;
            for (int l = 0; l < 2; ++l) {
                const int8_t *grid = (const int8_t *)(picolm_iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl1 * (grid[j] + delta[l]);
                }
                y += 8;
            }
            for (int l = 2; l < 4; ++l) {
                const int8_t *grid = (const int8_t *)(picolm_iq1s_grid + idx[l]);
                for (int j = 0; j < 8; ++j) {
                    y[j] = dl2 * (grid[j] + delta[l]);
                }
                y += 8;
            }
            qs += 4;
            qh += 2;
        }
    }
}

/* ================= scalar GEMV vs Q8_K activations =========================
 * Dequantize one 256-value weight block into a stack buffer, dot it with the
 * Q8_K activation block (qs * d), accumulate. Correct for n % 256 == 0.
 * ============================================================================ */


float vec_dot_iq2_xxs_q8_k_scalar(const void *vx, const void *vy, int n) {
    const block_iq2_xxs *w = (const block_iq2_xxs *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float tmp[QK_K];
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        dequantize_row_iq2_xxs((const void *)(w + i), tmp, QK_K);
        const int8_t *qs = y[i].qs;
        float b = 0.0f;
        for (int j = 0; j < QK_K; j++) b += tmp[j] * (float)qs[j];
        sumf += b * y[i].d;
    }
    return sumf;
}

float vec_dot_iq2_xs_q8_k_scalar(const void *vx, const void *vy, int n) {
    const block_iq2_xs *w = (const block_iq2_xs *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float tmp[QK_K];
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        dequantize_row_iq2_xs((const void *)(w + i), tmp, QK_K);
        const int8_t *qs = y[i].qs;
        float b = 0.0f;
        for (int j = 0; j < QK_K; j++) b += tmp[j] * (float)qs[j];
        sumf += b * y[i].d;
    }
    return sumf;
}

float vec_dot_iq1_s_q8_k_scalar(const void *vx, const void *vy, int n) {
    const block_iq1_s *w = (const block_iq1_s *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float tmp[QK_K];
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        dequantize_row_iq1_s((const void *)(w + i), tmp, QK_K);
        const int8_t *qs = y[i].qs;
        float b = 0.0f;
        for (int j = 0; j < QK_K; j++) b += tmp[j] * (float)qs[j];
        sumf += b * y[i].d;
    }
    return sumf;
}

float vec_dot_iq3_s_q8_k_scalar(const void *vx, const void *vy, int n) {
    const block_iq3_s *w = (const block_iq3_s *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float tmp[QK_K];
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        dequantize_row_iq3_s((const void *)(w + i), tmp, QK_K);
        const int8_t *qs = y[i].qs;
        float b = 0.0f;
        for (int j = 0; j < QK_K; j++) b += tmp[j] * (float)qs[j];
        sumf += b * y[i].d;
    }
    return sumf;
}

float vec_dot_iq2_s_q8_k_scalar(const void *vx, const void *vy, int n) {
    const block_iq2_s *w = (const block_iq2_s *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float tmp[QK_K];
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        dequantize_row_iq2_s((const void *)(w + i), tmp, QK_K);
        const int8_t *qs = y[i].qs;
        float b = 0.0f;
        for (int j = 0; j < QK_K; j++) b += tmp[j] * (float)qs[j];
        sumf += b * y[i].d;
    }
    return sumf;
}

float vec_dot_iq1_m_q8_k_scalar(const void *vx, const void *vy, int n) {
    const block_iq1_m *w = (const block_iq1_m *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float tmp[QK_K];
    float sumf = 0.0f;
    for (int i = 0; i < nb; i++) {
        dequantize_row_iq1_m((const void *)(w + i), tmp, QK_K);
        const int8_t *qs = y[i].qs;
        float b = 0.0f;
        for (int j = 0; j < QK_K; j++) b += tmp[j] * (float)qs[j];
        sumf += b * y[i].d;
    }
    return sumf;
}



/* ================================================================
 * AVX2 GEMV for the grid quants (IQ2_XXS, IQ2_XS).
 *
 * Replaces "dequantize a 256-value block into a float buffer, then float-dot"
 * with an integer MAC, using the same shape as iq6_mac() in sgemm_iq6_k.c:
 *
 *     a = sign_epi8(v, v)      -> |grid| as unsigned bytes
 *     s = sign_epi8(y, v)      -> activation, negated where the grid byte is
 *     p = maddubs_epi16(a, s)  -> unsigned x signed byte MAC
 *     acc += madd_epi16(p, scale16)
 *
 * sign_epi8(v,v) is what makes this general: it turns a SIGNED int8 grid into
 * unsigned magnitude with the sign folded into the activation, which plain
 * maddubs_epi16 cannot do. For the unsigned IQ2 grids it is a plain absolute
 * value and costs one instruction.
 *
 * The per-sub-block scale rides in as a 16-bit multiplier and the fp16 delta is
 * applied once per 256-value block, so there is no 1 KB float staging buffer
 * and no per-element int->float conversion.
 *
 * The scalar vec_dot_iq*_q8_k_scalar() functions remain the reference;
 * tests/check_iq_gemv.c compares every kernel here against them.
 * ================================================================ */

#if defined(__AVX2__)
/* One 32-byte vector of grid values: four uint64 entries, first entry lowest. */
static inline __m256i iq_grid4x8(const uint64_t *base, unsigned a, unsigned b,
                                 unsigned c, unsigned d) {
    const __m128i lo = _mm_set_epi64x((long long)base[b], (long long)base[a]);
    const __m128i hi = _mm_set_epi64x((long long)base[d], (long long)base[c]);
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

/* One 8-byte +-1 mask from a 7-bit sign code, as a 64-bit integer. */
static inline uint64_t iq_sign8(unsigned code) {
    return *(const uint64_t *)(const void *)
        ((const int8_t *)iq3xxs_sign_tab + 8 * (size_t)(code & 127));
}

/* 32 +-1 bytes from four 7-bit sign codes, in value order (code0 first). */
static inline __m256i iq_sign32(unsigned c0, unsigned c1, unsigned c2, unsigned c3) {
    const __m128i lo = _mm_set_epi64x((long long)iq_sign8(c1), (long long)iq_sign8(c0));
    const __m128i hi = _mm_set_epi64x((long long)iq_sign8(c3), (long long)iq_sign8(c2));
    return _mm256_inserti128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

/* |v| x (y negated where v is negative), 32 int16 lane products. */
static inline __m256i iq_mac32(__m256i v, __m256i y) {
    return _mm256_maddubs_epi16(_mm256_sign_epi8(v, v), _mm256_sign_epi8(y, v));
}

/* IQ1 grid rows hold TERNARY values {-1, 0, +1} in value order (unlike
 * IQ2/IQ3, whose grids are magnitude-only and get a separate sign table).
 * Dotting that against int8 needs a signed x signed multiply, which x86 lacks,
 * so it is |v| x sign(y, v) via maddubs -- iq_mac32(), the same helper the IQ2
 * kernels use. Do NOT simplify this to an all-ones first operand: the zeros in
 * the grid are real and would be dropped. */
#define iq_mac32_i8 iq_mac32

/* Same as iq_grid4x8() but for the IQ1 11-bit index (8-bit qs + 3 high bits
 * already folded in by the caller), i.e. the four indices are passed by value. */
static inline __m256i iq_grid4x8_from8(const uint64_t *base,
                                       unsigned a, unsigned b, unsigned c, unsigned d) {
    return iq_grid4x8(base, a & 2047u, b & 2047u, c & 2047u, d & 2047u);
}
#endif

#if defined(__AVX2__)
/* Shuffle masks for unpacking 16 per-sub-block scales (2*s+1) into
 * [slo x8, shi x8] per 32-weight group (used by IQ2_XS and IQ2_S). */
static const uint8_t iq2_scale_shuf[128] = {
     0, 0, 0, 0, 0, 0, 0, 0,  1, 1, 1, 1, 1, 1, 1, 1,
     2, 2, 2, 2, 2, 2, 2, 2,  3, 3, 3, 3, 3, 3, 3, 3,
     4, 4, 4, 4, 4, 4, 4, 4,  5, 5, 5, 5, 5, 5, 5, 5,
     6, 6, 6, 6, 6, 6, 6, 6,  7, 7, 7, 7, 7, 7, 7, 7,
     8, 8, 8, 8, 8, 8, 8, 8,  9, 9, 9, 9, 9, 9, 9, 9,
    10,10,10,10,10,10,10,10, 11,11,11,11,11,11,11,11,
    12,12,12,12,12,12,12,12, 13,13,13,13,13,13,13,13,
    14,14,14,14,14,14,14,14, 15,15,15,15,15,15,15,15,
};

/* Unpack 8 packed nibble-pair scale bytes into 16 bytes of (2*s + 1). */
static inline __m128i iq2_unpack_scales16(const uint8_t *sc) {
    uint64_t aux64;
    memcpy(&aux64, sc, 8);
    const __m128i m4 = _mm_set1_epi8(0x0f);
    const __m128i m1 = _mm_set1_epi8(1);
    const __m128i raw = _mm_cvtsi64_si128((long long)aux64);
    const __m128i lo = _mm_and_si128(raw, m4);
    const __m128i hi = _mm_and_si128(_mm_srli_epi16(raw, 4), m4);
    const __m128i interleaved = _mm_unpacklo_epi8(lo, hi);
    return _mm_add_epi8(_mm_slli_epi16(interleaved, 1), m1);
}

static float vec_dot_iq2_xxs_q8_k_avx2(const void *vx, const void *vy, int n) {
    const block_iq2_xxs *x = (const block_iq2_xxs *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    __m256 accf = _mm256_setzero_ps();
    iq3xxs_sign_init();
    for (int i = 0; i < nb; ++i) {
        /* The reference computes db = d*(0.5+ls)*0.25 per sub-block. We use the
         * integer multiplier (2*ls+1) = 2*(0.5+ls), which is twice too large,
         * so the constant folded in here is 0.25/2 = 0.125. */
        const float d = fp16_to_fp32_lookup(x[i].d) * y[i].d * 0.125f;
        const int8_t *q8 = y[i].qs;
        __m256i sumi = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            uint32_t aux32[2];
            memcpy(aux32, x[i].qs + 4 * ib32, sizeof aux32);
            const unsigned char *a8 = (const unsigned char *)aux32;
            const __m256i v = iq_grid4x8(iq2xxs_grid, a8[0], a8[1], a8[2], a8[3]);
            const __m256i s = iq_sign32((aux32[1] >>  0) & 127u, (aux32[1] >>  7) & 127u,
                                        (aux32[1] >> 14) & 127u, (aux32[1] >> 21) & 127u);
            const __m256i q = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q8), s);
            q8 += 32;
            /* iq2xxs_grid entries are unsigned (<= 43), so maddubs directly. */
            sumi = _mm256_add_epi32(sumi,
                   _mm256_madd_epi16(_mm256_maddubs_epi16(v, q),
                                     _mm256_set1_epi16((short)(2 * (int)(aux32[1] >> 28) + 1))));
        }
        accf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accf);
    }
    return iq3xxs_hsum(accf);
}

static float vec_dot_iq2_xs_q8_k_avx2(const void *vx, const void *vy, int n) {
    const block_iq2_xs *x = (const block_iq2_xs *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;

    static const uint8_t sign_shuf_1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x04, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06, 0x06,
    };
    static const uint8_t sign_shuf_2[32] = {
        0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x08, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a, 0x0a,
        0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0c, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e, 0x0e,
    };
    static const uint8_t bit_sel_bytes[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80, 0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };
    static const uint8_t parity_lut_bytes[32] = {
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
        0x00, 0x80, 0x80, 0x00, 0x80, 0x00, 0x00, 0x80, 0x80, 0x00, 0x00, 0x80, 0x00, 0x80, 0x80, 0x00,
    };

    const __m256i shuf1 = _mm256_loadu_si256((const __m256i *)sign_shuf_1);
    const __m256i shuf2 = _mm256_loadu_si256((const __m256i *)sign_shuf_2);
    const __m256i bitsel = _mm256_loadu_si256((const __m256i *)bit_sel_bytes);
    const __m256i parity_lut = _mm256_loadu_si256((const __m256i *)parity_lut_bytes);
    const __m256i mone = _mm256_set1_epi8(1);

    __m256 accf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32_lookup(x[i].d) * y[i].d;
        const uint16_t *q2 = x[i].qs;
        const int8_t *q8 = y[i].qs;
        const __m128i scales = iq2_unpack_scales16(x[i].scales);

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();

        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 4) {
            /* Compute all 16 even-parity 8-bit sign masks in SIMD (zero table loads). */
            const __m256i q2_data = _mm256_loadu_si256((const __m256i *)q2);
            const __m256i ps = _mm256_srli_epi16(q2_data, 9);
            const __m256i psu = _mm256_srli_epi16(q2_data, 13);
            const __m256i odd = _mm256_shuffle_epi8(parity_lut, _mm256_xor_si256(ps, psu));
            const __m256i full_signs = _mm256_or_si256(ps, odd);

            const __m128i fs_l = _mm256_castsi256_si128(full_signs);
            const __m128i fs_h = _mm256_extracti128_si256(full_signs, 1);
            const __m256i fs1 = _mm256_inserti128_si256(_mm256_castsi128_si256(fs_l), fs_l, 1);

            /* Process each 32-weight group immediately to avoid YMM register spills.
             * iq2xs_grid values are strictly unsigned (<= 43), so maddubs directly. */
            {
                const __m256i v1 = iq_grid4x8(iq2xs_grid, q2[0] & 511, q2[1] & 511, q2[2] & 511, q2[3] & 511);
                __m256i sg = _mm256_shuffle_epi8(fs1, shuf1);
                sg = _mm256_cmpeq_epi8(_mm256_and_si256(sg, bitsel), bitsel);
                const __m256i q8s = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(q8 + 0)),
                                                     _mm256_or_si256(sg, mone));
                const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales,
                    _mm_loadu_si128((const __m128i *)(iq2_scale_shuf + 16 * (ib32 + 0)))));
                sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(v1, q8s), sc));
            }
            {
                const __m256i v2 = iq_grid4x8(iq2xs_grid, q2[4] & 511, q2[5] & 511, q2[6] & 511, q2[7] & 511);
                __m256i sg = _mm256_shuffle_epi8(fs1, shuf2);
                sg = _mm256_cmpeq_epi8(_mm256_and_si256(sg, bitsel), bitsel);
                const __m256i q8s = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(q8 + 32)),
                                                     _mm256_or_si256(sg, mone));
                const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales,
                    _mm_loadu_si128((const __m128i *)(iq2_scale_shuf + 16 * (ib32 + 1)))));
                sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(_mm256_maddubs_epi16(v2, q8s), sc));
            }

            const __m256i fs2 = _mm256_inserti128_si256(_mm256_castsi128_si256(fs_h), fs_h, 1);
            {
                const __m256i v3 = iq_grid4x8(iq2xs_grid, q2[8] & 511, q2[9] & 511, q2[10] & 511, q2[11] & 511);
                __m256i sg = _mm256_shuffle_epi8(fs2, shuf1);
                sg = _mm256_cmpeq_epi8(_mm256_and_si256(sg, bitsel), bitsel);
                const __m256i q8s = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(q8 + 64)),
                                                     _mm256_or_si256(sg, mone));
                const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales,
                    _mm_loadu_si128((const __m128i *)(iq2_scale_shuf + 16 * (ib32 + 2)))));
                sumi1 = _mm256_add_epi32(sumi1, _mm256_madd_epi16(_mm256_maddubs_epi16(v3, q8s), sc));
            }
            {
                const __m256i v4 = iq_grid4x8(iq2xs_grid, q2[12] & 511, q2[13] & 511, q2[14] & 511, q2[15] & 511);
                __m256i sg = _mm256_shuffle_epi8(fs2, shuf2);
                sg = _mm256_cmpeq_epi8(_mm256_and_si256(sg, bitsel), bitsel);
                const __m256i q8s = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)(q8 + 96)),
                                                     _mm256_or_si256(sg, mone));
                const __m256i sc = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales,
                    _mm_loadu_si128((const __m128i *)(iq2_scale_shuf + 16 * (ib32 + 3)))));
                sumi2 = _mm256_add_epi32(sumi2, _mm256_madd_epi16(_mm256_maddubs_epi16(v4, q8s), sc));
            }
            q2 += 16;
            q8 += 128;
        }

        accf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accf);
    }
    return 0.125f * iq3xxs_hsum(accf);
}

/* Expand one sign byte (8 bits) into 8 bytes of +1/-1, bit j -> byte j.
 * sign_epi8 needs +-1, not 0/1, so a set bit becomes 0xFF (-1).
 *
 * IQ2_S stores one such byte per 8 grid values, i.e. 4 per 32-group, so the
 * single-column dot expands 32 of these per 256-block. Doing that with the
 * scalar loop this used to be cost 8*32 = 256 iterations per block, which made
 * IQ2_S 4-5x slower than IQ2_XXS (whose 7-bit codes index the precomputed
 * iq3xxs_sign_tab). Precompute the same kind of table for all 256 byte values
 * and load 8 bytes at a time instead. */
static int8_t iq2s_sign_tab[256][8];
static int iq2s_sign_tab_ready = 0;
static void iq2s_sign_init(void) {
    if (iq2s_sign_tab_ready) return;
    for (int b = 0; b < 256; ++b)
        for (int j = 0; j < 8; ++j)
            iq2s_sign_tab[b][j] = (int8_t)(((b >> j) & 1u) ? -1 : 1);
    iq2s_sign_tab_ready = 1;   /* benign race: every writer stores the same bytes */
}
static inline uint64_t iq_signbyte_to_mask(unsigned b) {
    return *(const uint64_t *)(const void *)iq2s_sign_tab[b];
}

static float vec_dot_iq2_s_q8_k_avx2(const void *vx, const void *vy, int n) {
    const block_iq2_s *x = (const block_iq2_s *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    __m256 accf = _mm256_setzero_ps();
    iq3xxs_sign_init();
    iq2s_sign_init();
    for (int i = 0; i < nb; ++i) {
        /* Reference uses db = d*(0.5+scale)*0.25 -> 2*(0.5+scale) = 2*scale+1,
         * so fold 0.125 outside. */
        const float d = fp16_to_fp32_lookup(x[i].d) * y[i].d * 0.125f;
        const int8_t *q8 = y[i].qs;
        const uint8_t *qs = x[i].qs;
        const uint8_t *qh = x[i].qh;
        const uint8_t *sgn = x[i].qs + QK_K / 8;
        const __m128i scales = iq2_unpack_scales16(x[i].scales);
        __m256i sumi = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {
            const unsigned hi = qh[ib32];
            const __m256i v = iq_grid4x8(iq2s_grid,
                                         qs[0] | ((hi << 8) & 0x300), qs[1] | ((hi << 6) & 0x300),
                                         qs[2] | ((hi << 4) & 0x300), qs[3] | ((hi << 2) & 0x300));
            const __m256i s = _mm256_set_epi64x((long long)iq_signbyte_to_mask(sgn[3]),
                                                (long long)iq_signbyte_to_mask(sgn[2]),
                                                (long long)iq_signbyte_to_mask(sgn[1]),
                                                (long long)iq_signbyte_to_mask(sgn[0]));
            const __m256i q = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q8), s);
            q8 += 32;
            const __m256i mul = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales, _mm_loadu_si128((const __m128i *)(iq2_scale_shuf + 16 * ib32))));
            sumi = _mm256_add_epi32(sumi, _mm256_madd_epi16(_mm256_maddubs_epi16(v, q), mul));
            qs += 4;
            sgn += 4;
        }
        accf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accf);
    }
    return iq3xxs_hsum(accf);
}
#endif /* __AVX2__ */

/* Public entry points: widest available kernel, exact scalar reference last. */
float vec_dot_iq2_xxs_q8_k(const void *vx, const void *vy, int n) {
#if defined(__AVX2__)
    if (n % QK_K == 0) return vec_dot_iq2_xxs_q8_k_avx2(vx, vy, n);
#endif
    return vec_dot_iq2_xxs_q8_k_scalar(vx, vy, n);
}

/* ================================================================
 * vec_dot_iq2_xxs_q8_k_cols: decode-once multi-column dot for IQ2_XXS.
 *
 * vec_dot_iq2_xxs_q8_k() redoes the grid gather, the sign-table loads and the
 * per-sub-block scale setup for EVERY activation column. In MoE prefill each
 * expert only sees a handful of tokens, which is below the decode-once R8
 * engine's gate, so the table GEMM ran the single-column dot ncols times with
 * no amortisation at all.
 *
 * This kernel hoists the per-block weight decode (grid v, signs s, scale mul)
 * out of the column loop; per column only the activation sign-negate, maddubs
 * and int16 madd remain. It does the same integer work per column, in the same
 * order, with the same float accumulation (per-column accumulator,
 * fmadd(d_w*d_y, sumi) per block, hsum, *0.125), so results are BIT-IDENTICAL
 * to calling vec_dot_iq2_xxs_q8_k per column: the integer part is exact
 * (maddubs cannot saturate: grid <= 63, |q8| <= 127) and folding the madd
 * results into one accumulator only reorders exact int32 additions.
 *
 * ystride is the byte stride between activation columns (nb*sizeof(block_q8_K)).
 * ================================================================ */
#if defined(__AVX2__)
#define IQ2_MADD2(s_, d1_, sc1_, d2_, sc2_) \
    (s_) = _mm256_add_epi32((s_), _mm256_add_epi32(_mm256_madd_epi16((d1_), (sc1_)), \
                                                   _mm256_madd_epi16((d2_), (sc2_))));
#define IQ2_INIT(c) if ((c) < nc_) { accf[c] = _mm256_setzero_ps(); yp[c] = (const block_q8_K *)(yb + (size_t)(c) * ys); }
#define IQ2_ZERO(c) if ((c) < nc_) { s[c] = _mm256_setzero_si256(); q8p[c] = yp[c][i].qs; }
#define IQ2_ACC(c) if ((c) < nc_) {                                                          \
        const __m256i a_ = _mm256_loadu_si256((const __m256i *)q8p[c]); q8p[c] += 32;        \
        const __m256i qn_ = _mm256_sign_epi8(a_, sgn_);                                      \
        const __m256i d_ = _mm256_maddubs_epi16(v_, qn_);                                    \
        s[c] = _mm256_add_epi32(s[c], _mm256_madd_epi16(d_, mulv_)); }
#define IQ2_FIN(c) if ((c) < nc_) accf[c] = _mm256_fmadd_ps(_mm256_set1_ps(dw * yp[c][i].d),   \
                                          _mm256_cvtepi32_ps(s[c]), accf[c]);
#define IQ2_OUT(c) if ((c) < nc_) res[c] = 0.125f * iq3xxs_hsum(accf[c]);
#define IQ2_ALL(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)

/* One 32-weight group per iteration: 4 grid entries -> 32 grid bytes, 4 sign
 * codes -> 32 sign bytes, one packed scale (2*ls+1). Hoist v_/sgn_/mulv_ once,
 * then dot every column against them. */
#define IQ2_DOTN_DEF(NC)                                                                     \
static void iq2xxs_dotn_##NC(const block_iq2_xxs *x, const char *yb, size_t ys, int nb,       \
                             float *res) {                                                   \
    const int nc_ = NC; __m256 accf[8]; __m256i s[8]; const block_q8_K *yp[8]; const int8_t *q8p[8]; \
    IQ2_ALL(IQ2_INIT)                                                                        \
    for (int i = 0; i < nb; ++i) {                                                           \
        IQ2_ALL(IQ2_ZERO)                                                                    \
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {                                       \
            uint32_t aux32[2];                                                               \
            memcpy(aux32, x[i].qs + 4 * ib32, sizeof aux32);                                 \
            const unsigned char *a8_ = (const unsigned char *)aux32;                         \
            const __m256i v_ = iq_grid4x8(iq2xxs_grid, a8_[0], a8_[1], a8_[2], a8_[3]);      \
            const __m256i sgn_ = iq_sign32((aux32[1] >> 0) & 127u, (aux32[1] >> 7) & 127u,   \
                                           (aux32[1] >> 14) & 127u, (aux32[1] >> 21) & 127u); \
            const __m256i mulv_ = _mm256_set1_epi16((short)(2 * (int)(aux32[1] >> 28) + 1)); \
            IQ2_ALL(IQ2_ACC)                                                                 \
        }                                                                                    \
        { const float dw = fp16_to_fp32_lookup(x[i].d);                                      \
          (void)dw; IQ2_ALL(IQ2_FIN) }                                                       \
    }                                                                                        \
    IQ2_ALL(IQ2_OUT)                                                                         \
}
IQ2_DOTN_DEF(1)
IQ2_DOTN_DEF(2)
IQ2_DOTN_DEF(3)
IQ2_DOTN_DEF(4)
IQ2_DOTN_DEF(5)
IQ2_DOTN_DEF(6)
IQ2_DOTN_DEF(7)
IQ2_DOTN_DEF(8)
#undef IQ2_DOTN_DEF
#undef IQ2_ALL
#undef IQ2_OUT
#undef IQ2_FIN
#undef IQ2_ACC
#undef IQ2_ZERO
#undef IQ2_INIT
#undef IQ2_MADD2
#endif /* __AVX2__ */


/* ---- AVX-512 VNNI flavour of the IQ2_XXS multi-column kernel --------------------------
 *
 * Same decode-once structure as iq2xxs_dotn_* (256-bit), but a 64-weight tile is ONE zmm
 * of grid bytes plus a 64-byte ksign mask, and per column the MAC part is: mask-negate
 * the activations where the weight sign is negative, dpbusd (u8 grid x s8 act -> 16 int32,
 * each a 4-product partial), and dpwssd with the per-32-group scale (2*ls+1) folded in
 * (lanes 0-7 = group A, 8-15 = group B). That is 3 ALU uops per 64 MACs per column against
 * 2 x (sign_epi8 + maddubs + madd_epi16 + add) = 8 for the 256-bit kernel.
 *
 * Integer-exact: each dpbusd partial is <= 4*63*127 = 32004, which fits the int16 view
 * dpwssd reads, and integer addition is associative, so folding the two zmm halves to the
 * 8-lane layout the 256-bit kernel accumulates in leaves every output bit unchanged.
 *
 * Layout for the 64-weight chunk starting at 32-group pair (g, g+1): qs is uint16_t[32],
 * so byte offset of group g = 8*g. Group g contributes 4 grid indices at bytes [8g..8g+3]
 * and a uint32 (signs in bits 0/7/14/21, scale in bits 28..31) at bytes [8g+4..8g+7]. */
#if defined(__AVX2__) && defined(__AVX512F__) && defined(__AVX512BW__) && defined(__AVX512VNNI__)
static inline __m512i iq2_zjoin256(__m256i lo, __m256i hi) {
    return _mm512_inserti64x4(_mm512_castsi256_si512(lo), hi, 1);
}
#define IQ2Z_INIT(c) if ((c) < nc_) { accf[c] = _mm256_setzero_ps(); yp[c] = (const block_q8_K *)(yb + (size_t)(c) * ys); }
#define IQ2Z_ZERO(c) if ((c) < nc_) { s[c] = _mm512_setzero_si512(); q8p[c] = yp[c][i].qs; }
#define IQ2Z_ACC(c) if ((c) < nc_) {                                                          \
        const __m512i a_ = _mm512_loadu_si512((const void *)q8p[c]); q8p[c] += 64;            \
        const __m512i as_ = _mm512_mask_sub_epi8(a_, kmask, zero, a_);                        \
        const __m512i t_ = _mm512_dpbusd_epi32(zero, G, as_);                                 \
        s[c] = _mm512_dpwssd_epi32(s[c], t_, scv); }
#define IQ2Z_FIN(c) if ((c) < nc_) {                                                          \
        const __m256i s8_ = _mm256_add_epi32(_mm512_castsi512_si256(s[c]),                    \
                                             _mm512_extracti64x4_epi64(s[c], 1));             \
        accf[c] = _mm256_fmadd_ps(_mm256_set1_ps(dw * yp[c][i].d), _mm256_cvtepi32_ps(s8_), accf[c]); }
#define IQ2Z_OUT(c) if ((c) < nc_) res[c] = 0.125f * iq3xxs_hsum(accf[c]);
#define IQ2Z_ALL(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#define IQ2Z_DOTN_DEF(NC)                                                                    \
static void iq2xxs_dotz_##NC(const block_iq2_xxs *x, const char *yb, size_t ys, int nb,       \
                             float *res) {                                                   \
    const int nc_ = NC; __m256 accf[8]; __m512i s[8];                                        \
    const block_q8_K *yp[8]; const int8_t *q8p[8];                                           \
    const __m512i zero = _mm512_setzero_si512();                                             \
    IQ2Z_ALL(IQ2Z_INIT)                                                                      \
    for (int i = 0; i < nb; ++i) {                                                           \
        const float dw = fp16_to_fp32_lookup(x[i].d);                                        \
        const uint8_t *qs = (const uint8_t *)x[i].qs;                                        \
        IQ2Z_ALL(IQ2Z_ZERO)                                                                  \
        for (int g = 0; g < QK_K / 32; g += 2) {                                             \
            const uint8_t *b0 = qs + 8 * g, *b1 = qs + 8 * (g + 1);                          \
            uint32_t a1_0, a1_1; memcpy(&a1_0, b0 + 4, 4); memcpy(&a1_1, b1 + 4, 4);         \
            const __m512i G = iq2_zjoin256(                                                  \
                    iq_grid4x8(iq2xxs_grid, b0[0], b0[1], b0[2], b0[3]),                     \
                    iq_grid4x8(iq2xxs_grid, b1[0], b1[1], b1[2], b1[3]));                    \
            const __m512i sgn = iq2_zjoin256(                                               \
                    iq_sign32((a1_0 >>  0) & 127u, (a1_0 >>  7) & 127u,                      \
                              (a1_0 >> 14) & 127u, (a1_0 >> 21) & 127u),                     \
                    iq_sign32((a1_1 >>  0) & 127u, (a1_1 >>  7) & 127u,                      \
                              (a1_1 >> 14) & 127u, (a1_1 >> 21) & 127u));                    \
            const __mmask64 kmask = _mm512_movepi8_mask(sgn);                                \
            const __m512i scv = _mm512_mask_blend_epi32((__mmask16)0xFF00,                   \
                    _mm512_set1_epi32(2 * (int)(a1_0 >> 28) + 1),                            \
                    _mm512_set1_epi32(2 * (int)(a1_1 >> 28) + 1));                           \
            IQ2Z_ALL(IQ2Z_ACC)                                                               \
        }                                                                                    \
        IQ2Z_ALL(IQ2Z_FIN)                                                                   \
    }                                                                                        \
    IQ2Z_ALL(IQ2Z_OUT)                                                                       \
}
IQ2Z_DOTN_DEF(1)
IQ2Z_DOTN_DEF(2)
IQ2Z_DOTN_DEF(3)
IQ2Z_DOTN_DEF(4)
IQ2Z_DOTN_DEF(5)
IQ2Z_DOTN_DEF(6)
IQ2Z_DOTN_DEF(7)
IQ2Z_DOTN_DEF(8)
#undef IQ2Z_DOTN_DEF
#undef IQ2Z_ALL
#undef IQ2Z_OUT
#undef IQ2Z_FIN
#undef IQ2Z_ACC
#undef IQ2Z_ZERO
#undef IQ2Z_INIT
#define IQ2_HAVE_Z 1
#endif /* AVX2 + AVX512F/BW/VNNI */

void vec_dot_iq2_xxs_q8_k_cols(const void *vx, const void *vy, size_t ystride, int nc, int n,
                               float *res)
{
#if defined(__AVX2__)
    if (n % QK_K == 0) {
        iq3xxs_sign_init();
        const block_iq2_xxs *x = (const block_iq2_xxs *)vx;
        const char *y = (const char *)vy;
        const int nb = n / QK_K;
#if defined(IQ2_HAVE_Z)
        static int use_z = -1;                 /* PICOLM_IQ2_Z=0: 256-bit kernels, for A/B timing */
        if (use_z < 0) { const char *e = getenv("PICOLM_IQ2_Z"); use_z = !(e && atoi(e) == 0); }
        if (use_z) {
            int c = 0;
            while (c < nc) {
                const int g = (nc - c >= 8) ? 8 : (nc - c);
                const char *yc = y + (size_t)c * ystride; float *rc = res + c;
                switch (g) {
                case 8: iq2xxs_dotz_8(x, yc, ystride, nb, rc); break;
                case 7: iq2xxs_dotz_7(x, yc, ystride, nb, rc); break;
                case 6: iq2xxs_dotz_6(x, yc, ystride, nb, rc); break;
                case 5: iq2xxs_dotz_5(x, yc, ystride, nb, rc); break;
                case 4: iq2xxs_dotz_4(x, yc, ystride, nb, rc); break;
                case 3: iq2xxs_dotz_3(x, yc, ystride, nb, rc); break;
                case 2: iq2xxs_dotz_2(x, yc, ystride, nb, rc); break;
                default: iq2xxs_dotz_1(x, yc, ystride, nb, rc); break;
                }
                c += g;
            }
            return;
        }
#endif
        int c = 0;
        while (c < nc) {
            const int g = (nc - c >= 8) ? 8 : (nc - c);
            const char *yc = y + (size_t)c * ystride; float *rc = res + c;
            switch (g) {
            case 8: iq2xxs_dotn_8(x, yc, ystride, nb, rc); break;
            case 7: iq2xxs_dotn_7(x, yc, ystride, nb, rc); break;
            case 6: iq2xxs_dotn_6(x, yc, ystride, nb, rc); break;
            case 5: iq2xxs_dotn_5(x, yc, ystride, nb, rc); break;
            case 4: iq2xxs_dotn_4(x, yc, ystride, nb, rc); break;
            case 3: iq2xxs_dotn_3(x, yc, ystride, nb, rc); break;
            case 2: iq2xxs_dotn_2(x, yc, ystride, nb, rc); break;
            default: iq2xxs_dotn_1(x, yc, ystride, nb, rc); break;
            }
            c += g;
        }
        return;
    }
#endif
    for (int c = 0; c < nc; ++c)
        res[c] = vec_dot_iq2_xxs_q8_k(vx, (const char *)vy + (size_t)c * ystride, n);
}

float vec_dot_iq2_xs_q8_k(const void *vx, const void *vy, int n) {
#if defined(__AVX2__)
    if (n % QK_K == 0) return vec_dot_iq2_xs_q8_k_avx2(vx, vy, n);
#endif
    return vec_dot_iq2_xs_q8_k_scalar(vx, vy, n);
}
/* ------------------------------------------------------------------------
 * IQ1_S / IQ1_M x Q8_K, AVX2.
 *
 * Ported from llama.cpp ggml_vec_dot_iq1_s_q8_K / _iq1_m_q8_K (x86 quants.c),
 * minus their BMI2 pdep shortcuts (PicoLM does not require BMI2; the plain
 * index arithmetic is identical and only costs four register shifts).
 *
 * The trick that makes IQ1 fast is that the grid holds one sign bit per value
 * plus a per-32 delta, so the dot splits into two integer accumulators:
 *
 *   sum_i (g_i + delta_s) * q_i
 *     = sum_i g_i*q_i                scalar (2*ls+1)          -> sumi1
 *     + sum_s delta_s * (2*ls+1) * bsums[s]                    -> sumi2
 *
 * IQ1_M has a different delta per 8 values, so its second term is a signed
 * abs-sum: maddubs(1, sign_epi8(q8, +-1 byte mask)) picks up the sign while
 * keeping the values positive for maddubs. The +-1 mask is built with
 * _mm256_or_si256(mone8, _mm256_cvtepi8_epi64(...)), which relies on
 * cvtepi8_epi64 SIGN-extending (0x80 -> 0xffff..80, 0x01 -> 0x00..01).
 *
 * Accuracy note: the first term is exact integer arithmetic, then scaled by
 * d/2 (the (2*ls+1) multiplier is twice the reference's (0.5+ls)), so the
 * rounding is one float multiply per 256 values -- sharper than the scalar
 * dequant-then-dot path this replaces.
 * ------------------------------------------------------------------------ */
#if defined(__AVX2__)
static float vec_dot_iq1_s_q8_k_avx2(const void *vx, const void *vy, int n) {
    const block_iq1_s *x = (const block_iq1_s *)vx;
    const block_q8_K  *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;

    __m256 accf = _mm256_setzero_ps();
    __m256 acc1 = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const int8_t   *q8 = y[i].qs;
        const uint8_t  *qs = x[i].qs;
        const uint16_t *qh = x[i].qh;

        __m256i sumi  = _mm256_setzero_si256();
        /* The delta term is a plain scalar: 8 terms per 256 values, and each
         * one needs its own sign and 3-bit scale, so the vector form (madd
         * with a packed int16 pair) saved nothing and broke the arithmetic.
         * It must be signed: bsums*ls fits int16, but the sign/scale products
         * for 8 sub-blocks do not always fit int32-as-int16 lanes. */
        int sumi1 = 0;
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const __m256i q1b_1 = iq_grid4x8_from8(picolm_iq1s_grid,
                    qs[0] | ((unsigned)((qh[ib+0] << 8) & 0x700)),
                    qs[1] | ((unsigned)((qh[ib+0] << 5) & 0x700)),
                    qs[2] | ((unsigned)((qh[ib+0] << 2) & 0x700)),
                    qs[3] | ((unsigned)((qh[ib+0] >> 1) & 0x700)));
            const __m256i q1b_2 = iq_grid4x8_from8(picolm_iq1s_grid,
                    qs[4] | ((unsigned)((qh[ib+1] << 8) & 0x700)),
                    qs[5] | ((unsigned)((qh[ib+1] << 5) & 0x700)),
                    qs[6] | ((unsigned)((qh[ib+1] << 2) & 0x700)),
                    qs[7] | ((unsigned)((qh[ib+1] >> 1) & 0x700)));
            qs += 8;

            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;

            const __m256i dot1 = iq_mac32_i8(q1b_1, q8b_1);
            const __m256i dot2 = iq_mac32_i8(q1b_2, q8b_2);
            const int16_t ls1 = (int16_t)(2*((qh[ib+0] >> 12) & 7) + 1);
            const int16_t ls2 = (int16_t)(2*((qh[ib+1] >> 12) & 7) + 1);
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(ls1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(ls2));
            sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p1, p2));

            /* delta_s term: (bsums of the 2 x 16 values) * sign * ls */
            sumi1 += (y[i].bsums[2*ib+0] + y[i].bsums[2*ib+1]) *
                     ((qh[ib+0] & 0x8000) ? -1 : 1) * (int)ls1
                   + (y[i].bsums[2*ib+2] + y[i].bsums[2*ib+3]) *
                     ((qh[ib+1] & 0x8000) ? -1 : 1) * (int)ls2;
        }

        /* The dequantizer's per-sub-block multiplier is ls = 2*qh3+1, and
         * w = d * ls * (g + delta). Both accumulators below are therefore in
         * units of (ls * value) and take the plain d -- there is no d/2 here
         * (verified against dequantize_row_iq1_s: scale d, not d/2). */
        const float d = y[i].d * fp16_to_fp32_lookup(x[i].d);
        accf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi), accf);
        /* sumi1 is a SCALAR; it is added once (lane 0) rather than broadcast,
         * which would count it 8 times. */
        acc1 = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_setr_ps((float)sumi1,0,0,0,0,0,0,0), acc1);
    }
    return iq3xxs_hsum(accf) + PICOLM_IQ1S_DELTA * iq3xxs_hsum(acc1);
}

static float vec_dot_iq1_m_q8_k_avx2(const void *vx, const void *vy, int n) {
    const block_iq1_m *x = (const block_iq1_m *)vx;
    const block_q8_K  *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;

    const __m256i mask  = _mm256_set1_epi16(0x7);
    const __m256i mone  = _mm256_set1_epi16(1);
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    /* VPSHUFB cannot cross 128-bit lanes, so the odd nibble shifts go to the
     * upper half of each lane pair. */
    const __m256i scales_shift = _mm256_set_epi64x(9, 3, 6, 0);

    __m256 accf1 = _mm256_setzero_ps();
    __m256 accf2 = _mm256_setzero_ps();

    for (int i = 0; i < nb; ++i) {
        const int8_t   *q8 = y[i].qs;
        const uint8_t  *qs = x[i].qs;
        const uint8_t  *qh = x[i].qh;
        const uint16_t *sc = (const uint16_t *)x[i].scales;

        /* 12-bit fp16 d reassembled from the four scale words */
        const uint16_t d_raw = (uint16_t)((sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                                          ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000));

        /* 8 three-bit scales -> (2*ls+1), broadcast so each is repeated 8x */
        __m256i scales = _mm256_set1_epi64x(*(const uint64_t *)sc);
        scales = _mm256_srlv_epi64(scales, scales_shift);
        scales = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales, mask), 1), mone);
        __m256i idx1 = _mm256_set1_epi16(0x0100);
        __m256i idx2 = _mm256_add_epi8(idx1, _mm256_set1_epi8(8));

        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const __m256i q1b_1 = iq_grid4x8_from8(picolm_iq1s_grid,
                    qs[0] | ((unsigned)(uint16_t)(qh[0] << 8) & 0x700),
                    qs[1] | ((unsigned)(uint16_t)(qh[0] << 4) & 0x700),
                    qs[2] | ((unsigned)(uint16_t)(qh[1] << 8) & 0x700),
                    qs[3] | ((unsigned)(uint16_t)(qh[1] << 4) & 0x700));
            const __m256i q1b_2 = iq_grid4x8_from8(picolm_iq1s_grid,
                    qs[4] | ((unsigned)(uint16_t)(qh[2] << 8) & 0x700),
                    qs[5] | ((unsigned)(uint16_t)(qh[2] << 4) & 0x700),
                    qs[6] | ((unsigned)(uint16_t)(qh[3] << 8) & 0x700),
                    qs[7] | ((unsigned)(uint16_t)(qh[3] << 4) & 0x700));

            const __m256i d1 = _mm256_set_epi64x(
                    qh[1] & 0x80 ? -1LL : 0x0101010101010101LL,
                    qh[1] & 0x08 ? -1LL : 0x0101010101010101LL,
                    qh[0] & 0x80 ? -1LL : 0x0101010101010101LL,
                    qh[0] & 0x08 ? -1LL : 0x0101010101010101LL);
            const __m256i d2 = _mm256_set_epi64x(
                    qh[3] & 0x80 ? -1LL : 0x0101010101010101LL,
                    qh[3] & 0x08 ? -1LL : 0x0101010101010101LL,
                    qh[2] & 0x80 ? -1LL : 0x0101010101010101LL,
                    qh[2] & 0x08 ? -1LL : 0x0101010101010101LL);

            const __m256i q8b_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8b_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;

            const __m256i dot1 = iq_mac32_i8(q1b_1, q8b_1);
            const __m256i dot2 = iq_mac32_i8(q1b_2, q8b_2);
            /* signed abs-sum of q8 for the per-8 delta term */
            const __m256i dot3 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_1, d1));
            const __m256i dot4 = _mm256_maddubs_epi16(mone8, _mm256_sign_epi8(q8b_2, d2));

            const __m256i sc1 = _mm256_shuffle_epi8(scales, idx1);
            const __m256i sc2 = _mm256_shuffle_epi8(scales, idx2);
            idx1 = _mm256_add_epi8(idx1, mtwo8);
            idx2 = _mm256_add_epi8(idx2, mtwo8);

            sumi1 = _mm256_add_epi32(sumi1, _mm256_add_epi32(
                    _mm256_madd_epi16(dot1, sc1), _mm256_madd_epi16(dot2, sc2)));
            sumi2 = _mm256_add_epi32(sumi2, _mm256_add_epi32(
                    _mm256_madd_epi16(dot3, sc1), _mm256_madd_epi16(dot4, sc2)));

            qs += 8; qh += 4;
        }

        const float d = y[i].d * fp16_to_fp32_lookup(d_raw);
        accf1 = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi1), accf1);
        accf2 = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(sumi2), accf2);
    }
    return iq3xxs_hsum(accf1) + PICOLM_IQ1S_DELTA * iq3xxs_hsum(accf2);
}
#endif /* __AVX2__ */

float vec_dot_iq1_s_q8_k(const void *vx, const void *vy, int n) {
#if defined(__AVX2__)
    if (n % QK_K == 0) return vec_dot_iq1_s_q8_k_avx2(vx, vy, n);
#endif
    return vec_dot_iq1_s_q8_k_scalar(vx, vy, n);
}
/* IQ3_S stays on the scalar path. Its grid is uint32 (4 values) with one
 * 8-bit sign byte spanning TWO indices and a qh/signs/scale cursor that
 * advances at three different rates; three attempts at the vectorised form
 * failed check_iq_gemv, so it is not shipped half-verified. The 2-bit types
 * (IQ2_XXS / IQ2_XS / IQ2_S) and IQ1_S are done -- see below. */
/* AVX2 port of ik_llama.cpp's ggml_vec_dot_iq3_s_q8_K (verified against
 * vec_dot_iq3_s_q8_k_scalar by check_iq_gemv). Same method as IQ3_XXS:
 * iq3s_grid lookup with qh-shifted high bits, sign bytes applied to the Q8_K
 * activations via shuffle+cmpeq (no ksigns table), maddubs int8 dot with
 * per-sub-block scales (2*ls+1). */
#if defined(__AVX2__)
static float vec_dot_iq3_s_q8_k_avx2(const void *vx, const void *vy, int n) {
    const block_iq3_s *x = (const block_iq3_s *)vx;
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;

    static const uint8_t k_mask1[32] = {
        0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00, 0x00,
        0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01, 0x01,
        0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02, 0x02,
        0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03, 0x03
    };
    static const uint8_t k_mask2[32] = {
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
        0x01, 0x02, 0x04, 0x08, 0x10, 0x20, 0x40, 0x80,
    };

    const __m256i mask1 = _mm256_loadu_si256((const __m256i *)k_mask1);
    const __m256i mask2 = _mm256_loadu_si256((const __m256i *)k_mask2);

    const __m256i idx_shift = _mm256_set_epi32(1, 2, 3, 4, 5, 6, 7, 8);
    const __m256i idx_mask  = _mm256_set1_epi32(256);

    typedef union {
        __m256i  vec[2];
        uint32_t index[16];
    } index_t;

    index_t idx;

    __m256 accumf = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const float d = fp16_to_fp32_lookup(x[i].d) * y[i].d;
        const uint8_t *restrict qs = x[i].qs;
        const uint8_t *restrict qh = x[i].qh;
        const uint16_t *restrict signs = (const uint16_t *)x[i].signs;
        const int8_t *restrict q8 = y[i].qs;
        __m256i sumi1 = _mm256_setzero_si256();
        __m256i sumi2 = _mm256_setzero_si256();
        for (int ib32 = 0; ib32 < QK_K / 32; ib32 += 2) {
            const __m256i q8_1 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i q8_2 = _mm256_loadu_si256((const __m256i *)q8); q8 += 32;
            const __m256i idx_l = _mm256_cvtepu8_epi16(_mm_loadu_si128((const __m128i *)qs)); qs += 16;
            idx.vec[0] = _mm256_set1_epi32(qh[ib32 + 0]);
            idx.vec[1] = _mm256_set1_epi32(qh[ib32 + 1]);
            idx.vec[0] = _mm256_and_si256(_mm256_sllv_epi32(idx.vec[0], idx_shift), idx_mask);
            idx.vec[1] = _mm256_and_si256(_mm256_sllv_epi32(idx.vec[1], idx_shift), idx_mask);
            idx.vec[0] = _mm256_or_si256(idx.vec[0], _mm256_cvtepi16_epi32(_mm256_castsi256_si128(idx_l)));
            idx.vec[1] = _mm256_or_si256(idx.vec[1], _mm256_cvtepi16_epi32(_mm256_extractf128_si256(idx_l, 1)));

            const __m256i q2_1 = _mm256_set_epi32(
                    iq3s_grid[idx.index[7]], iq3s_grid[idx.index[6]], iq3s_grid[idx.index[5]], iq3s_grid[idx.index[4]],
                    iq3s_grid[idx.index[3]], iq3s_grid[idx.index[2]], iq3s_grid[idx.index[1]], iq3s_grid[idx.index[0]]
            );
            const __m256i q2_2 = _mm256_set_epi32(
                    iq3s_grid[idx.index[15]], iq3s_grid[idx.index[14]], iq3s_grid[idx.index[13]], iq3s_grid[idx.index[12]],
                    iq3s_grid[idx.index[11]], iq3s_grid[idx.index[10]], iq3s_grid[idx.index[ 9]], iq3s_grid[idx.index[ 8]]
            );

            __m256i aux256 = _mm256_set1_epi32(signs[0] | (signs[1] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            const __m256i s2_1 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_1 = _mm256_sub_epi8(_mm256_xor_si256(s2_1, q8_1), s2_1);

            aux256 = _mm256_set1_epi32(signs[2] | (signs[3] << 16));
            aux256 = _mm256_and_si256(_mm256_shuffle_epi8(aux256, mask1), mask2);
            const __m256i s2_2 = _mm256_cmpeq_epi8(aux256, mask2);
            const __m256i q8s_2 = _mm256_sub_epi8(_mm256_xor_si256(s2_2, q8_2), s2_2);

            signs += 4;

            const __m256i dot1 = _mm256_maddubs_epi16(q2_1, q8s_1);
            const __m256i dot2 = _mm256_maddubs_epi16(q2_2, q8s_2);
            const uint16_t ls1 = x[i].scales[ib32 / 2] & 0xf;
            const uint16_t ls2 = x[i].scales[ib32 / 2] >> 4;
            const __m256i p1 = _mm256_madd_epi16(dot1, _mm256_set1_epi16(2 * ls1 + 1));
            const __m256i p2 = _mm256_madd_epi16(dot2, _mm256_set1_epi16(2 * ls2 + 1));
            sumi1 = _mm256_add_epi32(sumi1, p1);
            sumi2 = _mm256_add_epi32(sumi2, p2);
        }

        accumf = _mm256_fmadd_ps(_mm256_set1_ps(d), _mm256_cvtepi32_ps(_mm256_add_epi32(sumi1, sumi2)), accumf);
    }

    /* local horizontal sum: reuse iq3xxs_hsum (same AVX2 block region). */
    return iq3xxs_hsum(accumf);
}
#endif /* __AVX2__ */

float vec_dot_iq3_s_q8_k(const void *vx, const void *vy, int n) {
#if defined(__AVX2__)
    /* PICOLM_IQ3S_SCALAR=1: force the scalar path (A/B verification on real
     * weights; the synthetic check_iq_gemv data may not exercise every
     * index/sign corner the real tensor hits). */
    static int force_scalar = -1;
    if (force_scalar < 0) {
        const char *e = getenv("PICOLM_IQ3S_SCALAR");
        force_scalar = (e && *e && *e != '0');
    }
    if (!force_scalar && n % QK_K == 0) return vec_dot_iq3_s_q8_k_avx2(vx, vy, n);
#endif
    return vec_dot_iq3_s_q8_k_scalar(vx, vy, n);
}
float vec_dot_iq2_s_q8_k(const void *vx, const void *vy, int n) {
#if defined(__AVX2__)
    if (n % QK_K == 0) return vec_dot_iq2_s_q8_k_avx2(vx, vy, n);
#endif
    return vec_dot_iq2_s_q8_k_scalar(vx, vy, n);
}

/* ================================================================
 * vec_dot_iq2_s_q8_k_cols: decode-once multi-column dot for IQ2_S.
 *
 * Same motivation as vec_dot_iq2_xxs_q8_k_cols: the single-column
 * vec_dot_iq2_s_q8_k() redoes the grid gather and sign/scale setup for every
 * activation column, and IQ2_S has no table GEMM, so the MoE expert prefill ran
 * it ncols times per weight row. Here the per-32-group decode (grid v, sign
 * mask s, scale mul) is hoisted out of the column loop; per column only the
 * sign-negate + maddubs + int16 madd remain. Bit-identical to looping
 * vec_dot_iq2_s_q8_k over the columns (integer MACs, associative adds).
 * ystride is the byte stride between activation columns.
 * ================================================================ */
#if defined(__AVX2__)
#define IQ2S_MADD2(s_, d1_, sc1_, d2_, sc2_) \
    (s_) = _mm256_add_epi32((s_), _mm256_add_epi32(_mm256_madd_epi16((d1_), (sc1_)), \
                                                   _mm256_madd_epi16((d2_), (sc2_))));
#define IQ2S_INIT(c) if ((c) < nc_) { accf[c] = _mm256_setzero_ps(); yp[c] = (const block_q8_K *)(yb + (size_t)(c) * ys); }
#define IQ2S_ZERO(c) if ((c) < nc_) { s[c] = _mm256_setzero_si256(); q8p[c] = yp[c][i].qs; }
#define IQ2S_ACC(c) if ((c) < nc_) {                                                         \
        const __m256i a_ = _mm256_loadu_si256((const __m256i *)q8p[c]); q8p[c] += 32;        \
        const __m256i qn_ = _mm256_sign_epi8(a_, sgn_);                                      \
        const __m256i d_ = _mm256_maddubs_epi16(v_, qn_);                                    \
        s[c] = _mm256_add_epi32(s[c], _mm256_madd_epi16(d_, mulv_)); }
#define IQ2S_FIN(c) if ((c) < nc_) accf[c] = _mm256_fmadd_ps(_mm256_set1_ps(dw * yp[c][i].d), \
                                          _mm256_cvtepi32_ps(s[c]), accf[c]);
#define IQ2S_OUT(c) if ((c) < nc_) res[c] = 0.125f * iq3xxs_hsum(accf[c]);
#define IQ2S_ALL(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#define IQ2S_DOTN_DEF(NC)                                                                    \
static void iq2s_dotn_##NC(const block_iq2_s *x, const char *yb, size_t ys, int nb,          \
                           float *res) {                                                     \
    const int nc_ = NC; __m256 accf[8]; __m256i s[8]; const block_q8_K *yp[8]; const int8_t *q8p[8]; \
    IQ2S_ALL(IQ2S_INIT)                                                                      \
    for (int i = 0; i < nb; ++i) {                                                           \
        IQ2S_ALL(IQ2S_ZERO)                                                                  \
        const uint8_t *qs_ = x[i].qs, *qh_ = x[i].qh, *sgn = x[i].qs + QK_K / 8;             \
        const __m128i scales_ = iq2_unpack_scales16(x[i].scales);                            \
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {                                       \
            const unsigned hi_ = qh_[ib32];                                                  \
            const __m256i v_ = iq_grid4x8(iq2s_grid,                                         \
                    qs_[0] | ((hi_ << 8) & 0x300), qs_[1] | ((hi_ << 6) & 0x300),            \
                    qs_[2] | ((hi_ << 4) & 0x300), qs_[3] | ((hi_ << 2) & 0x300));           \
            const __m256i sgn_ = _mm256_set_epi64x((long long)iq_signbyte_to_mask(sgn[3]),   \
                    (long long)iq_signbyte_to_mask(sgn[2]),                                  \
                    (long long)iq_signbyte_to_mask(sgn[1]),                                  \
                    (long long)iq_signbyte_to_mask(sgn[0]));                                 \
            const __m256i mulv_ = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales_,             \
                    _mm_loadu_si128((const __m128i *)(iq2_scale_shuf + 16 * ib32))));        \
            IQ2S_ALL(IQ2S_ACC)                                                               \
            qs_ += 4; sgn += 4;                                                              \
        }                                                                                    \
        { const float dw = fp16_to_fp32_lookup(x[i].d); (void)dw; IQ2S_ALL(IQ2S_FIN) }        \
    }                                                                                        \
    IQ2S_ALL(IQ2S_OUT)                                                                       \
}
IQ2S_DOTN_DEF(1)
IQ2S_DOTN_DEF(2)
IQ2S_DOTN_DEF(3)
IQ2S_DOTN_DEF(4)
IQ2S_DOTN_DEF(5)
IQ2S_DOTN_DEF(6)
IQ2S_DOTN_DEF(7)
IQ2S_DOTN_DEF(8)
#undef IQ2S_DOTN_DEF
#undef IQ2S_ALL
#undef IQ2S_OUT
#undef IQ2S_FIN
#undef IQ2S_ACC
#undef IQ2S_ZERO
#undef IQ2S_INIT
#undef IQ2S_MADD2
#endif /* __AVX2__ */

/* ================================================================
 * vec_dot_iq2_xs_q8_k_cols: decode-once multi-column dot for IQ2_XS.
 *
 * IQ2_XS had no multi-column kernel at all, so it had no fn_gemm either and
 * every IQ2_XS expert in a MoE prefill fell all the way back to the
 * row-parallel GEMV (threaded_worker) -- one full weight decode per (row,
 * token). On DeepSeek-V4.1 the routed experts are a MIX of IQ1_S, IQ2_XXS,
 * IQ2_XS and IQ2_S, so 14 of the 120 expert tensors were running that path and
 * it was the single largest remaining prefill cost.
 *
 * Same structure as vec_dot_iq2_s_q8_k_cols: the per-32-group grid gather and
 * the (2*scale+1) setup are hoisted out of the column loop, leaving per column
 * only sign-negate + maddubs + int16 madd. Bit-identical to looping
 * vec_dot_iq2_xs_q8_k over the columns (integer MACs, associative adds).
 *
 * IQ2_XS differs from IQ2_S in its sign encoding: there is no per-byte sign
 * table, the 7 high bits of each uint16 give a sign index into the shared
 * iq3xxs_sign_tab, which iq_sign32() expands to 32 +-1 bytes.
 * ================================================================ */
#if defined(__AVX2__)
#define IQ2XS_INIT(c) if ((c) < nc_) { accf[c] = _mm256_setzero_ps(); yp[c] = (const block_q8_K *)(yb + (size_t)(c) * ys); }
#define IQ2XS_ZERO(c) if ((c) < nc_) { s[c] = _mm256_setzero_si256(); q8p[c] = yp[c][i].qs; }
#define IQ2XS_ACC(c) if ((c) < nc_) {                                                       \
        const __m256i q_ = _mm256_sign_epi8(_mm256_loadu_si256((const __m256i *)q8p[c]), sgn_); \
        q8p[c] += 32;                                                                       \
        s[c] = _mm256_add_epi32(s[c], _mm256_madd_epi16(_mm256_maddubs_epi16(v_, q_), mulv_)); }
#define IQ2XS_FIN(c) if ((c) < nc_) accf[c] = _mm256_fmadd_ps(_mm256_set1_ps(d_ * yp[c][i].d), \
                                          _mm256_cvtepi32_ps(s[c]), accf[c]);
#define IQ2XS_OUT(c) if ((c) < nc_) res[c] = 0.125f * iq3xxs_hsum(accf[c]);
#define IQ2XS_ALL(M) M(0) M(1) M(2) M(3) M(4) M(5) M(6) M(7)
#define IQ2XS_DOTN_DEF(NC)                                                                  \
static void iq2xs_dotn_##NC(const block_iq2_xs *x, const char *yb, size_t ys, int nb,       \
                            float *res) {                                                   \
    const int nc_ = NC;                                                                     \
    __m256 accf[8]; __m256i s[8];                                                           \
    const block_q8_K *yp[8]; const int8_t *q8p[8];                                          \
    IQ2XS_ALL(IQ2XS_INIT)                                                                   \
    for (int i = 0; i < nb; ++i) {                                                          \
        IQ2XS_ALL(IQ2XS_ZERO)                                                               \
        const float d_ = fp16_to_fp32_lookup(x[i].d);                                       \
        const __m128i scales_ = iq2_unpack_scales16(x[i].scales);                           \
        for (int ib32 = 0; ib32 < QK_K / 32; ++ib32) {                                      \
            const uint16_t *w2_ = x[i].qs + 4 * ib32;                                       \
            const __m256i v_ = iq_grid4x8(iq2xs_grid, w2_[0] & 511, w2_[1] & 511,            \
                                          w2_[2] & 511, w2_[3] & 511);                      \
            const __m256i sgn_ = iq_sign32(w2_[0] >> 9, w2_[1] >> 9, w2_[2] >> 9,            \
                                           w2_[3] >> 9);                                    \
            const __m256i mulv_ = _mm256_cvtepi8_epi16(_mm_shuffle_epi8(scales_,            \
                    _mm_loadu_si128((const __m128i *)(iq2_scale_shuf + 16 * ib32))));       \
            IQ2XS_ALL(IQ2XS_ACC)                                                            \
        }                                                                                   \
        IQ2XS_ALL(IQ2XS_FIN)                                                                \
    }                                                                                       \
    IQ2XS_ALL(IQ2XS_OUT)                                                                    \
}
IQ2XS_DOTN_DEF(1)
IQ2XS_DOTN_DEF(2)
IQ2XS_DOTN_DEF(3)
IQ2XS_DOTN_DEF(4)
IQ2XS_DOTN_DEF(5)
IQ2XS_DOTN_DEF(6)
IQ2XS_DOTN_DEF(7)
IQ2XS_DOTN_DEF(8)
#undef IQ2XS_DOTN_DEF
#undef IQ2XS_ALL
#undef IQ2XS_OUT
#undef IQ2XS_FIN
#undef IQ2XS_ACC
#undef IQ2XS_ZERO
#undef IQ2XS_INIT
#endif /* __AVX2__ */

void vec_dot_iq2_xs_q8_k_cols(const void *vx, const void *vy, size_t ystride, int nc, int n,
                              float *res)
{
#if defined(__AVX2__)
    if (n % QK_K == 0) {
        iq3xxs_sign_init();
        const block_iq2_xs *x = (const block_iq2_xs *)vx;
        const char *y = (const char *)vy;
        const int nb = n / QK_K;
        int c = 0;
        while (c < nc) {
            const int g = (nc - c >= 8) ? 8 : (nc - c);
            const char *yc = y + (size_t)c * ystride;
            float *rc = res + c;
            switch (g) {
            case 8: iq2xs_dotn_8(x, yc, ystride, nb, rc); break;
            case 7: iq2xs_dotn_7(x, yc, ystride, nb, rc); break;
            case 6: iq2xs_dotn_6(x, yc, ystride, nb, rc); break;
            case 5: iq2xs_dotn_5(x, yc, ystride, nb, rc); break;
            case 4: iq2xs_dotn_4(x, yc, ystride, nb, rc); break;
            case 3: iq2xs_dotn_3(x, yc, ystride, nb, rc); break;
            case 2: iq2xs_dotn_2(x, yc, ystride, nb, rc); break;
            default: iq2xs_dotn_1(x, yc, ystride, nb, rc); break;
            }
            c += g;
        }
        return;
    }
#endif
    for (int c = 0; c < nc; ++c)
        res[c] = vec_dot_iq2_xs_q8_k(vx, (const char *)vy + (size_t)c * ystride, n);
}

void vec_dot_iq2_s_q8_k_cols(const void *vx, const void *vy, size_t ystride, int nc, int n,
                             float *res)
{
#if defined(__AVX2__)
    if (n % QK_K == 0) {
        iq2s_sign_init();
        const block_iq2_s *x = (const block_iq2_s *)vx;
        const char *y = (const char *)vy;
        const int nb = n / QK_K;
        int c = 0;
        while (c < nc) {
            const int g = (nc - c >= 8) ? 8 : (nc - c);
            const char *yc = y + (size_t)c * ystride; float *rc = res + c;
            switch (g) {
            case 8: iq2s_dotn_8(x, yc, ystride, nb, rc); break;
            case 7: iq2s_dotn_7(x, yc, ystride, nb, rc); break;
            case 6: iq2s_dotn_6(x, yc, ystride, nb, rc); break;
            case 5: iq2s_dotn_5(x, yc, ystride, nb, rc); break;
            case 4: iq2s_dotn_4(x, yc, ystride, nb, rc); break;
            case 3: iq2s_dotn_3(x, yc, ystride, nb, rc); break;
            case 2: iq2s_dotn_2(x, yc, ystride, nb, rc); break;
            default: iq2s_dotn_1(x, yc, ystride, nb, rc); break;
            }
            c += g;
        }
        return;
    }
#endif
    for (int c = 0; c < nc; ++c)
        res[c] = vec_dot_iq2_s_q8_k(vx, (const char *)vy + (size_t)c * ystride, n);
}

float vec_dot_iq1_m_q8_k(const void *vx, const void *vy, int n) {
#if defined(__AVX2__)
    if (n % QK_K == 0) return vec_dot_iq1_m_q8_k_avx2(vx, vy, n);
#endif
    return vec_dot_iq1_m_q8_k_scalar(vx, vy, n);
}

/* ================================================================
 * vec_dot_iq1_s_q8_k_cols / vec_dot_iq1_m_q8_k_cols: decode-once multi-column
 * dot, for MoE expert prefill.
 *
 * Same motivation as vec_dot_iq2_xxs_q8_k_cols above: without a table GEMM the
 * single-column dot runs once per token and re-does the grid gather and (for
 * IQ1_M) the scale unpack + delta-mask build every time. Here those are hoisted
 * out of the column loop, so an expert's weights are decoded once per token
 * block rather than once per token.
 *
 * Bit-identical to looping the single-column kernel over the columns: the
 * integer MACs are exact and each column keeps its own float accumulator.
 * ================================================================ */
#if defined(__AVX2__)
#define IQ1_COLS 4   /* columns per pass: 4 accf + 4 acc1 + temps fits in 16 xmm */

#define IQ1_S_COL_INIT(c) do { accf[c] = _mm256_setzero_ps(); acc1[c] = _mm256_setzero_ps(); \
                               yp[c] = (const block_q8_K *)(yb + (size_t)(c) * ys); } while (0)
#define IQ1_S_COL_ZERO(c) do { s1[c] = _mm256_setzero_si256(); q8p[c] = yp[c][i].qs; } while (0)
#define IQ1_S_COL_ACC(c) do {                                                                \
        const __m256i a1_ = _mm256_loadu_si256((const __m256i *)q8p[c]);                     \
        const __m256i a2_ = _mm256_loadu_si256((const __m256i *)(q8p[c] + 32));              \
        q8p[c] += 64;                                                                        \
        s1[c] = _mm256_add_epi32(s1[c], _mm256_add_epi32(                                    \
                _mm256_madd_epi16(iq_mac32(g1v_, a1_), mulv1_),                              \
                _mm256_madd_epi16(iq_mac32(g2v_, a2_), mulv2_)));                            \
        ss1[c] += (yp[c][i].bsums[2*ib+0] + yp[c][i].bsums[2*ib+1]) * ((qh_[ib+0] & 0x8000) ? -1 : 1) * (int)ls1_ \
                + (yp[c][i].bsums[2*ib+2] + yp[c][i].bsums[2*ib+3]) * ((qh_[ib+1] & 0x8000) ? -1 : 1) * (int)ls2_; \
    } while (0)
#define IQ1_S_COL_FIN(c) do {                                                                \
        const float dw_ = yp[c][i].d * fp16_to_fp32_lookup(x[i].d);                          \
        accf[c] = _mm256_fmadd_ps(_mm256_set1_ps(dw_), _mm256_cvtepi32_ps(s1[c]), accf[c]);  \
        acc1[c] = _mm256_fmadd_ps(_mm256_set1_ps(dw_),                                       \
                                  _mm256_setr_ps((float)ss1[c],0,0,0,0,0,0,0), acc1[c]);     \
    } while (0)
#define IQ1_S_COL_OUT(c) (res[c] = iq3xxs_hsum(accf[c]) + PICOLM_IQ1S_DELTA * iq3xxs_hsum(acc1[c]))

static void iq1s_cols_impl(const block_iq1_s *x, const char *yb, size_t ys, int nb,
                           int nc, float *res) {
    const int nc_ = nc < IQ1_COLS ? nc : IQ1_COLS;
    __m256 accf[IQ1_COLS], acc1[IQ1_COLS];
    __m256i s1[IQ1_COLS];
    int ss1[IQ1_COLS];
    const block_q8_K *yp[IQ1_COLS];
    const int8_t *q8p[IQ1_COLS];

    for (int c = 0; c < nc_; ++c) IQ1_S_COL_INIT(c);

    for (int i = 0; i < nb; ++i) {
        const uint8_t  *qs_ = x[i].qs;
        const uint16_t *qh_ = x[i].qh;
        for (int c = 0; c < nc_; ++c) { IQ1_S_COL_ZERO(c); ss1[c] = 0; }

        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const __m256i g1v_ = iq_grid4x8(picolm_iq1s_grid,
                    qs_[0] | ((unsigned)((qh_[ib+0] << 8) & 0x700)),
                    qs_[1] | ((unsigned)((qh_[ib+0] << 5) & 0x700)),
                    qs_[2] | ((unsigned)((qh_[ib+0] << 2) & 0x700)),
                    qs_[3] | ((unsigned)((qh_[ib+0] >> 1) & 0x700)));
            const __m256i g2v_ = iq_grid4x8(picolm_iq1s_grid,
                    qs_[4] | ((unsigned)((qh_[ib+1] << 8) & 0x700)),
                    qs_[5] | ((unsigned)((qh_[ib+1] << 5) & 0x700)),
                    qs_[6] | ((unsigned)((qh_[ib+1] << 2) & 0x700)),
                    qs_[7] | ((unsigned)((qh_[ib+1] >> 1) & 0x700)));
            const int16_t ls1_ = (int16_t)(2*((qh_[ib+0] >> 12) & 7) + 1);
            const int16_t ls2_ = (int16_t)(2*((qh_[ib+1] >> 12) & 7) + 1);
            const __m256i mulv1_ = _mm256_set1_epi16(ls1_);
            const __m256i mulv2_ = _mm256_set1_epi16(ls2_);
            for (int c = 0; c < nc_; ++c) IQ1_S_COL_ACC(c);
            qs_ += 8;
        }
        for (int c = 0; c < nc_; ++c) IQ1_S_COL_FIN(c);
    }
    for (int c = 0; c < nc_; ++c) IQ1_S_COL_OUT(c);
}

#define IQ1_M_COL_INIT(c) do { accf1[c] = _mm256_setzero_ps(); accf2[c] = _mm256_setzero_ps(); \
                               yp[c] = (const block_q8_K *)(yb + (size_t)(c) * ys); } while (0)
#define IQ1_M_COL_ZERO(c) do { s1[c] = _mm256_setzero_si256(); s2[c] = _mm256_setzero_si256(); \
                               q8p[c] = yp[c][i].qs; } while (0)
#define IQ1_M_COL_ACC(c) do {                                                                \
        const __m256i a1_ = _mm256_loadu_si256((const __m256i *)q8p[c]);                     \
        const __m256i a2_ = _mm256_loadu_si256((const __m256i *)(q8p[c] + 32));              \
        q8p[c] += 64;                                                                        \
        s1[c] = _mm256_add_epi32(s1[c], _mm256_add_epi32(                                    \
                _mm256_madd_epi16(iq_mac32(g1v_, a1_), scv1_),                               \
                _mm256_madd_epi16(iq_mac32(g2v_, a2_), scv2_)));                             \
        s2[c] = _mm256_add_epi32(s2[c], _mm256_add_epi32(                                    \
                _mm256_madd_epi16(_mm256_maddubs_epi16(mone8, _mm256_sign_epi8(a1_, dm1_)), scv1_), \
                _mm256_madd_epi16(_mm256_maddubs_epi16(mone8, _mm256_sign_epi8(a2_, dm2_)), scv2_))); \
    } while (0)
#define IQ1_M_COL_FIN(c) do {                                                                \
        const float dw_ = yp[c][i].d * dbase_;                                               \
        accf1[c] = _mm256_fmadd_ps(_mm256_set1_ps(dw_), _mm256_cvtepi32_ps(s1[c]), accf1[c]); \
        accf2[c] = _mm256_fmadd_ps(_mm256_set1_ps(dw_), _mm256_cvtepi32_ps(s2[c]), accf2[c]); \
    } while (0)
#define IQ1_M_COL_OUT(c) (res[c] = iq3xxs_hsum(accf1[c]) + PICOLM_IQ1S_DELTA * iq3xxs_hsum(accf2[c]))

static void iq1m_cols_impl(const block_iq1_m *x, const char *yb, size_t ys, int nb,
                           int nc, float *res) {
    const int nc_ = nc < IQ1_COLS ? nc : IQ1_COLS;
    __m256 accf1[IQ1_COLS], accf2[IQ1_COLS];
    __m256i s1[IQ1_COLS], s2[IQ1_COLS];
    const block_q8_K *yp[IQ1_COLS];
    const int8_t *q8p[IQ1_COLS];
    const __m256i mone8 = _mm256_set1_epi8(1);
    const __m256i mtwo8 = _mm256_set1_epi8(2);
    const __m256i mask  = _mm256_set1_epi16(0x7);
    const __m256i mone  = _mm256_set1_epi16(1);
    const __m256i sshift = _mm256_set_epi64x(9, 3, 6, 0);

    for (int c = 0; c < nc_; ++c) IQ1_M_COL_INIT(c);

    for (int i = 0; i < nb; ++i) {
        const uint8_t  *qs_ = x[i].qs;
        const uint8_t  *qh_ = x[i].qh;
        const uint16_t *sc_ = (const uint16_t *)x[i].scales;
        const uint16_t d_raw_ = (uint16_t)((sc_[0] >> 12) | ((sc_[1] >> 8) & 0x00f0) |
                                           ((sc_[2] >> 4) & 0x0f00) | (sc_[3] & 0xf000));
        const float dbase_ = fp16_to_fp32_lookup(d_raw_);

        __m256i scales_ = _mm256_set1_epi64x(*(const uint64_t *)sc_);
        scales_ = _mm256_srlv_epi64(scales_, sshift);
        scales_ = _mm256_add_epi16(_mm256_slli_epi16(_mm256_and_si256(scales_, mask), 1), mone);
        __m256i idx1_ = _mm256_set1_epi16(0x0100);
        __m256i idx2_ = _mm256_add_epi8(idx1_, _mm256_set1_epi8(8));

        for (int c = 0; c < nc_; ++c) IQ1_M_COL_ZERO(c);

        for (int ib = 0; ib < QK_K/32; ib += 2) {
            const __m256i g1v_ = iq_grid4x8(picolm_iq1s_grid,
                    qs_[0] | ((unsigned)((qh_[0] << 8) & 0x700)),
                    qs_[1] | ((unsigned)((qh_[0] << 4) & 0x700)),
                    qs_[2] | ((unsigned)((qh_[1] << 8) & 0x700)),
                    qs_[3] | ((unsigned)((qh_[1] << 4) & 0x700)));
            const __m256i g2v_ = iq_grid4x8(picolm_iq1s_grid,
                    qs_[4] | ((unsigned)((qh_[2] << 8) & 0x700)),
                    qs_[5] | ((unsigned)((qh_[2] << 4) & 0x700)),
                    qs_[6] | ((unsigned)((qh_[3] << 8) & 0x700)),
                    qs_[7] | ((unsigned)((qh_[3] << 4) & 0x700)));
            const __m256i dm1_ = _mm256_set_epi64x(
                    qh_[1] & 0x80 ? -1LL : 0x0101010101010101LL,
                    qh_[1] & 0x08 ? -1LL : 0x0101010101010101LL,
                    qh_[0] & 0x80 ? -1LL : 0x0101010101010101LL,
                    qh_[0] & 0x08 ? -1LL : 0x0101010101010101LL);
            const __m256i dm2_ = _mm256_set_epi64x(
                    qh_[3] & 0x80 ? -1LL : 0x0101010101010101LL,
                    qh_[3] & 0x08 ? -1LL : 0x0101010101010101LL,
                    qh_[2] & 0x80 ? -1LL : 0x0101010101010101LL,
                    qh_[2] & 0x08 ? -1LL : 0x0101010101010101LL);
            const __m256i scv1_ = _mm256_shuffle_epi8(scales_, idx1_);
            const __m256i scv2_ = _mm256_shuffle_epi8(scales_, idx2_);
            idx1_ = _mm256_add_epi8(idx1_, mtwo8);
            idx2_ = _mm256_add_epi8(idx2_, mtwo8);

            for (int c = 0; c < nc_; ++c) IQ1_M_COL_ACC(c);
            qs_ += 8; qh_ += 4;
        }
        for (int c = 0; c < nc_; ++c) IQ1_M_COL_FIN(c);
    }
    for (int c = 0; c < nc_; ++c) IQ1_M_COL_OUT(c);
}

#undef IQ1_S_COL_INIT
#undef IQ1_S_COL_ZERO
#undef IQ1_S_COL_ACC
#undef IQ1_S_COL_FIN
#undef IQ1_S_COL_OUT
#undef IQ1_M_COL_INIT
#undef IQ1_M_COL_ZERO
#undef IQ1_M_COL_ACC
#undef IQ1_M_COL_FIN
#undef IQ1_M_COL_OUT
#undef IQ1_COLS
#endif /* __AVX2__ */

/* Multi-column IQ1 dot: scalar fallback on non-AVX2, AVX2 fast path inside. */
#ifndef IQ1_COLS
#define IQ1_COLS 4
#endif
void vec_dot_iq1_s_q8_k_cols(const void *vx, const void *vy, size_t ystride, int nc, int n,
                             float *res) {
#if defined(__AVX2__)
    if (n % QK_K == 0) {
        const block_iq1_s *x = (const block_iq1_s *)vx;
        const char *y = (const char *)vy;
        const int nb = n / QK_K;
        int c = 0;
        while (c < nc) {
            const int g = (nc - c >= IQ1_COLS) ? IQ1_COLS : (nc - c);
            iq1s_cols_impl(x, y + (size_t)c * ystride, ystride, nb, g, res + c);
            c += g;
        }
        return;
    }
#endif
    for (int c = 0; c < nc; ++c)
        res[c] = vec_dot_iq1_s_q8_k(vx, (const char *)vy + (size_t)c * ystride, n);
}

void vec_dot_iq1_m_q8_k_cols(const void *vx, const void *vy, size_t ystride, int nc, int n,
                             float *res) {
#if defined(__AVX2__)
    if (n % QK_K == 0) {
        const block_iq1_m *x = (const block_iq1_m *)vx;
        const char *y = (const char *)vy;
        const int nb = n / QK_K;
        int c = 0;
        while (c < nc) {
            const int g = (nc - c >= IQ1_COLS) ? IQ1_COLS : (nc - c);
            iq1m_cols_impl(x, y + (size_t)c * ystride, ystride, nb, g, res + c);
            c += g;
        }
        return;
    }
#endif
    for (int c = 0; c < nc; ++c)
        res[c] = vec_dot_iq1_m_q8_k(vx, (const char *)vy + (size_t)c * ystride, n);
}

/* ================================================================
 * Correct-by-construction 4-row R4 dot: dequantize each row with the
 * verified *_r4_single() routine, then dot against the Q8_K activations,
 * folding each block's delta. Used on ARM because the hand-written
 * vec_dot_*_r4_q8_k_neon() kernels in sgemm_iq{3,4}_k.c / sgemm_q4_k_r4.c
 * do NOT agree with their own dequantizers (checked against
 * dequant+F32, which is validated on Q4_K where vec_dot is bit-exact).
 * Slower than a fused kernel, but correct; replacing it with a fixed
 * fused kernel is a separate, measurable change.
 * ================================================================ */
void vec_dot_r4_q8_k_dequant_ref(const void *vx, const void *vy, int n,
                                 float *out, int nrows,
                                 void (*deq_single)(const void *, float *, int, int),
                                 size_t block_bytes) {
    const block_q8_K *y = (const block_q8_K *)vy;
    const int nb = n / QK_K;
    float wbuf[QK_K];
    for (int r = 0; r < nrows && r < 4; ++r) {
        float acc = 0.0f;
        const char *wp = (const char *)vx;
        for (int i = 0; i < nb; ++i) {
            deq_single(wp, wbuf, QK_K, r);
            float s = 0.0f;
            for (int j = 0; j < QK_K; ++j) s += wbuf[j] * (float)y[i].qs[j];
            acc += s * y[i].d;
            wp += block_bytes;
        }
        out[r] = acc;
    }
}

/* ================================================================================
 * PowerPC paired-singles intrinsics (Broadway/WiiLinux)
 * ================================================================================
 * Requires:
 *   - PowerPC 750-class CPU with paired-singles support
 *   - GQR7 set to s8 type: mtspr 919, 0x00060006
 *   - HID2[LSQE] enabled by kernel (supervisor bit for non-float psq_l)
 *
 * Faithfully adapted from iiama2.c (MIT license). Guard: #ifdef PICOLM_PS
 *
 * Notes:
 *   - Each paired register holds 2 floats; C type is 'double' to match the
 *     register width (8 bytes), but we use the "=&f" constraint.
 *   - Static zero array is used to zero accumulators (not ps_sub, which
 *     would produce NaN if the register held NaN).
 *   - psq_st W=0 stores 2 floats (8 bytes); W=1 stores 1 float (4 bytes).
 *   - block_q8_0 has qs at offset 2 (uint16_t d + int8_t qs[32]), 34-byte
 *     stride. The qs pointer is only 2-byte aligned, which is fine for
 *     psq_l's 2-byte int8 loads.
 * ================================================================================ */

#ifdef PICOLM_PS

/* NOTE: GQR_S8 and ps_zero are defined near the top of this file (see the FP16
 * lookup table section); vec_dot_q8_0_f32 and friends use them long before this
 * block, so they must not be re-defined here. */

void ps_init_gqr(void) {
    __asm__ volatile("mtspr 919, %0" : : "r"(GQR_S8) : "memory");
}

/* ps_q8_row_dot: dot product of two int8 vectors of length n (multiple of 4).
 *
 * Both x and w are int8, loaded via GQR7=s8. Used by vec_dot_q8_0_q8_0
 * and vec_dot_q8_0_q8_0_deltas where both parameters are Q8_0 blocks.
 *
 * Processes 4 elements per iteration: 2 psq_l (int8->float via GQR7=s8) +
 * 2 ps_madd (2 FMA each). Accumulates in a single paired register, then
 * reduces to scalar. */
PICOLM_PS_NOINLINE void ps_q8_row_dot(const int8_t *x, const int8_t *w, int n, float *out) {
    // shared zero from ps_zero
    double acc, xf, wf;

    __asm__ volatile(
        "psq_l %[acc], 0, %[ps_zero], 0, 0\n\t"
        "mtctr %[nq]\n"
        "1:\n\t"
        "psq_l %[xf], 0, %[x], 0, 7\n\t"    /* x[0..1] as floats */
        "psq_l %[wf], 0, %[w], 0, 7\n\t"     /* w[0..1] as floats */
        "ps_madd %[acc], %[wf], %[xf], %[acc]\n\t"
        "psq_l %[xf], 2, %[x], 0, 7\n\t"    /* x[2..3] */
        "psq_l %[wf], 2, %[w], 0, 7\n\t"    /* w[2..3] */
        "ps_madd %[acc], %[wf], %[xf], %[acc]\n\t"
        "addi %[x], %[x], 4\n\t"
        "addi %[w], %[w], 4\n\t"
        "bdnz 1b\n\t"
        /* Reduce: swap lanes and add to get scalar sum in low lane */
        "ps_mr %[wf], %[acc]\n\t"
        "ps_swap %[wf], %[wf]\n\t"
        "ps_add %[acc], %[acc], %[wf]\n\t"
        "psq_st %[acc], 0, %[out], 1, 0\n\t"  /* W=1: store 1 float */
        : [acc] "=&f"(acc), [xf] "=&f"(xf), [wf] "=&f"(wf), [x] "+b"(x), [w] "+b"(w)
        : [ps_zero] "b"(ps_zero), [nq] "r"(n / 4), [out] "b"(out)
        : "ctr", "memory");
}

/* ps_q8_row_dot2: dot product of 2 weight rows (w0, w1) against the same
 * activation x, both of length n (multiple of 4).
 *
 * Faithful adaptation of iiama2.c's q8_group2. Processes 4 elements per
 * iteration for each row: 2 psq_l for x (loaded once, used for both rows),
 * 2 psq_l for w0, 2 psq_l for w1, 4 ps_madd total.
 *
 * out[0] = dot(x, w0), out[1] = dot(x, w1) */
PICOLM_PS_NOINLINE void ps_q8_row_dot2(const float *x, const int8_t *w0, const int8_t *w1, int n, float *out) {
    // shared zero from ps_zero
    double a01, a23, b01, b23, xf01, xf23, wf01, wf23, vf01, vf23;

    __asm__ volatile(
        "psq_l %[a01], 0, %[ps_zero], 0, 0\n\t"
        "ps_mr %[a23], %[a01]\n\t"
        "ps_mr %[b01], %[a01]\n\t"
        "ps_mr %[b23], %[a01]\n\t"
        "mtctr %[nq]\n"
        "1:\n\t"
        "psq_l %[xf01], 0, %[x], 0, 0\n\t"    /* x[0..1], x[2..3] as floats */
        "psq_l %[xf23], 8, %[x], 0, 0\n\t"
        "psq_l %[wf01], 0, %[w0], 0, 7\n\t"    /* w0[0..1] as floats */
        "psq_l %[wf23], 2, %[w0], 0, 7\n\t"    /* w0[2..3] as floats */
        "psq_l %[vf01], 0, %[w1], 0, 7\n\t"    /* w1[0..1] as floats */
        "psq_l %[vf23], 2, %[w1], 0, 7\n\t"    /* w1[2..3] as floats */
        "addi %[x], %[x], 16\n\t"
        "addi %[w0], %[w0], 4\n\t"
        "addi %[w1], %[w1], 4\n\t"
        "ps_madd %[a01], %[wf01], %[xf01], %[a01]\n\t"
        "ps_madd %[a23], %[wf23], %[xf23], %[a23]\n\t"
        "ps_madd %[b01], %[vf01], %[xf01], %[b01]\n\t"
        "ps_madd %[b23], %[vf23], %[xf23], %[b23]\n\t"
        "bdnz 1b\n\t"
        /* Reduce: horizontal sum each accumulator, then add pairs for complete dot.
         * Matches original grouping: ((a0+a1)+(a2+a3)) for row 0. */
        "ps_mr %[xf01], %[a01]\n\t"
        "ps_swap %[xf01], %[xf01]\n\t"
        "ps_add %[a01], %[a01], %[xf01]\n\t"  /* a01: both lanes = a0+a1 */
        "ps_mr %[xf01], %[a23]\n\t"
        "ps_swap %[xf01], %[xf01]\n\t"
        "ps_add %[a23], %[a23], %[xf01]\n\t"  /* a23: both lanes = a2+a3 */
        "ps_add %[a01], %[a01], %[a23]\n\t"   /* a01: both lanes = (a0+a1)+(a2+a3) */
        "ps_mr %[xf01], %[b01]\n\t"
        "ps_swap %[xf01], %[xf01]\n\t"
        "ps_add %[b01], %[b01], %[xf01]\n\t"  /* b01: both lanes = b0+b1 */
        "ps_mr %[xf01], %[b23]\n\t"
        "ps_swap %[xf01], %[xf01]\n\t"
        "ps_add %[b23], %[b23], %[xf01]\n\t"  /* b23: both lanes = b2+b3 */
        "ps_add %[b01], %[b01], %[b23]\n\t"   /* b01: both lanes = (b0+b1)+(b2+b3) */
        "psq_st %[a01], 0, %[out], 1, 0\n\t"  /* out[0] = dot(x, w0) */
        "psq_st %[b01], 4, %[out], 1, 0\n\t"  /* out[1] = dot(x, w1) */
        : [a01] "=&f"(a01), [a23] "=&f"(a23), [b01] "=&f"(b01), [b23] "=&f"(b23),
          [xf01] "=&f"(xf01), [xf23] "=&f"(xf23), [wf01] "=&f"(wf01), [wf23] "=&f"(wf23),
          [vf01] "=&f"(vf01), [vf23] "=&f"(vf23),
          [x] "+b"(x), [w0] "+b"(w0), [w1] "+b"(w1)
        : [ps_zero] "b"(ps_zero), [nq] "r"(n / 4), [out] "b"(out)
        : "ctr", "memory");
}

/* ps_qk4_s8: four attention q.k scores at once from int8 key cache.
 *
 * q:      float32 query (head_size elements, 8-byte aligned)
 * k:      int8 key cache, 4 positions, each kv_dim elements apart
 * kv_dim: stride between positions in the key cache
 * pairs:  head_size / 2 (number of paired iterations)
 * out:    4 float scores (out[0]=q.k0, out[1]=q.k1, out[2]=q.k2, out[3]=q.k3)
 *
 * Each iteration processes 2 elements of q against 2 elements of each of
 * the 4 key positions. ps_merge00/11 interleaves key values from different
 * positions so ps_madds can accumulate all 4 scores simultaneously.
 *
 * NOTE: This is dead code for the current Q8_0 KV cache layout (34-byte
 * blocks with fp16 scales), but preserved for future flat int8 KV cache. */
PICOLM_PS_NOINLINE void ps_qk4_s8(const float *q, const int8_t *k, int kv_dim, int pairs, float *out) {
    // shared zero from ps_zero
    double s01, s23, qq, k0, k1, k2, k3, m0, m1, m2, m3;
    int o1 = kv_dim, o2 = 2 * kv_dim, o3 = 3 * kv_dim;

    __asm__ volatile(
        "psq_l %[s01], 0, %[ps_zero], 0, 0\n\t"
        "ps_mr %[s23], %[s01]\n\t"
        "mtctr %[pairs]\n"
        "1:\n\t"
        "psq_l %[qq], 0, %[q], 0, 0\n\t"
        "psq_l %[k0], 0, %[k], 0, 7\n\t"
        "psq_lx %[k1], %[k], %[o1], 0, 7\n\t"
        "psq_lx %[k2], %[k], %[o2], 0, 7\n\t"
        "psq_lx %[k3], %[k], %[o3], 0, 7\n\t"
        "addi %[q], %[q], 8\n\t"
        "addi %[k], %[k], 2\n\t"
        "ps_merge00 %[m0], %[k0], %[k1]\n\t"
        "ps_merge00 %[m2], %[k2], %[k3]\n\t"
        "ps_merge11 %[m1], %[k0], %[k1]\n\t"
        "ps_merge11 %[m3], %[k2], %[k3]\n\t"
        "ps_madds0 %[s01], %[m0], %[qq], %[s01]\n\t"
        "ps_madds0 %[s23], %[m2], %[qq], %[s23]\n\t"
        "ps_madds1 %[s01], %[m1], %[qq], %[s01]\n\t"
        "ps_madds1 %[s23], %[m3], %[qq], %[s23]\n\t"
        "bdnz 1b\n\t"
        "psq_st %[s01], 0, %[out], 0, 0\n\t"
        "psq_st %[s23], 8, %[out], 0, 0\n\t"
        : [s01] "=&f"(s01), [s23] "=&f"(s23), [qq] "=&f"(qq),
          [k0] "=&f"(k0), [k1] "=&f"(k1), [k2] "=&f"(k2), [k3] "=&f"(k3),
          [m0] "=&f"(m0), [m1] "=&f"(m1), [m2] "=&f"(m2), [m3] "=&f"(m3),
          [q] "+b"(q), [k] "+b"(k)
        : [ps_zero] "b"(ps_zero), [pairs] "r"(pairs),
          [o1] "r"(o1), [o2] "r"(o2), [o3] "r"(o3),
          [out] "b"(out)
        : "ctr", "memory");
}

/* ps_axpy_s8: xb[i] += a * v[i] for i = 0..8*octets-1.
 *
 * v is int8, a is float scale. Processes 8 elements per iteration:
 * 4 paired loads of xb (float), 4 paired loads of v (int8->float via GQR7),
 * 4 ps_madds0, 4 paired stores. */
PICOLM_PS_NOINLINE void ps_axpy_s8(float *xb, const int8_t *v, float a, int octets) {
    double x0, x1, x2, x3, v0, v1, v2, v3;

    __asm__ volatile(
        "mtctr %[octets]\n"
        "1:\n\t"
        "psq_l %[x0], 0, %[xb], 0, 0\n\t"
        "psq_l %[x1], 8, %[xb], 0, 0\n\t"
        "psq_l %[x2], 16, %[xb], 0, 0\n\t"
        "psq_l %[x3], 24, %[xb], 0, 0\n\t"
        "psq_l %[v0], 0, %[v], 0, 7\n\t"
        "psq_l %[v1], 2, %[v], 0, 7\n\t"
        "psq_l %[v2], 4, %[v], 0, 7\n\t"
        "psq_l %[v3], 6, %[v], 0, 7\n\t"
        "ps_madds0 %[x0], %[v0], %[a], %[x0]\n\t"
        "ps_madds0 %[x1], %[v1], %[a], %[x1]\n\t"
        "ps_madds0 %[x2], %[v2], %[a], %[x2]\n\t"
        "ps_madds0 %[x3], %[v3], %[a], %[x3]\n\t"
        "psq_st %[x0], 0, %[xb], 0, 0\n\t"
        "psq_st %[x1], 8, %[xb], 0, 0\n\t"
        "psq_st %[x2], 16, %[xb], 0, 0\n\t"
        "psq_st %[x3], 24, %[xb], 0, 0\n\t"
        "addi %[xb], %[xb], 32\n\t"
        "addi %[v], %[v], 8\n\t"
        "bdnz 1b\n\t"
        : [x0] "=&f"(x0), [x1] "=&f"(x1), [x2] "=&f"(x2), [x3] "=&f"(x3),
          [v0] "=&f"(v0), [v1] "=&f"(v1), [v2] "=&f"(v2), [v3] "=&f"(v3),
          [xb] "+b"(xb), [v] "+b"(v)
        : [a] "f"(a), [octets] "r"(octets)
        : "ctr", "memory");
}

#endif /* PICOLM_PS */
