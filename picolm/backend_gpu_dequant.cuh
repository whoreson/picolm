#ifndef BACKEND_GPU_DEQUANT_CUH
#define BACKEND_GPU_DEQUANT_CUH

#include "backend_gpu_common.cuh"

/* IQ6_K non-linear LUT: the same 64 bytes as iq6nl_lut in quant.c.
 * Defined here as `static` so every TU that includes this header gets its own
 * copy -- no cross-TU device-symbol linkage, which nvcc and hipcc handle
 * differently (and which the rest of this tree avoids entirely). */
__device__ static const uint8_t iq6nl_lut_dev[64] = {
     1,   7,  13,  19,  24,  30,  35,  40,  44,  49,  54,  58,  62,  66,  70,  74,
    77,  81,  84,  88,  91,  94,  97, 100, 103, 106, 109, 112, 115, 117, 120, 123,
   126, 128, 131, 134, 137, 140, 142, 145, 148, 151, 155, 158, 161, 164, 168, 172,
   175, 179, 183, 187, 191, 196, 200, 205, 210, 215, 220, 226, 231, 237, 243, 249,
};

/* iq4k_values (quant.c): IQ4_K's two 16-entry tables, table 1 selected by the
 * sub-block's `extra` bit. Verbatim from ggml-common.h GGML_TABLE_BEGIN. */
__device__ static const int8_t iq4k_values_dev[32] = {
   -127, -104,  -83,  -65,  -49,  -35,  -22,  -10,    1,   13,   25,   38,   53,   69,   89,  113,
   -123, -100,  -79,  -61,  -45,  -31,  -18,   -6,    5,   17,   29,   42,   57,   73,   93,  117,
};

/* kvalues_iq4nl (quant.c): IQ4_NL / IQ4_XS 16-entry non-linear table. */
__device__ static const int8_t kvalues_iq4nl_dev[16] = {
   -127, -104,  -83,  -65,  -49,  -35,  -22,  -10,
     1,   13,   25,   38,   53,   69,   89,  113,
};

/* iq3nl_values (quant.c): IQ3_K's two 16-entry tables, table 1 selected by
 * the sub-block extra bit. */
__device__ static const int8_t iq3nl_values_dev[16] = {
    -63,  -40,  -23,  -10,    1,   13,   28,   47,
    -59,  -36,  -19,   -6,    5,   17,   32,   51,
};

/* iq2nl_values (quant.c): IQ2_K's 8-entry table (two 4-entry tables selected
 * by the sub-block extra bit: indices 0-3 vs 4-7). */
__device__ static const int8_t iq2nl_values_dev[8] = { -31, -13, 1, 17, -26, -8, 6, 22 };

/* iq3xxs_grid (quant.c): IQ3_XXS's 256 packed 4-value grids; entry g packs the
 * four int8 values selected by grid index g, byte j = value j. Verbatim from
 * ggml-common.h GGML_TABLE_BEGIN. */
__device__ static const uint32_t picolm_iq3xxs_grid_dev[256] = {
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

/* ksigns_iq2xs (quant.c): 7-bit sign-field index -> sign byte; bit j of the
 * byte negates value j of the grid half. Verbatim from ggml-common.h. */
__device__ static const uint8_t picolm_ksigns_iq2xs_dev[128] = {
    0, 129, 130, 3, 132, 5, 6, 135, 136, 9, 10, 139, 12, 141, 142, 15,
    144, 17, 18, 147, 20, 149, 150, 23, 24, 153, 154, 27, 156, 29, 30, 159,
    160, 33, 34, 163, 36, 165, 166, 39, 40, 169, 170, 43, 172, 45, 46, 175,
    48, 177, 178, 51, 180, 53, 54, 183, 184, 57, 58, 187, 60, 189, 190, 63,
    192, 65, 66, 195, 68, 197, 198, 71, 72, 201, 202, 75, 204, 77, 78, 207,
    80, 209, 210, 83, 212, 85, 86, 215, 216, 89, 90, 219, 92, 221, 222, 95,
    96, 225, 226, 99, 228, 101, 102, 231, 232, 105, 106, 235, 108, 237, 238, 111,
    240, 113, 114, 243, 116, 245, 246, 119, 120, 249, 250, 123, 252, 125, 126, 255,
};

__device__ static inline float dequant_q4_0(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    uint16_t d_raw = b[0] | ((uint16_t)b[1] << 8);
    float d = gpu_fp16_to_fp32(d_raw);
    const uint8_t *qs = b + 2;
    int v;
    if (i < 16) {
        v = qs[i] & 0xF;           /* low nibble: values 0-15 */
    } else {
        v = qs[i - 16] >> 4;       /* high nibble: values 16-31 */
    }
    return (float)(v - 8) * d;
}

/* block_q4_1: 20 bytes = 2B scale(FP16) + 2B min(FP16) + 16B qs (32 values)
 * Dequant: val = qs[j] * d + m  (unsigned nibble, no sign extension) */
__device__ static inline float dequant_q4_1(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    uint16_t d_raw = b[0] | ((uint16_t)b[1] << 8);
    uint16_t m_raw = b[2] | ((uint16_t)b[3] << 8);
    float d = gpu_fp16_to_fp32(d_raw);
    float m = gpu_fp16_to_fp32(m_raw);
    const uint8_t *qs = b + 4;
    int v;
    if (i < 16) {
        v = qs[i] & 0xF;           /* low nibble: values 0-15 */
    } else {
        v = qs[i - 16] >> 4;       /* high nibble: values 16-31 */
    }
    return (float)v * d + m;
}

/* block_q8_0: 34 bytes = 2B scale(FP16) + 32B qs (32 values)
 * dequant(i) = qs[i] * d */
__device__ static inline float dequant_q8_0(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    uint16_t d_raw = b[0] | ((uint16_t)b[1] << 8);
    float d = gpu_fp16_to_fp32(d_raw);
    return (float)((const int8_t *)(b + 2))[i] * d;
}

/* block_q1_0: 18 bytes = 2B scale(FP16) + 16B qs (128 sign bits)
 * dequant(i) = (bit[i] ? +d : -d) */
__device__ static inline float dequant_q1_0(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    uint16_t d_raw = b[0] | ((uint16_t)b[1] << 8);
    float d = gpu_fp16_to_fp32(d_raw);
    int bit = (b[2 + (i >> 3)] >> (i & 7)) & 1;
    return bit ? d : -d;
}

/* block_q2_0: 34 bytes = 2B scale(FP16) + 32B qs (128 values * 2 bits each)
 * dequant(i) = (qs[i] - 1) * d, where qs[i] in {0,1,2,3} -> {-d, 0, +d, +2d} */
__device__ static inline float dequant_q2_0(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    uint16_t d_raw = b[0] | ((uint16_t)b[1] << 8);
    float d = gpu_fp16_to_fp32(d_raw);
    int byte_idx = i >> 2;          /* 4 values per byte */
    int shift = (i & 3) << 1;       /* 2 bits per value */
    int v = (b[2 + byte_idx] >> shift) & 3;
    return (float)(v - 1) * d;
}

/* Q6_0: 32 values in 26 bytes.
 * Layout: d (fp16), qh[8] (2 high bits per value, packed 4/byte),
 *         qs[16] (4 low bits per value, 2 per byte).
 * 6-bit value = (low4 | (high2 << 4)) - 32, then scale by d.
 * qh[j%8] stores: nibble 0 = high bits for j=0..3, nibble 1 = high bits for j=4..7.
 * qs[j] stores: low nibble = value j, high nibble = value j+16. */
__device__ static inline float dequant_q6_0(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    uint16_t d_raw = b[0] | ((uint16_t)b[1] << 8);
    float d = gpu_fp16_to_fp32(d_raw);
    const uint8_t *qh = b + 2;
    const uint8_t *qs = b + 10;

    int half;   /* 0 = first half (j=0..15), 1 = second half (j=16..31) */
    int j;      /* 0..15 within half */
    if (i < 16) { half = 0; j = i; }
    else         { half = 1; j = i - 16; }

    /* Extract high 2 bits from qh */
    int qh_byte = j % 8;
    int qh_nibble = j / 8;  /* 0 or 1 */
    uint8_t h = qh[qh_byte] >> (4 * qh_nibble);

    /* Extract low 4 bits from qs */
    uint8_t v;
    if (half == 0) v = qs[j] & 0x0F;      /* low nibble */
    else           v = qs[j] >> 4;         /* high nibble */

    int q = (v | (h << 4)) - 32;
    return (float)q * d;
}

/* F16: raw array of uint16_t, each value is an individual FP16 element.
 * No block structure: dequant(i) = gpu_fp16_to_fp32(weights[i]) */
__device__ static inline float dequant_f16(const void *weights, int i) {
    const uint16_t *w = (const uint16_t *)weights;
    return gpu_fp16_to_fp32(w[i]);
}

__device__ static inline float dequant_bf16(const void *weights, int i) {
    const uint16_t *w = (const uint16_t *)weights;
    /* Zero-extend BF16 to F32: shift upper 16 bits, reinterpret as float.
     * __bfloat162float is BROKEN on CUDA 13.0 / sm_121 ARM64 (returns raw
     * uint16 value, e.g. 16256 instead of 1.0 for 0x3f80).
     * Use portable bit manipulation matching the CPU bf16_to_fp32(). */
    union { uint32_t u; float f; } o;
    o.u = ((uint32_t)w[i]) << 16;
    return o.f;
}

/* block_q4_K: 144 bytes for 256 values
 * Layout from quant.h:
 *   uint16_t d;          offset 0  super-block scale (FP16)
 *   uint16_t dmin;       offset 2  super-block min (FP16)
 *   uint8_t  scales[12]; offset 4  packed 6-bit scales+mins (8 pairs)
 *   uint8_t  qs[128];    offset 16 quantized values (256 nibbles)
 *
 * 256 values = 4 superblocks of 64 values each.
 * Each superblock has 2 sub-blocks of 32 values, each with its own scale+min.
 * dequant(i) = d * scale[j] + qs[i] - dmin * min[j]
 * where qs[i] is a raw nibble [0..15], NOT offset by -8.
 *
 * get_scale_min_k4(j, scales, &sc, &mn) extracts scale and min for sub-block j.
 * j=0..7 maps to 8 sub-blocks across 4 superblocks. */
__device__ static inline void gpu_get_scale_min_k4(int j, const uint8_t *scales, uint8_t *sc, uint8_t *mn) {
    if (j < 4) {
        *sc = scales[j] & 63;
        *mn = scales[j + 4] & 63;
    } else {
        *sc = (scales[j + 4] & 0xF) | ((scales[j - 4] >> 6) << 4);
        *mn = (scales[j + 4] >> 4) | ((scales[j] >> 6) << 4);
    }
}

/* Q2_K dequant: 256 values in 84 bytes.
 * Layout: scales[16] (4-bit sc+mn each), qs[64] (2-bit quants), d (fp16), dmin (fp16).
 * Structure: 2 chunks of 128 values each.
 * Each chunk: 4 groups of 16 values. Each group uses a bit-shift (0,2,4,6) over 32 qs bytes.
 *   Group 0: (qs[0..15] >> 0) & 3, scale[0]
 *   Group 1: (qs[16..31] >> 0) & 3, scale[1]
 *   Group 2: (qs[0..15] >> 2) & 3, scale[2]
 *   Group 3: (qs[16..31] >> 2) & 3, scale[3]
 *   Group 4: (qs[0..15] >> 4) & 3, scale[4]
 *   Group 5: (qs[16..31] >> 4) & 3, scale[5]
 *   Group 6: (qs[0..15] >> 6) & 3, scale[6]
 *   Group 7: (qs[16..31] >> 6) & 3, scale[7]
 * Then same pattern for second chunk (qs[32..63], scales[8..15]).
 * Each scale byte: low nibble = scale, high nibble = min.
 * Result = d * sc * q - dmin * mn. */
__device__ static inline float dequant_q2_K(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    const uint8_t *scales = b;
    const uint8_t *qs = b + 16;
    uint16_t d_raw = b[80] | ((uint16_t)b[81] << 8);
    uint16_t dm_raw = b[82] | ((uint16_t)b[83] << 8);
    float d = gpu_fp16_to_fp32(d_raw);
    float dmin = gpu_fp16_to_fp32(dm_raw);

    /* i in 0..255 */
    int chunk = i / 128;              /* 0 or 1 */
    int i_in_chunk = i % 128;         /* 0..127 */
    int group = i_in_chunk / 16;      /* 0..7 */
    int l = i_in_chunk % 16;          /* 0..15 */

    int shift = (group / 2) * 2;      /* 0,0,2,2,4,4,6,6 for group 0..7 */
    int half = group % 2;             /* 0 or 1: alternates per group (q[0..15] vs q[16..31]) */
    int scale_idx = chunk * 8 + group; /* 0..15 */

    uint8_t sc_byte = scales[scale_idx];
    uint8_t sc = sc_byte & 0xF;
    uint8_t mn = sc_byte >> 4;

    int qs_base = chunk * 32 + half * 16;
    int v = (qs[qs_base + l] >> shift) & 3;

    return d * (float)sc * (float)v - dmin * (float)mn;
}

/* Q3_K dequant: 256 values in 110 bytes.
 * Layout: hmask[32] (0..31) + qs[64] (32..95) + scales[12] (96..107) + d fp16 (108..109).
 * 16 sub-blocks of 16 values, each with a 6-bit signed scale (bias 32).
 * Value: 2-bit qs + 1-bit hmask -> signed [-4..3].
 * Ported index-for-index from the CPU reference dequantize_row_q3_K() in quant.c
 * (this GPU version was previously MISSING entirely -- see debug onboarding doc). */
__device__ static inline float dequant_q3_K(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    const uint8_t *hmask = b;            /* 32 bytes, offset 0 */
    const uint8_t *qs = b + 32;          /* 64 bytes, offset 32 */
    const uint8_t *scales_raw = b + 96;  /* 12 bytes, offset 96 */
    uint16_t d_raw = b[108] | ((uint16_t)b[109] << 8);
    float d = gpu_fp16_to_fp32(d_raw);

    /* Unpack 16 signed 6-bit scales from 12 bytes (same bit-interleaving as CPU) */
    uint32_t aux[4];
    memcpy(aux, scales_raw, 12);
    uint32_t tmp = aux[2];
    aux[2] = ((aux[0] >> 4) & 0x0F0F0F0F) | (((tmp >> 4) & 0x03030303) << 4);
    aux[3] = ((aux[1] >> 4) & 0x0F0F0F0F) | (((tmp >> 6) & 0x03030303) << 4);
    aux[0] = (aux[0] & 0x0F0F0F0F) | (((tmp >> 0) & 0x03030303) << 4);
    aux[1] = (aux[1] & 0x0F0F0F0F) | (((tmp >> 2) & 0x03030303) << 4);
    const int8_t *scales = (const int8_t *)aux;

    int chunk = i / 128;             /* 0 or 1 */
    int pos = i % 128;               /* 0..127 */
    int j = pos / 32;                /* 0..3 */
    int sub = (pos % 32) / 16;       /* 0 or 1 */
    int l = pos % 16;                /* 0..15 */

    int gj = chunk * 4 + j;              /* 0..7: selects hmask bit position */
    int scale_idx = chunk * 8 + j * 2 + sub; /* 0..15 */
    int shift = j * 2;                   /* 0,2,4,6 */
    uint8_t m = (uint8_t)(1u << gj);
    int hm_idx = sub * 16 + l;           /* 0..31 (shared across both chunks) */
    int qs_idx = chunk * 32 + sub * 16 + l; /* 0..63 */

    float dl = d * (float)(scales[scale_idx] - 32);
    int qval = (int)((int8_t)((qs[qs_idx] >> shift) & 3)) - ((hmask[hm_idx] & m) ? 0 : 4);
    return dl * (float)qval;
}

__device__ static inline float dequant_q4_K(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    uint16_t d_raw = b[0] | ((uint16_t)b[1] << 8);
    uint16_t dmin_raw = b[2] | ((uint16_t)b[3] << 8);
    float d = gpu_fp16_to_fp32(d_raw);
    float dmin = gpu_fp16_to_fp32(dmin_raw);
    const uint8_t *scales = b + 4;
    const uint8_t *qs = b + 16;

    int superblk = i / 64;
    int subblk = (i % 64) / 32;
    int offset_in_sub = i % 32;
    int scale_idx = superblk * 2 + subblk;

    uint8_t sc, mn;
    gpu_get_scale_min_k4(scale_idx, scales, &sc, &mn);

    int qs_byte_idx = superblk * 32 + offset_in_sub;
    int v = (qs_byte_idx < 128) ? (subblk == 0 ? (qs[qs_byte_idx] & 0xF) : (qs[qs_byte_idx] >> 4)) : 0;

    return d * (float)sc * (float)v - dmin * (float)mn;
}

/* Q6_K dequant: 256 values in 210 bytes.
 * Layout: ql[128] (4-bit low), qh[64] (2-bit high), scales[16] (int8), d (fp16).
 * Each element: 6-bit signed value (biased by 32: stored [0..63], actual [-32..31]).
 * 16 scales, one per 16-element sub-block.
 * Result = d * scale[scale_idx] * (quantized_value - 32). */
__device__ static inline float dequant_q6_K(const void *blk, int i) {
    const uint8_t *ql = (const uint8_t *)blk;
    const uint8_t *qh = ql + 128;
    const int8_t *scales = (const int8_t *)(qh + 64);
    uint16_t d_raw = ((const uint16_t *)(scales + 16))[0];
    float d = gpu_fp16_to_fp32(d_raw);

    /* Which 128-element half, and which element within it */
    int chunk = i / 128;            /* 0 or 1 */
    int l = i % 128;                /* 0..127 */

    const uint8_t *ql_c = ql + chunk * 64;
    const uint8_t *qh_c = qh + chunk * 32;

    /* Determine which of the 4 elements (q1/q2/q3/q4) this is */
    int sub_chunk = l / 32;         /* 0=q1, 1=q2, 2=q3, 3=q4 */
    int sub_l = l % 32;             /* 0..31 */
    int is = chunk * 8;             /* scale chunk base: 0 or 8 */
    int sc_idx = is + (sub_chunk * 2) + (sub_l / 16);  /* 0..15 */

    /* Extract 6-bit value: 4 bits from ql, 2 bits from qh */
    uint8_t ql_val, qh_val;
    if (sub_chunk == 0) {           /* q1: ql[sub_l]&0xF, qh[sub_l]>>0 */
        ql_val = ql_c[sub_l] & 0xF;
        qh_val = (qh_c[sub_l] >> 0) & 3;
    } else if (sub_chunk == 1) {    /* q2: ql[sub_l+32]&0xF, qh[sub_l]>>2 */
        ql_val = ql_c[sub_l + 32] & 0xF;
        qh_val = (qh_c[sub_l] >> 2) & 3;
    } else if (sub_chunk == 2) {    /* q3: ql[sub_l]>>4, qh[sub_l]>>4 */
        ql_val = ql_c[sub_l] >> 4;
        qh_val = (qh_c[sub_l] >> 4) & 3;
    } else {                        /* q4: ql[sub_l+32]>>4, qh[sub_l]>>6 */
        ql_val = ql_c[sub_l + 32] >> 4;
        qh_val = (qh_c[sub_l] >> 6) & 3;
    }

    int q = (ql_val | (qh_val << 4)) - 32;
    return d * (float)scales[sc_idx] * (float)q;
}

/* Q5_K dequant: 256 values in 176 bytes.
 * Layout: d (fp16), dm (fp16), scales[12] (packed 6-bit sc+mn via get_scale_min_k4),
 *         qh[32] (1 high bit per quant), qs[128] (4-bit low nibbles, 2 per byte).
 * 4 sub-blocks of 64, each with 2 scales+mins (for two groups of 32).
 * Result = d * sc * (qs_nibble + high_bit*16) - dm * mn. */
__device__ static inline float dequant_q5_K(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    uint16_t d_raw = b[0] | ((uint16_t)b[1] << 8);
    uint16_t dm_raw = b[2] | ((uint16_t)b[3] << 8);
    float d = gpu_fp16_to_fp32(d_raw);
    float dm = gpu_fp16_to_fp32(dm_raw);
    const uint8_t *scales = b + 4;   /* 12 bytes packed */
    const uint8_t *qh = b + 16;     /* 32 bytes, 1 high bit per quant */
    const uint8_t *qs = b + 48;     /* 128 bytes, 2 nibbles per byte */

    /* i in 0..255. 4 groups of 64, each group has 2 sub-groups of 32.
     * group = i / 64 (0..3), pos = i % 64 (0..63).
     * Within group: sub = pos / 32 (0 or 1), l = pos % 32 (0..31).
     * scale_idx = group * 2 + sub (0..7 out of 12 packed entries, but only 8 used for 4*2).
     */
    int group = i / 64;
    int sub = (i % 64) / 32;
    int l = i % 32;
    int scale_idx = group * 2 + sub;

    uint8_t sc, mn;
    gpu_get_scale_min_k4(scale_idx, scales, &sc, &mn);

    /* qs layout: for each group of 64, 32 bytes hold the low nibbles.
     * sub=0 reads qs[group*32 + l] & 0xF, sub=1 reads qs[group*32 + l] >> 4.
     * qh layout: 32 bytes, one bit per quant. The bit position cycles.
     * For group g, sub s, position l:
     *   The CPU code shifts u1/u2 by 2 bits per group iteration.
     *   u1 starts at 1, u2 starts at 2, each multiplied by 4 per 64-element chunk.
     *   For the first 32 (sub=0): qh_bit = (qh[l] & u1) != 0
     *   For the next 32 (sub=1): qh_bit = (qh[l] & u2) != 0
     *   u1 = 1 << (2*group), u2 = 2 << (2*group)
     */
    int nibble = sub == 0 ? (qs[group * 32 + l] & 0xF) : (qs[group * 32 + l] >> 4);
    int u = (sub == 0) ? (1 << (2 * group)) : (2 << (2 * group));
    int high_bit = (qh[l] & u) ? 16 : 0;

    return d * (float)sc * (float)(nibble + high_bit) - dm * (float)mn;
}

/* IQ6_K dequant: 256 values in 212 bytes. Non-linear: the 6-bit code indexes
 * a 64-entry table. Ported from dequantize_row_iq6_k() in quant.c.
 *
 * Layout: d(2) extra(2) scales[16] qs[128] qh[64]. Four 64-value sub-blocks;
 * within one, four groups of 16 each with their own signed scale and their own
 * LUT-select bit. i is the element index within the block (0..255). */
__device__ static inline float dequant_iq6_K(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    const float d = gpu_fp16_to_fp32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
    const uint16_t extra = (uint16_t)(b[2] | ((uint16_t)b[3] << 8));
    const int8_t  *sl = (const int8_t *)(b + 4);
    const uint8_t *qs = b + 20;
    const uint8_t *qh = b + 148;

    const int ib64 = i >> 6;             /* 64-value sub-block 0..3 */
    const int rem  = i & 63;             /* position inside it       */
    const int g    = rem >> 4;           /* 16-value group 0..3      */
    const int j    = rem & 15;           /* index inside the group   */
    const int shift = (ib64 & 1) * 4;
    const uint8_t *qs_c = qs + ib64 * 32;
    const uint8_t *qh_c = qh + (ib64 >> 1) * 32;

    int q;
    if (g == 0)      q = (qs_c[j]      & 0x0F) | (((qh_c[j] >> shift) & 0x03) << 4);
    else if (g == 1) q = (qs_c[j + 16] & 0x0F) | (((qh_c[j + 16] >> shift) & 0x03) << 4);
    else if (g == 2) q = (qs_c[j]      >> 4)   | (((qh_c[j] >> shift) & 0x0C) << 2);
    else             q = (qs_c[j + 16] >> 4)   | (((qh_c[j + 16] >> shift) & 0x0C) << 2);

    const int mn = (extra >> (4 * ib64 + g)) & 1;
    return d * (float)sl[4 * ib64 + g] * (float)((int)iq6nl_lut_dev[q] - 128 + mn);
}

/* IQ4_K dequant: 256 values in 144 bytes. Non-linear 4-bit: the nibble
 * indexes one of two 16-entry tables (iq4k_values_dev), selected per 32-value
 * sub-block by the `extra` bits. Ported from dequantize_row_iq4_k() in
 * quant.c.
 *
 * Layout: d(2) extra(2) scales_h[4] scales_l[8] qs[128]. Eight 32-value
 * sub-blocks. Sub-block jj:
 *   sh  = scales_h[jj/2] >> (4*(jj%2))         (4 bits, two 2-bit fields)
 *   dl1 = d * (((scales_l[jj] & 0xf) | ((sh << 4) & 0x30)) - 32)  values  0..15
 *   dl2 = d * (((scales_l[jj] >> 4)   | ((sh << 2) & 0x30)) - 32)  values 16..31
 *   LUT table for values 0..15  = bit (2*jj)   of extra
 *   LUT table for values 16..31 = bit (2*jj+1) of extra
 */
__device__ static inline float dequant_iq4_K(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    const float d = gpu_fp16_to_fp32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
    const uint16_t extra = (uint16_t)(b[2] | ((uint16_t)b[3] << 8));
    const uint8_t *scales_h = b + 4;
    const uint8_t *scales_l = b + 8;
    const uint8_t *qs = b + 16;

    const int jj = i >> 5;               /* 32-value sub-block 0..7 */
    const int rem = i & 31;              /* position inside it      */
    const uint8_t sh = scales_h[jj >> 1] >> (4 * (jj & 1));
    const int sc1 = (scales_l[jj] & 0xf) | ((sh << 4) & 0x30);
    const int sc2 = (scales_l[jj] >> 4) | ((sh << 2) & 0x30);
    const float dl = (rem < 16) ? d * (float)(sc1 - 32) : d * (float)(sc2 - 32);
    const int tbl = (int)((extra >> (2 * jj + (rem >= 16))) & 1) * 16;
    const uint8_t q = (rem < 16) ? (qs[jj * 16 + rem] & 0xF) : (qs[jj * 16 + rem - 16] >> 4);
    return dl * (float)iq4k_values_dev[tbl + q];
}

/* IQ3_XXS dequant: 256 values in 98 bytes. Non-linear: each byte indexes a
 * 4-value grid (picolm_iq3xxs_grid_dev), 8 grid bytes per 32-value sub-block,
 * plus a 4-bit scale and four 7-bit sign fields per sub-block. Ported from
 * dequantize_row_iq3_xxs() in quant.c.
 *
 * Layout: d(2) qs[96]; qs[0..63] grid indices, qs[64..95] scales_and_signs.
 * Per sub-block ib32: aux32 = u32 at sas + 4*ib32, db = d*(0.5+(aux32>>28))*0.5,
 * l = 0..3: signs = ksigns[(aux32 >> 7*l) & 127], values 8l..8l+3 from
 * grid[qs[8*ib32+2*l]] (bits j), values 8l+4..8l+7 from grid[qs[8*ib32+2*l+1]]
 * (bits j+4). */
__device__ static inline float dequant_iq3_xxs(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    const float d = gpu_fp16_to_fp32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
    const uint8_t *qs = b + 2;
    const int ib32 = i >> 5, l = (i & 31) >> 3, j = i & 7;
    const uint32_t aux32 = (uint32_t)qs[64 + 4 * ib32]
                         | ((uint32_t)qs[65 + 4 * ib32] << 8)
                         | ((uint32_t)qs[66 + 4 * ib32] << 16)
                         | ((uint32_t)qs[67 + 4 * ib32] << 24);
    const float db = d * (0.5f + (float)(aux32 >> 28)) * 0.5f;
    const uint8_t signs = picolm_ksigns_iq2xs_dev[(aux32 >> (7 * l)) & 127];
    const uint32_t g = picolm_iq3xxs_grid_dev[qs[8 * ib32 + (j >> 2)]];
    const float val = (float)(int)(uint8_t)(g >> (8 * (j & 3)));
    return db * val * (((signs >> j) & 1) ? -1.0f : 1.0f);
}

/* IQ3_K dequant: 256 values in 110 bytes. 3-bit non-linear codes (2-bit
 * low parts from qs + 1 high bit from qh) with per-sub-block odd-magnitude
 * scales and per-half LUT-half select + sign. Ported from
 * dequantize_row_iq3_k() in quant.c.
 *
 * Layout: d (fp16, 0) + extra (uint16, 2, LUT-half select, 2 bits per
 * sub-block) + scales_h (uint16, 4, sign bits, 2 bits per sub-block) +
 * scales_l[8] (6, two 4-bit magnitudes per byte) + qs[64] (14) + qh[32] (78).
 * Per sub-block ib32: dl1/dl2 = d*(2*magnitude+1)*(sign) for values 0..15 /
 * 16..31, shift_l = 2*(ib32&3), shift_h = ib32&7; qs chunk g = ib32>>2
 * (bytes 0..15 = dl1 half, 16..31 = dl2 half); qh byte j is shared by all
 * 8 sub-blocks (bit ib32 = high bit of value 32*ib32+j). */
__device__ static inline float dequant_iq3_k(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    const float d = gpu_fp16_to_fp32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
    const uint16_t extra = (uint16_t)(b[2] | ((uint16_t)b[3] << 8));
    const uint16_t sh = (uint16_t)(b[4] | ((uint16_t)b[5] << 8));
    const int ib32 = i >> 5, rem = i & 31;
    const int lo = rem >> 4, j = rem & 15;
    const uint8_t slb = b[6 + ib32];
    const int shb = 2 * ib32 + lo;
    const float dl = d * (float)((2 * (int)((lo ? (slb >> 4) : slb) & 0xFu) + 1) *
                                 (((sh >> shb) & 1) ? -1.0f : 1.0f));
    const int tb = (int)((extra >> shb) & 1u) * 8;
    const int shift_l = 2 * (ib32 & 3), shift_h = ib32 & 7;
    const uint8_t *qs = b + 14 + 32 * (ib32 >> 2) + 16 * lo;
    const uint8_t *qh = b + 78 + 16 * lo;
    const int idx = (int)((qs[j] >> shift_l) & 3u) | (int)(((qh[j] >> shift_h) & 1u) << 2);
    return dl * (float)(int)iq3nl_values_dev[tb + idx];
}

/* IQ2_K dequant: 256 values in 76 bytes. 2-bit non-linear codes with
 * signed 4-bit per-sub-block scales and per-half LUT-half select. Ported
 * from dequantize_row_iq2_k() in quant.c.
 *
 * Layout: d (fp16, 0) + extra (uint16, 2, LUT-half select, 2 bits per
 * sub-block) + scales[8] (4, two signed 4-bit magnitudes per byte,
 * offset -8) + qs[64] (12, 256 2-bit codes, 4 per byte).
 * Per sub-block ib32: dl1 = d*((scales[ib32]&0xf)-8) for values 0..15,
 * dl2 = d*((scales[ib32]>>4)-8) for values 16..31; LUT half = extra bit
 * 2*ib32 (+0) resp. 2*ib32+1 (+4); shift = 2*(ib32&3); qs chunk
 * g = ib32>>2 advances 32 bytes (bytes 0..15 = dl1 half, 16..31 = dl2). */
__device__ static inline float dequant_iq2_k(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    const float d = gpu_fp16_to_fp32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
    const uint16_t extra = (uint16_t)(b[2] | ((uint16_t)b[3] << 8));
    const int ib32 = i >> 5, rem = i & 31;
    const int lo = rem >> 4, j = rem & 15;
    const uint8_t slb = b[4 + ib32];
    const float dl = d * (float)((int)((lo ? (slb >> 4) : slb) & 0xFu) - 8);
    const int tb = (int)((extra >> (2 * ib32 + lo)) & 1u) * 4;
    const int shift = 2 * (ib32 & 3);
    const uint8_t *qs = b + 12 + 32 * (ib32 >> 2) + 16 * lo;
    return dl * (float)(int)iq2nl_values_dev[tb + (int)((qs[j] >> shift) & 3u)];
}

/* IQ4_XS dequant: 256 values in 136 bytes. Non-linear 4-bit with one
 * 6-bit scale per 32-value sub-block. Ported from dequantize_row_iq4_xs()
 * in quant.c.
 *
 * Layout: d (fp16, offset 0) + scales_h (uint16, offset 2, 2 bits per
 * sub-block) + scales_l[4] (offset 4, low nibble = even sub-block, high =
 * odd) + qs[128] (offset 8). Per sub-block jj:
 *   ls = (scales_l[jj/2] nibble selected by jj parity) | ((scales_h >> 2*jj) & 3) << 4
 *   dl = d * (ls - 32)
 *   values 0..15  = dl * kvalues_iq4nl[qs[j] & 0xf]
 *   values 16..31 = dl * kvalues_iq4nl[qs[j] >> 4]   (same 16 bytes) */
__device__ static inline float dequant_iq4_xs(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    const float d = gpu_fp16_to_fp32((uint16_t)(b[0] | ((uint16_t)b[1] << 8)));
    const uint16_t scales_h = (uint16_t)(b[2] | ((uint16_t)b[3] << 8));
    const uint8_t *scales_l = b + 4;
    const uint8_t *qs = b + 8;
    const int jj = i >> 5;
    const int rem = i & 31;
    const uint32_t shw = ((uint32_t)scales_h >> (2 * jj)) & 3u;
    const uint32_t sc = (((jj & 1) ? (uint32_t)(scales_l[jj >> 1] >> 4)
                                    : (uint32_t)(scales_l[jj >> 1] & 0xfu)) | (shw << 4));
    const float dl = d * (float)((int)sc - 32);
    const uint8_t q = (rem < 16) ? (qs[jj * 16 + rem] & 0xF) : (qs[jj * 16 + rem - 16] >> 4);
    return dl * (float)kvalues_iq4nl_dev[q];
}

/* IQ4_NL dequant: 32 values in 18 bytes, same layout as Q4_0.
 * Layout: d (fp16, offset 0) + qs[16] (uint8_t, offset 2).
 * Each byte holds 2 nibbles [0..15]. Dequant via LUT:
 *   dequant(i) = iq4_nl_lookup_table[nibble] * d
 * The LUT maps 0..15 -> {-127, -104, -83, -65, -49, -35, -22, -10, 1, 13, 25, 38, 53, 69, 89, 113}
 * Ported from dequantize_row_iq4_nl() in quant.c. */
__device__ static inline float dequant_iq4_nl(const void *blk, int i) {
    const uint8_t *b = (const uint8_t *)blk;
    uint16_t d_raw = b[0] | ((uint16_t)b[1] << 8);
    float d = gpu_fp16_to_fp32(d_raw);
    const uint8_t *qs = b + 2;
    uint8_t ni;
    if (i < 16) {
        ni = qs[i] & 0xF;
    } else {
        ni = qs[i - 16] >> 4;
    }
    /* Inline LUT: Lloyd-Max 4-bit non-linear quantization levels */
    int val;
    if (ni ==  0) val = -127; else if (ni ==  1) val = -104;
    else if (ni ==  2) val =  -83; else if (ni ==  3) val =  -65;
    else if (ni ==  4) val =  -49; else if (ni ==  5) val =  -35;
    else if (ni ==  6) val =  -22; else if (ni ==  7) val =  -10;
    else if (ni ==  8) val =    1; else if (ni ==  9) val =   13;
    else if (ni == 10) val =   25; else if (ni == 11) val =   38;
    else if (ni == 12) val =   53; else if (ni == 13) val =   69;
    else if (ni == 14) val =   89; else val =  113;
    return (float)val * d;
}

/* ---- quantized KV cache row loading ----
 *
 * The GPU KV cache can be stored in the same formats the CPU uses, in which
 * case it is byte-identical to the CPU cache (same quantize_row_*, same block
 * layout, same row stride, same per-head stride). See picolm_gpu_kv_quant_store_kernel
 * for the writer and kv_row_load_f16() below for the reader.
 *
 * A cache position is [n_kv_heads][head_stride] bytes. Head h's blocks start
 * at h * kv_head_stride and cover kv_head_stride / block_bytes blocks of
 * block_elems values each. Every attention kernel wants the row as FP16 in
 * shared memory, so the reader dequantizes straight into that tile -- the
 * kernels themselves never see the storage format.
 *
 * Values are pure C (no PTX), so this is HIP- and any-backend-safe.
 */

/* TurboQuant TQ3/TQ4 GPU dequant support
 *
 * TQ3: 3-bit codebook (8 entries) + WHT rotation, 14 bytes/block (2B scale + 12B packed indices)
 * TQ4: 4-bit codebook (16 entries) + WHT rotation, 18 bytes/block (2B scale + 16B packed indices)
 *
 * Dequant requires block-at-a-time processing: unpack indices, codebook lookup,
 * inverse WHT (32-element butterfly), then scale. Cannot be expressed as a
 * per-element formula like Q4_0/Q8_0. */

/* TQ3 codebook (8-entry Lloyd-Max for N(0,1)) */
__device__ static const float tq3_codebook_dev[8] = {
    -2.1519f, -1.3439f, -0.7560f, -0.2451f,
     0.2451f,  0.7560f,  1.3439f,  2.1519f
};

/* TQ4 codebook (16-entry Lloyd-Max for N(0,1)) */
__device__ static const float tq4_codebook_dev[16] = {
    -2.7326f, -2.0690f, -1.6180f, -1.2562f, -0.9423f, -0.6568f, -0.3880f, -0.1284f,
     0.1284f,  0.3880f,  0.6568f,  0.9423f,  1.2562f,  1.6180f,  2.0690f,  2.7326f
};

/* TQ3 deterministic sign pattern (golden ratio hash) */
__device__ static const float tq3_signs_dev[32] = {
    1.0f, -1.0f, 1.0f, -1.0f, 1.0f, 1.0f, -1.0f, 1.0f,
   -1.0f,-1.0f, 1.0f,-1.0f, 1.0f, 1.0f,-1.0f, 1.0f,
   -1.0f,-1.0f, 1.0f,-1.0f, 1.0f,-1.0f,-1.0f, 1.0f,
   -1.0f, 1.0f, 1.0f,-1.0f, 1.0f,-1.0f,-1.0f, 1.0f
};

/* Unpack 8 3-bit indices from 3 bytes (TQ3) */
__device__ static inline void tq3_unpack_3bit_8_dev(uint8_t *dst, const uint8_t *src) {
    dst[0] = src[0] & 7;
    dst[1] = (src[0] >> 3) & 7;
    dst[2] = ((src[0] >> 6) | (src[1] << 2)) & 7;
    dst[3] = (src[1] >> 1) & 7;
    dst[4] = (src[1] >> 4) & 7;
    dst[5] = ((src[1] >> 7) | (src[2] << 1)) & 7;
    dst[6] = (src[2] >> 2) & 7;
    dst[7] = (src[2] >> 5) & 7;
}

/* Unpack 8 4-bit indices from 4 bytes (TQ4) */
__device__ static inline void tq4_unpack_4bit_8_dev(uint8_t *dst, const uint8_t *src) {
    dst[0] = src[0] & 0xF;
    dst[1] = src[0] >> 4;
    dst[2] = src[1] & 0xF;
    dst[3] = src[1] >> 4;
    dst[4] = src[2] & 0xF;
    dst[5] = src[2] >> 4;
    dst[6] = src[3] & 0xF;
    dst[7] = src[3] >> 4;
}

/* Inverse Walsh-Hadamard Transform for 32 elements (out-of-place).
 * Used by both TQ3 and TQ4. Same butterfly as the CPU tq3_wht_inverse_32(). */
__device__ static inline void tq_wht_inverse_32_dev(float *out, const float *in) {
    for (int i = 0; i < 32; i++) out[i] = in[i];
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
    const float norm = 1.0f / 5.656854249f; /* 1/sqrt(32) */
    for (int i = 0; i < 32; i++) out[i] *= norm;
    /* Undo sign flips */
    for (int i = 0; i < 32; i++) out[i] *= tq3_signs_dev[i];
}

/* Dequantize one TQ3 block (32 values, 14 bytes) into FP16 output.
 * packed: pointer to 12 bytes of 3-bit packed indices.
 * scale: block RMS scale (already converted from FP16).
 * dst: FP16 output, 32 elements. */
__device__ static inline void tq3_dequant_block(const uint8_t *packed, float scale, uint16_t *dst) {
    float rotated[32];
    for (int g = 0; g < 4; g++) {
        uint8_t indices[8];
        tq3_unpack_3bit_8_dev(indices, packed + g * 3);
        for (int k = 0; k < 8; k++)
            rotated[g * 8 + k] = tq3_codebook_dev[indices[k]];
    }
    float reconstructed[32];
    tq_wht_inverse_32_dev(reconstructed, rotated);
    for (int i = 0; i < 32; i++)
        dst[i] = gpu_fp32_to_fp16(reconstructed[i] * scale);
}

/* Dequantize one TQ4 block (32 values, 18 bytes) into FP16 output.
 * packed: pointer to 16 bytes of 4-bit packed indices (nibbles).
 * scale: block RMS scale (already converted from FP16).
 * dst: FP16 output, 32 elements. */
__device__ static inline void tq4_dequant_block(const uint8_t *packed, float scale, uint16_t *dst) {
    float rotated[32];
    for (int g = 0; g < 4; g++) {
        uint8_t indices[8];
        tq4_unpack_4bit_8_dev(indices, packed + g * 4);
        for (int k = 0; k < 8; k++)
            rotated[g * 8 + k] = tq4_codebook_dev[indices[k]];
    }
    float reconstructed[32];
    tq_wht_inverse_32_dev(reconstructed, rotated);
    for (int i = 0; i < 32; i++)
        dst[i] = gpu_fp32_to_fp16(reconstructed[i] * scale);
}

/* Bytes per 32-value block for a KV cache storage format. Keep in sync with
 * kv_head_stride() in model_core.c and with picolm_gpu_kv_store/load callers.
 * Returns 0 for formats with no GPU dequant path.
 *
 * The numeric values are kv_cache_type_t (model.h), passed down as a plain
 * int because model.h is not visible in device translation units:
 *   0 = KV_CACHE_F16, 1 = KV_CACHE_Q8_0, 2 = KV_CACHE_Q4_0,
 *   3 = KV_CACHE_TQ3, 4 = KV_CACHE_TQ4. */
__device__ static inline int kv_block_bytes(int kv_type) {
    switch (kv_type) {
        case 0:  return 2;    /* KV_CACHE_F16: 32 values * 2 bytes */
        case 1:  return 34;   /* KV_CACHE_Q8_0: block_q8_0 */
        case 2:  return 18;   /* KV_CACHE_Q4_0: block_q4_0 */
        case 3:  return 14;   /* KV_CACHE_TQ3: block_tq3 */
        case 4:  return 18;   /* KV_CACHE_TQ4: block_tq4 */
        default: return 0;
    }
}

/* Dequantize one value out of a KV cache row whose base byte offset is
 * `row_bytes_off`. `i` is the element index within the head (0..head_dim-1).
 * TQ3/TQ4 use the block-at-a-time kv_row_load_tq_block() path instead,
 * so this function is not called for those types. */
__device__ static inline float kv_row_dequant(const uint8_t *kv_base,
                                              size_t row_bytes_off, int kv_type, int i) {
    switch (kv_type) {
        case 0: { /* F16 */
            const uint16_t *p = (const uint16_t *)(kv_base + row_bytes_off);
            return gpu_fp16_to_fp32(p[i]);
        }
        case 1: { /* Q8_0 */
            const uint8_t *b = kv_base + row_bytes_off + (size_t)(i >> 5) * kv_block_bytes(1);
            return dequant_q8_0(b, i & 31);
        }
        case 2: { /* Q4_0 */
            const uint8_t *b = kv_base + row_bytes_off + (size_t)(i >> 5) * kv_block_bytes(2);
            return dequant_q4_0(b, i & 31);
        }
        case 3:   /* TQ3 */
        case 4: { /* TQ4 */
            /* TQ needs the whole 32-value block, so this path dequantizes the
             * block for every element it is asked for: 32x redundant, but it
             * keeps every caller of kv_row_dequant() correct without each
             * kernel needing a block-shaped special case. Kernels that stage
             * whole tiles should use kv_row_load_f16()/kv_row_load_tq_block()
             * instead, which decode each block once.
             *
             * Note this is the half of the pair that used to be missing: the
             * tile loader knew TQ3/TQ4 and this scalar accessor silently
             * returned 0.0f, so attention read all-zero K/V for TQ caches
             * while the store wrote perfectly good bytes. */
            int bb = kv_block_bytes(kv_type);
            const uint8_t *blk = kv_base + row_bytes_off + (size_t)(i >> 5) * bb;
            float scale = gpu_fp16_to_fp32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
            uint16_t vals[32];
            if (kv_type == 3) tq3_dequant_block(blk + 2, scale, vals);
            else              tq4_dequant_block(blk + 2, scale, vals);
            return gpu_fp16_to_fp32(vals[i & 31]);
        }
        default:
            return 0.0f;
    }
}

/* Load one TQ3/TQ4 KV head row into the FP16 shared tile, block-at-a-time.
 * Each thread processes one or more 32-element blocks. */
__device__ static inline void kv_row_load_tq_block(const uint8_t *kv_base,
                                                    size_t row_bytes_off, int kv_type,
                                                    int head_dim, int tid, int n_threads,
                                                    uint16_t *dst16) {
    int nb = head_dim / 32;
    int bb = kv_block_bytes(kv_type); /* 14 for TQ3, 18 for TQ4 */
    const uint8_t *row = kv_base + row_bytes_off;

    for (int bi = tid; bi < nb; bi += n_threads) {
        const uint8_t *blk = row + (size_t)bi * bb;
        float scale = gpu_fp16_to_fp32((uint16_t)(blk[0] | ((uint16_t)blk[1] << 8)));
        const uint8_t *packed = blk + 2;
        uint16_t *dst = dst16 + bi * 32;

        if (kv_type == 3) tq3_dequant_block(packed, scale, dst);
        else              tq4_dequant_block(packed, scale, dst);
    }
}

/* Load one KV head row for one position into the FP16 shared tile every
 * attention kernel already uses.
 *
 *   kv_base       cache base pointer (g_kv_k_dev / g_kv_v_dev)
 *   row_bytes_off byte offset of [layer][pos][head] within that buffer
 *   kv_type       KV_CACHE_* storage format
 *   head_dim      values to load (F16 path must be a multiple of 32 for
 *                 quantized types; the host gate guarantees that)
 *   tid, n_threads  the kernel's thread id / block size, for the strided copy
 *   dst16         shared-memory FP16 tile, receiving head_dim values
 *
 * For F16 this is exactly the old `dst[d] = kv_k[k_off + d]` loop, so the F16
 * path is unchanged bit for bit. */
__device__ static inline void kv_row_load_f16(const uint8_t *kv_base,
                                              size_t row_bytes_off, int kv_type,
                                              int head_dim, int tid, int n_threads,
                                              uint16_t *dst16) {
    if (kv_type == 0) { /* F16: straight copy, fastest path */
        const uint16_t *src = (const uint16_t *)(kv_base + row_bytes_off);
        for (int d = tid; d < head_dim; d += n_threads)
            dst16[d] = src[d];
        return;
    }
    if (kv_type == 3 || kv_type == 4) { /* TQ3/TQ4: block-at-a-time with WHT inverse */
        kv_row_load_tq_block(kv_base, row_bytes_off, kv_type, head_dim, tid, n_threads, dst16);
        return;
    }
    /* Quantized (Q8_0, Q4_0): dequantize into the tile. The kernels consume
     * the tile as FP16, so round exactly the way the F16 cache would have
     * stored it. */
    for (int d = tid; d < head_dim; d += n_threads)
        dst16[d] = gpu_fp32_to_fp16(kv_row_dequant(kv_base, row_bytes_off, kv_type, d));
}

/* ---- quant_matmul kernel ----
 *
 * Simple, correct GEMV kernel for all quant formats.
 * 1 thread per output element, shared-memory tree reduce.
 * Not bandwidth-optimal (dequantizes weights on-the-fly) but universally correct.
 *
 * Grid: [O, S], Block: 256 threads
 * Each thread computes y[s*O + o] = sum_i x[s*I + i] * W[o][i]
 */


#endif /* BACKEND_GPU_DEQUANT_CUH */
