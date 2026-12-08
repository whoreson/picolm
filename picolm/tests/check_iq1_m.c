/* IQ1_M / IQ1_S block-layout and dequantization check.
 *
 * Two properties are asserted, both of which fail SILENTLY if the block struct
 * or the sub-scale unpacking is wrong (IQ1_M is now reachable from real GGUFs,
 * see quant.h's PICOLM_ACT_* note):
 *
 *  1. sizeof(block_iq1_m) == 56 and sizeof(block_iq1_s) == 50, i.e. the on-disk
 *     stride is the one ggml uses. A mismatch here misreads every row.
 *  2. dequantize_row_iq1_m() reproduces an independently written reference
 *     (same grid, written out in full rather than the streaming pointer walk
 *     quant.c uses, so a pointer-advance bug shows up) on random blocks.
 *
 * Build:  make check-iq1-m
 */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#include "quant.h"

extern const uint64_t picolm_iq1s_grid[2048];

/* Straight transcription of ggml's dequantize_row_iq1_m, indexed rather than
 * pointer-walked, as the independent reference. */
static void ref_iq1_m(const block_iq1_m *b, float *y) {
    uint16_t sc[4];
    memcpy(sc, b->scales, sizeof(sc));
    const uint16_t d_raw = (sc[0] >> 12) | ((sc[1] >> 8) & 0x00f0) |
                           ((sc[2] >> 4) & 0x0f00) | (sc[3] & 0xf000);
    const float d = fp16_to_fp32(d_raw);

    for (int ib = 0; ib < QK_K / 32; ++ib) {
        const float dl1 = d * (2 * ((sc[ib/2] >> (6*(ib%2) + 0)) & 0x7) + 1);
        const float dl2 = d * (2 * ((sc[ib/2] >> (6*(ib%2) + 3)) & 0x7) + 1);

        const uint16_t idx[4] = {
            (uint16_t)(b->qs[ib*4 + 0] | ((b->qh[ib*2 + 0] << 8) & 0x700)),
            (uint16_t)(b->qs[ib*4 + 1] | ((b->qh[ib*2 + 0] << 4) & 0x700)),
            (uint16_t)(b->qs[ib*4 + 2] | ((b->qh[ib*2 + 1] << 8) & 0x700)),
            (uint16_t)(b->qs[ib*4 + 3] | ((b->qh[ib*2 + 1] << 4) & 0x700)),
        };
        const float delta[4] = {
            (b->qh[ib*2 + 0] & 0x08) ? -(float)PICOLM_IQ1S_DELTA : (float)PICOLM_IQ1S_DELTA,
            (b->qh[ib*2 + 0] & 0x80) ? -(float)PICOLM_IQ1S_DELTA : (float)PICOLM_IQ1S_DELTA,
            (b->qh[ib*2 + 1] & 0x08) ? -(float)PICOLM_IQ1S_DELTA : (float)PICOLM_IQ1S_DELTA,
            (b->qh[ib*2 + 1] & 0x80) ? -(float)PICOLM_IQ1S_DELTA : (float)PICOLM_IQ1S_DELTA,
        };
        for (int l = 0; l < 4; ++l) {
            const double dl = (l < 2) ? dl1 : dl2;
            const int8_t *g = (const int8_t *)(picolm_iq1s_grid + idx[l]);
            for (int j = 0; j < 8; ++j) {
                *y++ = (float)(dl * (double)(g[j] + delta[l]));
            }
        }
    }
}

/* Fill block_iq1_m.scales[8] so that the 12-bit d reassembles to `d16` and the
 * per-32 multipliers come from `mults` (3 bits each, +3 for the 6-bit packs). */
static void fake_scales(block_iq1_m *b, uint16_t d16, uint8_t mults) {
    const uint16_t n0 = (uint16_t)((d16 & 0xf000u) >> 12);
    const uint16_t n1 = (uint16_t)((d16 & 0x0f00u) >> 4);
    const uint16_t n2 = (uint16_t)((d16 & 0x00f0u) << 4);
    const uint16_t n3 = (uint16_t)((d16 & 0x000fu) << 12);
    /* sc[] is uint16_t sc[4]; the unpacker reads
     *   d16    = (sc[0]>>12)|((sc[1]>>8)&0xf0)|((sc[2]>>4)&0xf00)|(sc[3]&0xf000)
     *   mult(ib) = (sc[ib/2] >> (6*(ib%2) + {0,3})) & 7
     * so d bits go to the 4 nibbles, and multipliers occupy bits 0..2 and 3..5
     * of each sc[] entry. */
    const uint16_t nib[4] = { n0, n1, n2, n3 };
    uint16_t sc[4];
    for (int sb = 0; sb < 4; ++sb) {          /* sb indexes two 32-value sub-blocks */
        const uint16_t m1 = (uint16_t)((mults >> (2 * sb)) & 0x7u);
        const uint16_t m2 = (uint16_t)((mults >> (2 * sb + 1)) & 0x7u);
        sc[sb] = (uint16_t)(nib[sb] | (m1 << 0) | (m2 << 3));
    }
    memcpy(b->scales, sc, sizeof(sc));
}

static unsigned rng_state = 12345u;
static unsigned rnd(void) {
    rng_state = rng_state * 1103515245u + 12345u;
    return (rng_state >> 16) & 0xffffu;
}

int main(void) {
    fp16_table_init();

    int fail = 0;
    printf("sizeof(block_iq1_m) = %zu (expect 56, %.3f bits/value)\n",
           sizeof(block_iq1_m), sizeof(block_iq1_m) * 8.0 / QK_K);
    printf("sizeof(block_iq1_s) = %zu (expect 50, %.3f bits/value)\n",
           sizeof(block_iq1_s), sizeof(block_iq1_s) * 8.0 / QK_K);
    if (sizeof(block_iq1_m) != 56 || sizeof(block_iq1_s) != 50) {
        printf("FAIL: block sizes\n");
        fail = 1;
    }

    double maxd = 0.0, sumsq = 0.0;
    const int nblocks = 500;
    for (int t = 0; t < nblocks; ++t) {
        block_iq1_m b;
        float got[QK_K], ref[QK_K];

        for (size_t i = 0; i < sizeof(b.qs); ++i) b.qs[i] = (uint8_t)rnd();
        for (size_t i = 0; i < sizeof(b.qh); ++i) b.qh[i] = (uint8_t)rnd();
        /* Scales are four 12-bit halves of ONE fp16 d plus 3-bit multipliers.
         * Random bytes put d up to ~65504, which overflows float and makes the
         * dot comparison meaningless; build a normal-magnitude d instead
         * (0x3800-0x3FFF is 0.5 .. 2.0 in fp16). */
        fake_scales(&b, (uint16_t)(0x3800u + (rnd() & 0x7ffu)), (uint8_t)rnd());

        dequantize_row_iq1_m(&b, got, QK_K);
        ref_iq1_m(&b, ref);

        for (int i = 0; i < QK_K; ++i) {
            const double d = fabs((double)got[i] - (double)ref[i]);
            if (d > maxd) maxd = d;
            sumsq += d * d;
        }
    }
    const double rms = sqrt(sumsq / (double)(nblocks * QK_K));
    printf("IQ1_M dequant vs reference: max|d| = %.3e  rms = %.3e over %d blocks\n",
           maxd, rms, nblocks);
    if (maxd != 0.0) {
        printf("FAIL: dequantize_row_iq1_m does not reproduce the reference\n");
        fail = 1;
    }

    /* Q8_K dot has to agree with dequant + F32 dot to within fp32 rounding;
     * this is the path every IQ1_M GEMV in decode actually takes. */
    {
        block_iq1_m w;
        float wf[QK_K];
        float x[QK_K];
        unsigned char q8buf[4096];
        for (size_t i = 0; i < sizeof(w.qs); ++i) w.qs[i] = (uint8_t)rnd();
        for (size_t i = 0; i < sizeof(w.qh); ++i) w.qh[i] = (uint8_t)rnd();
        fake_scales(&w, (uint16_t)(0x3800u + (rnd() & 0x7ffu)), (uint8_t)rnd());
        for (int i = 0; i < QK_K; ++i) x[i] = (float)((int)(rnd() % 2001) - 1000) / 1000.0f;

        dequantize_row_iq1_m(&w, wf, QK_K);
        double dot_ref = 0.0;
        for (int i = 0; i < QK_K; ++i) dot_ref += (double)wf[i] * (double)x[i];

        quantize_row_q8_K(x, q8buf, QK_K);
        const float dot_q = vec_dot_iq1_m_q8_k(&w, q8buf, QK_K);
        const double rel = fabs((double)dot_q - dot_ref) / (fabs(dot_ref) + 1e-9);
        printf("IQ1_M x Q8_K dot: %.6f vs exact %.6f (rel err %.3e)\n", dot_q, dot_ref, rel);
        if (!(rel < 2e-2)) {           /* Q8_K activations are 8-bit: <=1/127 per element */
            printf("FAIL: IQ1_M dot disagrees with dequant+F32\n");
            fail = 1;
        }
    }

    printf(fail ? "IQ1_M: FAILED\n" : "IQ1_M: OK\n");
    return fail;
}
