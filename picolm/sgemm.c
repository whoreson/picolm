// Port of llama.cpp llamafile/sgemm.cpp tinyBLAS tiled GEMM to C.
// MIT License (Copyright 2024 Mozilla Foundation).
// Tiled GEMM: C[n x m] = A^T[m x k] * B[k x n]
#ifndef PICOLM_NOSGEMM
#define PICOLM_NOSGEMM 0
#endif
#include "sgemm.h"
#include "quant.h"
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <assert.h>
#if defined(__ARM_NEON)
#include <arm_neon.h>
#endif
#if defined(__SSE__)
#include <xmmintrin.h>
#endif
#if defined(__AVX__)
#include <immintrin.h>
#endif
#if defined(__ALTIVEC__)
#include <altivec.h>
#undef bool
#undef true
#undef false
#endif
#if defined(__riscv_v_intrinsic)
#include <riscv_vector.h>
#endif

#define JSTART(nb,ith,nth) ((nb)*(ith)/(nth))
#define JEND(nb,ith,nth)   ((nb)*((ith)+1)/(nth))

/* k-loop unroll factor for the F32 / F16 / BF16 GEMMs.
 *
 * These kernels have no int8/VNNI path: every weight vector has to be loaded
 * and converted to fp32 before it can feed an FMA, and with a single KN-wide
 * step per k iteration the compiler has nothing to overlap that latency with,
 * so the loop stalls well short of the FMA units. Emitting SGEMM_KU steps per
 * iteration lets it software-pipeline the loads/converts of step u+1 against
 * the FMAs of step u. Measured on Xeon Silver 4214 (AVX-512), Spark-X2.6-1.7B
 * shapes: BF16 26.3 -> 63-84 GFLOP/s single-thread, i.e. up to the core's
 * measured fp32-FMA peak (63.5 GFLOP/s); F32_f32 19.7 -> 34 GFLOP/s in situ.
 *
 * Same instructions, same accumulators, same summation order -- this is
 * scheduling, not arithmetic -- so each kernel stays bit-identical to the
 * un-unrolled version. Two rules:
 *   1. The loop advance MUST equal the number of emitted steps (KN is the step
 *      width, so advance by KN*SGEMM_KU and emit SGEMM_KU steps). An advance
 *      larger than the steps emitted silently skips a slice of k and still
 *      returns plausible numbers -- tests/test_sgemm_bf16_tail.c exists for
 *      exactly that mistake.
 *   2. Every kernel keeps a remainder loop stepping by KN, so no k % (KN*KU)
 *      alignment requirement is introduced; any k the SGEMM gates accept
 *      (k % KN == 0) stays correct. */
#define SGEMM_KU 16   /* deliberately not #undef'd: several mutually exclusive
                       * arch blocks (AVX-512 / AVX2 / NEON) use it, and only
                       * one of them is compiled, so a shared definition keeps
                       * each one self-sufficient. */

/* ============================================================
 * F32 x F32 tiled GEMM
 * ============================================================ */

/* Row-block multiplier: only pick BM>1 when m is evenly divisible by RM*BM,
 * otherwise yt=m/(RM*BM) silently drops the tail rows. */
#define SGEMM_PICK_BM(m, RM, nth) \
    ( (((m) % ((RM) * 4) == 0) && ((m) >= (RM) * 4 * (int64_t)(nth))) ? 4 \
    : (((m) % ((RM) * 2) == 0) ? 2 : 1) )

#if defined(__AVX512F__)

#define F32_KN 16
#define F32_RM 4
#define F32_RN 6
#define F32_BN 12
#define F32_V __m512
#define F32_ZERO _mm512_setzero_ps()
#define F32_LDA(p) _mm512_loadu_ps(p)
#define F32_LDB(p) _mm512_loadu_ps(p)
#define F32_MADD(a,b,c) _mm512_fmadd_ps(a,b,c)

/* One KN-wide k step of the tile; expanded SGEMM_KU times per k iteration.
 * Self-contained per arch block on purpose: F32_V / F32_LDA / F32_MADD are
 * #undef'd between blocks, so defining it once outside would silently depend
 * on macro-expansion ordering. See the SGEMM_KU note at the top of the file. */
#define SGEMM_F32_STEP(Cv, ii, jj, off) do {                                 \
    F32_V Av[F32_RM];                                                        \
    for(int c=0;c<(int)F32_RM;c++) Av[c]=F32_LDA(A+lda*(ii+c)+(off));        \
    for(int r=0;r<(int)F32_RN;r++) { F32_V Bv=F32_LDB(B+ldb*(jj+r)+(off));   \
        for(int c=0;c<(int)F32_RM;c++) Cv[r][c]=F32_MADD(Av[c],Bv,Cv[r][c]); \
    }                                                                        \
} while(0)
#define F32_HSUM(x) _mm512_reduce_add_ps(x)

static void sgemm_f32_f32(int m, int n, int k, const float *A, int lda,
                           const float *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
    const int64_t KN=F32_KN, RM=F32_RM, RN=F32_RN, BN=F32_BN;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                F32_V Cv[F32_RN][F32_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=F32_ZERO;
                /* Unrolled k loop: see the SGEMM_KU note at the top of the file.
                 * Each step loads and consumes its own A row vectors -- do NOT
                 * pre-load all SGEMM_KU of them into an array: that spills every
                 * accumulator to the stack and loses more than the unrolling
                 * gains (measured: F32 stayed at 19.8 GFLOP/s).
                 * The loop advance and the number of emitted steps must match,
                 * and the remainder loop finishes any k % (KN*KU). */
                int64_t l=0;
                for (;l+KN*SGEMM_KU<=k;l+=KN*SGEMM_KU) {
                    SGEMM_F32_STEP(Cv, ii, jj, l+0*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+1*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+2*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+3*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+4*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+5*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+6*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+7*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+8*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+9*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+10*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+11*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+12*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+13*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+14*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+15*KN);
                }
                for (;l<k;l+=KN) {
                    F32_V Av[F32_RM];
                    for(int c=0;c<RM;c++) Av[c]=F32_LDA(A+lda*(ii+c)+l);
                    for(int r=0;r<RN;r++) { F32_V Bv=F32_LDB(B+ldb*(jj+r)+l);
                        for(int c=0;c<RM;c++) Cv[r][c]=F32_MADD(Av[c],Bv,Cv[r][c]); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) C[ldc*(jj+r)+(ii+c)]=F32_HSUM(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                F32_V Cv[F32_RM];
                for(int c=0;c<RM;c++) Cv[c]=F32_ZERO;
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) Cv[c]=F32_MADD(F32_LDA(A+lda*(ii+c)+l),F32_LDB(B+ldb*jj+l),Cv[c]);
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=F32_HSUM(Cv[c]);
            }
        }
    }
}
#undef F32_KN
#undef F32_RM
#undef F32_RN
#undef F32_BN
#undef F32_V
#undef F32_ZERO
#undef F32_LDA
#undef F32_LDB
#undef F32_MADD
#undef SGEMM_F32_STEP
#undef F32_HSUM

#elif defined(__AVX__) || defined(__AVX2__)

#define F32_KN 8
#define F32_RM 4
#define F32_RN 3
#define F32_BN 24
#define F32_V __m256
#define F32_ZERO _mm256_setzero_ps()
#define F32_LDA(p) _mm256_loadu_ps(p)
#define F32_LDB(p) _mm256_loadu_ps(p)
#ifdef __FMA__
#define F32_MADD(a,b,c) _mm256_fmadd_ps(a,b,c)
#else
#define F32_MADD(a,b,c) _mm256_add_ps(_mm256_mul_ps(a,b),c)
#endif

/* One KN-wide k step of the tile; expanded SGEMM_KU times per k iteration.
 * Self-contained per arch block on purpose: F32_V / F32_LDA / F32_MADD are
 * #undef'd between blocks, so defining it once outside would silently depend
 * on macro-expansion ordering. See the SGEMM_KU note at the top of the file. */
#define SGEMM_F32_STEP(Cv, ii, jj, off) do {                                 \
    F32_V Av[F32_RM];                                                        \
    for(int c=0;c<(int)F32_RM;c++) Av[c]=F32_LDA(A+lda*(ii+c)+(off));        \
    for(int r=0;r<(int)F32_RN;r++) { F32_V Bv=F32_LDB(B+ldb*(jj+r)+(off));   \
        for(int c=0;c<(int)F32_RM;c++) Cv[r][c]=F32_MADD(Av[c],Bv,Cv[r][c]); \
    }                                                                        \
} while(0)

static float f32_hsum(F32_V x) {
    __m128 s=_mm_add_ps(_mm256_castps256_ps128(x),_mm256_extractf128_ps(x,1));
    s=_mm_add_ps(s,_mm_movehl_ps(s,s)); s=_mm_add_ss(s,_mm_movehdup_ps(s));
    return _mm_cvtss_f32(s);
}
#define F32_HSUM(x) f32_hsum(x)

static void sgemm_f32_f32(int m, int n, int k, const float *A, int lda,
                           const float *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
    const int64_t KN=F32_KN, RM=F32_RM, RN=F32_RN, BN=F32_BN;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                F32_V Cv[F32_RN][F32_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=F32_ZERO;
                /* Unrolled k loop: see the SGEMM_KU note at the top of the file.
                 * Each step loads and consumes its own A row vectors -- do NOT
                 * pre-load all SGEMM_KU of them into an array: that spills every
                 * accumulator to the stack and loses more than the unrolling
                 * gains (measured: F32 stayed at 19.8 GFLOP/s).
                 * The loop advance and the number of emitted steps must match,
                 * and the remainder loop finishes any k % (KN*KU). */
                int64_t l=0;
                for (;l+KN*SGEMM_KU<=k;l+=KN*SGEMM_KU) {
                    SGEMM_F32_STEP(Cv, ii, jj, l+0*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+1*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+2*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+3*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+4*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+5*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+6*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+7*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+8*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+9*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+10*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+11*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+12*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+13*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+14*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+15*KN);
                }
                for (;l<k;l+=KN) {
                    F32_V Av[F32_RM];
                    for(int c=0;c<RM;c++) Av[c]=F32_LDA(A+lda*(ii+c)+l);
                    for(int r=0;r<RN;r++) { F32_V Bv=F32_LDB(B+ldb*(jj+r)+l);
                        for(int c=0;c<RM;c++) Cv[r][c]=F32_MADD(Av[c],Bv,Cv[r][c]); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) C[ldc*(jj+r)+(ii+c)]=F32_HSUM(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                F32_V Cv[F32_RM];
                for(int c=0;c<RM;c++) Cv[c]=F32_ZERO;
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) Cv[c]=F32_MADD(F32_LDA(A+lda*(ii+c)+l),F32_LDB(B+ldb*jj+l),Cv[c]);
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=F32_HSUM(Cv[c]);
            }
        }
    }
}
#undef F32_HSUM
#undef f32_hsum

#undef F32_KN
#undef F32_RM
#undef F32_RN
#undef F32_BN
#undef F32_V
#undef F32_ZERO
#undef F32_LDA
#undef F32_LDB
#undef F32_MADD
#undef SGEMM_F32_STEP

#elif defined(__SSE__)

#define F32_KN 4
#define F32_RM 4
#define F32_RN 3
#define F32_BN 24
#define F32_V __m128
#define F32_ZERO _mm_setzero_ps()
#define F32_LDA(p) _mm_loadu_ps(p)
#define F32_LDB(p) _mm_loadu_ps(p)
#define F32_MADD(a,b,c) _mm_add_ps(_mm_mul_ps(a,b),c)

/* One KN-wide k step of the tile; expanded SGEMM_KU times per k iteration.
 * Self-contained per arch block on purpose: F32_V / F32_LDA / F32_MADD are
 * #undef'd between blocks, so defining it once outside would silently depend
 * on macro-expansion ordering. See the SGEMM_KU note at the top of the file. */
#define SGEMM_F32_STEP(Cv, ii, jj, off) do {                                 \
    F32_V Av[F32_RM];                                                        \
    for(int c=0;c<(int)F32_RM;c++) Av[c]=F32_LDA(A+lda*(ii+c)+(off));        \
    for(int r=0;r<(int)F32_RN;r++) { F32_V Bv=F32_LDB(B+ldb*(jj+r)+(off));   \
        for(int c=0;c<(int)F32_RM;c++) Cv[r][c]=F32_MADD(Av[c],Bv,Cv[r][c]); \
    }                                                                        \
} while(0)

static float f32_hsum(F32_V x) {
    __m128 t=_mm_shuffle_ps(x,x,_MM_SHUFFLE(2,3,0,1));
    x=_mm_add_ps(x,t); t=_mm_movehl_ps(t,x); x=_mm_add_ss(x,t);
    return _mm_cvtss_f32(x);
}
#define F32_HSUM(x) f32_hsum(x)

static void sgemm_f32_f32(int m, int n, int k, const float *A, int lda,
                           const float *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
    const int64_t KN=F32_KN, RM=F32_RM, RN=F32_RN, BN=F32_BN;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                F32_V Cv[F32_RN][F32_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=F32_ZERO;
                /* Unrolled k loop: see the SGEMM_KU note at the top of the file.
                 * Each step loads and consumes its own A row vectors -- do NOT
                 * pre-load all SGEMM_KU of them into an array: that spills every
                 * accumulator to the stack and loses more than the unrolling
                 * gains (measured: F32 stayed at 19.8 GFLOP/s).
                 * The loop advance and the number of emitted steps must match,
                 * and the remainder loop finishes any k % (KN*KU). */
                int64_t l=0;
                for (;l+KN*SGEMM_KU<=k;l+=KN*SGEMM_KU) {
                    SGEMM_F32_STEP(Cv, ii, jj, l+0*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+1*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+2*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+3*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+4*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+5*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+6*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+7*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+8*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+9*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+10*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+11*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+12*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+13*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+14*KN);
                    SGEMM_F32_STEP(Cv, ii, jj, l+15*KN);
                }
                for (;l<k;l+=KN) {
                    F32_V Av[F32_RM];
                    for(int c=0;c<RM;c++) Av[c]=F32_LDA(A+lda*(ii+c)+l);
                    for(int r=0;r<RN;r++) { F32_V Bv=F32_LDB(B+ldb*(jj+r)+l);
                        for(int c=0;c<RM;c++) Cv[r][c]=F32_MADD(Av[c],Bv,Cv[r][c]); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) C[ldc*(jj+r)+(ii+c)]=F32_HSUM(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                F32_V Cv[F32_RM];
                for(int c=0;c<RM;c++) Cv[c]=F32_ZERO;
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) Cv[c]=F32_MADD(F32_LDA(A+lda*(ii+c)+l),F32_LDB(B+ldb*jj+l),Cv[c]);
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=F32_HSUM(Cv[c]);
            }
        }
    }
}
#undef F32_KN
#undef F32_RM
#undef F32_RN
#undef F32_BN
#undef F32_V
#undef F32_ZERO
#undef F32_LDA
#undef F32_LDB
#undef F32_MADD
#undef SGEMM_F32_STEP
#undef F32_HSUM
#undef f32_hsum

#elif defined(__ARM_NEON)

#define F32_KN 4
#define F32_RM 4
#define F32_RN 6
#define F32_BN 12
#define F32_V float32x4_t
#define F32_ZERO vdupq_n_f32(0)
#define F32_LDA(p) vld1q_f32(p)
#define F32_LDB(p) vld1q_f32(p)
#define F32_MADD(c,a,b) vfmaq_f32(c,a,b)
#define F32_HSUM(x) vaddvq_f32(x)

static void sgemm_f32_f32(int m, int n, int k, const float *A, int lda,
                           const float *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
    const int64_t KN=F32_KN, RM=F32_RM, RN=F32_RN, BN=F32_BN;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                F32_V Cv[F32_RN][F32_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=F32_ZERO;
                /* NOT unrolled on purpose: the SGEMM_KU unrolling of the x86
                 * variants was only measured and validated on x86. Leave this
                 * loop as it is rather than ship an untested rewrite here. */
                for (int64_t l=0;l<k;l+=KN) {
                    F32_V Av[F32_RM];
                    for(int c=0;c<RM;c++) Av[c]=F32_LDA(A+lda*(ii+c)+l);
                    for(int r=0;r<RN;r++) { F32_V Bv=F32_LDB(B+ldb*(jj+r)+l);
                        for(int c=0;c<RM;c++) Cv[r][c]=F32_MADD(Cv[r][c],Av[c],Bv); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) C[ldc*(jj+r)+(ii+c)]=F32_HSUM(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                F32_V Cv[F32_RM];
                for(int c=0;c<RM;c++) Cv[c]=F32_ZERO;
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) Cv[c]=F32_MADD(Cv[c],F32_LDA(A+lda*(ii+c)+l),F32_LDB(B+ldb*jj+l));
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=F32_HSUM(Cv[c]);
            }
        }
    }
}
#undef F32_KN
#undef F32_RM
#undef F32_RN
#undef F32_BN
#undef F32_V
#undef F32_ZERO
#undef F32_LDA
#undef F32_LDB
#undef F32_MADD
#undef F32_HSUM

#elif defined(__ALTIVEC__)

typedef vector float v4sf;
#define F32_KN 4
#define F32_RM 4
#define F32_RN 3
#define F32_BN 24
#define F32_V v4sf
#define F32_LDA(p) vec_ld(0,p)
#define F32_LDB(p) vec_ld(0,p)
/* GCC 4.0.1 on Mac OS X 10.4 PPC lacks altivec.h vec_sld/vec_extract prototypes.
   Use C vector operators for madd; horizontal sum via store+scalar fallback. */
#define F32_MADD(a,b,c) ((a)*(b) + (c))

/* Horizontal sum of 4 floats in a vector: store to scratch, accumulate scalar */
static float sgemm_altivec_hsum(v4sf v) {
    float tmp[4];
    vec_st(v, 0, tmp);
    return tmp[0] + tmp[1] + tmp[2] + tmp[3];
}

static void sgemm_f32_f32(int m, int n, int k, const float *A, int lda,
                           const float *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
    const int64_t KN=F32_KN, RM=F32_RM, RN=F32_RN, BN=F32_BN;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    v4sf z; z=vec_ctf(vec_splat_u32(0),0);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                v4sf Cv[F32_RN][F32_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=z;
                for (int64_t l=0;l<k;l+=KN) {
                    v4sf Av[F32_RM];
                    for(int c=0;c<RM;c++) Av[c]=vec_ld(0,A+lda*(ii+c)+l);
                    for(int r=0;r<RN;r++) { v4sf Bv=vec_ld(0,B+ldb*(jj+r)+l);
                        for(int c=0;c<RM;c++) Cv[r][c]=F32_MADD(Av[c],Bv,Cv[r][c]); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) {
                    C[ldc*(jj+r)+(ii+c)] = sgemm_altivec_hsum(Cv[r][c]); }
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                v4sf Cv[F32_RM];
                for(int c=0;c<RM;c++) Cv[c]=z;
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) Cv[c]=F32_MADD(vec_ld(0,A+lda*(ii+c)+l),vec_ld(0,B+ldb*jj+l),Cv[c]);
                for(int c=0;c<RM;c++) {
                    C[ldc*jj+(ii+c)] = sgemm_altivec_hsum(Cv[c]); }
            }
        }
    }
}
#undef F32_KN
#undef F32_RM
#undef F32_RN
#undef F32_BN
#undef F32_V
#undef F32_LDA
#undef F32_LDB
/* Keep F32_MADD for F16 kernels below (same vector type v4sf) */

/* ============================================================
 * F16 x F32 kernel for Altivec (PPC G4, no hardware F16)
 * Convert F16->F32 via lookup table, then use F32 vector math.
 * ============================================================ */
static void sgemm_f16_f32_altivec(int m, int n, int k, const uint16_t *A, int lda,
                                   const float *B, int ldb, float *C, int ldc,
                                   int ith, int nth) {
#define F16F32_KN 4
#define F16F32_RM 4
#define F16F32_RN 3
#define F16F32_BN 24
    const int64_t KN=F16F32_KN, RM=F16F32_RM, RN=F16F32_RN, BN=F16F32_BN;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    v4sf z; z=vec_ctf(vec_splat_u32(0),0);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                v4sf Cv[F16F32_RN][F16F32_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=z;
                for (int64_t l=0;l<k;l+=KN) {
                    v4sf Av[F16F32_RM];
                    for(int c=0;c<RM;c++) {
                        /* Convert 4 F16 -> F32 via lookup table */
                        float tmp[4];
                        const uint16_t *ap = A+lda*(ii+c)+l;
                        tmp[0]=fp16_to_fp32_lookup(ap[0]);
                        tmp[1]=fp16_to_fp32_lookup(ap[1]);
                        tmp[2]=fp16_to_fp32_lookup(ap[2]);
                        tmp[3]=fp16_to_fp32_lookup(ap[3]);
                        Av[c]=vec_ld(0,tmp);
                    }
                    for(int r=0;r<RN;r++) { v4sf Bv=vec_ld(0,B+ldb*(jj+r)+l);
                        for(int c=0;c<RM;c++) Cv[r][c]=F32_MADD(Av[c],Bv,Cv[r][c]); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) {
                    C[ldc*(jj+r)+(ii+c)] = sgemm_altivec_hsum(Cv[r][c]); }
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                v4sf Cv[F16F32_RM];
                for(int c=0;c<RM;c++) Cv[c]=z;
                for (int64_t l=0;l<k;l+=KN) {
                    for(int c=0;c<RM;c++) {
                        float tmp[4];
                        const uint16_t *ap = A+lda*(ii+c)+l;
                        tmp[0]=fp16_to_fp32_lookup(ap[0]);
                        tmp[1]=fp16_to_fp32_lookup(ap[1]);
                        tmp[2]=fp16_to_fp32_lookup(ap[2]);
                        tmp[3]=fp16_to_fp32_lookup(ap[3]);
                        Cv[c]=F32_MADD(vec_ld(0,tmp),vec_ld(0,B+ldb*jj+l),Cv[c]);
                    }
                }
                for(int c=0;c<RM;c++) {
                    C[ldc*jj+(ii+c)] = sgemm_altivec_hsum(Cv[c]); }
            }
        }
    }
}
#undef F16F32_KN
#undef F16F32_RM
#undef F16F32_RN
#undef F16F32_BN

/* ============================================================
 * F16 x F16 kernel for Altivec
 * Both A and B converted F16->F32, then F32 vector math.
 * ============================================================ */
static void sgemm_f16_f16_altivec(int m, int n, int k, const uint16_t *A, int lda,
                                   const uint16_t *B, int ldb, float *C, int ldc,
                                   int ith, int nth) {
#define F16F16_KN 4
#define F16F16_RM 4
#define F16F16_RN 3
#define F16F16_BN 24
    const int64_t KN=F16F16_KN, RM=F16F16_RM, RN=F16F16_RN, BN=F16F16_BN;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    v4sf z; z=vec_ctf(vec_splat_u32(0),0);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                v4sf Cv[F16F16_RN][F16F16_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=z;
                for (int64_t l=0;l<k;l+=KN) {
                    v4sf Av[F16F16_RM];
                    for(int c=0;c<RM;c++) {
                        float tmp[4];
                        const uint16_t *ap = A+lda*(ii+c)+l;
                        tmp[0]=fp16_to_fp32_lookup(ap[0]);
                        tmp[1]=fp16_to_fp32_lookup(ap[1]);
                        tmp[2]=fp16_to_fp32_lookup(ap[2]);
                        tmp[3]=fp16_to_fp32_lookup(ap[3]);
                        Av[c]=vec_ld(0,tmp);
                    }
                    for(int r=0;r<RN;r++) {
                        float tmp[4];
                        const uint16_t *bp = B+ldb*(jj+r)+l;
                        tmp[0]=fp16_to_fp32_lookup(bp[0]);
                        tmp[1]=fp16_to_fp32_lookup(bp[1]);
                        tmp[2]=fp16_to_fp32_lookup(bp[2]);
                        tmp[3]=fp16_to_fp32_lookup(bp[3]);
                        v4sf Bv=vec_ld(0,tmp);
                        for(int c=0;c<RM;c++) Cv[r][c]=F32_MADD(Av[c],Bv,Cv[r][c]);
                    }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) {
                    C[ldc*(jj+r)+(ii+c)] = sgemm_altivec_hsum(Cv[r][c]); }
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                v4sf Cv[F16F16_RM];
                for(int c=0;c<RM;c++) Cv[c]=z;
                for (int64_t l=0;l<k;l+=KN) {
                    /* B is shared across RM columns for this jj row */
                    float tmpb[4];
                    const uint16_t *bp = B+ldb*jj+l;
                    tmpb[0]=fp16_to_fp32_lookup(bp[0]);
                    tmpb[1]=fp16_to_fp32_lookup(bp[1]);
                    tmpb[2]=fp16_to_fp32_lookup(bp[2]);
                    tmpb[3]=fp16_to_fp32_lookup(bp[3]);
                    v4sf Bv=vec_ld(0,tmpb);
                    for(int c=0;c<RM;c++) {
                        float tmpa[4];
                        const uint16_t *ap = A+lda*(ii+c)+l;
                        tmpa[0]=fp16_to_fp32_lookup(ap[0]);
                        tmpa[1]=fp16_to_fp32_lookup(ap[1]);
                        tmpa[2]=fp16_to_fp32_lookup(ap[2]);
                        tmpa[3]=fp16_to_fp32_lookup(ap[3]);
                        Cv[c]=F32_MADD(vec_ld(0,tmpa),Bv,Cv[c]);
                    }
                }
                for(int c=0;c<RM;c++) {
                    C[ldc*jj+(ii+c)] = sgemm_altivec_hsum(Cv[c]); }
            }
        }
    }
}
#undef F16F16_KN
#undef F16F16_RM
#undef F16F16_RN
#undef F16F16_BN

#elif defined(__riscv_v_intrinsic)

#define F32_RM 4
#define F32_RN 3
#define F32_BN 24

static void sgemm_f32_f32(int m, int n, int k, const float *A, int lda,
                           const float *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
    const int64_t RM=F32_RM, RN=F32_RN, BN=F32_BN;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    const vlen_t vlmax=__riscv_vsetvlmax_e32m4();
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                vfloat32m4_t Cv[F32_RN][F32_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=__riscv_vfmv_v_f_f32m4(0,vlmax);
                for (int64_t l=0;l<k;l+=vlmax) {
                    vlen_t vl=__riscv_vsetvl_e32m4(vlmax);
                    vfloat32m4_t Av[F32_RM];
                    for(int c=0;c<RM;c++) Av[c]=__riscv_vle32_v_f32m4(A+lda*(ii+c)+l,vl);
                    for(int r=0;r<RN;r++) {
                        vfloat32m4_t Bv=__riscv_vle32_v_f32m4(B+ldb*(jj+r)+l,vl);
                        for(int c=0;c<RM;c++) Cv[r][c]=__riscv_vfmacc_vv_f32m4(Cv[r][c],Av[c],Bv,vl);
                    }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++)
                    C[ldc*(jj+r)+(ii+c)]=__riscv_vfmv_f_s_f32(__riscv_vfredusum_vs_f32m4_f32(Cv[r][c],__riscv_vfmv_v_f_f32(0,vlmax),vlmax));
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                vfloat32m4_t Cv[F32_RM];
                for(int c=0;c<RM;c++) Cv[c]=__riscv_vfmv_v_f_f32m4(0,vlmax);
                for (int64_t l=0;l<k;l+=vlmax) {
                    vlen_t vl=__riscv_vsetvl_e32m4(vlmax);
                    for(int c=0;c<RM;c++)
                        Cv[c]=__riscv_vfmacc_vv_f32m4(Cv[c],__riscv_vle32_v_f32m4(A+lda*(ii+c)+l,vl),__riscv_vle32_v_f32m4(B+ldb*jj+l,vl),vl);
                }
                for(int c=0;c<RM;c++)
                    C[ldc*jj+(ii+c)]=__riscv_vfmv_f_s_f32(__riscv_vfredusum_vs_f32m4_f32(Cv[c],__riscv_vfmv_v_f_f32(0,vlmax),vlmax));
            }
        }
    }
}
#undef F32_RM
#undef F32_RN
#undef F32_BN

#endif /* F32xF32 arch chain */

/* ============================================================
 * F16 x F32 kernels (F16 weights, F32 activations)
 * ============================================================ */

#if defined(__AVX512F__)

static void sgemm_f16_f32(int m, int n, int k, const uint16_t *A, int lda,
                           const float *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
#define SGEMM_KN 16
#define SGEMM_RM 4
#define SGEMM_RN 6
#define SGEMM_BN 12
    const int64_t KN=16, RM=4, RN=6, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                __m512 Cv[SGEMM_RN][SGEMM_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=_mm512_setzero_ps();
                for (int64_t l=0;l<k;l+=KN) {
                    __m512 Av[SGEMM_RM];
                    for(int c=0;c<RM;c++) Av[c]=_mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(A+lda*(ii+c)+l)));
                    for(int r=0;r<RN;r++) { __m512 Bv=_mm512_loadu_ps(B+ldb*(jj+r)+l);
                        for(int c=0;c<RM;c++) Cv[r][c]=_mm512_fmadd_ps(Av[c],Bv,Cv[r][c]); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) C[ldc*(jj+r)+(ii+c)]=_mm512_reduce_add_ps(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                __m512 Cv[SGEMM_RM];
                for(int c=0;c<RM;c++) Cv[c]=_mm512_setzero_ps();
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) Cv[c]=_mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(A+lda*(ii+c)+l))),_mm512_loadu_ps(B+ldb*jj+l),Cv[c]);
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=_mm512_reduce_add_ps(Cv[c]);
            }
        }
    }
}

#elif defined(__AVX__) || defined(__AVX2__)
#if defined(__F16C__)
#if defined(__FMA__)
#define SGEMM_FMA(a,b,c) _mm256_fmadd_ps(a,b,c)
#else
#define SGEMM_FMA(a,b,c) _mm256_add_ps(_mm256_mul_ps(a,b),c)
#endif
static void sgemm_f16_f32(int m, int n, int k, const uint16_t *A, int lda,
                           const float *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
#define SGEMM_KN 8
#define SGEMM_RM 4
#define SGEMM_RN 3
#define SGEMM_BN 24
    const int64_t KN=8, RM=4, RN=3, BN=24;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                __m256 Cv[SGEMM_RN][SGEMM_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=_mm256_setzero_ps();
                for (int64_t l=0;l<k;l+=KN) {
                    __m256 Av[SGEMM_RM];
                    for(int c=0;c<RM;c++) Av[c]=_mm256_cvtph_ps(_mm_loadu_si128((__m128i*)(A+lda*(ii+c)+l)));
                    for(int r=0;r<RN;r++) { __m256 Bv=_mm256_loadu_ps(B+ldb*(jj+r)+l);
                        for(int c=0;c<RM;c++) Cv[r][c]=SGEMM_FMA(Av[c],Bv,Cv[r][c]); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) {
                    __m256 s=Cv[r][c]; __m128 lo=_mm256_castps256_ps128(s);
                    lo=_mm_add_ps(lo,_mm256_extractf128_ps(s,1));
                    lo=_mm_add_ps(lo,_mm_movehl_ps(lo,lo));
                    lo=_mm_add_ss(lo,_mm_movehdup_ps(lo));
                    C[ldc*(jj+r)+(ii+c)]=_mm_cvtss_f32(lo); }
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                __m256 Cv[SGEMM_RM];
                for(int c=0;c<RM;c++) Cv[c]=_mm256_setzero_ps();
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) Cv[c]=SGEMM_FMA(_mm256_cvtph_ps(_mm_loadu_si128((__m128i*)(A+lda*(ii+c)+l))),_mm256_loadu_ps(B+ldb*jj+l),Cv[c]);
                for(int c=0;c<RM;c++) {
                    __m256 s=Cv[c]; __m128 lo=_mm256_castps256_ps128(s);
                    lo=_mm_add_ps(lo,_mm256_extractf128_ps(s,1));
                    lo=_mm_add_ps(lo,_mm_movehl_ps(lo,lo));
                    lo=_mm_add_ss(lo,_mm_movehdup_ps(lo));
                    C[ldc*jj+(ii+c)]=_mm_cvtss_f32(lo); }
            }
        }
    }
}
#undef SGEMM_FMA
#endif
#elif defined(__ARM_NEON)
static void sgemm_f16_f32(int m, int n, int k, const uint16_t *A, int lda,
                           const float *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
#define SGEMM_KN 4
#define SGEMM_RM 4
#define SGEMM_RN 6
#define SGEMM_BN 12
    const int64_t KN=4, RM=4, RN=6, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                float32x4_t Cv[SGEMM_RN][SGEMM_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=vdupq_n_f32(0);
                for (int64_t l=0;l<k;l+=KN) {
                    float32x4_t Av[SGEMM_RM];
                    for(int c=0;c<RM;c++) Av[c]=vcvt_f32_f16(vld1_f16((const float16_t*)(A+lda*(ii+c)+l)));
                    for(int r=0;r<RN;r++) { float32x4_t Bv=vld1q_f32(B+ldb*(jj+r)+l);
                        for(int c=0;c<RM;c++) Cv[r][c]=vfmaq_f32(Cv[r][c],Av[c],Bv); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) C[ldc*(jj+r)+(ii+c)]=vaddvq_f32(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                float32x4_t Cv[SGEMM_RM];
                for(int c=0;c<RM;c++) Cv[c]=vdupq_n_f32(0);
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) Cv[c]=vfmaq_f32(Cv[c],vcvt_f32_f16(vld1_f16((const float16_t*)(A+lda*(ii+c)+l))),vld1q_f32(B+ldb*jj+l));
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=vaddvq_f32(Cv[c]);
            }
        }
    }
}
#endif /* F16xF32 arch chain */

/* ============================================================
 * F16 x F16 kernels (F16 weights, F16 activations)
 * ============================================================ */

#if defined(__AVX512F__)
static void sgemm_f16_f16(int m, int n, int k, const uint16_t *A, int lda,
                           const uint16_t *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
#define SGEMM_KN 16
#define SGEMM_RM 4
#define SGEMM_RN 6
#define SGEMM_BN 12
    const int64_t KN=16, RM=4, RN=6, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                __m512 Cv[SGEMM_RN][SGEMM_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=_mm512_setzero_ps();
                for (int64_t l=0;l<k;l+=KN) {
                    __m512 Av[SGEMM_RM];
                    for(int c=0;c<RM;c++) Av[c]=_mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(A+lda*(ii+c)+l)));
                    for(int r=0;r<RN;r++) { __m512 Bv=_mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(B+ldb*(jj+r)+l)));
                        for(int c=0;c<RM;c++) Cv[r][c]=_mm512_fmadd_ps(Av[c],Bv,Cv[r][c]); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) C[ldc*(jj+r)+(ii+c)]=_mm512_reduce_add_ps(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                __m512 Cv[SGEMM_RM];
                for(int c=0;c<RM;c++) Cv[c]=_mm512_setzero_ps();
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) Cv[c]=_mm512_fmadd_ps(_mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(A+lda*(ii+c)+l))),_mm512_cvtph_ps(_mm256_loadu_si256((__m256i*)(B+ldb*jj+l))),Cv[c]);
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=_mm512_reduce_add_ps(Cv[c]);
            }
        }
    }
}
#elif defined(__AVX__) || defined(__AVX2__)
#if defined(__F16C__)
#if defined(__FMA__)
#define SGEMM_FMA(a,b,c) _mm256_fmadd_ps(a,b,c)
#else
#define SGEMM_FMA(a,b,c) _mm256_add_ps(_mm256_mul_ps(a,b),c)
#endif
static void sgemm_f16_f16(int m, int n, int k, const uint16_t *A, int lda,
                           const uint16_t *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
#define SGEMM_KN 8
#define SGEMM_RM 4
#define SGEMM_RN 3
#define SGEMM_BN 24
    const int64_t KN=8, RM=4, RN=3, BN=24;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                __m256 Cv[SGEMM_RN][SGEMM_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=_mm256_setzero_ps();
                for (int64_t l=0;l<k;l+=KN) {
                    __m256 Av[SGEMM_RM];
                    for(int c=0;c<RM;c++) Av[c]=_mm256_cvtph_ps(_mm_loadu_si128((__m128i*)(A+lda*(ii+c)+l)));
                    for(int r=0;r<RN;r++) { __m256 Bv=_mm256_cvtph_ps(_mm_loadu_si128((__m128i*)(B+ldb*(jj+r)+l)));
                        for(int c=0;c<RM;c++) Cv[r][c]=SGEMM_FMA(Av[c],Bv,Cv[r][c]); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) {
                    __m256 s=Cv[r][c]; __m128 lo=_mm256_castps256_ps128(s);
                    lo=_mm_add_ps(lo,_mm256_extractf128_ps(s,1));
                    lo=_mm_add_ps(lo,_mm_movehl_ps(lo,lo));
                    lo=_mm_add_ss(lo,_mm_movehdup_ps(lo));
                    C[ldc*(jj+r)+(ii+c)]=_mm_cvtss_f32(lo); }
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                __m256 Cv[SGEMM_RM];
                for(int c=0;c<RM;c++) Cv[c]=_mm256_setzero_ps();
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) Cv[c]=SGEMM_FMA(_mm256_cvtph_ps(_mm_loadu_si128((__m128i*)(A+lda*(ii+c)+l))),_mm256_cvtph_ps(_mm_loadu_si128((__m128i*)(B+ldb*jj+l))),Cv[c]);
                for(int c=0;c<RM;c++) {
                    __m256 s=Cv[c]; __m128 lo=_mm256_castps256_ps128(s);
                    lo=_mm_add_ps(lo,_mm256_extractf128_ps(s,1));
                    lo=_mm_add_ps(lo,_mm_movehl_ps(lo,lo));
                    lo=_mm_add_ss(lo,_mm_movehdup_ps(lo));
                    C[ldc*jj+(ii+c)]=_mm_cvtss_f32(lo); }
            }
        }
    }
}
#undef SGEMM_FMA
/* The NEON block above defined SGEMM_KN/RM/RN/BN and never undefined them, so
 * the FP16-arithmetic kernel below redefines them and gcc warns
 *   "SGEMM_KN" redefined ... note: this is the location of the previous definition
 * (seen on the aarch64 CI runner). Undef the shared names here, matching what
 * the AVX-512 and AVX2 chains do. */
#undef SGEMM_KN
#undef SGEMM_RM
#undef SGEMM_RN
#undef SGEMM_BN
#endif
#elif defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
static void sgemm_f16_f16(int m, int n, int k, const uint16_t *A, int lda,
                           const uint16_t *B, int ldb, float *C, int ldc,
                           int ith, int nth) {
#define SGEMM_KN 8
#define SGEMM_RM 4
#define SGEMM_RN 6
#define SGEMM_BN 12
    const int64_t KN=8, RM=4, RN=6, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                float32x4_t Cv[SGEMM_RN][SGEMM_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=vdupq_n_f32(0);
                for (int64_t l=0;l<k;l+=KN) {
                    float16x8_t Av[SGEMM_RM];
                    for(int c=0;c<RM;c++) Av[c]=vld1q_f16((const float16_t*)(A+lda*(ii+c)+l));
                    for(int r=0;r<RN;r++) {
                        float16x8_t Bv=vld1q_f16((const float16_t*)(B+ldb*(jj+r)+l));
                        for(int c=0;c<RM;c++) {
                            float16x8_t prod=vmulq_f16(Av[c],Bv);
                            Cv[r][c]=vaddq_f32(Cv[r][c],vcvt_f32_f16(vget_low_f16(prod)));
                            Cv[r][c]=vaddq_f32(Cv[r][c],vcvt_f32_f16(vget_high_f16(prod)));
                        }
                    }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) C[ldc*(jj+r)+(ii+c)]=vaddvq_f32(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                float32x4_t Cv[SGEMM_RM];
                for(int c=0;c<RM;c++) Cv[c]=vdupq_n_f32(0);
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) {
                        float16x8_t prod=vmulq_f16(vld1q_f16((const float16_t*)(A+lda*(ii+c)+l)),vld1q_f16((const float16_t*)(B+ldb*jj+l)));
                        Cv[c]=vaddq_f32(Cv[c],vcvt_f32_f16(vget_low_f16(prod)));
                        Cv[c]=vaddq_f32(Cv[c],vcvt_f32_f16(vget_high_f16(prod)));
                    }
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=vaddvq_f32(Cv[c]);
            }
        }
    }
}
#endif /* F16xF16 arch chain */


/* ============================================================
 * BF16 x F32 / BF16 x BF16 kernels (BF16 weights)
 * BF16 dequant: zero-extend 16-bit to 32-bit, shift left 16, reinterpret as float.
 * AVX-512: _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(...)))
 *   converts 8 bf16 -> 8 f32 (cvtepu16: 8x16->8x32 zero-extend)
 * AVX2:    _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(...), 16))
 *   converts 8 bf16 -> 8 f32 (pmovzxwd is AVX2)
 *
 * k-loop unrolling (SGEMM_KU, AVX-512 path below).
 *
 * BF16 has no FMA-usable weight format on the AVX-512 parts PicoLM targets, so
 * every 16 weights cost a load + cvtepu16 + slli before they can feed an FMA.
 * With a single 16-wide step per k iteration the compiler has nothing to
 * overlap that conversion latency with, and the kernel stalls well short of
 * the FMA units: measured on Spark-X2.6-1.7B (Xeon Silver 4214, RM=4/RN=6,
 * k=2048) the KN=16 loop reaches 26.3 GFLOP/s, while the same code with four
 * 16-wide steps per iteration reaches 63-84 GFLOP/s -- i.e. essentially this
 * core's measured F32-FMA peak (63.5 GFLOP/s). Same instructions, same
 * accumulators, same order: this is instruction scheduling, not arithmetic, so
 * the result is bit-identical to the KN=16 loop. The remainder loop keeps any
 * k % 16 == 0 shape working, so no k % (16*KU) alignment is introduced.
 * ============================================================ */

/* SGEMM_KU (the k unroll factor) is defined next to JSTART/JEND at the top of
 * this file, because the F32 kernels above use it too. */

#if defined(__AVX512F__)
static void sgemm_bf16_f32(int m, int n, int k, const uint16_t *A, int lda,
                            const float *B, int ldb, float *C, int ldc,
                            int ith, int nth) {
#define SGEMM_KN 16
#define SGEMM_RM 4
#define SGEMM_RN 6
#define SGEMM_BN 12
    const int64_t KN=16, RM=4, RN=6, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    /* One 16-wide k step of the RM x RN tile: dequantise the RM A rows, then
     * FMA every (row, col) pair against the fp32 B column. Accumulates in Cv. */
#define SGEMM_BF16F32_STEP(Cv, off) do {                                     \
        __m512 Av[SGEMM_RM];                                                 \
        for(int c=0;c<RM;c++) {                                              \
            __m256i raw = _mm256_loadu_si256((__m256i*)(A+lda*(ii+c)+(off))); \
            Av[c] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16)); \
        }                                                                    \
        for(int r=0;r<RN;r++) { __m512 Bv=_mm512_loadu_ps(B+ldb*(jj+r)+(off)); \
            for(int c=0;c<RM;c++) Cv[r][c]=_mm512_fmadd_ps(Av[c],Bv,Cv[r][c]); } \
    } while(0)
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                __m512 Cv[SGEMM_RN][SGEMM_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=_mm512_setzero_ps();
                int64_t l=0;
                for (;l+KN*SGEMM_KU<=k;l+=KN*SGEMM_KU) {
                    SGEMM_BF16F32_STEP(Cv, l);
                    SGEMM_BF16F32_STEP(Cv, l+KN);
                    SGEMM_BF16F32_STEP(Cv, l+2*KN);
                    SGEMM_BF16F32_STEP(Cv, l+3*KN);
                    SGEMM_BF16F32_STEP(Cv, l+4*KN);
                    SGEMM_BF16F32_STEP(Cv, l+5*KN);
                    SGEMM_BF16F32_STEP(Cv, l+6*KN);
                    SGEMM_BF16F32_STEP(Cv, l+7*KN);
                    SGEMM_BF16F32_STEP(Cv, l+8*KN);
                    SGEMM_BF16F32_STEP(Cv, l+9*KN);
                    SGEMM_BF16F32_STEP(Cv, l+10*KN);
                    SGEMM_BF16F32_STEP(Cv, l+11*KN);
                    SGEMM_BF16F32_STEP(Cv, l+12*KN);
                    SGEMM_BF16F32_STEP(Cv, l+13*KN);
                    SGEMM_BF16F32_STEP(Cv, l+14*KN);
                    SGEMM_BF16F32_STEP(Cv, l+15*KN);
                }
                for (;l<k;l+=KN) SGEMM_BF16F32_STEP(Cv, l);
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) C[ldc*(jj+r)+(ii+c)]=_mm512_reduce_add_ps(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                __m512 Cv[SGEMM_RM];
                for(int c=0;c<RM;c++) Cv[c]=_mm512_setzero_ps();
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) {
                        __m256i raw = _mm256_loadu_si256((__m256i*)(A+lda*(ii+c)+l));
                        __m512 Av = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16));
                        Cv[c]=_mm512_fmadd_ps(Av,_mm512_loadu_ps(B+ldb*jj+l),Cv[c]);
                    }
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=_mm512_reduce_add_ps(Cv[c]);
            }
        }
    }
#undef SGEMM_BF16F32_STEP
}
#undef SGEMM_KN
#undef SGEMM_RM
#undef SGEMM_RN
#undef SGEMM_BN

static void sgemm_bf16_bf16(int m, int n, int k, const uint16_t *A, int lda,
                             const uint16_t *B, int ldb, float *C, int ldc,
                             int ith, int nth) {
#define SGEMM_KN 16
#define SGEMM_RM 4
#define SGEMM_RN 6
#define SGEMM_BN 12
    const int64_t KN=16, RM=4, RN=6, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    /* 16-wide k step; see SGEMM_BF16F32_STEP above and the SGEMM_KU note. */
#define SGEMM_BF16BF16_STEP(Cv, off) do {                                    \
        __m512 Av[SGEMM_RM];                                                 \
        for(int c=0;c<RM;c++) {                                              \
            __m256i raw = _mm256_loadu_si256((__m256i*)(A+lda*(ii+c)+(off))); \
            Av[c] = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw), 16)); \
        }                                                                    \
        for(int r=0;r<RN;r++) {                                              \
            __m256i rawb = _mm256_loadu_si256((__m256i*)(B+ldb*(jj+r)+(off))); \
            __m512 Bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(rawb), 16)); \
            for(int c=0;c<RM;c++) Cv[r][c]=_mm512_fmadd_ps(Av[c],Bv,Cv[r][c]); \
        }                                                                    \
    } while(0)
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                __m512 Cv[SGEMM_RN][SGEMM_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=_mm512_setzero_ps();
                int64_t l=0;
                for (;l+KN*SGEMM_KU<=k;l+=KN*SGEMM_KU) {
                    SGEMM_BF16BF16_STEP(Cv, l);
                    SGEMM_BF16BF16_STEP(Cv, l+KN);
                    SGEMM_BF16BF16_STEP(Cv, l+2*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+3*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+4*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+5*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+6*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+7*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+8*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+9*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+10*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+11*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+12*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+13*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+14*KN);
                    SGEMM_BF16BF16_STEP(Cv, l+15*KN);
                }
                for (;l<k;l+=KN) SGEMM_BF16BF16_STEP(Cv, l);
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) C[ldc*(jj+r)+(ii+c)]=_mm512_reduce_add_ps(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                __m512 Cv[SGEMM_RM];
                for(int c=0;c<RM;c++) Cv[c]=_mm512_setzero_ps();
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) {
                        __m256i raw_a = _mm256_loadu_si256((__m256i*)(A+lda*(ii+c)+l));
                        __m512 Av = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw_a), 16));
                        __m256i raw_b = _mm256_loadu_si256((__m256i*)(B+ldb*jj+l));
                        __m512 Bv = _mm512_castsi512_ps(_mm512_slli_epi32(_mm512_cvtepu16_epi32(raw_b), 16));
                        Cv[c]=_mm512_fmadd_ps(Av,Bv,Cv[c]);
                    }
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=_mm512_reduce_add_ps(Cv[c]);
            }
        }
    }
#undef SGEMM_BF16BF16_STEP
}
#undef SGEMM_KN
#undef SGEMM_RM
#undef SGEMM_RN
#undef SGEMM_BN

#elif defined(__AVX__) || defined(__AVX2__)
#if defined(__FMA__)
#define SGEMM_FMA(a,b,c) _mm256_fmadd_ps(a,b,c)
#else
#define SGEMM_FMA(a,b,c) _mm256_add_ps(_mm256_mul_ps(a,b),c)
#endif
#if defined(__AVX2__)
static void sgemm_bf16_f32(int m, int n, int k, const uint16_t *A, int lda,
                            const float *B, int ldb, float *C, int ldc,
                            int ith, int nth) {
#define SGEMM_KN 8
#define SGEMM_RM 4
#define SGEMM_RN 3
#define SGEMM_BN 24
    const int64_t KN=8, RM=4, RN=3, BN=24;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                __m256 Cv[SGEMM_RN][SGEMM_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=_mm256_setzero_ps();
                for (int64_t l=0;l<k;l+=KN) {
                    __m256 Av[SGEMM_RM];
                    for(int c=0;c<RM;c++) {
                        __m128i raw = _mm_loadu_si128((__m128i*)(A+lda*(ii+c)+l));
                        Av[c] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
                    }
                    for(int r=0;r<RN;r++) { __m256 Bv=_mm256_loadu_ps(B+ldb*(jj+r)+l);
                        for(int c=0;c<RM;c++) Cv[r][c]=SGEMM_FMA(Av[c],Bv,Cv[r][c]); }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) {
                    __m256 s=Cv[r][c]; __m128 lo=_mm256_castps256_ps128(s);
                    lo=_mm_add_ps(lo,_mm256_extractf128_ps(s,1));
                    lo=_mm_add_ps(lo,_mm_movehl_ps(lo,lo));
                    lo=_mm_add_ss(lo,_mm_movehdup_ps(lo));
                    C[ldc*(jj+r)+(ii+c)]=_mm_cvtss_f32(lo); }
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                __m256 Cv[SGEMM_RM];
                for(int c=0;c<RM;c++) Cv[c]=_mm256_setzero_ps();
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) {
                        __m128i raw = _mm_loadu_si128((__m128i*)(A+lda*(ii+c)+l));
                        __m256 Av = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
                        Cv[c]=SGEMM_FMA(Av,_mm256_loadu_ps(B+ldb*jj+l),Cv[c]);
                    }
                for(int c=0;c<RM;c++) {
                    __m256 s=Cv[c]; __m128 lo=_mm256_castps256_ps128(s);
                    lo=_mm_add_ps(lo,_mm256_extractf128_ps(s,1));
                    lo=_mm_add_ps(lo,_mm_movehl_ps(lo,lo));
                    lo=_mm_add_ss(lo,_mm_movehdup_ps(lo));
                    C[ldc*jj+(ii+c)]=_mm_cvtss_f32(lo); }
            }
        }
    }
}
#undef SGEMM_KN
#undef SGEMM_RM
#undef SGEMM_RN
#undef SGEMM_BN

static void sgemm_bf16_bf16(int m, int n, int k, const uint16_t *A, int lda,
                             const uint16_t *B, int ldb, float *C, int ldc,
                             int ith, int nth) {
#define SGEMM_KN 8
#define SGEMM_RM 4
#define SGEMM_RN 3
#define SGEMM_BN 24
    const int64_t KN=8, RM=4, RN=3, BN=24;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                __m256 Cv[SGEMM_RN][SGEMM_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=_mm256_setzero_ps();
                for (int64_t l=0;l<k;l+=KN) {
                    __m256 Av[SGEMM_RM];
                    for(int c=0;c<RM;c++) {
                        __m128i raw = _mm_loadu_si128((__m128i*)(A+lda*(ii+c)+l));
                        Av[c] = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
                    }
                    for(int r=0;r<RN;r++) {
                        __m128i raw = _mm_loadu_si128((__m128i*)(B+ldb*(jj+r)+l));
                        __m256 Bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw), 16));
                        for(int c=0;c<RM;c++) Cv[r][c]=SGEMM_FMA(Av[c],Bv,Cv[r][c]);
                    }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) {
                    __m256 s=Cv[r][c]; __m128 lo=_mm256_castps256_ps128(s);
                    lo=_mm_add_ps(lo,_mm256_extractf128_ps(s,1));
                    lo=_mm_add_ps(lo,_mm_movehl_ps(lo,lo));
                    lo=_mm_add_ss(lo,_mm_movehdup_ps(lo));
                    C[ldc*(jj+r)+(ii+c)]=_mm_cvtss_f32(lo); }
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                __m256 Cv[SGEMM_RM];
                for(int c=0;c<RM;c++) Cv[c]=_mm256_setzero_ps();
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) {
                        __m128i raw_a = _mm_loadu_si128((__m128i*)(A+lda*(ii+c)+l));
                        __m256 Av = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw_a), 16));
                        __m128i raw_b = _mm_loadu_si128((__m128i*)(B+ldb*jj+l));
                        __m256 Bv = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_cvtepu16_epi32(raw_b), 16));
                        Cv[c]=SGEMM_FMA(Av,Bv,Cv[c]);
                    }
                for(int c=0;c<RM;c++) {
                    __m256 s=Cv[c]; __m128 lo=_mm256_castps256_ps128(s);
                    lo=_mm_add_ps(lo,_mm256_extractf128_ps(s,1));
                    lo=_mm_add_ps(lo,_mm_movehl_ps(lo,lo));
                    lo=_mm_add_ss(lo,_mm_movehdup_ps(lo));
                    C[ldc*jj+(ii+c)]=_mm_cvtss_f32(lo); }
            }
        }
    }
}
#undef SGEMM_FMA
#undef SGEMM_KN
#undef SGEMM_RM
#undef SGEMM_RN
#undef SGEMM_BN
#endif /* AVX2 F16C chain */
#endif /* AVX__ || AVX2__ chain */

/* Does this build have ARM BF16 vector arithmetic (vbfmlalbq_f32 etc.)?
 * Deliberately a PicoLM macro rather than the compiler's: -march flags reach
 * these kernels through several paths and the panel code below has to test the
 * same condition the kernel is compiled with. */
#if defined(__ARM_NEON) && defined(__ARM_FEATURE_BF16_VECTOR_ARITHMETIC)
#  define PICOLM_ARM_BF16_FMA 1
#endif

/* ARM NEON has no AVX of any tier, so this is a chain of its own rather than a
 * further #elif arm -- it is an independent target, not a lower tier. */
#if defined(__ARM_NEON)
/* ---- BF16 x F32 and BF16 x BF16 for ARM NEON ----
 *
 * BF16 is the top half of an fp32, so "dequantising" it is a zero-extend plus a
 * 16-bit shift -- the same thing the scalar bf16_to_fp32() and the NEON branch
 * of vec_dot_bf16_f32() do. bf16x8_to_f32x2() below is the pinned-down version of
 * that for the GEMM, and it has two forms because they differ 2x in op count:
 *
 * One form serves all three tiers: vget_low/high_u16 splits the register into
 * the two order-preserving halves, vmovl_u16 widens 4 u16 -> 4 u32, vshlq_n_u32
 * shifts them into place. Every intrinsic used is baseline ARM NEON, present on
 * armv7 and aarch64 alike, so this needs no per-arch branch and no
 * __ARM_FEATURE_BF16 -- see bf16x8_to_f32x2() for why the cheaper-looking
 * reinterpret form (aarch64-only) is wrong. It produces exactly the fp32 values
 * bf16_to_fp32() produces, so the result does not depend on the SIMD tier.
 *
 * The k loop is unrolled by SGEMM_KU steps like the x86 kernels: on ARM the
 * conversion costs 2-3 ops per 8 weights against 4 FMAs, so a single KN-wide
 * step per iteration leaves nothing to overlap the conversion latency with --
 * the same stall measured on x86 (see the SGEMM_KU note at the top of the
 * file). Same accumulators, same order, so the result does not change.
 */

/* 8 bf16 -> 2 x f32x4: lo = weights 0..3, hi = weights 4..7, i.e. the fp32
 * values bf16_to_fp32() produces, in order.
 *
 * ORDER MATTERS. The tempting aarch64 trick -- reinterpret the 8x u16 vector as
 * 4x u32, which already has bf16[i] in the top half of u32 lane i, and shift --
 * deinterleaves the weights to 0,2,4,6 / 1,3,5,7, because lane i packs the pair
 * (b[2i+1]:b[2i]). That silently multiplies each weight by the WRONG activation
 * (it is symmetric enough to look plausible: bf16_bf16 still passed its test
 * because both operands are permuted the same way, while bf16_f32 produced
 * garbage). Widening the two halves separately keeps the order at the same cost
 * -- 2 ops per 8 weights -- so there is nothing to gain from the other form. */
static inline void bf16x8_to_f32x2(const uint16_t *p, float32x4_t *lo, float32x4_t *hi) {
    uint16x8_t v = vld1q_u16(p);
    /* bf16 -> fp32 is a zero-extend plus a 16-bit shift: the 16 bits are the top
     * half (sign, exponent, 7 mantissa bits) of the fp32. */
    *lo = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_low_u16(v)), 16));
    *hi = vreinterpretq_f32_u32(vshlq_n_u32(vmovl_u16(vget_high_u16(v)), 16));
}

static void sgemm_bf16_f32(int m, int n, int k, const uint16_t *A, int lda,
                            const float *B, int ldb, float *C, int ldc,
                            int ith, int nth) {
#define NEONBF16_KN 8
#define NEONBF16_RM 4
#define NEONBF16_RN 6
#define NEONBF16_BN 12
    /* KN=8 because one unrolled step consumes 8 bf16 weights and produces two
     * f32x4 accumulations. The gate in picolm_sgemm() requires k % KN == 0. */
    const int64_t KN=8, RM=4, RN=6, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    /* One KN-wide k step of the RM x RN tile: convert the RM weight rows, then
     * FMA every (row, col) pair against the fp32 activations. */
#define SGEMM_BF16F32_STEP(Cv, off) do {                                     \
        float32x4_t Alo[RM], Ahi[RM];                                        \
        for(int c=0;c<RM;c++)                                                \
            bf16x8_to_f32x2(A+lda*(ii+c)+(off), &Alo[c], &Ahi[c]);           \
        for(int r=0;r<RN;r++) {                                              \
            float32x4_t B0=vld1q_f32(B+ldb*(jj+r)+(off));                    \
            float32x4_t B1=vld1q_f32(B+ldb*(jj+r)+(off)+4);                  \
            for(int c=0;c<RM;c++) {                                          \
                Cv[r][c]=vfmaq_f32(Cv[r][c],Alo[c],B0);                      \
                Cv[r][c]=vfmaq_f32(Cv[r][c],Ahi[c],B1);                      \
            }                                                                \
        }                                                                    \
    } while(0)
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                float32x4_t Cv[NEONBF16_RN][NEONBF16_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=vdupq_n_f32(0);
                int64_t l=0;
                for (;l+KN*SGEMM_KU<=k;l+=KN*SGEMM_KU) {
#define SGEMM_BF16F32_KU4(base)                                              \
                    SGEMM_BF16F32_STEP(Cv, (base)+0*KN);                     \
                    SGEMM_BF16F32_STEP(Cv, (base)+1*KN);                     \
                    SGEMM_BF16F32_STEP(Cv, (base)+2*KN);                     \
                    SGEMM_BF16F32_STEP(Cv, (base)+3*KN)
                    SGEMM_BF16F32_KU4(l);
                    SGEMM_BF16F32_KU4(l+4*KN);
                    SGEMM_BF16F32_KU4(l+8*KN);
                    SGEMM_BF16F32_KU4(l+12*KN);
#undef SGEMM_BF16F32_KU4
                }
                for (;l<k;l+=KN) SGEMM_BF16F32_STEP(Cv, l);
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++)
                    C[ldc*(jj+r)+(ii+c)]=vaddvq_f32_compat(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                float32x4_t Cv[NEONBF16_RM];
                for(int c=0;c<RM;c++) Cv[c]=vdupq_n_f32(0);
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) {
                        float32x4_t lo, hi;
                        bf16x8_to_f32x2(A+lda*(ii+c)+l, &lo, &hi);
                        Cv[c]=vfmaq_f32(Cv[c],lo,vld1q_f32(B+ldb*jj+l));
                        Cv[c]=vfmaq_f32(Cv[c],hi,vld1q_f32(B+ldb*jj+l+4));
                    }
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=vaddvq_f32_compat(Cv[c]);
            }
        }
    }
#undef SGEMM_BF16F32_STEP
}
#undef NEONBF16_KN
#undef NEONBF16_RM
#undef NEONBF16_RN
#undef NEONBF16_BN

/* ---- BF16 x BF16 (BF16 activations) ----
 * Not used by tensor.c (activations are F32 there), but kept for parity with
 * the x86 chain and exercised by tests/test_sgemm_bf16_tail.c. */
static void sgemm_bf16_bf16(int m, int n, int k, const uint16_t *A, int lda,
                             const uint16_t *B, int ldb, float *C, int ldc,
                             int ith, int nth) {
#define NEONBF16_KN 8
#define NEONBF16_RM 4
#define NEONBF16_RN 6
#define NEONBF16_BN 12
    const int64_t KN=8, RM=4, RN=6, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
#define SGEMM_BF16BF16_STEP(Cv, off) do {                                    \
        float32x4_t Alo[RM], Ahi[RM];                                        \
        for(int c=0;c<RM;c++)                                                \
            bf16x8_to_f32x2(A+lda*(ii+c)+(off), &Alo[c], &Ahi[c]);           \
        for(int r=0;r<RN;r++) {                                              \
            float32x4_t Blo, Bhi;                                            \
            bf16x8_to_f32x2(B+ldb*(jj+r)+(off), &Blo, &Bhi);                 \
            for(int c=0;c<RM;c++) {                                          \
                Cv[r][c]=vfmaq_f32(Cv[r][c],Alo[c],Blo);                     \
                Cv[r][c]=vfmaq_f32(Cv[r][c],Ahi[c],Bhi);                     \
            }                                                                \
        }                                                                    \
    } while(0)
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                float32x4_t Cv[NEONBF16_RN][NEONBF16_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=vdupq_n_f32(0);
                int64_t l=0;
                for (;l+KN*SGEMM_KU<=k;l+=KN*SGEMM_KU) {
#define SGEMM_BF16BF16_KU4(base)                                             \
                    SGEMM_BF16BF16_STEP(Cv, (base)+0*KN);                    \
                    SGEMM_BF16BF16_STEP(Cv, (base)+1*KN);                    \
                    SGEMM_BF16BF16_STEP(Cv, (base)+2*KN);                    \
                    SGEMM_BF16BF16_STEP(Cv, (base)+3*KN)
                    SGEMM_BF16BF16_KU4(l);
                    SGEMM_BF16BF16_KU4(l+4*KN);
                    SGEMM_BF16BF16_KU4(l+8*KN);
                    SGEMM_BF16BF16_KU4(l+12*KN);
#undef SGEMM_BF16BF16_KU4
                }
                for (;l<k;l+=KN) SGEMM_BF16BF16_STEP(Cv, l);
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++)
                    C[ldc*(jj+r)+(ii+c)]=vaddvq_f32_compat(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                float32x4_t Cv[NEONBF16_RM];
                for(int c=0;c<RM;c++) Cv[c]=vdupq_n_f32(0);
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) {
                        float32x4_t alo, ahi, blo, bhi;
                        bf16x8_to_f32x2(A+lda*(ii+c)+l, &alo, &ahi);
                        bf16x8_to_f32x2(B+ldb*jj+l, &blo, &bhi);
                        Cv[c]=vfmaq_f32(Cv[c],alo,blo);
                        Cv[c]=vfmaq_f32(Cv[c],ahi,bhi);
                    }
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=vaddvq_f32_compat(Cv[c]);
            }
        }
    }
#undef SGEMM_BF16BF16_STEP
}
#undef NEONBF16_KN
#undef NEONBF16_RM
#undef NEONBF16_RN
#undef NEONBF16_BN
#ifdef PICOLM_ARM_BF16_FMA
/* ---- BF16 native-FMA kernel (ARMv8.2-BF16 / vbfmlalbq_f32) ----
 *
 * Same tiling as sgemm_bf16_f32 above, but the weights are used as bf16 and the
 * multiply-accumulate happens in the BF16 units: 8 bf16 MACs per instruction
 * versus 4 f32 MACs (plus 2 conversion instructions per 8 weights) on the plain
 * path. The activations come from a pre-converted bf16 panel, which is what
 * makes this pay off -- see the panel notes in sgemm.h.
 *
 * Numerics: vbfmlalbq_f32 accumulates the low 4 products and vbfmlaltq_f32 the
 * high 4, both into the same fp32 accumulator pair, so the summation order
 * differs from the convert-to-f32 path (which adds them product by product).
 * The inputs are exactly representable (bf16 weights are unchanged; the panel
 * holds f32 values rounded to bf16), so the difference is fp32 rounding order.
 * matmul_batch only uses this when it has a panel, which means the results are
 * bf16-rounded activations -- that is a real (if tiny) change in the output, so
 * it is why the plain kernel remains the default for every other caller.
 */
static void sgemm_bf16_panel_bfdot(int m, int n, int k, const uint16_t *A, int lda,
                                   const uint16_t *Bbf, int ldbbf, float *C, int ldc,
                                   int ith, int nth) {
#define NEONBF16_KN 8
#define NEONBF16_RM 4
#define NEONBF16_RN 6
#define NEONBF16_BN 12
    const int64_t KN=8, RM=4, RN=6, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
#define SGEMM_BFDOT_STEP(Cv, off) do {                                        \
        bfloat16x8_t Aw[RM];                                                  \
        for(int c=0;c<RM;c++)                                                 \
            Aw[c]=vld1q_bf16((const bfloat16_t*)(A+lda*(ii+c)+(off)));        \
        for(int r=0;r<RN;r++) {                                               \
            bfloat16x8_t Bb=vld1q_bf16((const bfloat16_t*)(Bbf+ldbbf*(jj+r)+(off))); \
            for(int c=0;c<RM;c++) {                                           \
                Cv[r][c]=vbfmlalbq_f32(Cv[r][c],Aw[c],Bb);                    \
                Cv[r][c]=vbfmlaltq_f32(Cv[r][c],Aw[c],Bb);                    \
            }                                                                 \
        }                                                                     \
    } while(0)
    for (int64_t j=js;j<je;j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0;bi<BM*RM;bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0;jj<jj1;jj+=RN) {
                float32x4_t Cv[NEONBF16_RN][NEONBF16_RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=vdupq_n_f32(0);
                int64_t l=0;
                for (;l+KN*SGEMM_KU<=k;l+=KN*SGEMM_KU) {
#define SGEMM_BFDOT_KU4(base)                                             \
                    SGEMM_BFDOT_STEP(Cv, (base)+0*KN);                    \
                    SGEMM_BFDOT_STEP(Cv, (base)+1*KN);                    \
                    SGEMM_BFDOT_STEP(Cv, (base)+2*KN);                    \
                    SGEMM_BFDOT_STEP(Cv, (base)+3*KN)
                    SGEMM_BFDOT_KU4(l);
                    SGEMM_BFDOT_KU4(l+4*KN);
                    SGEMM_BFDOT_KU4(l+8*KN);
                    SGEMM_BFDOT_KU4(l+12*KN);
#undef SGEMM_BFDOT_KU4
                }
                for (;l<k;l+=KN) SGEMM_BFDOT_STEP(Cv, l);
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++)
                    C[ldc*(jj+r)+(ii+c)]=vaddvq_f32_compat(Cv[r][c]);
            }
            for (int64_t jj=jj1;jj<jj2;jj++) {
                float32x4_t Cv[NEONBF16_RM];
                for(int c=0;c<RM;c++) Cv[c]=vdupq_n_f32(0);
                for (int64_t l=0;l<k;l+=KN)
                    for(int c=0;c<RM;c++) {
                        bfloat16x8_t w=vld1q_bf16((const bfloat16_t*)(A+lda*(ii+c)+l));
                        bfloat16x8_t bb=vld1q_bf16((const bfloat16_t*)(Bbf+ldbbf*jj+l));
                        Cv[c]=vbfmlalbq_f32(Cv[c],w,bb);
                        Cv[c]=vbfmlaltq_f32(Cv[c],w,bb);
                    }
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=vaddvq_f32_compat(Cv[c]);
            }
        }
    }
#undef SGEMM_BFDOT_STEP
}
#undef NEONBF16_KN
#undef NEONBF16_RM
#undef NEONBF16_RN
#undef NEONBF16_BN
#endif /* PICOLM_ARM_BF16_FMA */
#endif /* __ARM_NEON (BF16) */

/* Done with the k-unroll factor: every arch chain above has been compiled or
 * #if'd out, and it is defined unconditionally at the top of the file. */
#undef SGEMM_KU

/* ============================================================
 * Quantized GEMM kernels (Q8_0 x Q8_0, Q4_0 x Q8_0, Q5_0 x Q8_0)
 * Port of llamafile tinyBLAS_Q0 to C.
 *
 * Semantics: C[n x m] = A^T[m x k_blocks] * B[k_blocks x n]
 * A is weights in quantized blocks (block_q8_0, block_q4_0, etc.)
 * B is pre-quantized activations in block_q8_0 format.
 * k_blocks = k / 32 (each block has 32 values).
 *
 * The sign trick: _mm256_sign_epi8(a,a) *_mm256_sign_epi8(b,a)
 * computes |a|*|b| with correct sign for signed int8 multiply
 * using unsigned multiply hardware (maddubs or dpbusd).
 * ============================================================ */

#if defined(__AVX2__)

/* Horizontal sum of __m256 -> float */
static float q8_hsum_f32(__m256 x) {
    __m128 lo = _mm256_castps256_ps128(x);
    lo = _mm_add_ps(lo, _mm256_extractf128_ps(x, 1));
    lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
    lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));
    return _mm_cvtss_f32(lo);
}

/* updot: unsigned int8 dot product -> 4x int32 -> 4x float */
static __m256 q8_updot_avx(__m256i u, __m256i s) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    __m256i res = _mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s);
#else
    __m256i res = _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(u, s));
#endif
    return _mm256_cvtepi32_ps(res);
}

/* Load 32 int8 values from block_q8_0 */
static __m256i q8_load_qs(const block_q8_0 *b) {
    return _mm256_loadu_si256((const __m256i *)b->qs);
}

/* Load 32 signed int8 values from block_q4_0 (nibble dequant, subtract 8) */
static __m256i q4_load_qs(const block_q4_0 *b) {
    __m128i x = _mm_loadu_si128((const __m128i *)b->qs);
    __m128i lo128 = _mm_and_si128(_mm_set1_epi8(15), x);
    __m128i hi128 = _mm_and_si128(_mm_set1_epi8(15), _mm_srli_epi16(x, 4));
    __m256i lo = _mm256_castsi128_si256(lo128);
    __m256i hi = _mm256_insertf128_si256(lo, hi128, 1);
    __m256i eight = _mm256_set1_epi8(8);
    return _mm256_sub_epi8(hi, eight);
}

/* Load 32 signed int8 values from block_q5_0 */
static __m256i q5_load_qs(const block_q5_0 *b) {
    __m128i x = _mm_loadu_si128((const __m128i *)b->qs);
    const uint32_t qh32 = picolm_qh_load(b->qh);
    __m128i hi_nib = _mm_and_si128(_mm_set1_epi8(15), _mm_srli_epi16(x, 4));
    __m128i lo_nib = _mm_and_si128(_mm_set1_epi8(15), x);
    __m256i lo = _mm256_castsi128_si256(lo_nib);
    __m256i xs = _mm256_insertf128_si256(lo, hi_nib, 1);
    /* Extract 5th bits from qh */
    __m256i qh256 = _mm256_set1_epi32(qh32);
    __m256i idx0 = _mm256_set_epi64x(0x0101010101010101ULL,0x0000000000000000ULL,
                                      0x0101010101010101ULL,0x0000000000000000ULL);
    __m256i idx1 = _mm256_set_epi64x(0x0303030303030303ULL,0x0202020202020202ULL,
                                      0x0303030303030303ULL,0x0202020202020202ULL);
    __m256i pat = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeULL);
    __m256i r0 = _mm256_andnot_si256(
        _mm256_cmpeq_epi8(pat, _mm256_or_si256(pat, _mm256_shuffle_epi8(qh256, idx0))),
        _mm256_set1_epi8(0x10));
    __m256i r1 = _mm256_andnot_si256(
        _mm256_cmpeq_epi8(pat, _mm256_or_si256(pat, _mm256_shuffle_epi8(qh256, idx1))),
        _mm256_set1_epi8(0x10));
    __m128i bits0 = _mm256_castsi256_si128(r0);
    __m128i bits1 = _mm256_extracti128_si256(r1, 1);
    __m256i qhbits = _mm256_insertf128_si256(
        _mm256_castsi128_si256(bits0), bits1, 1);
    /* OR nibbles with 5th bit, then subtract 16 for signed -16..15 range */
    return _mm256_sub_epi8(_mm256_or_si256(xs, qhbits), _mm256_set1_epi8(16));
}

/* Generic quantized GEMM for AVX2/AVX. RM=4 weight rows, RN=2 act rows. */
#define QGEMM_DEFINE(load_fn, blk_t)                                            \
static void sgemm_##load_fn(int m, int n, int k_blocks,                         \
                            const blk_t *A, int lda,                            \
                            const block_q8_0 *B, int ldb,                       \
                            float *C, int ldc,                                  \
                            int ith, int nth) {                                 \
    enum { RM=4, RN=2, BN=12 };                                                 \
    int64_t BM = (m >= RM*4*(int64_t)nth) ? 4 : (m%8==0) ? 2 : 1;              \
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;                     \
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);              \
    for (int64_t j=js; j<je; j++) {                                            \
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;                                     \
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;                         \
        int64_t jj1=(jb<jR)?jj2:jj0;                                           \
        for (int64_t bi=0; bi<BM*RM; bi+=RM) {                                 \
            int64_t ii=iib+bi;                                                 \
            for (int64_t jj=jj0; jj<jj1; jj+=RN) {                             \
                __m256 Cv[RN][RM];                                             \
                for (int64_t _cv_r=0; _cv_r<RN; ++_cv_r) for (int64_t _cv_c=0; _cv_c<RM; ++_cv_c) Cv[_cv_r][_cv_c] = _mm256_setzero_ps(); \
                for (int64_t l=0; l<k_blocks; ++l) {                           \
                    __m256i a0=load_fn(A+lda*(ii+0)+l);                        \
                    __m256i a1=load_fn(A+lda*(ii+1)+l);                        \
                    __m256i a2=load_fn(A+lda*(ii+2)+l);                        \
                    __m256i a3=load_fn(A+lda*(ii+3)+l);                        \
                    float da0=fp16_to_fp32(A[lda*(ii+0)+l].d);                 \
                    float da1=fp16_to_fp32(A[lda*(ii+1)+l].d);                 \
                    float da2=fp16_to_fp32(A[lda*(ii+2)+l].d);                 \
                    float da3=fp16_to_fp32(A[lda*(ii+3)+l].d);                 \
                    for (int64_t jr=0; jr<RN; ++jr) {                          \
                        __m256i b=q8_load_qs(B+ldb*(jj+jr)+l);                 \
                        float db=fp16_to_fp32(B[ldb*(jj+jr)+l].d);             \
                        Cv[jr][0]=_mm256_add_ps(Cv[jr][0],                     \
                            _mm256_mul_ps(q8_updot_avx(                         \
                                _mm256_sign_epi8(a0,a0),                       \
                                _mm256_sign_epi8(b,a0)),                       \
                                _mm256_set1_ps(da0*db)));                      \
                        Cv[jr][1]=_mm256_add_ps(Cv[jr][1],                     \
                            _mm256_mul_ps(q8_updot_avx(                         \
                                _mm256_sign_epi8(a1,a1),                       \
                                _mm256_sign_epi8(b,a1)),                       \
                                _mm256_set1_ps(da1*db)));                      \
                        Cv[jr][2]=_mm256_add_ps(Cv[jr][2],                     \
                            _mm256_mul_ps(q8_updot_avx(                         \
                                _mm256_sign_epi8(a2,a2),                       \
                                _mm256_sign_epi8(b,a2)),                       \
                                _mm256_set1_ps(da2*db)));                      \
                        Cv[jr][3]=_mm256_add_ps(Cv[jr][3],                     \
                            _mm256_mul_ps(q8_updot_avx(                         \
                                _mm256_sign_epi8(a3,a3),                       \
                                _mm256_sign_epi8(b,a3)),                       \
                                _mm256_set1_ps(da3*db)));                      \
                    }                                                           \
                }                                                               \
                for (int64_t jr=0;jr<RN;++jr)                                  \
                    for (int64_t ir=0;ir<RM;++ir)                               \
                        C[ldc*(jj+jr)+(ii+ir)]=q8_hsum_f32(Cv[jr][ir]);        \
            }                                                                   \
            for (int64_t jj=jj1; jj<jj2; ++jj) {                               \
                __m256 Cv[RM];                                                 \
                for (int64_t _cv_c=0; _cv_c<RM; ++_cv_c) Cv[_cv_c] = _mm256_setzero_ps(); \
                for (int64_t l=0; l<k_blocks; ++l) {                           \
                    __m256i a0=load_fn(A+lda*(ii+0)+l);                        \
                    __m256i a1=load_fn(A+lda*(ii+1)+l);                        \
                    __m256i a2=load_fn(A+lda*(ii+2)+l);                        \
                    __m256i a3=load_fn(A+lda*(ii+3)+l);                        \
                    float da0=fp16_to_fp32(A[lda*(ii+0)+l].d);                 \
                    float da1=fp16_to_fp32(A[lda*(ii+1)+l].d);                 \
                    float da2=fp16_to_fp32(A[lda*(ii+2)+l].d);                 \
                    float da3=fp16_to_fp32(A[lda*(ii+3)+l].d);                 \
                    __m256i b=q8_load_qs(B+ldb*jj+l);                          \
                    float db=fp16_to_fp32(B[ldb*jj+l].d);                      \
                    Cv[0]=_mm256_add_ps(Cv[0],                                 \
                        _mm256_mul_ps(q8_updot_avx(                             \
                            _mm256_sign_epi8(a0,a0),                           \
                            _mm256_sign_epi8(b,a0)),                           \
                            _mm256_set1_ps(da0*db)));                          \
                    Cv[1]=_mm256_add_ps(Cv[1],                                 \
                        _mm256_mul_ps(q8_updot_avx(                             \
                            _mm256_sign_epi8(a1,a1),                           \
                            _mm256_sign_epi8(b,a1)),                           \
                            _mm256_set1_ps(da1*db)));                          \
                    Cv[2]=_mm256_add_ps(Cv[2],                                 \
                        _mm256_mul_ps(q8_updot_avx(                             \
                            _mm256_sign_epi8(a2,a2),                           \
                            _mm256_sign_epi8(b,a2)),                           \
                            _mm256_set1_ps(da2*db)));                          \
                    Cv[3]=_mm256_add_ps(Cv[3],                                 \
                        _mm256_mul_ps(q8_updot_avx(                             \
                            _mm256_sign_epi8(a3,a3),                           \
                            _mm256_sign_epi8(b,a3)),                           \
                            _mm256_set1_ps(da3*db)));                          \
                }                                                               \
                for (int64_t ir=0;ir<RM;++ir)                                   \
                    C[ldc*jj+(ii+ir)]=q8_hsum_f32(Cv[ir]);                     \
            }                                                                   \
        }                                                                       \
    }                                                                           \
}

QGEMM_DEFINE(q8_load_qs, block_q8_0)
QGEMM_DEFINE(q4_load_qs, block_q4_0)
QGEMM_DEFINE(q5_load_qs, block_q5_0)

/* Load 32 signed int8 values from block_iq4_nl via LUT-based dequant.
 * Uses _mm_shuffle_epi8 (VPSHUFB) to do 16-entry LUT lookup in parallel.
 * VPSHUFB uses low 4 bits of each byte as index (high 4 bits irrelevant,
 * high bit 7 must be clear for valid lookup). */
static __m256i iq4nl_load_qs(const block_iq4_nl *b) {
    const __m128i iq4lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i mask4 = _mm_set1_epi8(15);
    __m128i x = _mm_loadu_si128((const __m128i *)b->qs);
    __m128i lo128 = _mm_shuffle_epi8(iq4lut, _mm_and_si128(mask4, x));
    __m128i hi128 = _mm_shuffle_epi8(iq4lut, _mm_and_si128(mask4, _mm_srli_epi16(x, 4)));
    return _mm256_insertf128_si256(_mm256_castsi128_si256(lo128), hi128, 1);
}

QGEMM_DEFINE(iq4nl_load_qs, block_iq4_nl)

#endif /* AVX2 */

/* ARM NEON / I8MM / DOTPROD path */
#if defined(__ARM_NEON)
#include <arm_neon.h>

/* Compute dot product of two Q8_0 blocks (32 values each),
 * return int32x4_t with the sum in all 4 lanes.
 * Basic NEON widen path (works on Pi 4 Cortex-A72 without DOTPROD/I8MM). */
/* NEON int8 vdot: 4 partial sums of 8 elements each.
 * Used by sgemm_q8_q8_neon d4 tiles and vec_dot_q8_0_q8_0 decode paths.
 * Total sum is exact; per-lane grouping differs from AVX2's 8x4 lanes
 * (FMA vs non-FMA means NEON cannot match AVX2 bit-exact anyway). */
static inline int32x4_t neon_vdot_32(int8x16_t a_lo, int8x16_t b_lo,
                                     int8x16_t a_hi, int8x16_t b_hi) {
    int16x8_t m0 = vmull_s8(vget_low_s8(a_lo), vget_low_s8(b_lo));
    int16x8_t m1 = vmull_high_s8(a_lo, b_lo);
    int16x8_t m2 = vmull_s8(vget_low_s8(a_hi), vget_low_s8(b_hi));
    int16x8_t m3 = vmull_high_s8(a_hi, b_hi);
    int32x4_t s = vaddq_s32(vpaddlq_s16(m0), vpaddlq_s16(m1));
    s = vaddq_s32(s, vaddq_s32(vpaddlq_s16(m2), vpaddlq_s16(m3)));
    return s;
}

/* Scaled accumulation: C += dot(a,b) * scale. */
static inline float32x4_t neon_vdot_accum(float32x4_t C,
    int8x16_t a_lo, int8x16_t b_lo, int8x16_t a_hi, int8x16_t b_hi,
    float32x4_t scale) {
    int32x4_t s = neon_vdot_32(a_lo, b_lo, a_hi, b_hi);
    return vmlaq_f32(C, vcvtq_f32_s32(s), scale);
}

/* Horizontal sum of 4 float32 lanes.
 * NEON pairwise: (v[0]+v[1]) + (v[2]+v[3]).
 * AVX2 hsum_sse: (v[0]+v[2]) + (v[1]+v[3]).
 * Difference is negligible (< 1 ulp) for accumulated dot products. */
static inline float neon_hsum_f32(float32x4_t v) {
    return vaddvq_f32(v);
}

/* Horizontal sum for I8MM smmla accumulators: only lanes 0+3 are valid dot products.
 * vmmlaq_s32 (smmla) is a 2x2 matrix multiply: [dot_lo, cross, cross, dot_hi].
 * Lanes 1 and 2 are cross terms and must be excluded. */
static inline float neon_hsum_i8mm_f32(float32x4_t v) {
    return vgetq_lane_f32(v, 0) + vgetq_lane_f32(v, 3);
}

/* ARM NEON Q8_0 x Q8_0 GEMM.
 *
 * TODO: UNTESTED IN PRACTICE. Wired in picolm_sgemm (Btype=Q8_0, Atype=Q8_0) but
 * Q8_0 weights are rare in production models. The delta path (sgemm_neon_q8_qs_d4)
 * is used instead by tensor.c's default dispatch. Would need a Q8_0 weight model
 * to verify correctness and performance. */
static void sgemm_q8_q8_neon(int m, int n, int k_blocks,
                              const block_q8_0 *A, int lda,
                              const block_q8_0 *B, int ldb,
                              float *C, int ldc,
                              int ith, int nth) {
    const int64_t RM=4, RN=3, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js; j<je; j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0; bi<BM*RM; bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0; jj<jj1; jj+=RN) {
                float32x4_t Cv[RN][RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=vdupq_n_f32(0);
                for (int64_t l=0; l<k_blocks; ++l) {
                    for (int64_t jr=0; jr<RN; ++jr) {
                        const block_q8_0 *br=B+ldb*(jj+jr)+l;
                        float32x4_t dr=vdupq_n_f32(fp16_to_fp32(br->d));
                        int8x16_t blo=vld1q_s8(br->qs);
                        int8x16_t bhi=vld1q_s8(br->qs+16);
                        for (int64_t ir=0; ir<RM; ++ir) {
                            const block_q8_0 *ar=A+lda*(ii+ir)+l;
                            float32x4_t scale=vmulq_n_f32(dr,fp16_to_fp32(ar->d));
                            int8x16_t alo=vld1q_s8(ar->qs);
                            int8x16_t ahi=vld1q_s8(ar->qs+16);
#if defined(__ARM_FEATURE_MATMUL_INT8)
                            float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                                vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),alo,blo),ahi,bhi)),scale);
#else
                            float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                                neon_vdot_32(alo,blo,ahi,bhi)),scale);
#endif
                            Cv[jr][ir]=vaddq_f32(Cv[jr][ir],s);
                        }
                    }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++)
                    C[ldc*(jj+r)+(ii+c)]=neon_hsum_i8mm_f32(Cv[r][c]);
            }
            for (int64_t jj=jj1; jj<jj2; ++jj) {
                float32x4_t Cv[RM];
                for(int c=0;c<RM;c++) Cv[c]=vdupq_n_f32(0);
                for (int64_t l=0; l<k_blocks; ++l) {
                    const block_q8_0 *br=B+ldb*jj+l;
                    float32x4_t dr=vdupq_n_f32(fp16_to_fp32(br->d));
                    int8x16_t blo=vld1q_s8(br->qs);
                    int8x16_t bhi=vld1q_s8(br->qs+16);
                    for (int64_t ir=0; ir<RM; ++ir) {
                        const block_q8_0 *ar=A+lda*(ii+ir)+l;
                        float32x4_t scale=vmulq_n_f32(dr,fp16_to_fp32(ar->d));
                        int8x16_t alo=vld1q_s8(ar->qs);
                        int8x16_t ahi=vld1q_s8(ar->qs+16);
#if defined(__ARM_FEATURE_MATMUL_INT8)
                        float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                            vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),alo,blo),ahi,bhi)),scale);
#else
                        float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                            neon_vdot_32(alo,blo,ahi,bhi)),scale);
#endif
                        Cv[ir]=vaddq_f32(Cv[ir],s);
                    }
                }
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=neon_hsum_i8mm_f32(Cv[c]);
            }
        }
    }
}

/* ARM NEON Q4_0 x Q8_0 GEMM (tinyBLAS_Q0_ARM port from llama.cpp) */
static void sgemm_q4_q8_neon(int m, int n, int k_blocks,
                              const block_q4_0 *A, int lda,
                              const block_q8_0 *B, int ldb,
                              float *C, int ldc, int ith, int nth);
/* ARM NEON Q5_0 x Q8_0 GEMM */
static void sgemm_q5_q8_neon(int m, int n, int k_blocks,
                              const block_q5_0 *A, int lda,
                              const block_q8_0 *B, int ldb,
                              float *C, int ldc, int ith, int nth);
#endif /* ARM_NEON */

/* ============================================================
 * ARM NEON QGEMM with pre-converted activation deltas (picolm_sgemm_d)
 * Uses vdotq_s32 (DOTPROD, available on Cortex-A72 Pi 4) or
 * vmmlaq_s32 (I8MM) if available.
 * Tile structure mirrors the AVX2 QGEMM_D_IMPL/D4_IMPL exactly.
 * ============================================================ */
/* Helper to get fp16 delta pointer from any block type */
#define QG_D_PTR(b) ((const uint16_t*)&(b)->d)

#if defined(__ARM_NEON)

/* NEON tile: 4 weight rows x 2 activation rows.
 * B_d is pre-converted float32 delta array.
 * A weights have fp16 deltas read from block, converted in-kernel. */
#define NEON_QGEMM_TILE_4x2(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks) do { \
    float32x4_t Cv[2][4]; /* 4-lane accumulators matching AVX2 */            \
    for (int r=0;r<2;r++) for (int c=0;c<4;c++) Cv[r][c]=vdupq_n_f32(0);     \
    for (int64_t l = 0; l < (k_blocks); ++l) {                                \
        float tmp_da[4];                                                               tmp_da[0] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+0)+l));                    tmp_da[1] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+1)+l));                    tmp_da[2] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+2)+l));                    tmp_da[3] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+3)+l));            \
        int8x16_t a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;    \
        load_qs_fn((A)+(lda)*((ii)+0)+l, &a0_lo, &a0_hi);                     \
        load_qs_fn((A)+(lda)*((ii)+1)+l, &a1_lo, &a1_hi);                     \
        load_qs_fn((A)+(lda)*((ii)+2)+l, &a2_lo, &a2_hi);                     \
        load_qs_fn((A)+(lda)*((ii)+3)+l, &a3_lo, &a3_hi);                     \
        int8x16_t b0_lo, b0_hi, b1_lo, b1_hi;                                 \
        neon_q8_qs((B) + (ldb)*((jj)+0) + l, &b0_lo, &b0_hi);                 \
        neon_q8_qs((B) + (ldb)*((jj)+1) + l, &b1_lo, &b1_hi);                 \
        float32x4_t db0 = vld1q_dup_f32((B_d)+(ldb_d)*((jj)+0) + l);          \
        float32x4_t db1 = vld1q_dup_f32((B_d)+(ldb_d)*((jj)+1) + l);          \
        float32x4_t scale0[4], scale1[4];                                      \
        scale0[0] = vmulq_n_f32(db0, tmp_da[0]); scale0[1] = vmulq_n_f32(db0, tmp_da[1]); \
        scale0[2] = vmulq_n_f32(db0, tmp_da[2]); scale0[3] = vmulq_n_f32(db0, tmp_da[3]); \
        scale1[0] = vmulq_n_f32(db1, tmp_da[0]); scale1[1] = vmulq_n_f32(db1, tmp_da[1]); \
        scale1[2] = vmulq_n_f32(db1, tmp_da[2]); scale1[3] = vmulq_n_f32(db1, tmp_da[3]); \
        Cv[0][0]=neon_vdot_accum(Cv[0][0], a0_lo, b0_lo, a0_hi, b0_hi, scale0[0]); \
        Cv[0][1]=neon_vdot_accum(Cv[0][1], a1_lo, b0_lo, a1_hi, b0_hi, scale0[1]); \
        Cv[0][2]=neon_vdot_accum(Cv[0][2], a2_lo, b0_lo, a2_hi, b0_hi, scale0[2]); \
        Cv[0][3]=neon_vdot_accum(Cv[0][3], a3_lo, b0_lo, a3_hi, b0_hi, scale0[3]); \
        Cv[1][0]=neon_vdot_accum(Cv[1][0], a0_lo, b1_lo, a0_hi, b1_hi, scale1[0]); \
        Cv[1][1]=neon_vdot_accum(Cv[1][1], a1_lo, b1_lo, a1_hi, b1_hi, scale1[1]); \
        Cv[1][2]=neon_vdot_accum(Cv[1][2], a2_lo, b1_lo, a2_hi, b1_hi, scale1[2]); \
        Cv[1][3]=neon_vdot_accum(Cv[1][3], a3_lo, b1_lo, a3_hi, b1_hi, scale1[3]); \
    }                                                                          \
    for (int64_t jr=0;jr<2;++jr)                                               \
        for (int64_t ir=0;ir<4;++ir)                                           \
            (C)[(ldc)*((jj)+jr)+((ii)+ir)] = neon_hsum_f32(Cv[jr][ir]);       \
} while (0)

/* NEON tile: 4 weight rows x 4 activation rows */
#define NEON_QGEMM_TILE_4x4(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks) do { \
    float32x4_t Cv[4][4]; /* 4-lane accumulators matching AVX2 */               \
    for (int r=0;r<4;r++) for (int c=0;c<4;c++) Cv[r][c]=vdupq_n_f32(0);       \
    for (int64_t l = 0; l < (k_blocks); ++l) {                                \
        float tmp_da[4];                                                       \
        tmp_da[0] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+0)+l));            \
        tmp_da[1] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+1)+l));            \
        tmp_da[2] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+2)+l));            \
        tmp_da[3] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+3)+l));            \
        int8x16_t a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;    \
        load_qs_fn((A)+(lda)*((ii)+0)+l, &a0_lo, &a0_hi);                     \
        load_qs_fn((A)+(lda)*((ii)+1)+l, &a1_lo, &a1_hi);                     \
        load_qs_fn((A)+(lda)*((ii)+2)+l, &a2_lo, &a2_hi);                     \
        load_qs_fn((A)+(lda)*((ii)+3)+l, &a3_lo, &a3_hi);                     \
        for (int64_t jr=0; jr<4; ++jr) {                                      \
            int8x16_t b_lo, b_hi;                                              \
            neon_q8_qs((B) + (ldb)*((jj)+jr) + l, &b_lo, &b_hi);              \
            float32x4_t db = vld1q_dup_f32((B_d)+(ldb_d)*((jj)+jr) + l);      \
            float32x4_t sc[4];                                                  \
            sc[0]=vmulq_n_f32(db,tmp_da[0]); sc[1]=vmulq_n_f32(db,tmp_da[1]); \
            sc[2]=vmulq_n_f32(db,tmp_da[2]); sc[3]=vmulq_n_f32(db,tmp_da[3]); \
            Cv[jr][0]=neon_vdot_accum(Cv[jr][0], a0_lo, b_lo, a0_hi, b_hi, sc[0]); \
            Cv[jr][1]=neon_vdot_accum(Cv[jr][1], a1_lo, b_lo, a1_hi, b_hi, sc[1]); \
            Cv[jr][2]=neon_vdot_accum(Cv[jr][2], a2_lo, b_lo, a2_hi, b_hi, sc[2]); \
            Cv[jr][3]=neon_vdot_accum(Cv[jr][3], a3_lo, b_lo, a3_hi, b_hi, sc[3]); \
        }                                                                      \
    }                                                                          \
    for (int64_t jr=0;jr<4;++jr)                                               \
        for (int64_t ir=0;ir<4;++ir)                                           \
            (C)[(ldc)*((jj)+jr)+((ii)+ir)] = neon_hsum_f32(Cv[jr][ir]);       \
} while (0)

/* NEON tile: 4 weight rows x N activation rows (N=1..3 tail) */
#define NEON_QGEMM_TILE_4xN(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, n_tail, k_blocks) do { \
    float32x4_t Cv[4][4]; /* 4-lane accumulators matching AVX2 */               \
    for (int jr=0;jr<(n_tail);jr++) for (int c=0;c<4;c++) Cv[jr][c]=vdupq_n_f32(0); \
    for (int64_t l = 0; l < (k_blocks); ++l) {                                \
        float tmp_da[4];                                                       \
        tmp_da[0] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+0)+l));            \
        tmp_da[1] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+1)+l));            \
        tmp_da[2] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+2)+l));            \
        tmp_da[3] = fp16_to_fp32(*QG_D_PTR((A)+(lda)*((ii)+3)+l));            \
        int8x16_t a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;    \
        load_qs_fn((A)+(lda)*((ii)+0)+l, &a0_lo, &a0_hi);                     \
        load_qs_fn((A)+(lda)*((ii)+1)+l, &a1_lo, &a1_hi);                     \
        load_qs_fn((A)+(lda)*((ii)+2)+l, &a2_lo, &a2_hi);                     \
        load_qs_fn((A)+(lda)*((ii)+3)+l, &a3_lo, &a3_hi);                     \
        for (int64_t jr=0; jr<(n_tail); ++jr) {                               \
            int8x16_t b_lo, b_hi;                                              \
            neon_q8_qs((B) + (ldb)*((jj)+jr) + l, &b_lo, &b_hi);              \
            float32x4_t db = vld1q_dup_f32((B_d)+(ldb_d)*((jj)+jr) + l);      \
            float32x4_t sc[4];                                                  \
            sc[0]=vmulq_n_f32(db,tmp_da[0]); sc[1]=vmulq_n_f32(db,tmp_da[1]); \
            sc[2]=vmulq_n_f32(db,tmp_da[2]); sc[3]=vmulq_n_f32(db,tmp_da[3]); \
            Cv[jr][0]=neon_vdot_accum(Cv[jr][0], a0_lo, b_lo, a0_hi, b_hi, sc[0]); \
            Cv[jr][1]=neon_vdot_accum(Cv[jr][1], a1_lo, b_lo, a1_hi, b_hi, sc[1]); \
            Cv[jr][2]=neon_vdot_accum(Cv[jr][2], a2_lo, b_lo, a2_hi, b_hi, sc[2]); \
            Cv[jr][3]=neon_vdot_accum(Cv[jr][3], a3_lo, b_lo, a3_hi, b_hi, sc[3]); \
        }                                                                      \
    }                                                                          \
    for (int64_t jr=0;jr<(n_tail);++jr)                                        \
        for (int64_t ir=0;ir<4;++ir)                                           \
            (C)[(ldc)*((jj)+jr)+((ii)+ir)] = neon_hsum_f32(Cv[jr][ir]);       \
} while (0)

/* NEON scalar cell: 1 weight row x 1 activation row (m%4 tail) */
#define NEON_QGEMM_CELL_1x1(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks) do { \
    float32x4_t acc = vdupq_n_f32(0);                                          \
    for (int64_t l = 0; l < (k_blocks); ++l) {                                 \
        float da = fp16_to_fp32(*QG_D_PTR((A)+(lda)*(ii)+l));                  \
        float db = (B_d)[(ldb_d)*(jj) + l];                                    \
        int8x16_t a_lo, a_hi, b_lo, b_hi;                                      \
        load_qs_fn((A)+(lda)*(ii)+l, &a_lo, &a_hi);                            \
        neon_q8_qs((B) + (ldb)*(jj) + l, &b_lo, &b_hi);                        \
        float32x4_t scale = vdupq_n_f32(db*da);                                \
        acc = neon_vdot_accum(acc, a_lo, b_lo, a_hi, b_hi, scale);            \
    }                                                                          \
    (C)[(ldc)*(jj)+(ii)] = neon_hsum_f32(acc);                                 \
} while (0)

/* NEON load helpers: split a block into lo/hi int8x16 halves */
static inline void neon_q8_qs(const block_q8_0 *b, int8x16_t *lo, int8x16_t *hi) {
    *lo = vld1q_s8(b->qs);
    *hi = vld1q_s8(b->qs + 16);
}

static inline void neon_q4_qs(const block_q4_0 *b, int8x16_t *lo, int8x16_t *hi) {
    uint8x16_t x = vld1q_u8(b->qs);
    *lo = vsubq_s8(vreinterpretq_s8_u8(vandq_u8(x, vdupq_n_u8(0x0f))), vdupq_n_s8(8));
    *hi = vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(x, 4)), vdupq_n_s8(8));
}

static inline void neon_q5_qs(const block_q5_0 *b, int8x16_t *lo, int8x16_t *hi) {
    uint8x16_t x = vld1q_u8(b->qs);
    uint8x16_t lo4 = vandq_u8(x, vdupq_n_u8(0x0f));
    uint8x16_t hi4 = vshrq_n_u8(x, 4);
    uint8x8_t qh = vld1_u8(b->qh);
    uint8x8_t qh0 = vdup_n_u8(vget_lane_u8(qh, 0));
    uint8x8_t qh1 = vdup_n_u8(vget_lane_u8(qh, 1));
    uint8x8_t qh2 = vdup_n_u8(vget_lane_u8(qh, 2));
    uint8x8_t qh3 = vdup_n_u8(vget_lane_u8(qh, 3));
    static const uint8_t bitidx[8] __attribute__((aligned(16))) = {0,1,2,3,4,5,6,7};
    uint8x8_t sh = vld1_u8(bitidx);
    int8x8_t shs = vreinterpret_s8_u8(sh);
    uint8x8_t b0 = vand_u8(vshl_u8(qh0, vneg_s8(shs)), vdup_n_u8(1));
    uint8x8_t b1 = vand_u8(vshl_u8(qh1, vneg_s8(shs)), vdup_n_u8(1));
    uint8x8_t b2 = vand_u8(vshl_u8(qh2, vneg_s8(shs)), vdup_n_u8(1));
    uint8x8_t b3 = vand_u8(vshl_u8(qh3, vneg_s8(shs)), vdup_n_u8(1));
    b0 = vshl_n_u8(b0, 4); b1 = vshl_n_u8(b1, 4);
    b2 = vshl_n_u8(b2, 4); b3 = vshl_n_u8(b3, 4);
    uint8x16_t bit_lo = vcombine_u8(b0, b1);
    uint8x16_t bit_hi = vcombine_u8(b2, b3);
    lo4 = vorrq_u8(lo4, bit_lo);
    hi4 = vorrq_u8(hi4, bit_hi);
    *lo = vsubq_s8(vreinterpretq_s8_u8(lo4), vdupq_n_s8(16));
    *hi = vsubq_s8(vreinterpretq_s8_u8(hi4), vdupq_n_s8(16));
}

/* NEON IQ4_NL dequant: LUT-based via vqtbl1q_u8.
 * Returns 32 dequantized int8 values as two int8x16_t registers.
 * Must mask low nibble before vqtbl1q_u8 (unlike x86 VPSHUFB). */
static inline void neon_iq4nl_qs(const block_iq4_nl *b, int8x16_t *lo, int8x16_t *hi) {
    const uint8x16_t iq4lut = vld1q_u8((const uint8_t *)kvalues_iq4nl);
    uint8x16_t x = vld1q_u8(b->qs);
    uint8x16_t xlo = vandq_u8(x, vdupq_n_u8(0x0F));
    uint8x16_t xhi = vshrq_n_u8(x, 4);
    *lo = vreinterpretq_s8_u8(vqtbl1q_u8(iq4lut, xlo));
    *hi = vreinterpretq_s8_u8(vqtbl1q_u8(iq4lut, xhi));
}

/* NEON QGEMM D implementation: 4x2 tiles (mirrors AVX2 QGEMM_D_IMPL) */
#define NEON_QGEMM_D_IMPL(load_qs_fn, blk_t)                                    \
static void sgemm_##load_qs_fn##_d(int m, int n, int k_blocks,                  \
                                   const blk_t *A, int lda,                     \
                                   const block_q8_0 *B, int ldb,                \
                                   const float *B_d, int ldb_d,                 \
                                   float *C, int ldc,                           \
                                   int ith, int nth) {                          \
    int64_t ytiles = m / 4;                                                     \
    int64_t xtiles = n / 2;                                                     \
    int64_t n_tail = n - xtiles * 2;                                            \
    { int64_t xtiles_ext = xtiles + (n_tail > 0 ? 1 : 0);                       \
      int64_t tiles = ytiles * xtiles_ext;                                      \
      if (tiles > 0) {                                                          \
          int64_t duty = (tiles + nth - 1) / nth;                               \
          int64_t start = duty * ith;                                           \
          int64_t end = start + duty;                                           \
          if (end > tiles) end = tiles;                                         \
          for (int64_t job = start; job < end; ++job) {                         \
              int64_t ii = (job / xtiles_ext) * 4;                              \
              int64_t xt = job % xtiles_ext;                                    \
              if (xt < xtiles) {                                                \
                  NEON_QGEMM_TILE_4x2(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, \
                                      C, ldc, ii, xt * 2, k_blocks);             \
              } else {                                                          \
                  NEON_QGEMM_TILE_4xN(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, \
                                      C, ldc, ii, xtiles * 2, n_tail, k_blocks); \
              }                                                                 \
          }                                                                     \
      }                                                                         \
    }                                                                           \
    if (ith == 0) {                                                             \
        for (int64_t ii = ytiles * 4; ii < m; ++ii) {                           \
            for (int64_t jj = 0; jj < n; ++jj) {                                \
                NEON_QGEMM_CELL_1x1(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, \
                                    C, ldc, ii, jj, k_blocks);                   \
            }                                                                   \
        }                                                                       \
    }                                                                           \
}

NEON_QGEMM_D_IMPL(neon_q8_qs, block_q8_0)
NEON_QGEMM_D_IMPL(neon_q4_qs, block_q4_0)
NEON_QGEMM_D_IMPL(neon_q5_qs, block_q5_0)
NEON_QGEMM_D_IMPL(neon_iq4nl_qs, block_iq4_nl)

/* NEON QGEMM D4 implementation: 4x4 tiles */
#define NEON_QGEMM_D4_IMPL(load_qs_fn, blk_t)                                  \
static void sgemm_##load_qs_fn##_d4(int m, int n, int k_blocks,                \
                                    const blk_t *A, int lda,                    \
                                    const block_q8_0 *B, int ldb,               \
                                    const float *B_d, int ldb_d,                \
                                    float *C, int ldc,                          \
                                    int ith, int nth) {                         \
    int64_t ytiles = m / 4;                                                     \
    int64_t xtiles = n / 4;                                                     \
    int64_t n_tail = n - xtiles * 4;                                            \
    { int64_t xtiles_ext = xtiles + (n_tail > 0 ? 1 : 0);                       \
      int64_t tiles = ytiles * xtiles_ext;                                      \
      if (tiles > 0) {                                                          \
          int64_t duty = (tiles + nth - 1) / nth;                               \
          int64_t start = duty * ith;                                           \
          int64_t end = start + duty;                                           \
          if (end > tiles) end = tiles;                                         \
          for (int64_t job = start; job < end; ++job) {                         \
              int64_t ii = (job / xtiles_ext) * 4;                              \
              int64_t xt = job % xtiles_ext;                                    \
              if (xt < xtiles) {                                                \
                  NEON_QGEMM_TILE_4x4(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, \
                                      C, ldc, ii, xt * 4, k_blocks);             \
              } else {                                                          \
                  NEON_QGEMM_TILE_4xN(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, \
                                      C, ldc, ii, xtiles * 4, n_tail, k_blocks); \
              }                                                                 \
          }                                                                     \
      }                                                                         \
    }                                                                           \
    if (ith == 0) {                                                             \
        for (int64_t ii = ytiles * 4; ii < m; ++ii) {                           \
            for (int64_t jj = 0; jj < n; ++jj) {                                \
                NEON_QGEMM_CELL_1x1(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, \
                                    C, ldc, ii, jj, k_blocks);                   \
            }                                                                   \
        }                                                                       \
    }                                                                           \
}

NEON_QGEMM_D4_IMPL(neon_q8_qs, block_q8_0)
NEON_QGEMM_D4_IMPL(neon_q4_qs, block_q4_0)
NEON_QGEMM_D4_IMPL(neon_q5_qs, block_q5_0)
NEON_QGEMM_D4_IMPL(neon_iq4nl_qs, block_iq4_nl)

/* ARM NEON Q4_0 x Q8_0 GEMM (tinyBLAS_Q0_ARM<block_q4_0> port from llama.cpp).
 *
 * TODO: SLOWER than delta path. 3x4 tiles with inline fp16->fp32 delta conversion.
 * Benchmarks: Q4_0 132ms/layer vs 98ms/layer for sgemm_neon_q4_qs_d4 (delta, 4x4 tiles).
 * Q5_0 163ms/layer vs 110ms/layer. Only reachable via picolm_sgemm(Btype=Q8_0) which
 * tensor.c only calls when PICOLM_NEON_Q4=nondelta. Not called by default.
 * The fp16->fp32 conversion inside the inner loop is the bottleneck on basic NEON.
 * On I8MM devices (vmmlaq_s32), this may be competitive -- needs verification. */
static void sgemm_q4_q8_neon(int m, int n, int k_blocks,
                              const block_q4_0 *A, int lda,
                              const block_q8_0 *B, int ldb,
                              float *C, int ldc, int ith, int nth) {
    const int64_t RM=4, RN=3, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js; j<je; j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0; bi<BM*RM; bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0; jj<jj1; jj+=RN) {
                float32x4_t Cv[RN][RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=vdupq_n_f32(0);
                for (int64_t l=0; l<k_blocks; ++l) {
                    for (int64_t jr=0; jr<RN; ++jr) {
                        const block_q8_0 *br=B+ldb*(jj+jr)+l;
                        float32x4_t dr=vdupq_n_f32(fp16_to_fp32(br->d));
                        int8x16_t blo=vld1q_s8(br->qs), bhi=vld1q_s8(br->qs+16);
                        for (int64_t ir=0; ir<RM; ++ir) {
                            const block_q4_0 *ar=(const block_q4_0*)A+lda*(ii+ir)+l;
                            float32x4_t scale=vmulq_n_f32(dr,fp16_to_fp32(ar->d));
                            int8x16_t alo, ahi; neon_q4_qs(ar, &alo, &ahi);
#if defined(__ARM_FEATURE_MATMUL_INT8)
                            float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                                vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),alo,blo),ahi,bhi)),scale);
#else
                            float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                                neon_vdot_32(alo,blo,ahi,bhi)),scale);
#endif
                            Cv[jr][ir]=vaddq_f32(Cv[jr][ir],s);
                        }
                    }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++)
                    C[ldc*(jj+r)+(ii+c)]=neon_hsum_i8mm_f32(Cv[r][c]);
            }
            for (int64_t jj=jj1; jj<jj2; ++jj) {
                float32x4_t Cv[RM];
                for(int c=0;c<RM;c++) Cv[c]=vdupq_n_f32(0);
                for (int64_t l=0; l<k_blocks; ++l) {
                    const block_q8_0 *br=B+ldb*jj+l;
                    float32x4_t dr=vdupq_n_f32(fp16_to_fp32(br->d));
                    int8x16_t blo=vld1q_s8(br->qs), bhi=vld1q_s8(br->qs+16);
                    for (int64_t ir=0; ir<RM; ++ir) {
                        const block_q4_0 *ar=(const block_q4_0*)A+lda*(ii+ir)+l;
                        float32x4_t scale=vmulq_n_f32(dr,fp16_to_fp32(ar->d));
                        int8x16_t alo, ahi; neon_q4_qs(ar, &alo, &ahi);
#if defined(__ARM_FEATURE_MATMUL_INT8)
                        float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                            vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),alo,blo),ahi,bhi)),scale);
#else
                        float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                            neon_vdot_32(alo,blo,ahi,bhi)),scale);
#endif
                        Cv[ir]=vaddq_f32(Cv[ir],s);
                    }
                }
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=neon_hsum_i8mm_f32(Cv[c]);
            }
        }
    }
}

/* ARM NEON Q4_0 x Q8_0 GEMM with pre-converted activation deltas.
 * 4x4 tiled kernel: same structure as the _d4 delta path but called
 * from the non-delta dispatch (picolm_sgemm). Accepts B_d (F32 deltas)
 * extracted from Q8_0 blocks by the caller, avoiding fp16->fp32 conversion
 * in the inner loop. This is the optimization target for basic NEON.
 * On I8MM devices, vmmlaq_s32 path is used instead of widen.
 */
#if 0 /* dead code: never called by any dispatch path */
static void sgemm_q4_q8_d4_neon(int m, int n, int k_blocks,
                                 const block_q4_0 *A, int lda,
                                 const block_q8_0 *B, int ldb,
                                 const float *B_d, int ldb_d,
                                 float *C, int ldc, int ith, int nth) {
    int64_t ytiles = m / 4;
    int64_t xtiles = n / 4;
    int64_t n_tail = n - xtiles * 4;
    {
        int64_t xtiles_ext = xtiles + (n_tail > 0 ? 1 : 0);
        int64_t tiles = ytiles * xtiles_ext;
        if (tiles > 0) {
            int64_t duty = (tiles + nth - 1) / nth;
            int64_t start = duty * ith;
            int64_t end = start + duty;
            if (end > tiles) end = tiles;
            for (int64_t job = start; job < end; ++job) {
                int64_t ii = (job / xtiles_ext) * 4;
                int64_t xt = job % xtiles_ext;
                if (xt < xtiles) {
                    /* 4x4 tile */
                    float32x4_t Cv[4][4];
                    for (int r=0;r<4;r++) for (int c=0;c<4;c++) Cv[r][c]=vdupq_n_f32(0);
                    int64_t jj = xt * 4;
                    for (int64_t l = 0; l < k_blocks; ++l) {
                        float tmp_da[4];
                        tmp_da[0] = fp16_to_fp32(A[lda*(ii+0)+l].d);
                        tmp_da[1] = fp16_to_fp32(A[lda*(ii+1)+l].d);
                        tmp_da[2] = fp16_to_fp32(A[lda*(ii+2)+l].d);
                        tmp_da[3] = fp16_to_fp32(A[lda*(ii+3)+l].d);
                        int8x16_t a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
                        neon_q4_qs(&A[lda*(ii+0)+l], &a0_lo, &a0_hi);
                        neon_q4_qs(&A[lda*(ii+1)+l], &a1_lo, &a1_hi);
                        neon_q4_qs(&A[lda*(ii+2)+l], &a2_lo, &a2_hi);
                        neon_q4_qs(&A[lda*(ii+3)+l], &a3_lo, &a3_hi);
                        for (int64_t jr=0; jr<4; ++jr) {
                            const block_q8_0 *br = B + ldb*(jj+jr) + l;
                            float32x4_t db = vld1q_dup_f32(B_d + ldb_d*(jj+jr) + l);
                            int8x16_t blo = vld1q_s8(br->qs), bhi = vld1q_s8(br->qs+16);
                            float32x4_t sc[4];
                            sc[0]=vmulq_n_f32(db,tmp_da[0]); sc[1]=vmulq_n_f32(db,tmp_da[1]);
                            sc[2]=vmulq_n_f32(db,tmp_da[2]); sc[3]=vmulq_n_f32(db,tmp_da[3]);
#if defined(__ARM_FEATURE_MATMUL_INT8)
                            Cv[jr][0] = vmlaq_f32(Cv[jr][0], vcvtq_f32_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),a0_lo,blo),a0_hi,bhi)), sc[0]);
                            Cv[jr][1] = vmlaq_f32(Cv[jr][1], vcvtq_f32_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),a1_lo,blo),a1_hi,bhi)), sc[1]);
                            Cv[jr][2] = vmlaq_f32(Cv[jr][2], vcvtq_f32_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),a2_lo,blo),a2_hi,bhi)), sc[2]);
                            Cv[jr][3] = vmlaq_f32(Cv[jr][3], vcvtq_f32_s32(vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),a3_lo,blo),a3_hi,bhi)), sc[3]);
#else
                            Cv[jr][0] = neon_vdot_accum(Cv[jr][0], a0_lo, blo, a0_hi, bhi, sc[0]);
                            Cv[jr][1] = neon_vdot_accum(Cv[jr][1], a1_lo, blo, a1_hi, bhi, sc[1]);
                            Cv[jr][2] = neon_vdot_accum(Cv[jr][2], a2_lo, blo, a2_hi, bhi, sc[2]);
                            Cv[jr][3] = neon_vdot_accum(Cv[jr][3], a3_lo, blo, a3_hi, bhi, sc[3]);
#endif
                        }
                    }
                    for (int64_t jr=0; jr<4; ++jr)
                        for (int64_t ir=0; ir<4; ++ir)
                            C[ldc*(jj+jr)+(ii+ir)] = neon_hsum_f32(Cv[jr][ir]);
                } else {
                    /* 4xN tail tile */
                    float32x4_t Cv[n_tail][4];
                    for (int r=0;r<n_tail;r++) for (int c=0;c<4;c++) Cv[r][c]=vdupq_n_f32(0);
                    int64_t jj = xtiles * 4;
                    for (int64_t l = 0; l < k_blocks; ++l) {
                        float tmp_da[4];
                        tmp_da[0] = fp16_to_fp32(A[lda*(ii+0)+l].d);
                        tmp_da[1] = fp16_to_fp32(A[lda*(ii+1)+l].d);
                        tmp_da[2] = fp16_to_fp32(A[lda*(ii+2)+l].d);
                        tmp_da[3] = fp16_to_fp32(A[lda*(ii+3)+l].d);
                        int8x16_t a0_lo, a0_hi, a1_lo, a1_hi, a2_lo, a2_hi, a3_lo, a3_hi;
                        neon_q4_qs(&A[lda*(ii+0)+l], &a0_lo, &a0_hi);
                        neon_q4_qs(&A[lda*(ii+1)+l], &a1_lo, &a1_hi);
                        neon_q4_qs(&A[lda*(ii+2)+l], &a2_lo, &a2_hi);
                        neon_q4_qs(&A[lda*(ii+3)+l], &a3_lo, &a3_hi);
                        for (int64_t jr=0; jr<n_tail; ++jr) {
                            const block_q8_0 *br = B + ldb*(jj+jr) + l;
                            float32x4_t db = vld1q_dup_f32(B_d + ldb_d*(jj+jr) + l);
                            int8x16_t blo = vld1q_s8(br->qs), bhi = vld1q_s8(br->qs+16);
                            float32x4_t sc[4];
                            sc[0]=vmulq_n_f32(db,tmp_da[0]); sc[1]=vmulq_n_f32(db,tmp_da[1]);
                            sc[2]=vmulq_n_f32(db,tmp_da[2]); sc[3]=vmulq_n_f32(db,tmp_da[3]);
                            Cv[jr][0] = neon_vdot_accum(Cv[jr][0], a0_lo, blo, a0_hi, bhi, sc[0]);
                            Cv[jr][1] = neon_vdot_accum(Cv[jr][1], a1_lo, blo, a1_hi, bhi, sc[1]);
                            Cv[jr][2] = neon_vdot_accum(Cv[jr][2], a2_lo, blo, a2_hi, bhi, sc[2]);
                            Cv[jr][3] = neon_vdot_accum(Cv[jr][3], a3_lo, blo, a3_hi, bhi, sc[3]);
                        }
                    }
                    for (int64_t jr=0; jr<n_tail; ++jr)
                        for (int64_t ir=0; ir<4; ++ir)
                            C[ldc*(jj+jr)+(ii+ir)] = neon_hsum_f32(Cv[jr][ir]);
                }
            }
        }
    }
    /* Remainder rows (m % 4) */
    if (ith == 0) {
        for (int64_t ii = ytiles*4; ii < m; ++ii) {
            for (int64_t jj = 0; jj < n; ++jj) {
                float32x4_t acc = vdupq_n_f32(0);
                for (int64_t l=0; l<k_blocks; ++l) {
                    const block_q4_0 *ar = &A[lda*ii+l];
                    const block_q8_0 *br = B + ldb*jj + l;
                    float32x4_t scale = vmulq_n_f32(
                        vdupq_n_f32(fp16_to_fp32(br->d)),
                        fp16_to_fp32(ar->d));
                    int8x16_t alo, ahi; neon_q4_qs(ar, &alo, &ahi);
                    int8x16_t blo = vld1q_s8(br->qs), bhi = vld1q_s8(br->qs+16);
                    acc = neon_vdot_accum(acc, alo, blo, ahi, bhi, scale);
                }
                C[ldc*jj+ii] = neon_hsum_f32(acc);
            }
        }
    }
}
#endif /* dead code */

/* ARM NEON Q5_0 x Q8_0 GEMM.
 *
 * TODO: SLOWER than delta path. Same 3x4 tile structure as sgemm_q4_q8_neon.
 * Benchmarks: Q5_0 163ms/layer vs 110ms/layer for sgemm_neon_q5_qs_d4 (delta).
 * 48% slower. Only reachable via PICOLM_NEON_Q4=nondelta. */
static void sgemm_q5_q8_neon(int m, int n, int k_blocks,
                              const block_q5_0 *A, int lda,
                              const block_q8_0 *B, int ldb,
                              float *C, int ldc, int ith, int nth) {
    const int64_t RM=4, RN=3, BN=12;
    (void)BN;
    int64_t BM=SGEMM_PICK_BM(m,RM,nth);
    int64_t yt=m/(RM*BM), xt=(n+RN-1)/RN, jR=xt-(xt*RN-n); if(jR<0)jR=0;
    int64_t nj=yt*xt, js=JSTART(nj,ith,nth), je=JEND(nj,ith,nth);
    for (int64_t j=js; j<je; j++) {
        int64_t iib=(j%yt)*RM*BM, jb=j/yt;
        int64_t jj0=jb*RN, jj2=jj0+RN; if(jj2>n)jj2=n;
        int64_t jj1=(jb<jR)?jj2:jj0;
        for (int64_t bi=0; bi<BM*RM; bi+=RM) {
            int64_t ii=iib+bi;
            for (int64_t jj=jj0; jj<jj1; jj+=RN) {
                float32x4_t Cv[RN][RM];
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++) Cv[r][c]=vdupq_n_f32(0);
                for (int64_t l=0; l<k_blocks; ++l) {
                    for (int64_t jr=0; jr<RN; ++jr) {
                        const block_q8_0 *br=B+ldb*(jj+jr)+l;
                        float32x4_t dr=vdupq_n_f32(fp16_to_fp32(br->d));
                        int8x16_t blo=vld1q_s8(br->qs), bhi=vld1q_s8(br->qs+16);
                        for (int64_t ir=0; ir<RM; ++ir) {
                            const block_q5_0 *ar=(const block_q5_0*)A+lda*(ii+ir)+l;
                            float32x4_t scale=vmulq_n_f32(dr,fp16_to_fp32(ar->d));
                            int8x16_t alo, ahi; neon_q5_qs(ar, &alo, &ahi);
#if defined(__ARM_FEATURE_MATMUL_INT8)
                            float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                                vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),alo,blo),ahi,bhi)),scale);
#else
                            float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                                neon_vdot_32(alo,blo,ahi,bhi)),scale);
#endif
                            Cv[jr][ir]=vaddq_f32(Cv[jr][ir],s);
                        }
                    }
                }
                for(int r=0;r<RN;r++) for(int c=0;c<RM;c++)
                    C[ldc*(jj+r)+(ii+c)]=neon_hsum_i8mm_f32(Cv[r][c]);
            }
            for (int64_t jj=jj1; jj<jj2; ++jj) {
                float32x4_t Cv[RM];
                for(int c=0;c<RM;c++) Cv[c]=vdupq_n_f32(0);
                for (int64_t l=0; l<k_blocks; ++l) {
                    const block_q8_0 *br=B+ldb*jj+l;
                    float32x4_t dr=vdupq_n_f32(fp16_to_fp32(br->d));
                    int8x16_t blo=vld1q_s8(br->qs), bhi=vld1q_s8(br->qs+16);
                    for (int64_t ir=0; ir<RM; ++ir) {
                        const block_q5_0 *ar=(const block_q5_0*)A+lda*(ii+ir)+l;
                        float32x4_t scale=vmulq_n_f32(dr,fp16_to_fp32(ar->d));
                        int8x16_t alo, ahi; neon_q5_qs(ar, &alo, &ahi);
#if defined(__ARM_FEATURE_MATMUL_INT8)
                        float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                            vmmlaq_s32(vmmlaq_s32(vdupq_n_s32(0),alo,blo),ahi,bhi)),scale);
#else
                        float32x4_t s=vmulq_f32(vcvtq_f32_s32(
                            neon_vdot_32(alo,blo,ahi,bhi)),scale);
#endif
                        Cv[ir]=vaddq_f32(Cv[ir],s);
                    }
                }
                for(int c=0;c<RM;c++) C[ldc*jj+(ii+c)]=neon_hsum_i8mm_f32(Cv[c]);
            }
        }
    }
}
#endif /* __ARM_NEON */

/* ============================================================
 * Optimized quantized GEMM using _mm_cvtph_ps for delta conversion.
 * Based on llamafile tinyBLAS_Q0_AVX::gemm4xN.
 *
 * Key: pack 4x fp16 weight deltas into uint64_t, convert all 4 to fp32
 * with single _mm_cvtph_ps. Activation deltas pre-converted to float32
 * by tensor.c (B_d). No table lookups, no VLA, no scalar fp16->fp32.
 * RM=4 weight rows, RN=2 activation rows per tile.
 * ============================================================ */
#if defined(__AVX2__) && defined(__F16C__)

/* updot: sign-trick int8 dot product -> 4x int32 -> 4x float */
static __m256 qg_updot(__m256i u, __m256i s) {
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    return _mm256_cvtepi32_ps(_mm256_dpbusd_epi32(_mm256_setzero_si256(), u, s));
#else
    return _mm256_cvtepi32_ps(
        _mm256_madd_epi16(_mm256_set1_epi16(1), _mm256_maddubs_epi16(u, s)));
#endif
}

/* Horizontal sum __m256 -> float (reuse q8_hsum_f32) */
/* q8_hsum_f32 already defined above */

/* Pack 4x uint16 deltas into uint64 for _mm_cvtph_ps (little-endian) */
static inline uint64_t qg_pack4_d(uint16_t d0, uint16_t d1, uint16_t d2, uint16_t d3) {
    return (uint64_t)d3 << 48 | (uint64_t)d2 << 32 | (uint64_t)d1 << 16 | (uint64_t)d0;
}

/* Load Q8 qs */
static __m256i qg_q8_qs(const block_q8_0 *b) {
    return _mm256_loadu_si256((const __m256i *)b->qs);
}

/* Load Q4_0 qs (nibble dequant, subtract 8) */
static __m256i qg_q4_qs(const block_q4_0 *b) {
    __m128i x = _mm_loadu_si128((const __m128i *)b->qs);
    __m128i lo = _mm_and_si128(_mm_set1_epi8(15), x);
    __m128i hi = _mm_and_si128(_mm_set1_epi8(15), _mm_srli_epi16(x, 4));
    return _mm256_sub_epi8(
        _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1),
        _mm256_set1_epi8(8));
}

/* Load IQ4_NL qs (LUT-based dequant via VPSHUFB) */
static __m256i qg_iq4nl_qs(const block_iq4_nl *b) {
    const __m128i iq4lut = _mm_loadu_si128((const __m128i *)kvalues_iq4nl);
    const __m128i mask4 = _mm_set1_epi8(15);
    __m128i x = _mm_loadu_si128((const __m128i *)b->qs);
    __m128i lo = _mm_shuffle_epi8(iq4lut, _mm_and_si128(mask4, x));
    __m128i hi = _mm_shuffle_epi8(iq4lut, _mm_and_si128(mask4, _mm_srli_epi16(x, 4)));
    return _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

/* Load MXFP4 qs (LUT-based dequant via VPSHUFB on kvalues_mxfp4).
 * Same nibble layout as Q4_0/IQ4_NL; the block's E8M0 scale is applied
 * separately by QG_DA4_MXFP4 (see the QGEMM tile macros). */
static __m256i qg_mxfp4_qs(const block_mxfp4 *b) {
    const __m128i fp4lut = _mm_loadu_si128((const __m128i *)kvalues_mxfp4);
    const __m128i mask4 = _mm_set1_epi8(15);
    __m128i x = _mm_loadu_si128((const __m128i *)b->qs);
    __m128i lo = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, x));
    __m128i hi = _mm_shuffle_epi8(fp4lut, _mm_and_si128(mask4, _mm_srli_epi16(x, 4)));
    return _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
}

/* Load Q5_0 qs (nibble + 5th bit extraction) */
static __m256i qg_q5_qs(const block_q5_0 *b) {
    __m128i x = _mm_loadu_si128((const __m128i *)b->qs);
    const uint32_t qh32 = picolm_qh_load(b->qh);
    __m128i lo = _mm_and_si128(_mm_set1_epi8(15), x);
    __m128i hi = _mm_and_si128(_mm_set1_epi8(15), _mm_srli_epi16(x, 4));
    __m256i xs = _mm256_insertf128_si256(_mm256_castsi128_si256(lo), hi, 1);
    __m256i qh256 = _mm256_set1_epi32(qh32);
    __m256i idx0 = _mm256_set_epi64x(0x0101010101010101ULL,0x0000000000000000ULL,
                                      0x0101010101010101ULL,0x0000000000000000ULL);
    __m256i idx1 = _mm256_set_epi64x(0x0303030303030303ULL,0x0202020202020202ULL,
                                      0x0303030303030303ULL,0x0202020202020202ULL);
    __m256i pat = _mm256_set1_epi64x(0x7fbfdfeff7fbfdfeULL);
    __m256i r0 = _mm256_andnot_si256(
        _mm256_cmpeq_epi8(pat, _mm256_or_si256(pat, _mm256_shuffle_epi8(qh256, idx0))),
        _mm256_set1_epi8(0x10));
    __m256i r1 = _mm256_andnot_si256(
        _mm256_cmpeq_epi8(pat, _mm256_or_si256(pat, _mm256_shuffle_epi8(qh256, idx1))),
        _mm256_set1_epi8(0x10));
    __m256i qhbits = _mm256_insertf128_si256(
        _mm256_castsi128_si256(_mm256_castsi256_si128(r0)),
        _mm256_extracti128_si256(r1, 1), 1);
    /* OR nibbles with 5th bit, then subtract 16 for signed -16..15 range */
    return _mm256_sub_epi8(_mm256_or_si256(xs, qhbits), _mm256_set1_epi8(16));
}

/* Weight-delta loaders for the AVX2 QGEMM tiles.
 * QG_DA4: 4 weight rows' deltas as __m128 (lane r = row ii+r).
 * QG_DA1: 1 weight row's delta as float.
 * Default is the FP16 d field shared by Q8_0/Q4_0/Q5_0/IQ4_NL. MXFP4's block
 * holds an E8M0 byte instead, so it overrides these (QG_DA4_MXFP4/QG_DA1_MXFP4)
 * and the MXFP4 tiles read that. */
#define QG_DA4(A, lda, ii, l) _mm_cvtph_ps(_mm_set_epi64x(0, qg_pack4_d( \
    *QG_D_PTR((A)+(lda)*((ii)+0)+(l)), *QG_D_PTR((A)+(lda)*((ii)+1)+(l)), \
    *QG_D_PTR((A)+(lda)*((ii)+2)+(l)), *QG_D_PTR((A)+(lda)*((ii)+3)+(l)))))
#define QG_DA1(A, lda, ii, l) fp16_to_fp32(*QG_D_PTR((A)+(lda)*(ii)+(l)))

/* MXFP4 variants: ``e`` is the uint8_t E8M0 scale exponent at the head of the
 * 17-byte block. The four-row delta vector is built scalar from the four bytes
 * (only 4 byte->float decodes per k-step, negligible next to 4x32 MACs). */
#define QG_DA4_MXFP4(A, lda, ii, l) \
    _mm_set_ps(picolm_e8m0_to_fp32_half((A)[(lda)*((ii)+3)+(l)].e), \
               picolm_e8m0_to_fp32_half((A)[(lda)*((ii)+2)+(l)].e), \
               picolm_e8m0_to_fp32_half((A)[(lda)*((ii)+1)+(l)].e), \
               picolm_e8m0_to_fp32_half((A)[(lda)*((ii)+0)+(l)].e))
#define QG_DA1_MXFP4(A, lda, ii, l) picolm_e8m0_to_fp32_half((A)[(lda)*(ii)+(l)].e)

/* Tile-macro variants: QGEMM_TILE_* read the weight delta through QG_DA4/QG_DA1.
 * To support a block type with a non-FP16 delta (MXFP4) these macros are
 * instantiated through QGEMM_D_IMPL_DA/QGEMM_D4_IMPL_DA with alternate
 * DA-loaders (QG_DA4_MXFP4/QG_DA1_MXFP4); the default QGEMM_D_IMPL /
 * QGEMM_D4_IMPL macros keep the FP16 d-field family unchanged. */
#define QGEMM_TILE_4x2_DA(load_qs_fn, blk_t, da4, da1, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks) do { \
    __m256 Cv[2][4];                                                            \
    for (int r=0;r<2;r++) for (int c=0;c<4;c++) Cv[r][c]=_mm256_setzero_ps();    \
    for (int64_t l = 0; l < (k_blocks); ++l) {                                  \
        __m128 da = da4(A, lda, ii, l);                                         \
        __m256i a0 = load_qs_fn((A)+(lda)*((ii)+0)+l);                          \
        __m256i a1 = load_qs_fn((A)+(lda)*((ii)+1)+l);                          \
        __m256i a2 = load_qs_fn((A)+(lda)*((ii)+2)+l);                          \
        __m256i a3 = load_qs_fn((A)+(lda)*((ii)+3)+l);                          \
        __m256i b0 = qg_q8_qs((B) + (ldb)*((jj)+0) + l);                        \
        __m128 db0 = _mm_set1_ps((B_d)[(ldb_d)*((jj)+0) + l]);                  \
        __m256i b1 = qg_q8_qs((B) + (ldb)*((jj)+1) + l);                        \
        __m128 db1 = _mm_set1_ps((B_d)[(ldb_d)*((jj)+1) + l]);                  \
        __m128 _da_db0 = _mm_mul_ps(da, db0);                                    \
        __m128 _da_db1 = _mm_mul_ps(da, db1);                                    \
        __m256 dv0 = _mm256_broadcast_ps(&_da_db0);                             \
        __m256 dv1 = _mm256_broadcast_ps(&_da_db1);                             \
        Cv[0][0]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv0,dv0,0x00),               \
            qg_updot(_mm256_sign_epi8(a0,a0),_mm256_sign_epi8(b0,a0)),Cv[0][0]); \
        Cv[0][1]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv0,dv0,0x55),               \
            qg_updot(_mm256_sign_epi8(a1,a1),_mm256_sign_epi8(b0,a1)),Cv[0][1]); \
        Cv[0][2]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv0,dv0,0xAA),               \
            qg_updot(_mm256_sign_epi8(a2,a2),_mm256_sign_epi8(b0,a2)),Cv[0][2]); \
        Cv[0][3]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv0,dv0,0xFF),               \
            qg_updot(_mm256_sign_epi8(a3,a3),_mm256_sign_epi8(b0,a3)),Cv[0][3]); \
        Cv[1][0]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv1,dv1,0x00),               \
            qg_updot(_mm256_sign_epi8(a0,a0),_mm256_sign_epi8(b1,a0)),Cv[1][0]); \
        Cv[1][1]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv1,dv1,0x55),               \
            qg_updot(_mm256_sign_epi8(a1,a1),_mm256_sign_epi8(b1,a1)),Cv[1][1]); \
        Cv[1][2]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv1,dv1,0xAA),               \
            qg_updot(_mm256_sign_epi8(a2,a2),_mm256_sign_epi8(b1,a2)),Cv[1][2]); \
        Cv[1][3]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv1,dv1,0xFF),               \
            qg_updot(_mm256_sign_epi8(a3,a3),_mm256_sign_epi8(b1,a3)),Cv[1][3]); \
    }                                                                            \
    for (int64_t jr=0;jr<2;++jr)                                                \
        for (int64_t ir=0;ir<4;++ir)                                            \
            (C)[(ldc)*((jj)+jr)+((ii)+ir)]=q8_hsum_f32(Cv[jr][ir]);              \
} while (0)
#define QGEMM_TILE_4x2(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks) \
    QGEMM_TILE_4x2_DA(load_qs_fn, blk_t, QG_DA4, QG_DA1, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks)

/* 4x4 tile: 4 weight rows x 4 activation rows. Matches llama.cpp gemm4xN<4>. */
#define QGEMM_TILE_4x4_DA(load_qs_fn, blk_t, da4, da1, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks) do { \
    __m256 Cv[4][4];                                                           \
    for (int r=0;r<4;r++) for (int c=0;c<4;c++) Cv[r][c]=_mm256_setzero_ps();   \
    for (int64_t l = 0; l < (k_blocks); ++l) {                                 \
        __m128 da = da4(A, lda, ii, l);                                         \
        __m256i a0 = load_qs_fn((A)+(lda)*((ii)+0)+l);                         \
        __m256i a1 = load_qs_fn((A)+(lda)*((ii)+1)+l);                         \
        __m256i a2 = load_qs_fn((A)+(lda)*((ii)+2)+l);                         \
        __m256i a3 = load_qs_fn((A)+(lda)*((ii)+3)+l);                         \
        for (int64_t jr=0; jr<4; ++jr) {                                       \
            __m256i b = qg_q8_qs((B) + (ldb)*((jj)+jr) + l);                   \
            __m128 db = _mm_set1_ps((B_d)[(ldb_d)*((jj)+jr) + l]);             \
            __m128 _da_db = _mm_mul_ps(da, db);                                 \
            __m256 dv = _mm256_broadcast_ps(&_da_db);                           \
            Cv[jr][0]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv,dv,0x00),            \
                qg_updot(_mm256_sign_epi8(a0,a0),_mm256_sign_epi8(b,a0)),Cv[jr][0]); \
            Cv[jr][1]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv,dv,0x55),            \
                qg_updot(_mm256_sign_epi8(a1,a1),_mm256_sign_epi8(b,a1)),Cv[jr][1]); \
            Cv[jr][2]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv,dv,0xAA),            \
                qg_updot(_mm256_sign_epi8(a2,a2),_mm256_sign_epi8(b,a2)),Cv[jr][2]); \
            Cv[jr][3]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv,dv,0xFF),            \
                qg_updot(_mm256_sign_epi8(a3,a3),_mm256_sign_epi8(b,a3)),Cv[jr][3]); \
        }                                                                        \
    }                                                                              \
    for (int64_t jr=0;jr<4;++jr)                                                  \
        for (int64_t ir=0;ir<4;++ir)                                              \
            (C)[(ldc)*((jj)+jr)+((ii)+ir)]=q8_hsum_f32(Cv[jr][ir]);                \
} while (0)
#define QGEMM_TILE_4x4(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks) \
    QGEMM_TILE_4x4_DA(load_qs_fn, blk_t, QG_DA4, QG_DA1, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks)

/* Scalar-ish fallback for a single weight row x single activation column,
 * used only in the rare m%4 tail (kept simple and correct, not fast --
 * it runs on at most 3 rows out of m). */
#define QGEMM_CELL_1x1_DA(load_qs_fn, blk_t, da4, da1, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks) do { \
    __m256 acc = _mm256_setzero_ps();                                           \
    for (int64_t l = 0; l < (k_blocks); ++l) {                                  \
        float da = da1(A, lda, ii, l);                                          \
        float db = (B_d)[(ldb_d)*(jj) + l];                                     \
        __m256i a = load_qs_fn((A)+(lda)*(ii)+l);                               \
        __m256i b = qg_q8_qs((B) + (ldb)*(jj) + l);                             \
        __m256 dot = qg_updot(_mm256_sign_epi8(a,a), _mm256_sign_epi8(b,a));     \
        acc = _mm256_fmadd_ps(_mm256_set1_ps(da*db), dot, acc);                 \
    }                                                                            \
    (C)[(ldc)*(jj)+(ii)] = q8_hsum_f32(acc);                                    \
} while (0)
#define QGEMM_CELL_1x1(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks) \
    QGEMM_CELL_1x1_DA(load_qs_fn, blk_t, QG_DA4, QG_DA1, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, k_blocks)

/* 4(weight rows) x N(activation rows, N=1..3) tail tile.
 * Vectorized over weight rows (4 at a time via CV accumulators),
 * but handles variable activation row count for the n%4 tail.
 * This is ~100x faster than QGEMM_CELL_1x1 for the n-tail case
 * because it reuses weight data across all leftover activation rows. */
#define QGEMM_TILE_4xN_DA(load_qs_fn, blk_t, da4, da1, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, n_tail, k_blocks) do { \
    __m256 Cv[4][4]; /* Cv[jr][ir], jr=0..n_tail-1, ir=0..3 */                \
    for (int jr=0;jr<(n_tail);jr++) for (int c=0;c<4;c++) Cv[jr][c]=_mm256_setzero_ps(); \
    for (int64_t l = 0; l < (k_blocks); ++l) {                                 \
        __m128 da = da4(A, lda, ii, l);                                         \
        __m256i a0 = load_qs_fn((A)+(lda)*((ii)+0)+l);                         \
        __m256i a1 = load_qs_fn((A)+(lda)*((ii)+1)+l);                         \
        __m256i a2 = load_qs_fn((A)+(lda)*((ii)+2)+l);                         \
        __m256i a3 = load_qs_fn((A)+(lda)*((ii)+3)+l);                         \
        for (int64_t jr=0; jr<(n_tail); ++jr) {                                \
            __m256i b = qg_q8_qs((B) + (ldb)*((jj)+jr) + l);                   \
            __m128 db = _mm_set1_ps((B_d)[(ldb_d)*((jj)+jr) + l]);             \
            __m128 _da_db = _mm_mul_ps(da, db);                                 \
            __m256 dv = _mm256_broadcast_ps(&_da_db);                           \
            Cv[jr][0]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv,dv,0x00),            \
                qg_updot(_mm256_sign_epi8(a0,a0),_mm256_sign_epi8(b,a0)),Cv[jr][0]); \
            Cv[jr][1]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv,dv,0x55),            \
                qg_updot(_mm256_sign_epi8(a1,a1),_mm256_sign_epi8(b,a1)),Cv[jr][1]); \
            Cv[jr][2]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv,dv,0xAA),            \
                qg_updot(_mm256_sign_epi8(a2,a2),_mm256_sign_epi8(b,a2)),Cv[jr][2]); \
            Cv[jr][3]=_mm256_fmadd_ps(_mm256_shuffle_ps(dv,dv,0xFF),            \
                qg_updot(_mm256_sign_epi8(a3,a3),_mm256_sign_epi8(b,a3)),Cv[jr][3]); \
        }                                                                        \
    }                                                                              \
    for (int64_t jr=0;jr<(n_tail);++jr)                                           \
        for (int64_t ir=0;ir<4;++ir)                                              \
            (C)[(ldc)*((jj)+jr)+((ii)+ir)]=q8_hsum_f32(Cv[jr][ir]);                \
} while (0)
#define QGEMM_TILE_4xN(load_qs_fn, blk_t, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, n_tail, k_blocks) \
    QGEMM_TILE_4xN_DA(load_qs_fn, blk_t, QG_DA4, QG_DA1, A, lda, B, ldb, B_d, ldb_d, C, ldc, ii, jj, n_tail, k_blocks)

/* mnpack-style tiling: main body is a flat grid of ytiles x xtiles 4x2
 * tiles, split evenly across [0,nth) by flat tile index -- no bloc_pos,
 * no uneven remainder distribution, no per-tile lookup overhead. Every
 * tile is exactly the same shape and cost, so the split is exact.
 * m%4 and n%2 tails (m, n need not be multiples of 4/2) are handled by
 * ith==0 alone after the main body's barrier-free completion; they are
 * a tiny fraction of total work and not worth splitting further. */
#define QGEMM_D_IMPL_DA(load_qs_fn, blk_t, da4, da1)                           \
static void sgemm_##load_qs_fn##_d(int m, int n, int k_blocks,                   \
                                   const blk_t *A, int lda,                     \
                                   const block_q8_0 *B, int ldb,                \
                                   const float *B_d, int ldb_d,                 \
                                   float *C, int ldc,                           \
                                   int ith, int nth) {                          \
    int64_t ytiles = m / 4;                                                     \
    int64_t xtiles = n / 2;                                                     \
    int64_t n_tail = n - xtiles * 2;                                            \
    /* Merge n-tail into the tile grid so it gets parallelized. */              \
    { int64_t xtiles_ext = xtiles + (n_tail > 0 ? 1 : 0);                       \
      int64_t tiles = ytiles * xtiles_ext;                                      \
      if (tiles > 0) {                                                          \
          int64_t duty = (tiles + nth - 1) / nth;                               \
          int64_t start = duty * ith;                                           \
          int64_t end = start + duty;                                           \
          if (end > tiles) end = tiles;                                         \
          for (int64_t job = start; job < end; ++job) {                         \
              int64_t ii = (job / xtiles_ext) * 4;  /* weight rows */           \
              int64_t xt = job % xtiles_ext;                                    \
              if (xt < xtiles) {                                                \
                  QGEMM_TILE_4x2_DA(load_qs_fn, blk_t, da4, da1, A, lda, B, ldb, B_d, ldb_d, \
                                 C, ldc, ii, xt * 2, k_blocks);                  \
              } else {                                                          \
                  QGEMM_TILE_4xN_DA(load_qs_fn, blk_t, da4, da1, A, lda, B, ldb, B_d, ldb_d, \
                                 C, ldc, ii, xtiles * 2, n_tail, k_blocks);      \
              }                                                                  \
          }                                                                      \
      }                                                                          \
    }                                                                            \
    if (ith == 0) {                                                             \
        /* m-tail: leftover weight rows when m%4 != 0, all n columns. */        \
        for (int64_t ii = ytiles * 4; ii < m; ++ii) {                           \
            for (int64_t jj = 0; jj < n; ++jj) {                                \
                QGEMM_CELL_1x1_DA(load_qs_fn, blk_t, da4, da1, A, lda, B, ldb, B_d, ldb_d,    \
                               C, ldc, ii, jj, k_blocks);                        \
            }                                                                    \
        }                                                                        \
    }                                                                            \
}

#define QGEMM_D_IMPL(load_qs_fn, blk_t) \
    QGEMM_D_IMPL_DA(load_qs_fn, blk_t, QG_DA4, QG_DA1)

QGEMM_D_IMPL(qg_q8_qs, block_q8_0)
QGEMM_D_IMPL(qg_q4_qs, block_q4_0)
QGEMM_D_IMPL(qg_q5_qs, block_q5_0)
QGEMM_D_IMPL(qg_iq4nl_qs, block_iq4_nl)
QGEMM_D_IMPL_DA(qg_mxfp4_qs, block_mxfp4, QG_DA4_MXFP4, QG_DA1_MXFP4)

/* RN=4 variant: 4x4 tiles. Uses x-major traversal (llama.cpp style):
 * iterate over xtiles (activation columns) first within each job,
 * then ytiles (weight rows). This keeps weight data in cache across
 * consecutive tiles, which is optimal when m >> n (typical prefill shape). */
#define QGEMM_D4_IMPL_DA(load_qs_fn, blk_t, da4, da1)                          \
static void sgemm_##load_qs_fn##_d4(int m, int n, int k_blocks,                 \
                                    const blk_t *A, int lda,                    \
                                    const block_q8_0 *B, int ldb,               \
                                    const float *B_d, int ldb_d,                \
                                    float *C, int ldc,                          \
                                    int ith, int nth) {                         \
    int64_t ytiles = m / 4;                                                     \
    int64_t xtiles = n / 4;                                                     \
    int64_t n_tail = n - xtiles * 4;                                            \
    /* Merge n-tail into the tile grid so it gets parallelized.                  \
     * Each ytile row has (xtiles + 1) tiles when n_tail > 0.                   \
     * The last tile in each ytile row uses QGEMM_TILE_4xN. */                 \
    { int64_t xtiles_ext = xtiles + (n_tail > 0 ? 1 : 0);                       \
      int64_t tiles = ytiles * xtiles_ext;                                      \
      if (tiles > 0) {                                                          \
          int64_t duty = (tiles + nth - 1) / nth;                               \
          int64_t start = duty * ith;                                           \
          int64_t end = start + duty;                                           \
          if (end > tiles) end = tiles;                                         \
          for (int64_t job = start; job < end; ++job) {                         \
              int64_t ii = (job / xtiles_ext) * 4;  /* weight rows */           \
              int64_t xt = job % xtiles_ext;                                    \
              if (xt < xtiles) {                                                \
                  QGEMM_TILE_4x4_DA(load_qs_fn, blk_t, da4, da1, A, lda, B, ldb, B_d, ldb_d, \
                                 C, ldc, ii, xt * 4, k_blocks);                  \
              } else {                                                          \
                  QGEMM_TILE_4xN_DA(load_qs_fn, blk_t, da4, da1, A, lda, B, ldb, B_d, ldb_d, \
                                 C, ldc, ii, xtiles * 4, n_tail, k_blocks);      \
              }                                                                  \
          }                                                                      \
      }                                                                          \
    }                                                                            \
    if (ith == 0) {                                                             \
        /* m-tail: leftover weight rows when m%4 != 0, all n columns. */        \
        for (int64_t ii = ytiles * 4; ii < m; ++ii) {                           \
            for (int64_t jj = 0; jj < n; ++jj) {                                \
                QGEMM_CELL_1x1_DA(load_qs_fn, blk_t, da4, da1, A, lda, B, ldb, B_d, ldb_d,    \
                               C, ldc, ii, jj, k_blocks);                        \
            }                                                                    \
        }                                                                        \
    }                                                                            \
}

#define QGEMM_D4_IMPL(load_qs_fn, blk_t) \
    QGEMM_D4_IMPL_DA(load_qs_fn, blk_t, QG_DA4, QG_DA1)

QGEMM_D4_IMPL(qg_q8_qs, block_q8_0)
QGEMM_D4_IMPL(qg_q4_qs, block_q4_0)
QGEMM_D4_IMPL(qg_q5_qs, block_q5_0)
QGEMM_D4_IMPL(qg_iq4nl_qs, block_iq4_nl)
QGEMM_D4_IMPL_DA(qg_mxfp4_qs, block_mxfp4, QG_DA4_MXFP4, QG_DA1_MXFP4)

/* ============================================================
 * Q4_K x Q8_K tiled GEMM (AVX2)
 *
 * Strategy: 1 weight row x 4 activation rows per tile.
 * Each tile computes one weight row against 4 activation rows.
 * The weight row is processed block by block (block_q4_K x block_q8_K).
 * Accumulation mirrors vec_dot_q4_K_q8_K exactly.
 * ============================================================ */

static void sgemm_q4k_q8k_d4(int m, int n, int k_blocks,
                             const block_q4_K *A, int lda,
                             const block_q8_K *B, int ldb,
                             float *C, int ldc,
                             int ith, int nth) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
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

    /* Each tile: 1 weight row x up to 4 activation rows.
     * Total tiles = m * ceil(n/4). */
    int64_t n_tiles_x = (n + 3) / 4;
    int64_t total_tiles = (int64_t)m * n_tiles_x;
    if (total_tiles <= 0) return;

    int64_t duty = (total_tiles + nth - 1) / nth;
    int64_t start = duty * ith;
    int64_t end = start + duty;
    if (end > total_tiles) end = total_tiles;

    for (int64_t job = start; job < end; ++job) {
        int64_t ii = job / n_tiles_x;           /* weight row */
        int64_t xt = job % n_tiles_x;
        int64_t jj = xt * 4;                    /* activation row start */
        int64_t jj_end = jj + 4;
        if (jj_end > n) jj_end = n;

        const block_q4_K *aq_row = A + lda * ii;

        /* Process each activation row in the tile */
        for (int64_t jr = jj; jr < jj_end; ++jr) {
            const block_q8_K *bq_row = B + ldb * jr;

            /* Accumulators (mirrors vec_dot_q4_K_q8_K exactly) */
            __m256 acc = _mm256_setzero_ps();
            __m128 acc_m = _mm_setzero_ps();

            for (int64_t blk = 0; blk < k_blocks; ++blk) {
                const block_q4_K *aq = aq_row + blk;
                const block_q8_K *bq = bq_row + blk;

                float d = bq->d * fp16_to_fp32_lookup(aq->d);
                float dmin = -bq->d * fp16_to_fp32_lookup(aq->dmin);

                uint32_t utmp[4];
                memcpy(utmp, aq->scales, 12);
                utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
                const uint32_t uaux = utmp[1] & kmask1;
                utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
                utmp[2] = uaux;
                utmp[0] &= kmask1;

                const uint8_t *q4 = aq->qs;
                const int8_t *q8 = bq->qs;

                const __m256i mins_and_scales =
                    _mm256_cvtepu8_epi16(_mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]));

                /* Bias term */
                const __m256i q8sums = _mm256_loadu_si256((const __m256i*)bq->bsums);
                const __m128i q8s = _mm_hadd_epi16(
                    _mm256_extracti128_si256(q8sums, 0),
                    _mm256_extracti128_si256(q8sums, 1));
                const __m128i prod = _mm_madd_epi16(
                    _mm256_extracti128_si256(mins_and_scales, 1), q8s);
                acc_m = _mm_fmadd_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod), acc_m);

                const __m128i sc128 = _mm256_extracti128_si256(mins_and_scales, 0);
                const __m256i scales256 =
                    _mm256_insertf128_si256(_mm256_castsi128_si256(sc128), sc128, 1);

                __m256i sumi = _mm256_setzero_si256();
                for (int j = 0; j < 4; ++j) {
                    const __m256i scale_l = _mm256_shuffle_epi8(scales256,
                        _mm256_loadu_si256((const __m256i*)k_shuffle + 2*j));
                    const __m256i scale_h = _mm256_shuffle_epi8(scales256,
                        _mm256_loadu_si256((const __m256i*)k_shuffle + 2*j+1));

                    const __m256i q4bits = _mm256_loadu_si256((const __m256i*)q4);
                    q4 += 32;
                    const __m256i q4l = _mm256_and_si256(q4bits, m4);
                    const __m256i q4h = _mm256_and_si256(_mm256_srli_epi16(q4bits, 4), m4);

                    const __m256i q8l = _mm256_loadu_si256((const __m256i*)q8);
                    q8 += 32;
                    __m256i p16l = _mm256_maddubs_epi16(q4l, q8l);
                    p16l = _mm256_madd_epi16(scale_l, p16l);

                    const __m256i q8h = _mm256_loadu_si256((const __m256i*)q8);
                    q8 += 32;
                    __m256i p16h = _mm256_maddubs_epi16(q4h, q8h);
                    p16h = _mm256_madd_epi16(scale_h, p16h);

                    sumi = _mm256_add_epi32(sumi, _mm256_add_epi32(p16l, p16h));
                }

                __m256 vd = _mm256_set1_ps(d);
                acc = _mm256_fmadd_ps(vd, _mm256_cvtepi32_ps(sumi), acc);
            }

            /* Hsum acc (8 floats -> 1 float) + bias */
            __m128 lo = _mm256_castps256_ps128(acc);
            lo = _mm_add_ps(lo, _mm256_extractf128_ps(acc, 1));
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));

            __m128 lo_m = acc_m;
            lo_m = _mm_add_ps(lo_m, _mm_movehl_ps(lo_m, lo_m));
            lo_m = _mm_add_ss(lo_m, _mm_movehdup_ps(lo_m));

            lo = _mm_add_ss(lo, lo_m);
            C[ldc * jr + ii] = _mm_cvtss_f32(lo);
        }
    }
}

#elif defined(__AVX__) || defined(__AVX2__)
/* AVX1 (128-bit integer, 256-bit float) variant of sgemm_q4k_q8k_d4.
 * Uses SSSE3 _mm_maddubs_epi16 for int8 MAC.
 * Same 1x4 tiling strategy as AVX2 version. */
static void sgemm_q4k_q8k_d4(int m, int n, int k_blocks,
                             const block_q4_K *A, int lda,
                             const block_q8_K *B, int ldb,
                             float *C, int ldc,
                             int ith, int nth) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const __m128i m4_128 = _mm_set1_epi8(0xF);
    const __m128i m2 = _mm_set1_epi8(0x2);

    int64_t n_tiles_x = (n + 3) / 4;
    int64_t total_tiles = (int64_t)m * n_tiles_x;
    if (total_tiles <= 0) return;

    int64_t duty = (total_tiles + nth - 1) / nth;
    int64_t start = duty * ith;
    int64_t end = start + duty;
    if (end > total_tiles) end = total_tiles;

    for (int64_t job = start; job < end; ++job) {
        int64_t ii = job / n_tiles_x;
        int64_t xt = job % n_tiles_x;
        int64_t jj = xt * 4;
        int64_t jj_end = jj + 4;
        if (jj_end > n) jj_end = n;

        const block_q4_K *aq_row = A + lda * ii;

        for (int64_t jr = jj; jr < jj_end; ++jr) {
            const block_q8_K *bq_row = B + ldb * jr;

            __m256 acc = _mm256_setzero_ps();
            __m128 acc_m = _mm_setzero_ps();

            for (int64_t blk = 0; blk < k_blocks; ++blk) {
                const block_q4_K *aq = aq_row + blk;
                const block_q8_K *bq = bq_row + blk;

                float d = bq->d * fp16_to_fp32_lookup(aq->d);
                float dmin = -bq->d * fp16_to_fp32_lookup(aq->dmin);

                uint32_t utmp[4];
                memcpy(utmp, aq->scales, 12);
                utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
                const uint32_t uaux = utmp[1] & kmask1;
                utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
                utmp[2] = uaux;
                utmp[0] &= kmask1;

                const uint8_t *q4 = aq->qs;
                const int8_t *q8 = bq->qs;

                const __m128i utmps = _mm_set_epi32(utmp[3], utmp[2], utmp[1], utmp[0]);
                const __m128i scales128 = _mm_unpacklo_epi8(utmps, _mm_setzero_si128());
                const __m128i mins128 = _mm_unpacklo_epi8(_mm_unpackhi_epi64(utmps, utmps), _mm_setzero_si128());

                /* Bias term */
                const __m128i q8sums_0 = _mm_loadu_si128((const __m128i*)&bq->bsums[0]);
                const __m128i q8sums_1 = _mm_loadu_si128((const __m128i*)&bq->bsums[8]);
                const __m128i q8s = _mm_hadd_epi16(q8sums_0, q8sums_1);
                const __m128i prod = _mm_madd_epi16(mins128, q8s);
                acc_m = _mm_add_ps(_mm_mul_ps(_mm_set1_ps(dmin), _mm_cvtepi32_ps(prod)), acc_m);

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

            /* Hsum acc (8 floats -> 1) + bias */
            __m128 lo_m = acc_m;
            lo_m = _mm_add_ps(lo_m, _mm_movehl_ps(lo_m, lo_m));
            lo_m = _mm_add_ss(lo_m, _mm_movehdup_ps(lo_m));

            __m128 lo = _mm256_extractf128_ps(acc, 1);
            lo = _mm_add_ps(lo, _mm256_castps256_ps128(acc));
            lo = _mm_add_ps(lo, _mm_movehl_ps(lo, lo));
            lo = _mm_add_ss(lo, _mm_movehdup_ps(lo));

            lo = _mm_add_ss(lo, lo_m);
            C[ldc * jr + ii] = _mm_cvtss_f32(lo);
        }
    }
}

#endif /* AVX2+F16C || AVX1 */

/* ============================================================
 * ARM NEON Q4_K x Q8_K GEMM
 * Mirrors the AVX2/AVX1 sgemm_q4k_q8k_d4 algorithm.
 * 1 weight row x up to 4 activation rows per tile.
 * Uses vmull_s8 + vpaddlq_s16 (basic NEON) for int8 MAC.
 * I8MM (vmmlaq_s32) path is #if 0 (untested, needs hardware).
 * Tested on: Pi 4 (Cortex-A72, NEON, no DOTPROD/I8MM).
 * ============================================================ */
#if defined(__ARM_NEON)

static void sgemm_q4k_q8k_neon(int m, int n, int k_blocks,
                               const block_q4_K *A, int lda,
                               const block_q8_K *B, int ldb,
                               float *C, int ldc,
                               int ith, int nth) {
    static const uint32_t kmask1 = 0x3f3f3f3f;
    static const uint32_t kmask2 = 0x0f0f0f0f;
    static const uint32_t kmask3 = 0x03030303;
    const uint8x16_t m4 = vdupq_n_u8(0x0F);

    /* Tile: 1 weight row x up to 4 activation rows.
     * Total tiles = m * ceil(n/4). */
    int64_t n_tiles_x = (n + 3) / 4;
    int64_t total_tiles = (int64_t)m * n_tiles_x;
    if (total_tiles <= 0) return;

    int64_t duty = (total_tiles + nth - 1) / nth;
    int64_t start = duty * ith;
    int64_t end = start + duty;
    if (end > total_tiles) end = total_tiles;

    for (int64_t job = start; job < end; ++job) {
        int64_t ii = job / n_tiles_x;
        int64_t xt = job % n_tiles_x;
        int64_t jj = xt * 4;
        int64_t jj_end = jj + 4;
        if (jj_end > n) jj_end = n;

        const block_q4_K *aq_row = A + lda * ii;

        for (int64_t jr = jj; jr < jj_end; ++jr) {
            const block_q8_K *bq_row = B + ldb * jr;

            /* 4 accumulators for 4 float lanes (NEON doesn't have 8-lane float) */
            float32x4_t acc[2] = { vdupq_n_f32(0), vdupq_n_f32(0) };
            float bias = 0.0f;

            for (int64_t blk = 0; blk < k_blocks; ++blk) {
                const block_q4_K *aq = aq_row + blk;
                const block_q8_K *bq = bq_row + blk;

                float d = bq->d * fp16_to_fp32_lookup(aq->d);
                float dmin = bq->d * fp16_to_fp32_lookup(aq->dmin);

                /* Decode 6-bit scales and mins from packed 12 bytes */
                uint32_t utmp[4];
                memcpy(utmp, aq->scales, 12);
                utmp[3] = ((utmp[2] >> 4) & kmask2) | (((utmp[1] >> 6) & kmask3) << 4);
                const uint32_t uaux = utmp[1] & kmask1;
                utmp[1] = (utmp[2] & kmask2) | (((utmp[0] >> 6) & kmask3) << 4);
                utmp[2] = uaux;
                utmp[0] &= kmask1;

                const uint8_t *scales8 = (const uint8_t *)&utmp[0];
                const uint8_t *mins8   = (const uint8_t *)&utmp[2];

                /* Bias correction: sum(bsums[j] * mins[j/2]) for j=0..15 */
                int sumi = 0;
                for (int j = 0; j < 16; j++)
                    sumi += bq->bsums[j] * (int)mins8[j / 2];

                const uint8_t *q4 = aq->qs;
                const int8_t *q8 = bq->qs;

                /* Process 4 groups of 32 Q4 bytes (64 nibbles = 32 low + 32 high)
                 * Each group pairs with 64 Q8 values (2 groups of 32).
                 * Sub-blocks j*2 and j*2+1 share the same 32 Q4 bytes.
                 *
                 * TODO: I8MM (vmmlaq_s32) path below is UNTESTED. No ARM hardware with
                 * I8MM is available for Q4_K GEMM validation. The basic NEON path
                 * (vmull_s8 + vpaddlq_s16) is tested and correct on Pi 4 (Cortex-A72).
                 * A DGX Spark or equivalent I8MM device is needed to verify this path.
                 * Guarded with #if 0 to prevent accidental use until verified.
                 */
#if defined(__ARM_FEATURE_MATMUL_INT8)
                /* I8MM path. Verified bit-exact against the basic-NEON path and
                 * against vec_dot_q4_K_q8_K on Cortex-A720 (armv8.6-a+i8mm).
                 * The original version of this block was guarded with #if 0 and
                 * used vaddvq_s32 on the vmmlaq result, which double-counts the
                 * duplicated lanes ([d0,d0,d1,d1]) -- that is why it was
                 * disabled. Lanes 0+3 are summed explicitly here. */
                int32_t sub_sums[8] = {0};
                for (int j = 0; j < 4; j++) {
                    const uint8x16_t q4a = vld1q_u8(q4);
                    const uint8x16_t q4b = vld1q_u8(q4 + 16);
                    q4 += 32;

                    const int8x16_t q4lo_a = vreinterpretq_s8_u8(vandq_u8(q4a, m4));
                    const int8x16_t q4lo_b = vreinterpretq_s8_u8(vandq_u8(q4b, m4));
                    const int8x16_t q4hi_a = vreinterpretq_s8_u8(vshrq_n_u8(q4a, 4));
                    const int8x16_t q4hi_b = vreinterpretq_s8_u8(vshrq_n_u8(q4b, 4));

                    /* Sub-block j*2: low nibbles vs q8[64*j .. 64*j+31] */
                    const int8x16_t q8a = vld1q_s8(q8); q8 += 16;
                    const int8x16_t q8b = vld1q_s8(q8); q8 += 16;
                    int32x4_t s0 = vmmlaq_s32(vdupq_n_s32(0), q4lo_a, q8a);
                    int32x4_t s1 = vmmlaq_s32(vdupq_n_s32(0), q4lo_b, q8b);
                    /* vmmlaq_s32 lanes are [d0,d0,d1,d1]: lanes 0 and 3 are the two
                     * 8-value halves of the 16-value dot, so sum those two. */
                    sub_sums[j*2] += (vgetq_lane_s32(s0,0)+vgetq_lane_s32(s0,3)
                                    + vgetq_lane_s32(s1,0)+vgetq_lane_s32(s1,3)) * scales8[j*2];

                    /* Sub-block j*2+1: high nibbles vs q8[64*j+32 .. 64*j+63] */
                    const int8x16_t q8c = vld1q_s8(q8); q8 += 16;
                    const int8x16_t q8d = vld1q_s8(q8); q8 += 16;
                    int32x4_t s2 = vmmlaq_s32(vdupq_n_s32(0), q4hi_a, q8c);
                    int32x4_t s3 = vmmlaq_s32(vdupq_n_s32(0), q4hi_b, q8d);
                    sub_sums[j*2+1] += (vgetq_lane_s32(s2,0)+vgetq_lane_s32(s2,3)
                                      + vgetq_lane_s32(s3,0)+vgetq_lane_s32(s3,3)) * scales8[j*2+1];
                }

                int32_t total = 0;
                for (int j = 0; j < 8; j++) total += sub_sums[j];
                float block_sum = d * (float)total - dmin * (float)sumi;
                bias += block_sum;

#else /* basic NEON (TESTED on Pi 4 Cortex-A72, no DOTPROD/I8MM) */
                /* TODO: DOTPROD (vdotq_s32) path is not implemented.
                 * Unlike Q4_0/Q8_0 GEMM which uses neon_vdot_32 for 32-value blocks,
                 * Q4_K has 8 sub-blocks of 32 values each with independent scales.
                 * A DOTPROD variant would need per-sub-block vdotq calls followed
                 * by scalar scale multiplication. Not wired in yet.
                 * Basic NEON path: vmull_s8 + vpaddlq_s16 for int8 MAC.
                 * 4 accumulators of 4 int32 lanes each.
                 * Process 2 sub-blocks per iteration, 8 int8 MACs each. */
                for (int j = 0; j < 4; j++) {
                    const uint8x16_t q4a = vld1q_u8(q4);
                    const uint8x16_t q4b = vld1q_u8(q4 + 16);
                    q4 += 32;

                    const int8x16_t q4lo_a = vreinterpretq_s8_u8(vandq_u8(q4a, m4));
                    const int8x16_t q4lo_b = vreinterpretq_s8_u8(vandq_u8(q4b, m4));
                    const int8x16_t q4hi_a = vreinterpretq_s8_u8(vshrq_n_u8(q4a, 4));
                    const int8x16_t q4hi_b = vreinterpretq_s8_u8(vshrq_n_u8(q4b, 4));

                    /* Sub-block j*2: low nibbles (32 values) vs 32 Q8 values */
                    {
                        const int8x16_t q8a = vld1q_s8(q8); q8 += 16;
                        const int8x16_t q8b = vld1q_s8(q8); q8 += 16;
                        int16x8_t p0 = vmull_s8(vget_low_s8(q4lo_a), vget_low_s8(q8a));
                        int16x8_t p1 = vmull_s8(vget_high_s8(q4lo_a), vget_high_s8(q8a));
                        int16x8_t p2 = vmull_s8(vget_low_s8(q4lo_b), vget_low_s8(q8b));
                        int16x8_t p3 = vmull_s8(vget_high_s8(q4lo_b), vget_high_s8(q8b));
                        int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                                vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                        int32_t sc = scales8[j*2];
                        acc[0] = vmlaq_f32(acc[0], vcvtq_f32_s32(s), vdupq_n_f32(d * sc));
                    }

                    /* Sub-block j*2+1: high nibbles (32 values) vs 32 Q8 values */
                    {
                        const int8x16_t q8c = vld1q_s8(q8); q8 += 16;
                        const int8x16_t q8d = vld1q_s8(q8); q8 += 16;
                        int16x8_t p0 = vmull_s8(vget_low_s8(q4hi_a), vget_low_s8(q8c));
                        int16x8_t p1 = vmull_s8(vget_high_s8(q4hi_a), vget_high_s8(q8c));
                        int16x8_t p2 = vmull_s8(vget_low_s8(q4hi_b), vget_low_s8(q8d));
                        int16x8_t p3 = vmull_s8(vget_high_s8(q4hi_b), vget_high_s8(q8d));
                        int32x4_t s = vaddq_s32(vaddq_s32(vpaddlq_s16(p0), vpaddlq_s16(p1)),
                                                vaddq_s32(vpaddlq_s16(p2), vpaddlq_s16(p3)));
                        int32_t sc = scales8[j*2+1];
                        acc[1] = vmlaq_f32(acc[1], vcvtq_f32_s32(s), vdupq_n_f32(d * sc));
                    }
                }
                bias += -dmin * (float)sumi;
#endif /* I8MM (untested) vs basic NEON (tested) */
            }

/* TODO: I8MM output path unreachable (guarded by #if 0 above).
   Only basic NEON path is active. Remove this #if/#else once I8MM is verified. */
#if 0
            /* I8MM path: bias is the complete result */
            C[ldc * jr + ii] = bias;
#else
            /* Basic NEON path: hsum both accumulators + bias */
            float s0 = vaddvq_f32(acc[0]);
            float s1 = vaddvq_f32(acc[1]);
            C[ldc * jr + ii] = s0 + s1 + bias;
#endif
        }
    }
}

#endif /* ARM_NEON Q4_K */

/* ============================================================
 * Dispatch function
 * ============================================================ */

/* picolm_sgemm_disabled() is defined with the dispatch function below. */
static int picolm_sgemm_disabled(void);

/* ---- BF16 activation panel (see sgemm.h) ----
 *
 * The panel is a densely packed n x k block of bf16 (row stride k elements).
 * Only built when the build has ARM BF16 vector arithmetic; every function
 * returns 0 / NULL / no-op otherwise, so callers can wire it in unconditionally.
 */
size_t picolm_sgemm_bf16_panel_bytes(int n, int k) {
#ifdef PICOLM_ARM_BF16_FMA
    if (n <= 0 || k <= 0) return 0;
    if (k % 8 != 0) return 0;   /* the bfdot kernel loads 8 weights per step */
    return (size_t)n * (size_t)k * sizeof(uint16_t);
#else
    (void)n; (void)k;
    return 0;
#endif
}

int picolm_sgemm_bf16_panel_build(void *panel, const float *B, int n, int k, int ldb,
                                  int ith, int nth) {
#ifdef PICOLM_ARM_BF16_FMA
    if (!panel || !B || n <= 0 || k <= 0) return 0;
    uint16_t *bb = (uint16_t *)panel;
    /* Each thread converts its own row slice, so this composes with
     * tensor_parallel_for the same way the GEMM does. */
    int64_t r0 = JSTART(n, ith, nth), r1 = JEND(n, ith, nth);
    for (int64_t r = r0; r < r1; r++) {
        const float *src = B + (int64_t)(r * ldb);
        uint16_t *dst = bb + (size_t)r * (size_t)k;
        int64_t i = 0;
        /* f32 -> bf16, four lanes at a time, WITHOUT relying on the ARM BF16
         * extension.
         *
         * bf16 is just the top 16 bits of an fp32, so the whole conversion is a
         * shift plus a round-to-nearest-even bias -- the same arithmetic the
         * scalar tail below does, which is why the two agree exactly.
         *
         * Deliberately not vcvt_bf16_f32()/vcvtnq_bf16_f32(): the first returns
         * bfloat16x4_t, which cannot be passed straight to vst1_u16() (a hard
         * error on the aarch64 CI runner, gcc 13), and the second only exists
         * when the compiler enables the BF16 ISA, which -march=native does not
         * do on every ARM core (e.g. the Pi 4). integer shifts are baseline
         * NEON on armv7 and aarch64 alike. */
        for (; i + 4 <= k; i += 4) {
            uint32x4_t u = vreinterpretq_u32_f32(vld1q_f32(src + i));
            uint32x4_t lsb = vandq_u32(vshrq_n_u32(u, 16), vdupq_n_u32(1u));
            uint32x4_t rnd = vaddq_u32(vaddq_u32(u, vdupq_n_u32(0x7fffu)), lsb);
            vst1_u16(dst + i, vmovn_u32(vshrq_n_u32(rnd, 16)));
        }
        for (; i < k; i++) {
            /* Scalar tail: round-to-nearest-even, matching the vector body. */
            union { float f; uint32_t u; } v;
            v.f = src[i];
            uint32_t lsb = (v.u >> 16) & 1u;
            dst[i] = (uint16_t)((v.u + 0x7fffu + lsb) >> 16);
        }
    }
    return 1;
#else
    (void)panel; (void)B; (void)n; (void)k; (void)ldb; (void)ith; (void)nth;
    return 0;
#endif
}

int picolm_sgemm_bf16_panel(int m, int n, int k,
                            const void *A, int lda,
                            const void *panel,
                            float *C, int ldc,
                            int ith, int nth) {
#ifdef PICOLM_ARM_BF16_FMA
    if (!A || !panel || !C) return 0;
    if (m < 4 || n < 2 || k < 8 || m % 4 != 0 || k % 8 != 0) return 0;
    if (picolm_sgemm_disabled()) return 0;
    sgemm_bf16_panel_bfdot(m, n, k, (const uint16_t *)A, lda,
                           (const uint16_t *)panel, k, C, ldc, ith, nth);
    return 1;
#else
    (void)m; (void)n; (void)k; (void)A; (void)lda; (void)panel;
    (void)C; (void)ldc; (void)ith; (void)nth;
    return 0;
#endif
}

static int picolm_sgemm_disabled(void) {
    static int checked = 0, disabled = 0, notified = 0;
    if (!checked) {
        const char *sv = getenv("PICOLM_SGEMM");
        if (sv) {
            disabled = (sv[0] == '0' || (sv[0] == 'f' && sv[1] == 'a'));
            if (disabled && !notified) {
                fprintf(stderr, "WARN: PICOLM_SGEMM=%s -- tiled GEMM disabled, using scalar vec_dot fallback\n", sv);
                notified = 1;
            }
        }
        checked = 1;
    }
    return disabled;
}

int picolm_sgemm(int m, int n, int k,
                 const void *A, int lda,
                 const void *B, int ldb,
                 float *C, int ldc,
                 int Atype, int Btype,
                 int ith, int nth) {
    if (picolm_sgemm_disabled()) return 0;
    if (!A || !B || !C) return 0;
    if (m < 4 || n < 2 || k < 1)
        return 0;

    if (Atype == GGUF_TYPE_F32 && Btype == GGUF_TYPE_F32) {
#if defined(__AVX512F__)
        if (k % 16 == 0 && m % 4 == 0) { sgemm_f32_f32(m,n,k,(const float*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__AVX__) || defined(__AVX2__)
        if (k % 8 == 0 && m % 4 == 0) { sgemm_f32_f32(m,n,k,(const float*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__SSE__)
        if (k % 4 == 0 && m % 4 == 0) { sgemm_f32_f32(m,n,k,(const float*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__ARM_NEON)
        if (n < 4) return 0;
        if (k % 4 == 0 && m % 4 == 0) { sgemm_f32_f32(m,n,k,(const float*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__ALTIVEC__)
        if (k % 4 == 0 && m % 4 == 0 && !PICOLM_NOSGEMM) { sgemm_f32_f32(m,n,k,(const float*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__riscv_v_intrinsic)
        if (m % 4 == 0) { sgemm_f32_f32(m,n,k,(const float*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#endif
    }
    if (Atype == GGUF_TYPE_F16 && Btype == GGUF_TYPE_F32) {
#if defined(__AVX512F__)
        if (k % 16 == 0 && m % 4 == 0) { sgemm_f16_f32(m,n,k,(const uint16_t*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__AVX__) || defined(__AVX2__)
#if defined(__F16C__)
        if (k % 8 == 0 && m % 4 == 0) { sgemm_f16_f32(m,n,k,(const uint16_t*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#endif
#elif defined(__ARM_NEON)
        if (n < 4) return 0;
        if (k % 4 == 0 && m % 4 == 0) { sgemm_f16_f32(m,n,k,(const uint16_t*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__ALTIVEC__)
        if (k % 4 == 0 && m % 4 == 0 && !PICOLM_NOSGEMM) { sgemm_f16_f32_altivec(m,n,k,(const uint16_t*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#endif
    }
    if (Atype == GGUF_TYPE_F16 && Btype == GGUF_TYPE_F16) {
#if defined(__AVX512F__)
        if (k % 16 == 0 && m % 4 == 0) { sgemm_f16_f16(m,n,k,(const uint16_t*)A,lda,(const uint16_t*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__AVX__) || defined(__AVX2__)
#if defined(__F16C__)
        if (k % 8 == 0 && m % 4 == 0) { sgemm_f16_f16(m,n,k,(const uint16_t*)A,lda,(const uint16_t*)B,ldb,C,ldc,ith,nth); return 1; }
#endif
#elif defined(__ARM_FEATURE_FP16_VECTOR_ARITHMETIC)
        if (n >= 8 && m % 4 == 0) { sgemm_f16_f16(m,n,k,(const uint16_t*)A,lda,(const uint16_t*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__ALTIVEC__)
        if (k % 4 == 0 && m % 4 == 0 && !PICOLM_NOSGEMM) { sgemm_f16_f16_altivec(m,n,k,(const uint16_t*)A,lda,(const uint16_t*)B,ldb,C,ldc,ith,nth); return 1; }
#endif
    }

    /* BF16 weights: A=BF16 (uint16), B=F32 or BF16.
     *
     * k must be a multiple of the kernel's KN (16 on AVX-512, 8 on AVX2 and
     * NEON): the kernels load whole KN-wide vectors and have no scalar tail for
     * the weights. m must be a multiple of RM=4 -- the row grid is
     * yt = m/(RM*BM), which silently drops a partial block otherwise. */
    if (Atype == GGUF_TYPE_BF16) {
        if (Btype == GGUF_TYPE_F32) {
#if defined(__AVX512F__)
            if (k % 16 == 0 && m % 4 == 0) { sgemm_bf16_f32(m,n,k,(const uint16_t*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__AVX2__)
            if (k % 8 == 0 && m % 4 == 0) { sgemm_bf16_f32(m,n,k,(const uint16_t*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__ARM_NEON)
            if (k % 8 == 0 && m % 4 == 0) { sgemm_bf16_f32(m,n,k,(const uint16_t*)A,lda,(const float*)B,ldb,C,ldc,ith,nth); return 1; }
#endif
        }
        if (Btype == GGUF_TYPE_BF16) {
#if defined(__AVX512F__)
            if (k % 16 == 0 && m % 4 == 0) { sgemm_bf16_bf16(m,n,k,(const uint16_t*)A,lda,(const uint16_t*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__AVX2__)
            if (k % 8 == 0 && m % 4 == 0) { sgemm_bf16_bf16(m,n,k,(const uint16_t*)A,lda,(const uint16_t*)B,ldb,C,ldc,ith,nth); return 1; }
#elif defined(__ARM_NEON)
            if (k % 8 == 0 && m % 4 == 0) { sgemm_bf16_bf16(m,n,k,(const uint16_t*)A,lda,(const uint16_t*)B,ldb,C,ldc,ith,nth); return 1; }
#endif
        }
    }

    /* Quantized GEMM: A=quantized weights, B=Q8_0 pre-quantized activations
     * k is number of blocks (k_blocks), each block has 32 values. */
    /* TODO: Add IQ4_NL GEMM path (Atype==GGUF_TYPE_IQ4_NL, Btype==GGUF_TYPE_Q8_0).
     * IQ4_NL uses a 16-entry LUT (kvalues_iq4nl) for dequant instead of linear
     * (qs-8)*d scaling. Requires a new kernel with LUT-based dequant inside the
     * GEMM tile. PicoLM currently lacks IQ4_NL vec_dot/quant support, so this
     * is blocked on adding IQ4_NL to quant.c first.
     * llama.cpp reference: tinyBLAS_Q0_AVX<block_iq4_nl, block_q8_0, float> in
     * ggml/src/ggml-cpu/llamafile/sgemm.cpp case GGML_TYPE_IQ4_NL. */

    /* Quantized GEMM: A=quantized weights, B=Q8_0 pre-quantized activations
     * k is number of blocks (k_blocks), each block has 32 values.
     *
     * TODO: AVX2 non-delta paths are BROKEN. sgemm_q4_load_qs, sgemm_q5_load_qs,
     * sgemm_q8_load_qs are called but never defined anywhere. Would cause linker
     * errors if this dispatch arm is reached on AVX2. tensor.c always passes
     * Btype=F32 for AVX2 (line 2313), so these are currently unreachable.
     * To fix: either port the AVX2 QxQ8 kernels from llama.cpp, or remove the
     * #if AVX2 blocks and fall through to NEON-only or _d path. */
    if (Btype == GGUF_TYPE_Q8_0 && m % 4 == 0 && n >= 2 && k >= 1) {
        if (Atype == GGUF_TYPE_Q8_0) {
#if defined(__AVX2__)
            /* TODO: DEAD/BROKEN - sgemm_q8_load_qs not defined. Would link-fail. */
            sgemm_q8_load_qs(m, n, k, (const block_q8_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth);
            return 1;
#elif defined(__ARM_NEON)
            sgemm_q8_q8_neon(m, n, k, (const block_q8_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth);
            return 1;
#endif
        } else if (Atype == GGUF_TYPE_Q4_0) {
#if defined(__AVX2__)
            /* TODO: DEAD/BROKEN - sgemm_q4_load_qs not defined. Would link-fail. */
            sgemm_q4_load_qs(m, n, k, (const block_q4_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth);
            return 1;
#elif defined(__ARM_NEON)
            { static int t_q4nd; if(getenv("PICOLM_DISPATCH")&&!t_q4nd) { t_q4nd=1; fprintf(stderr,"TRACE kernel: sgemm_q4_q8_neon (non-delta)\n"); }
            sgemm_q4_q8_neon(m, n, k, (const block_q4_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth); }
            return 1;
#endif
        } else if (Atype == GGUF_TYPE_Q5_0) {
#if defined(__AVX2__)
            /* TODO: DEAD/BROKEN - sgemm_q5_load_qs not defined. Would link-fail. */
            sgemm_q5_load_qs(m, n, k, (const block_q5_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth);
            return 1;
#elif defined(__ARM_NEON)
            { static int t_q5nd; if(getenv("PICOLM_DISPATCH")&&!t_q5nd) { t_q5nd=1; fprintf(stderr,"TRACE kernel: sgemm_q5_q8_neon (non-delta)\n"); }
            sgemm_q5_q8_neon(m, n, k, (const block_q5_0*)A, lda, (const block_q8_0*)B, ldb, C, ldc, ith, nth); }
            return 1;
#endif
        }
    }

    return 0;
}

/* Dispatch with pre-converted activation deltas (B_d).
 * ldb_d = stride in floats for B_d (typically k_blocks).
 * Uses _mm_cvtph_ps for weight delta conversion when F16C available. */
int picolm_sgemm_d(int m, int n, int k_blocks,
                   const void *A, int lda,
                   const block_q8_0 *B, int ldb,
                   const float *B_d, int ldb_d,
                   float *C, int ldc,
                   int Atype,
                   int ith, int nth) {
    (void)lda; (void)ldb; (void)ldb_d; (void)ldc;
    if (picolm_sgemm_disabled()) return 0;
    if (!A || !B || !B_d || !C) return 0;
    static int traced;
    if (getenv("PICOLM_DISPATCH") && !traced && ith == 0) {
        traced = 1;
        const char *qname = Atype == GGUF_TYPE_Q8_0 ? "Q8_0" : Atype == GGUF_TYPE_Q4_0 ? "Q4_0" : Atype == GGUF_TYPE_Q5_0 ? "Q5_0" : "UNK";
        fprintf(stderr, "TRACE picolm_sgemm_d: m=%d n=%d k=%d type=%s nth=%d\n", m, n, k_blocks, qname, nth);
    }
    if (m < 4 || n < 2 || k_blocks < 1)
        return 0;
#if defined(__AVX2__) && defined(__F16C__)
#if defined(__AVX512VNNI__) && defined(__AVX512VL__)
    /* AVX-512VL VNNI Q8_0 GEMM (8-row R8 repack on the fly, 12-column register tile). The d4
     * kernel below is plain AVX2 maddubs even in AVX-512 builds. PICOLM_Q8_VNNI=0 disables;
     * PICOLM_Q8_VNNI_MIN_N (default 32) = smallest batch worth the per-group repack. */
    if (Atype == GGUF_TYPE_Q8_0 || Atype == GGUF_TYPE_Q4_0 || Atype == GGUF_TYPE_IQ4_NL) {
        static int vnni_en = -1, q4_en = 1, vnni_min_n = 32;
        if (vnni_en < 0) {
            const char *e = getenv("PICOLM_Q8_VNNI"), *mn = getenv("PICOLM_Q8_VNNI_MIN_N"), *q4 = getenv("PICOLM_Q4_R8");
            if (mn && atoi(mn) > 0) vnni_min_n = atoi(mn);
            if (q4 && q4[0] == '0') q4_en = 0;
            vnni_en = !(e && e[0] == '0');
        }
        if (vnni_en && (Atype == GGUF_TYPE_Q8_0 || q4_en) && n >= vnni_min_n && (m % 8) == 0 && picolm_r8_big_enough(m, k_blocks) &&
            picolm_sgemm_r8dec_vnni(Atype, m, n, k_blocks, A, lda, B, ldb, C, ldc, ith, nth)) {
            static int t_vnni[32]; if (getenv("PICOLM_DISPATCH") && !t_vnni[Atype & 31]) { t_vnni[Atype & 31] = 1; fprintf(stderr, "TRACE kernel: picolm_sgemm_r8dec_vnni (type %d)\n", (int)Atype); }
            return 1;
        }
    }
#else
    /* Plain AVX2 (no VNNI): repack to R8 per group + panel-blocked tile. PICOLM_Q8_AVX2T=0 disables;
     * PICOLM_Q8_VNNI_MIN_N (default 32) = smallest batch. */
    if (Atype == GGUF_TYPE_Q8_0 || Atype == GGUF_TYPE_Q4_0 || Atype == GGUF_TYPE_IQ4_NL) {
        static int t_en = -1, q4_en = 1, t_min_n = 32;
        if (t_en < 0) {
            const char *e = getenv("PICOLM_Q8_AVX2T"), *mn = getenv("PICOLM_Q8_VNNI_MIN_N"), *q4 = getenv("PICOLM_Q4_R8");
            if (mn && atoi(mn) > 0) t_min_n = atoi(mn);
            if (q4 && q4[0] == '0') q4_en = 0;
            t_en = !(e && e[0] == '0');
        }
        if (t_en && (Atype == GGUF_TYPE_Q8_0 || q4_en) && n >= t_min_n && (m % 8) == 0 && picolm_r8_big_enough(m, k_blocks) &&
            picolm_sgemm_r8dec_avx2t(Atype, m, n, k_blocks, A, lda, B, ldb, C, ldc, ith, nth)) {
            static int t_tr[32]; if (getenv("PICOLM_DISPATCH") && !t_tr[Atype & 31]) { t_tr[Atype & 31] = 1; fprintf(stderr, "TRACE kernel: picolm_sgemm_r8dec_avx2t (type %d)\n", (int)Atype); }
            return 1;
        }
    }
#endif
    /* Prefer 4x4 tiles (RN=4) when n >= 4: better activation cache reuse */
    if (Atype == GGUF_TYPE_Q8_0) {
        if (n >= 4) { sgemm_qg_q8_qs_d4(m, n, k_blocks, (const block_q8_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth); return 1; }
        sgemm_qg_q8_qs_d(m, n, k_blocks, (const block_q8_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth);
        return 1;
    } else if (Atype == GGUF_TYPE_Q4_0) {
        if (n >= 4) { sgemm_qg_q4_qs_d4(m, n, k_blocks, (const block_q4_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth); return 1; }
        sgemm_qg_q4_qs_d(m, n, k_blocks, (const block_q4_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth);
        return 1;
    } else if (Atype == GGUF_TYPE_Q5_0) {
        if (n >= 4) { sgemm_qg_q5_qs_d4(m, n, k_blocks, (const block_q5_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth); return 1; }
        sgemm_qg_q5_qs_d(m, n, k_blocks, (const block_q5_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth);
        return 1;
    } else if (Atype == GGUF_TYPE_IQ4_NL) {
        if (n >= 4) { sgemm_qg_iq4nl_qs_d4(m, n, k_blocks, (const block_iq4_nl*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth); return 1; }
        sgemm_qg_iq4nl_qs_d(m, n, k_blocks, (const block_iq4_nl*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth);
        return 1;
    } else if (Atype == GGUF_TYPE_MXFP4) {
        /* MXFP4 weights (17-byte blocks, E8M0 scale byte) x Q8_0 activations.
         * Uses the same AVX2 QGEMM tiles as Q4_0/IQ4_NL but with the E8M0
         * delta loader (QG_DA4_MXFP4) and the kvalues_mxfp4 nibble LUT. */
        if (n >= 4) { sgemm_qg_mxfp4_qs_d4(m, n, k_blocks, (const block_mxfp4*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth); return 1; }
        sgemm_qg_mxfp4_qs_d(m, n, k_blocks, (const block_mxfp4*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth);
        return 1;
    }
#elif defined(__ARM_NEON)
    /* NEON: use vdotq_s32 (DOTPROD) or vmmlaq_s32 (I8MM) with pre-converted deltas.
     * Pi 4 (Cortex-A72) has DOTPROD but not I8MM.
     * Prefer 4x4 tiles when n >= 4 for better cache reuse. */
    /* sgemm_q0_neon_fast.c covers Q8_0/Q4_0/Q5_0/Q5_1 with a DOTPROD core, no
     * per-block int->float conversion, and a hoisted weight delta.
     * PICOLM_Q0_FAST=0 reverts to the generic NEON_QGEMM macros below. */
    {
        static int q0_fast = -1;
        if (q0_fast < 0) { const char *e = getenv("PICOLM_Q0_FAST");
                           q0_fast = !(e && e[0] == '0'); }
        if (q0_fast) {
            if (Atype == GGUF_TYPE_Q8_0 && sgemm_q8_0_q8_0_neon_fast(m, n, k_blocks * 32, A, B, B_d, C, (size_t)ldc, ith, nth)) return 1;
            if (Atype == GGUF_TYPE_Q4_0 && sgemm_q4_0_q8_0_neon_fast(m, n, k_blocks * 32, A, B, B_d, C, (size_t)ldc, ith, nth)) return 1;
            if (Atype == GGUF_TYPE_Q5_0 && sgemm_q5_0_q8_0_neon_fast(m, n, k_blocks * 32, A, B, B_d, C, (size_t)ldc, ith, nth)) return 1;
            if (Atype == GGUF_TYPE_Q5_1 && sgemm_q5_1_q8_0_neon_fast(m, n, k_blocks * 32, A, B, B_d, C, (size_t)ldc, ith, nth)) return 1;
        }
    }
    if (Atype == GGUF_TYPE_Q8_0) {
        if (n >= 4) { sgemm_neon_q8_qs_d4(m, n, k_blocks, (const block_q8_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth); return 1; }
        sgemm_neon_q8_qs_d(m, n, k_blocks, (const block_q8_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth);
        return 1;
    } else if (Atype == GGUF_TYPE_Q4_0) {
        static int t_d4; if(n >= 4) { if(getenv("PICOLM_DISPATCH")&&!t_d4) { t_d4=1; fprintf(stderr,"TRACE kernel: sgemm_neon_q4_qs_d4\n"); } sgemm_neon_q4_qs_d4(m, n, k_blocks, (const block_q4_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth); return 1; }
        static int t_d; if(getenv("PICOLM_DISPATCH")&&!t_d) { t_d=1; fprintf(stderr,"TRACE kernel: sgemm_neon_q4_qs_d\n"); }
        sgemm_neon_q4_qs_d(m, n, k_blocks, (const block_q4_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth);
        return 1;
    } else if (Atype == GGUF_TYPE_Q5_0) {
        static int t5_d4; if(n >= 4) { if(getenv("PICOLM_DISPATCH")&&!t5_d4) { t5_d4=1; fprintf(stderr,"TRACE kernel: sgemm_neon_q5_qs_d4\n"); } sgemm_neon_q5_qs_d4(m, n, k_blocks, (const block_q5_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth); return 1; }
        static int t5_d; if(getenv("PICOLM_DISPATCH")&&!t5_d) { t5_d=1; fprintf(stderr,"TRACE kernel: sgemm_neon_q5_qs_d\n"); }
        sgemm_neon_q5_qs_d(m, n, k_blocks, (const block_q5_0*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth);
        return 1;
    } else if (Atype == GGUF_TYPE_IQ4_NL) {
        /* sgemm_iq4nl_neon_fast.c: DOTPROD/I8MM core, per-block int->float
         * conversion hoisted across 4 rows, 12x22 tiles. Measured 21.3 ->
         * 37.2 GFLOPS at m=1024 n=44 k=4096 (1.74x) on a Cortex-A720.
         * PICOLM_IQ4NL_FAST=0 falls back to the generic NEON_QGEMM macros. */
        static int fast_en = -1;
        if (fast_en < 0) { const char *e = getenv("PICOLM_IQ4NL_FAST");
                           fast_en = !(e && e[0] == '0'); }
        if (fast_en && sgemm_iq4_nl_q8_0_neon_fast(m, n, k_blocks * 32, A, B, B_d, C, (size_t)ldc, ith, nth))
            return 1;
        if (n >= 4) { sgemm_neon_iq4nl_qs_d4(m, n, k_blocks, (const block_iq4_nl*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth); return 1; }
        sgemm_neon_iq4nl_qs_d(m, n, k_blocks, (const block_iq4_nl*)A, lda, B, ldb, B_d, ldb_d, C, ldc, ith, nth);
        return 1;
    }
#endif
    return 0;
}

/* ================================================================
 * Cross-platform GEMM self-test (PICOLM_GEMM_TEST=1).
 *
 * Deterministic LCG inputs, bit-exact comparison between platforms
 * (AVX2/AVX-512 reference vs NEON). Covers:
 *   1. quantize_row_q8_0 (activation quantizer identity)
 *   2. vec_dot_q8_0_q8_0_deltas, vec_dot_q4_0_q8_0 (decode)
 *   3. picolm_sgemm_d with Q8_0/Q4_0 A, various tile shapes
 * Outputs raw hex float bits so any 1-ulp difference is visible.
 * ================================================================ */
void picolm_gemm_selftest(void);

static uint32_t gemm_st_rand(uint32_t *s) {
    *s = *s * 1664525u + 1013904223u;
    return *s;
}

static float gemm_st_frand(uint32_t *s, float lo, float hi) {
    return lo + (hi - lo) * ((float)(gemm_st_rand(s) >> 8) / 16777216.0f);
}

static uint32_t gemm_st_fnv(const void *data, size_t len, uint32_t h) {
    const unsigned char *p = (const unsigned char *)data;
    for (size_t i = 0; i < len; i++) { h ^= p[i]; h *= 16777619u; }
    return h;
}

static void gemm_st_dump_f32(const char *tag, const float *v, int n, uint32_t *hash) {
    for (int i = 0; i < n; i++) {
        uint32_t bits; memcpy(&bits, &v[i], 4);
        *hash = gemm_st_fnv(&v[i], 4, *hash);
        if (i < 4)
            printf("SELFTEST %s[%d] = %08x (%.6e)\n", tag, i, bits, v[i]);
    }
}

void picolm_gemm_selftest(void) {
    uint32_t rng = 0x12345678u;
    uint32_t hash = 0x811c9dc5u;
    const int k_blocks = 4;   /* 128 elements */
    const int n_val = k_blocks * 32;
    const int m = 8, n = 4;   /* 4x4 tile */

    printf("SELFTEST: platform=%s\n",
#if defined(PICOLM_AVX512)
        "AVX512"
#elif defined(PICOLM_AVX2)
        "AVX2"
#elif defined(PICOLM_I8MM)
        "I8MM"
#elif defined(PICOLM_NEON)
        "NEON"
#else
        "SCALAR"
#endif
    );

    /* ---- 1. quantize_row_q8_0 identity ---- */
    {
        float x[64];
        for (int i = 0; i < 64; i++) x[i] = gemm_st_frand(&rng, -2.0f, 2.0f);
        block_q8_0 q[2];
        quantize_row_q8_0(x, q, 64);
        for (int b = 0; b < 2; b++) {
            printf("SELFTEST quant_q8_0[%d].d = %04x\n", b, q[b].d);
            for (int j = 0; j < 4; j++)
                printf("SELFTEST quant_q8_0[%d].qs[%d..%d] = %02x %02x %02x %02x\n",
                       b, j*8, j*8+7,
                       (uint8_t)q[b].qs[j*8], (uint8_t)q[b].qs[j*8+1],
                       (uint8_t)q[b].qs[j*8+2], (uint8_t)q[b].qs[j*8+3]);
            hash = gemm_st_fnv(&q[b], sizeof(block_q8_0), hash);
        }
    }

    /* ---- 2. vec_dot identity ---- */
    {
        block_q8_0 *w8 = malloc(sizeof(block_q8_0) * m * k_blocks);
        block_q4_0 *w4 = malloc(sizeof(block_q4_0) * m * k_blocks);
        block_q8_0 *xq = malloc(sizeof(block_q8_0) * k_blocks);
        float *xd = malloc(sizeof(float) * k_blocks);
        for (int i = 0; i < m * k_blocks; i++) {
            for (int j = 0; j < 32; j++)
                w8[i].qs[j] = (int8_t)(gemm_st_rand(&rng) >> 24);
            for (int j = 0; j < 16; j++)
                w4[i].qs[j] = (uint8_t)(gemm_st_rand(&rng) >> 24);
            w8[i].d = fp32_to_fp16(gemm_st_frand(&rng, 0.001f, 0.05f));
            w4[i].d = fp32_to_fp16(gemm_st_frand(&rng, 0.001f, 0.05f));
        }
        for (int i = 0; i < k_blocks; i++) {
            for (int j = 0; j < 32; j++) {
                int8_t v = (int8_t)(gemm_st_rand(&rng) >> 24);
                if (v == -128) v = -127; /* quantizer saturates to [-127,127] */
                xq[i].qs[j] = v;
            }
            xq[i].d = fp32_to_fp16(gemm_st_frand(&rng, 0.001f, 0.05f));
            xd[i] = fp16_to_fp32_lookup(xq[i].d);
        }
        float vd;
        vd = vec_dot_q8_0_q8_0_deltas(xq, xd, w8, n_val);
        gemm_st_dump_f32("vecdot_q8_deltas", &vd, 1, &hash);
        vd = vec_dot_q4_0_q8_0(w4, xq, n_val);
        gemm_st_dump_f32("vecdot_q4_0_q8_0", &vd, 1, &hash);
        free(w8); free(w4); free(xq); free(xd);
    }

    /* ---- 3. picolm_sgemm_d Q8_0 x Q8_0 ---- */
    {
        block_q8_0 *A = malloc(sizeof(block_q8_0) * m * k_blocks);
        block_q8_0 *B = malloc(sizeof(block_q8_0) * n * k_blocks);
        float *B_d = malloc(sizeof(float) * n * k_blocks);
        float *C = malloc(sizeof(float) * m * n);
        for (int i = 0; i < m * k_blocks; i++) {
            for (int j = 0; j < 32; j++)
                A[i].qs[j] = (int8_t)(gemm_st_rand(&rng) >> 24);
            A[i].d = fp32_to_fp16(gemm_st_frand(&rng, 0.001f, 0.05f));
        }
        for (int i = 0; i < n * k_blocks; i++) {
            for (int j = 0; j < 32; j++) {
                int8_t v = (int8_t)(gemm_st_rand(&rng) >> 24);
                if (v == -128) v = -127; /* quantizer saturates to [-127,127] */
                B[i].qs[j] = v;
            }
            B[i].d = fp32_to_fp16(gemm_st_frand(&rng, 0.001f, 0.05f));
            B_d[i] = fp16_to_fp32_lookup(B[i].d);
        }
        memset(C, 0, sizeof(float) * m * n);
        picolm_sgemm_d(m, n, k_blocks, A, k_blocks, B, k_blocks, B_d, k_blocks,
                       C, m, GGUF_TYPE_Q8_0, 0, 1);
        gemm_st_dump_f32("sgemm_d_q8", C, m * n, &hash);

        /* Scalar reference: exact int32 dot per block, scalar FP accumulate */
        for (int jj = 0; jj < n; jj++)
            for (int ii = 0; ii < m; ii++) {
                float s = 0.0f;
                for (int l = 0; l < k_blocks; l++) {
                    int32_t sumi = 0;
                    for (int j = 0; j < 32; j++)
                        sumi += (int32_t)A[(size_t)ii * k_blocks + l].qs[j] *
                                (int32_t)B[(size_t)jj * k_blocks + l].qs[j];
                    s += (float)sumi *
                         fp16_to_fp32_lookup(A[(size_t)ii * k_blocks + l].d) *
                         B_d[(size_t)jj * k_blocks + l];
                }
                printf("SELFTEST sgemm_d_q8_ref[%d] = %.6e (simd %+.6e diff %+.3e)\n",
                       jj * m + ii, s, C[jj * m + ii], C[jj * m + ii] - s);
            }

        /* n=2: TILE_4x2 path */
        memset(C, 0, sizeof(float) * m * n);
        picolm_sgemm_d(m, 2, k_blocks, A, k_blocks, B, k_blocks, B_d, k_blocks,
                       C, m, GGUF_TYPE_Q8_0, 0, 1);
        gemm_st_dump_f32("sgemm_d_q8_n2", C, m * 2, &hash);

        /* n=3: TILE_4xN tail path */
        memset(C, 0, sizeof(float) * m * n);
        picolm_sgemm_d(m, 3, k_blocks, A, k_blocks, B, k_blocks, B_d, k_blocks,
                       C, m, GGUF_TYPE_Q8_0, 0, 1);
        gemm_st_dump_f32("sgemm_d_q8_n3", C, m * 3, &hash);
        free(A); free(B); free(B_d); free(C);
    }

    /* ---- 4. picolm_sgemm_d Q4_0 x Q8_0 ---- */
    {
        block_q4_0 *A = malloc(sizeof(block_q4_0) * m * k_blocks);
        block_q8_0 *B = malloc(sizeof(block_q8_0) * n * k_blocks);
        float *B_d = malloc(sizeof(float) * n * k_blocks);
        float *C = malloc(sizeof(float) * m * n);
        for (int i = 0; i < m * k_blocks; i++) {
            for (int j = 0; j < 16; j++)
                A[i].qs[j] = (uint8_t)(gemm_st_rand(&rng) >> 24);
            A[i].d = fp32_to_fp16(gemm_st_frand(&rng, 0.001f, 0.05f));
        }
        for (int i = 0; i < n * k_blocks; i++) {
            for (int j = 0; j < 32; j++) {
                int8_t v = (int8_t)(gemm_st_rand(&rng) >> 24);
                if (v == -128) v = -127; /* quantizer saturates to [-127,127] */
                B[i].qs[j] = v;
            }
            B[i].d = fp32_to_fp16(gemm_st_frand(&rng, 0.001f, 0.05f));
            B_d[i] = fp16_to_fp32_lookup(B[i].d);
        }
        memset(C, 0, sizeof(float) * m * n);
        picolm_sgemm_d(m, n, k_blocks, A, k_blocks, B, k_blocks, B_d, k_blocks,
                       C, m, GGUF_TYPE_Q4_0, 0, 1);
        gemm_st_dump_f32("sgemm_d_q4", C, m * n, &hash);
        free(A); free(B); free(B_d); free(C);
    }

    printf("SELFTEST: hash = %08x\n", hash);
}

/* Per-block fp32 deltas for a Q8_0-family activation buffer.
 *
 * picolm_sgemm_d() takes the activation scale twice: inside the block_q8_0
 * header (fp16) and as a parallel fp32 array. The array cannot be recovered
 * from the header alone, because fp16 rounding is lossy -- matmul() builds it
 * from the ORIGINAL floats as amax/127, and using the fp16 round-trip instead
 * shifts results by ~1.3e-4 relative (measured; it is exactly why a batched
 * prefill once disagreed with the same row computed by matmul()).
 *
 * This recomputes amax/127 from the int8 payload. The quantiser produced each
 * block with id = 127/amax, so amax = max|q| * delta and delta = amax/127
 * follows -- reproducing matmul()'s deltas without the original floats, which
 * the multi engine no longer has once a job has been quantised.
 *
 * `act` is n_batch rows of block_q8_0; writes n_batch*(n/32) floats into `d`. */
void sgemm_q8_0_act_deltas(const void *act, int n_batch, int n, float *d)
{
    if (!act || !d || n_batch < 1 || n < 32 || (n % 32) != 0) return;
    const int nb = n / 32;
    const block_q8_0 *b = (const block_q8_0 *)act;
    for (int r = 0; r < n_batch; r++) {
        for (int i = 0; i < nb; i++) {
            const block_q8_0 *blk = &b[(size_t)r * nb + i];
            int amax = 0;
            for (int j = 0; j < 32; j++) {
                const int q = blk->qs[j];
                const int a = q < 0 ? -q : q;
                if (a > amax) amax = a;
            }
            const float dt = fp16_to_fp32(blk->d);
            d[(size_t)r * nb + i] = (amax > 0) ? (float)amax * dt / 127.0f : dt;
        }
    }
}

/* Q4_K x Q8_K GEMM public API. Called from tensor.c.
 * m = weight rows (d), n = activation rows (n_batch)
 * k_blocks_q4k = n_values / 256
 * lda_q4k = k_blocks_q4k (stride in block_q4_K units)
 * ldb_q8k = k_blocks_q4k (stride in block_q8_K units) */
int picolm_sgemm_d_q4k(int m, int n, int k_blocks_q4k,
                       const void *A, int lda_q4k,
                       const void *B, int ldb_q8k,
                       float *C, int ldc,
                       int ith, int nth) {
    if (picolm_sgemm_disabled()) return 0;
    if (!A || !B || !C) return 0;
#if defined(__AVX2__) && defined(__F16C__)
    if (m < 1 || n < 1 || k_blocks_q4k < 1)
        return 0;
    /* Decode-once R8 path (VNNI / AVX2) for big shapes; decode-once multi-column
     * dot when contiguous (avoids re-decoding each Q4_K block per column). */
    if (sgemm_q4_k_q8_k_fast(m, n, k_blocks_q4k, A, lda_q4k, B, ldb_q8k, C, (size_t)ldc, ith, nth)) return 1;
    if (lda_q4k == k_blocks_q4k && ldb_q8k == k_blocks_q4k && nth >= 1 && ith >= 0 && ith < nth) {
        const int gpt = (m + nth - 1) / nth;
        const int r0 = ith * gpt;
        const int r1 = (ith + 1) * gpt < m ? (ith + 1) * gpt : m;
        const size_t ys = (size_t)k_blocks_q4k * sizeof(block_q8_K);
        const size_t rb = (size_t)k_blocks_q4k * sizeof(block_q4_K);
        const int k = k_blocks_q4k * QK_K;
        float tmp[64];
        for (int i = r0; i < r1; ++i) {
            const char *wr = (const char *)A + (size_t)i * rb;
            for (int c0 = 0; c0 < n; c0 += 64) {
                const int nc = n - c0 < 64 ? n - c0 : 64;
                vec_dot_q4_K_q8_K_cols(wr, (const char *)B + (size_t)c0 * ys, ys, nc, k, tmp);
                for (int c = 0; c < nc; ++c) C[(size_t)(c0 + c) * (size_t)ldc + i] = tmp[c];
            }
        }
        return 1;
    }
    sgemm_q4k_q8k_d4(m, n, k_blocks_q4k, (const block_q4_K*)A, lda_q4k,
                     (const block_q8_K*)B, ldb_q8k, C, ldc, ith, nth);
    return 1;
#elif defined(__AVX__) || defined(__AVX2__)
    if (m < 1 || n < 1 || k_blocks_q4k < 1)
        return 0;
    sgemm_q4k_q8k_d4(m, n, k_blocks_q4k, (const block_q4_K*)A, lda_q4k,
                     (const block_q8_K*)B, ldb_q8k, C, ldc, ith, nth);
    return 1;
#elif defined(__ARM_NEON)
    /* sgemm_q4k_q8k_neon picks I8MM (vmmlaq_s32) when the target has
     * __ARM_FEATURE_MATMUL_INT8, DOTPROD is not used there, and falls back to
     * basic NEON (vmull_s8) otherwise. */
    if (m < 1 || n < 1 || k_blocks_q4k < 1)
        return 0;
    sgemm_q4k_q8k_neon(m, n, k_blocks_q4k, (const block_q4_K*)A, lda_q4k,
                       (const block_q8_K*)B, ldb_q8k, C, ldc, ith, nth);
    return 1;
#else
    return 0;
#endif
}

/* IQ4_XS x Q8_K GEMV/GEMM kernels live in sgemm_iq4_xs.c */
