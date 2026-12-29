/* IQ5_K GEMV + GEMM benchmark. Usage: bench_iq5_k [nrows ncols k] */
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <time.h>
#include "quant.h"
static unsigned s=12345; static float rndf(void){s=s*1664525u+1013904223u; return ((s>>8)&0xffffff)/16777216.0f-0.5f;}
static double now(void){struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec+t.tv_nsec*1e-9;}
extern void fp16_table_init(void);
int main(int argc,char**argv){
 fp16_table_init();
 int nrows=argc>1?atoi(argv[1]):6656, ncols=argc>2?atoi(argv[2]):70, k=argc>3?atoi(argv[3]):6656;
 block_iq5_k *W=malloc((size_t)nrows*(k/256)*sizeof(block_iq5_k));
 block_q8_K *A=malloc((size_t)ncols*(k/256)*sizeof(block_q8_K));
 float *x=malloc(k*sizeof(float)), *out=malloc((size_t)nrows*ncols*sizeof(float));
 for(int r=0;r<nrows;r++){for(int i=0;i<k;i++)x[i]=rndf()*2; quantize_row_iq5_k(x,W+(size_t)r*(k/256),k);}
 for(int c=0;c<ncols;c++){for(int i=0;i<k;i++)x[i]=rndf()*1.5f; quantize_row_q8_K(x,A+(size_t)c*(k/256),k);}
 /* GEMV: one row, k=6656 */
 { double t0=now(); int rep=200; for(int j=0;j<rep;j++) out[0]=vec_dot_iq5_k_q8_k(W,A,k);
   double dt=now()-t0; printf("GEMV k=%d: %.1f Mvec/s (%.0f GB/s wts)\n",k,rep/dt, rep*(double)k*176/256/dt/1e9); }
 /* GEMM single-threaded, ith=0 nth=1 */
 { double t0=now(); int rc=sgemm_iq5_k_q8_k_best(nrows,ncols,k,W,A,out,nrows,0,1); double dt=now()-t0;
   printf("GEMM %dx%dx%d rc=%d: %.1f GFLOP/s, %.0f GB/s (wts)\n",nrows,ncols,k,rc,
     2.0*nrows*ncols*k/dt/1e9, (double)nrows*k*176/256/dt/1e9); }
 return 0;
}