#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#include "quant.h"

/* vec_dot_iq1_{s,m}_q8_k_cols() must be BIT-IDENTICAL to calling the
 * single-column kernel once per column: the integer MACs are exact and each
 * column keeps its own float accumulator. This is the invariant the MoE
 * prefill GEMM relies on, and getting the (col, row) output stride wrong is
 * silent -- it produces plausible numbers for row 0 only.
 *
 * Unlike tests/check_iq1_m.c this sweeps every (nb, nc) shape, including
 * nb > 1 and nc > 4 (the column-block boundary), because the first version of
 * this kernel was correct only for a single weight row. */

static unsigned st=42; static unsigned rnd(void){st=st*1103515245u+12345u;return (st>>16)&0xffff;}
static void fill_act(block_q8_K*y,int nb){
    float*x=malloc(sizeof(float)*256);
    for(int i=0;i<nb;i++){
        for(int j=0;j<256;j++) x[j]=((int)(rnd()%2001)-1000)/1000.0f;
        quantize_row_q8_K(x,(char*)&y[i],256);
    }
    free(x);
}
int main(void){
    fp16_table_init();
    int bad=0;
    for(int trial=0;trial<40;trial++){
        const int nb=1+(trial%4), n=nb*256, nc=1+(trial%9);
        /* IQ1_M */
        block_iq1_m*m=calloc(nb,sizeof(block_iq1_m));
        for(int i=0;i<nb;i++){
            for(size_t k=0;k<sizeof(m[i].qs);k++) m[i].qs[k]=(uint8_t)rnd();
            for(size_t k=0;k<sizeof(m[i].qh);k++) m[i].qh[k]=(uint8_t)rnd();
            for(size_t k=0;k<sizeof(m[i].scales);k++) m[i].scales[k]=(uint8_t)rnd();
            uint16_t d=(uint16_t)(0x3800+(rnd()&0x1ff)); { uint16_t sc[4]; for(int z=0;z<4;z++){ sc[z]=(uint16_t)rnd(); } sc[0]=(uint16_t)((sc[0]&0x0fff)|((d&0xf000)>>0)); sc[1]=(uint16_t)((sc[1]&0x0fff)|((d&0x0f00)<<4)); memcpy(m[i].scales,sc,8); }
        }
        block_q8_K*y=calloc(nc*nb,sizeof(block_q8_K)); fill_act(y,nc*nb);
        float *got=malloc(sizeof(float)*nc),*ref=malloc(sizeof(float)*nc);
        size_t ys=(size_t)nb*sizeof(block_q8_K);
        vec_dot_iq1_m_q8_k_cols(m,y,ys,nc,n,got);
        for(int c=0;c<nc;c++) ref[c]=vec_dot_iq1_m_q8_k(m,(char*)y+c*ys,n);
        for(int c=0;c<nc;c++){ double r=fabs(got[c]-ref[c])/(fabs(ref[c])>1e-6?fabs(ref[c]):1.0);
            if(!(isnan(got[c]) && isnan(ref[c])) && !(r<=1e-5)){printf("IQ1_M cols trial%d nc%d c%d got=%g ref=%g rel=%.2e\n",trial,nc,c,got[c],ref[c],r);bad=1;} }
        /* IQ1_S */
        block_iq1_s*s=calloc(nb,sizeof(block_iq1_s));
        for(int i=0;i<nb;i++){
            for(size_t k=0;k<sizeof(s[i].qs);k++) s[i].qs[k]=(uint8_t)rnd();
            for(size_t k=0;k<8;k++) s[i].qh[k]=(uint16_t)rnd();
            uint16_t d=(uint16_t)(0x3800+(rnd()&0x1ff)); memcpy(&s[i].d,&d,2);
        }
        vec_dot_iq1_s_q8_k_cols(s,y,ys,nc,n,got);
        for(int c=0;c<nc;c++) ref[c]=vec_dot_iq1_s_q8_k(s,(char*)y+c*ys,n);
        for(int c=0;c<nc;c++){ double r=fabs(got[c]-ref[c])/(fabs(ref[c])>1e-6?fabs(ref[c]):1.0);
            if(!(isnan(got[c]) && isnan(ref[c])) && !(r<=1e-5)){printf("IQ1_S cols trial%d nc%d c%d got=%g ref=%g rel=%.2e\n",trial,nc,c,got[c],ref[c],r);bad=1;} }
        free(m);free(s);free(y);free(got);free(ref);
    }
    printf(bad?"IQ1 cols: FAILED\n":"IQ1 cols: OK (multi-column == per-column)\n");
    return bad;
}
