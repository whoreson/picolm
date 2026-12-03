/* Single-thread micro-benchmark: original scalar kernels vs optimised ones. */
#include "../model_ergo.c"
#include <time.h>
int kv_mirror_ensure(model_t *m) { (void)m; return 1; }
void attention_decode(attn_group_ctx_t *g) { (void)g; }
double get_time_ms(void) { return 0; }
int g_is_prefill;
void bench_emit(int l, int p, double ms, long a, long b) { (void)l;(void)p;(void)ms;(void)a;(void)b; }
static double now(void){ struct timespec t; clock_gettime(CLOCK_MONOTONIC,&t); return t.tv_sec*1e3+t.tv_nsec/1e6; }
static void ref_relu2(float *x,int n){ for(int i=0;i<n;i++){float v=x[i]>0?x[i]:0;x[i]=v*v;} }
static void ref_rms(float *x,const float *w,int n,float e){ float s=0; for(int i=0;i<n;i++)s+=x[i]*x[i]; float inv=1.0f/sqrtf(s/n+e); for(int i=0;i<n;i++)x[i]=x[i]*inv*w[i]; }
static void ref_route(const float *lg,const float *b,int ne,int nu,int *ids,float *w,float sc){
  float p[512],bi[512]; for(int i=0;i<ne;i++){p[i]=1.0f/(1.0f+expf(-lg[i]));bi[i]=lg[i]+b[i];}
  for(int k=0;k<nu;k++){int best=0;float bv=bi[0];for(int i=1;i<ne;i++)if(bi[i]>bv){bv=bi[i];best=i;}ids[k]=best;bi[best]=-1e30f;}
  float s=0;for(int k=0;k<nu;k++){w[k]=p[ids[k]];s+=w[k];} float c=sc/s; for(int k=0;k<nu;k++)w[k]*=c; }
#define TIME(label, N, stmt) do{ double t0=now(); for(int it=0;it<(N);it++){stmt;} double dt=(now()-t0)*1e3/(N); printf("  %-34s %9.3f us\n",label,dt);}while(0)
int main(void){
  const int dim=4096, hd=128, nh=32, nkv=8, nff=1024, ne=256, nu=8;  /* representative shapes */
  float *a=malloc(dim*4),*b=malloc(dim*4),*aux=malloc(dim*4),*nw=malloc(dim*4),*g=malloc(dim*4),*sg=malloc(dim*4),*cc=malloc(dim*4);
  for(int i=0;i<dim;i++){a[i]=(float)(i%13)*0.1f-0.6f;aux[i]=0.3f;nw[i]=1.0f;g[i]=(float)(i%7)-3.0f;
    float s=1.0f/(1.0f+expf(-g[i]));sg[i]=s;cc[i]=sqrtf((1+s)/(1+expf(g[i])));}
  float *q=malloc((nh+2*nkv)*hd*4); for(int i=0;i<(nh+2*nkv)*hd;i++)q[i]=(float)(i%11)*0.2f-1.0f;
  float *hw=malloc(hd*4); for(int i=0;i<hd;i++)hw[i]=1.0f;
  float lg[256],bs[256]; for(int i=0;i<ne;i++){lg[i]=(float)((i*37)%101)*0.05f-2.5f;bs[i]=0.01f*(i%5);} int ids[16];float w[16];
  float *h=malloc(nff*4),*h0=malloc(nff*4); for(int i=0;i<nff;i++)h0[i]=(float)(i%9)-4.0f;
  puts("ergo_mix (dim=4096), x128 per token:");
  TIME("original (2 expf+sqrt+div / elem)",2000, ergo_mix(b,a,aux,nw,g,dim,1e-6f));
  TIME("precomputed tables",2000, ergo_mix_fast(b,a,aux,nw,sg,cc,dim,1e-6f));
  puts("Q/K per-head RMSNorm (32+8 heads x128), x64 per token:");
  TIME("original",5000,{for(int x=0;x<nh+nkv;x++)ref_rms(q+x*hd,hw,hd,1e-6f);});
  TIME("ergo_sumsq + vector apply",5000,{for(int x=0;x<nh+nkv;x++)ergo_head_rmsnorm(q+x*hd,hw,hd,1e-6f);});
  puts("relu2 (n=1024), x9 per MoE layer:");
  TIME("memcpy only (baseline)",200000, memcpy(h,h0,nff*4));
  TIME("original loop (+memcpy)",200000,{memcpy(h,h0,nff*4);ref_relu2(h,nff);});
  TIME("AVX-512 relu2 (+memcpy)",200000,{memcpy(h,h0,nff*4);relu2(h,nff);});
  puts("router (256 experts, top-8), x63 per token:");
  TIME("original",100000, ref_route(lg,bs,ne,nu,ids,w,2.8f));
  TIME("single-pass top-K, 8 sigmoids",100000, ergo_route(lg,bs,ne,nu,ids,w,2.8f));
  return 0;
}
