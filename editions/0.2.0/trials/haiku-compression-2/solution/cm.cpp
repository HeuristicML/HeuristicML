// Lossless byte-oriented context-mixing compressor (no gradient learning).
// Counters: count-based adaptive estimates. Mixer: regularised linear discriminant
// fitted in closed form (Cholesky on exponentially forgotten moments).
// Calibration: count-based interpolated maps.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <chrono>
#include <sys/mman.h>
using namespace std;
// Large zero-initialised allocation, 2 MB aligned, with transparent huge pages requested.
static void* allocBig(size_t bytes){
  const size_t AL=(size_t)2<<20;
  size_t sz=(bytes+AL-1)/AL*AL;
  void* p=mmap(nullptr,sz+AL,PROT_READ|PROT_WRITE,MAP_PRIVATE|MAP_ANONYMOUS,-1,0);
  if(p==MAP_FAILED){ fprintf(stderr,"out of memory\n"); exit(1); }
  uintptr_t a=((uintptr_t)p+AL-1)&~(uintptr_t)(AL-1);
#ifdef MADV_HUGEPAGE
  madvise((void*)a,sz,MADV_HUGEPAGE);
#endif
  return (void*)a;
}
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;

#define MM2 1
#define NIND 2
#define NWX 2
#define EXTRA 0
#define NXM 4
#define TAGX 1
#define MEXP 1
#define NXC ((NXM&1)+((NXM>>1)&1)+((NXM>>2)&1)+((NXM>>3)&1) + 2*TAGX + MEXP)
#define NDIR 3
#define NHB 11
#define NHT (NHB+NIND+NWX+NXC)
#define NMM (1+MM2)
#define NEXTRA (EXTRA?NHT:0)
#define NIN (NDIR+NHT+NMM+NEXTRA)

// ---- runtime knobs (defaults = tuned values) ----
static double LAM=0.9995, REG=1.0, ILAM=1.0/0.9995; static int KS=32;
static int HBITS=24, DLIM=1023, SLIM=1023, MINLEN1=8, MINLEN2=16, MHB=24;
static float AR=0.003f, FW1=0.3f, FW2=0.7f; static int SMBP=0;

static float SQT[4097], STRT[65536], RATE[4096];
static u8 NEX[256][2];
static int DISC=0;
static void initTables(){
  for(int i=0;i<=4096;i++){ double x=(i-2048)/128.0; SQT[i]=(float)(1.0/(1.0+exp(-x))); }
  for(int i=0;i<65536;i++){ double p=(i+0.5)/65536.0; STRT[i]=(float)log(p/(1.0-p)); }
  for(int n=0;n<4096;n++) RATE[n]=(float)(1.0/(n+1.5));
  for(int s=0;s<256;s++) for(int y=0;y<2;y++){
    int n0=s>>4, n1=s&15;
    if(DISC==0){
      if(y){ if(n1<15) n1++; if(n0>2) n0=(n0+1)>>1; }
      else { if(n0<15) n0++; if(n1>2) n1=(n1+1)>>1; }
    } else if(DISC==1){
      if(y){ if(n1<15) n1++; if(n0>1) n0=(n0+2)>>1; }
      else { if(n0<15) n0++; if(n1>1) n1=(n1+2)>>1; }
    } else {
      if(y){ if(n1<15) n1++; if(n0>4) n0=(n0*3+3)>>2; }
      else { if(n0<15) n0++; if(n1>4) n1=(n1*3+3)>>2; }
    }
    NEX[s][y]=(u8)((n0<<4)|n1);
  }
}
static inline float squashF(double x){
  if(x>15.99) x=15.99;
  if(x<-15.99) x=-15.99;
  double pos=(x+16.0)*128.0; int i=(int)pos; double f=pos-i;
  return (float)(SQT[i]*(1.0-f)+SQT[i+1]*f);
}
static inline float stretchF(float p){
  int i=(int)(p*65536.0f); if(i<0)i=0; if(i>65535)i=65535; return STRT[i];
}
static inline u64 hmix(u64 x){ x^=x>>33; x*=0xff51afd7ed558ccdULL; x^=x>>33; x*=0xc4ceb9fe1a85ec53ULL; x^=x>>33; return x; }

struct Ctr { float p; int n; };
struct CtrT {
  Ctr* t; int lim;
  void init(size_t sz,int l){ t=(Ctr*)allocBig(sz*sizeof(Ctr)); for(size_t i=0;i<sz;i++){ t[i].p=0.5f; t[i].n=0; } lim=l; }
  inline float p(size_t i) const { return t[i].p; }
  inline void upd(size_t i,int y){ Ctr&c=t[i]; c.p += ((float)y-c.p)*RATE[c.n]; if(c.n<lim) c.n++; }
};

struct HT { u8* t; u64 mask; };
static void htInit(HT&h,int bits){ size_t nb=(size_t)1<<bits; h.mask=nb-1; h.t=(u8*)allocBig(nb*16); }
static inline u8* groupOf(HT& h,u64 hv){ return h.t + ((hv & h.mask) & ~3ULL)*16; }
static inline u8* findB(HT& h, u64 hv){
  u8 chk=(u8)(hv>>56);
  u8* g=groupOf(h,hv);
  for(int k=0;k<4;k++) if(g[k*16]==chk) return g+k*16;
  int best=0, bp=1<<30;
  for(int k=0;k<4;k++){ u8 s=g[k*16+1]; int pr=(s>>4)+(s&15); if(pr<bp){bp=pr;best=k;} }
  u8* b=g+best*16; memset(b,0,16); b[0]=chk; return b;
}

// Linear discriminant mixer. Moments are accumulated with growing weights g = lam^-t
// (equivalent to exponential forgetting with factor lam; renormalised when large).
// The solution depends only on ratios of moments, so the scale cancels.
template<int N> struct LDAn {
  double Q[N*N]; double S[2][N]; double W[2]; double w[N]; double b; int cnt; double g;
  void init(double w0){ memset(Q,0,sizeof(Q)); memset(S,0,sizeof(S)); W[0]=W[1]=0; for(int i=0;i<N;i++) w[i]=w0; b=0; cnt=0; g=1.0; }
  inline double pred(const float* x) const { double z=b; for(int i=0;i<N;i++) z+=w[i]*x[i]; return z; }
  inline void upd(const float* x,int y){
    g*=ILAM;
    if(g>1e100){ double sc=1.0/g; for(int i=0;i<N*N;i++) Q[i]*=sc; for(int i=0;i<N;i++){ S[0][i]*=sc; S[1][i]*=sc; } W[0]*=sc; W[1]*=sc; g=1.0; }
    double gx[N];
    for(int i=0;i<N;i++){ gx[i]=g*x[i]; S[y][i]+=gx[i]; }
    W[y]+=g;
    for(int i=0;i<N;i++){ double a=gx[i]; double* q=Q+i*N; for(int j=i;j<N;j++) q[j]+=a*x[j]; }
    if(++cnt>=KS){ cnt=0; solve(); }
  }
  void solve(){
    double ef0=W[0]/g, ef1=W[1]/g;
    if(ef0<1.0||ef1<1.0) return;
    double iW0=1.0/W[0], iW1=1.0/W[1], in=1.0/(W[0]+W[1]);
    double A[N*N], L[N*N];
    for(int i=0;i<N;i++) for(int j=i;j<N;j++){ double v=(Q[i*N+j]-S[0][i]*S[0][j]*iW0-S[1][i]*S[1][j]*iW1)*in; A[i*N+j]=v; A[j*N+i]=v; }
    double tr=0; for(int i=0;i<N;i++) tr+=A[i*N+i]; tr/=N;
    double reg=REG*tr+1e-6*(tr>0?1.0:0.0)+1e-12;
    for(int i=0;i<N;i++) A[i*N+i]+=reg;
    for(int i=0;i<N;i++){
      for(int j=0;j<=i;j++){
        double s=A[i*N+j];
        for(int k=0;k<j;k++) s-=L[i*N+k]*L[j*N+k];
        if(i==j){ if(s<=0) return; L[i*N+i]=sqrt(s); } else L[i*N+j]=s/L[j*N+j];
      }
    }
    double r[N], yy[N], wn[N];
    for(int i=0;i<N;i++) r[i]=S[1][i]*iW1-S[0][i]*iW0;
    for(int i=0;i<N;i++){ double s=r[i]; for(int k=0;k<i;k++) s-=L[i*N+k]*yy[k]; yy[i]=s/L[i*N+i]; }
    for(int i=N-1;i>=0;i--){ double s=yy[i]; for(int k=i+1;k<N;k++) s-=L[k*N+i]*wn[k]; wn[i]=s/L[i*N+i]; }
    double bb=log(W[1]/W[0]);
    for(int i=0;i<N;i++){ w[i]=wn[i]; bb-=0.5*wn[i]*(S[1][i]*iW1+S[0][i]*iW0); }
    b=bb;
  }
};
typedef LDAn<NIN> LDA;
typedef LDAn<3> LDA3;

#define APMN 49
static int APMC=1;
struct APM {
  float* t; u16* cn; int idx; float wt; float rate;
  void init(int n,float r){ t=(float*)malloc(sizeof(float)*n*APMN); cn=(u16*)calloc((size_t)n*APMN,2); for(int c=0;c<n;c++) for(int j=0;j<APMN;j++) t[c*APMN+j]=squashF((j-24)*0.5); rate=r; }
  inline float pp(float z,int ctx){ float pos=(z+12.0f)*2.0f; if(pos<0)pos=0; if(pos>APMN-1.001f)pos=APMN-1.001f; int j=(int)pos; wt=pos-j; idx=ctx*APMN+j; return t[idx]*(1-wt)+t[idx+1]*wt; }
  inline void upd(int y){
    float r0=rate*(1-wt), r1=rate*wt;
    if(APMC){
      u16 n0=cn[idx], n1=cn[idx+1];
      float a0=RATE[n0], a1=RATE[n1];
      if(a0>r0) r0=a0*(1-wt); if(a1>r1) r1=a1*wt;
      if(n0<4095) cn[idx]++; if(n1<4095) cn[idx+1]++;
    }
    t[idx]+=((float)y-t[idx])*r0; t[idx+1]+=((float)y-t[idx+1])*r1;
  }
};

struct Model {
  static const int NHX = NHT;
  u8* buf; u32 pos;
  u32 c0; int bitpos, nib;
  u64 hist, hist2, wordh, wordh1, wordh2;
  CtrT d0,d1,d2; size_t i0,i1,i2;
  HT ht[NHT]; CtrT sm[NHT]; u8* bk[NHT]; u8* cs[NHT]; u64 chv[NHT]; int smi[NHT];
  u16 ind1[256]; u16 ind2[65536]; u16* ind3; u32 colpos;
  u64 curTag, lastTag; int tagBuild; int inTag; u64 mexpCtx;
  u32 *mh1,*mh2; u32 mp1,ml1,mp2,ml2; int mb1,mb2; CtrT msm1,msm2; int mi1,mi2;
  LDA *ldaA,*ldaB,*ldaC; int selA,selB,selC;
  float x[NIN]; APM a1,a2;

  void computeCtx(){
    u64 v[NHT];
    v[0]=hist&0xFFFFFFULL;
    v[1]=hist&0xFFFFFFFFULL;
    v[2]=hist&0xFFFFFFFFFFULL;
    v[3]=hist&0xFFFFFFFFFFFFULL;
    v[4]=hist;
    v[5]=hist ^ hmix((hist2&0xFFFFFFFFULL)+0x51ULL);
    v[6]=wordh ^ ((hist&0xFFULL)*0x1F3ULL);
    v[7]=wordh ^ hmix(wordh1+7);
    v[8]=(hist>>8)&0xFFFFULL;
    v[9]=hist&0xFFFFFFFFFFFFFFULL;
    v[10]=(hist>>16)&0xFFFFULL;
    int nv=NHB;
#if NIND>=1
    v[nv++]=((u64)ind1[hist&0xff]<<16) ^ ((hist&0xff)<<8) ^ 0x1000000ULL;
#endif
#if NIND>=2
    v[nv++]=((u64)ind2[hist&0xffff]<<20) ^ (hist&0xffff) ^ 0x2000000000ULL;
#endif
#if NWX>=1
    v[nv++]=wordh1 ^ hmix((hist&0xff)+0x777ULL);
#endif
#if NWX>=2
    v[nv++]=hmix(wordh ^ hmix(wordh1+wordh2*5+3));
#endif
#if (NXM&1)
    v[nv++]=((hist&0xff) | (((hist>>16)&0xff)<<8)) ^ 0x3000000ULL;
#endif
#if (NXM&2)
    v[nv++]=hmix(hist^hmix(hist2&0xFFFFFFFFFFFFULL+5));
#endif
#if (NXM&4)
    v[nv++]=((u64)(colpos>127?127:colpos)<<8 | (hist&0xff)) ^ 0x4000000ULL;
#endif
#if TAGX
    v[nv++]=hmix(lastTag*131 + (u64)inTag*7 + (hist&0xff)*0x100000001ULL + 0x5000000ULL);
    v[nv++]=hmix(lastTag*977 + inTag*3 + (hist&0xffff)*0x1000193ULL + 0x6000000ULL);
#endif
#if MEXP
    v[nv++]=mexpCtx ^ 0x7000000ULL;
#endif
    for(int m=0;m<NHT;m++) chv[m]=hmix(v[m]+(u64)(m+1)*0xD6E8FEB86659FD93ULL);
  }
  void init(u8* b){
    buf=b; pos=0; c0=1; bitpos=0; nib=1; hist=hist2=wordh=wordh1=wordh2=0; curTag=lastTag=0; tagBuild=0; inTag=0; mexpCtx=0xFFFFULL;
    d0.init(256,DLIM); d1.init(65536,DLIM); d2.init((size_t)1<<24,DLIM);
    for(int m=0;m<NHT;m++){ htInit(ht[m],HBITS); sm[m].init(256*8,SLIM); }
    memset(ind1,0,sizeof ind1); memset(ind2,0,sizeof ind2); ind3=(u16*)calloc(1<<20,2); colpos=0;
    msm1.init(64,1023); mh1=(u32*)allocBig(((size_t)1<<MHB)*4); mp1=ml1=0; mb1=0; mi1=-1;
    msm2.init(64,1023); mh2=(u32*)allocBig(((size_t)1<<MHB)*4); mp2=ml2=0; mb2=0; mi2=-1;
    ldaA=new LDA[256]; for(int s=0;s<256;s++) ldaA[s].init(0.3);
    ldaB=new LDA[64]; for(int s=0;s<64;s++) ldaB[s].init(0.3);
    ldaC=new LDA[256]; for(int s=0;s<256;s++) ldaC[s].init(0.3);
    a1.init(256,AR); a2.init(65536,AR);
    computeCtx(); for(int m=0;m<NHT;m++) bk[m]=findB(ht[m],chv[m]);
  }
  int predict(){
    i0=c0; i1=((size_t)(hist&0xff)<<8)|c0; i2=((size_t)(hist&0xffff)<<8)|c0;
    x[0]=stretchF(d0.p(i0)); x[1]=stretchF(d1.p(i1)); x[2]=stretchF(d2.p(i2));
    for(int m=0;m<NHT;m++){ cs[m]=bk[m]+nib; float pq=sm[m].p(smi[m]=(*cs[m])+(SMBP?256*bitpos:0)); x[NDIR+m]=stretchF(pq); }
    int k=NDIR+NHT;
    if(ml1>0 && (((u32)mb1|256u)>>(8-bitpos))==c0){ int eb=(mb1>>(7-bitpos))&1; mi1=(int)(ml1>31?31:ml1)*2+eb; x[k]=stretchF(msm1.p(mi1)); }
    else { mi1=-1; x[k]=0.0f; }
    k++;
#if MM2
    if(ml2>0 && (((u32)mb2|256u)>>(8-bitpos))==c0){ int eb=(mb2>>(7-bitpos))&1; mi2=(int)(ml2>31?31:ml2)*2+eb; x[k]=stretchF(msm2.p(mi2)); }
    else { mi2=-1; x[k]=0.0f; }
    k++;
#endif
#if EXTRA
    for(int m=0;m<NHT;m++){ u8 st=*cs[m]; int n0=st>>4, n1=st&15; x[k++]= (n0==0&&n1>0)? 1.0f : ((n1==0&&n0>0)? -1.0f : 0.0f); }
#endif
    selA=c0;
    selB= ml1>0 ? (int)((ml1>15?15:ml1)*2+(mi1>=0?(mi1&1):0))+1 : 0;
    selC=(int)(hist&0xff);
    float x2[3];
    x2[0]=(float)ldaA[selA].pred(x); x2[1]=(float)ldaB[selB].pred(x); x2[2]=(float)ldaC[selC].pred(x);
    float z=(x2[0]+x2[1]+x2[2])*(1.0f/3.0f);
    float pa1=a1.pp(z,c0);
    float pa2=a2.pp(z,(int)(((hist&0xff)<<8)|c0));
    float pf=FW1*pa1+FW2*pa2;
    int p16=(int)(pf*65536.0f); if(p16<1)p16=1; if(p16>65535)p16=65535;
    return p16;
  }
  void update(int y){
    d0.upd(i0,y); d1.upd(i1,y); d2.upd(i2,y);
    for(int m=0;m<NHT;m++){ u8 st=*cs[m]; sm[m].upd(smi[m],y); *cs[m]=NEX[st][y]; }
    if(mi1>=0) msm1.upd(mi1,y);
#if MM2
    if(mi2>=0) msm2.upd(mi2,y);
#endif
    ldaA[selA].upd(x,y); ldaB[selB].upd(x,y); ldaC[selC].upd(x,y);
    a1.upd(y); a2.upd(y);
    c0=(c0<<1)|y; nib=(nib<<1)|y; bitpos++;
    if(bitpos==8){
      u8 c=(u8)(c0&255);
      buf[pos++]=c;
      {
        u32 pc=(u32)(hist&0xff), pc2=(u32)(hist&0xffff);
        ind1[pc]=(u16)((ind1[pc]<<8)|c);
        ind2[pc2]=(u16)((ind2[pc2]<<8)|c);
#if (NXM&8)
        { u32 h3=(u32)((hist&0xffffff)*0x9E3779B1u>>12); ind3[h3]=(u16)((ind3[h3]<<8)|c); }
#endif
      }
      if(c=='\n') colpos=0; else colpos++;
      {
        int isl = ((c|0x20)>='a' && (c|0x20)<='z');
        if(c=='<'){ tagBuild=1; curTag=0; inTag=1; }
        else if(c=='>'){ inTag=0; }
        if(tagBuild){
          if(isl){ curTag=hmix(curTag*0x100+(u64)(c|0x20)+1); }
          else if(c!='<' && curTag){ lastTag=curTag; tagBuild=0; }
          else if(c!='<' && c!='/' && c!='>'){ tagBuild=0; }
        }
      }
      hist2=(hist2<<8)|(hist>>56); hist=(hist<<8)|c;
      int lc=c|0x20;
      if(lc>='a'&&lc<='z'){ wordh=(wordh+(u64)lc+1)*0x2F0B3A49C6D5E1ULL; }
      else if(wordh){ wordh2=wordh1; wordh1=wordh; wordh=0; }
      // match 1 (min length MINLEN1)
      if(ml1>0 && buf[mp1]==c){ ml1++; mp1++; if(ml1>65535) ml1=65535; } else ml1=0;
      if(pos>=(u32)MINLEN1){
        u64 mk = (MINLEN1>=8)? hist : (hist & ((1ULL<<(8*MINLEN1))-1));
        u64 hh=hmix(mk+0x1234ULL)>>(64-MHB);
        if(ml1==0){ u32 cand=mh1[hh]; if(cand>0){ u32 l=0; while(l<64 && l<cand && buf[cand-1-l]==buf[pos-1-l]) l++; if((int)l>=MINLEN1){ ml1=l; mp1=cand; } } }
        mh1[hh]=pos;
      }
      if(ml1>0) mb1=buf[mp1];
#if MEXP
      mexpCtx = ml1>0 ? (((u64)buf[mp1]<<8) | (u64)(ml1>15?15:ml1)) : 0xFFFFULL;
#endif
#if MM2
      if(ml2>0 && buf[mp2]==c){ ml2++; mp2++; if(ml2>65535) ml2=65535; } else ml2=0;
      if(pos>=(u32)MINLEN2){
        u64 hh=hmix(hist ^ hmix((hist2&0xFFFFFFFFULL)+99))>>(64-MHB);
        if(ml2==0){ u32 cand=mh2[hh]; if(cand>0){ u32 l=0; while(l<64 && l<cand && buf[cand-1-l]==buf[pos-1-l]) l++; if((int)l>=MINLEN2){ ml2=l; mp2=cand; } } }
        mh2[hh]=pos;
      }
      if(ml2>0) mb2=buf[mp2];
#endif
      c0=1; bitpos=0; nib=1;
      computeCtx();
      for(int m=0;m<NHT;m++){ u8* g=groupOf(ht[m],chv[m]); __builtin_prefetch(g); }
      for(int m=0;m<NHT;m++) bk[m]=findB(ht[m],chv[m]);
    } else if(bitpos==4){
      nib=1;
      u64 hv[NHT];
      for(int m=0;m<NHT;m++){ hv[m]=hmix(chv[m]+(u64)c0*0x9E3779B97F4A7C15ULL); __builtin_prefetch(groupOf(ht[m],hv[m])); }
      for(int m=0;m<NHT;m++) bk[m]=findB(ht[m],hv[m]);
    }
  }
};

struct Enc {
  u32 x1,x2; vector<u8>* out;
  void init(vector<u8>* o){ x1=0; x2=0xffffffffu; out=o; }
  inline void put(int y,int p16){
    u32 xmid=x1+(u32)(((u64)(x2-x1)*(u32)p16)>>16);
    if(y) x2=xmid; else x1=xmid+1;
    while(((x1^x2)&0xff000000u)==0){ out->push_back((u8)(x2>>24)); x1<<=8; x2=(x2<<8)|255; }
  }
  void flush(){ for(int i=0;i<4;i++) out->push_back((u8)(x1>>(24-8*i))); }
};
struct Dec {
  u32 x1,x2,x; const u8* p; const u8* e;
  inline int next(){ return p<e ? *p++ : 0; }
  void init(const u8* b,const u8* end){ p=b; e=end; x1=0; x2=0xffffffffu; x=0; for(int i=0;i<4;i++) x=(x<<8)|(u32)next(); }
  inline int get(int p16){
    u32 xmid=x1+(u32)(((u64)(x2-x1)*(u32)p16)>>16);
    int y = x<=xmid;
    if(y) x2=xmid; else x1=xmid+1;
    while(((x1^x2)&0xff000000u)==0){ x1<<=8; x2=(x2<<8)|255; x=(x<<8)|(u32)next(); }
    return y;
  }
};
static vector<u8> readFile(const char* fn){
  vector<u8> v; FILE* f=fopen(fn,"rb"); if(!f){ fprintf(stderr,"cannot open %s\n",fn); exit(1); }
  u8 tmp[1<<16]; size_t r; while((r=fread(tmp,1,sizeof tmp,f))>0) v.insert(v.end(),tmp,tmp+r);
  fclose(f); return v;
}
static void writeFile(const char* fn,const u8* d,size_t n){
  FILE* f=fopen(fn,"wb"); if(!f){ fprintf(stderr,"cannot write %s\n",fn); exit(1); }
  if(n && fwrite(d,1,n,f)!=n){ fprintf(stderr,"write error\n"); exit(1); }
  fclose(f);
}
static void compressData(const u8* in, u64 n, vector<u8>& out){
  for(int i=0;i<8;i++) out.push_back((u8)(n>>(8*i)));
  u8* b=(u8*)malloc(n+8);
  Model* M=new Model(); M->init(b);
  Enc E; E.init(&out);
  for(u64 i=0;i<n;i++){ int c=in[i]; for(int k=7;k>=0;k--){ int y=(c>>k)&1; int p=M->predict(); E.put(y,p); M->update(y); } }
  E.flush();
  free(b);
}
static void decompressData(const u8* a, size_t an, vector<u8>& out){
  if(an<8){ fprintf(stderr,"bad archive\n"); exit(1); }
  u64 n=0; for(int i=0;i<8;i++) n|=((u64)a[i])<<(8*i);
  u8* b=(u8*)malloc(n+8);
  Model* M=new Model(); M->init(b);
  Dec D; D.init(a+8,a+an);
  for(u64 i=0;i<n;i++){ for(int k=0;k<8;k++){ int p=M->predict(); int y=D.get(p); M->update(y); } }
  out.assign(b,b+n); free(b);
}
int main(int argc,char** argv){

  
  initTables();
  if(argc<4){ fprintf(stderr,"usage: cm c|d|b in out\n"); return 1; }
  char mode=argv[1][0];
  if(mode=='c'){
    vector<u8> in=readFile(argv[2]); vector<u8> out; out.reserve(in.size()/3+16);
    compressData(in.data(),in.size(),out);
    writeFile(argv[3],out.data(),out.size());
  } else if(mode=='d'){
    vector<u8> a=readFile(argv[2]); vector<u8> out;
    decompressData(a.data(),a.size(),out);
    writeFile(argv[3],out.data(),out.size());
  } else if(mode=='b'){
    vector<u8> in=readFile(argv[2]); vector<u8> out;
    auto t0=chrono::steady_clock::now();
    compressData(in.data(),in.size(),out);
    double sec=chrono::duration<double>(chrono::steady_clock::now()-t0).count();
    printf("in=%zu out=%zu bpc=%.5f time=%.2fs (%.2f us/byte)\n",in.size(),out.size(),8.0*out.size()/in.size(),sec,1e6*sec/in.size());
  }
  return 0;
}
