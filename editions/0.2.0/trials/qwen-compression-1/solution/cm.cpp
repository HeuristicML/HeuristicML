// Lossless context-mixing compressor. No neural nets / gradient descent.
// Count-based bit histories + StateMap (empirical counts). Mixer = Bayesian model
// averaging over a discrete set of profiles (Bayes rule) or a Bayesian mixing tree.
// APM count-based calibration. Match model + order/word/sparse contexts.
#include <cstdio>
#include <cstdlib>
#include <cstdint>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
using namespace std;

static int MLVL=3; static int MPMIX=1; static int SMCAP=2047; static double FORGET=0.002;
static int stretchTab[4096];
static int squashTab[4096];
static void initTables(){
  for(int p=0;p<4096;p++){
    double pp=(p+0.5)/4096.0;
    int v=(int)lround(log(pp/(1-pp))*256.0);
    if(v>2047)v=2047; if(v<-2048)v=-2048; stretchTab[p]=v;
  }
  for(int x=-2048;x<2048;x++){
    int v=(int)lround(4096.0/(1.0+exp(-x/256.0)));
    if(v<1)v=1; if(v>4095)v=4095; squashTab[x+2048]=v;
  }
}
static inline int stretch(int p){return stretchTab[p];}
static inline int squash(int x){ if(x<-2048)x=-2048; if(x>2047)x=2047; return squashTab[x+2048];}

struct Encoder{
  uint32_t x1=0,x2=0xffffffff; FILE* f;
  void init(FILE* ff){f=ff;}
  inline void encode(int y,int p){
    uint32_t xmid=x1+((x2-x1)>>12)*p;
    if(y)x2=xmid; else x1=xmid+1;
    while(((x1^x2)&0xff000000u)==0){ fputc(x2>>24,f); x1<<=8; x2=(x2<<8)|255; }
  }
  void flush(){ fputc(x1>>24,f); fputc(x1>>16,f); fputc(x1>>8,f); fputc(x1,f);}
};
struct Decoder{
  uint32_t x1=0,x2=0xffffffff,x=0; FILE* f;
  void init(FILE* ff){f=ff; for(int i=0;i<4;i++) x=(x<<8)|(uint32_t)fgetc(f);}
  inline int decode(int p){
    uint32_t xmid=x1+((x2-x1)>>12)*p;
    int y=(x<=xmid);
    if(y)x2=xmid; else x1=xmid+1;
    while(((x1^x2)&0xff000000u)==0){ x1<<=8; x2=(x2<<8)|255; x=(x<<8)|(uint32_t)fgetc(f); }
    return y;
  }
};

static inline uint32_t hashmix(uint32_t a,uint32_t b,uint32_t c){
  uint32_t h=a*0x9E3779B1u ^ b*0x85EBCA77u ^ c*0xC2B2AE3Du;
  h^=h>>15; h*=0x27D4EB2Fu; h^=h>>13; h*=0x165667B1u; h^=h>>16; return h;
}

struct CtxModel{
  vector<uint32_t> t; uint32_t mask;
  vector<int> sm0,sm1; int smmask;
  uint32_t* entry; int state; uint32_t chk; int smidx;
  CtxModel(int bits,int smbits){ t.assign(1u<<bits,0); mask=(1u<<bits)-1;
    sm0.assign(1u<<smbits,0); sm1.assign(1u<<smbits,0); smmask=(1u<<smbits)-1; }
  inline void setctx(uint32_t h,int extra){
    entry=&t[h&mask]; chk=(h>>20)&0xffff;
    uint32_t v=*entry;
    if((v>>16)==chk) state=(v>>8)&255; else state=0;
    smidx=((state*8+extra)&smmask);
  }
  inline int prob() const{
    int c0=sm0[smidx],c1=sm1[smidx];
    int p=((c1*2+1)*4096)/((c0+c1)*2+2);
    if(p<1)p=1; if(p>4095)p=4095; return p;
  }
  inline void upd(int y){
    int c0=sm0[smidx],c1=sm1[smidx];
    if(y)c1++; else c0++;
    if(c0+c1>SMCAP){ c0=(c0+1)>>1; c1=(c1+1)>>1; }
    sm0[smidx]=c0; sm1[smidx]=c1;
    int n0=state>>4,n1=state&15;
    if(y){ if(n1<15)n1++; else n0=(n0*3)>>2; }
    else { if(n0<15)n0++; else n1=(n1*3)>>2; }
    state=(n0<<4)|n1;
    *entry=(chk<<16)|(state<<8);
  }
};

struct MatchModel{
  vector<uint8_t>* buf;
  vector<uint32_t> ht; uint32_t mask;
  int len=0; uint32_t ptr=0; int expected=-1;
  vector<int> sm0,sm1;
  int cachedP=2048; int idx=0;
  long activeBits=0,totalBits=0; long lenSum=0; long ok=0,bad=0; double confSum=0;
  MatchModel(int bits){ ht.assign(1u<<bits,0); mask=(1u<<bits)-1; sm0.assign(64*8*2,0); sm1.assign(64*8*2,0);}
  void byteBoundary(uint32_t pos){
    if(len>0 && pos>0){
      if(ptr<buf->size() && (*buf)[pos-1]==(*buf)[ptr]){ len++; ptr++; }
      else len=0;
    }
    if(len==0 && pos>=4){
      uint32_t h=hashmix((*buf)[pos-1],(*buf)[pos-2],(*buf)[pos-3]) ^ ((*buf)[pos-4]*0x9E3779B1u);
      uint32_t cand=ht[h&mask];
      if(cand>0 && cand<pos){
        int L=0; int maxL=(int)pos; if(maxL>(int)cand)maxL=(int)cand; if(maxL>65534)maxL=65534;
        while(L<maxL && (*buf)[pos-1-L]==(*buf)[cand-1-L]) L++;
        if(L>=4){ len=L; ptr=cand; }
      }
    }
    if(pos>=4){
      uint32_t h=hashmix((*buf)[pos-1],(*buf)[pos-2],(*buf)[pos-3]) ^ ((*buf)[pos-4]*0x9E3779B1u);
      ht[h&mask]=pos;
    }
  }
  inline void setbit(int bitpos){
    totalBits++;
    if(len>0 && ptr<buf->size()){
      int pb=((*buf)[ptr]>>(7-bitpos))&1; expected=pb;
      int lb=len; if(lb>63)lb=63;
      idx=(lb*8+bitpos)*2+pb;
      int c0=sm0[idx],c1=sm1[idx];
      int p=((c1*2+1)*4096)/((c0+c1)*2+2);
      if(p<1)p=1; if(p>4095)p=4095; cachedP=p;
      activeBits++; lenSum+=len;
      return;
    }
    expected=-1; cachedP=2048;
  }
  inline int prob() const{ return cachedP; }
  inline void upd(int y){
    if(expected>=0){
      if(y==expected)ok++; else bad++; confSum+=(expected?cachedP:(4096-cachedP))/4096.0;
      int c0=sm0[idx],c1=sm1[idx];
      if(y)c1++; else c0++;
      if(c0+c1>SMCAP){ c0=(c0+1)>>1; c1=(c1+1)>>1; }
      sm0[idx]=c0; sm1[idx]=c1;
      if(y!=expected) len=0;
    }
  }
};

struct APM{
  vector<int> c0,c1; int nctx;
  APM(int nc){ nctx=nc; c0.assign(nc*33,0); c1.assign(nc*33,0);}
  inline int refine(int p,int ctx){
    int s=stretch(p); int idx=(s+2048)>>6; if(idx>32)idx=32;
    int base=ctx*33;
    int a0=c0[base+idx],a1=c1[base+idx];
    int pa=((a1*2+1)*4096)/((a0+a1)*2+2);
    int out=(p+pa*3)>>2;
    if(out<1)out=1; if(out>4095)out=4095; return out;
  }
  inline void upd(int p,int ctx,int y){
    int s=stretch(p); int idx=(s+2048)>>6; if(idx>32)idx=32;
    int base=ctx*33;
    if(y)c1[base+idx]++; else c0[base+idx]++;
    if(c0[base+idx]+c1[base+idx]>2047){ c0[base+idx]=(c0[base+idx]+1)>>1; c1[base+idx]=(c1[base+idx]+1)>>1;}
  }
};

struct MixTree{
  static const int W=15; static const int NC=128;
  int M,nn,root; int left[32],right[32];
  double post[32][NC][W]; int qw[32][W]; int outp[32]; int leafp[32]; int wgrid[W];
  MixTree(int m){ M=m; for(int j=0;j<W;j++)wgrid[j]=-48+24*j;
    int nodes[64]; int cnt=0; for(int i=0;i<M;i++)nodes[cnt++]=i; int nid=0;
    while(cnt>1){ int nc=0; for(int i=0;i+1<cnt;i+=2){ left[nid]=nodes[i]; right[nid]=nodes[i+1]; nodes[nc++]=M+nid; nid++; }
      if(cnt&1)nodes[nc++]=nodes[cnt-1]; cnt=nc; }
    nn=nid; root=nodes[0]-M;
    for(int n=0;n<nn;n++)for(int c=0;c<NC;c++)for(int j=0;j<W;j++)post[n][c][j]=1.0/W; }
  inline int childprob(int id){ return id<M?leafp[id]:outp[id-M]; }
  int predict(int mc){
    for(int n=0;n<nn;n++){
      int sa=stretch(childprob(left[n])), sb=stretch(childprob(right[n]));
      double s=0;
      for(int j=0;j<W;j++){ int L=(wgrid[j]*sa+(256-wgrid[j])*sb)>>8; int q=squash(L); qw[n][j]=q; s+=post[n][mc][j]*q; }
      int p=(int)lround(s); if(p<1)p=1; if(p>4095)p=4095; outp[n]=p;
    }
    return outp[root];
  }
  void update(int mc,int y){ const double f=0.002;
    for(int n=0;n<nn;n++){ double sum=0;
      for(int j=0;j<W;j++){ double lik=y?qw[n][j]:(4096-qw[n][j]); post[n][mc][j]*=lik; sum+=post[n][mc][j]; }
      double inv=1.0/sum; for(int j=0;j<W;j++)post[n][mc][j]=post[n][mc][j]*inv*(1-f)+f/W; } }
};

static const int NORD=9; // orders 0..8
struct Predictor{
  vector<uint8_t> buf;
  uint32_t pos=0; int c0=1; int bitpos=0;
  static const int NM=14;
  CtxModel* cm[NM]; // 0..6 orders,7 word,8 word2,9 sparse1,10 sparse2
  MatchModel* mm; APM* apm; MixTree* mt; int useTree=1; CtxModel* mctx; int useMctx=1; double mctxW=0.4; CtxModel* mctx2; int useMctx2=0; double mctx2W=0.3; int lastMctxP=2048;
  static const int NP=20;
  int pw[NP][NM]; int psingle[NP];
  double w[128][NP]; int mc; int qp[NP]; int pmix,pfinal; int mp[NM];
  double loss[NM]; double lossprof[NP]; double lossmix=0,lossfinal=0; long nbits=0; int stats=0;
  int smbits;
  Predictor(int tablebits,int smb){
    smbits=smb; buf.reserve(110000000);
    for(int i=0;i<NM-1;i++) cm[i]=new CtxModel(tablebits,smbits);
    mm=new MatchModel(22); mm->buf=&buf; apm=new APM(256); mt=new MixTree(NM);
    mctx=new CtxModel(25,11); if(const char* e=getenv("CM_MCTX")){useMctx=1; mctxW=atof(e);} 
    mctx2=new CtxModel(22,11); if(const char* e=getenv("CM_MCTX2")){useMctx2=1; mctx2W=atof(e);} 
    if(const char* e=getenv("CM_MIX")) useTree=(e[0]=='t'); if(const char* e=getenv("CM_NOTREE")) useTree=0;
    for(int k=0;k<NM;k++){ psingle[k]=k; for(int i=0;i<NM;i++)pw[k][i]=0; }
    for(int k=0;k<NP-NM;k++){ psingle[NM+k]=-1; for(int i=0;i<NM;i++)pw[NM+k][i]=256/NM; }
    for(int c=0;c<128;c++)for(int k=0;k<NP;k++)w[c][k]=1.0/NP;
  }
  inline void contexts(uint32_t* h){
    uint32_t b[9]; for(int k=1;k<=8;k++) b[k]= pos>=(uint32_t)k?buf[pos-k]:0;
    uint32_t hh=c0*0x9E3779B1u;
    h[0]=hashmix(c0,0x1111,0);
    for(int k=1;k<=8;k++){ hh=hh*0x85EBCA77u + b[k] + 0x9E37u; h[k]=hashmix(hh,k*0x77u,0); }
    // word
    uint32_t wh=c0*0x9E3779B1u; int n=0; uint32_t i=pos;
    for(;i>0 && n<10;i--){ uint8_t ch=buf[i-1];
      bool al=(ch>='a'&&ch<='z')||(ch>='A'&&ch<='Z')||(ch>='0'&&ch<='9');
      if(!al)break; wh=wh*0x85EBCA77u ^ (ch+1); n++; }
    h[9]=hashmix(wh,0x2222,n);
    // word2: include delimiter + previous word
    uint32_t wh2=wh; uint32_t delim= i>0?buf[i-1]:0; wh2=wh2*0x85EBCA77u ^ (delim+1);
    int n2=0; if(i>0){ i--; for(;i>0 && n2<6;i--){ uint8_t ch=buf[i-1];
      bool al=(ch>='a'&&ch<='z')||(ch>='A'&&ch<='Z')||(ch>='0'&&ch<='9'); if(!al)break;
      wh2=wh2*0x85EBCA77u ^ (ch+1); n2++; } }
    h[10]=hashmix(wh2,0x3333,n+n2);
    h[11]=hashmix(c0,b[1],b[3]*257+0x4444);
    h[12]=hashmix(c0,b[2],b[4]*257+0x5555);
  }
  int predict(){
    uint32_t h[NM]; contexts(h);
    int extra=bitpos;
    for(int i=0;i<NM-1;i++){ cm[i]->setctx(h[i],extra); mp[i]=cm[i]->prob(); }
    mm->setbit(bitpos); mp[NM-1]=mm->prob();
    mc=bitpos*16 + (pos>=1?(buf[pos-1]>>4):0);
    if(useTree){ for(int i=0;i<NM;i++)mt->leafp[i]=mp[i]; int p=mt->predict(mc); pmix=p; return finish(p); }
    for(int k=0;k<NP;k++){
      if(psingle[k]>=0) qp[k]=mp[psingle[k]];
      else{ int L=0; for(int i=0;i<NM;i++)L+=pw[k][i]*stretch(mp[i]); qp[k]=squash(L>>8); }
    }
    double s=0; for(int k=0;k<NP;k++)s+=w[mc][k]*qp[k];
    int p=(int)lround(s); if(p<1)p=1; if(p>4095)p=4095; pmix=p;
    return finish(p);
  }
  int finish(int p){
    if(useMctx){ uint32_t h=bitpos;
      if(MLVL==4){ static const int sub[6]={2,3,4,5,7,11}; for(int j=0;j<6;j++){ int p=mp[sub[j]]; int lv=p<1024?0:(p<2048?1:(p<3072?2:3)); h=h*4+lv; } int pb=pmix>>9; h=h*8+pb; }
      else { for(int i=0;i<NM;i++){ int lv=mp[i]<1365?0:(mp[i]<2731?1:2); h=h*3+lv; } if(MPMIX){ int pb=pmix>>9; h=h*8+pb; } }
      mctx->setctx(h,bitpos); int pm=mctx->prob(); lastMctxP=pm; int out=(int)lround(p*(1-mctxW)+pm*mctxW); if(out<1)out=1; if(out>4095)out=4095;
      if(useMctx2){ uint32_t h2=bitpos; h2=h2*8+(out>>9); h2=h2*8+(pm>>9); h2=h2*4+(mp[4]<1024?0:(mp[4]<2048?1:(mp[4]<3072?2:3))); h2=h2*2+(mm->len>0?1:0); h2=h2*4+(mp[9]<1024?0:(mp[9]<2048?1:(mp[9]<3072?2:3)));
        mctx2->setctx(h2,bitpos); int pm2=mctx2->prob(); out=(int)lround(out*(1-mctx2W)+pm2*mctx2W); if(out<1)out=1; if(out>4095)out=4095; }
      pfinal=out; return out; }
    int ap=apm->refine(p,c0&255); pfinal=ap; return ap; }
  void update(int y){
    if(stats){ nbits++; double inv=1.0/4096.0;
      for(int i=0;i<NM;i++){ double pr=mp[i]*inv; loss[i]+= -log2(y?pr:1-pr); }
      for(int k=0;k<NP;k++){ double pr=qp[k]*inv; lossprof[k]+= -log2(y?pr:1-pr); }
      { double pr=pmix*inv; lossmix+= -log2(y?pr:1-pr); }
      { double pr=pfinal*inv; lossfinal+= -log2(y?pr:1-pr); } }
    if(useMctx){ mctx->upd(y); if(useMctx2)mctx2->upd(y); } else apm->upd(pmix,c0&255,y);
    if(useTree){ mt->update(mc,y); }
    else{
      double sum=0;
      for(int k=0;k<NP;k++){ double lik=y?qp[k]:(4096-qp[k]); w[mc][k]*=lik; sum+=w[mc][k]; }
      double inv=1.0/sum; const double f=FORGET;
      for(int k=0;k<NP;k++)w[mc][k]=w[mc][k]*inv*(1-f)+f/NP;
    }
    for(int i=0;i<NM-1;i++)cm[i]->upd(y);
    mm->upd(y);
    c0=(c0<<1)|y; bitpos++;
    if(bitpos==8){ buf.push_back((uint8_t)(c0&255)); c0=1; bitpos=0; pos++; mm->byteBoundary(pos); }
  }
};

int main(int argc,char**argv){
  if(argc<3){fprintf(stderr,"usage: cm e|d|s in [out]\n");return 1;}
  initTables();
  string mode=argv[1];
  FILE* fin=fopen(argv[2],"rb"); if(!fin){perror("in");return 1;}
  FILE* fout=nullptr; if(mode=="e"||mode=="d"){ fout=fopen(argv[3],"wb"); if(!fout){perror("out");return 1;} }
  long insize=0;
  if(mode=="e"){ fseek(fin,0,SEEK_END); insize=ftell(fin); fseek(fin,0,SEEK_SET); }
  else if(mode=="d"){ for(int i=0;i<8;i++) insize=(insize<<8)|(uint32_t)fgetc(fin); fseek(fin,0,SEEK_SET); }
  else { fseek(fin,0,SEEK_END); insize=ftell(fin); fseek(fin,0,SEEK_SET); }
  int tablebits= insize>40000000?25:24; if(const char* e=getenv("CM_TB"))tablebits=atoi(e);
  int smbits=11; if(const char* e=getenv("CM_SM"))smbits=atoi(e);
  if(const char* e=getenv("CM_SMCAP"))SMCAP=atoi(e);
  if(const char* e=getenv("CM_F"))FORGET=atof(e);
  if(const char* e=getenv("CM_MLVL"))MLVL=atoi(e);
  if(const char* e=getenv("CM_MPMIX"))MPMIX=atoi(e);
  Predictor* P=new Predictor(tablebits,smbits);
  if(mode=="e"){
    long sz=insize;
    vector<uint8_t> data(sz); fread(data.data(),1,sz,fin); fclose(fin);
    for(int i=7;i>=0;i--) fputc((int)((sz>>(8*i))&255),fout);
    Encoder enc; enc.init(fout);
    for(long i=0;i<sz;i++){ int byte=data[i];
      for(int b=7;b>=0;b--){ int y=(byte>>b)&1; int p=P->predict(); enc.encode(y,p); P->update(y); } }
    enc.flush();
  } else if(mode=="s"){
    fseek(fin,0,SEEK_END); long sz=ftell(fin); fseek(fin,0,SEEK_SET);
    vector<uint8_t> data(sz); fread(data.data(),1,sz,fin); fclose(fin);
    P->stats=1;
    for(long i=0;i<sz;i++){ int byte=data[i];
      for(int b=7;b>=0;b--){ int y=(byte>>b)&1; P->predict(); P->update(y); } }
    fprintf(stderr,"bytes=%ld\n",sz);
    const char* names[14]={"ord0","ord1","ord2","ord3","ord4","ord5","ord6","ord7","ord8","word","word2","spr1","spr2","match"};
    for(int i=0;i<14;i++)fprintf(stderr,"%s %.4f\n",names[i],P->loss[i]/sz);
    for(int k=0;k<Predictor::NP;k++)fprintf(stderr,"prof%d %.4f\n",k,P->lossprof[k]/sz);
    fprintf(stderr,"mix %.4f\nfinal %.4f\n",P->lossmix/sz,P->lossfinal/sz);
    fprintf(stderr,"match active %.3f avglen %.1f acc %.4f conf %.4f\n",(double)P->mm->activeBits/P->mm->totalBits, P->mm->activeBits?(double)P->mm->lenSum/P->mm->activeBits:0, (double)P->mm->ok/(P->mm->ok+P->mm->bad), P->mm->confSum/(P->mm->ok+P->mm->bad));
  } else {
    long sz=insize; fseek(fin,8,SEEK_SET);
    Decoder dec; dec.init(fin);
    for(long i=0;i<sz;i++){ int byte=0;
      for(int b=0;b<8;b++){ int p=P->predict(); int y=dec.decode(p); P->update(y); byte=(byte<<1)|y; }
      fputc(byte,fout); }
    fclose(fin);
  }
  if(fout)fclose(fout);
  return 0;
}
