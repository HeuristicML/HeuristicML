// PPM-based lossless compressor. Pure empirical-count statistics + range coding.
// No neural networks, no gradient-based parameter optimization.
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <cmath>
typedef uint8_t u8; typedef uint16_t u16; typedef uint32_t u32; typedef uint64_t u64;

// ---------------- range coder (LZMA style, carry propagation) ----------------
struct RangeEnc {
  u64 low=0; u32 range=0xffffffffu; u8 cache=0; u64 csz=1; FILE* f;
  void shiftlow(){
    u32 carry=(u32)(low>>32);
    if(carry!=0 || (u32)low<0xff000000u){
      u8 t=cache;
      do{ fputc((u8)(t+carry),f); t=0xff; }while(--csz);
      cache=(u8)((u32)low>>24);
    }
    csz++; low=(u64)((u32)low<<8);
  }
  void enc(u32 cum,u32 freq,u32 tot){
    range/=tot; low+=(u64)range*cum; range*=freq;
    while(range<(1u<<24)){ range<<=8; shiftlow(); }
  }
  void finish(){ for(int i=0;i<5;i++) shiftlow(); }
};
struct RangeDec {
  u32 range=0xffffffffu, code=0; FILE* f;
  int gb(){ int c=fgetc(f); return c==EOF?0:c; }
  void init(){ gb(); for(int i=0;i<4;i++) code=(code<<8)|gb(); }
  u32 getfreq(u32 tot){ range/=tot; u32 v=code/range; if(v>=tot) v=tot-1; return v; }
  void dec(u32 cum,u32 freq){
    code-=range*cum; range*=freq;
    while(range<(1u<<24)){ range<<=8; code=(code<<8)|gb(); }
  }
};

// ---------------- model ----------------
static const int MAXK=20;
struct Node { u32 tag; u16 total; u8 nsym; u8 esc; u8 sym[8]; u8 cnt[8]; };

struct Params {
  int K=10;          // max order
  int bits=0;        // table bits per hashed order (0=auto)
  int minlen=12;     // min match length to use match model
  int L=8;           // match hash context bytes
  int maxcheck=64;   // backward verification cap
  int inc=1;         // count increment
  int rescale=512;   // node total rescale threshold
  int updmode=0;     // 0 all orders, 1 orders>=found, 2 orders<=found
  int see=0;         // secondary escape estimation
  int escmode=0;     // 0 method D, 1 method C
  int matchprior=2;
  int seed=12345;
  int excl=1;
  int pctx=0;   // per-context escape weight (0=off)
  int inherit=0;
  int usematchdbg=1;
  int useword=0; int wmin1=3; int wmin2=0; int wpos1=99; int wpos2=99; int wmax2=99; int usesparse=0; int wpos3=99; int spmode=0; int r0=65536; int r1=16384;
};

struct Model {
  Params P;
  int K, bits; u32 mask2;
  std::vector<Node*> tabs;   // per order 2..K
  std::vector<u32> tags;
  u16* c1=nullptr;           // order1 [256*256]
  u32* t1=nullptr;           // order1 row totals
  u32 c0[256]; u32 t0;
  u64 H[MAXK+2];
  u64 wordhash=0, prevwordhash=0; int wordlen=0;
  std::vector<int> chain;
  // match model
  u32* mpos=nullptr; u32* mtag=nullptr; u32 mmask;
  u32 mhit[80], mtot[80];
  // SEE tables
  u16* see_e=nullptr; u16* see_t=nullptr; int seebits=18;
  const u8* buf=nullptr; size_t n=0, pos=0;
  int foundorder;
  long dbg_wordhit=0,dbg_wordact=0;
  double bitsby[MAXK+3]; long cntby[MAXK+3]; double escbits_tot; long nesc; double matchbits; long nmatch;

  void init(const Params& p, size_t nn){
    P=p; K=P.K; n=nn;
    for(int i=0;i<MAXK+3;i++){bitsby[i]=0;cntby[i]=0;} escbits_tot=0;nesc=0;matchbits=0;nmatch=0;
    if(P.bits) bits=P.bits; else {
      int b=16; while((1ull<<(b+1))<=(u64)nn/2 && b<24) b++;
      bits=b;
    }
    mask2=(1u<<bits)-2;
    tabs.assign(K+4,nullptr);
    for(int k=2;k<=K;k++){ tabs[k]=(Node*)calloc((size_t)1<<bits,sizeof(Node)); }
    if(P.useword&1) tabs[K+1]=(Node*)calloc((size_t)1<<bits,sizeof(Node));
    if(P.useword&2) tabs[K+2]=(Node*)calloc((size_t)1<<bits,sizeof(Node));
    if(P.usesparse) tabs[K+3]=(Node*)calloc((size_t)1<<bits,sizeof(Node));
    chain.clear();
    for(int k=K;k>=0;k--){
      if((P.useword&2) && P.wpos2==k) chain.push_back(K+2);
      if((P.useword&1) && P.wpos1==k) chain.push_back(K+1);
      if(P.usesparse && P.wpos3==k) chain.push_back(K+3);
      chain.push_back(k);
    }
    if((P.useword&2) && P.wpos2>=K+1) chain.insert(chain.begin(),K+2);
    if((P.useword&1) && P.wpos1>=K+1) chain.insert(chain.begin(),K+1);
    if(P.usesparse && P.wpos3>=K+1) chain.insert(chain.begin(),K+3);
    c1=(u16*)calloc(65536,sizeof(u16)); t1=(u32*)calloc(256,sizeof(u32));
    for(int i=0;i<256;i++) c0[i]=1; t0=256;
    for(int i=0;i<=K+1;i++) H[i]=0;
    mmask=(1u<<22)-1;
    mpos=(u32*)calloc((size_t)1<<22,sizeof(u32));
    mtag=(u32*)calloc((size_t)1<<22,sizeof(u32));
    for(int i=0;i<80;i++){ mhit[i]=1; mtot[i]=2; }
    if(P.see){ see_e=(u16*)calloc((size_t)1<<seebits,sizeof(u16)); see_t=(u16*)calloc((size_t)1<<seebits,sizeof(u16)); }
  }
  ~Model(){ for(int k=2;k<=K+3;k++) free(tabs[k]); free(c1); free(t1); free(mpos); free(mtag); free(see_e); free(see_t); }

  inline u64 mix(u64 h){ h*=0xff51afd7ed558ccdULL; h^=h>>29; h*=0xc4ceb9fe1a85ec53ULL; h^=h>>32; return h; }

  inline u64 ctxkey(int k){ if(k<=K) return H[k]; if(k==K+1) return wordhash;
    if(k==K+3){ u64 a=pos>=1?buf[pos-1]:0,b=pos>=3?buf[pos-3]:0,c=pos>=5?buf[pos-5]:0,d=pos>=2?buf[pos-2]:0,e=pos>=4?buf[pos-4]:0;
      if(P.spmode==0) return a|(b<<8)|(c<<16);
      if(P.spmode==1) return a|(d<<8)|(e<<16);
      return a|(b<<8); }
    return prevwordhash*0x9E3779B97F4A7C15ULL+wordhash; }
  inline bool ctxactive(int k){ if(k<=K) return true; if(k==K+3) return P.usesparse&&pos>=5; if(k==K+1) return (P.useword&1)&&wordlen>=P.wmin1; return (P.useword&2)&&prevwordhash!=0&&wordlen>=P.wmin2&&wordlen<=P.wmax2; }
  inline Node* look(int k, u32& idx, u32& tag){
    u64 h=mix(ctxkey(k)); idx=((u32)h)&mask2; tag=(u32)(h>>32)|1u;
    Node* a=&tabs[k][idx];
    if(a->tag==tag) return a;
    Node* b=a+1;
    if(b->tag==tag) return b;
    return nullptr;
  }
  inline Node* alloc(int k,u32 idx,u32 tag){
    Node* a=&tabs[k][idx]; Node* b=a+1;
    Node* v;
    if(a->tag==0) v=a; else if(b->tag==0) v=b;
    else v=(a->total<=b->total)?a:b;
    v->tag=tag; v->total=0; v->nsym=0; v->esc=0;
    if(P.inherit && k>=3){
      Node* src=(k-1>=2)?lastptr[k-1]:nullptr;
      if(src && src->nsym){
        int sh=P.inherit; int tot=0,ns=0;
        for(int j=0;j<src->nsym && ns<8;j++){
          int c=src->cnt[j]>>sh; if(c<1)c=1; if(c>16)c=16;
          v->sym[ns]=src->sym[j]; v->cnt[ns]=(u8)c; tot+=c; ns++;
        }
        v->nsym=ns; v->total=tot;
      }
    }
    return v;
  }
  Node* lastptr[MAXK+2];
  inline void addsym(Node* nd,int s,int inc){
    int ns=nd->nsym;
    for(int i=0;i<ns;i++) if(nd->sym[i]==s){
      int c=nd->cnt[i]+inc; if(c>255)c=255; nd->cnt[i]=(u8)c; nd->total+=inc;
      if(nd->total>=P.rescale) rescale(nd);
      return;
    }
    if(ns<8){ nd->sym[ns]=(u8)s; nd->cnt[ns]=(u8)inc; nd->nsym=ns+1; nd->total+=inc; }
    else {
      // evict smallest count
      int mi=0; for(int i=1;i<8;i++) if(nd->cnt[i]<nd->cnt[mi]) mi=i;
      nd->total-=nd->cnt[mi];
      nd->sym[mi]=(u8)s; nd->cnt[mi]=(u8)inc; nd->total+=inc;
    }
    if(nd->total>=P.rescale) rescale(nd);
  }
  inline void rescale(Node* nd){
    int tot=0,ns=0;
    for(int i=0;i<nd->nsym;i++){
      int c=(nd->cnt[i]+1)>>1;
      if(c>0){ nd->sym[ns]=nd->sym[i]; nd->cnt[ns]=(u8)c; tot+=c; ns++; }
    }
    nd->nsym=ns; nd->total=tot; nd->esc=(nd->esc+1)>>1;
  }
  inline void updatehist(u8 b){
    for(int k=K+1;k>=1;k--) H[k]=H[k-1]*0x9E3779B97F4A7C15ULL+b;
    H[0]=0;
    bool wc=(b>='a'&&b<='z')||(b>='A'&&b<='Z')||(b>='0'&&b<='9')||b>=128;
    if(wc){ wordhash=wordhash*0x9E3779B97F4A7C15ULL+b; wordlen++; }
    else { if(wordlen>0) prevwordhash=wordhash; wordhash=0; wordlen=0; }
  }
  // match model: returns predicted byte or -1
  inline int matchpredict(int& mlen){
    mlen=0;
    if(pos<(size_t)P.L) return -1;
    u64 h=mix(H[P.L]); u32 idx=(u32)(h>>32)&mmask; u32 tag=(u32)h|1u;
    int pred=-1;
    if(mtag[idx]==tag){
      u32 j=mpos[idx];
      if(j<pos){
        int len=0; size_t a=pos-1,b2=j-1;
        int cap=P.maxcheck; if((size_t)cap>pos) cap=(int)pos; if((size_t)cap>j) cap=(int)j;
        while(len<cap && buf[a-len]==buf[b2-len]) len++;
        if(len>=P.minlen){ pred=buf[j]; mlen=len; }
      }
    }
    mtag[idx]=tag; mpos[idx]=(u32)pos;
    return pred;
  }
  inline int seeidx(int k,int d,int tot,int maxc,int nexcl,int wl){
    int tb=0; while((1<<(tb+1))<=tot && tb<15) tb++;
    int db=d>7?7:d;
    int mb=0; int r=(maxc*8)/(tot?tot:1); if(r>7)r=7; mb=r;
    int nb=nexcl>15?15:nexcl;
    int wlb= wl<=0?0: wl<3?1: wl<6?2: wl<10?3: wl<16?4:5;
    u64 h=((u64)k*8+db)*16+tb; h=h*8+mb; h=h*16+nb; h=h*6+wlb;
    h=mix(h);
    return (int)(h&((1ull<<seebits)-1));
  }
};

// ---------------- encode / decode ----------------
struct Ctx { u8 s; u32 f; };

static void run(Model& M, bool enc, FILE* out, const u8* in, size_t n, u8* decout){
  RangeEnc E; RangeDec D;
  if(enc){ E.f=out; } else { D.f=out; D.init(); } // for decode, 'out' is archive input
  u64 ex[4];
  std::vector<Node*> ptr(M.K+4);
  std::vector<u32> idxs(M.K+4), tgs(M.K+4);
  M.buf = enc? in : decout; M.n=n;
  Ctx list[300];
  for(size_t i=0;i<n;i++){
    M.pos=i;
    int sym = enc? in[i] : -1;
    // ---- match model ----
    int mlen=0; int pred=M.matchpredict(mlen);
    bool matchused=false;
    if(pred>=0){
      int b=mlen>79?79:mlen;
      u32 tot=M.mtot[b], hit=M.mhit[b];
      u32 ph=(u32)(((u64)(hit*2+1)*65536)/((u64)(tot*2+2)));
      if(ph<64)ph=64; if(ph>65536-64)ph=65536-64;
      bool mh;
      if(enc){ mh = (sym==pred); }
      else { u32 vv=D.getfreq(65536); mh = (vv<ph); }
      u32 cum,freq;
      if(mh){ cum=0; freq=ph; } else { cum=ph; freq=65536-ph; }
      if(enc) E.enc(cum,freq,65536); else D.dec(cum,freq);
      if(!enc) sym = mh? pred : -1;
      M.mtot[b]++; if(mh) M.mhit[b]++;
      if(M.mtot[b]>4000){ M.mtot[b]=(M.mtot[b]+1)>>1; M.mhit[b]=(M.mhit[b]+1)>>1; }
      if(mh){
        matchused=true;
        if(enc){ double bb=-log2((double)ph/65536.0); M.bitsby[M.K+1]+=bb; M.cntby[M.K+1]++; M.matchbits+=bb; M.nmatch++; }
      } else {
        if(enc){ double bb=-log2((double)(65536-ph)/65536.0); M.matchbits+=bb; M.nmatch++; }
        // exclude predicted symbol
        ex[0]=ex[1]=ex[2]=ex[3]=0;
        ex[pred>>6]|=1ULL<<(pred&63);
      }
    }
    if(!matchused){
      if(pred<0){ ex[0]=ex[1]=ex[2]=ex[3]=0; }
      // ---- PPM ----
      for(int k=M.K+3;k>=2;k--){ if(M.ctxactive(k)){ ptr[k]=M.look(k,idxs[k],tgs[k]); M.lastptr[k]=ptr[k]; if(k>M.K&&ptr[k])M.dbg_wordhit++; if(k>M.K)M.dbg_wordact++; } else ptr[k]=nullptr; }
      int found=-1; double escbits=0;
      for(size_t ci=0;ci<M.chain.size() && found<0;ci++){
        int k=M.chain[ci];
        int nl=0; u32 nn=0; int maxc=0;
        int nexcl=__builtin_popcountll(ex[0])+__builtin_popcountll(ex[1])+__builtin_popcountll(ex[2])+__builtin_popcountll(ex[3]);
        if(k>=2){
          Node* nd=ptr[k]; if(!nd) continue;
          for(int j=0;j<nd->nsym;j++){
            int s=nd->sym[j];
            if(ex[s>>6]&(1ULL<<(s&63))) continue;
            int c=nd->cnt[j];
            list[nl].s=(u8)s; list[nl].f=(u32)(M.P.escmode==2? (c*c>65535?65535:c*c) : (M.P.escmode? c : 2*c-1));
            nn+=c; if(c>maxc)maxc=c; nl++;
          }
        } else if(k==1){
          u32 row=(u32)M.H[1]&255; // last byte
          u16* r=M.c1+row*256;
          if(M.t1[row]==0) continue;
          for(int s=0;s<256;s++){
            if(ex[s>>6]&(1ULL<<(s&63))) continue;
            int c=r[s]; if(!c) continue;
            list[nl].s=(u8)s; list[nl].f=(u32)(M.P.escmode==2? (c*c>65535?65535:c*c) : (M.P.escmode? c : 2*c-1));
            nn+=c; if(c>maxc)maxc=c; nl++;
          }
        } else {
          for(int s=0;s<256;s++){
            if(ex[s>>6]&(1ULL<<(s&63))) continue;
            int c=M.c0[s]; if(!c) continue;
            list[nl].s=(u8)s; list[nl].f=(u32)(M.P.escmode==2? (c*c>65535?65535:c*c) : (M.P.escmode? c : 2*c-1));
            nn+=c; if(c>maxc)maxc=c; nl++;
          }
        }
        if(nl==0) continue;
        u32 escf, total;
        if(M.P.escmode){ escf=(u32)nl; total=nn+nl; }
        else { escf=(u32)nl; total=2*nn; }
        if(M.P.see && k>=1){
          int si=M.seeidx(k,nl,nn,maxc,nexcl,M.wordlen);
          u32 e=M.see_e[si], t=M.see_t[si];
          u32 pe=(u32)(((u64)(e*2+1)*65536)/((u64)(t*2+2)));
          if(M.P.pctx && k>=2 && ptr[k]){
            Node* nd=ptr[k];
            u32 W=M.P.pctx;
            u64 num=(u64)nd->esc*65536 + (u64)W*pe;
            u64 den=(u64)nd->esc + nn + W;
            pe=(u32)(num/den);
          }
          if(pe<32)pe=32; if(pe>65536-32)pe=65536-32;
          // scale symbol freqs to 65536-pe
          if(pe>(u32)(65536-4*nl-4)) pe=(u32)(65536-4*nl-4);
          u32 rem=65536-pe;
          u32 sumf=0; for(int j=0;j<nl;j++) sumf+=list[j].f;
          u32 acc=0; int mi=0;
          for(int j=0;j<nl;j++){
            u32 f=(u32)(((u64)list[j].f*rem)/sumf); if(f<1)f=1;
            list[j].f=f; acc+=f; if(f>list[mi].f) mi=j;
          }
          while(acc>rem){ int bj=-1; for(int j=0;j<nl;j++) if(list[j].f>1&&(bj<0||list[j].f>list[bj].f)) bj=j; if(bj<0)break; list[bj].f--; acc--; }
          if(acc<rem) list[mi].f+=(rem-acc);
          total=65536; escf=pe;
        }
        u32 esccum=total-escf;
        // locate symbol
        u32 cum=0; int hit=-1;
        if(enc){
          for(int j=0;j<nl;j++){ if(list[j].s==sym){ hit=j; break; } cum+=list[j].f; }
        } else {
          u32 v=D.getfreq(total);
          if(v>=esccum){ hit=-1; }
          else { u32 acc=0; for(int j=0;j<nl;j++){ if(v<acc+list[j].f){ hit=j; cum=acc; break; } acc+=list[j].f; } }
        }
        // mark all symbols at this order excluded
        if(M.P.excl) for(int j=0;j<nl;j++){ int s=list[j].s; ex[s>>6]|=1ULL<<(s&63); }
        if(hit>=0){
          if(enc) E.enc(cum,list[hit].f,total);
          else { D.dec(cum,list[hit].f); sym=list[hit].s; }
          found=k;
          { double bb=-log2((double)list[hit].f/(double)total); if(enc){M.bitsby[k]+=bb+escbits; M.cntby[k]++;} }
          if(M.P.see && k>=1){ int si=M.seeidx(k,nl,nn,maxc,nexcl,M.wordlen); M.see_t[si]++; if(M.see_t[si]>4000){M.see_t[si]=(M.see_t[si]+1)>>1; M.see_e[si]=(M.see_e[si]+1)>>1;} }
        } else {
          if(enc) E.enc(esccum,escf,total);
          else D.dec(esccum,escf);
          { double bb=-log2((double)escf/(double)total); M.escbits_tot+=bb; M.nesc++; if(enc) escbits+=bb; }
          if(k>=2 && ptr[k] && ptr[k]->esc<255) ptr[k]->esc++;
          if(M.P.see && k>=1){ int si=M.seeidx(k,nl,nn,maxc,nexcl,M.wordlen); M.see_t[si]++; M.see_e[si]++; if(M.see_t[si]>4000){M.see_t[si]=(M.see_t[si]+1)>>1; M.see_e[si]=(M.see_e[si]+1)>>1;} }
        }
      }
      if(found<0){ fprintf(stderr,"model failure at %zu sym=%d c0=%u ex=%d pred=%d mlen=%d K=%d\n",i,sym,M.c0[sym],(int)(ex[sym>>6]&(1ULL<<(sym&63))),pred,mlen,M.K); for(int k=M.K;k>=0;k--){ if(k>=2){ Node* nd=ptr[k]; fprintf(stderr,"k=%d nd=%p nsym=%d\n",k,(void*)nd,nd?nd->nsym:-1);} } exit(1); }
      M.foundorder=found;
      if(!enc) decout[i]=(u8)sym;
    } else {
      M.foundorder=(M.P.updmode==1)?0:M.K+1;
      if(!enc) decout[i]=(u8)sym;
    }
    // ---- update ----
    int s=sym;
    int lo=0, hi=M.K+3;
    if(M.P.updmode==1) lo=std::min(M.foundorder,M.K);
    if(M.P.updmode==2) hi=std::min(M.foundorder,M.K+2);
    if(M.P.updmode==3) lo=std::min(M.foundorder,M.K);
    for(int k=0;k<=M.K+3;k++){
      bool do_upd;
      if(M.P.updmode==3) do_upd = (k<2) || (k>=std::min(M.foundorder,M.K));
      else do_upd = (k>=lo && k<=hi);
      if(!do_upd) continue;
      if(k>=M.K+1 && !M.ctxactive(k)) continue;

      if(k==0){
        M.c0[s]+=M.P.inc; M.t0+=M.P.inc;
        if(M.t0>=(u32)M.P.r0){ M.t0=0; for(int j=0;j<256;j++){ M.c0[j]=(M.c0[j]+1)>>1; M.t0+=M.c0[j]; } }
      } else if(k==1){
        u32 row=(u32)M.H[1]&255;
        u16* r=M.c1+row*256;
        r[s]+=M.P.inc; M.t1[row]+=M.P.inc;
        if(M.t1[row]>=(u32)M.P.r1){ u32 tt=0; for(int j=0;j<256;j++){ r[j]=(r[j]+1)>>1; tt+=r[j]; } M.t1[row]=tt; }
      } else {
        Node* nd=ptr[k];
        if(!nd) nd=M.alloc(k,idxs[k],tgs[k]);
        M.addsym(nd,s,M.P.inc);
      }
    }
    M.updatehist((u8)s);
  }
  if(enc) E.finish();
  if(enc && getenv("PPMSTATS")){
    double tb=0; for(int k=0;k<=M.K+1;k++){ tb+=M.bitsby[k]; }
    fprintf(stderr,"total bits=%.0f (%.4f bpc)\n",tb,tb/n);
    for(int k=0;k<=M.K+1;k++) if(M.cntby[k]) fprintf(stderr,"  ord %2d: cnt=%8ld (%.3f) bits=%.0f avg=%.3f\n",k,M.cntby[k],(double)M.cntby[k]/n,M.bitsby[k],M.bitsby[k]/M.cntby[k]);
    fprintf(stderr,"  wordact=%ld wordhit=%ld\n",M.dbg_wordact,M.dbg_wordhit);
    fprintf(stderr,"  escapes=%ld escbits=%.0f avg=%.3f ; match tries=%ld matchbits=%.0f\n",M.nesc,M.escbits_tot,M.nesc?M.escbits_tot/M.nesc:0,M.nmatch,M.matchbits);
    if(M.P.usematchdbg){} 
    if(getenv("PPMSTATS")&&M.P.minlen<90000){ fprintf(stderr,"MATCH buckets (len: trials hits rate):\n");
      for(int b=0;b<80;b++) if(M.mtot[b]>200) fprintf(stderr,"  len%d: t=%u h=%u rate=%.4f\n",b,M.mtot[b],M.mhit[b],(double)M.mhit[b]/M.mtot[b]); }
    if(M.P.see){ fprintf(stderr,"SEE table (k,d,tb,mb): trials escapes pe\n");
      for(int k=1;k<=M.K;k++) for(int d=1;d<=3;d++) for(int tb=0;tb<6;tb++){ int si=M.seeidx(k,d,1<<tb,(1<<tb),0,0); if(M.see_t[si]>50) fprintf(stderr,"  k=%d d=%d tot~%d det: t=%u e=%u pe=%.3f\n",k,d,1<<tb,M.see_t[si],M.see_e[si],(2.0*M.see_e[si]+1)/(2.0*M.see_t[si]+2)); }
    }
  }
}

int main(int argc,char**argv){
  if(argc<4){ fprintf(stderr,"usage: ppm e|d in out [opts]\n"); return 1; }
  bool enc = argv[1][0]=='e';
  Params P;
  size_t limit=0;
  for(int i=4;i<argc;i++){
    std::string a=argv[i];
    auto val=[&](){ return atoi(argv[++i]); };
    if(a=="-K")P.K=val(); else if(a=="-B")P.bits=val(); else if(a=="-m")P.minlen=val();
    else if(a=="-L")P.L=val(); else if(a=="-c")P.maxcheck=val(); else if(a=="-i")P.inc=val();
    else if(a=="-r")P.rescale=val(); else if(a=="-u")P.updmode=val(); else if(a=="-s")P.see=val();
    else if(a=="-e")P.escmode=val(); else if(a=="-x")P.excl=val(); else if(a=="-p")P.pctx=val(); else if(a=="-I")P.inherit=val(); else if(a=="-W")P.useword=val(); else if(a=="-w1")P.wmin1=val(); else if(a=="-w2")P.wmin2=val(); else if(a=="-wp1")P.wpos1=val(); else if(a=="-wp2")P.wpos2=val(); else if(a=="-wm2")P.wmax2=val(); else if(a=="-us")P.usesparse=val(); else if(a=="-wp3")P.wpos3=val(); else if(a=="-sp")P.spmode=val(); else if(a=="-r0")P.r0=val(); else if(a=="-r1")P.r1=val(); else if(a=="-n")limit=(size_t)val();
    else { fprintf(stderr,"unknown opt %s\n",a.c_str()); return 1; }
  }
  if(P.K<1)P.K=1; if(P.K>MAXK)P.K=MAXK;
  if(P.L>P.K)P.L=P.K;
  if(enc){
    FILE* fin=fopen(argv[2],"rb"); if(!fin){perror("in");return 1;}
    fseek(fin,0,SEEK_END); size_t fsz=ftell(fin); fseek(fin,0,SEEK_SET);
    if(limit && limit<fsz) fsz=limit;
    std::vector<u8> in(fsz);
    if(fsz && fread(in.data(),1,fsz,fin)!=fsz){fprintf(stderr,"read fail\n");return 1;}
    fclose(fin);
    FILE* fout=fopen(argv[3],"wb"); if(!fout){perror("out");return 1;}
    static u8 iobuf[1<<16]; setvbuf(fout,(char*)iobuf,_IOFBF,sizeof(iobuf));
    Model M; M.init(P,fsz);
    fputc('P',fout); fputc('2',fout);
    u32 nn=(u32)fsz; fwrite(&nn,4,1,fout);
    u16 hdr[22]={(u16)P.K,(u16)M.bits,(u16)P.L,(u16)P.maxcheck,(u16)P.inc,(u16)P.rescale,(u16)P.updmode,(u16)P.see,(u16)P.escmode,(u16)P.excl,(u16)P.pctx,(u16)P.inherit,(u16)P.useword,(u16)P.wmin1,(u16)P.wmin2,(u16)P.wpos1,(u16)P.wpos2,(u16)P.wmax2,(u16)P.usesparse,(u16)P.wpos3,(u16)(P.r0>>4),(u16)(P.r1>>4)};
    fwrite(hdr,2,22,fout); u32 ml=(u32)P.minlen; fwrite(&ml,4,1,fout);
    run(M,true,fout,in.data(),fsz,nullptr);
    fclose(fout);
  } else {
    FILE* fa=fopen(argv[2],"rb"); if(!fa){perror("archive");return 1;}
    static u8 iobuf[1<<16]; setvbuf(fa,(char*)iobuf,_IOFBF,sizeof(iobuf));
    int c1=fgetc(fa),c2=fgetc(fa);
    if(c1!='P'||c2!='2'){fprintf(stderr,"bad magic\n");return 1;}
    u32 nn; if(fread(&nn,4,1,fa)!=1)return 1;
    u16 hdr[22]; if(fread(hdr,2,22,fa)!=22)return 1;
    u32 ml; if(fread(&ml,4,1,fa)!=1)return 1;
    P.K=hdr[0]; P.bits=hdr[1]; P.L=hdr[2]; P.maxcheck=hdr[3]; P.inc=hdr[4]; P.rescale=hdr[5];
    P.updmode=hdr[6]; P.see=hdr[7]; P.escmode=hdr[8]; P.excl=hdr[9]; P.pctx=hdr[10]; P.inherit=hdr[11]; P.useword=hdr[12]; P.wmin1=hdr[13]; P.wmin2=hdr[14]; P.wpos1=hdr[15]; P.wpos2=hdr[16]; P.wmax2=hdr[17]; P.usesparse=hdr[18]; P.wpos3=hdr[19]; P.r0=(int)hdr[20]<<4; P.r1=(int)hdr[21]<<4;
    P.minlen=(int)ml;
    Model M; M.init(P,nn);
    std::vector<u8> outv(nn);
    run(M,false,fa,nullptr,nn,outv.data());
    fclose(fa);
    FILE* fo=fopen(argv[3],"wb"); if(!fo){perror("out");return 1;}
    static u8 obuf[1<<16]; setvbuf(fo,(char*)obuf,_IOFBF,sizeof(obuf));
    if(nn && fwrite(outv.data(),1,nn,fo)!=nn){fprintf(stderr,"write fail\n");return 1;}
    fclose(fo);
  }
  return 0;
}
