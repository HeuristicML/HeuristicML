// Selective-search style hierarchical grouping (graph segmentation + greedy region merging).
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <queue>
#include <random>
#include <immintrin.h>
using namespace std;

static inline int uf_find(int* p, int x){ while(p[x]!=x){ p[x]=p[p[x]]; x=p[x];} return x; }

static void smooth3(const uint8_t* src, float* dst, int H, int W, float sigma, const float* chscale){
  // dst planar 3xHxW
  int r=3; float k[4]; float s=0; for(int i=0;i<=r;i++){ k[i]=exp(-0.5f*i*i/(sigma*sigma)); s+= i?2*k[i]:k[i]; } for(int i=0;i<=r;i++) k[i]/=s;
  vector<float> tmp(H*W), row(W+2*r);
  for(int c=0;c<3;c++){
    for(int y=0;y<H;y++){
      const uint8_t* p=src+y*W*3+c; float sc=chscale[c];
      for(int x=0;x<W;x++) row[x+r]=p[x*3]*sc;
      for(int i=0;i<r;i++){ row[i]=row[2*r-i<W+r?2*r-i:r]; row[W+r+i]=row[max(r,W+r-2-i)]; }
      float* o=&tmp[y*W]; const float* q=&row[r];
      for(int x=0;x<W;x++) o[x]=k[0]*q[x]+k[1]*(q[x-1]+q[x+1])+k[2]*(q[x-2]+q[x+2])+k[3]*(q[x-3]+q[x+3]);
    }
    float* D=dst+c*H*W;
    for(int y=0;y<H;y++){
      const float* a[7]; for(int i=-r;i<=r;i++){ int yy=y+i; if(yy<0) yy=min(H-1,-yy); if(yy>=H) yy=max(0,2*H-2-yy); a[i+r]=&tmp[yy*W]; }
      float* o=D+y*W;
      for(int x=0;x<W;x++) o[x]=k[0]*a[3][x]+k[1]*(a[2][x]+a[4][x])+k[2]*(a[1][x]+a[5][x])+k[3]*(a[0][x]+a[6][x]);
    }
  }
}

struct EdgeSet { vector<uint16_t> w; vector<int> a; vector<int8_t> dir; vector<int> order; int n; };

// builds sorted edges once per colour space, reused for each k
static void build_edges(const float* I,int H,int W, vector<int>& ea, vector<int>& eb, vector<float>& ew){
  int N=H*W; const float *R=I,*G=I+N,*B=I+2*N;
  int dxs[4]={1,0,1,1}, dys[4]={0,1,1,-1};
  vector<uint16_t> q; q.resize((size_t)4*N); vector<int> cnt(16385,0);
  size_t m=0; vector<int> aa((size_t)4*N), bb((size_t)4*N);
  for(int d=0;d<4;d++){
    int dx=dxs[d],dy=dys[d];
    for(int y=0;y<H;y++){
      int y2=y+dy; if(y2<0||y2>=H) continue;
      int n=W-dx; const float*r0=R+y*W,*r1=R+y2*W+dx,*g0=G+y*W,*g1=G+y2*W+dx,*b0=B+y*W,*b1=B+y2*W+dx;
      uint16_t* qq=&q[m]; int* pa=&aa[m]; int* pb=&bb[m]; int o0=y*W,o1=y2*W+dx;
      for(int x=0;x<n;x++){ float u=r0[x]-r1[x],v=g0[x]-g1[x],w=b0[x]-b1[x]; float s=sqrtf(u*u+v*v+w*w)*37.0f; qq[x]=(uint16_t)(int)min(s,16383.0f); pa[x]=o0+x; pb[x]=o1+x; }
      m+=n;
    }
  }
  for(size_t i=0;i<m;i++) cnt[q[i]+1]++;
  for(int i=0;i<16384;i++) cnt[i+1]+=cnt[i];
  ea.resize(m); eb.resize(m); ew.resize(m);
  for(size_t i=0;i<m;i++){ int p=cnt[q[i]]++; ea[p]=aa[i]; eb[p]=bb[i]; ew[p]=q[i]*(1.0f/37.0f); }
}

static int segment(int N,const vector<int>& ea,const vector<int>& eb,const vector<float>& ew,float k,int minsize,int* lab){
  vector<int> p(N), sz(N,1); vector<float> thr(N,k);
  for(int i=0;i<N;i++) p[i]=i;
  size_t m=ea.size();
  for(size_t i=0;i<m;i++){
    int a=uf_find(p.data(),ea[i]), b=uf_find(p.data(),eb[i]); if(a==b) continue;
    float w=ew[i]; if(w<=thr[a]&&w<=thr[b]){ if(sz[a]<sz[b]) swap(a,b); p[b]=a; sz[a]+=sz[b]; thr[a]=w+k/sz[a]; }
  }
  for(size_t i=0;i<m;i++){
    int a=uf_find(p.data(),ea[i]), b=uf_find(p.data(),eb[i]); if(a==b) continue;
    if(sz[a]<minsize||sz[b]<minsize){ if(sz[a]<sz[b]) swap(a,b); p[b]=a; sz[a]+=sz[b]; }
  }
  vector<int> id(N,-1); int n=0;
  for(int i=0;i<N;i++){ int r=uf_find(p.data(),i); if(id[r]<0) id[r]=n++; lab[i]=id[r]; }
  return n;
}

static const int NC=80, NT=240, NH=320; // colour hist 75 padded to 80, texture 240
struct Reg { int size,x0,y0,x1,y1; bool alive; vector<int> nb; };

static inline float hsim(const float*a,const float*b,int from,int to){
  __m512 s=_mm512_setzero_ps(); for(int i=from;i<to;i+=16) s=_mm512_add_ps(s,_mm512_min_ps(_mm512_loadu_ps(a+i),_mm512_loadu_ps(b+i))); return _mm512_reduce_add_ps(s);
}

struct Box5 { short x0,y0,x1,y1; float pr; };

static void group(const vector<Reg>& R0,const vector<float>& H0,int n0,int im,int strat,vector<Box5>& out,mt19937& rng){
  vector<Reg> R(R0); R.resize(2*n0); vector<float> Hh(2*(size_t)n0*NH); memcpy(Hh.data(),H0.data(),sizeof(float)*n0*(size_t)NH);
  struct E{float s;int a,b; bool operator<(const E&o)const{return s<o.s;}};
  float wc=(strat==0||strat==4)?1:0, wt=(strat==0||strat==1)?1:0, ws=(strat==4)?0:((strat==2)?0:1), wf=(strat==3||strat==4)?0:1; 
  // strat 0: CTSF, 1: TSF, 2: F, 3: S, 4: C
  auto sim=[&](int a,int b){ float s=0; const float*ha=&Hh[(size_t)a*NH],*hb=&Hh[(size_t)b*NH];
    if(wc) s+=hsim(ha,hb,0,NC); if(wt) s+=hsim(ha,hb,NC,NH);
    const Reg&A=R[a],&B=R[b]; float sz=A.size+B.size; if(ws) s+=1-sz/im;
    if(wf){ float bb=(float)(max(A.x1,B.x1)-min(A.x0,B.x0)+1)*(max(A.y1,B.y1)-min(A.y0,B.y0)+1); s+=1-(bb-sz)/im; }
    return s; };
  vector<E> init; for(int i=0;i<n0;i++) for(int j:R[i].nb) if(j>i) init.push_back({sim(i,j),i,j});
  priority_queue<E> Q(less<E>(),std::move(init));
  int n=n0; vector<int> mark(2*n0,-1);
  while(!Q.empty()){
    E e=Q.top(); Q.pop(); if(!R[e.a].alive||!R[e.b].alive) continue;
    Reg&A=R[e.a]; Reg&B=R[e.b]; Reg&C=R[n]; C.size=A.size+B.size; C.x0=min(A.x0,B.x0);C.y0=min(A.y0,B.y0);C.x1=max(A.x1,B.x1);C.y1=max(A.y1,B.y1); C.alive=true; A.alive=B.alive=false;
    float wa=(float)A.size/C.size, wb=1-wa; float*h=&Hh[(size_t)n*NH],*ha=&Hh[(size_t)e.a*NH],*hb=&Hh[(size_t)e.b*NH]; for(int i=0;i<NH;i++) h[i]=wa*ha[i]+wb*hb[i];
    C.nb.clear(); mark[e.a]=mark[e.b]=n;
    for(int pass=0;pass<2;pass++) for(int j:(pass?B:A).nb) if(R[j].alive&&mark[j]!=n){ mark[j]=n; C.nb.push_back(j); }
    for(int j:C.nb){ R[j].nb.push_back(n); Q.push({sim(n,j),n,j}); }
    n++;
  }
  uniform_real_distribution<float> U(0,1);
  for(int i=0;i<n;i++) out.push_back({(short)R[i].x0,(short)R[i].y0,(short)R[i].x1,(short)R[i].y1,(float)(n-i)*U(rng)});
}

extern "C" int ss_run(const uint8_t** imgs,const float* chscale,int ncs,int H,int W,const float* ks,int nk,const int* strats,int ns,int minside,float* boxes,int maxn,uint16_t* labgrid /*ncs*nk x gh x gw*/,int gstep,float* labbox /*ncs*nk x 4096 x 4*/, int seed){
  int N=H*W; vector<float> S(3*(size_t)N); vector<int> ea,eb; vector<float> ew; vector<int> lab(N); vector<Box5> all; mt19937 rng(seed);
  int gh=(H+gstep-1)/gstep,gw=(W+gstep-1)/gstep;
  vector<uint8_t> tb; vector<uint8_t> cb;
  static const float co[8]={1,0.70710678f,0,-0.70710678f,-1,-0.70710678f,0,0.70710678f}, si[8]={0,0.70710678f,1,0.70710678f,0,-0.70710678f,-1,-0.70710678f};
  for(int c=0;c<ncs;c++){
    smooth3(imgs[c],S.data(),H,W,0.8f,chscale+3*c);
    build_edges(S.data(),H,W,ea,eb,ew);
    // subsampled histogram bins
    int sh=H/2,sw=W/2; int M=sh*sw; tb.assign((size_t)M*24,0); cb.assign((size_t)M*3,0);
    for(int ch=0;ch<3;ch++){ const float*P=&S[ch*(size_t)N];
      for(int y=0;y<sh;y++){ int yy=2*y+(y>0?0:1); if(yy>H-2) yy=H-2; if(yy<1) yy=1; const float*p=P+yy*W; if(H<3||W<3) continue;
        for(int x=0;x<sw;x++){ int xx=2*x+1; if(xx>W-2) xx=W-2; float dx=p[xx+1]-p[xx-1],dy=p[xx+W]-p[xx-W]; uint8_t*t=&tb[((size_t)y*sw+x)*24+ch*8];
          for(int o=0;o<8;o++){ float r=(dx*co[o]+dy*si[o])*0.33f; t[o]=(uint8_t)(int)min(9.0f,max(0.0f,r)); }
          cb[((size_t)y*sw+x)*3+ch]=(uint8_t)min(24,(int)(p[xx]*(25.0f/256.0f))); } } }
    for(int k=0;k<nk;k++){
      int n=segment(N,ea,eb,ew,ks[k],(int)ks[k],lab.data()); if(n<1) continue;
      vector<Reg> R(n); for(auto&r:R){ r.size=0;r.x0=1<<20;r.y0=1<<20;r.x1=-1;r.y1=-1;r.alive=true; }
      for(int y=0;y<H;y++){ const int*l=&lab[y*W]; for(int x=0;x<W;x++){ Reg&r=R[l[x]]; r.size++; if(x<r.x0)r.x0=x; if(x>r.x1)r.x1=x; if(y<r.y0)r.y0=y; if(y>r.y1)r.y1=y; } }
      vector<float> Hs((size_t)n*NH,0); vector<int> ct(n,0);
      for(int y=0;y<sh;y++) for(int x=0;x<sw;x++){ int l=lab[(2*y)*W+2*x+(2*x+1<W?1:0)]; size_t q=(size_t)y*sw+x; float*h=&Hs[(size_t)l*NH]; const uint8_t*c3=&cb[q*3]; h[c3[0]]++; h[25+c3[1]]++; h[50+c3[2]]++; const uint8_t*t=&tb[q*24]; float*ht=h+NC; for(int o=0;o<24;o++) ht[o*10+t[o]]++; ct[l]++; }
      for(int i=0;i<n;i++){ float*h=&Hs[(size_t)i*NH]; float a=ct[i]?1.0f/(3*ct[i]):0,b=ct[i]?1.0f/(24*ct[i]):0; for(int j=0;j<NC;j++)h[j]*=a; for(int j=NC;j<NH;j++)h[j]*=b; }
      vector<uint8_t> adj((size_t)n*n,0);
      for(int y=0;y<H;y++){ const int*l=&lab[y*W]; for(int x=0;x+1<W;x++) if(l[x]!=l[x+1]){ adj[(size_t)l[x]*n+l[x+1]]=1; adj[(size_t)l[x+1]*n+l[x]]=1; } if(y+1<H) for(int x=0;x<W;x++) if(l[x]!=l[x+W]){ adj[(size_t)l[x]*n+l[x+W]]=1; adj[(size_t)l[x+W]*n+l[x]]=1; } }
      for(int i=0;i<n;i++) for(int j=0;j<n;j++) if(adj[(size_t)i*n+j]) R[i].nb.push_back(j);
      for(int s=0;s<ns;s++) group(R,Hs,n,N,strats[s],all,rng);
      if(labgrid){ int si_=c*nk+k; uint16_t*lg=labgrid+(size_t)si_*gh*gw; for(int y=0;y<gh;y++) for(int x=0;x<gw;x++){ int yy=min(H-1,y*gstep+gstep/2),xx=min(W-1,x*gstep+gstep/2); lg[y*gw+x]=(uint16_t)min(4095,lab[yy*W+xx]); }
        float*lb=labbox+(size_t)si_*4096*4; for(int i=0;i<min(n,4096);i++){ lb[4*i]=R[i].x0; lb[4*i+1]=R[i].y0; lb[4*i+2]=R[i].x1; lb[4*i+3]=R[i].y1; } }
    }
  }
  sort(all.begin(),all.end(),[](const Box5&a,const Box5&b){return a.pr<b.pr;});
  vector<uint64_t> seen; seen.reserve(all.size()); 
  // dedupe via hash
  size_t hs=1; while(hs<all.size()*2+2) hs<<=1; vector<uint64_t> ht(hs,~0ull); int nout=0;
  for(auto&b:all){ if(b.x1-b.x0+1<minside||b.y1-b.y0+1<minside) continue; uint64_t key=((uint64_t)(uint16_t)b.x0<<48)|((uint64_t)(uint16_t)b.y0<<32)|((uint64_t)(uint16_t)b.x1<<16)|(uint16_t)b.y1; size_t p=(key*0x9E3779B97F4A7C15ull)>>20&(hs-1); bool dup=false; while(ht[p]!=~0ull){ if(ht[p]==key){dup=true;break;} p=(p+1)&(hs-1);} if(dup) continue; ht[p]=key; if(nout>=maxn) break; boxes[4*nout]=b.x0; boxes[4*nout+1]=b.y0; boxes[4*nout+2]=b.x1; boxes[4*nout+3]=b.y1; nout++; }
  return nout;
}
