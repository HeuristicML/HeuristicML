// Radar nowcasting kernels: block-matching motion (discrete search), Lagrangian
// feature maps, and bagged impurity-based histogram trees.  No gradients anywhere.
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <vector>
#include <string>
#include <algorithm>
#include <omp.h>
#ifdef __AVX2__
#include <immintrin.h>
#endif
using std::vector; using std::min; using std::max;
static const int H=384, W=384, N=H*W;
static const int Q=96, QN=Q*Q;       // 4x reduced grid
static const int B=24, BN=B*B;       // 16 px blocks
static const int ND=97;              // trajectory nodes every 4 px

typedef float v8f __attribute__((vector_size(32),aligned(4)));
struct Rng{ uint64_t s; Rng(uint64_t x){s=x*0x9E3779B97F4A7C15ull+0x1234567ull; for(int i=0;i<4;i++)next();}
  uint64_t next(){ uint64_t z=(s+=0x9E3779B97F4A7C15ull); z=(z^(z>>30))*0xBF58476D1CE4E5B9ull; z=(z^(z>>27))*0x94D049BB133111EBull; return z^(z>>31);}
  double uni(){return (next()>>11)*(1.0/9007199254740992.0);} uint32_t below(uint32_t n){return (uint32_t)(((next()>>32)*(uint64_t)n)>>32);} };

// ---------- blur helpers (repeated normalised box means) ----------
static void transp(const float* a,int h,int w,float* o){ const int K=16; for(int y0=0;y0<h;y0+=K)for(int x0=0;x0<w;x0+=K){ int y1=min(h,y0+K),x1=min(w,x0+K); for(int y=y0;y<y1;y++)for(int x=x0;x<x1;x++) o[(size_t)x*h+y]=a[(size_t)y*w+x]; } }
static void vpass(const float* a,int h,int w,int r,float* o,float* s){ memset(s,0,sizeof(float)*w); int c=0;
  for(int y=0;y<min(r,h);y++){ const float* p=a+(size_t)y*w; for(int x=0;x<w;x++) s[x]+=p[x]; c++; }
  for(int y=0;y<h;y++){ const float*p=(y+r<h)?a+(size_t)(y+r)*w:nullptr,*q=(y-r-1>=0)?a+(size_t)(y-r-1)*w:nullptr; float*t=o+(size_t)y*w; if(p)c++; if(q)c--; const float ic=1.f/c;
    if(p&&q) for(int x=0;x<w;x++){ float v=s[x]+p[x]-q[x]; s[x]=v; t[x]=v*ic; } else if(p) for(int x=0;x<w;x++){ float v=s[x]+p[x]; s[x]=v; t[x]=v*ic; } else if(q) for(int x=0;x<w;x++){ float v=s[x]-q[x]; s[x]=v; t[x]=v*ic; } else for(int x=0;x<w;x++) t[x]=s[x]*ic; } }
static void gblur(const float* in,float* out,int h,int w,int r,int passes=3){ static thread_local vector<float> A,B2,S; A.resize((size_t)h*w); B2.resize((size_t)h*w); S.resize(max(h,w)); const float*c=in; float*x=A.data(),*y=B2.data();
  for(int i=0;i<passes;i++){ vpass(c,h,w,r,x,S.data()); c=x; std::swap(x,y); } transp(c,h,w,x); c=x; std::swap(x,y);
  for(int i=0;i<passes;i++){ vpass(c,w,h,r,x,S.data()); c=x; std::swap(x,y); } transp(c,w,h,out); }
static void chamfer(const uint8_t* m,float* d,float cap){ for(int i=0;i<N;i++) d[i]=m[i]?0.f:cap; const float D=1.41421356f;
  for(int y=0;y<H;y++){ float*r=d+y*W; const float*u=y?r-W:nullptr; for(int x=0;x<W;x++){ float v=r[x]; if(v==0) continue; if(x) v=min(v,r[x-1]+1); if(u){ v=min(v,u[x]+1); if(x) v=min(v,u[x-1]+D); if(x<W-1) v=min(v,u[x+1]+D);} r[x]=v; } }
  for(int y=H-1;y>=0;y--){ float*r=d+y*W; const float*u=y<H-1?r+W:nullptr; for(int x=W-1;x>=0;x--){ float v=r[x]; if(v==0) continue; if(x<W-1) v=min(v,r[x+1]+1); if(u){ v=min(v,u[x]+1); if(x) v=min(v,u[x-1]+D); if(x<W-1) v=min(v,u[x+1]+D);} r[x]=v; } } }
static void down4(const float* in,float* out){ for(int y=0;y<Q;y++)for(int x=0;x<Q;x++){ float s=0; for(int j=0;j<4;j++){const float*p=in+(4*y+j)*W+4*x; s+=p[0]+p[1]+p[2]+p[3];} out[y*Q+x]=s/16; } }
static void up4(const float* in,float* out){ // bilinear, cell centres
  static thread_local int i0[W]; static thread_local float f0[W];
  for(int x=0;x<W;x++){ float g=(x+0.5f)/4-0.5f; g=max(0.f,min(g,Q-1.0f)); int i=min((int)g,Q-2); i0[x]=i; f0[x]=g-i; }
  vector<float> row(Q);
  for(int y=0;y<H;y++){ int i=i0[y]; float f=f0[y]; const float*a=in+i*Q,*b=in+(i+1)*Q; for(int x=0;x<Q;x++) row[x]=a[x]*(1-f)+b[x]*f;
    float*o=out+y*W; for(int x=0;x<W;x++) o[x]=row[i0[x]]*(1-f0[x])+row[i0[x]+1]*f0[x]; } }
// separable max/min filter radius r
static void maxfilt(const float* in,float* out,int h,int w,int r,bool mn){
  vector<float> t((size_t)h*w); float sg=mn?-1.f:1.f;
  for(int y=0;y<h;y++){ const float*p=in+(size_t)y*w; float*o=t.data()+(size_t)y*w; 
    // van Herk
    int L=2*r+1; vector<float> g(w+2*r+L),hh(w+2*r+L); int n=w+2*r; vector<float> e(n,-1e9f); for(int x=0;x<w;x++) e[x+r]=sg*p[x];
    for(int x=0;x<n;x++) g[x]=(x%L==0)?e[x]:max(g[x-1],e[x]);
    for(int x=n-1;x>=0;x--) hh[x]=(x==n-1||(x+1)%L==0)?e[x]:max(hh[x+1],e[x]);
    for(int x=0;x<w;x++) o[x]=max(hh[x],g[x+2*r]); }
  { int L=2*r+1,n=h+2*r; vector<float> e((size_t)n*w,-1e9f),g((size_t)n*w),hh((size_t)n*w); for(int y=0;y<h;y++) memcpy(&e[(size_t)(y+r)*w],&t[(size_t)y*w],sizeof(float)*w);
    for(int y=0;y<n;y++){ float*o=&g[(size_t)y*w]; const float*c=&e[(size_t)y*w]; if(y%L==0) memcpy(o,c,sizeof(float)*w); else {const float*q=&g[(size_t)(y-1)*w]; for(int x=0;x<w;x++) o[x]=max(q[x],c[x]);} }
    for(int y=n-1;y>=0;y--){ float*o=&hh[(size_t)y*w]; const float*c=&e[(size_t)y*w]; if(y==n-1||(y+1)%L==0) memcpy(o,c,sizeof(float)*w); else {const float*q=&hh[(size_t)(y+1)*w]; for(int x=0;x<w;x++) o[x]=max(q[x],c[x]);} }
    for(int y=0;y<h;y++){ const float*a=&hh[(size_t)y*w],*b=&g[(size_t)(y+2*r)*w]; float*o=out+(size_t)y*w; for(int x=0;x<w;x++) o[x]=sg*max(a[x],b[x]); } }
}

// ---------- motion by exhaustive block matching ----------
struct MotPar{ float s1,s2,w1,w2,wg,lam; int l6,l3; };
static MotPar MP={1.5f,4.f,1.f,0.3f,0.1f,0.f,2,2};
extern "C" void set_motion(const float* p){ MP.s1=p[0];MP.s2=p[1];MP.w1=p[2];MP.w2=p[3];MP.wg=p[4];MP.lam=p[5];MP.l6=(int)p[6];MP.l3=(int)p[7]; }
static void smoothB(const float* in,float* out,const vector<float>& k){ int R=k.size()-1; float t[BN];
  for(int y=0;y<B;y++)for(int x=0;x<B;x++){ float s=0; for(int d=-R;d<=R;d++){int q=x+d; if(q>=0&&q<B) s+=k[abs(d)]*in[y*B+q];} t[y*B+x]=s; }
  for(int y=0;y<B;y++){ float*o=out+y*B; for(int x=0;x<B;x++)o[x]=0; for(int d=-R;d<=R;d++){int q=y+d; if(q>=0&&q<B){ float kk=k[abs(d)]; const float*p=t+q*B; for(int x=0;x<B;x++) o[x]+=kk*p[x]; }} } }
static vector<float> gk(float s){ int R=max(1,(int)ceil(2.5*s)); R=min(R,B-1); vector<float> k(R+1); for(int i=0;i<=R;i++)k[i]=exp(-0.5f*i*i/(s*s)); return k; }
static const int NV=3; // motion variants
static inline void sampB(const float* f,float y,float x,float& o){ float gy=(y+0.5f)/16-0.5f,gx=(x+0.5f)/16-0.5f; gy=max(0.f,min(gy,B-1.f)); gx=max(0.f,min(gx,B-1.f)); int iy=min((int)gy,B-2),ix=min((int)gx,B-2); float fy=gy-iy,fx=gx-ix; const float*p=f+iy*B+ix; o=(p[0]*(1-fx)+p[1]*fx)*(1-fy)+(p[B]*(1-fx)+p[B+1]*fx)*fy; }
// ---------- generalised block matching (any set of frame pairs with lag 3, 6 or 12) and fine re-matching ----------
extern "C" void motion_pairs(const uint8_t* fr,int np,const int* pa,const int* pb,const float* pw,const float* sm,float* uv,float* qual){
  const int R=18,S=2*R+1,NC=S*S; const float s1=sm[0],s2=sm[1],w2=sm[2],wg=sm[3]; vector<vector<float>> lev; vector<int> key; auto get=[&](int j,int ds)->const float*{ int k=j*16+ds; for(size_t i=0;i<key.size();i++) if(key[i]==k) return lev[i].data(); int n=W/ds; vector<float> o((size_t)n*n,0.f); const uint8_t*f=fr+(size_t)j*N; for(int y=0;y<H;y++){ float*t=&o[(size_t)(y/ds)*n]; const uint8_t*p=f+(size_t)y*W; for(int x=0;x<W;x++) t[x/ds]+=p[x]; } float s=1.f/(ds*ds); for(auto&v:o)v*=s; key.push_back(k); lev.push_back(o); return lev.back().data(); };
  lev.reserve(64); for(int i=0;i<np;i++){ int ds=(pa[i]-pb[i])/3*2; get(pa[i],ds);get(pb[i],ds); }
  vector<float> cost((size_t)NC*BN),k1=gk(s1),k2=gk(s2),ks=gk(1.f); float num[BN],den[BN],a[BN],b[BN],c[BN],e[BN];
  for(int iy=0;iy<S;iy++)for(int ix=0;ix<S;ix++){ int dy=iy-R,dx=ix-R; memset(num,0,sizeof num);memset(den,0,sizeof den);
    for(int l=0;l<np;l++){ int ds=(pa[l]-pb[l])/3*2,n=W/ds,bs=16/ds; const float*p=get(pa[l],ds),*q=get(pb[l],ds); float ww=pw[l]*ds*ds/16.f; for(int y=max(0,dy);y<min(n,n+dy);y++){ int by=y/bs; const float*pp=p+(size_t)y*n,*qq=q+(size_t)(y-dy)*n-dx; for(int bx=0;bx<B;bx++){ int x0=max(bs*bx,max(0,dx)),x1=min(bs*bx+bs,min(n,n+dx)); float s=0; for(int x=x0;x<x1;x++){float t=pp[x]-qq[x]; s+=t*t;} if(x1>x0){num[by*B+bx]+=ww*s;den[by*B+bx]+=ww*(x1-x0);} } } }
    smoothB(num,a,k1);smoothB(den,b,k1);smoothB(num,c,k2);smoothB(den,e,k2); double gn=0,gd=1e-6; for(int i=0;i<BN;i++){gn+=num[i];gd+=den[i];} float g=gn/gd; float*o=&cost[(size_t)(iy*S+ix)*BN]; for(int i=0;i<BN;i++){ float c2=(e[i]>1e-3f)?c[i]/e[i]:g; float c1=(b[i]>4.f)?a[i]/b[i]:c2; o[i]=c1+w2*c2+wg*g; } }
  float u[BN],v[BN]; for(int i=0;i<BN;i++){ int bi=0; float bv=1e30f,me=0; for(int c0=0;c0<NC;c0++){ float t=cost[(size_t)c0*BN+i]; me+=t; if(t<bv){bv=t;bi=c0;} } int iy=bi/S,ix=bi%S; float fx=ix-R,fy=iy-R; auto C=[&](int yy,int xx){return cost[(size_t)(yy*S+xx)*BN+i];};
    if(ix>0&&ix<S-1){ float l=C(iy,ix-1),r=C(iy,ix+1),d=l-2*bv+r; if(d>1e-9f) fx+=max(-0.5f,min(0.5f,0.5f*(l-r)/d)); } if(iy>0&&iy<S-1){ float l=C(iy-1,ix),r=C(iy+1,ix),d=l-2*bv+r; if(d>1e-9f) fy+=max(-0.5f,min(0.5f,0.5f*(l-r)/d)); }
    qual[i]=me>1e-6f?bv/(me/NC):1.f; u[i]=fx*(4.f/6.f); v[i]=fy*(4.f/6.f); }
  float one[BN],nn[BN]; for(int i=0;i<BN;i++)one[i]=1; smoothB(one,nn,ks); smoothB(u,uv,ks); smoothB(v,uv+BN,ks); for(int i=0;i<BN;i++){uv[i]/=nn[i];uv[BN+i]/=nn[i];} }
static inline float bilf(const float* f,float y,float x){ y=max(0.f,min(y,H-1.f)); x=max(0.f,min(x,W-1.f)); int iy=min((int)y,H-2),ix=min((int)x,W-2); float a=y-iy,b=x-ix; const float*p=f+iy*W+ix; return (p[0]*(1-b)+p[1]*b)*(1-a)+(p[W]*(1-b)+p[W+1]*b)*a; }
// re-match around an initial field using lags 1..3 on the full grid; discrete search over small velocity offsets
extern "C" void motion_refine(const uint8_t* fr,const float* uv0,const float* lw,int R,float step,const float* sm,float* uv){
  const int S=2*R+1,NC=S*S; const float s1=sm[0],s2=sm[1],w2=sm[2],prior=sm[3]; vector<vector<float>> f(7); for(int k=0;k<7;k++){ if(k>0&&lw[k-1]<=0) continue; f[k].resize(N); for(int i=0;i<N;i++) f[k][i]=fr[(size_t)(12-k)*N+i]; gblur(f[k].data(),f[k].data(),H,W,1,1); }
  const int n=W/2; vector<float> U(n*n),V(n*n); for(int y=0;y<n;y++)for(int x=0;x<n;x++){ sampB(uv0,2*y,2*x,U[y*n+x]); sampB(uv0+BN,2*y,2*x,V[y*n+x]); }
  vector<float> cost((size_t)NC*BN),k1=gk(s1),k2=gk(s2),ks=gk(sm[4]); float num[BN],den[BN],a[BN],b[BN],c[BN],e[BN];
  for(int iy=0;iy<S;iy++)for(int ix=0;ix<S;ix++){ float dv=(iy-R)*step,du=(ix-R)*step; memset(num,0,sizeof num);memset(den,0,sizeof den);
    for(int y=0;y<n;y++)for(int x=0;x<n;x++){ int p=y*n+x; float s=0,wt=0; float f0=f[0][(size_t)(2*y)*W+2*x]; for(int k=1;k<=6;k++) if(lw[k-1]>0){ float yy=2*y-k*(V[p]+dv),xx=2*x-k*(U[p]+du); if(yy<0||xx<0||yy>H-1||xx>W-1) continue; float t=f0-bilf(f[k].data(),yy,xx); s+=lw[k-1]*t*t; wt+=lw[k-1]; } int bi=(y/8)*B+x/8; num[bi]+=s; den[bi]+=wt; }
    smoothB(num,a,k1);smoothB(den,b,k1);smoothB(num,c,k2);smoothB(den,e,k2); float*o=&cost[(size_t)(iy*S+ix)*BN]; for(int i=0;i<BN;i++){ float c2=e[i]>1e-3f?c[i]/e[i]:0.f; o[i]=(b[i]>8.f?a[i]/b[i]:c2)+w2*c2+prior*(du*du+dv*dv); } }
  float u[BN],v[BN]; for(int i=0;i<BN;i++){ int bi=(S*S)/2; float bv=cost[(size_t)bi*BN+i]; for(int c0=0;c0<NC;c0++){ float t=cost[(size_t)c0*BN+i]; if(t<bv){bv=t;bi=c0;} } int iy=bi/S,ix=bi%S; float fx=ix-R,fy=iy-R; auto C=[&](int yy,int xx){return cost[(size_t)(yy*S+xx)*BN+i];};
    if(ix>0&&ix<S-1){ float l=C(iy,ix-1),r=C(iy,ix+1),d=l-2*bv+r; if(d>1e-9f) fx+=max(-0.5f,min(0.5f,0.5f*(l-r)/d)); } if(iy>0&&iy<S-1){ float l=C(iy-1,ix),r=C(iy+1,ix),d=l-2*bv+r; if(d>1e-9f) fy+=max(-0.5f,min(0.5f,0.5f*(l-r)/d)); } u[i]=fx*step; v[i]=fy*step; }
  float one[BN],nn[BN],su[BN],sv[BN]; for(int i=0;i<BN;i++)one[i]=1; smoothB(one,nn,ks); smoothB(u,su,ks); smoothB(v,sv,ks); for(int i=0;i<BN;i++){uv[i]=uv0[i]+su[i]/nn[i];uv[BN+i]=uv0[BN+i]+sv[i]/nn[i];} }

// ---------- dense variant on an 8 px grid ----------
static const int C8=48, CN=C8*C8;
static inline float sampC(const float* f,float y,float x){ float gy=(y+0.5f)/8-0.5f,gx=(x+0.5f)/8-0.5f; gy=max(0.f,min(gy,C8-1.f)); gx=max(0.f,min(gx,C8-1.f)); int iy=min((int)gy,C8-2),ix=min((int)gx,C8-2); float fy=gy-iy,fx=gx-ix; const float*p=f+iy*C8+ix; return (p[0]*(1-fx)+p[1]*fx)*(1-fy)+(p[C8]*(1-fx)+p[C8+1]*fx)*fy; }
extern "C" void up_uv(const float* uv,float* o){ for(int c=0;c<2;c++) for(int y=0;y<C8;y++)for(int x=0;x<C8;x++) sampB(uv+c*BN,8*y+3.5f,8*x+3.5f,o[c*CN+y*C8+x]); }
static void smoothC(const float* in,float* out,const vector<float>& k){ int R=k.size()-1; static thread_local vector<float> t; t.resize(CN);
  for(int y=0;y<C8;y++)for(int x=0;x<C8;x++){ float s=0; int a=max(-R,-x),b=min(R,C8-1-x); for(int d=a;d<=b;d++) s+=k[abs(d)]*in[y*C8+x+d]; t[y*C8+x]=s; }
  for(int y=0;y<C8;y++){ float*o=out+y*C8; for(int x=0;x<C8;x++)o[x]=0; for(int d=-R;d<=R;d++){int q=y+d; if(q>=0&&q<C8){ float kk=k[abs(d)]; const float*p=&t[q*C8]; for(int x=0;x<C8;x++) o[x]+=kk*p[x]; }} } }
// sm: sigma1, sigma2 (in 8 px cells), weight of sigma2 cost, prior weight, output smoothing sigma
extern "C" void motion_dense(const uint8_t* fr,const float* uv0,const float* lw,int R,float step,const float* sm,float* uv){
  const int S=2*R+1,NC=S*S; const float w2=sm[2],prior=sm[3]; vector<vector<float>> f(7); for(int k=0;k<7;k++){ if(k>0&&lw[k-1]<=0) continue; f[k].resize(N); for(int i=0;i<N;i++) f[k][i]=fr[(size_t)(12-k)*N+i]; gblur(f[k].data(),f[k].data(),H,W,1,1); }
  const int n=W/2; vector<float> U(n*n),V(n*n); for(int y=0;y<n;y++)for(int x=0;x<n;x++){ U[y*n+x]=sampC(uv0,2*y,2*x); V[y*n+x]=sampC(uv0+CN,2*y,2*x); }
  vector<float> cost((size_t)NC*CN),k1=gk(sm[0]),k2=gk(sm[1]),ks=gk(sm[4]),num(CN),den(CN),a(CN),b(CN),c(CN),e(CN);
  for(int iy=0;iy<S;iy++)for(int ix=0;ix<S;ix++){ float dv=(iy-R)*step,du=(ix-R)*step; std::fill(num.begin(),num.end(),0.f); std::fill(den.begin(),den.end(),0.f);
    for(int y=0;y<n;y++)for(int x=0;x<n;x++){ int p=y*n+x; float s=0,wt=0; float f0=f[0][(size_t)(2*y)*W+2*x]; for(int k=1;k<=6;k++) if(lw[k-1]>0){ float yy=2*y-k*(V[p]+dv),xx=2*x-k*(U[p]+du); if(yy<0||xx<0||yy>H-1||xx>W-1) continue; float t=f0-bilf(f[k].data(),yy,xx); s+=lw[k-1]*t*t; wt+=lw[k-1]; } int bi=(y/4)*C8+x/4; num[bi]+=s; den[bi]+=wt; }
    smoothC(num.data(),a.data(),k1);smoothC(den.data(),b.data(),k1);smoothC(num.data(),c.data(),k2);smoothC(den.data(),e.data(),k2); float*o=&cost[(size_t)(iy*S+ix)*CN]; for(int i=0;i<CN;i++){ float c2=e[i]>1e-3f?c[i]/e[i]:0.f; o[i]=(b[i]>4.f?a[i]/b[i]:c2)+w2*c2+prior*(du*du+dv*dv); } }
  vector<float> u(CN),v(CN); for(int i=0;i<CN;i++){ int bi=(S*S)/2; float bv=cost[(size_t)bi*CN+i]; for(int c0=0;c0<NC;c0++){ float t=cost[(size_t)c0*CN+i]; if(t<bv){bv=t;bi=c0;} } int iy=bi/S,ix=bi%S; float fx=ix-R,fy=iy-R; auto C=[&](int yy,int xx){return cost[(size_t)(yy*S+xx)*CN+i];};
    if(ix>0&&ix<S-1){ float l=C(iy,ix-1),r=C(iy,ix+1),d=l-2*bv+r; if(d>1e-9f) fx+=max(-0.5f,min(0.5f,0.5f*(l-r)/d)); } if(iy>0&&iy<S-1){ float l=C(iy-1,ix),r=C(iy+1,ix),d=l-2*bv+r; if(d>1e-9f) fy+=max(-0.5f,min(0.5f,0.5f*(l-r)/d)); } u[i]=fx*step; v[i]=fy*step; }
  std::fill(num.begin(),num.end(),1.f); smoothC(num.data(),den.data(),ks); smoothC(u.data(),a.data(),ks); smoothC(v.data(),b.data(),ks); for(int i=0;i<CN;i++){uv[i]=uv0[i]+a[i]/den[i];uv[CN+i]=uv0[CN+i]+b[i]/den[i];} }
extern "C" void trajC(const float* uv,float* dep){
  vector<float> px(ND*ND),py(ND*ND); for(int i=0;i<ND;i++)for(int j=0;j<ND;j++){px[i*ND+j]=4*j;py[i*ND+j]=4*i;}
  for(int k=0;k<12;k++){ for(int i=0;i<ND*ND;i++){ float a=sampC(uv,py[i],px[i]),b=sampC(uv+CN,py[i],px[i]); float y=py[i]-0.5f*b,x=px[i]-0.5f*a; float a2=sampC(uv,y,x),b2=sampC(uv+CN,y,x); px[i]-=a2; py[i]-=b2; }
    memcpy(dep+(size_t)k*2*ND*ND,px.data(),sizeof(float)*ND*ND); memcpy(dep+(size_t)(k*2+1)*ND*ND,py.data(),sizeof(float)*ND*ND); } }
// Final motion set: 0 = robust medium-lag match, 1 = short-lag refined, 2 = long-lag refined
extern "C" void motion_set(const uint8_t* fr,float* uvs,float* qual){
  const float SM[4]={1.5f,4.f,0.3f,0.1f},b0[5]={0.7f,3.f,0.3f,0.f,0.7f},b1[5]={0.5f,2.5f,0.6f,0.f,0.5f},b2[5]={0.5f,2.5f,0.4f,0.f,0.5f}; const float o4[4]={1,1,1,1}; float s1[2*BN],t[2*BN],q2[BN];
  { int pa[1]={12},pb[1]={9}; motion_pairs(fr,1,pa,pb,o4,SM,s1,q2); } { int pa[4]={12,11,12,11},pb[4]={6,5,9,8}; motion_pairs(fr,4,pa,pb,o4,SM,uvs,qual); }
  const float wS[6]={1,1,1,0,0,0},wL[6]={1,0,1,0,0,1};
  motion_refine(fr,s1,wS,3,0.33f,b1,uvs+2*BN); motion_refine(fr,s1,wL,3,0.33f,b0,t); motion_refine(fr,t,wL,2,0.2f,b2,uvs+4*BN); }
// backward trajectories: dep[k][2][97][97] departure positions (x,y) after k+1 steps
extern "C" void trajectories(const float* uv,float* dep){
  vector<float> px(ND*ND),py(ND*ND); for(int i=0;i<ND;i++)for(int j=0;j<ND;j++){px[i*ND+j]=4*j;py[i*ND+j]=4*i;}
  for(int k=0;k<12;k++){ for(int i=0;i<ND*ND;i++){ float a,b; sampB(uv,py[i],px[i],a); sampB(uv+BN,py[i],px[i],b); float a2,b2; sampB(uv,py[i]-0.5f*b,px[i]-0.5f*a,a2); sampB(uv+BN,py[i]-0.5f*b,px[i]-0.5f*a,b2); px[i]-=a2; py[i]-=b2; }
    memcpy(dep+(size_t)k*2*ND*ND,px.data(),sizeof(float)*ND*ND); memcpy(dep+(size_t)(k*2+1)*ND*ND,py.data(),sizeof(float)*ND*ND); }
}
// full-res departure points for step k (0-based)
static void fulldep(const float* dep,int k,float* fx,float* fy){ const float*a=dep+(size_t)k*2*ND*ND,*b=a+ND*ND;
  for(int y=0;y<H;y++){ int i=y>>2; float f=(y&3)*0.25f; for(int x=0;x<W;x++){ int j=x>>2; float g=(x&3)*0.25f; int p=i*ND+j; fx[y*W+x]=(a[p]*(1-g)+a[p+1]*g)*(1-f)+(a[p+ND]*(1-g)+a[p+ND+1]*g)*f; fy[y*W+x]=(b[p]*(1-g)+b[p+1]*g)*(1-f)+(b[p+ND]*(1-g)+b[p+ND+1]*g)*f; } } }
static inline float bil(const uint8_t* f,float y,float x){ y=max(0.f,min(y,H-1.f)); x=max(0.f,min(x,W-1.f)); int iy=min((int)y,H-2),ix=min((int)x,W-2); float a=y-iy,b=x-ix; const uint8_t*p=f+iy*W+ix; return (p[0]*(1-b)+p[1]*b)*(1-a)+(p[W]*(1-b)+p[W+1]*b)*a; }
extern "C" void advect(const uint8_t* f,const float* dep,int k,float* out){ vector<float> fx(N),fy(N); fulldep(dep,k,fx.data(),fy.data()); for(int i=0;i<N;i++) out[i]=bil(f,fy[i],fx[i]); }

// ---------- feature maps ----------
static vector<std::string> NAMES; static bool NAMED=false;
static const int THR[6]={16,74,133,160,181,219};
struct FB{ vector<uint8_t>& m; int n; vector<std::string> nm;
  void push(const float* a,int kind,const std::string& name){ if((size_t)(n+1)*N>m.size()) m.resize((size_t)(n+16)*N); uint8_t*o=m.data()+(size_t)n*N;
    switch(kind){ case 0: for(int i=0;i<N;i++) o[i]=(uint8_t)max(0.f,min(255.f,a[i]+0.5f)); break;
      case 1: for(int i=0;i<N;i++) o[i]=(uint8_t)max(0.f,min(255.f,sqrtf(max(0.f,a[i])*255.f)+0.5f)); break;
      case 2: for(int i=0;i<N;i++){ float d=a[i]; float s=11.2f*sqrtf(fabsf(d)); o[i]=(uint8_t)max(0.f,min(255.f,(d<0?128.f-s:128.f+s)+0.5f)); } break;
      case 3: for(int i=0;i<N;i++) o[i]=(uint8_t)max(0.f,min(255.f,255.f*sqrtf(max(0.f,a[i]))+0.5f)); break;
      case 4: for(int i=0;i<N;i++){ float d=a[i]; float s=127.f*sqrtf(fabsf(d)); o[i]=(uint8_t)max(0.f,min(255.f,(d<0?128.f-s:128.f+s)+0.5f)); } break; }
    n++; nm.push_back(name); } };
// scale codes: 0:r1 1:r2 2:r4 full res ; 3:r2 4:r4 5:r8 on 4x grid
static void scaleblur(const float* in,float* out,int sc){ static const int rr[6]={1,2,4,2,4,8}; if(sc<3) gblur(in,out,H,W,rr[sc]); else { vector<float> a(QN); down4(in,a.data()); gblur(a.data(),a.data(),Q,Q,rr[sc]); up4(a.data(),out); } }
// connected echo objects above a threshold: per-object statistics spread to the nearest pixels
struct ObjMaps{ vector<float> m[7]; };
static void objects(const float* f0,const float* a3,const float* a6,const float* uv,int thr,ObjMaps& O){
  static thread_local vector<int> lab,par; static thread_local vector<float> dist; lab.assign(N,-1); par.clear(); auto find=[&](int x){ while(par[x]!=x){par[x]=par[par[x]];x=par[x];} return x; };
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){ int p=y*W+x; if(f0[p]<thr) continue; int l=-1; auto link=[&](int q){ int r=find(lab[q]); if(l<0) l=r; else if(r!=l){ if(r<l) std::swap(r,l); par[r]=l; } }; if(x&&lab[p-1]>=0) link(p-1); if(y){ if(lab[p-W]>=0) link(p-W); if(x&&lab[p-W-1]>=0) link(p-W-1); if(x<W-1&&lab[p-W+1]>=0) link(p-W+1); } if(l<0){ l=par.size(); par.push_back(l); } lab[p]=l; }
  int nl=par.size(); struct St{ double n,s,mx,cx,cy,p6,d3; }; vector<St> st(nl,St{0,0,0,0,0,0,0}); for(int p=0;p<N;p++) if(lab[p]>=0){ int l=find(lab[p]); lab[p]=l; St&t=st[l]; t.n++; t.s+=f0[p]; t.mx=max(t.mx,(double)f0[p]); t.cx+=p%W; t.cy+=p/W; t.p6+=a6[p]>=thr; t.d3+=f0[p]-a3[p]; }
  dist.assign(N,1e9f); for(int p=0;p<N;p++) if(lab[p]>=0){ if(st[lab[p]].n<4) lab[p]=-1; else dist[p]=0; } const float D=1.41421356f,CAP=60.f;
  auto rel=[&](int p,int q,float c){ if(dist[q]+c<dist[p]&&dist[q]+c<CAP){ dist[p]=dist[q]+c; lab[p]=lab[q]; } };
  for(int y=0;y<H;y++)for(int x=0;x<W;x++){ int p=y*W+x; if(dist[p]==0) continue; if(x) rel(p,p-1,1); if(y){ rel(p,p-W,1); if(x) rel(p,p-W-1,D); if(x<W-1) rel(p,p-W+1,D);} }
  for(int y=H-1;y>=0;y--)for(int x=W-1;x>=0;x--){ int p=y*W+x; if(dist[p]==0) continue; if(x<W-1) rel(p,p+1,1); if(y<H-1){ rel(p,p+W,1); if(x) rel(p,p+W-1,D); if(x<W-1) rel(p,p+W+1,D);} }
  for(int i=0;i<7;i++) O.m[i].resize(N); for(int p=0;p<N;p++){ int l=lab[p]; if(l<0){ O.m[0][p]=0;O.m[1][p]=0;O.m[2][p]=0;O.m[3][p]=128;O.m[4][p]=128;O.m[5][p]=0;O.m[6][p]=128; continue; } const St&t=st[l]; float x=p%W,y=p/W,u,v; sampB(uv,y,x,u); sampB(uv+BN,y,x,v); float sp=sqrtf(u*u+v*v); float ux=sp>0.3f?u/sp:1,uy=sp>0.3f?v/sp:0; float dx=x-t.cx/t.n,dy=y-t.cy/t.n;
    O.m[0][p]=16*log2(t.n+1); O.m[1][p]=t.mx; O.m[2][p]=t.s/t.n; O.m[3][p]=128+max(-120.f,min(120.f,dx*ux+dy*uy)); O.m[4][p]=128+max(-120.f,min(120.f,-dx*uy+dy*ux)); O.m[5][p]=250*t.p6/t.n; O.m[6][p]=128+max(-120.0,min(120.0,2*t.d3/t.n)); } }
static const int LC=6, LG[4]={5,7,7,5}, LS[4]={1,4,10,24}, SF[4]={1,2,2,4}; static const int LEX=9; // linear stencil: levels x channels
static const int LD=LC*(25+49+49+25)+LEX;
struct WinFeat{ vector<uint8_t> maps; int nm; vector<uint8_t> glob; vector<float> dep[NV]; float uv[NV*2*BN]; float q[BN]; vector<uint16_t> lv[4]; bool haslin; };
static void build(const uint8_t* fr,WinFeat& F,bool wantlin=true,const float* uvpre=nullptr){
  if(uvpre){ memcpy(F.uv,uvpre,sizeof F.uv); memcpy(F.q,uvpre+NV*2*BN,sizeof F.q); } else motion_set(fr,F.uv,F.q); for(int v=0;v<NV;v++){ F.dep[v].resize((size_t)24*ND*ND); trajectories(F.uv+(size_t)v*2*BN,F.dep[v].data()); }
  vector<uint8_t> tmp; tmp.resize((size_t)100*N); FB fb{tmp,0,{}};
  vector<float> f0(N),a(N),b(N),c(N); const uint8_t* f12=fr+(size_t)12*N; for(int i=0;i<N;i++) f0[i]=f12[i];
  vector<vector<float>> A(13); A[0]=f0; for(int k=1;k<=12;k++){ A[k].resize(N); advect(fr+(size_t)(12-k)*N,F.dep[k<=3?1:0].data(),k-1,A[k].data()); }
  auto S=[&](int s){return std::to_string(s);};
  fb.push(f0.data(),0,"raw");
  for(int s=0;s<6;s++){ scaleblur(f0.data(),a.data(),s); fb.push(a.data(),s<3?0:1,"g"+S(s)); }
  for(int r: {3,8,20}){ if(r<20){ maxfilt(f0.data(),a.data(),H,W,r,false);} else { vector<float> d(QN),e(QN); // max on 4x grid of block max
      for(int y=0;y<Q;y++)for(int x=0;x<Q;x++){float m=0; for(int j=0;j<4;j++)for(int i=0;i<4;i++) m=max(m,f0[(4*y+j)*W+4*x+i]); d[y*Q+x]=m;} maxfilt(d.data(),e.data(),Q,Q,5,false); up4(e.data(),a.data()); }
    fb.push(a.data(),0,"max"+S(r)); }
  maxfilt(f0.data(),a.data(),H,W,3,true); fb.push(a.data(),0,"min3");
  for(int t=0;t<6;t++){ for(int i=0;i<N;i++) b[i]=f0[i]>=THR[t]; for(int s=1;s<6;s++){ if(t==0&&s<3) continue; if(s==5&&t<2) continue; scaleblur(b.data(),a.data(),s); fb.push(a.data(),3,"fr"+S(THR[t])+"_"+S(s)); } }
  // tendencies in the moving frame
  for(int k: {1,2,3,6,12}){ for(int i=0;i<N;i++) b[i]=f0[i]-A[k][i]; int s0=(k==1)?1:2; for(int s=s0;s<5;s++){ if(k<=2&&s>3) continue; scaleblur(b.data(),a.data(),s); fb.push(a.data(),2,"d"+S(k)+"_"+S(s)); } }
  for(int t: {74,133,181}){ for(int i=0;i<N;i++) b[i]=(float)(f0[i]>=t)-(float)(A[6][i]>=t); for(int s=2;s<5;s++){ scaleblur(b.data(),a.data(),s); fb.push(a.data(),4,"df"+S(t)+"_"+S(s)); } }
  for(int i=0;i<N;i++) b[i]=0.25f*(A[0][i]+A[1][i]+A[2][i]+A[3][i]); scaleblur(b.data(),a.data(),0); fb.push(a.data(),0,"lm4_0");
  for(int i=0;i<N;i++) b[i]=(A[0][i]+A[1][i]+A[2][i]+A[3][i]+A[4][i]+A[5][i]+A[6][i])/7; scaleblur(b.data(),a.data(),0); fb.push(a.data(),0,"lm7_0"); 
  for(int i=0;i<N;i++) b[i]=max(max(A[0][i],A[1][i]),max(A[2][i],A[3][i])); scaleblur(b.data(),a.data(),0); fb.push(a.data(),0,"lx4_0");
  // temporal variability in moving frame
  for(int i=0;i<N;i++){ float m=0,s=0; for(int k=0;k<7;k++){m+=A[k][i];s+=A[k][i]*A[k][i];} m/=7; b[i]=sqrtf(max(0.f,s/7-m*m)); } scaleblur(b.data(),a.data(),1); fb.push(a.data(),1,"sd7_1"); scaleblur(b.data(),a.data(),3); fb.push(a.data(),1,"sd7_3");
  // spatial roughness
  { vector<float> g(N); scaleblur(f0.data(),g.data(),1); for(int i=0;i<N;i++) b[i]=fabsf(f0[i]-g[i]); scaleblur(b.data(),a.data(),2); fb.push(a.data(),1,"rough2"); scaleblur(b.data(),a.data(),4); fb.push(a.data(),1,"rough4"); }
  // signed distance, cell-maximum tendency, stationary history
  { vector<uint8_t> m(N); for(int t=0;t<6;t++){ for(int i=0;i<N;i++) m[i]=f0[i]>=THR[t]; chamfer(m.data(),a.data(),120.f); for(int i=0;i<N;i++) m[i]=!m[i]; chamfer(m.data(),b.data(),120.f); for(int i=0;i<N;i++) c[i]=128+a[i]-b[i]; fb.push(c.data(),0,"sd"+S(THR[t])); } }
  { vector<float> m0(N); maxfilt(f0.data(),m0.data(),H,W,8,false); for(int k: {3,6,12}){ maxfilt(A[k].data(),a.data(),H,W,8,false); for(int i=0;i<N;i++) b[i]=m0[i]-a[i]; fb.push(b.data(),2,"dmx"+S(k)); } }
  { for(int i=0;i<N;i++){a[i]=0;b[i]=0;} for(int j=0;j<13;j++){ const uint8_t*f=fr+(size_t)j*N; for(int i=0;i<N;i++){ a[i]=max(a[i],(float)f[i]); b[i]+=f[i]; } } for(int i=0;i<N;i++) b[i]/=13; fb.push(a.data(),0,"hmax"); fb.push(b.data(),1,"hmean"); }
  // least-squares tendencies over 7 and 13 aligned frames
  for(int K: {7,13}){ float kb=(K-1)*0.5f,ss=0; for(int k2=0;k2<K;k2++) ss+=(k2-kb)*(k2-kb); float c7[13]; for(int k2=0;k2<K;k2++) c7[k2]=(kb-k2)/ss*(K-1);
    for(int i=0;i<N;i++) b[i]=0; for(int k2=0;k2<K;k2++){ const float*q=A[k2].data(); for(int i=0;i<N;i++) b[i]+=c7[k2]*q[i]; } for(int s: {2,3,4}){ scaleblur(b.data(),a.data(),s); fb.push(a.data(),2,"ls"+S(K)+"_"+S(s)); }
    for(int t: {74,133,181}){ for(int i=0;i<N;i++) b[i]=0; for(int k2=0;k2<K;k2++){ const float*q=A[k2].data(); for(int i=0;i<N;i++) b[i]+=q[i]>=t?c7[k2]:0.f; } for(int s: {3,4}){ scaleblur(b.data(),a.data(),s); fb.push(a.data(),4,"lf"+S(K)+"_"+S(t)+"_"+S(s)); } } }
  // object attributes
  { ObjMaps O; static const char* on[7]={"area","omax","omean","oal","oac","oold","ogrow"}; for(int t: {74,133,181}){ objects(f0.data(),A[3].data(),A[6].data(),F.uv,t,O); for(int j=0;j<7;j++) fb.push(O.m[j].data(),0,std::string(on[j])+S(t)); } }
  F.haslin=wantlin; if(wantlin){ auto h=[&](const vector<float>&x){ for(int i=0;i<N;i++) c[i]=max(0.f,x[i]-110.f)*1.75f; };
    static const int lk[4][LC]={{0,1,2,3,-1,-3},{0,1,3,6,-1,-4},{0,3,6,12,-1,-7},{0,3,6,12,-1,-7}}; static const int sc[4]={-1,1,2,4};
    static thread_local vector<float> tm; tm.resize(N); for(int l=0;l<4;l++){ const int f=SF[l],n=W/f; F.lv[l].assign((size_t)n*n*8,0); uint16_t*O=F.lv[l].data(); for(int k=0;k<LC;k++){ int q=lk[l][k]; const float*src; if(q>=0) src=A[q].data(); else { h(A[-q-1]); src=c.data(); } if(sc[l]>=0){ scaleblur(src,tm.data(),sc[l]); src=tm.data(); }
        if(f==1) for(int i=0;i<N;i++) O[(size_t)i*8+k]=(uint16_t)(src[i]*64.f+0.5f); else { const float w=64.f/(f*f); for(int y=0;y<n;y++)for(int x=0;x<n;x++){ float t=0; for(int j=0;j<f;j++){ const float*p=src+(size_t)(y*f+j)*W+x*f; for(int i=0;i<f;i++) t+=p[i]; } O[((size_t)y*n+x)*8+k]=(uint16_t)(t*w+0.5f); } } } } }
  F.nm=fb.n; int nm=fb.n; F.maps.resize((size_t)nm*N);
  // interleave
  const int BL=256; for(int p0=0;p0<N;p0+=BL){ int p1=min(N,p0+BL); for(int m=0;m<nm;m++){ const uint8_t*s=tmp.data()+(size_t)m*N; for(int p=p0;p<p1;p++) F.maps[(size_t)p*nm+m]=s[p]; } }
  F.glob.clear(); vector<std::string> gn;
  { double m0=0,m6=0,mv=0; double c0[6]={0},c6[6]={0}; const uint8_t*f6=fr+(size_t)6*N; for(int i=0;i<N;i++){ m0+=f12[i];m6+=f6[i]; for(int t=0;t<6;t++){c0[t]+=f12[i]>=THR[t];c6[t]+=f6[i]>=THR[t];} mv=max(mv,(double)f12[i]); }
    auto q=[&](double v){ return (uint8_t)max(0.0,min(255.0,v+0.5)); };
    F.glob.push_back(q(m0/N)); gn.push_back("Gmean"); F.glob.push_back(q(128+4*(m0-m6)/N)); gn.push_back("Gdmean");
    for(int t: {1,2,4,5}){ F.glob.push_back(q(255*sqrt(c0[t]/N))); gn.push_back("Gfr"+S(THR[t])); }
    for(int t: {1,2,4}){ F.glob.push_back(q(128+40*log2((c0[t]+50)/(c6[t]+50)))); gn.push_back("Gtr"+S(THR[t])); } }
  #pragma omp critical
  { if(!NAMED){ NAMES=fb.nm; for(auto&s: {"E_raw","E_g1","E_g3","al1+8","al1-8","ac1+8","ac1-8","al2+20","al2-20","ac2+20","ac2-20","al3+40","al3-40","ac3+40","ac3-40","u","v","spd","div","qual","border","s_raw","s_g0","s_g2","s_g3","s_160_2","f_raw","f_g0","f_g2","f_g3","f_160_2"}) NAMES.push_back(s); for(auto&s:gn) NAMES.push_back(s); NAMED=true; } }
}
static const int NEXTRA=21+10;
struct LeadPos{ vector<float> fx[NV],fy[NV]; const float* uv; void set(const WinFeat& F,int L){ int o[3]={L<3?1:0,L<3?0:1,2}; uv=F.uv+(size_t)o[0]*2*BN; for(int v=0;v<NV;v++){ fx[v].resize(N); fy[v].resize(N); fulldep(F.dep[o[v]].data(),L,fx[v].data(),fy[v].data()); } } };
struct LinModel{ int nout; vector<float> W; }; // W: [12][LD][8]
static inline int ri(float v,int n){ int i=(int)floorf(v+0.5f); return max(0,min(n-1,i)); }
// linear stencil around a departure point written to z[LD] (z needs 8 spare entries)
static inline void stencil(const WinFeat& F,const LeadPos& P,int p,float* z,int vv=0){ const float y=P.fy[vv][p],x=P.fx[vv][p]; const float sc=1.f/(64.f*128.f); float*o=z;
#ifdef __AVX2__
  const __m256 vs=_mm256_set1_ps(sc);
#endif
  for(int l=0;l<4;l++){ const int r=LG[l]/2,f=SF[l],s=LS[l]/f,n=W/f; const int iy0=max(0,min(n-1,(int)floorf((y+0.5f)/f))),ix0=max(0,min(n-1,(int)floorf((x+0.5f)/f))); int xs[7]; for(int b=-r;b<=r;b++) xs[b+r]=max(0,min(n-1,ix0+b*s)); const uint16_t*M=F.lv[l].data();
    for(int a=-r;a<=r;a++){ const uint16_t* row=M+(size_t)max(0,min(n-1,iy0+a*s))*n*8; for(int b=0;b<LG[l];b++,o+=LC){ const uint16_t*q=row+(size_t)xs[b]*8;
#ifdef __AVX2__
        _mm256_storeu_ps(o,_mm256_mul_ps(_mm256_cvtepi32_ps(_mm256_cvtepu16_epi32(_mm_loadu_si128((const __m128i*)q))),vs));
#else
        for(int c=0;c<LC;c++) o[c]=q[c]*sc;
#endif
      } } }
  float u,v; sampB(P.uv,y,x,u); sampB(P.uv+BN,y,x,v); float bd=min(min(y,H-1-y),min(x,W-1-x)); const int py=p/W,pxx=p%W; auto E=[&](int l){ return F.lv[l][((size_t)(py/SF[l])*(W/SF[l])+pxx/SF[l])*8]*sc; };
  o[0]=1.f;o[1]=u*0.2f;o[2]=v*0.2f;o[3]=max(0.f,-bd)*0.05f;o[4]=bd<0?1.f:0.f;o[5]=E(0);o[6]=E(1);o[7]=E(2);o[8]=E(3); }
static void gather(const WinFeat& F,const LeadPos& P,int L,const LinModel* lm,const int* px,int n,uint8_t* X,int nf){
  const int nm=F.nm; const uint8_t* M=F.maps.data(); const int ng=F.glob.size();
  auto at=[&](float y,float x)->const uint8_t*{ return M+(size_t)(ri(y,H)*W+ri(x,W))*nm; };
  auto q=[&](float v){ return (uint8_t)max(0.f,min(255.f,v+0.5f)); };
  for(int i=0;i<n;i++){ int p=px[i]; float y=P.fy[0][p],x=P.fx[0][p]; uint8_t*o=X+(size_t)i*nf; memcpy(o,at(y,x),nm); o+=nm;
    const uint8_t*e=M+(size_t)p*nm; o[0]=e[0];o[1]=e[2];o[2]=e[4];
    float u,v; sampB(P.uv,y,x,u); sampB(P.uv+BN,y,x,v); float sp=sqrtf(u*u+v*v); float ux=sp>0.3f?u/sp:0,uy=sp>0.3f?v/sp:0;
    o[3]=at(y+8*uy,x+8*ux)[2]; o[4]=at(y-8*uy,x-8*ux)[2]; o[5]=at(y+8*ux,x-8*uy)[2]; o[6]=at(y-8*ux,x+8*uy)[2];
    o[7]=at(y+20*uy,x+20*ux)[3]; o[8]=at(y-20*uy,x-20*ux)[3]; o[9]=at(y+20*ux,x-20*uy)[3]; o[10]=at(y-20*ux,x+20*uy)[3];
    o[11]=at(y+40*uy,x+40*ux)[4]; o[12]=at(y-40*uy,x-40*ux)[4]; o[13]=at(y+40*ux,x-40*uy)[4]; o[14]=at(y-40*ux,x+40*uy)[4];
    o[15]=q(128+10*u); o[16]=q(128+10*v); o[17]=q(20*sp);
    { float a,b,c,d; sampB(P.uv,y,x+16,a); sampB(P.uv,y,x-16,b); sampB(P.uv+BN,y+16,x,c); sampB(P.uv+BN,y-16,x,d); o[18]=q(128+60*((a-b)+(c-d))); }
    { float a; sampB(F.q,y,x,a); o[19]=q(255*a); }
    float bd=min(min(y,H-1-y),min(x,W-1-x)); o[20]=q(128+bd);
    for(int vv=1;vv<NV;vv++){ const uint8_t*r=at(P.fy[vv][p],P.fx[vv][p]); uint8_t*z=o+21+(vv-1)*5; z[0]=r[0];z[1]=r[1];z[2]=r[3];z[3]=r[4];z[4]=r[23]; }
    o+=NEXTRA; for(int g=0;g<ng;g++) o[g]=F.glob[g]; o+=ng;
    if(lm){ const float* Wm=lm->W.data()+(size_t)L*8*LD; const int no=lm->nout/NV; alignas(32) float z[LD+8]; for(int vv=0;vv<NV;vv++,o+=no){ stencil(F,P,p,z,vv); for(int k=0;k<no;k++){ const float*wk=Wm+(size_t)k*LD; float a=0; for(int j=0;j<LD;j++) a+=wk[j]*z[j]; o[k]=k==0?q(255*a):q(a>0?64+180*sqrtf(min(a,1.12f)):64-180*sqrtf(min(-a,0.126f))); } } } }
}
static int base_nf(){ static int nf=0; if(nf) return nf; vector<uint8_t> z((size_t)13*N,0); WinFeat F; build(z.data(),F,false); nf=F.nm+NEXTRA+F.glob.size(); return nf; }
extern "C" int nfeat(){ return base_nf(); }
extern "C" int lindim(){ return LD; }
extern "C" const char* fname(int i){ static const char* ln[8]={"LINv","LIN16","LIN74","LIN133","LIN160","LIN181","LIN219","?"}; static std::string r; if(i<(int)NAMES.size()) return NAMES[i].c_str(); i-=NAMES.size(); r=std::string(ln[i%7])+(i/7==0?"":i/7==1?"_a":"_b"); return r.c_str(); }
extern "C" void* lin_new(const float* w,int nout){ LinModel*m=new LinModel; m->nout=nout; m->W.resize((size_t)12*LD*8); for(int l=0;l<12;l++)for(int j=0;j<LD;j++)for(int k=0;k<8;k++) m->W[((size_t)l*8+k)*LD+j]=w[((size_t)l*LD+j)*8+k]; return m; }
extern "C" void lin_free(void* m){ delete (LinModel*)m; }
static inline uint8_t cls(uint8_t v){ int c=0; for(int t=0;t<6;t++) c+=v>=THR[t]; return c; }
// Sample rows. mode 0: stratified by local maxima; mode 1: regular grid of step g. If Z is given, linear stencil rows
// are written there instead of tree features. aux receives local-max strata.
extern "C" int64_t sample_window(const uint8_t* fr,const uint8_t* fut,int mode,int step,float rate,uint64_t seed,int64_t cap,uint8_t* X,float* Z,void* lm,uint8_t* y,float* w,int32_t* cnt,uint8_t* yv,uint8_t* aux,int leadmask,const float* uvpre){
  static thread_local WinFeat F; build(fr,F,Z||lm,uvpre); int nf=base_nf()+(lm?((LinModel*)lm)->nout:0); Rng rng(seed); LeadPos P; int64_t tot=0; vector<int> px;
  static const float R20[7]={0.0012f,0.004f,0.008f,0.014f,0.02f,0.026f,0.036f}; static const float R8[7]={1.f,1.f,1.2f,1.6f,2.0f,2.4f,3.0f};
  for(int L=0;L<12;L++){ cnt[L]=0; if(!((leadmask>>L)&1)) continue; P.set(F,L); px.clear(); vector<float> ww; const uint8_t* yy=fut+(size_t)L*N; const float*fx=P.fx[0].data(),*fy=P.fy[0].data();
    if(mode==1){ int oy=rng.below(step),ox=rng.below(step); for(int a=oy;a<H;a+=step)for(int b=ox;b<W;b+=step){px.push_back(a*W+b);ww.push_back(1.f);} }
    else for(int p=0;p<N;p++){ const uint8_t*m=&F.maps[(size_t)(ri(fy[p],H)*W+ri(fx[p],W))*F.nm]; float r=min(1.f,rate*R20[cls(m[9])]*R8[cls(m[8])]); if(rng.uni()<r){px.push_back(p);ww.push_back(1.f/r);} }
    int n=px.size(); if(tot+n>cap) n=cap-tot; if(Z){ alignas(32) float z[LD+8]; for(int i=0;i<n;i++){ stencil(F,P,px[i],z); memcpy(Z+(size_t)(tot+i)*LD,z,sizeof(float)*LD); } } else gather(F,P,L,(LinModel*)lm,px.data(),n,X+tot*nf,nf);
    for(int i=0;i<n;i++){ y[tot+i]=cls(yy[px[i]]); yv[tot+i]=yy[px[i]]; w[tot+i]=ww[i]; const uint8_t*m=&F.maps[(size_t)(ri(fy[px[i]],H)*W+ri(fx[px[i]],W))*F.nm]; aux[tot+i]=cls(m[9])*8+cls(m[8]); } cnt[L]=n; tot+=n; }
  return tot; }

// ---------- bagged trees ----------
struct Node{ int32_t l; uint16_t f; uint8_t t; uint8_t pad; };
struct Tree{ vector<Node> nd; vector<float> leaf; vector<uint8_t> inbag; vector<float> imp; };
struct Forest{ int nf; vector<Tree> tr; };
struct TP{ int depth,minleaf,mtry,maxn; float evfrac,smpfrac; float wk[8]; int nrand; };
typedef v8f v8;
static void grow(const uint8_t* X,int64_t n,int nf,const uint8_t* y,const float* w,const int32_t* ev,int nev,const TP& P,uint64_t seed,Tree& T){
  // X is row-major (n x nf)
  Rng rng(seed); T.inbag.assign(nev,0); vector<int> perm(nev); for(int i=0;i<nev;i++)perm[i]=i; for(int i=nev-1;i>0;i--) std::swap(perm[i],perm[rng.below(i+1)]); int nb=max(1,(int)(nev*P.evfrac+0.5f)); for(int i=0;i<nb;i++)T.inbag[perm[i]]=1;
  vector<int32_t> id; id.reserve((size_t)(n*P.evfrac*P.smpfrac*1.2)+16); for(int64_t i=0;i<n;i++) if(T.inbag[ev[i]]&&(P.smpfrac>=1.f||rng.uni()<P.smpfrac)) id.push_back(i);
  int64_t m=id.size(); vector<uint8_t> yy(m); vector<float> ww(m); for(int64_t i=0;i<m;i++){yy[i]=y[id[i]];ww[i]=w[id[i]];}
  vector<int32_t> tid(m); vector<uint8_t> ty(m); vector<float> tw(m);
  T.imp.assign(nf,0.f); T.nd.clear(); T.leaf.clear(); T.nd.push_back({0,0,0,0});
  struct It{int64_t a,b;int node,dep;}; vector<It> st; st.push_back({0,m,0,0}); vector<int> fl(nf); for(int i=0;i<nf;i++)fl[i]=i;
  const int MT=P.mtry; vector<float> hv((size_t)MT*256*8+16); float* H0=(float*)(((uintptr_t)hv.data()+31)&~(uintptr_t)31); v8 WK; for(int i=0;i<8;i++)WK[i]=0; for(int k=0;k<6;k++)WK[k+1]=P.wk[k];
  auto mkleaf=[&](int node,const double* cs,double sw){ int li=T.leaf.size()/6; double s=0; float pr[6]; for(int c=6;c>=1;c--){s+=cs[c];pr[c-1]=s/sw;} for(int k=0;k<6;k++)T.leaf.push_back(pr[k]); T.nd[node].l=~li; };
  while(!st.empty()){ It it=st.back(); st.pop_back(); int64_t a=it.a,b=it.b,nn=b-a; double cs[7]={0}; for(int64_t i=a;i<b;i++) cs[yy[i]]+=ww[i];
    double sw=0; for(int c=0;c<7;c++)sw+=cs[c]; double pure=0; for(int c=0;c<7;c++) pure=max(pure,cs[c]);
    int bf=-1,bt=0; float bg=0;
    if(it.dep<P.depth&&nn>=2*P.minleaf&&pure<sw*(1-1e-7)){
      int64_t stp=1; if(nn>P.maxn) stp=nn/P.maxn; int64_t off=stp>1?rng.below(stp):0; int64_t cntu=(nn-off+stp-1)/stp; float mlc=max(1.f,(float)P.minleaf*cntu/nn);
      int sh=cntu>16000?0:(cntu>3000?1:2); int nbn=256>>sh; memset(H0,0,sizeof(float)*8*nbn*MT);
      for(int j=0;j<MT;j++){ int r=j+rng.below(nf-j); std::swap(fl[j],fl[r]); } std::sort(fl.begin(),fl.begin()+MT); const int*fp=fl.data(); const int hs=nbn*8; const int64_t pd=12*stp;
      for(int64_t i=a+off;i<b;i+=stp){ if(i+pd<b){ const char*pp=(const char*)(X+(size_t)id[i+pd]*nf); __builtin_prefetch(pp); __builtin_prefetch(pp+64); if(nf>128) __builtin_prefetch(pp+128); }
        const uint8_t*x=X+(size_t)id[i]*nf; const int c=yy[i]; const float wt=ww[i]; float*h=H0; for(int j=0;j<MT;j++,h+=hs){ float*q=h+(size_t)(x[fp[j]]>>sh)*8; q[c]+=wt; q[7]+=1.f; } }
      for(int j=0;j<MT;j++){ float* hh=H0+(size_t)j*hs; v8 tot; for(int i=0;i<8;i++)tot[i]=0; int lo=256,hi=-1; for(int q=0;q<nbn;q++){ float*h=hh+q*8; if(h[7]>0){ if(lo>255)lo=q; hi=q; h[5]+=h[6];h[4]+=h[5];h[3]+=h[4];h[2]+=h[3];h[1]+=h[2];h[0]+=h[1]; tot+=*(v8*)h; } }
        if(lo>=hi) continue; v8 t2=tot*tot*WK; float pg=(t2[1]+t2[2]+t2[3]+t2[4]+t2[5]+t2[6])/tot[0]; v8 L; for(int i=0;i<8;i++)L[i]=0;
        uint64_t allow[4]={~0ull,~0ull,~0ull,~0ull}; if(P.nrand>0){ allow[0]=allow[1]=allow[2]=allow[3]=0; for(int z=0;z<P.nrand;z++){ int c=lo+rng.below(hi-lo); allow[c>>6]|=1ull<<(c&63); } }
        for(int q=lo;q<hi;q++){ const float*h=hh+q*8; if(h[7]>0) L+=*(v8*)h; else if(P.nrand==0) continue; if(!((allow[q>>6]>>(q&63))&1)) continue; if(L[7]<mlc) continue; v8 Rr=tot-L; if(Rr[7]<mlc) break; v8 z=L*L*WK*(1.f/L[0])+Rr*Rr*WK*(1.f/Rr[0]); float g=z[1]+z[2]+z[3]+z[4]+z[5]+z[6]-pg; if(g>bg){bg=g;bf=fp[j];bt=((q+1)<<sh)-1;} }
      } if(bf>=0) T.imp[bf]+=bg*stp; }
    if(bf<0){ mkleaf(it.node,cs,sw); continue; }
    const uint8_t* x=X+bf; int64_t p=a,r=0; for(int64_t i=a;i<b;i++){ if(i+16<b) __builtin_prefetch(x+(size_t)id[i+16]*nf); if(x[(size_t)id[i]*nf]<=bt){ id[p]=id[i];yy[p]=yy[i];ww[p]=ww[i];p++; } else { tid[r]=id[i];ty[r]=yy[i];tw[r]=ww[i];r++; } }
    memcpy(&id[p],tid.data(),r*4);memcpy(&yy[p],ty.data(),r);memcpy(&ww[p],tw.data(),r*4);
    if(p==a||p==b){ mkleaf(it.node,cs,sw); continue; }
    int l=T.nd.size(); T.nd[it.node].l=l;T.nd[it.node].f=bf;T.nd[it.node].t=bt; T.nd.push_back({0,0,0,0});T.nd.push_back({0,0,0,0}); st.push_back({a,p,l,it.dep+1}); st.push_back({p,b,l+1,it.dep+1}); }
}
extern "C" void* forest_train(const uint8_t* X,int64_t n,int nf,const uint8_t* y,const float* w,const int32_t* ev,int nev,int nt,const float* par,uint64_t seed,int threads){
  Forest* F=new Forest; F->nf=nf; F->tr.resize(nt); TP P; P.depth=par[0];P.minleaf=par[1];P.mtry=min(nf,(int)par[2]);P.maxn=par[3];P.evfrac=par[4];P.smpfrac=par[5]; for(int k=0;k<6;k++)P.wk[k]=par[6+k]; P.nrand=(int)par[12];
  #pragma omp parallel for schedule(dynamic,1) num_threads(threads)
  for(int t=0;t<nt;t++) grow(X,n,nf,y,w,ev,nev,P,seed*1000003ull+t,F->tr[t]);
  return F; }
extern "C" void forest_free(void* f){ delete (Forest*)f; }
extern "C" void forest_imp(void* f,double* o){ Forest*F=(Forest*)f; for(auto&t:F->tr) for(int i=0;i<F->nf;i++) o[i]+=t.imp[i]; }
extern "C" double forest_nodes(void* f){ Forest*F=(Forest*)f; double s=0; for(auto&t:F->tr) s+=t.nd.size(); return s/F->tr.size(); }
static void predict_block(const Forest& F,const uint8_t* X,int n,float* out){ // rows; out n*6 (sum/avg)
  memset(out,0,sizeof(float)*6*n); for(auto&T:F.tr){ const Node*nd=T.nd.data(); const float*lf=T.leaf.data(); for(int i=0;i<n;i++){ const uint8_t*x=X+(size_t)i*F.nf; int k=0; while(nd[k].l>=0) k=nd[k].l+(x[nd[k].f]>nd[k].t); const float*q=lf+(size_t)(~nd[k].l)*6; float*o=out+i*6; for(int c=0;c<6;c++)o[c]+=q[c]; } }
  float s=1.f/F.tr.size(); for(int i=0;i<6*n;i++) out[i]*=s; }
extern "C" void forest_predict(void* f,const uint8_t* X,int64_t n,float* out,int threads){ Forest*F=(Forest*)f; const int BS=2048; int64_t nb=(n+BS-1)/BS;
  #pragma omp parallel for schedule(dynamic,4) num_threads(threads)
  for(int64_t b=0;b<nb;b++){ int64_t a=b*BS; predict_block(*F,X+a*F->nf,(int)min<int64_t>(BS,n-a),out+a*6); } }

// ---------- out-of-bag prediction and full-field inference ----------
extern "C" void forest_oob(void* f,const uint8_t* X,int64_t n,const int32_t* ev,float* out,float* cnt,int threads){ Forest*F=(Forest*)f; int nt=F->tr.size(); const int BS=2048; int64_t nb=(n+BS-1)/BS;
  #pragma omp parallel for schedule(dynamic,4) num_threads(threads)
  for(int64_t b=0;b<nb;b++){ int64_t a=b*BS,e=min<int64_t>(n,a+BS); for(int64_t i=a;i<e;i++){ cnt[i]=0; for(int k=0;k<6;k++)out[i*6+k]=0; }
    for(int t=0;t<nt;t++){ const Tree&T=F->tr[t]; const Node*nd=T.nd.data(); for(int64_t i=a;i<e;i++){ if(T.inbag[ev[i]]) continue; const uint8_t*x=X+(size_t)i*F->nf; int k=0; while(nd[k].l>=0) k=nd[k].l+(x[nd[k].f]>nd[k].t); const float*q=T.leaf.data()+(size_t)(~nd[k].l)*6; for(int c=0;c<6;c++)out[i*6+c]+=q[c]; cnt[i]+=1; } }
    for(int64_t i=a;i<e;i++) if(cnt[i]>0) for(int k=0;k<6;k++) out[i*6+k]/=cnt[i]; } }
static void upsample2(const float* in,int h,int w,float* out){ // in at pixel centres of step-2 grid (positions 0.5+2i)
  vector<float> row(w); for(int y=0;y<H;y++){ float g=(y-0.5f)/2; g=max(0.f,min(g,h-1.f)); int i=min((int)g,h-2); float f=g-i; const float*a=in+i*w,*b=in+(i+1)*w; for(int x=0;x<w;x++)row[x]=a[x]*(1-f)+b[x]*f; float*o=out+y*W; for(int x=0;x<W;x++){ float q=(x-0.5f)/2; q=max(0.f,min(q,w-1.f)); int j=min((int)q,w-2); float e=q-j; o[x]=row[j]*(1-e)+row[j+1]*e; } } }
// decide: maximise cumulative utility over nested levels; value = conditional mean clipped to class
static const float CM[7]={2.f,40.f,98.f,145.f,170.f,198.f,240.f};

// ---------- full-field forecast on the half-resolution grid, then nested CSI-optimal decisions ----------
static const int HH=192, HN=HH*HH;
static void half_centres(LeadPos& P){ for(int v=0;v<NV;v++){ float*fx=P.fx[v].data(),*fy=P.fy[v].data(); for(int y=0;y<H;y+=2)for(int x=0;x<W;x+=2){ int p=y*W+x; fx[p]=0.25f*(fx[p]+fx[p+1]+fx[p+W]+fx[p+W+1]); fy[p]=0.25f*(fy[p]+fy[p+1]+fy[p+W]+fy[p+W+1]); } } }
// thr, uw: probability cut-offs and utility weights per threshold. If fut is given, histograms of p are accumulated for evaluation.
extern "C" void forecast(const uint8_t* fr,const float* uvpre,void** fs,void* lm,const float* thr,const float* uw,uint8_t* out,const uint8_t* fut,int NBH,double* hp,double* ha){
  static thread_local WinFeat F; build(fr,F,true,uvpre); const int BS=512; vector<float> o(BS*6),G(6*HN),P(6*(size_t)N); LeadPos LP; vector<int> px(BS); vector<uint8_t> X;
  for(int L=0;L<12;L++){ const Forest& fo=*(Forest*)fs[L]; const int nf=fo.nf; X.resize((size_t)BS*nf); LP.set(F,L); half_centres(LP);
    for(int a=0;a<HN;a+=BS){ int n=min(BS,HN-a); for(int i=0;i<n;i++){ int q=a+i; px[i]=(q/HH)*2*W+(q%HH)*2; } gather(F,LP,L,(LinModel*)lm,px.data(),n,X.data(),nf); predict_block(fo,X.data(),n,o.data()); for(int i=0;i<n;i++)for(int k=0;k<6;k++) G[(size_t)k*HN+a+i]=o[i*6+k]; }
    for(int k=0;k<6;k++) upsample2(&G[(size_t)k*HN],HH,HH,&P[(size_t)k*N]);
    if(out) for(int i=0;i<N;i++){ float s=0,b=0; int c=0; float e=CM[0],pk=1; for(int k=0;k<6;k++){ float p=P[(size_t)k*N+i]; s+=uw[k]*(p-thr[k]); if(s>b){b=s;c=k+1;} p=min(p,pk); pk=p; e+=p*(CM[k+1]-CM[k]); } float lo=c?THR[c-1]:0,hi=c<6?THR[c]-1:255; out[(size_t)L*N+i]=(uint8_t)max(lo,min(hi,e+0.5f)); }
    if(fut){ const uint8_t*yy=fut+(size_t)L*N; for(int k=0;k<6;k++){ double*a=ha+((size_t)L*6+k)*NBH,*b=hp+((size_t)L*6+k)*NBH; const float*p=&P[(size_t)k*N]; for(int i=0;i<N;i++){ int z=max(0,min((int)(p[i]*NBH),NBH-1)); a[z]+=1; if(yy[i]>=THR[k]) b[z]+=1; } } } } }
