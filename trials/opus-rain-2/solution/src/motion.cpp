// Discrete velocity search: temporal variance along straight trajectories, multi-scale spatial pooling.
#include <vector>
#include <cmath>
#include <cstring>
#include <algorithm>
#include <cstdint>
#include <omp.h>
using std::vector;
typedef float f32;
static void gauss1d(vector<f32>&k,double s){int r=(int)std::ceil(3*s);k.resize(2*r+1);double t=0;for(int i=-r;i<=r;i++){k[i+r]=std::exp(-0.5*i*i/(s*s));t+=k[i+r];}for(auto&x:k)x/=t;}
// normalised (border-renormalised) separable blur of G x G
static void blurG(const f32*in,f32*out,int G,const vector<f32>&k,f32*tmp){
  int r=(int)k.size()/2;
  for(int y=0;y<G;y++)for(int x=0;x<G;x++){f32 s=0;int a=std::max(-r,-x),b=std::min(r,G-1-x);for(int i=a;i<=b;i++)s+=k[i+r]*in[y*G+x+i];tmp[y*G+x]=s;}
  memset(out,0,sizeof(f32)*G*G);
  for(int y=0;y<G;y++){int a=std::max(-r,-y),b=std::min(r,G-1-y);for(int i=a;i<=b;i++){f32 w=k[i+r];const f32*p=tmp+(y+i)*G;f32*o=out+y*G;for(int x=0;x<G;x++)o[x]+=w*p[x];}}
}
extern "C" void motion_one(const uint8_t*fr/*T x H x H, last = t0*/,int T,int H,int M,const f32*tw,int D /*max disp over 2 frames, half-res px*/,
   double s1,double a1,double s2,double a2,double ag,double prior,double fsm,double lo,f32*vout/*2 x 48 x 48, px/frame full-res*/,f32*qual/*48x48*/){
  const int h=H/2,G=h/4;const int N=h*h;
  vector<f32> P((M+1)*N);
  for(int m=0;m<=M;m++){const uint8_t*I=fr+(size_t)(T-1-m)*H*H;f32*p=&P[m*N];
    for(int y=0;y<h;y++)for(int x=0;x<h;x++){f32 s=0;for(int a=0;a<2;a++)for(int b=0;b<2;b++){f32 v=I[(2*y+a)*H+2*x+b];s+=v<lo?lo:v;}p[y*h+x]=s*0.25f;}
    // light 3x3 binomial
    vector<f32> q(p,p+N);
    for(int y=0;y<h;y++){int u=std::max(0,y-1),d=std::min(h-1,y+1);for(int x=0;x<h;x++){int l=std::max(0,x-1),r=std::min(h-1,x+1);
      p[y*h+x]=(q[u*h+l]+2*q[u*h+x]+q[u*h+r]+2*(q[y*h+l]+2*q[y*h+x]+q[y*h+r])+q[d*h+l]+2*q[d*h+x]+q[d*h+r])/16.f;}}
  }
  int nd=2*D+1,nc=nd*nd;
  vector<f32> C((size_t)nc*G*G),W((size_t)nc*G*G);
  vector<f32> sw(N),s(N),ss(N);
  for(int dy=-D;dy<=D;dy++)for(int dx=-D;dx<=D;dx++){int c=(dy+D)*nd+dx+D;
    std::fill(sw.begin(),sw.end(),0.f);std::fill(s.begin(),s.end(),0.f);std::fill(ss.begin(),ss.end(),0.f);
    for(int m=0;m<=M;m++){int oy=(int)std::lround(0.5*m*dy),ox=(int)std::lround(0.5*m*dx);f32 w=tw[m];if(w<=0)continue;
      int y0=std::max(0,oy),y1=std::min(h,h+oy),x0=std::max(0,ox),x1=std::min(h,h+ox);const f32*p=&P[m*N];
      for(int y=y0;y<y1;y++){const f32*q=p+(y-oy)*h-ox;f32*A=&sw[y*h],*B=&s[y*h],*E=&ss[y*h];
        #pragma GCC ivdep
        for(int x=x0;x<x1;x++){f32 v=q[x];A[x]+=w;B[x]+=w*v;E[x]+=w*v*v;}}}
    f32*cp=&C[(size_t)c*G*G],*wp=&W[(size_t)c*G*G];
    for(int gy=0;gy<G;gy++)for(int gx=0;gx<G;gx++){f32 e=0,w=0;for(int a=0;a<4;a++){int i=(gy*4+a)*h+gx*4;for(int b=0;b<4;b++){f32 n=sw[i+b];if(n>tw[0]*1.01f){e+=ss[i+b]-s[i+b]*s[i+b]/n;w+=n-tw[0];}}}cp[gy*G+gx]=e;wp[gy*G+gx]=w;}
  }
  // multi-scale pooling
  vector<f32> k1,k2;gauss1d(k1,s1);gauss1d(k2,s2);
  vector<f32> best(G*G,1e30f);vector<int> bi(G*G,0);vector<f32> tot((size_t)nc*G*G);vector<f32> tmp(G*G),c1(G*G),w1(G*G),c2(G*G),w2(G*G);
  for(int c=0;c<nc;c++){const f32*cp=&C[(size_t)c*G*G],*wp=&W[(size_t)c*G*G];
    blurG(cp,c1.data(),G,k1,tmp.data());blurG(wp,w1.data(),G,k1,tmp.data());blurG(cp,c2.data(),G,k2,tmp.data());blurG(wp,w2.data(),G,k2,tmp.data());
    double gc=0,gw=0;for(int i=0;i<G*G;i++){gc+=cp[i];gw+=wp[i];}
    f32 g=(f32)(gc/(gw+1e-3));int dy=c/nd-D,dx=c%nd-D;f32 pr=prior*(dy*dy+dx*dx);
    f32*t=&tot[(size_t)c*G*G];
    for(int i=0;i<G*G;i++){t[i]=a1*c1[i]/(w1[i]+1e-2f)+a2*c2[i]/(w2[i]+1e-2f)+ag*g+pr; if(t[i]<best[i]){best[i]=t[i];bi[i]=c;}}
  }
  vector<f32> u(G*G),v(G*G);
  for(int i=0;i<G*G;i++){int c=bi[i],iy=c/nd,ix=c%nd;double oy=0,ox=0;auto TT=[&](int a,int b){return (double)tot[(size_t)(a*nd+b)*G*G+i];};
    double c0=TT(iy,ix);
    if(iy>0&&iy<nd-1){double a=TT(iy-1,ix),b=TT(iy+1,ix),d=a-2*c0+b;if(d>1e-9)oy=std::max(-0.5,std::min(0.5,0.5*(a-b)/d));}
    if(ix>0&&ix<nd-1){double a=TT(iy,ix-1),b=TT(iy,ix+1),d=a-2*c0+b;if(d>1e-9)ox=std::max(-0.5,std::min(0.5,0.5*(a-b)/d));}
    v[i]=(f32)(iy-D+oy);u[i]=(f32)(ix-D+ox); // disp over 2 frames in half-res px == px per frame full-res
    // sharpness of minimum as confidence
    double av=0;for(int c3=0;c3<nc;c3+=7)av+=tot[(size_t)c3*G*G+i];av/=((nc+6)/7);qual[i]=(f32)(av-c0);
  }
  vector<f32> kf;gauss1d(kf,fsm);vector<f32> a(G*G),b(G*G),w(G*G),bw(G*G);
  for(int i=0;i<G*G;i++){w[i]=qual[i]+1e-3f;a[i]=u[i]*w[i];b[i]=v[i]*w[i];}
  blurG(w.data(),bw.data(),G,kf,tmp.data());
  blurG(a.data(),vout,G,kf,tmp.data());blurG(b.data(),vout+G*G,G,kf,tmp.data());
  for(int i=0;i<G*G;i++){vout[i]/=bw[i];vout[G*G+i]/=bw[i];}
}
// backward trajectories: idx coordinates (y,x) at lead L=1..Lmax for each pixel of the H x H grid. v given on G grid (cell centres at 8*i+3.5)
static inline void sampv(const f32*V,int G,f32 y,f32 x,f32&vy,f32&vx){
  f32 gy=(y-3.5f)/8.f,gx=(x-3.5f)/8.f;gy=std::max(0.f,std::min((f32)G-1.001f,gy));gx=std::max(0.f,std::min((f32)G-1.001f,gx));
  int iy=(int)gy,ix=(int)gx;f32 fy=gy-iy,fx=gx-ix;const f32*u=V+iy*G+ix,*v=u+G*G;
  f32 a=(1-fy)*(1-fx),b=(1-fy)*fx,c=fy*(1-fx),d=fy*fx;vx=a*u[0]+b*u[1]+c*u[G]+d*u[G+1];vy=a*v[0]+b*v[1]+c*v[G]+d*v[G+1];}
extern "C" void backtrace(const f32*V,int G,int H,int step,f32 off,int L,f32*out/*L x 2 x h x h*/){
  int h=H/step;
  for(int j=0;j<h;j++)for(int i=0;i<h;i++){f32 y=j*step+off,x=i*step+off;
    for(int l=0;l<L;l++){f32 vy,vx;sampv(V,G,y,x,vy,vx);f32 ym=y-0.5f*vy,xm=x-0.5f*vx;sampv(V,G,ym,xm,vy,vx);y-=vy;x-=vx;
      out[(size_t)(l*2)*h*h+j*h+i]=y;out[(size_t)(l*2+1)*h*h+j*h+i]=x;}}
}
// Residual search around a smooth flow at full resolution, anchored at the newest frame.
// v0: 2 x G x G (px/frame).  Candidates v0+delta, delta in [-R..R]*st.  Cost: weighted squared mismatch of I0(x) and I_{-m}(x-m v)
extern "C" void refine_one(const uint8_t*fr,int T,int H,const f32*v0,int M,const f32*tw,int R,double st,double s1,double a1,double s2,double a2,double prior,double fsm,double lo,f32*vout){
  const int G=H/8,h=H/2;vector<f32> S((size_t)(M+1)*H*H);
  for(int m=0;m<=M;m++){const uint8_t*I=fr+(size_t)(T-1-m)*H*H;f32*p=&S[(size_t)m*H*H];vector<f32> t(H*H);
    for(int y=0;y<H;y++){for(int x=0;x<H;x++){int l=std::max(0,x-1),r=std::min(H-1,x+1);auto V=[&](int q){f32 v=I[y*H+q];return v<lo?(f32)lo:v;};t[y*H+x]=0.25f*(V(l)+2*V(x)+V(r));}}
    for(int y=0;y<H;y++){int u=std::max(0,y-1),d=std::min(H-1,y+1);for(int x=0;x<H;x++)p[y*H+x]=0.25f*(t[u*H+x]+2*t[y*H+x]+t[d*H+x]);}}
  vector<f32> vx(h*h),vy(h*h);
  for(int y=0;y<h;y++)for(int x=0;x<h;x++)sampv(v0,G,2*y,2*x,vy[y*h+x],vx[y*h+x]);
  int nd=2*R+1,nc=nd*nd;vector<f32> C((size_t)nc*G*G,0.f),W((size_t)nc*G*G,0.f);
  for(int c=0;c<nc;c++){f32 dy=(f32)((c/nd-R)*st),dx=(f32)((c%nd-R)*st);f32*cp=&C[(size_t)c*G*G],*wp=&W[(size_t)c*G*G];
    for(int m=1;m<=M;m++){const f32*p=&S[(size_t)m*H*H],*p0=&S[0];f32 w=tw[m];if(w<=0)continue;
      for(int y=0;y<h;y++){f32 e[1024],o[1024];
        for(int x=0;x<h;x++){f32 sy=2*y-m*(vy[y*h+x]+dy),sx=2*x-m*(vx[y*h+x]+dx);f32 in=(sy>=0)&(sy<=H-1.001f)&(sx>=0)&(sx<=H-1.001f);
          f32 cy=std::min(std::max(sy,0.f),H-1.001f),cx=std::min(std::max(sx,0.f),H-1.001f);int iy=(int)cy,ix=(int)cx;f32 fy=cy-iy,fx=cx-ix;const f32*q=p+iy*H+ix;
          f32 v=(1-fy)*((1-fx)*q[0]+fx*q[1])+fy*((1-fx)*q[H]+fx*q[H+1]);f32 d=v-p0[2*y*H+2*x];e[x]=in*w*d*d;o[x]=in*w;}
        f32*cg=cp+(y/4)*G,*wg=wp+(y/4)*G;for(int g=0;g<G;g++){f32 a=0,b=0;for(int k=0;k<4;k++){a+=e[4*g+k];b+=o[4*g+k];}cg[g]+=a;wg[g]+=b;}
      }}}
  vector<f32> k1,k2;gauss1d(k1,s1);gauss1d(k2,s2);vector<f32> tot((size_t)nc*G*G),tmp(G*G),c1(G*G),w1(G*G),c2(G*G),w2(G*G),best(G*G,1e30f);vector<int> bi(G*G,0);
  for(int c=0;c<nc;c++){const f32*cp=&C[(size_t)c*G*G],*wp=&W[(size_t)c*G*G];
    blurG(cp,c1.data(),G,k1,tmp.data());blurG(wp,w1.data(),G,k1,tmp.data());blurG(cp,c2.data(),G,k2,tmp.data());blurG(wp,w2.data(),G,k2,tmp.data());
    f32 dy=(f32)((c/nd-R)*st),dx=(f32)((c%nd-R)*st),pr=(f32)prior*(dy*dy+dx*dx);f32*t=&tot[(size_t)c*G*G];
    for(int i=0;i<G*G;i++){t[i]=(a1*c1[i]+a2*c2[i])/(a1*w1[i]+a2*w2[i]+1e-2f)+pr;if(t[i]<best[i]){best[i]=t[i];bi[i]=c;}}}
  vector<f32> a(G*G),b(G*G),w(G*G),bw(G*G);
  for(int i=0;i<G*G;i++){int c=bi[i],iy=c/nd,ix=c%nd;double oy=0,ox=0;auto TT=[&](int p,int q){return (double)tot[(size_t)(p*nd+q)*G*G+i];};double c0=TT(iy,ix);
    if(iy>0&&iy<nd-1){double p=TT(iy-1,ix),q=TT(iy+1,ix),d=p-2*c0+q;if(d>1e-9)oy=std::max(-0.5,std::min(0.5,0.5*(p-q)/d));}
    if(ix>0&&ix<nd-1){double p=TT(iy,ix-1),q=TT(iy,ix+1),d=p-2*c0+q;if(d>1e-9)ox=std::max(-0.5,std::min(0.5,0.5*(p-q)/d));}
    double av=0;for(int c3=0;c3<nc;c3++)av+=tot[(size_t)c3*G*G+i];av/=nc;w[i]=(f32)(av-c0)+1e-3f;a[i]=(f32)((ix-R+ox)*st)*w[i];b[i]=(f32)((iy-R+oy)*st)*w[i];}
  vector<f32> kf;gauss1d(kf,fsm);blurG(w.data(),bw.data(),G,kf,tmp.data());blurG(a.data(),c1.data(),G,kf,tmp.data());blurG(b.data(),c2.data(),G,kf,tmp.data());
  for(int i=0;i<G*G;i++){vout[i]=v0[i]+c1[i]/bw[i];vout[G*G+i]=v0[G*G+i]+c2[i]/bw[i];}
}
// source position s of a parcel that moves with its own constant velocity: s + L v(s) = x, damped fixed-point iteration warm-started from lead L-1
extern "C" void parcel(const f32*V,int G,int H,int step,int L,int it,f32*out/*L x 2 x h x h*/){
  int h=H/step;
  for(int j=0;j<h;j++)for(int i=0;i<h;i++){f32 y0=j*step,x0=i*step,y=y0,x=x0,vy,vx;
    for(int l=0;l<L;l++){sampv(V,G,y,x,vy,vx);y-=vy;x-=vx;
      for(int k=0;k<it;k++){sampv(V,G,y,x,vy,vx);y=0.4f*y+0.6f*(y0-(l+1)*vy);x=0.4f*x+0.6f*(x0-(l+1)*vx);}
      f32*py=out+(size_t)(l*2)*h*h+j*h+i;*py=y;py[h*h]=x;}}
}
