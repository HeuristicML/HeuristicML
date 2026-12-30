// Subpixel patch match around a velocity prior. Exhaustive enumeration, then fit a paraboloid at the best bin.
#include <algorithm>
#include <cmath>
#include <vector>
#include <array>
using namespace std;
namespace hi {
constexpr int N=384,W=48,M=W*W;
struct Motion {float x,y,quality;};
struct Img{
 float pix[N][N];
 struct Pair {float x,y;};
 Pair moment[N][N];
 float down[N][N];
 void prepare(){
  // 2x decimated, both parities stored
  for(int y=0;y<N;y++) for(int x=0;x<N;x++) down[y][(x>>1)+(x&1)*(N/2)]=pix[y][x];
  for(int y=0;y<N-22;y++){
   for(int x=0;x<N-22;x++){
    float a=0,b=0;
    for(int j=0;j<12;j++) {float v=pix[y+2*j][x];a+=v;b+=v*v;}
    moment[y][x]={a,b};
   }
   for(int x=N-22;x<N;x++){
    float a=0,b=0;
    for(int j=0;j<12;j++) {float v=pix[y+2*j][x];a+=v;b+=v*v;}
    moment[y][x]={a,b};
   }
   for(int x=0;x<N-22;x++){
    float a=0,b=0;
    for(int j=0;j<12;j++){auto z=moment[y][x+2*j];a+=z.x;b+=z.y;}
    moment[y][x]={a,b};
   }
  }
 }
};
struct Frame{
 Img a,b;
 void init(const unsigned char* p){
  for(int y=0;y<N-1;y++)for(int x=0;x<N-1;x++){
   auto q=p+N*y+x;
   float v=(q[0]+q[1]+q[N]+q[N+1])*.25f;
   a.pix[y][x]=v;
   b.pix[y][x]=v*v*(v/19600.f);
  }
  a.prepare();b.prepare();
 }
};
inline float compare(const Img& a,const Img& b,int X,int Y,int u,int v){
 // X,Y center of window. u,v displacement from a to b. stride 2, each sample a 2x2 average
 if(X>=12&&X<=N-12&&Y>=12&&Y<=N-12&&X+u>=12&&X+u<=N-12&&Y+v>=12&&Y+v<=N-12){
   auto m=a.moment[Y-12][X-12],n=b.moment[Y+v-12][X+u-12];
   float dot[12]={};
   int j=(X-12)/2+(X&1)*(N/2),k=(X+u-12)/2+((X+u)&1)*(N/2);
   for(int i=Y-12;i<Y+12;i+=2){
    for(int t=0;t<12;t++)dot[t]+=a.down[i][j+t]*b.down[i+v][k+t];
   }
   float ab=0;for(int t=0;t<12;t++)ab+=dot[t];
   float diff=m.x-n.x;float cv=m.x*n.x*(1.f/144);
   return 2*(ab-cv)/(m.y+n.y+18*144-2*cv-diff*diff*(.43f/144));
 }
 int y1=min(min(N-1,N-1-v),Y+12),x1=min(min(N-1,N-1-u),X+12);
 int y0=max(max(0,-v),Y-12),x0=max(max(0,-u),X-12);
 if(x0>=x1||y0>=y1)return 0.f;
 x0+=(x0-X)&1;y0+=(y0-Y)&1;
 int ns=((y1-y0+1)/2)*((x1-x0+1)/2);
 if(ns<24)return 0.f;
 float sa=0,sb=0,saa=0,sbb=0,sab=0;
 if(x1-x0>=23){
  for(int y=y0;y<y1;y+=2){
    const float* p=a.pix[y]+x0,*q=b.pix[y+v]+x0+u;
    #pragma omp simd reduction(+:sa,sb,saa,sbb,sab)
    for(int j=0;j<12;j++){
     float t=p[j*2],s=q[j*2];sa+=t;sb+=s;saa+=t*t;sbb+=s*s;sab+=t*s;
    }
  }
 }else{
  for(int y=y0;y<y1;y+=2){
    #pragma omp simd reduction(+:sa,sb,saa,sbb,sab)
    for(int x=x0;x<x1;x+=2){
     float t=a.pix[y][x],s=b.pix[y+v][x+u];sa+=t;sb+=s;saa+=t*t;sbb+=s*s;sab+=t*s;
    }
  }
 }
 float inv=1.f/ns;
 float corr=(2*(sab-sa*sb*inv))/(saa+sbb+18*ns-(sa*sa+sb*sb-.57f*(sa-sb)*(sa-sb))*inv);
 return corr*min(1.f,ns*(1.f/100));
}
void pair_search(const Img& a,const Img& b,const Motion* prior,int ta,int tb,Motion* out){
 // tau in frames relative to the forecast start. Match at nearest point on the prior trajectory.
 int dt=tb-ta,d=abs(dt),step=max(1,(d+1)/3),r=d==1?4:5;
 if(d==3||d==5||d==8)r=6;
 float reg=(.0035f+.0035f*min(4,d))*(dt<0?1.7f:1.0f);
 for(int k=0;k<M;k++){
   auto p=prior[k];
   int cx=k%W*8+4+int(roundf(p.x*ta)),cy=k/W*8+4+int(roundf(p.y*ta));
   int midx=int(roundf(p.x*dt)),midy=int(roundf(p.y*dt));
   float s[17][17];float mx=-1e6f,raw=0;int iy=0,ix=0;
   float invd=1.f/dt;
   for(int y=-r;y<=r;y++)for(int x=-r;x<=r;x++){
     int u=midx+x*step,v=midy+y*step;
     float dx=u*invd-p.x,dy=v*invd-p.y;
     float corr=compare(a,b,cx,cy,u,v);
     float val=corr-reg*(dx*dx+dy*dy);s[y+7][x+7]=val;
     if(val>mx)mx=val,raw=corr,iy=y,ix=x;
   }
   float rx=ix,ry=iy;
   if(abs(ix)<r&&abs(iy)<r){
    int i=iy+7,j=ix+7;
    float xx=2*mx-s[i][j-1]-s[i][j+1]+1e-6f,yy=2*mx-s[i-1][j]-s[i+1][j]+1e-6f;
    float xy=.25f*(s[i+1][j-1]+s[i-1][j+1]-s[i+1][j+1]-s[i-1][j-1]);
    float vx=.5f*(s[i][j+1]-s[i][j-1]),vy=.5f*(s[i+1][j]-s[i-1][j]);
    float inv=1.f/max(.4f*xx*yy,xx*yy-xy*xy);
    rx+=clamp((vx*yy-vy*xy)*inv,-.66f,.66f);
    ry+=clamp((vy*xx-vx*xy)*inv,-.66f,.66f);
   }
   out[k]={(midx+rx*step)*invd,(midy+ry*step)*invd,raw};
 }
}
}
extern "C" void search(const unsigned char* images,int nframes,const hi::Motion* priors,const int* pairs,int num,hi::Motion* out){
 using namespace hi;
 vector<Frame> F(nframes);
 for(int i=0;i<nframes;i++)F[i].init(images+i*N*N);
 for(int k=0;k<num;k++){
  int ta=pairs[2*k],tb=pairs[2*k+1];auto &a=F[12+ta],&b=F[12+tb];
  pair_search(a.a,b.a,priors,ta,tb,out+k*2*M);
  pair_search(a.b,b.b,priors,ta,tb,out+(k*2+1)*M);
 }
}
