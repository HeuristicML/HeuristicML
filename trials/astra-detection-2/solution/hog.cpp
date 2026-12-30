#include "util.h"
namespace hh {
constexpr int F=20;
struct Grad {
 float h[18]={};
 inline void add(int i,int j,float v,float a){h[i]+=v*(1-a);h[j]+=v*a;}
};
// table for two-nearest direction voting
struct Ang {
 float m,a;
 int i,j;
 Ang(int x=0,int y=0){
   float t=atan2f(y,x)*9.f/float(M_PI);
   if(t<0)t+=18;
   m=sqrtf(x*x+y*y);i=min(int(t),17);j=i==17?0:i+1;a=t-i;
 }
};
struct Lookup {
 Ang lut[512*512];
 Lookup(){for(int i=-255;i<256;i++)for(int j=-255;j<256;j++)lut[(i+255)*512+j+255]=Ang(i,j);}
};
static const Lookup lookup;
}
// FHOG-like descriptor on a regular cell grid. Output with border padding.
extern "C" void hogdesc(int w,int h,const unsigned char *im,float bin,int W,int H,int pad,unsigned char *out){
 using namespace hh;
 int s=W+4;
 vector<Grad> g((H+4)*s);
 float sc=1/bin;
 for(int y=1;y<h-1;y++){
  float t=(y+.5f)*sc+1.5f;int u=int(t);float b=t-u;
  for(int x=1,i=y*w+1;x<w-1;x++,i++){
   auto p=im+3*i;
   int dx=0,dy=0,m=0;
   EACH(c,3){int v=int(p[c+3])-p[c-3],l=int(p[c+3*w])-p[c-3*w];if(v*v+l*l>m){m=v*v+l*l;dx=v;dy=l;}}
   const Ang &q=lookup.lut[(dx+255)*512+dy+255];
   float r=(x+.5f)*sc+1.5f;int j=int(r);float a=r-j;
   Grad *z=&g[u*s+j];
   z[0].add(q.i,q.j,q.m*(1-b)*(1-a),q.a);
   z[1].add(q.i,q.j,q.m*(1-b)*a,q.a);
   z[s].add(q.i,q.j,q.m*b*(1-a),q.a);
   z[s+1].add(q.i,q.j,q.m*b*a,q.a);
  }
 }
 vector<float> norm(g.size()),is(g.size());
 EACH(i,(int)g.size()){
   float m=0;EACH(j,9)m+=sq(g[i].h[j]+g[i].h[j+9]);norm[i]=m;
 }
 float eps=sq(2*bin*bin);
 for(int i=s;i<(int)g.size()-1-s;i++) is[i]=1.f/sqrtf(eps+norm[i]+norm[i+1]+norm[i+s]+norm[i+s+1]);
 int V=W+2*pad;
 for(int y=-pad;y<H+pad;y++)for(int x=-pad;x<W+pad;x++){
   int idx=(y+2)*s+x+2;
   unsigned char *p=out+F*((y+pad)*V+x+pad);
   if(x<0 || y<0 || x>=W || y>=H){memset(p,0,19);memset(p+9,128,9);p[19]=240;continue;}
   float n1=is[idx],n2=is[idx-1],n3=is[idx-s],n4=is[idx-s-1];
   auto hog=[&](float v){return .5f*(min(.2f,n1*v)+min(.2f,n2*v)+min(.2f,n3*v)+min(.2f,n4*v));};
   float sum=0;
   EACH(i,9){float a=g[idx].h[i],b=g[idx].h[9+i];
    float q=hog(a+b);
    sum+=hog(a)+hog(b);
    p[i]=(int)(q*600.f+.5f);
    p[i+9]=(int)(128.5f+(hog(a)-hog(b))*300.f);
   }
   p[18]=min(255,int(110.f*sum+.5f));p[19]=0;
 }
}
// Dot products with 16 filters simultaneously. Unsigned HOG, signed linear templates.
#ifdef __AVX512VNNI__
static void dot16(int w,int h,int W,int H,int nx,const unsigned char *im,const signed char *f,const float *scale,const float *bias,float *o){
 using namespace hh;
 __m512 a=_mm512_loadu_ps(scale),b=_mm512_loadu_ps(bias);
 EACH(j,h-H+1){
  for(int i=0;i<nx;i+=16){
   const auto *r=f;
   __m512i z[16];
   #pragma GCC unroll 16
   for(int l=0;l<16;l++)z[l]=_mm512_setzero_si512();
   EACH(y,H){
    const auto *p=im+F*((j+y)*w+i);
    EACH(x,W*F/4){
     auto t=_mm512_loadu_si512(r);r+=64;
     #pragma GCC unroll 16
     for(int l=0;l<16;l++)z[l]=_mm512_dpbusd_epi32(z[l],_mm512_set1_epi32(*(const int*)(p+4*x+l*F)),t);
    }
   }
   #pragma GCC unroll 16
   for(int l=0;l<16;l++)_mm512_storeu_ps(o+16*(i+j*nx+l),_mm512_fmadd_ps(_mm512_cvtepi32_ps(z[l]),a,b));
  }
 }
}
#else
static void dot16(int w,int h,int W,int H,int nx,const unsigned char *im,const signed char *f,const float *scale,const float *bias,float *o){
 using namespace hh;
 EACH(j,h-H+1)EACH(i,w-W+1){int z[16]={};
  EACH(y,H)EACH(x,W*F/4)EACH(l,16)EACH(k,4)z[l]+=im[F*((j+y)*w+i)+4*x+k]*f[(y*W*F/4+x)*64+l*4+k];
  EACH(l,16)o[16*(j*nx+i)+l]=bias[l]+scale[l]*z[l];
 }
}
#endif
struct Response {
 float x,y,u,v,s,id;
};
extern "C" int hogslide(int w,int h,int W,int H,int pad,const unsigned char *im,const signed char *f,const float *scale,const float *bias,float low,Response *out,int len){
 if(w<W||h<H)return 0;
 int nx=((w-W+16)/16)*16,ny=h-H+1;
 vector<float> m(nx*ny*16);
 dot16(w,h,W,H,nx,im,f,scale,bias,m.data());
 int n=0;
 // local maxima
 EACH(y,ny)EACH(x,w-W+1){
  auto *p=m.data()+(y*nx+x)*16;
  float top=-1e5;EACH(c,16) top=max(top,p[c]);if(top<low)continue;
  EACH(c,16){float v=p[c];if(v<low)continue;
   if((x && p[c-16]>=v) || (x<w-W && p[c+16]>v) || (y && p[c-nx*16]>=v) || (y<ny-1 && p[c+nx*16]>v))continue;
   if(n<len)out[n++]={float(x-pad+1),float(y-pad+1),float(x-pad+W-1),float(y-pad+H-1),v,float(c)};
  }
 }
 return n;
}
extern "C" int hognms(int n,Response *r,int k,const int *cl,int maxn,float thr,Response *out){
 sort(r,r+n,[](const Response &a,const Response &b){return a.s>b.s;});
 vector<vector<Box>> acc(k);
 int u=0;
 EACH(i,n){auto &a=r[i];auto &p=acc[cl[int(a.id)]];if(p.size()>=maxn)continue;
  Box b{a.x,a.y,a.u,a.v};bool hit=false;
  for(auto &q:p)if(q.iou(b)>thr){hit=true;break;}
  if(hit)continue;
  p.push_back(b);out[u++]=a;
 }
 return u;
}
namespace warphog {
constexpr int W=12;  // W-3 cell units across box
constexpr int N=W+4;
constexpr int F=24;
struct Pix {
 int i,j;
 float m,n;
 float L,a,b;
};
struct Hist {
 float bin[18],L,a,b,sum;
 inline void add(const Pix &p,float f){
   bin[p.i]+=p.m*f;bin[p.j]+=p.n*f;
   L+=p.L*f;a+=p.a*f;b+=p.b*f;sum+=f;
 }
};
struct Map {
 int w,h;vector<Pix> m;
 Map(int w,int h,const unsigned char *lab):w(w),h(h),m(w*h){
  for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
   auto &p=m[y*w+x];auto q=lab+3*(y*w+x);
   int dx=int(q[3])-q[-3],dy=int(q[w*3])-q[-w*3];
   p.L=q[0]-125;p.a=q[1]-128;p.b=q[2]-128;
   for(int j=1;j<=2;j++){
    int u=min(255,max(-255,2*(int(q[j+3])-q[j-3]))),v=min(255,max(-255,2*(int(q[j+3*w])-q[j-3*w])));
    if(u*u+v*v>dx*dx+dy*dy){dx=u;dy=v;}
   }
   auto &d=hh::lookup.lut[(dx+255)*512+dy+255];
   p.i=d.i;p.j=d.j;p.m=d.m*(1-d.a);p.n=d.m*d.a;
  }
 }
 void extract(Box b,float *out){
   Hist buf[N*N]={};
   float sx=(W-3)/max(.01f,b.w()),sy=(W-3)/max(.01f,b.h());
   float dx=3+(.5f-b.x)*sx,dy=3+(.5f-b.y)*sy;
   int x=max(1,int(ceilf(-dx/sx))),y=max(1,int(ceilf(-dy/sy)));
   int u=min(w-1,int(ceilf((N-1-dx)/sx))),v=min(h-1,int(ceilf((N-1-dy)/sy)));
   for(int j=y;j<v;++j){
    float a0=j*sy+dy;int jj=min(N-2,max(0,int(a0)));float f=a0-jj;
    for(int i=x;i<u;i++){
     float a=i*sx+dx;int ii=min(N-2,max(0,int(a)));float z=a-ii;
     const auto &p=m[j*w+i];
     Hist *h=buf+jj*N+ii;
     h->add(p,(1-f)*(1-z));h[1].add(p,(1-f)*z);h[N].add(p,f*(1-z));h[N+1].add(p,f*z);
    }
   }
   float norm[N*N];
   EACH(i,N*N){float s=0;EACH(j,9)s+=sq(buf[i].bin[j]+buf[i].bin[j+9]);norm[i]=s;}
   float scale=sx*sy,eps=sq(3/scale);
   float meanL=0,meana=0,meanb=0,stdev=0,total=0;
   EACH(j,W)EACH(i,W){int k=(j+2)*N+i+2;float *p=out+(j*W+i)*F;
    auto &a=buf[k];
    float t=norm[k],left=norm[k-1]+t,right=t+norm[k+1];
    float s0=1.f/sqrtf(left+norm[k-N]+norm[k-N-1]+eps);
    float s1=1.f/sqrtf(right+norm[k-N]+norm[k-N+1]+eps);
    float s2=1.f/sqrtf(left+norm[k+N]+norm[k+N-1]+eps);
    float s3=1.f/sqrtf(right+norm[k+N]+norm[k+N+1]+eps);
    auto phi=[&](float v){return .5f*(min(.22f,v*s0)+min(.22f,v*s1)+min(.22f,v*s2)+min(.22f,v*s3));};
    float hist=0,energy=0;
    EACH(l,9){float x=a.bin[l],y=a.bin[l+9];p[l]=phi(x+y);p[l+9]=(phi(x)-phi(y))*.54f;hist+=p[l];energy+=(x+y);}
    p[18]=.18f*hist;
    p[19]=min(1.5f,sqrtf(energy*scale)*.05f);
    float div=1.f/max(a.sum,.3f);
    p[20]=a.L*div;p[21]=a.a*div;p[22]=a.b*div;
    p[23]=min(1.f,a.sum*scale);
    float wt=p[23];meanL+=p[20]*wt;meana+=p[21]*wt;meanb+=p[22]*wt;stdev+=sq(p[20])*wt;total+=wt;
   }
   float r=1/(total+.01f);
   meanL*=r;meana*=r;meanb*=r;
   float ds=.093f/sqrtf(900+pos(stdev*r-meanL*meanL));
   EACH(j,W*W){float *p=out+j*F;
     float wt=p[23];
     p[20]=wt*(p[20]-.75f*meanL)*ds;
     p[21]=wt*(p[21]-.55f*meana)*.004f;
     p[22]=wt*(p[22]-.55f*meanb)*.004f;
     p[23]=.15f*(1-wt);
   }
 }
};
}
extern "C" void windows(int w,int h,unsigned char *lab,int n,const Box *B,float *out){
 using namespace warphog;
 Map m(w,h,lab);EACH(i,n)m.extract(B[i],out+i*W*W*F);
}
extern "C" void reflect_basis(int n,int d,const float *x,const int *i,const int *j,const float *sgn,float *e,float *o){
 EACH(l,n){
   EACH(k,d){float a=x[i[k]],b=x[j[k]]*sgn[k];e[k]=a+b;o[k]=a-b;}
   x+=d*2;e+=d;o+=d;
 }
}
