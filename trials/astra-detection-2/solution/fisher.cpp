#include "util.h"
// numpy OpenBLAS
extern "C" void cblas_sgemm64_(long,long,long,long,long,long,float,const float*,long,const float*,long,float,float*,long);
static inline void mm(int M, int N,int K, const float* a, const float* b,float* d){
 cblas_sgemm64_(101,111,111,M,N,K,1.f,a,K,b,N,0,d,N);
}
namespace fv {
struct Hist {
 float h[8]={};
 void add(float dx,float dy,float mag,float wx,float wy,int L){
   float x=abs(dx),y=abs(dy);
   int i=x>=y?0:2;
   if(dx<0)i=4-i;
   if(dy<0)i=(8-i)&7;
   int j=dx<0?(dy<0?5:3):(dy<0?7:1);
   float d=min(x,y)/(max(x,y)+1.e-5f);
   // approximate linear interpolation in angle
   float u=d*(1.272f-.272f*d);
   float a=mag*(1-u),b=mag*u;
   h[i]+=a*(1-wx)*(1-wy);h[j]+=b*(1-wx)*(1-wy);
   this[1].h[i]+=a*wx*(1-wy);this[1].h[j]+=b*wx*(1-wy);
   this[L].h[i]+=a*(1-wx)*wy;this[L].h[j]+=b*(1-wx)*wy;
   this[L+1].h[i]+=a*wx*wy;this[L+1].h[j]+=b*wx*wy;
 }
};
}
// Generate dense RootSIFT. Bin size 4, sampling step 2 or 4
extern "C" int sift(int w,int h,const unsigned char *im,int step,float* out,float *xy){
 using namespace fv;
 int nx=w/step,ny=h/step,ns=4/step;
 int adj=step==2;
 int pad=2*ns+1;int L=nx+2*pad;
 vector<Hist> raw((ny+2*pad)*L);
 for(int y=1;y<h-1;y++) for(int x=1,i=y*w+1;x<w-1;x++,i++){
   const auto *p=im+i*3;
   float dx=0,dy=0,m=0;
   EACH(c,3){
    float a=float(p[3+c])-p[c-3],b=float(p[3*w+c])-p[c-3*w];
    float s=sq(a)+sq(b);
    if(s>m){m=s;dx=a;dy=b;}
   }
   m=sqrtf(m);
   int a=(x-adj)/step, b=(y-adj)/step;
   raw[(b+pad)*L+a+pad].add(dx,dy,m,(x-adj+.5f)/step-a,(y-adj+.5f)/step-b,L);
 }
 // tent filter, extra convolution if the histogram sampling interval is 2
 if(adj){
 vector<Hist> tmp(raw.size());

 EACH(y,ny+2*pad){
   for(int x=1;x<L-1;x++){
    const Hist *v=&raw[y*L+x];
    EACH(c,8) tmp[y*L+x].h[c]=v[0].h[c]+(v[-1].h[c]+v[1].h[c])*.5f;
   }
 }
 for(int y=1;y<ny+2*pad-1;y++)for(int x=1;x<L-1;x++){
    const Hist *v=&tmp[y*L+x];
    EACH(c,8)raw[y*L+x].h[c]=v[0].h[c]+(v[-L].h[c]+v[L].h[c])*.5f;
 }
 }
 // descriptors: centered on sample for even ns, between samples for odd ns
 int n=0;
 for(int j=0;j<ny;++j)for(int i=0;i<nx;++i){
  float *o=out+128*n;
  int off=(pad+j-(3*ns)/2 )*L+pad+i-(3*ns)/2;
  float norm=0;
  EACH(a,4)EACH(b,4){
   float g=((a==0||a==3)?.78f:1.f)*((b==0||b==3)?.78f:1.f);
   float *dst=o+8*(4*a+b);
   const Hist *t=&raw[off+(a*L+b)*ns];
   EACH(l,8){
    float v=t->h[l]*g;
    dst[l]=v;norm+=v;
   }
  }
  if(norm==0.f)continue;
  float inv=1.f/(norm+25.f);
  EACH(z,128) o[z]=sqrtf(o[z]*inv);
  xy[2*n]=(i+.5f)*step/w;xy[2*n+1]=(j+.5f)*step/h;
  n++;
 }
 return n;
}
namespace fv {
// Assignments to best and runner-up mixture components
struct Code {
 float x,y;
 int a,b;
 float p,q;
};
}
extern "C" void encode(int n,int di,int d,int k,const float *sift,const float *xy,const float *mean,const float *proj,
 const float *gcoef,const float *bias, float *feat,fv::Code *codes,float temp){
 using namespace fv;
 int t=1024;
 vector<float> z(t*2*d),v(t*k);
 for(int i=0;i<n;i+=t){
  int b=min(n-i,t);
  mm(b,d,di,sift+i*di,proj,feat+i*d);
  EACH(j,b){
   float *p=feat+(i+j)*d, *q=z.data()+j*2*d;
   EACH(l,d){float a=p[l]-mean[l]; p[l]=a;q[l]=a;q[d+l]=a*a;}
  }
  mm(b,k,2*d,z.data(),gcoef,v.data());
  EACH(j,b){
   float *p=v.data()+j*k;
   EACH(l,k)p[l]+=bias[l];
   int a=0,c=1;
   if(p[a]<p[c])swap(a,c);
   for(int l=2;l<k;l++)if(p[l]>p[c]){c=l;if(p[l]>p[a])swap(a,c);}
   float u=p[a]-p[c];
   float q=u*temp>6?0:1.f/(1.f+expf(u*temp));
   codes[i+j]={xy[2*(i+j)],xy[2*(i+j)+1],a,c,1-q,q};
  }
 }
}
extern "C" void normalize(int rows,int stride,int dim,float *a){
 EACH(i,rows){float *p=a+i*stride;float s=1e-8f;EACH(j,dim)s+=p[j]*p[j];s=1.f/sqrtf(s);EACH(j,dim)p[j]*=s;}
}
// local color and texture statistics, 4x4 spatial bins.
extern "C" int colors(int w,int h,const unsigned char *im,int step,float *out,float *xy){
 int nx=w/step,ny=h/step;
 if(min(nx,ny)<5)return 0;
 int ds=4/step;
 struct Cell {float v[8];};
 vector<Cell> cells(nx*ny);
 EACH(j,ny)EACH(i,nx){
   int l=min(i*step,w-4),t=min(j*step,h-4);
   float sum[3]={},sum2[3]={},gx=0,gy=0;
   EACH(y,4)EACH(x,4){
     auto p=im+((y+t)*w+x+l)*3;
     EACH(c,3){sum[c]+=p[c];sum2[c]+=sq(p[c]);}
     if(y)gy+=abs(int(p[0])-p[-3*w]);
     if(x)gx+=abs(int(p[0])-p[-3]);
   }
   auto *z=cells[j*nx+i].v;
   EACH(c,3){float m=sum[c]*(1.f/16);float std=sqrtf(pos(sum2[c]*(1.f/16)-m*m));
    z[c]=(m-128.f)*(c==0?.32f:1.55f);z[c+3]=(sqrtf(std+.25f)-1.f)*(c==0?7.5f:16.f);
   }
   z[6]=sqrtf(gx/12.f)*6.f;z[7]=sqrtf(gy/12.f)*6.f;
 }
 int n=0;
 for(int j=-ds*3/2;j<ny-ds*3/2-1;j++)for(int i=-ds*3/2;i<nx-ds*3/2-1;i++){
   float cx=i*step+8.f,cy=j*step+8.f;
   if(cx>=w||cy>=h)continue;
   float *z=out+n*128;
   EACH(a,4)EACH(b,4){
    int u=min(nx-ds,max(0,i+ds*b)),v=min(ny-ds,max(0,j+ds*a));
    memcpy(z+8*(a*4+b),cells[v*nx+u].v,32);
   }
   // reduce influence of patch DC components on PCA ordering
   float mn[8]={};
   EACH(a,16)EACH(k,8)mn[k]+=z[a*8+k];
   EACH(a,16)EACH(k,8)z[a*8+k]-=mn[k]*(k==0?.035f:.022f);
   xy[2*n]=cx/w;xy[2*n+1]=cy/h;n++;
 }
 return n;
}
// Joint patch descriptor: contrast-insensitive contour orientations,
// responses at ridges/valleys, and local chroma
extern "C" int texture(int w,int h,const unsigned char *im,int step,float *out,float *xy){
 int nx=w/step,ny=h/step;
 if(min(nx,ny)<5)return 0;
 int ds=4/step;
 struct Cell {float v[10]={};float total=0;};
 vector<Cell> cells(nx*ny);
 for(int y=1;y<h-1;y++)for(int x=1;x<w-1;x++){
   auto q=im+(y*w+x)*3;
   float dx=float(q[3])-q[-3],dy=float(q[3*w])-q[-3*w];
   float u=abs(dx),v=abs(dy),a=sqrtf(dx*dx+dy*dy);
   float d=min(u,v)/(max(u,v)+1e-7f);
   // linear voting over 6 unsigned angle bins
   float f=d*(1.272f-.272f*d)*1.5f;
   if(u<v)f=3.f-f;
   if(dx*dy<0)f=6.f-f;
   int k=min(5,int(f)),j=k==5?0:k+1;
   float r=f-k;
   float lx=2*q[0]-q[-3]-q[3], ly=2*q[0]-q[-3*w]-q[3*w];
   float peak=max(lx,ly),valley=-min(lx,ly);
   float d1=pos(peak-.46f*a),d2=pos(valley-.46f*a);
   int l,t;
   if(ds==1){l=x/4;t=y/4;}else{l=x/2;t=y/2;}
   for(int iy=max(0,t-ds+1);iy<=t;iy++)for(int ix=max(0,l-ds+1);ix<=l;ix++){
      auto &c=cells[iy*nx+ix];auto b=c.v;
      b[k]+=(1-r)*a;b[j]+=r*a;
      b[6]+=d1;b[7]+=d2;
      b[8]+=q[1]-128;b[9]+=q[2]-128;
      c.total+=a+.65f*(d1+d2);
   }
 }
 for(auto &z:cells){
    EACH(k,8)z.v[k]=sqrtf(z.v[k]);
    z.v[6]*=1.15f;z.v[7]*=1.15f;
    z.v[8]*=.00021f;z.v[9]*=.00021f;
 }
 int n=0;
 for(int j=-ds*3/2;j<ny-ds*3/2-1;j++)for(int i=-ds*3/2;i<nx-ds*3/2-1;i++){
   float cx=i*step+8.f,cy=j*step+8.f;
   if(cx>=w||cy>=h)continue;
   float *z=out+n*160;
   float norm=0,m1=0,m2=0;
   EACH(a,4)EACH(b,4){
    int u=min(nx-ds,max(0,i+ds*b)),v=min(ny-ds,max(0,j+ds*a));
    auto &q=cells[v*nx+u];
    memcpy(z+10*(a*4+b),q.v,40);norm+=q.total;m1+=q.v[8];m2+=q.v[9];
   }
   float scale=1/sqrtf(norm+360.f);
   EACH(a,16){
    EACH(k,8)z[a*10+k]*=scale;
    z[a*10+8]-=m1*.03125f;z[a*10+9]-=m2*.03125f;
   }
   xy[2*n]=cx/w;xy[2*n+1]=cy/h;n++;
 }
 return n;
}
