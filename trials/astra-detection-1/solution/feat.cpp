// Dense local descriptors, integral Fisher vectors, warped HOG
#include <cmath>
#include <algorithm>
#include <vector>
#include <array>
#include <numeric>
#include <cstdint>
#include <cstring>
#include <immintrin.h>
using namespace std;
using Q=int8_t;
using byte_t=unsigned char;
extern "C" void cblas_sgemm(int,int,int,int,int,int,float,const float*,int,const float*,int,float,float*,int);
// row major y=x*w
static void product(int n,int m,int k,const float* x,const float* w,float* y){
    cblas_sgemm(101,111,111,n,m,k,1,x,k,w,m,0,y,m);
}
struct Grad {
 float r,ws,wh;
 int s,h;
 Grad()=default;
 Grad(int x,int y){
   r=sqrtf(x*x+y*y);
   float a=atan2f(y,x)*(1.f/(2*M_PI))+1;
   float b=8*a,c=18*a;
   s=int(b)%8;h=int(c)%18;ws=b-int(b);wh=c-int(c);
 }
};
static struct GradLookup {
  Grad g[512*512];
  GradLookup(){for(int y=-255;y<=255;y++)for(int x=-255;x<=255;x++)g[(y+256)*512+x+256]=Grad(x,y);}
} lookup;
struct Cell {
  float s[8],l[6],g[18];
};
static inline float sqr(float x){return x*x;}
// Image width and height are multiples of 4. Same lattice for the descriptors.
extern "C" void local(int w,int h,const byte_t* lab,float* sift,float* lcs,float* hog){
 int W=w/4,H=h/4;
 vector<Cell> a((W+2)*(H+2));
 for(int y=0;y<h;y++){
   int i=(y+2)/4;
   float cy=((y+2)%4+.5f)*.25f;
   for(int x=0;x<w;x++){
      int j=(x+2)/4;float cx=((x+2)%4+.5f)*.25f;
      auto p=lab+(y*w+x)*3;
      int dx=p[3*(x+1<w)]-p[-3*(x>0)],dy=p[3*w*(y+1<h)]-p[-3*w*(y>0)];
      auto gr=lookup.g[(dy+256)*512+dx+256];
      float mag=gr.r;
      auto update=[&](int k,float b){
         Cell &t=a[k];
         float v=mag*b;
         t.s[gr.s]+=v*(1-gr.ws); t.s[(gr.s+1)%8]+=v*gr.ws;
         t.g[gr.h]+=v*(1-gr.wh); t.g[(gr.h+1)%18]+=v*gr.wh;
         for(int c=0;c<3;c++){
            float u=int(p[c])-128;t.l[c]+=u*b;t.l[c+3]+=u*u*b;
         }
      };
      int k=i*(W+2)+j;
      update(k,(1-cx)*(1-cy));update(k+1,cx*(1-cy));
      update(k+W+2,(1-cx)*cy);update(k+W+3,cx*cy);
   }
 }
 vector<float> energy(a.size());
 for(int i=0;i<H;i++)for(int j=0;j<W;j++){
    int k=(i+1)*(W+2)+j+1;
    Cell& t=a[k];
    float mass=(i==0||i==H-1?3.5f:4)*(j==0||j==W-1?3.5f:4);
    for(int c=0;c<3;c++){
       t.l[c]/=mass;t.l[c+3]=sqrtf(max(0.f,t.l[c+3]/mass-sqr(t.l[c])));
    }
    float e=0;for(int c=0;c<9;c++) e+=sqr(t.g[c]+t.g[c+9]);energy[k]=e;
 }
 for(int i=0;i<H;i++)for(int j=0;j<W;j++){
    int pos=i*W+j,k=(i+1)*(W+2)+j+1;
    if(hog){
      auto &t=a[k];auto dst=hog+32*pos;
      float n[4];
      for(int d=0;d<4;d++){
         int z=(d&1)?1:-1,y=(d&2)?W+2:-W-2;
         n[d]=1.f/sqrtf(700.f+energy[k]+energy[k+z]+energy[k+y]+energy[k+z+y]);
      }
      for(int c=0;c<27;c++){
        float v=c<18?t.g[c]:t.g[c-18]+t.g[c-9];
        dst[c]=.5f*(min(.2f,n[0]*v)+min(.2f,n[1]*v)+min(.2f,n[2]*v)+min(.2f,n[3]*v))-(c<18?.081f:.141f);
      }
      dst[27]=min(.24f,sqrtf(sqrtf(energy[k]))*.021f)-.18f;
      dst[28]=t.l[0]*.0014f;dst[29]=t.l[1]*.005f;dst[30]=t.l[2]*.005f;dst[31]=0;
    }
 }
 // 4 x 4 local histograms and local color statistics
 for(int i=1,pos=0;i<H;i++)for(int j=1;j<W;j++,pos++){
    float *s=sift+128*pos,*l=lcs+96*pos;
    for(int r=0;r<4;r++)for(int c=0;c<4;c++){
      int y=clamp(i+r-2,0,H-1),x=clamp(j+c-2,0,W-1);
      auto &t=a[(y+1)*(W+2)+x+1];
      memcpy(s+(r*4+c)*8,t.s,8*sizeof(float));
      memcpy(l+(r*4+c)*6,t.l,6*sizeof(float));
    }
    float mass=100;for(int j=0;j<128;j++) mass+=s[j];
    mass=1/mass;
    for(int j=0;j<128;j++)s[j]=sqrtf(s[j]*mass);
 }
}

// Pool on a spatial grid. Model layout specified in feat.py
struct Accum {
 int nx,ny,d,k,dim;
 float *grid;
 const float *mu,*stdinv,*gamma;
 void prepare(const float* model,int d0,int n,const float* src,const int* idx){
     const float *proj=model, *offset=proj+d0*d, *A=offset+d,*bias=A+2*d*k;
     mu=bias+k;stdinv=mu+k*d;gamma=stdinv+k*d;
     constexpr int BLOCK=768;
     vector<float> buf(BLOCK*(d*3+k));
     float *x=buf.data(),*x2=x+BLOCK*d,*prob=x2+BLOCK*2*d;
     for(int i0=0;i0<n;i0+=BLOCK){
       int m=min(BLOCK,n-i0);
       product(m,d,d0,src+i0*d0,proj,x);
       for(int i=0;i<m;i++)for(int j=0;j<d;j++){
          float a=x[i*d+j]+offset[j];
          x2[2*i*d+j]=a;x2[2*i*d+d+j]=a*a;
       }
       product(m,k,2*d,x2,A,prob);
       for(int i=0;i<m;i++){
          auto p=prob+i*k;
          float vmax=-1.e30f;
          for(int j=0;j<k;j++){
             p[j]+=bias[j];vmax=max(vmax,p[j]);
          }
          int chosen[512],nq=0;float wgt[512],w=0;
          for(int j=0;j<k;j++)if(p[j]>vmax-4.3f){
             float v=expf(p[j]-vmax);
             chosen[nq]=j;wgt[nq++]=v;w+=v;
          }
          float inv=1.f/(w+1.e-12f);
          const float *xx=x2+2*i*d;
          float *pos=grid+(size_t)idx[i0+i]*dim;
          for(int g=0;g<nq;g++){
             int j=chosen[g];float *z=pos+2*d*j;
             float scale=gamma[j]*inv*wgt[g],second=scale*.70710678f;
             const float* a=mu+j*d,*b=stdinv+j*d;
             #pragma omp simd
             for(int m=0;m<d;m++){
                float r=(xx[m]-a[m])*b[m];
                z[m]+=r*scale;z[d+m]+=(r*r-1)*second;
             }
          }
       }
     }
 }
 void integral(){
   vector<float> tmp(dim);
   for(int i=1;i<ny;i++){
      fill(tmp.begin(),tmp.end(),0);
      for(int j=1;j<nx;j++){
         auto p=grid+(i*nx+j)*dim;
         #pragma omp simd
         for(int h=0;h<dim;h++){
            tmp[h]+=p[h];p[h]=p[h-nx*dim]+tmp[h];
         }
      }
   }
 }
};
static inline void quant(const float *p,int n,Q *out,float wt){
 float a=1.e-6f;
 #pragma omp simd reduction(+:a)
 for(int c=0;c<n;c++)a+=p[c]*p[c];
#if defined(__AVX512BW__)
 auto scale=_mm512_set1_ps(wt/sqrtf(a));
 for(int c=0;c<n;c+=16){
    auto x=_mm512_mul_ps(_mm512_loadu_ps(p+c),scale);
    _mm_storeu_si128((__m128i*)(out+c),_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(x)));
 }
#else
 float scale=wt/sqrtf(a);
 for(int c=0;c<n;c++)out[c]=int(nearbyintf(clamp(p[c]*scale,-128.f,127.f)));
#endif
}
#if defined(__AVX512F__)
using Block=__m512;
static inline __m512 power(__m512 a){
    auto x=_mm512_sqrt_ps(_mm512_abs_ps(a));
    return _mm512_or_ps(x,_mm512_and_ps(a,_mm512_castsi512_ps(_mm512_set1_epi32(0x80000000u))));
}
#define vec_add _mm512_add_ps
#define vec_sub _mm512_sub_ps
#define vec_loadu _mm512_loadu_ps
#define vec_storeu _mm512_storeu_ps
#else
struct Block {float v[16];};
static inline Block power(Block a){
    for(float &f:a.v)f=copysignf(sqrtf(fabsf(f)),f);
    return a;
}
static inline Block vec_add(Block a,Block b){for(int j=0;j<16;j++)a.v[j]+=b.v[j];return a;}
static inline Block vec_sub(Block a,Block b){for(int j=0;j<16;j++)a.v[j]-=b.v[j];return a;}
static inline Block vec_loadu(const float* x){Block b;memcpy(b.v,x,64);return b;}
static inline void vec_storeu(float* x,Block b){memcpy(x,b.v,64);}
#endif
struct Pool {
 const Accum& a;float* temp;
 const float* at(int x,int y)const{return a.grid+(y*a.nx+x)*a.dim;}
 // GMM components in reflection pairs. After the power map, average
 // with the reflected feature. Keep one of each pair of equal coordinates.
 void cell(int x,int y,int u,int v,float* z)const{
    auto tl=at(x,y),tr=at(u,y),bl=at(x,v),br=at(u,v);
    int d=a.d;
    for(int k=0;k<a.k;k+=2){
       for(int l=0;l<2*d;l+=16){
          int h=k*2*d+l;
          auto get=[&](int i){
             auto p=vec_sub(vec_loadu(br+i),vec_loadu(tr+i));
             auto q=vec_sub(vec_loadu(bl+i),vec_loadu(tl+i));
             return power(vec_sub(p,q));
          };
          auto x1=get(h),x2=get(h+2*d);
          auto f=(l>=d||l<d/2)?vec_add(x1,x2):vec_sub(x1,x2);
          vec_storeu(z+k*d+l,f);
       }
    }
 }
 void quad(int x,int y,int mx,int my,int r,int b,float* z)const{
    auto p=at(x,y),q=at(mx,y),s=at(r,y),t=at(x,my),u=at(mx,my),v=at(r,my),w=at(x,b),h=at(mx,b),m=at(r,b);
    int d=a.d;
    int block=a.dim;
    for(int k=0;k<a.k;k++)for(int l=0;l<2*d;l+=16){
       int i=k*2*d+l;
       auto get=[&](const float* c){return vec_loadu(c+i);};
       auto a1=vec_sub(get(t),get(p)),a2=vec_sub(get(u),get(q)),a3=vec_sub(get(v),get(s));
       auto b1=vec_sub(get(w),get(t)),b2=vec_sub(get(h),get(u)),b3=vec_sub(get(m),get(v));
       auto left=power(vec_sub(a2,a1)),right=power(vec_sub(a3,a2));
       auto left2=power(vec_sub(b2,b1)),right2=power(vec_sub(b3,b2));
       int j=i^(2*d); // d is power of two
       if(!(k&1)){
          vec_storeu(z+i,left);vec_storeu(z+block+i,left2);
          vec_storeu(z+j,right);vec_storeu(z+block+j,right2);
       }else{
          bool pos=(l>=d||l<d/2);
          auto combine=[&](float* dst,Block f,bool mirror){
            auto c=vec_loadu(dst);
            vec_storeu(dst,pos?vec_add(c,f):(mirror?vec_sub(c,f):vec_sub(f,c)));
          };
          combine(z+i,left,false);combine(z+j,right,true);
          combine(z+block+i,left2,false);combine(z+block+j,right2,true);
       }
    }
 }
 void apply(int x,int y,int r,int b,int mode,Q* out,const float* norm)const{
    int m=a.dim/2;
    cell(x,y,r,b,temp);quant(temp,m,out,norm[0]);
    if(mode>0){
      int mx=(x+r)/2,my=(y+b)/2;
      quad(x,y,mx,my,r,b,temp);quant(temp,4*m,out+m,norm[1]);
    }
    if(mode>1){
       int u=(y*2+b+1)/3,v=(y+b*2+1)/3;
       cell(x,y,r,u,temp);cell(x,u,r,v,temp+m);cell(x,v,r,b,temp+2*m);
       quant(temp,3*m,out+5*m,norm[2]);
    }
 }
};
extern "C" void fisher(int nx,int ny,int d0,int d,int k,const float*model,int n,const float*x,const int* idx,
                       int m,const int*boxes,int mode,Q*out,int stride,Q*image,const float*norm,float*grid){
   Accum a{nx,ny,d,k,d*k*2,grid};
   memset(grid,0,size_t(nx)*ny*a.dim*sizeof(float));
   a.prepare(model,d0,n,x,idx);
   a.integral();
   vector<float> tmp(2*a.dim);
   Pool pl{a,tmp.data()};
   if(image)pl.apply(0,0,nx-1,ny-1,2,image,norm);
   for(int i=0;i<m;i++){
      auto b=boxes+4*i;
      pl.apply(b[0],b[1],b[2],b[3],mode,out+size_t(stride)*i,norm);
   }
}

// Sample a scale pyramid at positions relative to the proposed object.
struct Hog {
  int W,H;const float* map;
  void get(float x,float y,float* z)const{
     if(x<-.5||y<-.5||x>W-.5||y>H-.5){memset(z,0,32*sizeof(float));z[31]=.35f;return;}
     x=clamp(x,0.f,W-1.f);y=clamp(y,0.f,H-1.f);
     int ix=min(int(x),W-2),iy=min(int(y),H-2);
     float rx=x-ix,ry=y-iy;
     auto p=map+(iy*W+ix)*32;
     for(int c=0;c<32;c++) z[c]=((1-rx)*p[c]+rx*p[c+32])*(1-ry)+((1-rx)*p[c+W*32]+rx*p[c+W*32+32])*ry;
  }
  void warp(float x,float y,float w,float h,int k,float* dst)const{
    for(int i=-1;i<=k;i++)for(int j=-1;j<k/2;j++){
        float a[32],b[32];
        float cy=y+h*(i+.5f)/k-.5f;
        get(x+w*(j+.5f)/k-.5f,cy,a);get(x+w*(k-j-.5f)/k-.5f,cy,b);
        constexpr int flip[32]={9,8,7,6,5,4,3,2,1,0,17,16,15,14,13,12,11,10,18,26,25,24,23,22,21,20,19,27,28,29,30,31};
        for(int c=0;c<32;c++)*dst++=a[c]+b[flip[c]];
    }
  }
};
extern "C" void hogpool(int levels,const int* wh,const float* maps,int n,const float* boxes,Q* out,int stride,float norm){
   vector<Hog> a;
   for(int l=0;l<levels;l++){
      int w=wh[2*l],h=wh[2*l+1];a.push_back({w,h,maps});maps+=w*h*32;
   }
   for(int i=0;i<n;i++){
     float temp[4096];int d=0;
     auto b=boxes+4*i;float x=b[0],y=b[1],w=b[2]-x,h=b[3]-y;
     for(int k:{10,6}){
        float best=1.e9f;int l=0;
        for(int j=0;j<levels;j++){
           float g=w*h*a[j].W*a[j].H/(k*k);
           float v=max(g,1.f/g);if(v<best){best=v;l=j;}
        }
        auto &r=a[l];r.warp(x*r.W,y*r.H,w*r.W,h*r.H,k,temp+d);
        d+=(k+2)*(k+2)*16;
     }
     quant(temp,d,out+size_t(stride)*i,norm);
   }
}
// Scale and aspect normalized sampling at three resolutions per region.
// For the second region descriptor. The input is a prefiltered Lab pyramid.
struct LabLevel {
 int w,h;const byte_t* p;
 // separable interpolation of a normalized window including a margin
 void sample(float x,float y,float rw,float rh,int n,byte_t*dst)const{
    int u=4*(n+3);
    float dx=w*rw/(n*4),dy=h*rh/(n*4);
    float l=x*w-.5f-5.5f*dx,t=y*h-.5f-5.5f*dy;
    int32_t ix[128];float rx[128];
    for(int j=0;j<u;j++){
       float g=clamp(l+j*dx,0.f,w-1.01f);ix[j]=3*int(g);rx[j]=g-int(g);
    }
    for(int i=0;i<u;i++){
       float g=clamp(t+i*dy,0.f,h-1.01f);auto a=p+int(g)*w*3;float v=g-int(g);
       for(int j=0;j<u;j++){
          auto b=a+ix[j];
          for(int k=0;k<3;k++){
             float s=b[k]+v*(b[k+w*3]-b[k]);float t=b[k+3]+v*(b[k+w*3+3]-b[k+3]);
             dst[(i*u+j)*3+k]=int(s+(t-s)*rx[j]+.5f);
          }
       }
    }
 }
};
static void directhog(int n,const float* x,float* dst){
    int w=n+3;
    constexpr int flip[32]={9,8,7,6,5,4,3,2,1,0,17,16,15,14,13,12,11,10,18,26,25,24,23,22,21,20,19,27,28,29,30,31};
    for(int i=0;i<w;i++)for(int j=0;j<=w/2;j++){
        auto a=x+(i*w+j)*32,b=x+(i*w+w-1-j)*32;
        for(int c=0;c<32;c++)*dst++=a[c]+b[flip[c]];
    }
}
extern "C" void warped(int nl,const int *wh,const byte_t*lab,int m,const float*rect,int nmodel,const int* cfg,const float* model,const float* norm,
                        int stride,Q* out){
    vector<LabLevel> images;
    for(int i=0;i<nl;i++){
       int w=wh[2*i],h=wh[2*i+1];images.push_back({w,h,lab});lab+=w*h*3;
    }
    constexpr int maxn=22;
    vector<byte_t> buf(3*(maxn+3)*(maxn+3)*16);
    vector<float> sift((maxn+2)*(maxn+2)*128),lcs((maxn+2)*(maxn+2)*96),hog((maxn+3)*(maxn+3)*32);
    vector<float> a(700*128),b(700*96);
    int hdim=5952;
    // only six cells needed for 2x2 and 3 stripes
    int idx[700],pos=0;
    for(int n:{18,12,8})for(int i=0;i<n;i++)for(int j=0;j<n;j++)idx[pos++]=(i*6+3)/n*3+4+(j>=n/2);
    int md=0;for(int h=0;h<nmodel;h++)md=max(md,2*cfg[h*4]*cfg[h*4+1]);
    vector<float> grid(md*21),tmp(md*2);
    for(int g=0;g<m;g++){
       auto pp=rect+4*g;float x=pp[0],y=pp[1],w=pp[2]-x,h=pp[3]-y;
       Q* z=out+(size_t)g*stride;
       float hh[5952];int hx=0;
       int top=0;
       for(int n:{18,12,8}){
          int u=4*(n+3),sel=0;
          // nearest suitable antialiasing scale
          for(int j=0;j<nl;j++)if(w*images[j].w*h*images[j].h>=16*n*n*.88f)sel=j;
          images[sel].sample(x,y,w,h,n,buf.data());
          local(u,u,buf.data(),sift.data(),lcs.data(),n<18?hog.data():nullptr);
          if(n<18){directhog(n,hog.data(),hh+hx);hx+=(n+3)*((n+4)/2)*32;}
          for(int j=0;j<n;j++){
             int i=(j+1)*(n+2)+1;
             memcpy(a.data()+top*128,sift.data()+i*128,n*128*sizeof(float));
             memcpy(b.data()+top*96,lcs.data()+i*96,n*96*sizeof(float));top+=n;
          }
       }
       for(int l=0;l<nmodel;l++){
          auto par=cfg+4*l;int d=par[0],k=par[1],mode=par[2];
          Accum acc{3,7,d,k,2*d*k,grid.data()};
          fill_n(grid.data(),21*acc.dim,0.f);
          int d0=(l==0?128:96);
          acc.prepare(model+par[3],d0,top,l==0?a.data():b.data(),idx);
          acc.integral();
          Pool pl{acc,tmp.data()};pl.apply(0,0,2,6,mode,z,norm+l*3);
          z+=d*k*(mode==2?8:mode==1?5:1);
       }
       quant(hh,hdim,z,norm[nmodel*3]);
    }
}

// A complementary description: soft gradient histograms in luminance
// and chroma, local ternary texture and pooled color moments.
struct Tc {
    float s[8],c[8],lb[20],m[6];
};
struct TextureLUT {
    int table[256];
    TextureLUT(){
       for(unsigned i=0;i<256;i++){
          unsigned j=i^((i>>1)|((i&1)<<7));
          table[i]=__builtin_popcount(j)>2?9:__builtin_popcount(i);
       }
    }
};
static TextureLUT tex;
extern "C" void auxiliary(int w,int h,const byte_t* lab,float* sift,float* color){
 int W=w/4,H=h/4;
 vector<Tc> a((W+2)*(H+2));
 for(int y=0;y<h;y++){
   int i=(y+2)/4;float cy=((y+2)%4+.5f)*.25f;
   for(int x=0;x<w;x++){
      int j=(x+2)/4;float cx=((x+2)%4+.5f)*.25f;
      auto p=lab+(y*w+x)*3;
      int l=-3*(x>0),r=3*(x+1<w),u=-3*w*(y>0),b=3*w*(y+1<h);
      int dx=p[r]-p[l],dy=p[b]-p[u];
      int ax=p[r+1]-p[l+1],ay=p[b+1]-p[u+1],bx=p[r+2]-p[l+2],by=p[b+2]-p[u+2];
      if(ax*ax+ay*ay<bx*bx+by*by){ax=bx;ay=by;}
      auto ang=[](int x,int y){return lookup.g[(y+256)*512+x+256];};
      Grad g=ang(dx,dy),ch=ang(ax,ay);
      float cm=max(ch.r-1.f,0.f);
      if(cm*1.3f>g.r)g=ch;
      auto put=[&](Tc&t,float wt){
         float f=g.r*wt,e=cm*wt;
         t.s[g.s]+=f*(1-g.ws);t.s[(g.s+1)%8]+=f*g.ws;
         t.c[ch.s]+=e*(1-ch.ws);t.c[(ch.s+1)%8]+=e*ch.ws;
      };
      int k=i*(W+2)+j;
      put(a[k],(1-cx)*(1-cy));put(a[k+1],cx*(1-cy));
      put(a[k+W+2],(1-cx)*cy);put(a[k+W+3],cx*cy);
      auto &t=a[(y/4+1)*(W+2)+x/4+1];
      for(int c=0;c<3;c++){
          float f=int(p[c])-128;t.m[c]+=f;t.m[c+3]+=f*f;
      }
      int v=p[0];
      const int z[8]={l+u,u,u+r,r,r+b,b,b+l,l};
      int pos=0,neg=0;
      #pragma GCC unroll 8
      for(int h=0;h<8;h++){
         int diff=p[z[h]]-v;
         pos|=(diff>3)<<h;neg|=(diff< -3)<<h;
      }
      t.lb[tex.table[pos]]+=1.f;t.lb[10+tex.table[neg]]+=1.f;
   }
 }
 for(int i=1,pos=0;i<H;i++)for(int j=1;j<W;j++,pos++){
    float *s=sift+208*pos,*c=color+152*pos;
    for(int q=0;q<4;q++){
       float h[20]={},m[6]={};
       for(int v=0;v<4;v++){
          int u=q/2*2+v/2,l=q%2*2+v%2;
          int y=clamp(i+u-2,0,H-1),x=clamp(j+l-2,0,W-1);
          auto &t=a[(y+1)*(W+2)+x+1];int o=(u*4+l)*8;
          memcpy(s+o,t.s,8*sizeof(float));memcpy(c+o,t.c,8*sizeof(float));
          for(int i=0;i<20;i++)h[i]+=t.lb[i];
          for(int i=0;i<6;i++)m[i]+=t.m[i];
       }
       for(int i=0;i<20;i++)s[128+q*20+i]=sqrtf(h[i])*.021f;
       for(int i=0;i<3;i++){
          float v=m[i]/64;
          c[128+6*q+i]=v*(i==0?.0012f:.006f);
          c[128+6*q+i+3]=sqrtf(max(0.f,m[i+3]/64-v*v))*(i==0?.004f:.013f);
       }
    }
    float ms=60,mc=75;
    for(int j=0;j<128;j++){ms+=s[j];mc+=c[j];}
    ms=1/ms;mc=1/mc;
    for(int j=0;j<128;j++){s[j]=sqrtf(s[j]*ms);c[j]=sqrtf(c[j]*mc);}
 }
}
