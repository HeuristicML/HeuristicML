// Fixed-grid gradient/colour layout descriptors for arbitrary windows via integral images.
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <algorithm>
#include <immintrin.h>
using namespace std;
struct Integ { int h2,w2; vector<int32_t> I; };
extern "C" void* integ_new(const uint8_t*bgr,int H,int W){
  Integ*T=new Integ; int h2=H/2,w2=W/2; T->h2=h2;T->w2=w2; int st=(w2+1)*16; T->I.assign((size_t)(h2+1)*st,0);
  vector<float> g((size_t)H*W); for(int i=0;i<H*W;i++) g[i]=0.114f*bgr[3*i]+0.587f*bgr[3*i+1]+0.299f*bgr[3*i+2];
  vector<int32_t> cell((size_t)w2*16); vector<float> mg(W),an(W);
  for(int cy=0;cy<h2;cy++){ memset(cell.data(),0,cell.size()*4);
    for(int k=0;k<2;k++){ int y=2*cy+k; const float*p=&g[(size_t)y*W],*u=&g[(size_t)max(0,y-1)*W],*d=&g[(size_t)min(H-1,y+1)*W]; const uint8_t*c=bgr+(size_t)y*W*3; int n=2*w2;
      for(int x=0;x<n;x++){ int xl=x>0?x-1:0,xr=x+1<W?x+1:W-1; float dx=p[xr]-p[xl],dy=d[x]-u[x]; float s=dy<0?-1.f:1.f; dx*=s;dy*=s; float ax=fabsf(dx); float mx=max(ax,dy)+1e-9f,mn=min(ax,dy); float a=mn/mx,q=a*a; float r=((-0.0464964749f*q+0.15931422f)*q-0.327622764f)*q*a+a; r=dy>ax?1.57079637f-r:r; r=dx<0?3.14159265f-r:r; mg[x]=sqrtf(dx*dx+dy*dy)*8.f; an[x]=r*(9.f/3.14159266f); }
      for(int x=0;x<n;x++){ int32_t*o=&cell[(size_t)(x>>1)*16]; int b=(int)an[x]; float f=an[x]-b; b=b>8?0:b; int b1=b==8?0:b+1; int m=(int)mg[x],m1=(int)(mg[x]*f); o[b]+=m-m1;o[b1]+=m1; int B=c[3*x],G=c[3*x+1],R=c[3*x+2]; int c1=(R-G+256)/2,c2=(R+G-2*B+512)/4,c3=(R+G+B)/3; o[9]+=c1;o[10]+=c2;o[11]+=c3;o[12]+=c1*c1;o[13]+=c2*c2;o[14]+=c3*c3;o[15]+=1; } }
    __m512i run=_mm512_setzero_si512(); int32_t*a=&T->I[(size_t)cy*st],*b=a+st; for(int x=0;x<w2;x++){ run=_mm512_add_epi32(run,_mm512_loadu_si512(&cell[(size_t)x*16])); _mm512_storeu_si512(b+(x+1)*16,_mm512_add_epi32(run,_mm512_loadu_si512(a+(x+1)*16))); } }
  return T; }
extern "C" void integ_free(void*p){ delete (Integ*)p; }
// out: nb x (G*G*24 + 16)
extern "C" void grid_desc(const void*p,int H,int W,const float*box,int nb,int G,float pad,float*out){
  const Integ&T=*(const Integ*)p; int st=(T.w2+1)*16; int D=G*G*24+16; vector<int> xa(G),xb(G),ya(G),yb(G); vector<float> S((size_t)G*G*16);
  for(int i=0;i<nb;i++){ const float*w=box+4*i; float bw=w[2]-w[0]+1,bh=w[3]-w[1]+1; float x0=w[0]-pad*bw,y0=w[1]-pad*bh,sw=bw*(1+2*pad)/G,sh=bh*(1+2*pad)/G;
    for(int g=0;g<G;g++){ int a=(int)lrintf((x0+g*sw)*0.5f),b=(int)lrintf((x0+(g+1)*sw)*0.5f); a=min(max(a,0),T.w2-1); b=min(max(b,a+1),T.w2); xa[g]=a*16;xb[g]=b*16; a=(int)lrintf((y0+g*sh)*0.5f);b=(int)lrintf((y0+(g+1)*sh)*0.5f); a=min(max(a,0),T.h2-1); b=min(max(b,a+1),T.h2); ya[g]=a;yb[g]=b; }
    float ew=0,aw=0; for(int gy=0;gy<G;gy++){ const int32_t*A=&T.I[(size_t)ya[gy]*st],*B=&T.I[(size_t)yb[gy]*st]; for(int gx=0;gx<G;gx++){ __m512i v=_mm512_sub_epi32(_mm512_add_epi32(_mm512_loadu_si512(B+xb[gx]),_mm512_loadu_si512(A+xa[gx])),_mm512_add_epi32(_mm512_loadu_si512(A+xb[gx]),_mm512_loadu_si512(B+xa[gx]))); __m512 f=_mm512_cvtepi32_ps(v); f=_mm512_mul_ps(f,_mm512_set1_ps(1.f/max(1,_mm512_cvtsi512_si32(_mm512_alignr_epi32(v,v,15))))); float*s=&S[((size_t)gy*G+gx)*16]; _mm512_storeu_ps(s,f); for(int k=0;k<9;k++) ew+=s[k]; } }
    ew=ew/(G*G); float*o=out+(size_t)i*D; float iw=1.f/(ew+8.f);
    for(int c=0;c<G*G;c++,o+=24){ const float*s=&S[(size_t)c*16]; float e=0; for(int k=0;k<9;k++) e+=s[k]; float ic=1.f/(e+16.f); for(int k=0;k<9;k++){ o[k]=sqrtf(s[k]*iw); o[9+k]=sqrtf(s[k]*ic); } for(int k=0;k<3;k++){ o[18+k]=(s[9+k]-128.f)*(1.f/64); o[21+k]=sqrtf(max(0.f,s[12+k]-s[9+k]*s[9+k]))*(1.f/32); } }
    float lw=logf(bw/W),lh=logf(bh/H); float cx=(w[0]+w[2])*0.5f/W-0.5f,cy=(w[1]+w[3])*0.5f/H-0.5f; float g[16]={1.f,lw,lh,lw*lw,lh*lh,lw*lh,cx*cx*4,cy*2,cy*cy*4,w[0]<=2?1.f:0.f,w[1]<=2?1.f:0.f,w[2]>=W-4?1.f:0.f,w[3]>=H-4?1.f:0.f,logf(ew+1)*0.25f,logf(bw*bh)*0.1f,fabsf(cx)*2}; memcpy(o,g,64); } }
