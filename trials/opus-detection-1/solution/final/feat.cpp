// Dense local descriptors, Gaussian-mixture Fisher statistics and window pooling.
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdint>
#include <cstdlib>
#include <algorithm>
#include <immintrin.h>
using namespace std;
typedef vector<float> vf;
struct ABuf { float*p=nullptr; size_t n=0; void need(size_t m){ if(m>n){ free(p); n=m+m/4+64; p=(float*)aligned_alloc(64,((n*4+127)/64)*64);} } ~ABuf(){free(p);} };

template<int R,int Z> static inline __attribute__((always_inline)) void kern(const float*A,int lda,const float*B,int ldb,int p,float*C,int ldc,bool add){
  __m512 c[R][Z];
  #pragma GCC unroll 16
  for(int r=0;r<R;r++)
    #pragma GCC unroll 4
    for(int z=0;z<Z;z++)c[r][z]=add?_mm512_loadu_ps(C+r*ldc+16*z):_mm512_setzero_ps();
  for(int k=0;k<p;k++){ __m512 b[Z];
    #pragma GCC unroll 4
    for(int z=0;z<Z;z++)b[z]=_mm512_loadu_ps(B+(size_t)k*ldb+16*z);
    #pragma GCC unroll 16
    for(int r=0;r<R;r++){ __m512 a=_mm512_set1_ps(A[(size_t)r*lda+k]);
      #pragma GCC unroll 4
      for(int z=0;z<Z;z++)c[r][z]=_mm512_fmadd_ps(a,b[z],c[r][z]); } }
  #pragma GCC unroll 16
  for(int r=0;r<R;r++)
    #pragma GCC unroll 4
    for(int z=0;z<Z;z++)_mm512_storeu_ps(C+r*ldc+16*z,c[r][z]);
}
template<int Z,int RR> static void gemm_z(const float*A,int n,int lda,const float*B,int ldb,int p,float*C,int ldc,bool add){
  int i=0; for(;i+RR<=n;i+=RR) kern<RR,Z>(A+(size_t)i*lda,lda,B,ldb,p,C+(size_t)i*ldc,ldc,add);
  for(;i<n;i++) kern<1,Z>(A+(size_t)i*lda,lda,B,ldb,p,C+(size_t)i*ldc,ldc,add);
}
// C[n x m] (+)= A[n x p] * B[p x m], m multiple of 16
static void gemm(const float*A,int n,int lda,const float*B,int ldb,int p,int m,float*C,int ldc,bool add){
  int j=0; while(j<m){ int z=(m-j)/16; if(z>=4){ gemm_z<4,5>(A,n,lda,B+j,ldb,p,C+j,ldc,add); j+=64; } else if(z==3){ gemm_z<3,8>(A,n,lda,B+j,ldb,p,C+j,ldc,add); j+=48; } else if(z==2){ gemm_z<2,12>(A,n,lda,B+j,ldb,p,C+j,ldc,add); j+=32; } else { gemm_z<1,16>(A,n,lda,B+j,ldb,p,C+j,ldc,add); j+=16; } }
}

struct TM { int raw,d,K; vf mean,proj/*raw x d*/,lin/*2d x K*/,cst,mu,isig,wsc; };
struct Model { int nt; TM t[4]; };
struct Entries { int d2,K; vector<int> st; ABuf x,y,val; vector<uint16_t> sp; int n; };
struct Feat { int H,W,nl; float patch[16]; int nt; Entries e[4]; int nseg; const float* labbox; int nlab[16]; vector<float> lbx; };

extern "C" void* model_new(int nt,const int* raw,const int* d,const int* K,const float* const* mean,const float* const* proj,const float* const* mu,const float* const* var,const float* const* w){
  Model*M=new Model; M->nt=nt; for(int i=0;i<nt;i++){ TM&t=M->t[i]; t.raw=raw[i];t.d=d[i];t.K=K[i]; int D=t.d,KK=t.K; t.mean.assign(mean[i],mean[i]+t.raw); t.proj.assign(proj[i],proj[i]+(size_t)t.raw*D);
    t.mu.assign(mu[i],mu[i]+KK*D); t.isig.resize(KK*D); t.lin.resize(2*D*KK); t.cst.resize(KK); t.wsc.resize(KK);
    for(int k=0;k<KK;k++){ float c=log(w[i][k]); for(int j=0;j<D;j++){ float v=var[i][k*D+j],m=mu[i][k*D+j]; t.isig[k*D+j]=1/sqrtf(v); c-=0.5f*log(v)+0.5f*m*m/v; t.lin[j*KK+k]=m/v; t.lin[(D+j)*KK+k]=-0.5f/v; } t.cst[k]=c; t.wsc[k]=1/sqrtf(w[i][k]); } }
  return M; }
extern "C" void model_free(void*m){ delete (Model*)m; }

static float OT[64][8]; static bool ot_init=false;
static void init_ot(){ if(ot_init) return; for(int i=0;i<64;i++){ float o=(i+0.5f)/8; int b=(int)o; float f=o-b; for(int j=0;j<8;j++) OT[i][j]=0; OT[i][b&7]+=1-f; OT[i][(b+1)&7]+=f; } ot_init=true; }

static void sift_cells(const float*g,int h,int w,int ch,int cw,vf&out){
  init_ot(); out.assign((size_t)(ch+2)*(cw+2)*8,0); vector<float> mag(w); vector<int> ob(w); vf rowacc((cw+3)*8);
  for(int y=0;y<ch*4;y++){
    const float*p=g+(size_t)y*w,*u=g+(size_t)max(0,y-1)*w,*d=g+(size_t)min(h-1,y+1)*w; int n=cw*4;
    float*mg=mag.data(); int*oo=ob.data();
    for(int x=0;x<n;x++){ int xl=x>0?x-1:0,xr=x+1<w?x+1:w-1; float dx=p[xr]-p[xl],dy=d[x]-u[x]; float ax=fabsf(dx),ay=fabsf(dy); float mx=max(ax,ay)+1e-9f,mn=min(ax,ay); float a=mn/mx,s=a*a; float r=((-0.0464964749f*s+0.15931422f)*s-0.327622764f)*s*a+a; r=ay>ax?1.57079637f-r:r; r=dx<0?3.14159265f-r:r; r=dy<0?6.2831853f-r:r; mg[x]=sqrtf(dx*dx+dy*dy)*0.5f; oo[x]=((int)(r*10.1859163f))&63; }
    memset(rowacc.data(),0,rowacc.size()*4); static const float wf[4]={0.625f,0.875f,0.125f,0.375f}; static const int co[4]={0,0,1,1};
    for(int x=0;x<n;x++){ int c=x/4+co[x&3]; float f=wf[x&3]; __m256 v=_mm256_mul_ps(_mm256_set1_ps(mg[x]),_mm256_loadu_ps(OT[oo[x]])); float*r=&rowacc[c*8]; _mm256_storeu_ps(r,_mm256_fmadd_ps(v,_mm256_set1_ps(1-f),_mm256_loadu_ps(r))); _mm256_storeu_ps(r+8,_mm256_fmadd_ps(v,_mm256_set1_ps(f),_mm256_loadu_ps(r+8))); }
    int cy=y/4+co[y&3]; float f=wf[y&3]; float*r0=&out[(size_t)cy*(cw+2)*8],*r1=r0+(cw+2)*8; for(int i=0;i<(cw+2)*8;i++){ r0[i]+=(1-f)*rowacc[i]; r1[i]+=f*rowacc[i]; }
  }
}
static void color_cells(const uint8_t*bgr,int h,int w,int ch,int cw,vf&out){
  out.assign((size_t)ch*cw*6,0);
  for(int cy=0;cy<ch;cy++) for(int cx=0;cx<cw;cx++){ float s[3]={0,0,0},q[3]={0,0,0}; for(int y=0;y<4;y++){ const uint8_t*p=bgr+((size_t)(cy*4+y)*w+cx*4)*3; for(int x=0;x<4;x++,p+=3){ float B=p[0],G=p[1],R=p[2]; float a=(R-G)*0.70710678f,b=(R+G-2*B)*0.40824829f,c=(R+G+B)*0.57735027f; s[0]+=a;s[1]+=b;s[2]+=c;q[0]+=a*a;q[1]+=b*b;q[2]+=c*c; } } float*o=&out[((size_t)cy*cw+cx)*6]; for(int c=0;c<3;c++){ float m=s[c]/16; o[c]=m; o[3+c]=sqrtf(max(0.f,q[c]/16-m*m)); } }
}
// raw descriptors for one level: type 0 SIFT(128), type 1 colour(96), type 2 joint not stored
static const float SIFT_EPS=150.f;
static void raw_desc(int type,const vf&cells,int ch,int cw,int i,int j,float*o){
  if(type==0){ float s=0; for(int a=0;a<4;a++){ const float*p=&cells[((size_t)(i+a+1)*(cw+2)+(j+1))*8]; memcpy(o+a*32,p,128); } for(int k=0;k<128;k++) s+=o[k]; s=1.0f/(s+SIFT_EPS); for(int k=0;k<128;k++) o[k]=sqrtf(o[k]*s); }
  else { for(int a=0;a<4;a++){ const float*p=&cells[((size_t)(i+a)*cw+j)*6]; for(int k=0;k<24;k++) o[a*24+k]=p[k]*(1.0f/64); } }
}
static void to_gray(const uint8_t*bgr,int n,vf&g){ g.resize(n); for(int i=0;i<n;i++) g[i]=0.114f*bgr[3*i]+0.587f*bgr[3*i+1]+0.299f*bgr[3*i+2]; }

// sample raw descriptors (for PCA / GMM fitting): picks every 'stride'-th descriptor
extern "C" int desc_sample(const uint8_t* bgr,int h,int w,int type,int stride,int off,float*out,int maxn){
  int ch=h/4,cw=w/4; if(ch<4||cw<4) return 0; vf g,c; if(type==0){ to_gray(bgr,h*w,g); sift_cells(g.data(),h,w,ch,cw,c);} else color_cells(bgr,h,w,ch,cw,c);
  int raw=type==0?128:96,n=0,cnt=off; for(int i=0;i+4<=ch;i++)for(int j=0;j+4<=cw;j++){ if(cnt--==0){ if(n<maxn) raw_desc(type,c,ch,cw,i,j,out+(size_t)n++*raw); cnt=stride-1; } } return n; }

extern "C" void* feat_new(const void*model,int H,int W,int nl,const uint8_t* const* lv,const int*lh,const int*lw,const uint16_t*labgrid,int gstep,const float*labbox,int nseg,const int*nlab){
  const Model&M=*(const Model*)model; Feat*F=new Feat; F->H=H;F->W=W;F->nl=nl;F->nt=M.nt; F->nseg=labgrid?nseg:0; int gh=(H+gstep-1)/gstep,gw=(W+gstep-1)/gstep;
  if(labgrid){ F->lbx.assign(labbox,labbox+(size_t)nseg*4096*4); for(int s=0;s<nseg;s++) F->nlab[s]=nlab[s]; }
  vector<vf> cs(nl),cc(nl); vf g; vector<int> chs(nl),cws(nl);
  for(int l=0;l<nl;l++){ int h=lh[l],w=lw[l]; chs[l]=h/4;cws[l]=w/4; F->patch[l]=16.0f*sqrtf((float)H*W/((float)h*w)); if(chs[l]<4||cws[l]<4) continue; for(int t=0;t<M.nt;t++){ if(M.t[t].raw==128){ to_gray(lv[l],h*w,g); sift_cells(g.data(),h,w,chs[l],cws[l],cs[l]); } else color_cells(lv[l],h,w,chs[l],cws[l],cc[l]); } }
  static thread_local ABuf Raw,P,Q,L; 
  for(int t=0;t<M.nt;t++){ const TM&T=M.t[t]; Entries&E=F->e[t]; int D=T.d,K=T.K; E.d2=2*D;E.K=K; struct En{int k,l;float g,x,y;int idx;}; static thread_local vector<En> en; en.clear();
    int tot=0; for(int l=0;l<nl;l++) if(chs[l]>=4&&cws[l]>=4) tot+=(chs[l]-3)*(cws[l]-3);
    P.need((size_t)tot*2*D); int base=0;
    for(int l=0;l<nl;l++){ int ch=chs[l],cw=cws[l]; if(ch<4||cw<4) continue; int n=(ch-3)*(cw-3); Raw.need((size_t)n*T.raw); int q=0; int ty=T.raw==128?0:1; const vf&c=ty==0?cs[l]:cc[l];
      for(int i=0;i+4<=ch;i++)for(int j=0;j+4<=cw;j++){ float*o=Raw.p+(size_t)q++*T.raw; raw_desc(ty,c,ch,cw,i,j,o); for(int k=0;k<T.raw;k++) o[k]-=T.mean[k]; }
      Q.need((size_t)n*D); gemm(Raw.p,n,T.raw,T.proj.data(),D,T.raw,D,Q.p,D,false);
      float*pp=P.p+(size_t)base*2*D; for(int i=0;i<n;i++){ float*a=pp+(size_t)i*2*D,*b=Q.p+(size_t)i*D; for(int j=0;j<D;j++){ a[j]=b[j]; a[D+j]=b[j]*b[j]; } }
      L.need((size_t)n*K); gemm(pp,n,2*D,T.lin.data(),K,2*D,K,L.p,K,false); float sx=(float)W/lw[l],sy=(float)H/lh[l];
      for(int i=0;i<n;i++){ const float*a=L.p+(size_t)i*K; int b1=-1,b2=-1; float m1=-1e30f,m2=-1e30f; for(int k=0;k<K;k++){ float v=a[k]+T.cst[k]; if(v>m1){ m2=m1;b2=b1;m1=v;b1=k; } else if(v>m2){ m2=v;b2=k; } }
        float r=exp(m2-m1); float g1=1/(1+r),g2=1-g1; float x=((i%(cw-3))+2)*4*sx-0.5f,y=((i/(cw-3))+2)*4*sy-0.5f; if(g2<0.1f){ en.push_back({b1,l,1.f,x,y,base+i}); } else { en.push_back({b1,l,g1,x,y,base+i}); en.push_back({b2,l,g2,x,y,base+i}); } }
      base+=n; }
    int n=en.size(); E.n=n; E.st.assign(K*nl+1,0); for(auto&e:en) E.st[e.k*nl+e.l+1]++; for(int i=0;i<K*nl;i++) E.st[i+1]+=E.st[i]; vector<int> pos(E.st.begin(),E.st.end()-1);
    E.x.need(n+16);E.y.need(n+16);E.val.need((size_t)n*2*D+16); if(F->nseg) E.sp.resize((size_t)n*F->nseg);
    for(auto&e:en){ int p=pos[e.k*nl+e.l]++; E.x.p[p]=e.x;E.y.p[p]=e.y; const float*a=P.p+(size_t)e.idx*2*D,*mu=&T.mu[e.k*D],*is=&T.isig[e.k*D]; float*v=E.val.p+(size_t)p*2*D; float s1=e.g*T.wsc[e.k],s2=s1*0.70710678f; for(int j=0;j<D;j++){ float u=(a[j]-mu[j])*is[j]; v[j]=u*s1; v[D+j]=(u*u-1)*s2; }
      if(F->nseg){ int gx=min(gw-1,max(0,(int)(e.x/gstep))),gy=min(gh-1,max(0,(int)(e.y/gstep))); for(int s=0;s<F->nseg;s++) E.sp[(size_t)p*F->nseg+s]=labgrid[((size_t)s*gh+gy)*gw+gx]; } }
  }
  return F; }
extern "C" void feat_free(void*f){ delete (Feat*)f; }

struct Opt { int G; float rmin,rmax,lpow,mw; int norm; float cw0; int maskcell; };
static inline int zpad(int d){ return (d+15)/16*16; }

// core: iterates over (type, word) blocks and hands a [nb x ncell x d2] signed-sqrt array to the visitor
template<class V> static void pool(const Feat&F,const float*box,int nb,const Opt&o,V&&vis,float*l1/*nb x nt x ncell*/){
  int G=o.G,gg=G*G,nc=gg+1+(o.maskcell?1:0); static thread_local ABuf A; vector<uint32_t> act(nb); vector<float> lwt((size_t)nb*F.nl);
  static thread_local vector<int> idx,cel; vector<uint8_t> ins; bool mask=(o.mw>0||o.maskcell)&&F.nseg>0; int ns=F.nseg;
  vf bx(nb*6);
  for(int b=0;b<nb;b++){ const float*w=box+4*b; float bw=w[2]-w[0]+1,bh=w[3]-w[1]+1,S=sqrtf(bw*bh); uint32_t m=0; int best=0; float bd=1e9; float mid=S*sqrtf(max(1e-3f,o.rmin)*o.rmax); for(int l=0;l<F.nl;l++){ float p=F.patch[l]; if(p>=o.rmin*S&&p<=o.rmax*S) m|=1u<<l; float d=fabsf(logf(p/mid)); if(d<bd){bd=d;best=l;} lwt[b*F.nl+l]=powf(p/16,o.lpow); } if(!m) m=1u<<best; act[b]=m; bx[b*6]=w[0]-0.5f;bx[b*6+1]=w[1]-0.5f;bx[b*6+2]=w[2]+0.5f;bx[b*6+3]=w[3]+0.5f;bx[b*6+4]=G/bw;bx[b*6+5]=G/bh; }
  if(mask){ ins.resize((size_t)nb*ns*4096); for(int b=0;b<nb;b++){ const float*w=box+4*b; for(int s=0;s<ns;s++){ const float*lb=&F.lbx[(size_t)s*4096*4]; uint8_t*q=&ins[((size_t)b*ns+s)*4096]; int n=F.nlab[s]; for(int i=0;i<n;i++) q[i]=(lb[4*i]>=w[0]-2.5f)&(lb[4*i+1]>=w[1]-2.5f)&(lb[4*i+2]<=w[2]+2.5f)&(lb[4*i+3]<=w[3]+2.5f); } } }
  for(int t=0;t<F.nt;t++){ const Entries&E=F.e[t]; int d2=E.d2,dz=d2/16; size_t sz=(size_t)nc*d2; A.need(sz*nb);
    for(int k=0;k<E.K;k++){ memset(A.p,0,sz*nb*4);
      for(int l=0;l<F.nl;l++){ int s=E.st[k*F.nl+l],e=E.st[k*F.nl+l+1]; if(s==e) continue; if((int)idx.size()<e-s+32){ idx.resize(e-s+64); cel.resize(e-s+64); }
        for(int b=0;b<nb;b++){ if(!(act[b]>>l&1)) continue; const float*w=&bx[b*6]; int m=0; __m512 x0=_mm512_set1_ps(w[0]),y0=_mm512_set1_ps(w[1]),x1=_mm512_set1_ps(w[2]),y1=_mm512_set1_ps(w[3]),sx=_mm512_set1_ps(w[4]),sy=_mm512_set1_ps(w[5]); __m512i vG=_mm512_set1_epi32(G),vg1=_mm512_set1_epi32(G-1);
          for(int i=s;i<e;i+=16){ __m512 X=_mm512_loadu_ps(E.x.p+i),Y=_mm512_loadu_ps(E.y.p+i); __mmask16 mk=e-i>=16?0xffff:(1u<<(e-i))-1; mk=_mm512_mask_cmp_ps_mask(mk,X,x0,_CMP_GE_OQ); mk=_mm512_mask_cmp_ps_mask(mk,X,x1,_CMP_LT_OQ); mk=_mm512_mask_cmp_ps_mask(mk,Y,y0,_CMP_GE_OQ); mk=_mm512_mask_cmp_ps_mask(mk,Y,y1,_CMP_LT_OQ); if(!mk) continue;
            __m512i cx=_mm512_min_epi32(vg1,_mm512_cvttps_epi32(_mm512_mul_ps(_mm512_sub_ps(X,x0),sx))),cy=_mm512_min_epi32(vg1,_mm512_cvttps_epi32(_mm512_mul_ps(_mm512_sub_ps(Y,y0),sy))); __m512i c=_mm512_add_epi32(_mm512_mullo_epi32(cy,vG),cx);
            __m512i id=_mm512_add_epi32(_mm512_set1_epi32(i),_mm512_set_epi32(15,14,13,12,11,10,9,8,7,6,5,4,3,2,1,0)); _mm512_storeu_si512(&idx[m],_mm512_maskz_compress_epi32(mk,id)); _mm512_storeu_si512(&cel[m],_mm512_maskz_compress_epi32(mk,c)); m+=__builtin_popcount(mk); }
          float*Ab=A.p+sz*b; float lw=lwt[b*F.nl+l]; const uint8_t*in=mask?&ins[(size_t)b*ns*4096]:nullptr;
          for(int q=0;q<m;q++){ float wt=lw; const float*v=E.val.p+(size_t)idx[q]*d2; if(mask){ const uint16_t*sp=&E.sp[(size_t)idx[q]*ns]; int cn=0; for(int s2=0;s2<ns;s2++) cn+=in[s2*4096+sp[s2]]; float fr=(float)cn/ns; if(o.maskcell&&cn){ float*a=Ab+(size_t)(gg+1)*d2; __m512 ww=_mm512_set1_ps(lw*fr); for(int z=0;z<dz;z++) _mm512_storeu_ps(a+16*z,_mm512_fmadd_ps(ww,_mm512_loadu_ps(v+16*z),_mm512_loadu_ps(a+16*z))); } wt*=(1-o.mw)+o.mw*fr; if(wt==0) continue; }
            float*a=Ab+(size_t)cel[q]*d2; __m512 ww=_mm512_set1_ps(wt); for(int z=0;z<dz;z++) _mm512_storeu_ps(a+16*z,_mm512_fmadd_ps(ww,_mm512_loadu_ps(v+16*z),_mm512_loadu_ps(a+16*z))); }
        } }
      // whole-window cell, signed sqrt, L1 mass
      for(int b=0;b<nb;b++){ float*Ab=A.p+sz*b; float*gl=Ab+(size_t)gg*d2; for(int c=0;c<gg;c++){ const float*a=Ab+(size_t)c*d2; for(int j=0;j<d2;j++) gl[j]+=a[j]; }
        for(int c=0;c<nc;c++){ float*a=Ab+(size_t)c*d2; __m512 s=_mm512_setzero_ps(); __m512 sg=_mm512_set1_ps(-0.0f); for(int z=0;z<dz;z++){ __m512 v=_mm512_loadu_ps(a+16*z),av=_mm512_andnot_ps(sg,v); s=_mm512_add_ps(s,av); __mmask16 nz=_mm512_cmp_ps_mask(av,_mm512_set1_ps(1e-20f),_CMP_GT_OQ); __m512 r=_mm512_maskz_mul_ps(nz,v,_mm512_maskz_rsqrt14_ps(nz,av)); _mm512_storeu_ps(a+16*z,r); } l1[((size_t)b*F.nt+t)*nc+c]+=_mm512_reduce_add_ps(s); } }
      vis(t,k,A.p,nc,d2);
    } }
}
static int ncell(const Opt&o){ return o.G*o.G+1+(o.maskcell?1:0); }
// normalisation factors: norm 0 = per type L2; norm 1 = per type and per cell L2
static void factors(const float*l1,int nt,int nc,const Opt&o,const float*tw,float*fac){
  for(int t=0;t<nt;t++){ if(o.norm==0){ float s=1e-6f; for(int c=0;c<nc;c++) s+=l1[t*nc+c]; s=tw[t]/sqrtf(s); for(int c=0;c<nc;c++) fac[t*nc+c]=s; } else { float q=0; for(int c=0;c<nc;c++) q+=(c<o.G*o.G)?1:o.cw0; q=1/sqrtf(q); for(int c=0;c<nc;c++) fac[t*nc+c]=tw[t]*q*((c<o.G*o.G)?1:sqrtf(o.cw0))/sqrtf(l1[t*nc+c]+1e-3f); } } }
// normalised window vectors quantised to int8 with one scale per window
extern "C" void feat_encode(const void*f,const float*box,int nb,const Opt*o,const float*tw,int8_t*out,float*scl){
  const Feat&F=*(const Feat*)f; int nc=ncell(*o); size_t D=0; vector<size_t> off(F.nt); for(int t=0;t<F.nt;t++){ off[t]=D; D+=(size_t)F.e[t].K*nc*F.e[t].d2; }
  static thread_local ABuf V; vf l1,fac(F.nt*nc);
  for(int s=0;s<nb;s+=16){ int m=min(16,nb-s); V.need((size_t)m*D); l1.assign((size_t)m*F.nt*nc,0.f); pool(F,box+4*s,m,*o,[&](int t,int k,const float*A,int nc,int d2){ size_t sz=(size_t)nc*d2; for(int b=0;b<m;b++) memcpy(V.p+(size_t)b*D+off[t]+k*sz,A+sz*b,sz*4); },l1.data());
    for(int b=0;b<m;b++){ factors(&l1[(size_t)b*F.nt*nc],F.nt,nc,*o,tw,fac.data()); float*v=V.p+(size_t)b*D; __m512 mx=_mm512_setzero_ps(); for(int t=0;t<F.nt;t++){ int d2=F.e[t].d2; float*a=v+off[t]; for(int k=0;k<F.e[t].K;k++)for(int c=0;c<nc;c++){ __m512 g=_mm512_set1_ps(fac[t*nc+c]); for(int j=0;j<d2;j+=16,a+=16){ __m512 x=_mm512_mul_ps(g,_mm512_loadu_ps(a)); _mm512_storeu_ps(a,x); mx=_mm512_max_ps(mx,_mm512_abs_ps(x)); } } }
      float m1=_mm512_reduce_max_ps(mx)+1e-12f; scl[s+b]=m1/127.f; __m512 q=_mm512_set1_ps(127.f/m1); int8_t*O=out+(size_t)(s+b)*D; for(size_t j=0;j<D;j+=16) _mm_storeu_si128((__m128i*)(O+j),_mm512_cvtsepi32_epi8(_mm512_cvtps_epi32(_mm512_mul_ps(q,_mm512_loadu_ps(v+j))))); } } }
// W: D x C (C multiple of 16) in the same dimension order
extern "C" void feat_score(const void*f,const float*box,int nb,const Opt*o,const float*tw,const float*W,int Cn,float*out){
  const Feat&F=*(const Feat*)f; int nc=ncell(*o); size_t D=0; vector<size_t> off(F.nt); for(int t=0;t<F.nt;t++){ off[t]=D; D+=(size_t)F.e[t].K*nc*F.e[t].d2; }
  const int B=96; vf S((size_t)B*F.nt*nc*Cn),l1((size_t)B*F.nt*nc),fac(F.nt*nc);
  for(int s=0;s<nb;s+=B){ int m=min(B,nb-s); fill(S.begin(),S.end(),0.f); fill(l1.begin(),l1.end(),0.f);
    pool(F,box+4*s,m,*o,[&](int t,int k,const float*A,int nc,int d2){ size_t sz=(size_t)nc*d2; const float*Wk=W+(off[t]+k*sz)*Cn; for(int c=0;c<nc;c++) gemm(A+(size_t)c*d2,m,sz,Wk+(size_t)c*d2*Cn,Cn,d2,Cn,&S[((size_t)t*nc+c)*Cn],F.nt*nc*Cn,true); },l1.data());
    for(int b=0;b<m;b++){ factors(&l1[(size_t)b*F.nt*nc],F.nt,nc,*o,tw,fac.data()); float*O=out+(size_t)(s+b)*Cn; for(int j=0;j<Cn;j++)O[j]=0; for(int i=0;i<F.nt*nc;i++){ const float*q=&S[((size_t)b*F.nt*nc+i)*Cn]; float g=fac[i]; for(int j=0;j<Cn;j++) O[j]+=g*q[j]; } } } }
extern "C" void expand(const int8_t*X,const float*scl,int n,size_t D,size_t d0,size_t d1,float*out){ size_t w=d1-d0; for(int i=0;i<n;i++){ const int8_t*x=X+(size_t)i*D+d0; __m512 g=_mm512_set1_ps(scl[i]); float*O=out+(size_t)i*w; for(size_t j=0;j<w;j+=16) _mm512_storeu_ps(O+j,_mm512_mul_ps(g,_mm512_cvtepi32_ps(_mm512_cvtepi8_epi32(_mm_loadu_si128((const __m128i*)(x+j)))))); } }
static inline void dpk12(const uint8_t*const*a,const int8_t*const*b,int nz,int32_t*acc,int ld){
  __m512i sg=_mm512_set1_epi8((char)0x80); __m512i c0_0=_mm512_setzero_si512(),c0_1=_mm512_setzero_si512(),c0_2=_mm512_setzero_si512(),c0_3=_mm512_setzero_si512(),c0_4=_mm512_setzero_si512(),c0_5=_mm512_setzero_si512(),c0_6=_mm512_setzero_si512(),c0_7=_mm512_setzero_si512(),c0_8=_mm512_setzero_si512(),c0_9=_mm512_setzero_si512(),c0_10=_mm512_setzero_si512(),c0_11=_mm512_setzero_si512(),c1_0=_mm512_setzero_si512(),c1_1=_mm512_setzero_si512(),c1_2=_mm512_setzero_si512(),c1_3=_mm512_setzero_si512(),c1_4=_mm512_setzero_si512(),c1_5=_mm512_setzero_si512(),c1_6=_mm512_setzero_si512(),c1_7=_mm512_setzero_si512(),c1_8=_mm512_setzero_si512(),c1_9=_mm512_setzero_si512(),c1_10=_mm512_setzero_si512(),c1_11=_mm512_setzero_si512();
  const uint8_t*a0=a[0],*a1=a[1]; const int8_t *b0=b[0],*b1=b[1],*b2=b[2],*b3=b[3],*b4=b[4],*b5=b[5],*b6=b[6],*b7=b[7],*b8=b[8],*b9=b[9],*b10=b[10],*b11=b[11];
  for(int z=0;z<nz;z++){ size_t o=(size_t)z*64; __m512i u0=_mm512_xor_si512(sg,_mm512_loadu_si512(a0+o)),u1=_mm512_xor_si512(sg,_mm512_loadu_si512(a1+o)),y;
    y=_mm512_loadu_si512(b0+o); c0_0=_mm512_dpbusd_epi32(c0_0,u0,y); c1_0=_mm512_dpbusd_epi32(c1_0,u1,y);
    y=_mm512_loadu_si512(b1+o); c0_1=_mm512_dpbusd_epi32(c0_1,u0,y); c1_1=_mm512_dpbusd_epi32(c1_1,u1,y);
    y=_mm512_loadu_si512(b2+o); c0_2=_mm512_dpbusd_epi32(c0_2,u0,y); c1_2=_mm512_dpbusd_epi32(c1_2,u1,y);
    y=_mm512_loadu_si512(b3+o); c0_3=_mm512_dpbusd_epi32(c0_3,u0,y); c1_3=_mm512_dpbusd_epi32(c1_3,u1,y);
    y=_mm512_loadu_si512(b4+o); c0_4=_mm512_dpbusd_epi32(c0_4,u0,y); c1_4=_mm512_dpbusd_epi32(c1_4,u1,y);
    y=_mm512_loadu_si512(b5+o); c0_5=_mm512_dpbusd_epi32(c0_5,u0,y); c1_5=_mm512_dpbusd_epi32(c1_5,u1,y);
    y=_mm512_loadu_si512(b6+o); c0_6=_mm512_dpbusd_epi32(c0_6,u0,y); c1_6=_mm512_dpbusd_epi32(c1_6,u1,y);
    y=_mm512_loadu_si512(b7+o); c0_7=_mm512_dpbusd_epi32(c0_7,u0,y); c1_7=_mm512_dpbusd_epi32(c1_7,u1,y);
    y=_mm512_loadu_si512(b8+o); c0_8=_mm512_dpbusd_epi32(c0_8,u0,y); c1_8=_mm512_dpbusd_epi32(c1_8,u1,y);
    y=_mm512_loadu_si512(b9+o); c0_9=_mm512_dpbusd_epi32(c0_9,u0,y); c1_9=_mm512_dpbusd_epi32(c1_9,u1,y);
    y=_mm512_loadu_si512(b10+o); c0_10=_mm512_dpbusd_epi32(c0_10,u0,y); c1_10=_mm512_dpbusd_epi32(c1_10,u1,y);
    y=_mm512_loadu_si512(b11+o); c0_11=_mm512_dpbusd_epi32(c0_11,u0,y); c1_11=_mm512_dpbusd_epi32(c1_11,u1,y);
  }
  acc[0*ld+0]+=_mm512_reduce_add_epi32(c0_0);  acc[0*ld+1]+=_mm512_reduce_add_epi32(c0_1);  acc[0*ld+2]+=_mm512_reduce_add_epi32(c0_2);  acc[0*ld+3]+=_mm512_reduce_add_epi32(c0_3);  acc[0*ld+4]+=_mm512_reduce_add_epi32(c0_4);  acc[0*ld+5]+=_mm512_reduce_add_epi32(c0_5);  acc[0*ld+6]+=_mm512_reduce_add_epi32(c0_6);  acc[0*ld+7]+=_mm512_reduce_add_epi32(c0_7);  acc[0*ld+8]+=_mm512_reduce_add_epi32(c0_8);  acc[0*ld+9]+=_mm512_reduce_add_epi32(c0_9);  acc[0*ld+10]+=_mm512_reduce_add_epi32(c0_10);  acc[0*ld+11]+=_mm512_reduce_add_epi32(c0_11);  acc[1*ld+0]+=_mm512_reduce_add_epi32(c1_0);  acc[1*ld+1]+=_mm512_reduce_add_epi32(c1_1);  acc[1*ld+2]+=_mm512_reduce_add_epi32(c1_2);  acc[1*ld+3]+=_mm512_reduce_add_epi32(c1_3);  acc[1*ld+4]+=_mm512_reduce_add_epi32(c1_4);  acc[1*ld+5]+=_mm512_reduce_add_epi32(c1_5);  acc[1*ld+6]+=_mm512_reduce_add_epi32(c1_6);  acc[1*ld+7]+=_mm512_reduce_add_epi32(c1_7);  acc[1*ld+8]+=_mm512_reduce_add_epi32(c1_8);  acc[1*ld+9]+=_mm512_reduce_add_epi32(c1_9);  acc[1*ld+10]+=_mm512_reduce_add_epi32(c1_10);  acc[1*ld+11]+=_mm512_reduce_add_epi32(c1_11); }
// inner products of rows [a0,a1) of X with rows [b0,b1) of Y (int8, per-row scales), written to float K (row stride ldk)
extern "C" void dot_tile(const int8_t*X,const float*sx,const int8_t*Y,const float*sy,size_t D,int na,int nb,float*K,size_t ldk){
  vector<int32_t> acc((size_t)(na+1)*(nb+12),0); int ld=nb+12; vector<int64_t> sb(nb,0); const int CH=3072;
  for(int j=0;j<nb;j++){ const int8_t*y=Y+(size_t)j*D; __m512i s=_mm512_setzero_si512(),one=_mm512_set1_epi8(1); for(size_t d=0;d<D;d+=64) s=_mm512_dpbusd_epi32(s,one,_mm512_loadu_si512(y+d)); sb[j]=(int64_t)_mm512_reduce_add_epi32(s)*128; }
  for(size_t d=0;d<D;d+=CH){ int nz=(int)(min((size_t)CH,D-d)/64);
    for(int j=0;j<nb;j+=12){ const int8_t*b[12]; int r=min(12,nb-j); for(int q=0;q<12;q++) b[q]=Y+(size_t)(j+min(q,r-1))*D+d;
      for(int i=0;i<na;i+=2){ const uint8_t*a[2]={(const uint8_t*)X+(size_t)i*D+d,(const uint8_t*)X+(size_t)min(i+1,na-1)*D+d}; if(r==12) dpk12(a,b,nz,&acc[(size_t)i*ld+j],ld); else { int32_t t[24]={0}; dpk12(a,b,nz,t,12); for(int q=0;q<r;q++){ acc[(size_t)i*ld+j+q]+=t[q]; acc[(size_t)(i+1)*ld+j+q]+=t[12+q]; } } } } }
  for(int i=0;i<na;i++)for(int j=0;j<nb;j++) K[(size_t)i*ldk+j]=sx[i]*sy[j]*(float)((int64_t)acc[(size_t)i*ld+j]-sb[j]); }
// K <- exp(-g*(xx_i + yy_j - 2 K)) row-wise, for radial kernels
extern "C" void rbf_inplace(float*K,const float*xx,const float*yy,int n,int m,size_t ld,float g){ for(int i=0;i<n;i++){ float*k=K+(size_t)i*ld; float a=xx[i]; for(int j=0;j<m;j++){ float d=a+yy[j]-2*k[j]; k[j]=expf(-g*(d>0?d:0)); } } }
extern "C" int feat_count(const void*f,int t){ return ((const Feat*)f)->e[t].n; }
