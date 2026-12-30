#include<bits/stdc++.h>
#include<immintrin.h>
using namespace std;
namespace shape{
constexpr int H=5;             // pixels per cell
constexpr int W=13*H+1;       // grid -2 .. 11 object 0..9
using u8=unsigned char;
struct Pix{float x[4];};
struct Cell {
    float c[4],grad[16],trunc;
    void add(Cell &src,float a){
        for(int j=0;j<4;j++)c[j]+=src.c[j]*a;
        for(int j=0;j<16;j++)grad[j]+=src.grad[j]*a;
        trunc+=src.trunc*a;
    }
};
struct LUT{
    struct Bin{int i,j;float p,q;};
    Bin ar[512*512];
    LUT(){
        for(int y=-255;y<=255;y++)for(int x=-255;x<=255;x++){
            float a=atan2f(y,x)*(8.f/M_PI)+16.f;int i=a;float f=a-i;
            float m=sqrtf(x*x+y*y);
            ar[(y+255)*512+x+255]={i&15,(i+1)&15,m*(1-f),m*f};
        }
    }
}lut;
struct Axis {
    int a[W];float f[W];
    void calc(float left,float right,int n){
        for(int i=0;i<W;i++){
            float q=left-.5f+(right-left)*((i-H*2)*(1.f/(H*9)));
            q=clamp(q,0.f,n-1.0001f);a[i]=min(int(q),n-2);f[i]=q-a[i];
        }
    }
};
using Row=float[22];
// Felzenszwalb style normalization, plus cues from colors and edge votes
template<int N>void feature(Cell* cells,float *sym,float* anti){
    float sq[N*N];
    for(int i=0;i<N*N;i++){
        float t=0;
        for(int k=0;k<8;k++){
            float u=cells[i].grad[k]+cells[i].grad[k+8];t+=u*u;
        }
        sq[i]=t;
    }
    float sum=0,suml=0;
    const int M=N-2;
    Row feature[M*M];
    for(int i=1;i<N-1;i++)for(int j=1;j<N-1;j++){
        const int p=i*N+j;
        auto &a=cells[p];float* r=feature[(i-1)*M+j-1];
        // average of the block normalizers
        float v=0;
        for(int t:{p,p-1,p-N,p-1-N})v+=.25f/sqrtf(sq[t]+sq[t+1]+sq[t+N]+sq[t+N+1]+6000.f);
        for(int k=0;k<8;k++){
            float x=a.grad[k]*v,y=a.grad[k+8]*v;
            r[k]=min(.222f,x+y);
            r[k+8]=(min(x,.242f)-min(y,.242f))*.59f;
        }
        r[16]=min(1.f,log1pf(.0035f*sqrtf(sq[p]))*.65f);
        r[17]=a.c[3]/(H*H);
        r[18]=a.c[0]/(H*H);
        r[19]=(a.c[1]/(H*H)-128);
        r[20]=(a.c[2]/(H*H)-128);
        r[21]=a.trunc/(H*H);
        sum+=r[16];suml+=r[18];
    }
    sum/=M*M;suml/=M*M;
    for(int t=0;t<M*M;t++){
        float *r=feature[t];r[16]=.33f*(r[16]-sum*.54f);
        r[17]=min(.28f,r[17]*.0036f);
        r[18]=.0012f*(r[18]-suml*.68f-40);
        r[19]=clamp(r[19]*.0036f,-.15f,.15f);r[20]=clamp(r[20]*.0033f,-.15f,.15f);
        r[21]*=.123f;
    }
    float scale=M==10?1.f:1.18f;
    for(int i=0;i<M;i++)for(int j=0;j<M/2;j++){
        float *l=feature[i*M+j],*r=feature[i*M+(M-1-j)];
        for(int k=0;k<22;k++){
            int c=k>=16?k:(k&8)+((-k)&7);
            float z=(k==8?-1:1)*r[c];
            *sym++=scale*(l[k]+z);
            *anti++=scale*(l[k]-z);
        }
    }
}
void describe(float *f,const u8* im,int w,int h,float left,float top,float right,float bottom){
    Axis X,Y;X.calc(left,right,w);Y.calc(top,bottom,h);
    Pix sample[W*W];
    // bilinear rectangular warp
    for(int j=0;j<W;j++){
        const u8 *row=im+Y.a[j]*w*4;
        float b=Y.f[j];
        for(int i=0;i<W;i++){
            auto p=row+X.a[i]*4,q=p+w*4;float a=X.f[i];
            for(int k=0;k<4;k++){
                float v=p[k]*(1-b)+q[k]*b,u=p[4+k]*(1-b)+q[4+k]*b;
                sample[j*W+i].x[k]=v+a*(u-v);
            }
        }
    }
    Cell cells[14*14]={};
    for(int j=1;j<W-1;j++){
        int y=j/H;float b=float(j%H)/H;
        for(int i=1;i<W-1;i++){
            auto p=sample+j*W+i;
            int x=i/H;float a=float(i%H)/H;
            int dx=0,dy=0;float best=-1;
            for(int c=0;c<3;c++){
                float x=p[1].x[c]-p[-1].x[c],y=p[W].x[c]-p[-W].x[c];
                float m=(x*x+y*y)*(c?2.13f:1.f);
                if(m>best){best=m;dx=lrintf(x);dy=lrintf(y);}
            }
            auto bin=lut.ar[(dy+255)*512+dx+255];
            float tr=(X.a[i]==0||X.a[i]>=w-2||Y.a[j]==0||Y.a[j]>=h-2);
            auto add=[&](Cell& t,float wt){
                t.grad[bin.i]+=bin.p*wt;t.grad[bin.j]+=bin.q*wt;
                for(int k=0;k<4;k++)t.c[k]+=p->x[k]*wt;
                t.trunc+=tr*wt;
            };
            auto z=cells+y*14+x;
            add(z[0],(1-a)*(1-b));add(z[1],a*(1-b));add(z[14],(1-a)*b);add(z[15],a*b);
        }
    }
    Cell fine[144];for(int i=0;i<12;i++)for(int j=0;j<12;j++)fine[i*12+j]=cells[(i+1)*14+j+1];
    feature<12>(fine,f,f+1536);
    Cell coarse[64]={};
    // second resolution, larger relative extent
    for(int i=0;i<14;i++)for(int j=0;j<14;j++){
        int u=i/2,v=j/2;
        for(int x=0;x<2;x++)for(int y=0;y<2;y++){
            float w=(y==i%2?.375f:.125f)*(x==j%2?.375f:.125f);
            coarse[(u+y)*8+v+x].add(cells[i*14+j],w);
        }
    }
    feature<8>(coarse,f+1100,f+1100+1536);
    for(int i=1496;i<1536;i++)f[i]=f[i+1536]=0;
}
}
extern "C" void gethog(int w,int h,int nimages,int *sizes,const unsigned char**ims,int n,float*boxes,float *out){
    for(int i=0;i<n;i++){
        auto b=boxes+i*4;float *f=out+i*3072;
        float dx=b[2]-b[0],dy=b[3]-b[1];
        float scale=sqrtf(dx*dy);
        int t=0;while(t+1<nimages && sizes[t*2+1]*scale>w*78)t++;
        float sx=float(sizes[t*2+1])/w,sy=float(sizes[t*2])/h;
        shape::describe(f,ims[t],sizes[t*2+1],sizes[t*2],b[0]*sx,b[1]*sy,b[2]*sx,b[3]*sy);
        float asp=logf(dx/dy);
        for(int j=0;j<24;j++){
            float d=(asp+.138f*(11.5f-j))/.255f;
            f[1496+j]=.78f*expf(-.5f*d*d);
        }
        for(int j=0;j<16;j++){
            float d=logf(scale/138.f)/.46f+.52f*(7.5f-j);
            f[1520+j]=.49f*expf(-.5f*d*d);
        }
    }
}
// fused product kernel on reflection-even and reflection-odd spaces.
// B blocks have 48 examples, each word holds 4 consecutive coordinates.
#if defined(__AVX512VNNI__)
extern "C" int fastdot(){return 1;}
namespace packed{
constexpr int DIM=3072,P=48,ROWS=8;
using b8=signed char;
extern "C" void pack(const b8 *x,int n,int* bias,b8* W){
    for(int j=0;j<n;j++){
        auto a=x+j*DIM;
        for(int u=0;u<2;u++){
            int s=0;
            for(int k=u*DIM/2;k<(u+1)*DIM/2;k++){
                s+=int(a[k]);
                W[j/P*DIM*P+k/4*P*4+(j%P)*4+k%4]=a[k];
            }
            bias[(j/P*2+u)*P+(j%P)]=-128*s;
        }
    }
}
// 8x48 int8 inner-product microkernel. Use one ZMM register per 16 outputs.
// Work in int32, including the exact correction for the unsigned shift of x.
__attribute__((noinline)) static void product(const b8 *x,const b8 *y,const int *bias,float* __restrict tmp){
    int it=DIM/8;
    asm volatile (
        "vmovdqu32 0(%[b]), %%zmm8\n\t"
        "vmovdqu32 64(%[b]), %%zmm9\n\t"
        "vmovdqu32 128(%[b]), %%zmm10\n\t"
        "vmovdqu32 0(%[b]), %%zmm11\n\t"
        "vmovdqu32 64(%[b]), %%zmm12\n\t"
        "vmovdqu32 128(%[b]), %%zmm13\n\t"
        "vmovdqu32 0(%[b]), %%zmm14\n\t"
        "vmovdqu32 64(%[b]), %%zmm15\n\t"
        "vmovdqu32 128(%[b]), %%zmm16\n\t"
        "vmovdqu32 0(%[b]), %%zmm17\n\t"
        "vmovdqu32 64(%[b]), %%zmm18\n\t"
        "vmovdqu32 128(%[b]), %%zmm19\n\t"
        "vmovdqu32 0(%[b]), %%zmm20\n\t"
        "vmovdqu32 64(%[b]), %%zmm21\n\t"
        "vmovdqu32 128(%[b]), %%zmm22\n\t"
        "vmovdqu32 0(%[b]), %%zmm23\n\t"
        "vmovdqu32 64(%[b]), %%zmm24\n\t"
        "vmovdqu32 128(%[b]), %%zmm25\n\t"
        "vmovdqu32 0(%[b]), %%zmm26\n\t"
        "vmovdqu32 64(%[b]), %%zmm27\n\t"
        "vmovdqu32 128(%[b]), %%zmm28\n\t"
        "vmovdqu32 0(%[b]), %%zmm29\n\t"
        "vmovdqu32 64(%[b]), %%zmm30\n\t"
        "vmovdqu32 128(%[b]), %%zmm31\n\t"
        ".p2align 5\n\t"
        "1:\n\t"
        "vmovdqu32 0(%[w]), %%zmm0\n\t"
        "vmovdqu32 64(%[w]), %%zmm1\n\t"
        "vmovdqu32 128(%[w]), %%zmm2\n\t"
        "vpbroadcastd 0(%[x]), %%zmm3\n\t"
        "vpdpbusd %%zmm0, %%zmm3, %%zmm8\n\t"
        "vpdpbusd %%zmm1, %%zmm3, %%zmm9\n\t"
        "vpdpbusd %%zmm2, %%zmm3, %%zmm10\n\t"
        "vpbroadcastd 3072(%[x]), %%zmm4\n\t"
        "vpdpbusd %%zmm0, %%zmm4, %%zmm11\n\t"
        "vpdpbusd %%zmm1, %%zmm4, %%zmm12\n\t"
        "vpdpbusd %%zmm2, %%zmm4, %%zmm13\n\t"
        "vpbroadcastd 6144(%[x]), %%zmm5\n\t"
        "vpdpbusd %%zmm0, %%zmm5, %%zmm14\n\t"
        "vpdpbusd %%zmm1, %%zmm5, %%zmm15\n\t"
        "vpdpbusd %%zmm2, %%zmm5, %%zmm16\n\t"
        "vpbroadcastd 9216(%[x]), %%zmm6\n\t"
        "vpdpbusd %%zmm0, %%zmm6, %%zmm17\n\t"
        "vpdpbusd %%zmm1, %%zmm6, %%zmm18\n\t"
        "vpdpbusd %%zmm2, %%zmm6, %%zmm19\n\t"
        "vpbroadcastd 12288(%[x]), %%zmm3\n\t"
        "vpdpbusd %%zmm0, %%zmm3, %%zmm20\n\t"
        "vpdpbusd %%zmm1, %%zmm3, %%zmm21\n\t"
        "vpdpbusd %%zmm2, %%zmm3, %%zmm22\n\t"
        "vpbroadcastd 15360(%[x]), %%zmm4\n\t"
        "vpdpbusd %%zmm0, %%zmm4, %%zmm23\n\t"
        "vpdpbusd %%zmm1, %%zmm4, %%zmm24\n\t"
        "vpdpbusd %%zmm2, %%zmm4, %%zmm25\n\t"
        "vpbroadcastd 18432(%[x]), %%zmm5\n\t"
        "vpdpbusd %%zmm0, %%zmm5, %%zmm26\n\t"
        "vpdpbusd %%zmm1, %%zmm5, %%zmm27\n\t"
        "vpdpbusd %%zmm2, %%zmm5, %%zmm28\n\t"
        "vpbroadcastd 21504(%[x]), %%zmm6\n\t"
        "vpdpbusd %%zmm0, %%zmm6, %%zmm29\n\t"
        "vpdpbusd %%zmm1, %%zmm6, %%zmm30\n\t"
        "vpdpbusd %%zmm2, %%zmm6, %%zmm31\n\t"
        "add $4,%[x]\n\t"
        "add $192,%[w]\n\t"
        "decl %[c]\n\t"
        "jnz 1b\n\t"
        "vcvtdq2ps %%zmm8, %%zmm8\n\t"
        "vmovups %%zmm8, 0(%[t])\n\t"
        "vcvtdq2ps %%zmm9, %%zmm9\n\t"
        "vmovups %%zmm9, 64(%[t])\n\t"
        "vcvtdq2ps %%zmm10, %%zmm10\n\t"
        "vmovups %%zmm10, 128(%[t])\n\t"
        "vcvtdq2ps %%zmm11, %%zmm11\n\t"
        "vmovups %%zmm11, 192(%[t])\n\t"
        "vcvtdq2ps %%zmm12, %%zmm12\n\t"
        "vmovups %%zmm12, 256(%[t])\n\t"
        "vcvtdq2ps %%zmm13, %%zmm13\n\t"
        "vmovups %%zmm13, 320(%[t])\n\t"
        "vcvtdq2ps %%zmm14, %%zmm14\n\t"
        "vmovups %%zmm14, 384(%[t])\n\t"
        "vcvtdq2ps %%zmm15, %%zmm15\n\t"
        "vmovups %%zmm15, 448(%[t])\n\t"
        "vcvtdq2ps %%zmm16, %%zmm16\n\t"
        "vmovups %%zmm16, 512(%[t])\n\t"
        "vcvtdq2ps %%zmm17, %%zmm17\n\t"
        "vmovups %%zmm17, 576(%[t])\n\t"
        "vcvtdq2ps %%zmm18, %%zmm18\n\t"
        "vmovups %%zmm18, 640(%[t])\n\t"
        "vcvtdq2ps %%zmm19, %%zmm19\n\t"
        "vmovups %%zmm19, 704(%[t])\n\t"
        "vcvtdq2ps %%zmm20, %%zmm20\n\t"
        "vmovups %%zmm20, 768(%[t])\n\t"
        "vcvtdq2ps %%zmm21, %%zmm21\n\t"
        "vmovups %%zmm21, 832(%[t])\n\t"
        "vcvtdq2ps %%zmm22, %%zmm22\n\t"
        "vmovups %%zmm22, 896(%[t])\n\t"
        "vcvtdq2ps %%zmm23, %%zmm23\n\t"
        "vmovups %%zmm23, 960(%[t])\n\t"
        "vcvtdq2ps %%zmm24, %%zmm24\n\t"
        "vmovups %%zmm24, 1024(%[t])\n\t"
        "vcvtdq2ps %%zmm25, %%zmm25\n\t"
        "vmovups %%zmm25, 1088(%[t])\n\t"
        "vcvtdq2ps %%zmm26, %%zmm26\n\t"
        "vmovups %%zmm26, 1152(%[t])\n\t"
        "vcvtdq2ps %%zmm27, %%zmm27\n\t"
        "vmovups %%zmm27, 1216(%[t])\n\t"
        "vcvtdq2ps %%zmm28, %%zmm28\n\t"
        "vmovups %%zmm28, 1280(%[t])\n\t"
        "vcvtdq2ps %%zmm29, %%zmm29\n\t"
        "vmovups %%zmm29, 1344(%[t])\n\t"
        "vcvtdq2ps %%zmm30, %%zmm30\n\t"
        "vmovups %%zmm30, 1408(%[t])\n\t"
        "vcvtdq2ps %%zmm31, %%zmm31\n\t"
        "vmovups %%zmm31, 1472(%[t])\n\t"
        : [x] "+&r"(x), [w] "+&r"(y), [c] "+&r"(it)
        : [b] "r"(bias), [t] "r"(tmp)
        : "memory", "cc",
        "zmm0", "zmm1", "zmm2", "zmm3", "zmm4", "zmm5", "zmm6", "zmm7", "zmm8", "zmm9", "zmm10", "zmm11", "zmm12", "zmm13", "zmm14", "zmm15", "zmm16", "zmm17", "zmm18", "zmm19", "zmm20", "zmm21", "zmm22", "zmm23", "zmm24", "zmm25", "zmm26", "zmm27", "zmm28", "zmm29", "zmm30", "zmm31");
}
static inline void tile(const b8* x,const b8* y,const int* bias,float* out,int stride){
    alignas(64) float sy[ROWS*P],an[ROWS*P];
    product(x,y,bias,sy);
    product(x+DIM/2,y+(DIM/2)*P,bias+P,an);
    for(int i=0;i<ROWS;i++)for(int k=0;k<P;k++){
        float u=sy[i*P+k]*(1.f/(1190*1190));
        float v=an[i*P+k]*(1.f/(1190*1190));
        // average of polynomial kernel with and without reflection
        out[i*stride+k]=.36f*u+.51f*(u*u+v*v)+.13f*u*(u*u+3*v*v);
    }
}
extern "C" void gram(int n,int m,const b8* A,const b8* W,const int* bias,float *out){
    // sizes rounded up by caller
    vector<b8> q(n*DIM);
    for(int i=0;i<n*DIM;i++)q[i]=A[i]^128;
    A=q.data();
    for(int j=0;j<m;j+=P)for(int i=0;i<n;i+=ROWS){
        tile(A+i*DIM,W+j*DIM,bias+2*j,out+i*m+j,m);
    }
}
}

#else
extern "C" int fastdot(){return 0;}
#endif
