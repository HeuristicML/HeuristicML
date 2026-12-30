#include <cstdio>
#include <cmath>
#include <cstdint>
#include <vector>
#include <algorithm>
using namespace std;

// Tri-linearly interpolated oriented gradient histograms
constexpr float pi = 3.14159265f;
struct HistEntry{int i,j; float a,b;};
struct Lut{
    HistEntry table[511][511];
    Lut(){
        for(int y=-255;y<=255;++y)for(int x=-255;x<=255;++x){
            float a=atan2f(y,x)*(4.f/pi); a+=8.f;
            int i=int(a); a-=i;
            float v=sqrtf(y*y+x*x);
            table[y+255][x+255]={i&7,(i+1)&7,(1-a)*v,a*v};
        }
    }
};
static const Lut lut;

struct Cells{
    int h,w,s,b,t,l;
    Cells(int H,int W,int S,int B=4):s(S),b(B){
        h=(H-2)/s-1; w=(W-2)/s-1;
        t=(H-(h+1)*s)/2; l=(W-(w+1)*s)/2;
    }
    int num(){return max(0,h-b+1)*max(0,w-b+1);}
    void position(float *d,int y,int x,int H,int W){
        d[0]=abs(2.f*(l+(x+0.5f*(b+1))*s)/W-1.f);
        d[1]=2.f*(t+(y+0.5f*(b+1))*s)/H-1.f;
        d[2]=logf(float(max(H,W))/200.f);
    }
    template<typename F> inline void each(F f){
        for(int i=0;i<=h;i++)for(int u=0;u<s;u++){
            int y=i*s+t+u; float dy=(u+0.5f)/s;
            for(int j=0;j<=w;j++)for(int v=0;v<s;v++){
                int x=j*s+l+v; float dx=(v+0.5f)/s;
                int a=i*(w+2)+j;
                f(y,x,a,(1-dy)*(1-dx),(1-dy)*dx,dy*(1-dx),dy*dx);
            }
        }
    }
};
extern "C" int gray(const uint8_t *im,int H,int W,int s,int flip,float *out){
    Cells c(H,W,s); if(!c.num())return 0;
    vector<float> pool((c.h+2)*(c.w+2)*8);
    c.each([&](int y,int x,int a,float p,float q,float r,float t){
        auto i=im+y*W+x;
        const auto &e=lut.table[255+i[W]-i[-W]][255+i[1]-i[-1]];
        float *v=&pool[a*8];
        v[e.i]+=p*e.a; v[e.j]+=p*e.b;
        v[8+e.i]+=q*e.a; v[8+e.j]+=q*e.b;
        v+=8*(c.w+2);
        v[e.i]+=r*e.a; v[e.j]+=r*e.b;
        v[8+e.i]+=t*e.a; v[8+e.j]+=t*e.b;
    });
    for(int i=0;i+4<=c.h;++i)for(int j=0;j+4<=c.w;++j){
        float sq=0;
        for(int y=0;y<4;y++)for(int x=0;x<4;x++){
            const float *v=&pool[8*((i+y+1)*(c.w+2)+j+x+1)];
            float f=(y==0||y==3?0.76f:1.f)*(x==0||x==3?0.76f:1.f);
            for(int k=0;k<8;++k){float val=v[k]*f; sq+=val*val;out[y*32+x*8+k]=val;}
        }
        float mx=0.2f*sqrtf(sq),mass=0;
        for(int k=0;k<128;++k){out[k]=min(out[k],mx);mass+=out[k];}
        float scale=1.f/(mass+1.2f*s*s);
        for(int k=0;k<128;++k)out[k]=sqrtf(out[k]*scale);
        c.position(out+128,i,j,H,W);
        out[131]=logf(1.f+mass/(12*s*s));
        if(flip){
            float *dest=out+132;
            for(int y=0;y<4;y++)for(int x=0;x<4;x++)for(int k=0;k<8;k++)
                dest[y*32+x*8+k]=out[y*32+(3-x)*8+((4-k)&7)];
            for(int k=128;k<132;k++)dest[k]=out[k];
            out+=132;
        }
        out+=132;
    }
    return c.num()*(flip+1);
}

// reduce moments over the sparse, truncated GMM posterior
extern "C" void acc(int n,int k,int d,const float *x,const float *q,int hard,float *count,float *first,float *second){
    vector<float> w(k);
    vector<int> idx(k);
    for(int i=0;i<n;++i,q+=k,x+=d){
        int best=0;
        float mx=q[0];
        for(int j=1;j<k;j++)mx=max(mx,q[j]);
        int m=0;
        float z=0;
        if(!hard){
            for(int j=0;j<k;++j)if(q[j]>mx-8.f){
                idx[m]=j;
                w[m]=expf(q[j]-mx);
                z+=w[m];
                m++;
            }
            z=1.f/z;
        }else{
            for(int j=0;j<k;j++)if(q[j]==mx){best=j;break;}
            m=1; w[0]=z=1; idx[0]=best;
        }
        for(int h=0;h<m;++h){
            int j=idx[h]; float p=w[h]*z;
            count[j]+=p;
            float *a=first+d*j,*b=second+d*j;
            for(int t=0;t<d;++t){a[t]+=p*x[t]; b[t]+=p*x[t]*x[t];}
        }
    }
}

// Lab, contrast, microtexture, and gradients
static inline int riu(int pattern){
    int t=(pattern<<1&255)|(pattern>>7);
    return __builtin_popcount(pattern^t)>2?9:__builtin_popcount(pattern);
}
extern "C" int color(const uint8_t *im,int H,int W,int s,int flip,float *out){
    Cells c(H,W,s,3);if(!c.num())return 0;
    constexpr int nb=3*2+8+10;
    vector<float> pool((c.h+2)*(c.w+2)*nb);
    int w=3*W;
    c.each([&](int y,int x,int a,float p,float q,float r,float t){
        auto i=im+y*w+x*3;
        float l=i[0]-128,A=i[1]-128,B=i[2]-128;
        const auto &e=lut.table[255+i[w]-i[-w]][255+i[3]-i[-3]];
        int pattern=0;
        for(int id:{-w-3,-w,-w+3,3,w+3,w,w-3,-3})
            pattern=(pattern<<1)+(i[id]>i[0]);
        int lb=14+riu(pattern);
        auto add=[&](int a,float f){
            float *z=&pool[a*nb];
            z[0]+=l*f; z[1]+=A*f; z[2]+=B*f;
            z[3]+=l*l*f; z[4]+=A*A*f; z[5]+=B*B*f;
            z[6+e.i]+=e.a*f; z[6+e.j]+=e.b*f;
            z[lb]+=f;
        };
        add(a,p); add(a+1,q);add(a+c.w+2,r);add(a+c.w+3,t);
    });
    for(int i=1;i<=c.h;i++)for(int j=1;j<=c.w;j++){
        float *v=&pool[nb*(i*(c.w+2)+j)];
        for(int k=0;k<6;k++)v[k]/=s*s;
        for(int k=0;k<3;k++)v[3+k]=logf(max(0.f,v[3+k]-v[k]*v[k])+2);
        float m=2*s*s;
        for(int k=6;k<14;++k)m+=v[k];
        for(int k=6;k<14;++k)v[k]=sqrtf(v[k]/m);
        for(int k=14;k<nb;++k)v[k]=sqrtf(v[k]);
    }
    for(int i=0;i+3<=c.h;++i)for(int j=0;j+3<=c.w;++j){
        for(int y=0;y<3;y++)for(int x=0;x<3;x++){
            const float *v=&pool[nb*((i+y+1)*(c.w+2)+j+x+1)];
            for(int k=0;k<nb;k++)out[(3*y+x)*nb+k]=v[k];
        }
        c.position(out+nb*9,i,j,H,W);
        if(flip){
            float *dest=out+nb*9+3;
            for(int y=0;y<3;y++)for(int x=0;x<3;x++)for(int k=0;k<nb;k++)
                dest[(3*y+x)*nb+k]=out[(3*y+2-x)*nb+((k>=6&&k<14)?6+((10-k)&7):k)];
            for(int k=9*nb;k<9*nb+3;k++)dest[k]=out[k];
            out+=nb*9+3;
        }
        out+=nb*9+3;
    }
    return c.num()*(flip+1);
}

extern "C" void hist(const uint8_t *lab,const uint8_t *hsv,int H,int W,float *out){
    // 3D soft color histograms; both HSV and Lab. include positions, textures, saliency
    constexpr int N1=24*4*5, N2=8*9*9, N=N1+N2;
    vector<float> energy(H*W),sum((H+1)*(W+1));
    for(int i=1;i<H-1;i++)for(int j=1;j<W-1;j++){
        auto p=lab+(i*W+j)*3;
        float a=p[3]-p[-3],b=p[W*3]-p[-W*3];
        energy[i*W+j]=sqrtf(a*a+b*b);
    }
    for(int i=0;i<H;i++){
        float t=0;
        for(int j=0;j<W;j++){
            t+=energy[i*W+j];
            sum[(i+1)*(W+1)+j+1]=sum[i*(W+1)+j+1]+t;
        }
    }
    float am=sum.back()/(W*H)+1;
    for(int i=0;i<H;i++)for(int j=0;j<W;j++){
        int u=i*W+j;
        int y1=max(0,i-6),y2=min(H,i+7),x1=max(0,j-6),x2=min(W,j+7);
        float E=(sum[y2*(W+1)+x2]-sum[y2*(W+1)+x1]-sum[y1*(W+1)+x2]+sum[y1*(W+1)+x1])/((x2-x1)*(y2-y1));
        float t=E/(am+E);
        float x=(2*j+1.f)/W-1.f,y=(2*i+1.f)/H-1.f;
        float center=expf(-2.7f*(x*x+y*y));
        float top=clamp(-y*1.5f,0.f,1.f),bot=clamp(y*1.5f,0.f,1.f);
        auto add=[&](int b,float z){
            out[b]+=z;out[N+b]+=z*center;
            out[2*N+b]+=z*(1-center);
            out[3*N+b]+=z*top;
            out[4*N+b]+=z*bot;
            out[5*N+b]+=z*t*t;
            out[6*N+b]+=z*(1-t)*(1-t);
            out[7*N+b]+=z*t*center;
        };
        auto v=lab+u*3, h=hsv+u*3;
        auto soft=[&](float a,float b,float d,int off,int r,int m,int n){
            int l=a,o=b,p=d;
            a-=l;b-=o;d-=p;
            for(int q=0;q<2;q++){
                int id=off+((l+q)%r)*m*n+o*n+p;
                float z=q?a:(1-a);
                add(id,z*(1-b)*(1-d)); add(id+1,z*(1-b)*d);
                add(id+n,z*b*(1-d)); add(id+n+1,z*b*d);
            }
        };
        soft(h[0]*(24.f/180.f),h[1]*(3.f/256.f),h[2]*(4.f/256.f),0,24,4,5);
        soft(v[0]*(7.f/256.f),clamp(4+(v[1]-128)/14.f,0.f,7.999f),clamp(4+(v[2]-128)/15.f,0.f,7.999f),N1,8,9,9);
    }
}

struct Lut12{
    HistEntry table[511][511];
    Lut12(){
        for(int y=-255;y<=255;++y)for(int x=-255;x<=255;++x){
            float a=atan2f(y,x)*(6.f/pi); a+=12.f;
            int i=int(a); a-=i;
            float v=sqrtf(y*y+x*x);
            table[y+255][x+255]={i%12,(i+1)%12,(1-a)*v,a*v};
        }
    }
};
static const Lut12 lut12;
extern "C" int hog(const uint8_t *im,int H,int W,int s,int flip,float *out){
    constexpr int b=6,nb=18,d=b*b*nb;
    Cells c(H,W,s,b); if(!c.num())return 0;
    int w=3*W,n=c.w+2;
    vector<float> pool((c.h+2)*n*nb);
    c.each([&](int y,int x,int a,float p,float q,float r,float t){
        auto i=im+y*w+3*x;
        int mx=-1,X=0,Y=0;
        for(int h=0;h<3;h++,i++){
            int xx=i[3]-i[-3],yy=i[w]-i[-w],mag=xx*xx+yy*yy;
            if(mag>mx){mx=mag;X=xx;Y=yy;}
        }
        const auto &e=lut12.table[255+Y][255+X];
        float *v=&pool[a*nb];
        v[e.i]+=p*e.a; v[e.j]+=p*e.b;
        v[nb+e.i]+=q*e.a; v[nb+e.j]+=q*e.b;
        v+=nb*n;
        v[e.i]+=r*e.a; v[e.j]+=r*e.b;
        v[nb+e.i]+=t*e.a; v[nb+e.j]+=t*e.b;
    });
    vector<float> energy((c.h+2)*n),normal(energy.size());
    for(int i=0;i<=c.h+1;i++)for(int j=0;j<n;j++){
        float *v=&pool[(i*n+j)*nb],t=0;
        for(int k=0;k<6;k++){
            v[k+12]=v[k]+v[k+6]; t+=v[k+12]*v[k+12];
        }
        energy[i*n+j]=t;
    }
    for(int i=0;i<=c.h;i++)for(int j=0;j<=c.w;j++){
        int p=i*n+j;
        normal[p]=1/sqrtf(energy[p]+energy[p+1]+energy[p+n]+energy[p+n+1]+18*s*s*s*s);
    }
    for(int i=1;i<=c.h;i++)for(int j=1;j<=c.w;j++){
        int p=i*n+j;
        float *v=&pool[p*nb];
        for(int k=0;k<nb;k++){
            float f=min(v[k]*normal[p-n-1],.23f)+min(v[k]*normal[p-n],.23f)+min(v[k]*normal[p-1],.23f)+min(v[k]*normal[p],.23f);
            v[k]=sqrtf(f)*.33f+f*.67f;
        }
    }
    for(int i=0;i+b<=c.h;++i)for(int j=0;j+b<=c.w;++j){
        float en=0;
        for(int y=0;y<b;y++)for(int x=0;x<b;x++){
            int p=(i+y+1)*n+j+x+1;float *a=out+(b*y+x)*nb;
            en+=energy[p];
            for(int k=0;k<nb;k++)a[k]=pool[p*nb+k];
        }
        c.position(out+d,i,j,H,W);
        out[d+3]=logf(1+en/(b*b*s*s*s*s));
        if(flip){
            float *dest=out+d+4;
            for(int y=0;y<b;y++)for(int x=0;x<b;x++){
                float *v=out+(b*y+b-1-x)*nb,*z=dest+(b*y+x)*nb;
                for(int k=0;k<12;k++)z[k]=v[(18-k)%12];
                for(int k=0;k<6;k++)z[k+12]=v[12+(6-k)%6];
            }
            for(int k=d;k<d+4;k++)dest[k]=out[k];
            out+=d+4;
        }
        out+=d+4;
    }
    return c.num()*(flip+1);
}
// local color statistics: hue-aware cell moments
extern "C" int lcs(const uint8_t *im,int H,int W,int s,int flip,float *out){
    constexpr int b=4,nb=12,d=b*b*nb;
    Cells c(H,W,s,b); if(!c.num())return 0;
    int w=3*W,n=c.w+2;
    vector<float> pool((c.h+2)*n*nb);
    c.each([&](int y,int x,int a,float p,float q,float r,float t){
        auto i=im+y*w+3*x;
        float v[nb];
        for(int h=0;h<3;h++){
            v[h]=i[h]-128.f;v[h+3]=v[h]*v[h];
        }
        float z=v[1]*v[1]+v[2]*v[2];
        float A=v[1],B=.8660254f*v[2],h=sqrtf(z+1.f);
        float f=1.f/sqrtf(15.f+h);
        // circular hue kernel (vary amplitude with chroma)
        for(int j=0;j<3;j++){
            float y=(j==0?A:(j==1?.5f*A+B:B-.5f*A));
            v[j+6]=f*max(y-.65f*h,0.f);v[j+9]=f*max(-y-.65f*h,0.f);
        }
        auto add=[&](int a,float f){
            float *z=&pool[a*nb];
            for(int j=0;j<nb;j++)z[j]+=v[j]*f;
        };
        add(a,p);add(a+1,q);add(a+n,r);add(a+n+1,t);
    });
    for(int i=1;i<=c.h;i++)for(int j=1;j<=c.w;j++){
        float *v=&pool[nb*(i*n+j)];
        for(int k=0;k<nb;k++)v[k]/=s*s;
        for(int k=0;k<3;k++)v[3+k]=sqrtf(sqrtf(max(0.f,v[3+k]-v[k]*v[k])+1.f));
        for(int k=6;k<12;k++)v[k]=sqrtf(v[k]+.005f);
    }
    for(int i=0;i+b<=c.h;++i)for(int j=0;j+b<=c.w;++j){
        for(int y=0;y<b;y++)for(int x=0;x<b;x++){
            int p=(i+y+1)*n+j+x+1;float *a=out+(b*y+x)*nb;
            for(int k=0;k<nb;k++)a[k]=pool[p*nb+k];
        }
        c.position(out+d,i,j,H,W);
        if(flip){
            float *dest=out+d+3;
            for(int y=0;y<b;y++)for(int x=0;x<b;x++){
                float *v=out+(b*y+b-1-x)*nb,*z=dest+(b*y+x)*nb;
                for(int k=0;k<nb;k++)z[k]=v[k];
            }
            for(int k=d;k<d+3;k++)dest[k]=out[k];
            out+=d+3;
        }
        out+=d+3;
    }
    return c.num()*(flip+1);
}

// opponent channel dense SIFT
extern "C" int opp(const uint8_t *im,int H,int W,int s,int flip,float *out){
    constexpr int b=4,nb=24,d=b*b*nb;
    Cells c(H,W,s,b); if(!c.num())return 0;
    int w=3*W,n=c.w+2;
    vector<float> pool((c.h+2)*n*nb);
    c.each([&](int y,int x,int a,float p,float q,float r,float t){
        auto i=im+y*w+3*x;
        for(int ch=0;ch<3;ch++,i++){
            const auto &e=lut.table[255+i[w]-i[-w]][255+i[3]-i[-3]];
            float *v=&pool[a*nb+8*ch];
            v[e.i]+=p*e.a; v[e.j]+=p*e.b;
            v[nb+e.i]+=q*e.a; v[nb+e.j]+=q*e.b;
            v+=nb*n;
            v[e.i]+=r*e.a; v[e.j]+=r*e.b;
            v[nb+e.i]+=t*e.a; v[nb+e.j]+=t*e.b;
        }
    });
    for(int i=0;i+b<=c.h;++i)for(int j=0;j+b<=c.w;++j){
        for(int ch=0;ch<3;ch++){
            float sq=0;float *des=out+128*ch;
            for(int y=0;y<b;y++)for(int x=0;x<b;x++){
                const float *v=&pool[nb*((i+y+1)*n+j+x+1)+8*ch];
                for(int k=0;k<8;++k){sq+=v[k]*v[k];des[y*32+x*8+k]=v[k];}
            }
            float mx=0.24f*sqrtf(sq),mass=0;
            for(int k=0;k<128;++k){des[k]=min(des[k],mx);mass+=des[k];}
            float scale=(ch==0?1.f:.55f)/(mass+14.f*s*s);
            for(int k=0;k<128;++k)des[k]=sqrtf(des[k]*scale);
            out[d+3+ch]=logf(1.f+mass/(8*s*s));
            if(flip){
                float *dest=des+d+6;
                for(int y=0;y<4;y++)for(int x=0;x<4;x++)for(int k=0;k<8;k++)
                    dest[y*32+x*8+k]=des[y*32+(3-x)*8+((4-k)&7)];
            }
        }
        c.position(out+d,i,j,H,W);
        if(flip){
            for(int k=0;k<6;k++)out[d+6+d+k]=out[d+k];
            out+=d+6;
        }
        out+=d+6;
    }
    return c.num()*(flip+1);
}
// Joint colour/shape descriptors on somewhat larger patches. HOG with
// partially contrast normalized bins, uniform LBP, Lab moments.
extern "C" int joint(const uint8_t *im,int H,int W,int s,int flip,float *out){
    constexpr int b=5,nb=20,d=b*b*nb;
    Cells c(H,W,s,b);if(!c.num())return 0;
    vector<float> pool((c.h+2)*(c.w+2)*nb);
    int w=3*W;
    c.each([&](int y,int x,int a,float p,float q,float r,float t){
        auto i=im+y*w+x*3;
        float l=i[0]-128,A=i[1]-128,B=i[2]-128;
        const auto &e=lut.table[255+i[w]-i[-w]][255+i[3]-i[-3]];
        int pattern=0;
        for(int id:{-w-3,-w,-w+3,3,w+3,w,w-3,-3})
            pattern=(pattern<<1)+(i[id]>i[0]);
        int v=riu(pattern);
        int lb=v==9?19:(14+min(v,8-v));
        auto add=[&](int a,float f){
            float *z=&pool[a*nb];
            z[0]+=l*f; z[1]+=A*f; z[2]+=B*f;
            z[3]+=l*l*f; z[4]+=A*A*f; z[5]+=B*B*f;
            z[6+e.i]+=e.a*f; z[6+e.j]+=e.b*f;
            z[lb]+=f;
        };
        add(a,p); add(a+1,q);add(a+c.w+2,r);add(a+c.w+3,t);
    });
    for(int i=1;i<=c.h;i++)for(int j=1;j<=c.w;j++){
        float *v=&pool[nb*(i*(c.w+2)+j)];
        for(int k=0;k<6;k++)v[k]/=s*s;
        for(int k=0;k<3;k++)v[3+k]=logf(max(0.f,v[3+k]-v[k]*v[k])+4);
        float m=5*s*s;
        for(int k=6;k<14;++k)m+=v[k];
        for(int k=6;k<14;++k)v[k]=sqrtf(v[k]/m);
        for(int k=14;k<20;++k)v[k]=sqrtf(v[k]+1);
    }
    for(int i=0;i+b<=c.h;++i)for(int j=0;j+b<=c.w;++j){
        for(int y=0;y<b;y++)for(int x=0;x<b;x++){
            const float *v=&pool[nb*((i+y+1)*(c.w+2)+j+x+1)];
            for(int k=0;k<nb;k++)out[(b*y+x)*nb+k]=v[k];
        }
        c.position(out+d,i,j,H,W);
        if(flip){
            float *dest=out+d+3;
            for(int y=0;y<b;y++)for(int x=0;x<b;x++)for(int k=0;k<nb;k++)
                dest[(b*y+x)*nb+k]=out[(b*y+b-1-x)*nb+((k>=6&&k<14)?6+((10-k)&7):k)];
            for(int k=d;k<d+3;k++)dest[k]=out[k];
            out+=d+3;
        }
        out+=d+3;
    }
    return c.num()*(flip+1);
}
// Gray/chromatic edge interactions with local color moments.
extern "C" int mixed(const uint8_t *im,int H,int W,int s,int flip,float *out){
    constexpr int b=4,nb=26,d=b*b*nb;
    Cells c(H,W,s,b);if(!c.num())return 0;
    vector<float> pool((c.h+2)*(c.w+2)*nb);
    int w=3*W;
    c.each([&](int y,int x,int a,float p,float q,float r,float t){
        auto i=im+y*w+x*3;
        float l=i[0]-128,A=i[1]-128,B=i[2]-128;
        const auto &e=lut.table[255+i[w]-i[-w]][255+i[3]-i[-3]];
        int X=0,Y=0,m=-1;
        for(int j=1;j<3;j++){
            int xx=i[j+3]-i[j-3],yy=i[j+w]-i[j-w],f=xx*xx+yy*yy;
            if(f>m){m=f;X=xx;Y=yy;}
        }
        const auto &h=lut.table[255+Y][255+X];
        float dx=i[3]+i[-3]-i[0]*2,dy=i[w]+i[-w]-i[0]*2;
        int id=22+((abs(dx)+abs(dy))>5)+2*(dx*dy>0);
        auto add=[&](int a,float f){
            float *z=&pool[a*nb];
            z[0]+=l*f; z[1]+=A*f; z[2]+=B*f;
            z[3]+=l*l*f; z[4]+=A*A*f; z[5]+=B*B*f;
            z[6+e.i]+=e.a*f; z[6+e.j]+=e.b*f;
            z[14+h.i]+=h.a*f; z[14+h.j]+=h.b*f;
            z[id]+=f;
        };
        add(a,p); add(a+1,q);add(a+c.w+2,r);add(a+c.w+3,t);
    });
    for(int i=1;i<=c.h;i++)for(int j=1;j<=c.w;j++){
        float *v=&pool[nb*(i*(c.w+2)+j)];
        for(int k=0;k<6;k++)v[k]/=s*s;
        for(int k=0;k<3;k++)v[3+k]=logf(max(0.f,v[3+k]-v[k]*v[k])+3);
        for(int t:{6,14}){
            float m=(t==6?6:2)*s*s;
            for(int k=t;k<t+8;++k)m+=v[k];
            for(int k=t;k<t+8;++k)v[k]=sqrtf(v[k]/m);
        }
        for(int k=22;k<nb;++k)v[k]=sqrtf(v[k]);
    }
    for(int i=0;i+b<=c.h;++i)for(int j=0;j+b<=c.w;++j){
        for(int y=0;y<b;y++)for(int x=0;x<b;x++){
            const float *v=&pool[nb*((i+y+1)*(c.w+2)+j+x+1)];
            for(int k=0;k<nb;k++)out[(b*y+x)*nb+k]=v[k];
        }
        c.position(out+d,i,j,H,W);
        if(flip){
            float *dest=out+d+3;
            for(int y=0;y<b;y++)for(int x=0;x<b;x++)for(int k=0;k<nb;k++){
                int orig=k;
                if(k>=6&&k<14)orig=6+((10-k)&7);
                if(k>=14&&k<22)orig=14+((18-k)&7);
                dest[(b*y+x)*nb+k]=out[(b*y+b-1-x)*nb+orig];
            }
            for(int k=d;k<d+3;k++)dest[k]=out[k];
            out+=d+3;
        }
        out+=d+3;
    }
    return c.num()*(flip+1);
}
