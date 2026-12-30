#include <algorithm>
#include <cmath>
#include <vector>
#include <cassert>
using namespace std;
struct F2 { float x,y; };

// local peak from quadratic interpolation of a discrete match surface
static F2 peak(float *s, int p) {
    float ax=2*s[0]-s[1]-s[-1], ay=2*s[0]-s[p]-s[-p];
    float b=(s[1-p]+s[-1+p]-s[1+p]-s[-1-p])*.25f;
    float x=(s[1]-s[-1])*.5f, y=(s[p]-s[-p])*.5f;
    if(ax*ay<1.35f*b*b) b=0;
    float d=ax*ay-b*b+1.0e-10f;
    return {clamp((x*ay-y*b)/d,-.85f,.85f),clamp((y*ax-x*b)/d,-.85f,.85f)};
}

struct SI {
    int w;
    vector<double> a;
    SI(int side, const float* x, bool sq=false): w(side+1),a(w*w) {
        for(int y=0;y<side;y++) { double u=0;
            for(int i=0;i<side;i++) {float f=x[y*side+i]; u+=sq?f*f:f; a[(y+1)*w+i+1]=a[y*w+i+1]+u;}
        }
    }
    float operator()(int x, int y, int b) const {
        int t=y*w+x;
        return a[t]+a[t+b*w+b]-a[t+b]-a[t+b*w];
    }
};

// Exhaustive block matching, with weak spatial prior and subpixel refinement
template<int R>
void match2(int W, const float* x, const float* y, const float* prior, float* res,
                        int step,int rad,int limit,float penalty,float cc,float bias) {
    if constexpr (R>0) rad=R;
    SI sx(W,x),vx(W,x,true),sy(W,y),vy(W,y,true);
    const int b=rad*2,r=limit, p=2*r+1, n=W/step;
    const float inv=1.f/(b*b);
    float s[2500]; assert(p<=50);
    for(int j=0;j<n;j++)for(int i=0;i<n;i++) {
        int k=j*n+i;
        float u=prior[3*k],v=prior[3*k+1];
        int u0=roundf(u),v0=roundf(v);
        int x0=i*step+step/2-rad, y0=j*step+step/2-rad;
        int bx=clamp(x0,0,W-b),by=clamp(y0,0,W-b);
        int bdx=clamp(bx-u0,0,W-b),bdy=clamp(by-v0,0,W-b);
        // Compare full patches where feasible; reflect less certain matches near borders in confidence.
        float valid=clamp(1.f-(abs(bx-u0-bdx)+abs(by-v0-bdy))*1.f/b,0.f,1.f);
        bx=clamp(bdx+u0,0,W-b);by=clamp(bdy+v0,0,W-b);
        float best=-1.e10f,bc=0;
        int h=0;
        for(int a=-r;a<=r;a++)for(int l=-r;l<=r;l++) {
            int us=u0+l, vs=v0+a;
            int q=(a+r)*p+l+r;
            int ay=clamp(by-vs,0,W-b),ax=clamp(bx-us,0,W-b);
            int dx=ax+us,dy=ay+vs;
            if(dx<0||dy<0||dx>W-b||dy>W-b) { s[q]=-1; continue; }
            float xx=sx(dx,dy,b),yy=sy(ax,ay,b);
            float xx2=vx(dx,dy,b)-xx*xx*inv, yy2=vy(ax,ay,b)-yy*yy*inv;
            const float *pa=x+dy*W+dx, *pb=y+ay*W+ax;
            float dot=0;
            if constexpr(R>0){
                float sums[2*R]={};
                for(int e=0;e<2*R;e++) {
                    for(int f=0;f<2*R;f++) sums[f]+=pa[f]*pb[f];
                    pa+=W;pb+=W;
                }
                for(int f=0;f<2*R;f++) dot+=sums[f];
            } else {
                for(int e=0;e<b;e++) {
                    float t=0;
                    #pragma omp simd reduction(+:t)
                    for(int f=0;f<b;f++) t+=pa[f]*pb[f];
                    dot+=t;pa+=W;pb+=W;
                }
            }
            float c=(2*(dot-xx*yy*inv))/(xx2+yy2+cc*(b*b)+bias*(xx-yy)*(xx-yy)*inv);
            float d2=(us-u)*(us-u)+(vs-v)*(vs-v);
            s[q]=c-penalty*d2;
            if(s[q]>best){best=s[q];bc=c;h=q;}
        }
        int us=u0+h%p-r,vs=v0+h/p-r; F2 o{};
        if(abs(us-u0)<r && abs(vs-v0)<r) o=peak(s+h,p);
        else valid*=.5f;
        res[k*3]=us+o.x;res[k*3+1]=vs+o.y;res[k*3+2]=bc*valid;
    }
}

extern "C" void match(int W, const float* x, const float* y, const float* prior, float* res,
                        int step,int rad,int limit,float penalty,float cc,float bias) {
    switch(rad) {
    case 4: return match2<4>(W,x,y,prior,res,step,rad,limit,penalty,cc,bias);
    case 6: return match2<6>(W,x,y,prior,res,step,rad,limit,penalty,cc,bias);
    case 8: return match2<8>(W,x,y,prior,res,step,rad,limit,penalty,cc,bias);
    case 12: return match2<12>(W,x,y,prior,res,step,rad,limit,penalty,cc,bias);
    default: return match2<-1>(W,x,y,prior,res,step,rad,limit,penalty,cc,bias);
    }
}

// Forward rasterization with bilinear splatting
extern "C" void raster(int w,int C,const float* x,const F2* v,float t,float* dest){
    for(int y=0;y<w;y++)for(int l=0;l<w;l++) {
        int i=y*w+l;
        float u=v[i].x*t+l, r=v[i].y*t+y;
        int ix=floorf(u),iy=floorf(r);float dx=u-ix,dy=r-iy;
        if(ix<0 || ix>=w-1 || iy<0 || iy>=w-1)continue;
        int k=(iy*w+ix)*C;
        for(int j=0;j<C;j++) {
            float val=x[i*C+j];
            dest[k+j]+=val*(1-dx)*(1-dy);
            dest[k+j+C]+=val*dx*(1-dy);
            dest[k+j+w*C]+=val*(1-dx)*dy;
            dest[k+j+w*C+C]+=val*dx*dy;
        }
    }
}
