#pragma once
#include <algorithm>
#include <array>
#include <vector>
#include <cmath>
#include <cstring>
#include <cstdio>
using namespace std;
using u8=unsigned char;
constexpr int N=384, S=N*N;
struct V {
    float x,y;
    V operator+(V o)const{return {x+o.x,y+o.y};}
    V operator-(V o)const{return {x-o.x,y-o.y};}
    V operator*(float f)const{return {x*f,y*f};}
    V operator/(float f)const{return {x/f,y/f};}
    float sq()const{return x*x+y*y;}
};
inline float sq(float f){return f*f;}
inline float bound(float x,float a=0.f,float b=1.f){return max(a,min(b,x));}
constexpr int G=64, GS=N/G;
using Grid=array<V,G*G>;
using QGrid=array<float,G*G>;
constexpr int RAD=14, D=RAD*2+1,D2=D*D;
struct Measure {
    Grid v;
    QGrid q;
};
// Correlation surface of blocks at each grid centre (indexed by velocity).
// Use downsampled images a factor k apart for a k-frame difference.
struct Match {
    int n;
    vector<float> a,b;
    struct Integral {
        int n;
        vector<double> im;
        Integral(int n):n(n),im((n+1)*(n+1)){}
        void sum(const float *p,bool sqr){
            for(int i=0;i<n;i++){
                double *q=im.data()+i*(n+1);
                double row=0;
                for(int j=0;j<n;j++){
                    row+=sqr ? (*p)*(*p) : *p; p++;
                    q[n+2+j]=q[j+1]+row;
                }
            }
        }
    } wa,wb,aa,bb;
    int k;
    void init(vector<float>& f,const u8 *p){
        f.resize(n*n);
        for(int i=0;i<n;i++)for(int j=0;j<n;j++){
            int s=0;
            for(int y=i*k;y<(i+1)*k;y++)for(int x=j*k;x<(j+1)*k;x++)s+=p[y*N+x];
            f[i*n+j]=float(s)/(k*k);
        }
    }
    Match(const u8*in,int k):n(N/k),wa(n),wb(n),aa(n),bb(n),k(k){
        init(a,in+12*S);init(b,in+(12-k)*S);
        wa.sum(a.data(),false);wb.sum(b.data(),false);aa.sum(a.data(),true);bb.sum(b.data(),true);
    }
    template<int Num>
    void add(array<vector<float>,Num>&vol,const array<int,Num>&radius,const array<float,Num>&weight){
        // Accumulate on the lattice of all patch boundaries.
        constexpr int P=8, W=G+2*P;
        struct Table {
            double a[W][W];
            double get(int i,int j,int r)const{
                return a[i+r][j+r]+a[i-r][j-r]-a[i-r][j+r]-a[i+r][j-r];
            }
        } SA,SB,S2,AB;
        int step=GS/k;
        int off=(GS/2+k-1)/k;
        for(int dy=-RAD;dy<=RAD;dy++)for(int dx=-RAD;dx<=RAD;dx++){
            int y0=max(0,dy),y1=n+min(0,dy),x0=max(0,dx),x1=n+min(0,dx);
            int X[W],Y[W];
            for(int j=0;j<W;j++){
                X[j]=clamp((j-P)*step+off,x0,x1);
                Y[j]=clamp((j-P)*step+off,y0,y1);
            }
            for(int i=0;i<W;i++){
                int sa=Y[i]*(n+1),sb=(Y[i]-dy)*(n+1);
                for(int j=0;j<W;j++){
                    int u=sa+X[j],v=sb+(X[j]-dx);
                    SA.a[i][j]=wa.im[u];SB.a[i][j]=wb.im[v];
                    S2.a[i][j]=aa.im[u]+bb.im[v];
                }
                if(i==0){fill_n(AB.a[i],W,0.);continue;}
                // accumulate strip products and then take a prefix sum
                if(Y[i]==Y[i-1]){copy_n(AB.a[i-1],W,AB.a[i]);continue;}
                float acc[N];
                fill_n(acc,n,0.f);
                for(int y=Y[i-1];y<Y[i];y++){
                    const float* __restrict pa=a.data()+y*n;
                    const float* __restrict pb=b.data()+(y-dy)*n;
                    for(int x=x0;x<x1;x++)acc[x]+=pa[x]*pb[x-dx];
                }
                double running=0;
                AB.a[i][0]=0.;
                for(int j=1;j<W;j++){
                    for(int x=X[j-1];x<X[j];x++)running+=acc[x];
                    AB.a[i][j]=AB.a[i-1][j]+running;
                }
            }
            int vel=(dy+RAD)*D+dx+RAD;
            for(int s=0;s<Num;s++){
                float*__restrict c=vol[s].data()+vel*G*G;
                int r=radius[s]/GS;
                float inv=0.25f/sq(r*step);
                for(int i=P;i<G+P;i++){
                    for(int j=P;j<G+P;j++){
                        double count=(Y[i+r]-Y[i-r])*(X[j+r]-X[j-r]);
                        float area=count*inv;
                        double sa=SA.get(i,j,r),sb=SB.get(i,j,r),s2=S2.get(i,j,r);
                        double sab=AB.get(i,j,r);
                        double var=s2*count-(sa*sa+sb*sb),cov=sab*count-sa*sb;
                        float corr=2*cov/(var+count*count*24.+.04*(sa-sb)*(sa-sb)+.01);
                        c[(i-P)*G+j-P]+=weight[s]*corr*(area>=.12f?min(1.f,area*2.f):0.f);
                    }
                }
            }
        }
    }
};
Measure smooth(const Measure& x,float sigma){
    int r=min(G-1,int(sigma*2.8f));
    vector<float> wt(2*r+1);
    for(int d=-r;d<=r;d++)wt[d+r]=exp(-.5f*d*d/(sigma*sigma));
    Measure m;
    for(int i=0;i<G;i++)for(int j=0;j<G;j++){
        V v{};float wsum=0,q=0;
        for(int y=max(i-r,0);y<=min(i+r,G-1);y++)for(int z=max(j-r,0);z<=min(j+r,G-1);z++){
            int l=y*G+z;
            float w=wt[y-i+r]*wt[z-j+r]*(sq(max(.0f,x.q[l]))+0.0001f);
            v=v+x.v[l]*w; q+=x.q[l]*w;wsum+=w;
        }
        m.v[i*G+j]=v/wsum;m.q[i*G+j]=q/wsum;
    }
    return m;
}
Measure estimate(const vector<float>& vol,const Measure*prior,float reg,float cap){
    Measure m;
    float best[G*G]; int bv[G*G];fill_n(best,G*G,-1.e9f);
    for(int s=0;s<D2;s++){
        V v{float(s%D-RAD),float(s/D-RAD)};
        const float* src=vol.data()+s*G*G;
        for(int l=0;l<G*G;l++){
            V prev=prior?prior->v[l]:V{};
            float diff=(v-prev).sq(); float loss=reg*min(diff,cap);
            float z=src[l]-loss;
            if(z>best[l])best[l]=z,bv[l]=s;
        }
    }
    for(int l=0;l<G*G;l++){
        int s=bv[l];V v{float(s%D-RAD),float(s/D-RAD)};
        V prev=prior?prior->v[l]:V{};
        auto score=[&](int d,int e){
            V u{float(d),float(e)};
            return vol[(s+d+e*D)*G*G+l]-reg*min(cap,(v+u-prev).sq());
        };
        // Local parabolic interpolation of the sampled maximum.
        auto shift=[&](float lo,float hi){return .5f*bound((hi-lo)/(2*best[l]-lo-hi+.0001f),-1,1);};
        float dx=abs(v.x)<RAD?shift(score(-1,0),score(1,0)):0;
        float dy=abs(v.y)<RAD?shift(score(0,-1),score(0,1)):0;
        m.v[l]=v+V{dx,dy};m.q[l]=max(.01f,best[l]);
        if(prior){float f=bound(m.q[l]*4.f-.2f);m.v[l]=m.v[l]*f+prev*(1-f);}
    }
    return m;
}
struct Motion {
    Measure small,mid,large;
    Motion()=default;
    Motion(const u8 *in){
        array<vector<float>,3> volumes;
        for(auto &v:volumes)v.resize(G*G*D2);
        // Aggregate the three baselines before choosing velocities.
        // Favor the long baseline for larger neighborhoods. Condition
        // on a smoothed larger-scale result for smaller-scale matches.
        const array<int,3> radii={12,24,48};
        Match(in,1).add<3>(volumes,radii,{.50f,.25f,.10f});
        Match(in,2).add<3>(volumes,radii,{.35f,.40f,.35f});
        Match(in,3).add<3>(volumes,radii,{.15f,.35f,.55f});
        large=smooth(estimate(volumes[2],nullptr,.00045f,400),4.f);
        mid=smooth(estimate(volumes[1],&large,.015f,14),1.75f);
        small=smooth(estimate(volumes[0],&mid,.035f,10),.75f);
    }
};
