#pragma once
#include "pyramid.h"
// Local normalized cross-correlations relative to a reference velocity.
struct Block {
    int n;
    vector<float> f;
    Block(const u8*a,int d,int method){
        n=N/d; f.resize(n*n);
        for(int i=0;i<n;i++)for(int j=0;j<n;j++){
            int sum=0;
            for(int y=d*i;y<d*i+d;y++)for(int x=d*j;x<d*j+d;x++)sum+=a[N*y+x];
            float z=float(sum)/(d*d);
            switch(method){
                case 0: break;
                case 1: z=z*z/180.f;break;
                case 2: z=sq(max(0.f,z-70.f))*(1/80.f);break;
            }
            f[i*n+j]=z;
        }
    }
};
// NCC, SSD-normalized
struct Estimate {V v;float q;};
template<int W,int R>
struct Local {
    static constexpr int D=2*R+1;
    // Scalar sums over each candidate for two patches. A starts at i,j and B at ii,jj.
    inline static Estimate calc(const float*__restrict a,const float*__restrict b,int stride,V prior,float reg,float cap){
        float sa=0,sa2=0;
        for(int i=0;i<W;i++)for(int j=0;j<W;j++){
            float z=a[i*stride+j];sa+=z;sa2+=z*z;
        }
        sa*=1.f/(W*W);sa2-=W*W*sa*sa;
        if(sa2<.04f*W*W)return {prior,0.f};
        float cost[D][D];float best=-1e8f;int bi=R,bj=R;
        for(int i=0;i<D;i++)for(int j=0;j<D;j++){
            const float*__restrict p=b+i*stride+j;
            float ab=0,sb=0,sb2=0;
            for(int u=0;u<W;u++){
                for(int v=0;v<W;v++){
                    float t=p[u*stride+v];ab+=a[u*stride+v]*t;sb+=t;sb2+=t*t;
                }
            }
            ab-=sa*sb;sb*=1.f/(W*W);sb2-=W*W*sb*sb;
            float c=(2*ab)/(sa2+sb2+W*W*(28.f+.05f*sq(sa-sb)));
            float f=c-reg*min(cap,sq(prior.x-(j-R))+sq(prior.y-(i-R)));
            cost[i][j]=f;
            if(f>best){best=f;bi=i;bj=j;}
        }
        auto interp=[&](float l,float r){return .5f*bound((r-l)/(2*best-l-r+.0001f),-1.f,1.f);};
        float dy=(bi==0||bi==D-1)?0:interp(cost[bi-1][bj],cost[bi+1][bj]);
        float dx=(bj==0||bj==D-1)?0:interp(cost[bi][bj-1],cost[bi][bj+1]);
        return {{bj-R+dx,bi-R+dy},max(0.f,best)};
    }
    // match from frame -start to frame -start-lag in the vicinity of the reference velocity.
    static Measure track(const u8 *a,const Measure &prior,int start,int lag,int skip,int method,float reg,float cap,float smooth1,float align=1){
        Block f(a+(12-start)*S,skip,method),g(a+(12-start-lag)*S,skip,method);
        int n=f.n;Measure m;
        for(int i=0;i<G;i++)for(int j=0;j<G;j++){
            V p{(j+.5f)*GS-.5f,(i+.5f)*GS-.5f};int l=i*G+j;
            V v0=prior.v[l];
            V cen=(p-v0*(start*align)+V{.5f,.5f})/skip;
            V delta=v0*(-float(lag)/skip);
            int du=int(round(delta.x)),dv=int(round(delta.y));
            V est{float(du),float(dv)};
            int x=round(cen.x-.5f*W),y=round(cen.y-.5f*W);
            int x0=clamp(x,max(0,R-du),min(n-W,n-W-R-du));
            int y0=clamp(y,max(0,R-dv),min(n-W,n-W-R-dv));
            Estimate e=calc(f.f.data()+n*y0+x0,g.f.data()+(y0+dv-R)*n+x0+du-R,n,delta-est,reg*sq(float(skip)/lag),cap*sq(float(lag)/skip));
            float dist=sq(float(x0-x))+sq(float(y0-y));
            float q=e.q*bound(1.f-dist*(1.5f/(W*W)));
            m.v[l]=(est+e.v)*(-float(skip)/lag);
            m.q[l]=q;
        }
        if(smooth1>0)m=smooth(m,smooth1);
        for(int l=0;l<G*G;l++){
            float w=bound((m.q[l]-.04f)*4.f);
            m.v[l]=prior.v[l]+(m.v[l]-prior.v[l])*w;
        }
        return m;
    }
};
