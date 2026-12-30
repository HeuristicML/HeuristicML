#include<bits/stdc++.h>
using namespace std;
// box query: L,mid,R with two outer context boundaries
struct Query{int x[5],y[5];};
struct Entry{int i,j,next;float scale;};
struct Axis{
    int n,S;vector<int> ids;float a;
    Axis(int L,float step):S_L(L){int cells=max(4,int(L/step+.5f)); a=float(cells)/L;n=cells;ids.assign(cells+1,0);}
    int S_L;
    void query(float v,float z,int *r){
        r[0]=clamp(int((v-.32f*(z-v))*a+.5f),0,n);
        r[4]=clamp(int((z+.32f*(z-v))*a+.5f),0,n);
        r[1]=clamp(int(v*a+.5f),0,n-1);
        r[3]=clamp(int(z*a+.5f),r[1]+1,n);
        r[2]=clamp(int((v+z)*a*.5f+.5f),r[1],r[3]);
        for(int k=0;k<5;k++)ids[r[k]]=1;
    }
    void make(){
        ids[n]=ids[0]=1;int l=-1;
        for(int i=0;i<=n;i++){l+=ids[i];ids[i]=l;}
        S=l+1;
    }
    int loc(float x){return ids[min(n-1,(int)(x*a))];}
};
inline float ssr(float a){return copysignf(sqrtf(abs(a)),a);}
template<int D>
static inline void ask(const float* __restrict h,int step,Query q,float* __restrict out,const float* __restrict sign,int jump){
    auto g=[&](int i,int j){return h+q.x[i]*D*4+q.y[j]*step;};
    float s[6][D*4];
    // whole window + 2x2 grid and exterior ring
    for(int k=0;k<D*4;k++){
        float a=g(1,1)[k],b=g(2,1)[k],c=g(3,1)[k];
        float d=g(1,2)[k],e=g(2,2)[k],f=g(3,2)[k];
        float m=g(1,3)[k],n=g(2,3)[k],o=g(3,3)[k];
        float u=a+o-m-c;
        float w=g(0,0)[k]+g(4,4)[k]-g(0,4)[k]-g(4,0)[k];
        s[0][k]=u;
        s[1][k]=w-u;
        s[2][k]=a+e-b-d;s[3][k]=b+f-c-e;s[4][k]=d+n-e-m;s[5][k]=e+o-f-n;
    }
    for(int t=0;t<6;t++){
        auto b=s[t],c=s[t<2?t:t^1]+D*2;
        for(int k=0;k<D*2;k++)out[t*jump+k]=ssr(b[k])+sign[k]*ssr(c[k]);
    }
}
static void norm(float *v,int d,float alpha){
    float r=0;
    for(int k=0;k<d;k++)r+=v[k]*v[k];
    float w=alpha/sqrtf(r+.05f*d);
    for(int k=0;k<d;k++)v[k]*=w;
}
static inline int soft(float *p,int n,int* k,float* wt){
    float peak=p[0];for(int j=1;j<n;j++)peak=max(peak,p[j]);
    int m=0;float minval=peak-4.1f;
    // keep a few posteriors only
    int minpos=0;
    for(int j=0;j<n;j+=8){
        float v=p[j];for(int u=1;u<8;u++)v=max(v,p[j+u]);
        if(v<=minval)continue;
        for(int u=0;u<8;u++)if(p[j+u]>minval){
            int l=j+u;
            if(m<4)k[m++]=l;else k[minpos]=l;
            if(m==4){minpos=0;for(int y=1;y<4;y++)if(p[k[y]]<p[k[minpos]])minpos=y;minval=p[k[minpos]];}
        }
    }
    float s=0;
    for(int j=0;j<m;j++)s+=wt[j]=expf(p[k[j]]-peak);
    for(int j=0;j<m;j++)wt[j]/=s;
    return m;
}
template<int D>void run(int w,int h,int n,float step,float* boxes,int global,int m,int K,float* xy,float* x,float* score,float* mu,float* iv,float* gam,float* sgn,float* out,float* glo){
    Axis X(w,step),Y(h,step);
    vector<Query> qs(n);
    for(int i=0;i<n;i++){
        float* b=boxes+4*i;
        X.query(b[0],b[2],qs[i].x);Y.query(b[1],b[3],qs[i].y);
    }
    int fields[4]={0,int(Y.n*.333f+.5f),int(Y.n*.667f+.5f),Y.n};
    if(global)Y.ids[fields[1]]=Y.ids[fields[2]]=1;
    X.make();Y.make();int a=X.S,b=Y.S,r=a*b;
    for(auto& q:qs)for(int j=0;j<5;j++)q.x[j]=X.ids[q.x[j]],q.y[j]=Y.ids[q.y[j]];
    for(auto& f:fields)f=Y.ids[f];
    vector<int> head(r*K/2,-1);
    vector<Entry> z;z.reserve(m*3);
    for(int i=0;i<m;i++){
        int k[4];float wt[4];int s=soft(score+i*K,K,k,wt);
        int p=X.loc(xy[2*i])+a*Y.loc(xy[2*i+1]);
        for(int j=0;j<s;j++){
            int &last=head[(k[j]>>1)*r+p];
            z.push_back({i,k[j]&1,last,wt[j]*gam[k[j]]});last=int(z.size())-1;
        }
    }
    const int B=D*4;
    float *I=(float*)aligned_alloc(64,sizeof(float)*B*r);
    memset(I,0,B*a*sizeof(float));
    int jump=D*K;
    float sign[D*2];
    for(int j=0;j<D;j++)sign[j]=sgn[j],sign[j+D]=1;
    for(int pair=0;pair<K/2;pair++){
        auto hd=&head[pair*r];
        for(int v=0;v<b-1;v++){
            alignas(64) float t[B]={};
            auto row=I+a*v*B;
            memset(row+a*B,0,B*sizeof(float));
            for(int u=0;u<a-1;u++){
                for(int id=hd[v*a+u];id>=0;){
                    auto &pt=z[id];
                    float* p=t+pt.j*D*2,*s=x+pt.i*D*2;
                    int idx=(pair*2+pt.j)*D;
                    for(int k=0;k<D;k++){
                        float q=(s[k]-mu[idx+k])*iv[idx+k];
                        q=min(6.f,max(-6.f,q));
                        p[k]+=q*pt.scale;
                        p[D+k]+=(q*q-1)*.70710678f*pt.scale;
                    }
                    id=pt.next;
                }
                for(int k=0;k<B;k++)row[(u+1+a)*B+k]=row[(u+1)*B+k]+t[k];
            }
        }
        for(int i=0;i<n;i++)ask<D>(I,a*B,qs[i],out+(i*6*jump+pair*D*2),sign,jump);
        if(global){
            for(int j=0;j<3;j++){
                auto s=I+(fields[j]*a+a-1)*B,t=I+(fields[j+1]*a+a-1)*B;
                auto v=glo+j*jump+pair*D*2;
                for(int k=0;k<D*2;k++)v[k]=ssr(t[k]-s[k])+sign[k]*ssr(t[k+2*D]-s[k+2*D]);
            }
        }
    }
    free(I);
    for(int i=0;i<n;i++){
        auto v=out+i*jump*6;
        norm(v,jump,1);norm(v+jump,jump,1);norm(v+2*jump,4*jump,1);
    }
    if(global)norm(glo,3*jump,1);
}
extern "C" void pool(int w,int h,int n,float step,float* boxes,int global,int m,int K,int D,float* xy,float* x,float* score,float* mu,float* iv,float* gam,float* sgn,float* out,float* glo){
    assert(K%8==0);
    if(D==64)run<64>(w,h,n,step,boxes,global,m,K,xy,x,score,mu,iv,gam,sgn,out,glo);
    else if(D==48)run<48>(w,h,n,step,boxes,global,m,K,xy,x,score,mu,iv,gam,sgn,out,glo);
    else abort();
}
