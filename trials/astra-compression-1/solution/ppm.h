#pragma once
#include "common.h"
#include "trans.h"
#include "cache.h"
// A prefix tree of byte ngrams, only materializing extensions on
// the second visit. Contexts have move-to-front successor lists.
// The count of a symbol following a context and the number of
// different longer contexts supporting it are both tracked.
struct PPM {
    struct Edge { u32 child,next;u16 count;u8 cont,sym; };
    static constexpr u32 implicit=0x80000000;
    static constexpr int K=11;
    static constexpr float DISC=.72f,PLUS=.25f,EXCL=.15f,REC2=6.f;
    vector<Edge> edges;
    u32 cur[K+1]{1};
    int order=0;
    u32 zero[256]{};
    alignas(64) float root[256];
    float mass=256*.1f;
    alignas(64) double tree[512], mx[512];
    static constexpr int F=5;
    PPM(){
        edges.reserve(190000000);edges.resize(2);
        fill_n(root,256,.1f);
        for(int j=0;j<256;j++)coeff[j]=REC2*(1.f/(1+j));
    }
    static inline float weight(const Edge&e){
        return e.cont+EXCL*sqrtf(float(e.count-e.cont));
    }
    struct Fit {
        float a=0,n=0;
        inline float get(float p,float k)const{return min(.99999f,(a+p*k)/(n+k));}
        inline void add(float x,float y){a+=x;n+=y;if(n>10000){a*=.5f;n*=.5f;}}
    };
    Fit f0[4][32],f1[2][12][9][32];
    Fit *r0[K+1],*r1[K+1];
    double g[K+1];
    Fit f2[10][2][6][32][2]{};
    Fit *r2[K+1];int cls0=0;
    inline static int quant(int n){return ilog(n+1);}
    inline float adjust(float w,int rank) const {
        float b=coeff[rank];
        return w*(1+b);
    }
    inline float shape(const Edge&r,int rank)const{return adjust(weight(r)-DISC,rank);}
    struct Pair{int sym; float v;};
    // Cache a flat representation of highly branching nodes
    struct Hot {
        u32 tag;int t;
        Pair a[256];
        u32 ids[256];
        inline void move(int rank,int c,float w,u32 pos){
            if(rank>=t)t=rank+1;
            memmove(a+1,a,sizeof(Pair)*rank);
            a[0]={c,w};
            memmove(ids+1,ids,sizeof(u32)*rank);ids[0]=pos;
        }
    };
    unique_ptr<Hot[]> hot{new Hot[65536]()};
    float coeff[256]{};
    inline Hot& lookup(u32 index){return hot[(index*0x9e3779b9u)>>16];}
    void predict(){
        for(int k=1;k<=order;k++){
            __builtin_prefetch(&lookup(cur[k]));
            __builtin_prefetch(&edges[edges[cur[k]].child]);
        }
        double *pdf=tree+256;
        for(int j=0;j<256;j++)pdf[j]=root[j];
        double tot=mass;
        Pair work[256];
        for(int k=1;k<=order;k++){
            g[k]=0;
            if(k<order&&edges[cur[k+1]].count==edges[cur[k]].count&&edges[cur[k]].count<65535)continue;
            u32 e=edges[cur[k]].child;
            float sum=0;
            int t=0;
            Hot&b=lookup(cur[k]);
            if(b.tag==cur[k]){
                t=b.t;
                for(int j=0;j<t;j++){
                    float x=adjust(b.a[j].v,j);
                    work[j]={b.a[j].sym,x};sum+=x;
                }
            }else
            {
            do{
                auto &r=edges[e];
                float x=shape(r,t);
                work[t++]={r.sym,x};sum+=x;
                e=r.next;
            }while(e);
            if(t>=16){
                b.tag=cur[k];b.t=t;
                u32 q=edges[cur[k]].child;
                for(int j=0;j<t;j++){
                    auto &r=edges[q];
                    b.ids[j]=q;b.a[j]={r.sym,weight(r)-DISC};q=r.next;
                }
            }
            }
            float add=DISC*t+PLUS;
            double a=tot/add;
            // Allocate mass to this order versus its backoff. Given
            // allocation probability p and unnormalized backoff with
            // mass tot, add this row with mass tot*p/(1-p).
            {
                float p=sum/(sum+add);
                int b=min(31,int(quant(int(16*sum/add))*2));
                auto &x=f0[(k==order)+2*(t==1)][b];
                auto &y=f1[k==order][min(k,11)][ilog(t)][b];
                p=y.get(x.get(p,80),160);
                r0[k]=&x;r1[k]=&y;
                {
                    auto&z=f2[cls0][k==order][min(k/2,5)][b][t==1];
                    p=z.get(p,128);
                    r2[k]=&z;
                }
                a=tot*(p/(1-p))/sum;
            }
            g[k]=a;
            for(int j=0;j<t;j++)pdf[work[j].sym]+=work[j].v*a;
            tot+=sum*a;
        }
        copy_n(pdf,256,mx+256);
        for(int i=128;i;i>>=1){
            #pragma omp simd
            for(int j=i;j<2*i;j++){
                tree[j]=tree[2*j]+tree[2*j+1];
                mx[j]=max(mx[2*j],mx[2*j+1]);
            }
        }
    }
    inline void scores(int pre,float*x)const{
        int k=2*pre;
        double a=tree[k+1],b=tree[k];
        float z=x[0]=flog(float(clamp(a/b,1.e-7,1.e7)));
        {
            x[1]=flog(float(clamp(mx[k+1]/mx[k],1.e-7,1.e7)));
            x[2]=clamp(z,-2.f,2.f);
            x[3]=z*float(tree[pre]/tree[1]);
            x[4]=z*float(mx[pre]/tree[pre]);
        }
    }
    u32 make(int i,int y,u32 next){
        if(edges.size()>=edges.capacity())return 0;
        edges.push_back({implicit|u32(i+1),next,1,1,u8(y)});
        return edges.size()-1;
    }
    void update(const u8 *s,int i,int y){
        bool newhigher=true;
        int nextorder=0;
        double all=tree[y+256],massleft=all;
        for(int k=order;k>=0;k--){
            auto &head=edges[cur[k]].child;
            u32 pos=k?head:zero[y],prev=0;int rank=0;
            auto&b=lookup(cur[k]);
            if(k&&b.tag==cur[k]){
                while(rank<b.t&&b.a[rank].sym!=y)++rank;
                pos=rank<b.t?b.ids[rank]:0;
                if(rank)prev=b.ids[rank-1];
            }else while(pos&&edges[pos].sym!=y){prev=pos;pos=edges[pos].next;++rank;}
            if(k&&g[k]){
                // Streaming EM for the escape probabilities. Conditional
                // on the observed symbol, each order's additive mass
                // divided by its total mass across orders is a posterior
                // responsibility. The ordered Bernoulli trials use this
                // as successes and remaining responsibility as trials.
                double local=pos?g[k]*shape(edges[pos],rank):0;
                float num=local/all,den=massleft/all;
                r2[k]->add(num,den);
                r0[k]->add(num,den);r1[k]->add(num,den);
                massleft=max(0.,massleft-local);
            }
            if(!pos){
                pos=make(i,y,head);
                if(pos)head=pos;
                if(k==0)zero[y]=pos;
                newhigher=true;
            }else{
                Edge&r=edges[pos];
                if(prev){edges[prev].next=r.next;r.next=head;head=pos;}
                r.count+=r.count<65535;
                r.cont+=newhigher&&r.cont<255;
                newhigher=false;
                if(k<K){
                    if(r.child&implicit){
                        int p=r.child^implicit;
                        if(u32 c=make(p,p==i?y:s[p],0))r.child=c;
                    }
                    if(r.child&implicit)nextorder=0;
                    else {
                        cur[k+1]=pos;
                        if(!nextorder)nextorder=k+1;
                    }
                }
            }
            if(k&&pos){
                if(b.tag==cur[k])b.move(rank,y,weight(edges[pos])-DISC,pos);
            }
            if(!k&&pos){
                float v=weight(edges[pos])+.1f;
                mass+=v-root[y];root[y]=v;
            }
        }
        order=nextorder;
        int c=alphabet.dec[y];
        cls0=c==' '?0:c>='a'&&c<='z'?1:c>=END?2:c>=128?3:c>='0'&&c<='9'?4:c==2?5:c=='\n'?6:c=='['?7:c==']'?8:9;
    }
};
