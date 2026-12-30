#pragma once
#include "odds.h"
#include "lexicon.h"

// Approximate Bayesian inference for categorical random effects. An effect
// modulates the reliability of a bit estimate in a specific situation. Its
// exponent is *discrete*, with a sticky finite-state Markov prior. Store
// the entire distribution over five alternatives. For each effect, use the
// plug-in log odds from the other terms as an offset, evaluate the five
// conditional likelihoods, condition by Bayes' rule, and forecast by the
// Markov transition. All offsets use pre-observation distributions.
// This is filtering, not optimization; no derivatives or weight steps.
template<int D>
struct Distribution {
    using Row=Vec<D>;
    Row lo,l,m,h,hi,expectation;
    static constexpr float rare=.006f,common=.094f;
    void init(){
        for(int i=0;i<D;++i){
            lo[i]=hi[i]=rare;
            l[i]=h[i]=common;
            m[i]=1-2*(rare+common);
            expectation[i]=0;
        }
    }
    inline float forecast(const Row& x) const{return expectation.dot(x);}
    __attribute__((noinline)) void condition(const Row& __restrict__ x,const Row& __restrict__ odds,int y,float other,float change){
        const float rare=Distribution::rare,common=Distribution::common;
        float base=1.f/(1.f+other),scale=base*other;
        for(int i=0;i<D;++i){
            // u = reciprocal odds of the observation at state zero
            float t=(y?1.f:-1.f)*x.v[i]*expectation[i];
            // e^t, via range reduction. Multiply the numerators
            // by the product of the five denominators before normalizing.
            float h0=t*.25f;
            float j=1+h0*(1+h0*(.5f+h0*(.16666667f+h0*(.04166667f+h0*.00833333f))));
            float u=scale*(j*j)*(j*j);
            float v=odds.v[i],w=v*v*v;
            float d0=base+u*w,d1=base+u*v,d2=base+u,d3=v*base+u,d4=w*base+u;
            float pair0=d0*d4,pair1=d1*d3;
            float a=lo[i]*(d2*pair1)*d4;
            float b=l[i]*(d2*pair0)*d3;
            float c=m[i]*(pair0*pair1);
            float d=h[i]*(d2*pair0)*d1*v;
            float e=hi[i]*(d2*pair1)*d0*w;
            float keep=(1.f-change)/(a+b+c+d+e);
            lo[i]=keep*a+change*rare;
            l[i]=keep*b+change*common;
            m[i]=keep*c+change*(1-2*(rare+common));
            h[i]=keep*d+change*common;
            hi[i]=keep*e+change*rare;
            expectation[i]=(hi[i]-lo[i])*3+(h[i]-l[i]);
        }
    }
};

// Filter a sequence of small batches in a dedicated worker. Predictions
// use a read-only table snapshot from two batch boundaries ago. The two
// consumers of the bit events (here and PG-EM) work independently.
template<int D>
struct Effects {
    using Dist=Distribution<D>;
    using Row=Vec<D>;
    static constexpr int K=8192;
    static constexpr int lag=144;
    Dist d[K];
    Row snapshot[K]{};
    Row packed[K];
    int n=0;
    int which[16];
    struct Event {Row x;int group[16];int count,y;float base;};
    Event buffer[2][lag];
    static constexpr float spacing=.038f,change=.000002f;
    int k=0,curr=0;
    bool dirty[K]{};
    int touched[K];int count=0;
    binary_semaphore ready{0},finished{1};
    thread worker;
    bool stop=false;
    Effects(){
        for(auto& u:d)u.init();
        worker=thread([this]{
            for(;;){ready.acquire();if(stop)break;process();finished.release();}
        });
    }
    ~Effects(){if(worker.joinable()){
        finished.acquire();stop=true;ready.release();worker.join();
    }}
    void use(int id){which[n++]=id;}
    template<int N>
    float adjust(const Vec<N>& z,float base){
        if(!n)return 0;
        Event& e=buffer[curr][k];e.base=base;
        Row& x=e.x;
        for(int i=0;i<64;++i)x[i]=z.v[i];
        for(int i=64;i<80;++i)x[i]=z.v[i+32];
        x[65]=z.v[112]*.45f;x[66]=z.v[113]*.45f;x[67]=z.v[114]*.6f;
        x[68]=3.f;
        x[69]=z.v[115]*.55f;
        x[70]=z.v[117]*.6f;
        if(z.v[176]!=0){x[6]=z.v[176]*.76f;x[8]=z.v[179]*.7f;}
        for(int i=80;i<D;++i)x[i]=z.v[i+48]*1.3f;
        for(int i=0;i<D;++i)x[i]*=spacing;
        float s=0;
        e.count=n;
        for(int j=0;j<n;++j){
            int id=e.group[j]=which[j];
            s+=snapshot[id].dot(x);
        }
        return s;
    }
    void update(int y){
        if(!n)return;
        n=0;
        Event& e=buffer[curr][k];e.y=y;
        if(++k==lag){
            finished.acquire();
            for(int j=0;j<count;++j){
                int id=touched[j];
                if(j+8<count)__builtin_prefetch(&snapshot[touched[j+8]],1);
                snapshot[id]=packed[j];
            }
            count=0;
            k=0;curr^=1;
            ready.release();
        }
    }
    __attribute__((noinline)) void observe(const Event& e,float z){
        Row odds;
        float obs=e.y?1.f:-1.f;
        for(int i=0;i<D;++i)odds[i]=powerE(obs*e.x.v[i]);
        float other=powerE(clamp(-obs*z,-30.f,30.f));
        for(int i=0;i<e.count;++i)d[e.group[i]].condition(e.x,odds,e.y,other,change);
    }
    __attribute__((noinline)) void process(){
        for(int j=0;j<lag;++j){
            Event& e=buffer[curr^1][j];
            float s=0;
            for(int i=0;i<e.count;++i){
                int id=e.group[i];
                if(!dirty[id]){dirty[id]=true;touched[count++]=id;}
                s+=d[id].forecast(e.x);
            }
            observe(e,e.base+s);
        }
        for(int j=0;j<count;++j){
            int id=touched[j];
            packed[j]=d[id].expectation;
            dirty[id]=false;
        }
    }
};
