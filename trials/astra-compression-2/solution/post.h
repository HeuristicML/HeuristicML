#pragma once
#include "regime.h"
#include "effects.h"
struct Calibration {
    // Contextual reliability diagrams on a fixed log-odds scale.
    struct Bin {u32 n,f;};
    static constexpr int K=49;
    Bin bins[1024][K]{};
    Bin* pending[8];int n;
    float lookup(int id,int base,float frac,float q,float mass){
        Bin *b=bins[id]+base;
        pending[n++]=b+int(frac>=.5f);
        float p1=(b[0].f+mass*q)/(mass+b[0].n);
        float p2=(b[1].f+mass*q)/(mass+b[1].n);
        return p1+(p2-p1)*frac;
    }
    int predict(float z,int prefix,int prev,int group){
        n=0;
        float a=clamp(z,-11.95f,11.95f);
        float p=1.f/(1.f+powerE(-a));
        float coord=a*2+24;
        int idx=(int)coord;
        float frac=coord-idx;
        auto get=[&](int id,float mass){return lookup(id,idx,frac,p,mass);};
        float q1=get(0,20);
        float q2=get(1+prefix,80);
        float q3=get(257+prev,80);
        float q4=get(513+group,64);
        float q=.10f*p+.17f*q1+.23f*q2+.25f*q3+.25f*q4;
        return clamp((int)(q*(1<<22)+.5f),1,(1<<22)-1);
    }
    void update(int y){
        for(int i=0;i<n;++i){
            Bin &b=*pending[i];b.n++;b.f+=y;
            if(b.n>=8192){b.n/=2;b.f/=2;}
        }
    }
};


template<int N>
struct Post {
    Effects<96> bayes;
    Calibration calib;
    float total;
    int predict(const Vec<N>& x,const Regime& r,float base){
        // Situation selectors for the exponent distributions. The ranges
        // of indices of the different selectors are disjoint.
        int rc=r.stage;
        int where=!r.brackets?0:r.brackets%16+1;
        int shape=r.classes&15;
        int col=logBucket(r.column),sup=min(15,logBucket(r.total));
        int prefix=r.prefix+(1u<<r.b);
        bayes.use(r.g);
        bayes.use(256+(prefix>255?prefix>>(r.b-7):prefix));
        bayes.use(512+min(r.prev,511));
        bayes.use(1024+(sup/2)*24+min(r.b,11)*2+int(r.types==1));
        bayes.use(1280+(r.classes&255));
        bayes.use(1536+(where*6+rc));
        bayes.use(1792+(min(col,12)*16+shape));
        bayes.use(2048+((r.syn)&255));
        bayes.use(2304+((r.classes>>4)&255));
        bayes.use(3072+(prefix&511));
        bayes.use(3584+(r.lineHead&511));
        bayes.use(4096+min(r.prev,511)*4+min(rc,3));
        bayes.use(7168+min(15,r.b)*16+shape);
        bayes.use(7680+((r.classes>>8)&255));
        total=base+bayes.adjust(x,base);
        return calib.predict(total,(r.prefix+(1u<<r.b))&255,r.prev&255,r.g);
    }
    void update(int y){bayes.update(y);calib.update(y);}
    void skip(){bayes.n=0;}
};
