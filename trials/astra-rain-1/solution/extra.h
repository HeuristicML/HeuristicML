#pragma once
#include "local.h"
struct More {
    Measure cell,wave,storm,advect;
    More()=default;
    More(const u8*in,const Motion&m){
        Measure prior;
        for(int l=0;l<G*G;l++){
            prior.v[l]=m.small.v[l]*.57f+m.mid.v[l]*.43f;
            prior.q[l]=0;
        }
        using T=Local<16,4>;
        auto add=[&](Measure&sum,float wt,int start,int lag,int ds,int method,float reg,float sigma){
            Measure f=T::track(in,prior,start,lag,ds,method,reg,18.f,sigma);
            for(int l=0;l<G*G;l++){
                sum.v[l]=sum.v[l]+f.v[l]*wt;
                sum.q[l]+=f.q[l]*wt;
            }
        };
        cell={};wave={};storm={};advect={};
        add(cell,.55f,0,1,1,1,.04f,.8f);
        add(cell,.25f,0,2,2,2,.035f,.8f);
        add(cell,.20f,0,3,2,2,.035f,1.f);
        add(advect,.3f,1,2,2,0,.025f,2.f);
        add(advect,.3f,2,2,2,0,.025f,2.f);
        add(advect,.2f,4,2,2,0,.025f,2.f);
        add(advect,.2f,6,3,3,0,.017f,2.f);
        // Propagation at scales larger and longer than those of most cells
        add(wave,.22f,0,4,4,0,.017f,1.4f);
        add(wave,.22f,0,6,6,0,.017f,1.6f);
        add(wave,.20f,0,9,6,0,.019f,2.f);
        add(wave,.13f,0,12,8,0,.02f,2.5f);
        add(wave,.12f,1,7,6,0,.017f,2.f);
        add(wave,.11f,2,6,4,0,.017f,2.f);
        add(storm,.15f,0,4,4,2,.023f,1.1f);
        add(storm,.20f,0,6,6,2,.021f,1.3f);
        add(storm,.14f,0,8,6,2,.022f,1.7f);
        add(storm,.09f,0,10,8,1,.019f,2.f);
        add(storm,.13f,1,5,4,2,.018f,1.5f);
        add(storm,.12f,1,7,6,2,.021f,1.7f);
        add(storm,.09f,2,9,6,1,.018f,2.1f);
        add(storm,.08f,3,6,4,2,.022f,1.8f);
    }
};
