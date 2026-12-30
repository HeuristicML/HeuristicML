#include "augment.h"
#include "peaks.h"
#include "relations.h"
// Feature construction common to training and testing
struct Scene {
    Atmos a;
    Evolution e;
    cells::Tracker tr;
    rel::Relation relation;
    Scene(const u8*in,const Motion&m,const More&mr):a(in,m,mr),e(a),tr(in,a),relation(a){}
    template<class AD>
    void features(const Lead&l,const Lead::Sample&h,const cells::Forecast&fr,AD&b)const{
        l.build(h,b);
        Tend(l).build(h,b);e.build(h,l,b);
        fr.build(h,b);
        relation.build(h,l,b);
    }
};
extern "C" int columns(char*out){
    vector<u8> a(S*13,0);Motion m{};More q{};
    Scene s(a.data(),m,q);Lead l(s.a,1);auto h=l.first({1,1});AddNames b;
    cells::Forecast fr(s.tr,1);s.features(l,h,fr,b);strcpy(out,b.names.c_str());return b.n;
}
extern "C" int make_rows(const u8*in,const int*sel,int len,const int*sizes,unsigned seed,float ratio,u8*rows,int*indices){
    Motion m(in);More mr(in,m);
    Scene s(in,m,mr);mt19937 rng(seed);
    int n=0;
    for(int t=1;t<=12;t++){
        Lead l(s.a,t);cells::Forecast fr(s.tr,t);
        int size=sizes?sizes[t-1]:N;
        float step=float(N-1)/(size-1);
        for(int i=0;i<size;i++)for(int j=0;j<size;j++){
            Lead::Sample h;
            if(!sizes){
                float r=float(rng())*(1.f/4294967296.f);
                if(r>=.76f*ratio)continue;
                h=l.first({float(j),float(i)});
                float p=l.rate(h.z)*ratio;
                if(r>=p)continue;
                indices[n]=(t-1)*S+i*N+j;
            }else h=l.first({step*j,step*i});
            u8 buf[1024];Add b{buf};
            s.features(l,h,fr,b);
            for(int k=0;k<len;k++)rows[k]=buf[sel[k]];
            rows+=len;n++;
        }
    }
    return n;
}
// Resample probabilities to original resolution and assign a nested set of
// CSI decisions; project conditional mean into corresponding intensity bin.
extern "C" void reconstruct(const float*prob,const int*sizes,const float*cut,u8*out){
    using Z=Vec<8>;
    auto p=(const Z*)prob;
    for(int t=0;t<12;t++){
        int size=sizes[t];
        float scale=float(size-1)/(N-1);
        for(int i=0;i<N;i++)for(int j=0;j<N;j++){
            float x=j*scale,y=i*scale;int l=min(size-2,int(x)),k=min(size-2,int(y));x-=l;y-=k;
            const Z *a=p+l+size*k;
            Z z=(a[0]*(1-x)+a[1]*x)*(1-y)+(a[size]*(1-x)+a[size+1]*x)*y;
            int r=0;
            for(int h=0;h<6;h++)if(z[h]>=cut[6*t+h])r=h+1;
            *out++=u8(bound(z[6]+.5f,r>0?thresholds[r-1]:0,r<6?thresholds[r]-1:255));
        }
        p+=size*size;
    }
}
