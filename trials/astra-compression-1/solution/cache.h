#pragma once
#include "common.h"
#include "syntax.h"
static inline float flog(float x){
    u32 bits;memcpy(&bits,&x,4);
    int k=(bits>>23)-127;bits=(bits&0x7fffff)|0x3f800000;
    memcpy(&x,&bits,4);
    float v=(x-1)/(x+1),w=v*v;
    return k*.69314718056f+2*v*(1+w*(.333333f+w*.2f));
}
static inline float lor(float y,float n){return flog(y/n);}
struct Decay {
    static constexpr int T=65536;
    float d1[T],d2[T],d3[T];
    static float attenuate(double x){
        if(x>26)return 0;
        double a=1.-x/(1u<<26);
        for(int j=0;j<26;j++)a*=a;
        return float(a);
    }
    Decay(){
        for(int i=0;i<T;i++){
            double z=double(i)/.6;
            d1[i]=attenuate(z/120);
            d2[i]=attenuate(z/1250);
            d3[i]=attenuate(z/12000);
        }
        d1[T-1]=d2[T-1]=d3[T-1]=0;
    }
};
static const Decay cachedec;
// Prefix counts on several time scales. Each word is a sequence
// of bytes, which we index with a binary trie.
struct WordCache {
    static constexpr int F=16;
    struct Counts { int n,t; float a,b,c; };
    struct Node { int ch[2];Counts v[2]; };
    vector<Node> nodes;
    int pos=1,depth=0,cap=0,time;
    WordCache(){nodes.reserve(24000000);nodes.resize(2);}
    void start(int i){time=i+1;}
    inline Counts get(const Counts&v){
        int d=v.t?min(time-v.t,65535):65535;
        return {v.n,d,v.a*cachedec.d1[d],v.b*cachedec.d2[d],v.c*cachedec.d3[d]};
    }
    Counts cs[2][2];
    inline void features(float*f){
        auto &r=nodes[pos];
        if(!cap)fill_n(f+8,8,0.f);
        for(int j=0;j<=cap;j++){
            for(int y=0;y<2;y++)cs[j][y]=get(nodes[r.ch[y]].v[j]);
            auto &x=cs[j][0],&y=cs[j][1];
            float *p=f+8*j;
            float u=x.n+.5f,v=y.n+.5f;
            p[0]=lor(v,u);
            p[1]=lor(y.a+.2f,x.a+.2f);
            p[2]=lor(y.b+.2f,x.b+.2f);
            p[3]=lor(y.c+.2f,x.c+.2f);
            p[4]=lor(x.t+20.f,y.t+20.f);
            float a=x.a*8+x.b+.1f*x.c,b=y.a*8+y.b+.1f*y.c;
            float w=min(time,20000000)/16000.f;
            p[5]=lor(v+w*b,u+w*a);
            p[6]=lor(v+w*8*b,u+w*8*a);
            p[7]=lor(y.b+.005f,x.b+.005f);
        }
    }
    inline void update(int y){
        int &q=nodes[pos].ch[y];
        if(!q){
            if(nodes.size()==nodes.capacity()){pos=1;return;}
            q=int(nodes.size());nodes.emplace_back();
        }
        pos=q;
        for(int j=0;j<=cap;j++){
            auto &c=cs[j][y];
            nodes[q].v[j]={c.n+1,time,c.a+1,c.b+1,c.c+1};
        }
    }
    void finish(int c){
        int t=cls(c);
        if(t<=3||t==7){
            if(++depth<32)return;
        }
        pos=1;depth=0;cap=(c==2||c==3);
    }
};
