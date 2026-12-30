#pragma once
#include "lexicon.h"
#include "contexts.h"

// Several estimates of the topical token distribution. Besides an ordinary
// cache, maintain weighted counts in which an exhausted low-frequency term
// (all its occurrences already coded) is no longer a candidate. For these
// we subtract its surviving weight all the way up the coding tree.
struct Topic {
    static constexpr int J=4;
    struct Age {
        float a[J];
        int time;
    };
    struct Term {
        Age fade;
        int n,capital;
    };
    struct Mass {
        float r[J];
        float afterCap,afterOther,nearMark;
        int n;
        int n0;
        int cap[2];
        int doc[2];
        int link;
        int early;
    };
    struct Branch {
        Mass m[2];
        int time,doc;
    };
    const Alphabet& a;
    vector<Branch> tree;
    vector<Term> sym;
    int now,root=0;
    int title=-1;
    int doc=1,pageStart=0;
    float factor;
    float power[4096][J];
    int afterCap=0,link=0;
    float len[J]={17,170,1400,15500};
    Topic(const Alphabet& a):a(a),tree(a.tree.size()),sym(a.sym.size()){
        auto &r=a.tree[0];factor=1.f/(r.mass[0]+r.mass[1]);
        for(int i=0;i<4096;++i)for(int k=0;k<J;++k)power[i][k]=powerE(-i/len[k]);
    }
    void begin(int pos,int* p,const Text& text){
        // New top-level indented tag.
        if(p[-1]=='<'&&p[-2]==' '&&p[-3]==' '&&p[-4]=='\n'){
            ++doc;pageStart=pos;title=-1;
        }
        afterCap=(p[-1]==Cap||p[-1]==Caps);
        link=((text.brackets&255)=='[');
        now=pos;
    }
    inline const float* decay(int time,float* scratch){
        int age=now-time;
        if(age<4096)return power[age];
        for(int i=0;i<J;++i)scratch[i]=powerE(-min(60.f,age/len[i]));
        return scratch;
    }
    void predict(float* x,int node){
        if(a.header){fill(x,x+16,0.f);return;}
        auto& b=tree[node];auto &t=a.tree[node];
        if(b.doc!=doc){
            for(auto &v:b.m){v.doc[0]=v.doc[1]=v.early=0;}
            b.doc=doc;
        }
        float scratch[J];
        const float* f=decay(b.time,scratch);
        b.time=now;
        for(auto &v:b.m){
            for(int k=0;k<J;++k)v.r[k]=max(0.f,v.r[k]*f[k]);
            v.afterCap=max(0.f,v.afterCap*f[2]);v.afterOther=max(0.f,v.afterOther*f[2]);
            v.nearMark=max(0.f,v.nearMark*f[2]);
        }
        // branch odds of different frequency estimates
        float w[2][16];
        float doclen=now-pageStart;
        for(int i=0;i<2;++i){
            auto &v=b.m[i];
            float freq=t.mass[i]*factor;
            float left=t.known[i]>0?max(0,t.known[i]-v.n)*factor:freq;
            float dyn=max(.01f*freq,left);
            float held=t.mass[i];
            w[i][0]=v.r[0]+220*dyn;
            w[i][1]=v.r[1]+680*dyn;
            w[i][2]=v.r[2]+4100*dyn;
            w[i][3]=v.r[3]+130000*dyn;
            w[i][4]=v.doc[0]+v.doc[1]+(200+3*doclen)*dyn;
            w[i][5]=v.doc[afterCap]+(100+1.1f*doclen)*dyn;
            w[i][6]=v.early+700*freq;
            w[i][7]=v.nearMark+2400*dyn;
            w[i][8]=(afterCap?v.afterCap:v.afterOther)+950*dyn;
            w[i][9]=v.cap[afterCap]+.08f*held;
            w[i][10]=v.cap[!afterCap]+.08f*held;
            w[i][11]=v.link+.08f*held;
            w[i][12]=max(.02f*held,held-v.n0);
            w[i][13]=v.n0+.02f*held;
            w[i][14]=max(.05f*held,held-v.n);
            w[i][15]=v.r[2]+60*dyn;
        }
        for(int j=0;j<16;++j)x[j]=logPos(w[1][j]/w[0][j])-t.z;
    }
    void observe(int c){
        if(a.header)return;
        auto &v=a.sym[c];
        auto &s=sym[c];
        int n=massFor(v.quant);
        bool exhausted=v.quant<=Exact&&s.n+1>=n;
        float scratch[J],d[J];
        const float *f=decay(s.fade.time,scratch);
        s.fade.time=now;
        for(int j=0;j<J;++j){
            s.fade.a[j]=s.fade.a[j]*f[j]+1.f;
            d[j]=exhausted?1.f-s.fade.a[j]:1.f;
        }
        int id=a.root;
        for(int k=0;id>=0;++k){
            int y=v.bit(k);
            auto& u=tree[id].m[y];
            for(int j=0;j<J;++j)u.r[j]+=d[j];
            ++u.cap[afterCap];++u.doc[afterCap];
            ++u.n;
            if(s.n==0)u.n0+=n;
            u.link+=link;u.nearMark+=link;
            if(afterCap)++u.afterCap;else ++u.afterOther;
            if(now-pageStart<32)++u.early;
            id=a.tree[id].child[y];
        }
        s.capital+=afterCap;++s.n;
    }
};
