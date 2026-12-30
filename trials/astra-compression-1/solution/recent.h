#pragma once
#include "lex.h"
#include "xml.h"
// Local lexicon. Estimate the probability of re-use of each member
// from ratio-of-counts calibration of empirical frequencies.
struct Recent {
    static constexpr int F=8;
    static constexpr int K=192,L=16,S=4;
    struct Record {
        u32 hash,prev,older;
        int last,n,local,doc;
        int cap,bracket;
        int len;
        float prop;
        u8 word[L];
    } words[K]{};
    struct Total {u32 key;int n,cap;};
    vector<Total> vocab;
    struct Hist {
        float mass,hits;
        inline float estimate(float p,float k){
            float a=p*(k+hits)/(k+mass);
            if(mass>6000){mass*=.5f;hits*=.5f;}
            mass+=p;
            return min(.8f,a);
        }
    } hist[4][8192]{};
    int classes[K][4]{};
    struct Pair {float g,h;};
    Pair wt[K]{}, prefix[512]{};
    int top=0,time=0,n=0,active=0,cap=0,bracket=0,doc=0;
    u32 last=0,older=0,hash=0;
    u8 word[L]{};
    int remain=0,ix[K]{};
    bool valid=false,esc=false;
    Recent():vocab(1<<20){}
    __attribute__((noinline)) void begin(int br){
        active=1;n=0;hash=0;bracket=br;
        const float global=1.f/(time+1000);
        for(int i=0;i<top;i++){
            const auto &w=words[i];
            int d=time-w.last+1;
            int a=min(ilog(d),10);
            int u=w.doc==doc?w.local:0;
            int r=min(ilog(u+1),5),f=min(ilog(w.n),15);
            float p=.65f*(w.n*global)+.018f/(d+3)+.025f*min(30,u)/(d+80);
            wt[i].g=p;
            // local and global counts; distance to previous occurrence
            int *k=classes[i];
            k[0]=(a*6+r)*16+f;
            k[1]=(cap*16+w.cap*8+int(w.prop*7))*(16*12)+f*12+a;
            k[2]=(((br*2+w.bracket)*2+(w.doc==doc))*16+f)*12+a;
            int eq=(w.prev==last)+2*(w.older==older)+4*(w.prev==older);
            k[3]=((eq*16+f)*6+r)*8+min(7,a);
            if(S>=1)p=hist[0][k[0]].estimate(p,12);
            if(S>=2)p=hist[1][k[1]].estimate(p,5);
            if(S>=3)p=hist[2][k[2]].estimate(p,10);
            if(S>=4)p=hist[3][k[3]].estimate(p,5);
            wt[i].h=p;
        }
    }
    void commit(){
        int i=0;
        for(;i<top;i++)if(words[i].hash==hash)break;
        Record w{};
        if(i<top){
            w=words[i];
            for(int j=0;j<S;j++)hist[j][classes[i][j]].hits++;
        }else{
            if(top<K)top++;
            else --i;
        }
        if(i)memmove(words+1,words,i*sizeof(Record));
        auto &t=vocab[hash&(vocab.size()-1)];
        if(t.key!=hash)t={hash,0,0};
        t.n++;t.cap+=cap;
        ++time;
        w.hash=hash;w.prev=last;w.older=older;
        older=last;last=hash;
        w.last=time;
        w.local=(w.doc==doc?w.local:0)+1;w.doc=doc;
        w.n=t.n;w.cap=cap;w.prop=float(t.cap)/t.n;w.bracket=bracket;
        w.len=n;memcpy(w.word,word,L);
        words[0]=w;active=0;cap=0;
    }
    __attribute__((noinline)) void gather(){
        fill_n(prefix+256,256,Pair{});
        valid=false;
        if(n>=L)return;
        int size=n?remain:top;remain=0;
        for(int j=0;j<size;j++){
            int i=n?ix[j]:j;
            const auto&w=words[i];
            if(n&&(n>w.len||w.word[n-1]!=word[n-1]))continue;
            ix[remain++]=i;
            int c=n<w.len?w.word[n]:32;
            Pair&p=prefix[alphabet.enc[c]+256];
            p.g+=wt[i].g;p.h+=wt[i].h;valid=true;
        }
        if(!valid)return;
        for(int k=128;k;k/=2)for(int i=k;i<k*2;i++){
            Pair&a=prefix[i*2],&b=prefix[i*2+1];
            prefix[i]={a.g+b.g,a.h+b.h};
        }
    }
    void start(){valid=false;if(active)gather();}
    inline void features(float*x,int pre,const Text&t,const Lex&lex,const WordCache&cache){
        if(!esc&&!active&&!lex.dict&&(pre==3||pre==11)){
            begin(t.syn.sp!=0);gather();
        }
        if(!valid){fill_n(x,F,0.f);return;}
        auto &a=prefix[2*pre],&b=prefix[2*pre+1];
        float u=a.h,v=b.h;
        x[0]=lor(v+.00002f,u+.00002f);
        x[1]=lor(v+.001f,u+.001f);
        x[2]=lor(v+.01f,u+.01f);
        x[3]=lor(b.g+.0002f,a.g+.0002f);
        float w=float(time);
        float p=cache.cs[0][0].n+.2f,q=cache.cs[0][1].n+.2f;
        x[4]=lor(q+v*w,p+u*w);
        x[5]=lor(q+v*w*8,p+u*w*8);
        x[6]=lor(b.g+.005f,a.g+.005f);
        x[7]=lor(b.g+.00001f,a.g+.00001f);
    }
    void finish(int c){
        if(active){
            if(c>=128||Transform::lower(c)){
                if(n<L)word[n]=c;
                ++n;hash=(hash^u32(c))*16777619;
                if(c>=128&&c<END)commit();
                return;
            }
            if(n)commit();
            active=0;
        }
        if(c==Xml::SEP)doc++;
        cap=c==Transform::CAP||c==Transform::UP;
        esc=!esc&&c==Transform::ESC;
    }
};
