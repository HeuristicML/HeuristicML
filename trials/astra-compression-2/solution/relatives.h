#pragma once
#include "cache.h"

// A sparse spelling-neighborhood and word-association cache. Vote for
// related words on several time scales. Each vote adds some mass to the
// corresponding branch at all levels of the coding tree.
struct Relatives {
    static constexpr int A=5;
    struct Vote {int id;float w;};
    struct Spelling {Vote near[8];int n;};
    struct Count {
        float v[A];
        int time;
    };
    const Alphabet& a;
    vector<Count> tree;
    vector<Spelling> spell,span;
    vector<array<int,30>> path;
    int now;
    float freq;
    float tau[A]={86,2400,42,930,1800};
    float fading[4096][A];
    int mode=3;
    static constexpr int first=70;
    Relatives(const Alphabet& a):a(a){
        if(a.header)mode=0;
        if(!mode)return;
        tree.resize(2*a.tree.size());
        int N=a.sym.size();
        path.resize(N);
        spell.resize(N);
        auto &r=a.tree[0];freq=1.f/(r.mass[0]+r.mass[1]);
        for(int j=0;j<4096;++j)for(int k=0;k<A;++k)fading[j][k]=powerE(-j/tau[k]);
        for(int c=Dic;c<N;++c){
            int i=a.root;
            for(int j=0;i>=0;++j){
                int y=a.sym[c].bit(j);
                path[c][j]=2*i+y;
                i=a.tree[i].child[y];
            }
        }
        if(mode&1)spelling();
        if(mode&2)substrings();
    }
    void spelling(){
        auto &words=*a.words;
        vector<int> items;
        for(int i=0;i<(int)words.size();++i)if(words[i].size()>=3)items.push_back(i);
        sort(items.begin(),items.end(),[&](int x,int y){return words[x]<words[y];});
        auto lcp=[](const string& a,const string& b){
            int n=0;while(n<(int)min(a.size(),b.size())&&a[n]==b[n])++n;return n;
        };
        int N=items.size();
        for(int j=0;j<N;++j){
            int id=items[j];
            const string& w=words[id];
            auto &s=spell[id+Dic];
            for(int k=max(0,j-32);k<min(N,j+33);++k)if(j!=k){
                const string& t=words[items[k]];
                int common=lcp(w,t);
                if(common<3)continue;
                int x=w.size()-common,y=t.size()-common;
                float strength=power2(.68f*min(9,common)-1.0f*min(x,y)-.56f*max(x,y)-3.75f);
                if(min(x,y)==0)strength*=2;
                if(strength<.045f)continue;
                int b=s.n;while(b>0&&s.near[b-1].w<strength)--b;
                if(b<8){
                    if(s.n<8)++s.n;
                    for(int k=s.n-1;k>b;--k)s.near[k]=s.near[k-1];
                    s.near[b]={items[k]+Dic,strength};
                }
            }
        }
    }
    // Also find terms that share long internal substrings, using a
    // 4-gram posting index as a seed, with a cutoff on posting length.
    void substrings(){
        auto &w=*a.words;
        span.resize(a.sym.size());
        struct Index {int id,off;};
        vector<vector<Index>> post(1u<<20);
        auto keys=[](const string &s,auto f){
            u32 h=0;int j=0;
            for(char c:s){h=h*32+(c&31);if(++j>=4)f(h&0xfffff,j-4);}
        };
        for(int i=0;i<(int)w.size();++i)if(w[i].size()<=48)
            keys(w[i],[&](int k,int from){post[k].push_back({i,from});});
        for(int i=0;i<(int)w.size();++i){
            auto& u=w[i];int len=u.size();if(len>48)continue;
            auto& s=span[i+Dic];
            keys(u,[&](int k,int from){
                if(post[k].size()>64)return;
                for(auto [id,idx]:post[k]){
                    if(id==i||(from==0&&idx==0))continue;
                    auto& v=w[id];int L=v.size();
                    if(idx&&from&&u[from-1]==v[idx-1])continue;
                    int j=4;
                    while(from+j<len&&idx+j<L&&u[from+j]==v[idx+j])++j;
                    int x=len-j,y=L-j;
                    float z=.60f*min(10,j)-.67f*min(x,y)-.42f*max(x,y)-3.f;
                    if(x*y==0)z+=1;
                    if(z< -5.f)continue;
                    float score=power2(z);
                    int target=id+Dic;
                    int b=0;while(b<s.n&&s.near[b].id!=target)++b;
                    if(b<s.n){
                        if(s.near[b].w>=score)continue;
                    }else if(b==5){
                        if(s.near[4].w>=score)continue;
                        b=4;
                    }else ++s.n;
                    while(b&&s.near[b-1].w<score){s.near[b]=s.near[b-1];--b;}
                    s.near[b]={target,score};
                }
            });
        }
    }
    inline void age(Count& s){
        int e=now-s.time;
        if(e==0)return;
        if(e<4096)for(int k=0;k<A;++k)s.v[k]*=fading[e][k];
        else{
            s.v[0]=s.v[2]=s.v[3]=0;
            s.v[1]*=powerE(-min(60.f,e/tau[1]));s.v[4]*=powerE(-min(60.f,e/tau[4]));
        }
        s.time=now;
    }
    inline void vote(int c,int type,float weight,int title){
        auto &p=path[c];
        for(int j=0;j<a.sym[c].len;++j)__builtin_prefetch(&tree[p[j]],1);
        for(int j=0;j<a.sym[c].len;++j){
            auto &s=tree[p[j]];
            age(s);
            s.v[type]+=weight;s.v[type+1]+=weight;
            if(title)s.v[4]+=weight;
        }
    }
    void predict(float* x,int node,int pos){
        if(!mode){fill(x,x+16,0.f);return;}
        now=pos;
        auto& t=a.tree[node];
        auto *v=tree.data()+2*node;
        age(v[0]);age(v[1]);
        const float prior[16]={350,15000,300,5100,400, 50,1000,20,1000,10, 3000,80000,2800,40000, 4000,1000};
        for(int k=0;k<15;++k){
            float l=v[0].v[k%5],r=v[1].v[k%5];
            float s=freq*prior[k];
            x[k]=logPos((r+t.mass[1]*s)/(l+t.mass[0]*s))-t.z;
        }
        x[15]=x[0]*(t.size<=64);
    }
    void observe(int c,int pos,Topic& topic){
        if(!mode||c<Dic+first)return;
        int title=pos-topic.pageStart<30;
        auto available=[&](int id){return a.sym[id].quant>Exact||topic.sym[id].n<a.sym[id].quant;};
        if(mode&2){
            auto &s=span[c];
            for(int i=0;i<s.n;++i){
                auto v=s.near[i];if(available(v.id))vote(v.id,2,v.w,title);
            }
        }
        if(mode&1){
            auto &s=spell[c];
            for(int i=0;i<s.n;++i){
                auto v=s.near[i];if(available(v.id))vote(v.id,0,v.w,title);
            }
        }
    }
};
