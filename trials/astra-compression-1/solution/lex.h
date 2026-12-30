#pragma once
#include "cache.h"
#include "trans.h"
#include "text.h"
// Predict dictionary tokens in lexical contexts, independently of spacing
// and intervening formatting. Counts include continuation counts for
// absolute-discount ngram estimation. Compressed binary radix trees allow
// marginalization over any set of tokens with the observed code prefix.
struct Lex {
    static constexpr int R=5;
    static constexpr int F=R*3;
    static constexpr int LIM=68000000;
    struct Node {
        u32 rep, ch[2];
        u32 n,cont;
        u32 types:26, bit:6;
        int last;
        float a,b;
    };
    vector<Node> v;
    vector<int> head;
    int ri[8]{};
    u32 path[8]{},branch[8][2]{};
    int depth=0, time=0, count=0, dict=1;
    u32 acc=0,prev=0,older=0;
    bool esc=false;
    float den[8]{},back[8]{};
    Lex():head(1<<24){v.reserve(LIM);v.resize(1);}
    inline static int part(u32 code,int h){return (code>>(31-h))&1;}
    inline float aged(const Node&x){
        int d=min(time-x.last,65535);
        return .5f*(x.a*cachedec.d1[d]/72.f+x.b*cachedec.d2[d]/750.f);
    }
    bool insert(u32&h,u32 key,int cont,bool main){
        bool fresh;
        if(!h){
            h=v.size();
            v.push_back({key,{0,0},0,0,0,32,0,0,0});fresh=true;
        }else{
            auto&n=v[h];
            u32 diff=n.rep^key;
            if(diff&&__builtin_clz(diff)<int(n.bit)){
                int bit=__builtin_clz(diff),b=part(key,bit);
                u32 q=h;h=v.size();v.push_back(n);
                auto&newn=v[h];
                newn.bit=bit;newn.ch[1-b]=q;newn.ch[b]=0;
                insert(newn.ch[b],key,cont,main);fresh=true;
            }else if(n.bit==32)fresh=false;
            else fresh=insert(n.ch[part(key,n.bit)],key,cont,main);
        }
        Node&n=v[h];n.types+=fresh;
        if(main&&time){
            int d=min(time-n.last,65535);n.last=time;
            n.a=n.a*cachedec.d1[d]+1;n.b=n.b*cachedec.d2[d]+1;
        }
        n.n++;n.cont+=(cont||fresh);
        return fresh;
    }
    void start(const Text&t){
        if(depth||dict)return;
        auto index=[&](int z,u64 w){return int(1+(mix(w+z*0xd4dc142af975a2fdULL)%(head.size()-1)));};
        ri[0]=0;
        ri[1]=index(1,prev);
        ri[2]=index(2,join(older,prev));
        ri[3]=index(3,t.syn.bracket()*256+t.sep);
        ri[4]=index(4,older);
    }
    static inline float effective(const Node&n,int j){return j==1?.15f*n.n+.85f*n.cont:n.n;}
    static constexpr float discount=.81f;
    void activate(){
        for(int j=0;j<R;j++){
            u32 h=head[ri[j]];path[j]=h;
            const auto &x=v[h];
            den[j]=1/(effective(x,j)+1.f);
            back[j]=(discount*x.types+1.f)*den[j];
        }
    }
    inline void features(float*f,int j,int pre){
        if(dict||esc||(!depth&&(!j||!(pre>>(j-1)&1)))){fill_n(f,F,0.f);return;}
        if(!depth&&j==1)activate();
        const int bit=depth+j;
        const float small=1.e-8f;
        float p[2][8],g[2],c[2];
        for(int k=0;k<R;k++){
            auto &x=v[path[k]];
            if(int(x.bit)==bit){branch[k][0]=x.ch[0];branch[k][1]=x.ch[1];}
            else{
                int y=part(x.rep,bit);branch[k][y]=path[k];branch[k][1-y]=0;
            }
            for(int y=0;y<2;y++){
                auto &r=v[branch[k][y]];
                if(k==0){
                    g[y]=r.n*den[0];
                    c[y]=.65f*g[y]+.35f*aged(r);
                }else p[y][k]=(effective(r,k)-discount*r.types)*den[k];
            }
        }
        float a=1.f;
        f[0]=lor(g[1]+small,g[0]+small);
        f[1]=lor(c[1]+small,c[0]+small);
        auto &l=v[branch[0][0]],&r=v[branch[0][1]];
        f[2]=lor(r.types+.5f,l.types+.5f);
        float v0=0,v1=0;
        for(int k=1;k<R;k++){
            float q=p[1][k],b=p[0][k];
            if(k!=2){v0=v1=0;a=1;}
            v0=v0*back[k]+b;v1=v1*back[k]+q;a*=back[k];
            f[3*k]=lor(v1+a*g[1]+small,v0+a*g[0]+small);
            f[3*k+1]=lor(v1+a*c[1]+small,v0+a*c[0]+small);
            f[3*k+2]=lor(q+.15f*den[k],b+.15f*den[k]);
        }
    }
    inline void step(int y){for(int k=0;k<R;k++)path[k]=branch[k][y];}
    void finish(int c){
        if(dict){
            if(c==10)count++;
            if(!c){
                dict=0;
                for(int k=0;k<count;k++){
                    Bytes code;Transform::code(code,k);u32 key=0;
                    for(int j=0;j<min(4,int(code.size()));j++)key|=u32(code[j])<<(24-8*j);
                    u32 h=head[0];insert(h,key,1,true);head[0]=h;
                }
            }
            return;
        }
        if(esc){esc=false;return;}
        if(c<128){
            if(c==Transform::ESC)esc=true;
            if(Transform::lower(c)){older=prev;prev=0;}
            return;
        }
        acc|=u32(c)<<(24-depth);
        if(c>=END&&depth<24){depth+=8;return;}
        if(v.size()+2*R<LIM){
            ++time;bool fresh=true;
            for(int j=R-1;j>=0;j--){
                u32 h=head[ri[j]];
                fresh=insert(h,acc,j>=2||fresh,j==0);
                head[ri[j]]=h;
            }
        }
        older=prev;prev=acc;acc=0;depth=0;
    }
};
