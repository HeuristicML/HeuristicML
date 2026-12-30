#pragma once
#include "contexts.h"
#include "odds.h"
// Kernel conditional estimates over approximate matches. Take the union
// of small neighbor lists indexed by several projections of the past.
struct Neighbors {
    static constexpr int Lists=12;
    static constexpr int L=6;
    static constexpr int W=1<<19;
    struct alignas(64) Point {
        u32 stamp,code;
        int last[4];
        u32 word[2],content,syn,classes,bits,marks;
        u16 col,head,br,del;
        u32 order;
    };
    struct List {int tail[L];};
    struct Vote {u32 code;float f[4];};
    const Alphabet& a;
    static constexpr int size=4;
    float inv;
    vector<Point> rec;
    vector<List> table;
    Vote votes[Lists*L];int n=0;
    int pending[Lists*L];
    int now;
    Neighbors(const Alphabet& a):a(a){
        inv=1.f/(a.tree[0].mass[0]+a.tree[0].mass[1]);
        rec.resize(W);table.resize(W*2);
    }
    inline void score(const Point& u,const Point& v,int distance,Vote& r){
        int common=(u.last[0]==v.last[0])+ (u.last[1]==v.last[1]);
        int near=(u.last[2]==v.last[2])+(u.last[3]==v.last[3]);
        u32 cl=u.classes^v.classes;
        int ns=__builtin_ctz(cl|0x80000000u)/4;
        int words=int(u.word[0]==v.word[0]),w2=int(u.word[1]==v.word[1]);
        int content=u.content==v.content;
        int syntax=__builtin_ctz((u.syn^v.syn)|0x80000000u)/8;
        int mark=(u.br==v.br)+(u.marks==v.marks)+(u.del==v.del);
        int col=int(u.col==v.col)+int(u.head==v.head);
        int letter=u.last[0]==v.last[0];
        int exact=3*common+near*2+letter+(u.order==v.order)*4;
        float d=logPos(1+.01f*distance)*1.442695041f;
        int shapeScore=ns+syntax+(u.bits==v.bits)*2;
        int lex=words*4+w2*2+content+syntax+int((u.syn&255)==(v.syn&255));
        int format=2*mark+col*2+2*(u.head==v.head&&u.col==v.col);
        r.code=v.code;
        r.f[0]=.72f*exact+.2f*format+.21f*shapeScore+.32f*lex-.22f*d;
        r.f[1]=.36f*exact+.5f*format+.72f*shapeScore-.55f*d;
        r.f[2]=.32f*exact+.22f*format+.33f*ns+.99f*lex-.17f*d;
        r.f[3]=.4f*exact+.91f*format+.4f*shapeScore-.16f*d;
    }
    inline void begin(int pos,int *p,const Text& text){
        now=pos;
        const auto &h=text.h;
        const auto *w=text.word;
        u64 col=min(text.column,255);
        u64 key[Lists]={h[1],h[2],h[3],h[5],w[1],mix(w[1],w[2]),text.syn&0xffffff,text.classes&0xffffffff,
           mix(h[1],text.brackets&255,text.classes&0xffff),mix(text.lineHead,text.column),
           mix(text.delimiters&0xfffff,text.classes&4095),mix(text.brackets&65535,text.classes&65535,col)};
        List *sets[Lists];
        for(int i=0;i<Lists;++i){
            sets[i]=&table[aval(key[i]+step*i)&(2*W-1)];
            __builtin_prefetch(sets[i],1);
        }
        Point& u=rec[pos&(W-1)];
        for(int i=0;i<4;++i)u.last[i]=p[-i-1];
        u.stamp=pos;u.word[0]=w[1];u.word[1]=w[2];u.content=text.content;u.syn=text.syn;
        u.classes=text.classes;u.bits=text.groups;u.order=h[7];
        u.br=text.brackets;u.marks=text.delimiters;u.del=text.lastPunct;u.head=text.lineHead;u.col=text.column;
        int count=0;
        for(int j=0;j<Lists;++j){
            auto t=sets[j]->tail;
            for(int i=0;i<size;++i){
                int q=t[i]-1;
                if(q<0||q>=pos||pos-q>=W)break;
                pending[count++]=q;__builtin_prefetch(&rec[q&(W-1)],1);
            }
            for(int i=size-1;i>0;--i)t[i]=t[i-1];
            t[0]=pos+1;
        }
        n=0;
        for(int i=0;i<count;++i){
            auto &v=rec[pending[i]&(W-1)];
            if(v.stamp==u32(pos))continue;
            v.stamp=pos;score(u,v,pos-pending[i],votes[n++]);
        }
        float sum[4]={};
        for(int i=0;i<n;++i)for(int j=0;j<4;++j){float &f=votes[i].f[j];f=power2(f);sum[j]+=f;}
        for(int j=0;j<4;++j)sum[j]=1.f/(sum[j]+1.e-3f);
        for(int i=0;i<n;++i)for(int j=0;j<4;++j)votes[i].f[j]*=sum[j];
    }
    template<int N>
    void predict(Vec<N>& x,int b,int node){
        auto z=x.v+160;
        if(!n){fill(z,z+16,0.f);return;}
        auto &t=a.tree[node];
        float sum[2][4]{};
        for(int i=0;i<n;++i){
            float *s=sum[(votes[i].code>>(31-b))&1];
            for(int j=0;j<4;++j)s[j]+=votes[i].f[j];
        }
        for(int j=0;j<4;++j){
            float l=sum[0][j],r=sum[1][j];
            float a=t.mass[0]*inv,b=t.mass[1]*inv;
            z[j]=logPos((r+b)/(l+a))-t.z;
            z[j+4]=logPos((r+.028f)/(l+.028f));
            z[j+8]=logPos((r+.05f*b)/(l+.05f*a))-t.z;
            z[j+12]=logPos((r+6*b)/(l+6*a))-t.z;
        }
        {x[30]=z[0];x[33]=z[1];x[34]=z[2];x[35]=z[3];}
    }
    inline void advance(int b,int y){
        int k=0;
        for(int i=0;i<n;++i){
            votes[k]=votes[i];k+=int(int((votes[i].code>>(31-b))&1)==y);
        }
        n=k;
    }
    void observe(int c){rec[now&(W-1)].code=a.sym[c].code;}
};
