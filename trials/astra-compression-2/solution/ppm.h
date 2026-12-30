#pragma once
#include "lexicon.h"

// PPM on token sequences. A suffix automaton coalesces contexts with
// identical end positions. Each state's set of outgoing arcs is represented
// by a Patricia trie of token codes, with subtree counts: this lets us do
// probabilistic interpolation even with a very large alphabet.
namespace ppm {

template<class T> struct Pages {
    static constexpr int K=16,S=1<<K;
    T* pages[8192]{};
    int size=0;
    ~Pages(){for(T* page:pages)delete[] page;}
    inline T& operator[](int i){return pages[i>>K][i&(S-1)];}
    inline int make(const T& x){
        int idx=size++;
        if((idx&(S-1))==0&&!pages[idx>>K])pages[idx>>K]=new T[S];
        (*this)[idx]=x;
        return idx;
    }
    void clear(){for(T*& page:pages){delete[] page;page=nullptr;}size=0;}
    i64 used(){return (i64)size*sizeof(T);}
};
struct State {int len,link,root;};
// n = ordinary occurrences. k = exclusion count (distinct left extensions).
struct Arc {int to,token,n,k;};
struct Count {
    int n,k,u,s; // total n, total k, unique, k-singletons
    void more(int ex,int unique,int ds){++n;k+=ex;u+=unique;s+=ds;}
};
struct Branch {
    int child[2],bit;
    u32 code;
    Count count;
};
struct Top {
    // Precomputed normalizers and escape probabilities.
    float d,scale,escape;
    void set(float discount,int n,int types,float mass){
        d=discount;scale=1.f/(n+mass);escape=(types*d+mass)*scale;
    }
};
struct Cursor {
    int trie,split,order;
    int strongest;
    u32 code;
    Count count;
    Top raw,kn;
    float prob0,prob1;
};
struct Result {
    float raw,kn,shorter,det,low,big,order1,order2;
    int seen=0,types=0,total=0,ord=0;
};
class Automaton {
    Pages<State> states;
    Pages<Arc> arcs;
    Pages<Branch> nodes;
    const Alphabet& a;
    int last;
    const i64 limit;
    static constexpr int MaxDepth=24;
    int live;
    Cursor cursors[MaxDepth];
    inline Count count(int t){
        if(t>0)return nodes[t].count;
        if(t==0)return {};
        auto &e=arcs[~t];return {e.n,e.k,1,int(e.k==1)};
    }
    inline void point(Cursor& p,int t){
        p.trie=t;
        if(t>0){auto &b=nodes[t];p.code=b.code;p.split=b.bit;p.count=b.count;}
        else if(t<0){auto& e=arcs[~t];p.code=a.sym[e.token].code;p.split=32;p.count={e.n,e.k,1,int(e.k==1)};}
        else p.count={};
    }
    int copy(int t){
        if(t<0){Arc e=arcs[~t];e.k=1;return ~arcs.make(e);}
        if(!t)return 0;
        auto b=nodes[t];
        b.child[0]=copy(b.child[0]);b.child[1]=copy(b.child[1]);
        b.count.s=b.count.k=b.count.u;
        return nodes.make(b);
    }
    // Insert an arc if necessary. Return null on insertion.
    Arc* observe(int &tree,int c,int to,bool ex){
        if(!tree){tree=~arcs.make({to,c,1,1});return nullptr;}
        int path[32];int h=0,p=tree;
        u32 code=a.sym[c].code;
        while(p>0){
            auto &b=nodes[p];path[h++]=p;
            p=b.child[(code>>(31-b.bit))&1];
        }
        Arc& e=arcs[~p];
        if(e.token==c){
            int ds=ex&&e.k==1?-1:0;
            ++e.n;e.k+=ex;
            for(int i=0;i<h;++i)nodes[path[i]].count.more(ex,0,ds);
            return &e;
        }
        int split=__builtin_clz(code^a.sym[e.token].code);
        int *where=&tree;
        for(int i=0;i<h;++i){
            auto &b=nodes[path[i]];
            if(b.bit>=split)break;
            b.count.more(1,1,1);
            where=&b.child[(code>>(31-b.bit))&1];
        }
        Branch b;
        b.code=code;b.bit=split;
        b.count=count(*where);b.count.more(1,1,1);
        int y=(code>>(31-split))&1;
        b.child[y]=~arcs.make({to,c,1,1});b.child[1-y]=*where;
        *where=nodes.make(b);
        return nullptr;
    }
    void reset(){
        states.clear();arcs.clear();nodes.clear();nodes.make({});
        last=states.make({0,-1,0});
    }
public:
    explicit Automaton(const Alphabet& a,int mb):a(a),limit(mb*1000000ll){reset();}
    void extend(int c){
        int p=last;
        int cur=states.make({states[p].len+1,0,0});
        bool hit=false;
        int old=-1,replace=-1;
        for(int depth=0;p>=0;p=states[p].link,++depth){
            auto &s=states[p];
            Arc* e=observe(s.root,c,cur,!hit);
            if(e){
                if(!hit){
                    hit=true;
                    int q=e->to;
                    auto &t=states[q];
                    if(s.len+1==t.len) states[cur].link=q;
                    else{
                        old=q;
                        replace=states.make({s.len+1,t.link,copy(t.root)});
                        t.link=states[cur].link=replace;
                    }
                }
                if(e->to==old)e->to=replace;
                else if(depth>MaxDepth+8)break;
            }
        }
        last=cur;
        if(memory()>limit)reset();
    }
    i64 memory(){return states.used()+arcs.used()+nodes.used();}
    void report(){fprintf(stderr,"DAWG: %d states %d arcs %d nodes, %.1fMB\n",states.size,arcs.size,nodes.size,memory()/1.e6);}
    void begin(){
        live=0;
        for(int p=states[last].link;p>0&&live<MaxDepth;p=states[p].link){
            auto &s=states[p];
            if(!s.root)continue;
            auto &z=cursors[live++];
            point(z,s.root);
            z.strongest=s.len;
            z.order=states[s.link].len+1;
            int ord=z.order;
            float discount=ord<=1?.84f:ord<=2?.78f:ord<=3?.68f:ord<=5?.55f:ord<=8?.40f:ord<=16?.25f:.12f;
            float d=z.count.u==1?discount*.87f:discount;
            z.kn.set(d,z.count.k,z.count.u,.08f);
            z.raw.set(d,z.count.n,z.count.u,.05f);
        }
    }
    // Absolute-discount smoothing in order from short to long contexts,
    // propagating *unconditional* mass, separately for both subtrees.
    Result predict(int b,const float* base){
        Result r{};
        float n0=base[0],n1=base[1],k0=n0,k1=n1;
        float low0=k0,low1=k1,bi0=k0,bi1=k1;
        for(int i=live-1;i>=0;--i){
            Cursor& p=cursors[i];
            if(!p.trie)continue; // absent in all longer contexts as well
            Count v=p.count;
            Count v1{};
            if(p.split==b)v1=count(nodes[p.trie].child[1]);
            else if((p.code>>(31-b))&1)v1=v;
            n0=(v.n-v1.n-p.raw.d*(v.u-v1.u))*p.raw.scale+p.raw.escape*n0;
            n1=(v1.n-p.raw.d*v1.u)*p.raw.scale+p.raw.escape*n1;
            k0=(v.k-v1.k-p.kn.d*(v.u-v1.u))*p.kn.scale+p.kn.escape*k0;
            k1=(v1.k-p.kn.d*v1.u)*p.kn.scale+p.kn.escape*k1;
            if(p.order<=2){low0=k0;low1=k1;}
            if(p.order<=1){bi0=k0;bi1=k1;}
            r.total=v.n;r.types=v.u;r.ord=p.order;r.seen++;
            r.det=v1.n==0?-1:v1.n==v.n?1:0;
        }
        auto logit=[](float a,float b){return clamp(logPos((a+1.e-23f)/(b+1.e-23f)),-14.f,14.f);};
        r.raw=logit(n1,n0);r.kn=logit(k1,k0);
        r.low=logit(low1,low0);r.big=logit(bi1,bi0);
        return r;
    }
    void advance(int b,int y){
        for(int i=live-1;i>=0;--i){
            Cursor &p=cursors[i];
            if(!p.trie)continue;
            if(b==p.split)point(p,nodes[p.trie].child[y]);
            else if(int((p.code>>(31-b))&1)!=y)p.trie=0;
        }
    }
};
} // namespace ppm
