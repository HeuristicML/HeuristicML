#pragma once
#include "common.h"
#include <immintrin.h>
#include <sys/mman.h>
#include <new>
#include <cstdlib>
// Small finite alphabet of bit histories. Exact through length 3,
// then quantized count pairs with a trace of recency.
struct FSM {
    u8 a[256]{},b[256]{},last[256]{},go[256][2]{},shift[256]{};
    float pure[256]{};u32 cutoff[256][2]{};
    u8 op[2][10][256]{};
    FSM(){
        int idx[48][48][2]{};
        int n=0;
        auto add=[&](int x,int y,int z){
            assert(n<256);
            a[n]=x;b[n]=y;last[n]=z;
            idx[x][y][z]=n++;
        };
        add(0,0,0);
        for(int s=1;s<8;s++){
            add(a[s-1]+1,b[s-1],0);add(a[s-1],b[s-1]+1,1);
        }
        const int lim[]={48-1,17,10,8,7,7,7,7};
        for(int i=0;i<8;i++)for(int j=i;j<=lim[i];j++) if(i+j>=4){
            if(i)add(i,j,0);
            add(i,j,1);
            if(i!=j){add(j,i,0);if(i)add(j,i,1);}
        }
        for(int i=0;i<n;i++){
            if(max(a[i],b[i])>=22) shift[i]=(max(a[i],b[i])-22)/3+1;
            pure[i]=(b[i]!=0)-(a[i]!=0);
            cutoff[i][0]=cutoff[i][1]=~0u;
            cutoff[i][last[i]]>>=shift[i];
            for(int z=0;z<2;z++){
                if(i<7){go[i][z]=2*i+1+z;continue;}
                int x=z?b[i]:a[i],y=z?a[i]:b[i];
                ++x;
                if(!y) x=min(x,lim[0]);
                else {
                    if(y>5) y=5+ilog(y-4);
                    while(min(x,y)>7||max(x,y)>lim[min(x,y)]){
                        if(x<=y){y=max(1,(y*(x)+(x+1)/2)/(x+1));x--;}
                        else if(y>1){x=max(1,(x*y+(y+1)/2)/(y+1));y--;}
                        else x=lim[1];
                    }
                }
                int k=z?idx[y][x][z]:idx[x][y][z];
                assert(k!=0);go[i][z]=k;
            }
        }
        for(int s=0;s<256;s++)for(int y=0;y<2;y++)for(int i=0;i<10;i++)
            op[y][i][s]=next(s,y,0x80000000u>>i);
    }
    inline const u8* ops(int y,u32 rng)const{return op[y][min(9,__builtin_clz(rng|1u))];}
    inline u8 next(u8 s,int y,u32 rng)const{
        return (rng>cutoff[s][y])?s:go[s][y];
    }
};
static const FSM fsm;
struct Prob {
    u32 count=0;
    inline float logodds()const{ return tbl.l[count>>16]-tbl.l[count&65535]; }
    inline void update(int y){
        count+=1+y*65535u;
        if(count&0x20002000u)count=(count>>1)&0x1fff1fffu;
    }
};
struct Head {
    u8 cnt,run,last,prev;
    u8 s[15];
    inline void add(int c){
        run=cnt&&last==c ? min(255,run+1) : 1;
        cnt=min(255,cnt+1);
        prev=last;last=c;
    }
};
template<int N> struct Tail {
    u8 cnt;
    u8 s[N];
};
// Fixed memory set associative index. Empty and low-count histories
// are selected first for replacement, with aging on collisions.
template<class R> struct Index {
    static constexpr int W=64/(sizeof(R)+2);
    struct alignas(64) Set { u16 tags[W]; R r[W]; u8 hand; };
    static_assert(sizeof(Set)==64);
    size_t mask;
    Set *sets;
    Index(int bits):mask((1ULL<<bits)-1){
        // Large private tables; hint huge pages to reduce TLB misses
        // on the many independent lookups. No dependency on the hint.
        size_t align=2*1024*1024, bytes=(mask+1)*sizeof(Set);
        void* mem=std::aligned_alloc(align,(bytes+align-1)&~(align-1));
        if(!mem)throw std::bad_alloc();
        madvise(mem,bytes,MADV_HUGEPAGE);
        sets=::new(mem) Set[mask+1]();
    }
    ~Index(){std::free(sets);}
    inline void pre(u64 h)const{__builtin_prefetch(sets+(h&mask),1,3);}
    inline R *find(u64 h){
        auto &set=sets[h&mask];
        auto &v=set.r;
        u16 tag=u16(h>>48);tag+=!tag;
        __m128i q=_mm_set1_epi16(short(tag));
        static_assert(W==3);
        __m128i t=_mm_load_si128((const __m128i*)&set);
        int hits=_mm_movemask_epi8(_mm_cmpeq_epi16(q,t))&63;
        if(hits)return v+(__builtin_ctz(hits)/2);
        int j=set.hand;
        for(int i=0;i<W;i++)if(v[i].cnt<v[j].cnt)j=i;
        set.hand=(j+1)%W;
        if(v[j].cnt)for(auto &r:v) r.cnt-=r.cnt>1;
        v[j]=R{};set.tags[j]=tag;return v+j;
    }
};
struct Maps {
    Index<Head> heads;
    Index<Tail<15>> tails;
    Maps(int bits):heads(bits-1), tails(bits-2){}
    static inline u64 extended(u64 h,int pre){return h ^ (0x9e3779b97f4a7c15ULL*pre);}
};
// Four-bit subtrees. To save memory on rare contexts the lower
// four-bit subtrees are not materialized until the third visit.
struct Slot {
    u64 key;
    Head *h;
    u8 *s;
    u8 temp[16],visits,ctx;
    void open(Maps &m,u64 k){key=k;m.heads.pre(key);}
    void read(Maps &m){
        h=m.heads.find(key);s=h->s;ctx=(h->cnt==h->run);visits=s[0]<1?0:s[0]<3?1:s[0]<7?2:3;
    }
    inline void replay(Maps &m,int c,int reset){
        int pre=(c+256)>>(4);
        auto p=m.tails.find(Maps::extended(key,pre));
        if(reset)memset(p->s,0,sizeof(p->s));
        p->cnt=2;
        int u=1;
        for(int j=4;j<8;j++){
            int y=c>>(7-j)&1;
            p->s[u-1]=fsm.go[p->s[u-1]][y];
            u=2*u+y;
        }
    }
    inline void change(Maps&m,int pre){
        if(visits>=2){
            if(visits==2){
                replay(m,h->prev,1);
                replay(m,h->last,(h->last>>(4))!=(h->prev>>(4)));
            }
            auto p=m.tails.find(Maps::extended(key,pre));
            p->cnt=min(255,p->cnt+1);s=p->s;
        } else {
            s=temp;memset(temp,0,16);
            int c=h->last;
            if(h->cnt&&((c+256)>>(4))==pre){
                int u=1;
                for(int j=4;j<8;j++){
                    int y=c>>(7-j)&1;
                    temp[u-1]=1+y;
                    u=2*u+y;
                }
            }
        }
    }
    inline u8 get(int u){ return s[u-1]; }
    inline void update(const u8*op,int u){s[u-1]=op[s[u-1]];}
    inline int vote(int pre,int j)const {
        int x=(h->last+256)>>(7-j);
        return ((x>>1)==pre&&h->cnt)?((x&1)?1:-1):0;
    }
};
