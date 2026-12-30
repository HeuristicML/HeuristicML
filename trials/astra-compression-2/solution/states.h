#pragma once
#include "coding.h"
#include <sys/mman.h>
#include "lexicon.h"
// A compact machine for a conditional bit history. Store the whole sequence
// up to length four, thereafter approximate recency-biased counts.
struct States {
    u8 next[2][256]{}, pure[2][256]{};
    float unanimous[256]{};
    int n0[256]{},n1[256]{};
    float logits[4096];
    float runLog[256];
    States(){
        for(int i=0;i<4096;++i) logits[i]=logPos(.25f*(1+i));
        for(int i=0;i<256;++i)runLog[i]=logPos(1+i);
        int n=0;
        for(int i=1;i<32;++i){int k=31-__builtin_clz(i);n1[n]=__builtin_popcount(i)-1;n0[n]=k-n1[n];++n;}
        const int caps[]={49,22,18,15,12,10,9,8,8};
        for(int i=0;i<=8;++i)for(int j=i;j<=caps[i];++j)if(i+j>=5){
            n0[n]=i;n1[n]=j;++n;if(i!=j){n0[n]=j;n1[n]=i;++n;}
        }
        check(n<=256);
        for(int i=0;i<n;++i){
            int a=n0[i],b=n1[i];
            if(!a||!b)unanimous[i]=a?-1:b?1:0;
            for(int y=0;y<2;++y){
                if(i<15){next[y][i]=(i+1)*2+y-1;continue;}
                int more=(y?b:a)+1,less=y?a:b;
                if(less>5)less=5+(int)round(2*logPos(1+.5*(less-5)));
                double best=1e30;
                for(int j=31;j<n;++j){
                    int p=y?n1[j]:n0[j],q=y?n0[j]:n1[j];
                    if(!p||(bool)q!=(bool)less)continue;
                    double diff=pow(logPos((.35+p)/(.35+q))-logPos((.35+more)/(.35+less)),2)
                       +.14*pow(logPos((p+q+.5)/(more+less+.5)),2);
                    if(diff<best){best=diff;next[y][i]=j;}
                }
            }
        }
        for(int y=0;y<2;++y)for(int i=1;i<256;++i)pure[y][i]=next[y][pure[y][i-1]];
    }
};
static const States st;
struct Hist {
    u16 count[2];
    float z;
    void init(int k){
        count[0]=1+st.n0[k];count[1]=1+st.n1[k];
        z=st.logits[count[1]]-st.logits[count[0]];
    }
    void update(int y){
        count[y]+=2;
        if(count[0]+count[1]>2040){count[0]=(count[0]+1)/2;count[1]=(count[1]+1)/2;}
        z=st.logits[count[1]]-st.logits[count[0]];
    }
};

inline u64 aval(u64 h){
    h^=h>>32; h*=0xd6e8feb86659fd93ull;
    h^=h>>32; h*=0xa0761d6478bd642full;
    return h^(h>>32);
}
constexpr u64 step=0x9e3779b97f4a7c15ull;

// Compact, bounded-memory frequency map. Each entry is a height-three
// bit-tree or a deterministic continuation compressing a whole path down
// to a leaf. Only expand these paths on observing a different token.
struct Slot {
    u32 last;
    u16 tag;
    u8 visits;
    u8 count;
    u8 node[7];
    u8 stamp;
    inline void set(u32 z,int run,int freq,int internal){
        last=z;count=run+128*internal;visits=freq;
    }
};
struct alignas(64) Bucket {
    Slot slots[4];
    inline Slot* find(u16 tag){
        int k=0;
        if(slots[0].tag==tag)k=0;
        else if(slots[1].tag==tag)k=1;
        else if(slots[2].tag==tag)k=2;
        else if(slots[3].tag==tag)k=3;
        else{
            int best=1024;
            #pragma GCC unroll 4
            for(int j=0;j<4;++j){
                int n=slots[j].visits+slots[j].stamp;
                if(n<best){best=n;k=j;}
            }
            if(best>=6)for(auto &s:slots)s.visits-=(s.visits+5)>>3;
            for(auto &s:slots)s.stamp=0;
            slots[k]={0,tag,0,0,{},0};
        }
        Slot* s=slots+k;
        s->stamp=4;
        if(s->visits<255)++s->visits;
        return s;
    }
};
static_assert(sizeof(Bucket)==64);
struct Table {
    Bucket* buckets;
    u64 mask;
    explicit Table(int bits){
        mask=(1ull<<bits)-1;
        size_t n=sizeof(Bucket)*(mask+1);
        buckets=static_cast<Bucket*>(aligned_alloc(1<<21,n));
        check(buckets!=nullptr);
        madvise(buckets,n,MADV_HUGEPAGE);
        memset(buckets,0,n);
    }
    ~Table(){std::free(buckets);}
    void prefetch(u64 h) const{__builtin_prefetch(&buckets[h&mask],1);}
    Slot* fetch(u64 h) const{return buckets[h&mask].find((u16)((h>>48)|1));}
};
struct Path {
    Slot* twig;
    u8* slot;
    u8 scratch;
    bool pure;
    u8 visits;
    u8 count;
    u32 guess;
    u64 key;
    float run;
    int n;
    Slot* path[10];
    inline u64 branch(int node)const{return (key^(u64)node*step)*0xd6e8feb86659fd93ull;}
    void init(u64 id,const Table& m){ key=aval(id);m.prefetch(key); }
    inline void set(Slot* s){
        twig=s;
        count=s->count&127;pure=s->count<128;
        visits=s->visits;
        guess=s->last;
        run=st.runLog[count]*(pure?1.f:.56f);
        if(!pure)path[n++]=s;
    }
    inline void start(const Table& m,const Alphabet&){n=0;set(m.fetch(key));}
    inline static int codeLen(u32 z){return 31-__builtin_ctz(z);}
    u64 address(u32 code,int b){return branch((1<<b)+(code>>(32-b)));}
    __attribute__((noinline)) void fork(const Table& m,u32 code){
        int b=3*n;
        int oldlen=codeLen(guess),len=codeLen(code);
        // Treat a fingerprint collision as a new entry.
        if(oldlen<=b||(b&&((guess^code)>>(32-b)))){
            twig->set(code,1,1,0);return;
        }
        while(true){
            memset(twig->node,0,7);
            int oldidx=0,newidx=0;
            for(int i=b;i<min(b+3,oldlen);++i){
                int y=(guess>>(31-i))&1;
                twig->node[oldidx]=st.pure[y][count];
                oldidx=oldidx*2+y+1;
            }
            for(int i=b;i<min(b+3,len);++i){
                int y=(code>>(31-i))&1;
                u8& s=twig->node[newidx];s=st.next[y][s];
                newidx=newidx*2+y+1;
            }
            twig->set(code,1,count+1,1);
            b+=3;
            if(oldlen>b&&len>b&&((guess^code)>>(32-b))==0){
                twig=m.fetch(address(guess,b));continue;
            }
            if(oldlen>b)m.fetch(address(guess,b))->set(guess,count,count,0);
            if(len>b)m.fetch(address(code,b))->set(code,1,1,0);
            break;
        }
    }
    inline void finish(const Table& m,int c,const Alphabet& a){
        u32 code=a.sym[c].code+(1u<<(31-a.sym[c].len));
        for(int j=0;j<n;++j){
            Slot* s=path[j];
            s->count=128+(s->last==code?min(127,1+(s->count&127)):1);
            s->last=code;
        }
        if(pure){
            if(count&&guess!=code)fork(m,code);
            else twig->set(code,min(127,1+count),visits,0);
        }
    }
    u8 state(int b,u32 prefix,int low){
        if(pure){
            u32 v=guess>>(31-b);
            scratch=((v>>1)==prefix)?st.pure[v&1][count]:0;
            slot=&scratch;
        } else slot=&twig->node[low];
        return *slot;
    }
    float repeat(int b,u32 prefix){
        u32 v=guess>>(31-b);
        return (v>>1)==prefix?((v&1)?run:-run):0;
    }
};
