#include <algorithm>
#include <array>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <vector>

namespace {
constexpr int MAX_ORDER=6;
struct ContextTable {
    uint64_t *tag=nullptr;
    uint16_t *total=nullptr;
    uint8_t *distinct=nullptr;
    uint8_t *symbol=nullptr;
    uint16_t *count=nullptr;
    uint32_t mask=0, cap=0;
    ContextTable()=default;
    ContextTable(const ContextTable&)=delete;
    ContextTable& operator=(const ContextTable&)=delete;
    ContextTable(ContextTable&& x) noexcept : tag(x.tag),total(x.total),distinct(x.distinct),symbol(x.symbol),count(x.count),mask(x.mask),cap(x.cap) {
        x.tag=nullptr;x.total=nullptr;x.distinct=nullptr;x.symbol=nullptr;x.count=nullptr;x.mask=x.cap=0;
    }
    ContextTable& operator=(ContextTable&& x) noexcept {
        if(this!=&x){clear();tag=x.tag;total=x.total;distinct=x.distinct;symbol=x.symbol;count=x.count;mask=x.mask;cap=x.cap;x.tag=nullptr;x.total=nullptr;x.distinct=nullptr;x.symbol=nullptr;x.count=nullptr;x.mask=x.cap=0;}return *this;
    }
    ~ContextTable(){clear();}
    void clear(){std::free(tag);std::free(total);std::free(distinct);std::free(symbol);std::free(count);tag=nullptr;total=nullptr;distinct=nullptr;symbol=nullptr;count=nullptr;}
    void init(unsigned bits,unsigned c) {
        size_t n=size_t(1)<<bits; mask=uint32_t(n-1);cap=c;
        tag=(uint64_t*)std::calloc(n,sizeof(uint64_t));
        total=(uint16_t*)std::calloc(n,sizeof(uint16_t));
        distinct=(uint8_t*)std::calloc(n,sizeof(uint8_t));
        symbol=(uint8_t*)std::calloc(n*cap,sizeof(uint8_t));
        count=(uint16_t*)std::calloc(n*cap,sizeof(uint16_t));
        if(!tag||!total||!distinct||!symbol||!count){std::fprintf(stderr,"out of memory\n");std::exit(2);}
    }
    inline uint32_t index(uint64_t key,unsigned order) const {
        if(order==1) return uint32_t(key)&mask;
        if(order==2) return uint32_t(key)&mask;
        uint64_t x=key+0x9e3779b97f4a7c15ULL*uint64_t(order+1);
        x^=x>>32; x*=0xd6e8feb86659fd93ULL; x^=x>>32;
        return uint32_t(x)&mask;
    }
    inline bool lookup(uint64_t key,unsigned order,uint32_t &ix) const {
        ix=index(key,order);
        return distinct[ix] && tag[ix]==key;
    }
    inline uint8_t *syms(uint32_t ix) { return symbol+size_t(ix)*cap; }
    inline uint16_t *counts(uint32_t ix) { return count+size_t(ix)*cap; }
    inline void add(uint64_t key,unsigned order,uint8_t s) {
        uint32_t ix=index(key,order);
        if (!distinct[ix] || tag[ix]!=key) {
            tag[ix]=key; total[ix]=0; distinct[ix]=0;
        }
        uint8_t *ss=syms(ix); uint16_t *cc=counts(ix); unsigned d=distinct[ix];
        int found=-1;
        for(unsigned j=0;j<d;j++) if(ss[j]==s){found=int(j);break;}
        if(found<0 && d==cap) {
            unsigned low=0;
            for(unsigned j=1;j<d;j++) if(cc[j]<cc[low]) low=j;
            total[ix]=uint16_t(total[ix]-cc[low]+1);
            ss[low]=s;cc[low]=1;
            return;
        }
        if(total[ix]>=4094) {
            unsigned nt=0, nd=0;
            for(unsigned j=0;j<d;j++) { cc[j]=uint16_t((unsigned(cc[j])+1)>>1); if(cc[j]) {nt+=cc[j];++nd;} }
            if(nd<d) {
                unsigned w=0;for(unsigned j=0;j<d;j++) if(cc[j]){ss[w]=ss[j];cc[w]=cc[j];++w;}
                d=nd;distinct[ix]=uint8_t(d);
            }
            total[ix]=uint16_t(nt);
            found=-1;
            for(unsigned j=0;j<d;j++) if(ss[j]==s){found=int(j);break;}
        }
        if(found>=0) { ++cc[unsigned(found)]; ++total[ix]; }
        else if(d<cap) { ss[d]=s;cc[d]=1;distinct[ix]=uint8_t(d+1);++total[ix]; }
        else { // Capacity is full; replace a low-frequency state.
            unsigned low=0;for(unsigned j=1;j<d;j++)if(cc[j]<cc[low])low=j;
            total[ix]=uint16_t(total[ix]-cc[low]+1);ss[low]=s;cc[low]=1;
        }
    }
};

struct Model {
    ContextTable ctx[MAX_ORDER+1];
    uint32_t root[256]{};
    uint32_t rootTotal=0;
    uint16_t rootDistinct=0;
    uint64_t hist=0;
    uint64_t mask[MAX_ORDER+1]{};
    unsigned seen=0;
    Model() {
        ctx[1].init(8,256);
        ctx[2].init(16,256);
        ctx[3].init(22,128);
        for(int k=4;k<=MAX_ORDER;k++)ctx[k].init(k==6?25:22,64);
        for(int k=1;k<=MAX_ORDER;k++)mask[k]=(k==8)?~uint64_t(0):((uint64_t(1)<<(8*k))-1);
    }
    inline void rootUpdate(uint8_t b) {
        if(rootTotal>=16384) {
            uint32_t t=0;
            for(int i=0;i<256;i++) if(root[i]) {root[i]=(root[i]+1)>>1;t+=root[i];}
            rootTotal=t;
        }
        if(!root[b])++rootDistinct;
        ++root[b];++rootTotal;
    }
    inline void update(uint8_t b) {
        rootUpdate(b);
        unsigned top=seen<MAX_ORDER?seen:MAX_ORDER;
        for(unsigned k=1;k<=top;k++)ctx[k].add(hist&mask[k],k,b);
        hist=(hist<<8)|b;
        if(seen<MAX_ORDER)++seen;
    }
};

struct BitWriter {
    FILE *f; uint8_t byte=0; unsigned used=0;
    explicit BitWriter(FILE *x):f(x){}
    inline void put(unsigned b){byte=uint8_t((byte<<1)|(b&1U));if(++used==8){if(std::fputc(byte,f)==EOF){std::perror("write");std::exit(2);}byte=0;used=0;}}
    void finish(){if(used){byte=uint8_t(byte<<(8-used));if(std::fputc(byte,f)==EOF){std::perror("write");std::exit(2);}byte=0;used=0;}}
};
struct BitReader {
    FILE*f;uint8_t byte=0;unsigned left=0;explicit BitReader(FILE*x):f(x){}
    inline unsigned get(){if(!left){int c=std::fgetc(f);byte=c==EOF?0:uint8_t(c);left=8;}unsigned b=byte>>7;byte=uint8_t(byte<<1);--left;return b;}
};
struct ArithmeticEncoder {
    uint32_t low=0,high=0xffffffffU;uint64_t pending=0;BitWriter out;
    explicit ArithmeticEncoder(FILE*f):out(f){}
    inline void emit(unsigned b){out.put(b);while(pending){out.put(b^1U);--pending;}}
    inline void put(uint32_t cum,uint32_t freq,uint32_t total){
        uint64_t range=uint64_t(high)-low+1;
        uint64_t a=uint64_t(cum)*range/total;
        uint64_t z=uint64_t(cum+freq)*range/total;
        low=uint32_t(uint64_t(low)+a); high=uint32_t(uint64_t(low)-a+z-1);
        for(;;){
            if(high<0x80000000U)emit(0);
            else if(low>=0x80000000U){emit(1);low-=0x80000000U;high-=0x80000000U;}
            else if(low>=0x40000000U&&high<0xc0000000U){++pending;low-=0x40000000U;high-=0x40000000U;}
            else break;
            low<<=1;high=(high<<1)|1U;
        }
    }
    void finish(){++pending;if(low<0x40000000U)emit(0);else emit(1);out.finish();}
};
struct ArithmeticDecoder {
    uint32_t low=0,high=0xffffffffU,code=0;BitReader in;
    explicit ArithmeticDecoder(FILE*f):in(f){for(int i=0;i<32;i++)code=(code<<1)|in.get();}
    inline uint32_t scaled(uint32_t total)const{
        uint64_t range=uint64_t(high)-low+1;
        uint64_t x=(uint64_t(code-low)+1)*total-1;
        return uint32_t(x/range);
    }
    inline void update(uint32_t cum,uint32_t freq,uint32_t total){
        uint64_t range=uint64_t(high)-low+1;
        uint64_t a=uint64_t(cum)*range/total;
        uint64_t z=uint64_t(cum+freq)*range/total;
        high=uint32_t(uint64_t(low)+z-1);low=uint32_t(uint64_t(low)+a);
        for(;;){
            if(high<0x80000000U){}
            else if(low>=0x80000000U){code-=0x80000000U;low-=0x80000000U;high-=0x80000000U;}
            else if(low>=0x40000000U&&high<0xc0000000U){code-=0x40000000U;low-=0x40000000U;high-=0x40000000U;}
            else break;
            low<<=1;high=(high<<1)|1U;code=(code<<1)|in.get();
        }
    }
};

struct Exclusion {
    uint8_t flag[256]{};
    uint8_t list[256]{};
    unsigned n=0;
    inline void clear(){std::memset(flag,0,sizeof(flag));n=0;}
    inline void add(uint8_t x){if(!flag[x]){flag[x]=1;list[n++]=x;}}
};

inline void encodeSymbol(Model &m,ArithmeticEncoder &a,uint8_t target,Exclusion &ex) {
    ex.clear();
    unsigned top=m.seen<MAX_ORDER?m.seen:MAX_ORDER;
    bool finished=false;
    for(int k=int(top);k>=1 && !finished;k--) {
        uint64_t key=m.hist&m.mask[k]; uint32_t ix;
        if(!m.ctx[k].lookup(key,unsigned(k),ix)) continue;
        unsigned d=m.ctx[k].distinct[ix]; if(!d)continue;
        uint8_t *ss=m.ctx[k].syms(ix); uint16_t *cc=m.ctx[k].counts(ix);
        uint32_t n=0,allowedD=0,cum=0,freq=0;bool found=false;
        for(unsigned j=0;j<d;j++) if(!ex.flag[ss[j]]) {
            n+=cc[j];++allowedD;
            if(ss[j]==target){freq=cc[j];found=true;}
        }
        if(found) {
            // Add counts for allowed states that precede the target.
            cum=0;for(unsigned j=0;j<d&&ss[j]!=target;j++)if(!ex.flag[ss[j]])cum+=cc[j];
            a.put(cum,freq,n+allowedD);finished=true;
        } else if(allowedD) {
            a.put(n,allowedD,n+allowedD);
            for(unsigned j=0;j<d;j++)ex.add(ss[j]);
        }
    }
    if(finished)return;
    uint32_t n=m.rootTotal;unsigned d=m.rootDistinct;
    for(unsigned j=0;j<ex.n;j++){uint8_t s=ex.list[j];if(m.root[s]){n-=m.root[s];--d;}}
    if(d) {
        uint32_t cum=0,freq=0;bool found=false;
        for(unsigned s=0;s<256;s++)if(!ex.flag[s]&&m.root[s]) {
            if(s==target){freq=m.root[s];found=true;break;}
            cum+=m.root[s];
        }
        if(found){a.put(cum,freq,n+d);return;}
        a.put(n,d,n+d);
    }
    unsigned remain=256-ex.n,rank=0;
    for(unsigned s=0;s<target;s++)if(!ex.flag[s])++rank;
    if(ex.flag[target] || remain==0){std::fprintf(stderr,"internal PPM exclusion error\n");std::exit(3);}
    a.put(rank,1,remain);
}

inline uint8_t decodeSymbol(Model &m,ArithmeticDecoder &a,Exclusion &ex) {
    ex.clear();
    unsigned top=m.seen<MAX_ORDER?m.seen:MAX_ORDER;
    for(int k=int(top);k>=1;k--) {
        uint64_t key=m.hist&m.mask[k];uint32_t ix;
        if(!m.ctx[k].lookup(key,unsigned(k),ix))continue;
        unsigned d=m.ctx[k].distinct[ix];if(!d)continue;
        uint8_t *ss=m.ctx[k].syms(ix);uint16_t *cc=m.ctx[k].counts(ix);
        uint32_t n=0;unsigned ad=0;
        for(unsigned j=0;j<d;j++)if(!ex.flag[ss[j]]){n+=cc[j];++ad;}
        if(!ad)continue;
        uint32_t total=n+ad,v=a.scaled(total),cum=0;
        for(unsigned j=0;j<d;j++)if(!ex.flag[ss[j]]) {
            uint32_t f=cc[j];
            if(v<cum+f){a.update(cum,f,total);return ss[j];}
            cum+=f;
        }
        if(v<n || v>=total){std::fprintf(stderr,"invalid PPM symbol interval\n");std::exit(3);}
        a.update(n,ad,total);
        for(unsigned j=0;j<d;j++)ex.add(ss[j]);
    }
    uint32_t n=m.rootTotal;unsigned d=m.rootDistinct;
    for(unsigned j=0;j<ex.n;j++){uint8_t s=ex.list[j];if(m.root[s]){n-=m.root[s];--d;}}
    if(d) {
        uint32_t total=n+d,v=a.scaled(total),cum=0;
        for(unsigned s=0;s<256;s++)if(!ex.flag[s]&&m.root[s]) {
            uint32_t f=m.root[s];
            if(v<cum+f){a.update(cum,f,total);return uint8_t(s);}
            cum+=f;
        }
        if(v<n || v>=total){std::fprintf(stderr,"invalid PPM root interval\n");std::exit(3);}
        a.update(n,d,total);
    }
    unsigned remain=256-ex.n;
    if(!remain){std::fprintf(stderr,"empty PPM alphabet\n");std::exit(3);}
    uint32_t v=a.scaled(remain),rank=0;
    for(unsigned s=0;s<256;s++)if(!ex.flag[s]) {
        if(rank==v){a.update(rank,1,remain);return uint8_t(s);}
        ++rank;
    }
    std::fprintf(stderr,"invalid order -1 symbol\n");std::exit(3);
}

bool writeU64(FILE*f,uint64_t x){uint8_t b[8];for(int i=0;i<8;i++)b[i]=uint8_t(x>>(8*i));return std::fwrite(b,1,8,f)==8;}
bool readU64(FILE*f,uint64_t&x){uint8_t b[8];if(std::fread(b,1,8,f)!=8)return false;x=0;for(int i=0;i<8;i++)x|=uint64_t(b[i])<<(8*i);return true;}
int encode(const char *ip,const char *op){
    FILE*in=std::fopen(ip,"rb");if(!in){std::perror(ip);return 2;}
    if(std::fseek(in,0,SEEK_END)!=0){std::perror("seek");return 2;}long long sz=std::ftell(in);if(sz<0||std::fseek(in,0,SEEK_SET)!=0){std::perror("input size");return 2;}
    FILE*out=std::fopen(op,"wb");if(!out){std::perror(op);return 2;}
    const uint8_t magic[8]={'P','P','M','C','0','0','0','1'};
    if(std::fwrite(magic,1,8,out)!=8||!writeU64(out,uint64_t(sz))){std::perror("header");return 2;}
    Model m;ArithmeticEncoder a(out);Exclusion ex;
    uint8_t buf[1<<16];
    for(;;){size_t n=std::fread(buf,1,sizeof(buf),in);for(size_t i=0;i<n;i++){encodeSymbol(m,a,buf[i],ex);m.update(buf[i]);}if(n<sizeof(buf)){if(std::ferror(in)){std::perror("read");return 2;}break;}}
    a.finish();bool ok=std::fclose(in)==0&&std::fclose(out)==0;return ok?0:2;
}
int decode(const char *ip,const char *op){
    FILE*in=std::fopen(ip,"rb");if(!in){std::perror(ip);return 2;}
    uint8_t magic[8];const uint8_t want[8]={'P','P','M','C','0','0','0','1'};uint64_t n;
    if(std::fread(magic,1,8,in)!=8||std::memcmp(magic,want,8)||!readU64(in,n)){std::fprintf(stderr,"invalid archive\n");return 2;}
    FILE*out=std::fopen(op,"wb");if(!out){std::perror(op);return 2;}
    Model m;ArithmeticDecoder a(in);Exclusion ex;std::vector<uint8_t> b;b.reserve(1<<20);
    for(uint64_t i=0;i<n;i++){uint8_t c=decodeSymbol(m,a,ex);m.update(c);b.push_back(c);if(b.size()==(1<<20)){if(std::fwrite(b.data(),1,b.size(),out)!=b.size()){std::perror("write");return 2;}b.clear();}}
    if(!b.empty()&&std::fwrite(b.data(),1,b.size(),out)!=b.size()){std::perror("write");return 2;}
    bool ok=std::fclose(in)==0&&std::fclose(out)==0;return ok?0:2;
}
}
int main(int argc,char **argv){if(argc!=4){std::fprintf(stderr,"usage: ppm e|d INPUT OUTPUT\n");return 2;}if(argv[1][0]=='e')return encode(argv[2],argv[3]);if(argv[1][0]=='d')return decode(argv[2],argv[3]);return 2;}
