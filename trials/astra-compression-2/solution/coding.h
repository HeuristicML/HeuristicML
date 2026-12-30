#pragma once
#include <bit>
#include <algorithm>
#include <array>
#include <cmath>
#include <cassert>
#include <cstdlib>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <vector>
#include <string>
#include <chrono>
#include <memory>
using namespace std;
using u8 = unsigned char;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using i64 = int64_t;
using Bytes = vector<u8>;

void check(bool cond,const char* text="check failed") {
    if (!cond) { fprintf(stderr,"%s\n",text); exit(1); }
}
FILE* openFile(const char* path,const char* mode){ FILE* f=fopen(path,mode); check(f,"cannot open file"); return f; }
Bytes readAll(const char* path,size_t maxBytes = 1u<<29){
    FILE* f=openFile(path,"rb"); fseek(f,0,SEEK_END); long n=ftell(f); check(n>=0); rewind(f);
    Bytes b(min(maxBytes,(size_t)n));check(fread(b.data(),1,b.size(),f)==b.size());fclose(f);return b;
}
void writeAll(const char* path,const Bytes& b){ FILE* f=openFile(path,"wb");check(fwrite(b.data(),1,b.size(),f)==b.size());check(fclose(f)==0); }

double timer(){
    using Clock=chrono::steady_clock;
    static auto tick=Clock::now();
    return chrono::duration<double>(Clock::now()-tick).count();
}
// Binary arithmetic coding. A virtual infinite tail of zeroes follows the archive.
class Coder {
    FILE* file;
    u32 lo=0,hi=~0u,x=0;
    u32 get(){ int c=getc_unlocked(file);return c==EOF?0:c; }
public:
    const bool dec;
    Coder(const char* path,bool d):file(openFile(path,d?"rb":"wb")),dec(d){
        if(dec)for(int j=0;j<4;++j) x=x*256+get();
    }
    ~Coder(){
        if(!dec)putc_unlocked(hi>>24,file);
        check(fclose(file)==0);
    }
    int bit(int y, int p){ // P(1)*2^22, 1..2^22-1
        u32 mid=lo+(((u64)(hi-lo)*p)>>22);
        if(dec)y=x<=mid;
        if(y)hi=mid;else lo=mid+1;
        while((lo^hi)<(1u<<24)){
            if(dec)x=x*256+get();else putc_unlocked(lo>>24,file);
            lo<<=8;hi=hi*256+255;
        }
        return y;
    }
    u32 field(u32 a=0,int len=32){
        u32 v=0;
        while(len--) v=v*2+bit((a>>len)&1,1<<21);
        return v;
    }
    long used(){return ftell(file);}
};

// Use the same elementary-function approximations on both sides. Range
// reduction by the float exponent and short polynomials. Arguments of
// logPos are strictly positive normal numbers in the probability models.
inline float logPos(float x){
    int m=bit_cast<int>(x);
    int k=(m-0x3f2aaaab)>>23;
    float a=bit_cast<float>(m-k*0x800000)-1.f;
    float s=a*a;
    float even=-.5f+s*(-.25f+s*(-1.f/6+s*(-.125f+s*(-.1f))));
    float odd=1.f+s*(1.f/3+s*(.2f+s*(1.f/7+s*(1.f/9))));
    return .6931471805599453f*k+a*(odd+a*even);
}
inline float power2(float z){
    z=max(-120.f,min(z,120.f));
    float k=__builtin_roundevenf(z);
    float a=(z-k)*.6931471805599453f;
    float r=1+a*(1+a*(.5f+a*(1.f/6+a*(1.f/24+a*(1.f/120+a*(1.f/720))))));
    return bit_cast<float>(int(k+127.f)<<23)*r;
}
inline float powerE(float z){return power2(z*1.4426950408889634f);}

// Sequential uniform-without-replacement prior for a transmitted ordering.
struct Permutation {
    vector<int> item,where;
    explicit Permutation(int n):item(n),where(n){for(int j=0;j<n;++j)item[j]=where[j]=j;}
    int next(Coder& r,int value){
        int a=0,b=item.size(),index=where[value];
        while(b>a+1){
            int m=(a+b)/2;
            int p=(int)(((i64)(b-m)<<22)/(b-a));
            if(r.bit(index>=m,p))a=m;else b=m;
        }
        int ans=item[a];
        where[item.back()]=a;item[a]=item.back();item.pop_back();
        return ans;
    }
};
