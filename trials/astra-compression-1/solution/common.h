#pragma once
#include <array>
#include <cassert>
#include <cstdint>
#include <cmath>
#include <memory>
#include <cstdio>
#include <algorithm>
#include <cstring>
#include <vector>
using namespace std;
using u8 = uint8_t;
using u16 = uint16_t;
using u32 = uint32_t;
using u64 = uint64_t;
using Bytes = vector<u8>;

static inline u64 mix(u64 h){
    h ^= h>>30; h*=0xbf58476d1ce4e5b9ULL;
    h ^= h>>27; h*=0x94d049bb133111ebULL;
    return h^(h>>31);
}
static inline u64 join(u64 a,u64 b){ return a*0xc6a4a7935bd1e995ULL + b; }
static inline int ilog(u32 x){return 31-__builtin_clz(x|1u);}
// Arithmetic common to both directions uses fixed algorithms, not
// runtime-dispatched vector math libraries.
static inline float fln(double a) {
    // high accuracy range reduction followed by atanh series
    int k;
    a=frexp(a,&k);
    if(a<0.7071067811865476) {a*=2;k--;}
    double v=(a-1)/(a+1),w=v*v;
    double s=1.0/15;
    for(int i=13;i>0;i-=2) s=1.0/i+s*w;
    return float(2*v*s+0.69314718055994531*k);
}
static double logistic(double x){
    double a=1.0-x/(1<<22);
    for(int i=0;i<22;i++) a*=a;
    return 1/(1+a);
}
static constexpr int STR=256, MAXS=STR*16;
struct Tables {
    float p[MAXS*2+1];
    float l[65536];
    Tables(){
        for(int i=-MAXS;i<=MAXS;i++) p[i+MAXS]=logistic(double(i)/STR);
        for(int i=0;i<65536;i++)l[i]=fln(i+0.5);
    }
    inline float prob(float s)const{
        int j=int(clamp(s,-16.f,16.f)*STR+(MAXS+.5f));
        return p[j];
    }
};
static const Tables tbl;

// Binary arithmetic coding, inclusive endpoints
struct Coder {
    u64 lo=0, hi=~u64(0), code=0;
    size_t size=0;
    FILE *f;
    bool enc;
    Coder(FILE *f,bool enc): f(f),enc(enc){}
    void put(u32 v){ putc_unlocked(int(u8(v)), f);size++; }
    u32 get(){size++;return u8(getc_unlocked(f));}
    void start(){ if(!enc)for(int i=0;i<8;i++)code=code*256+get(); }
    void end(){ if(enc) for(int i=0;i<8;i++) put(lo>>(56-8*i)); }
    int bit(int y,float p){
        constexpr u32 unit=1u<<23;
        u32 t=clamp(u32(p*unit+0.5f),1u,unit-1);
        u64 mid=lo+u64(((__uint128_t)(hi-lo)*t)>>23);
        if(!enc)y=code<=mid;
        if(y)hi=mid;else lo=mid+1;
        while((lo^hi)<(1ULL<<56)){
            if(enc) put(lo>>56); else code=code*256+get();
            lo<<=8;hi=(hi<<8)|255;
        }
        return y;
    }
};
