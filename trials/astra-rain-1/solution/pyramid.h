#pragma once
#include "motion.h"
#include <random>
#include <string>
#include <numeric>
#include <cstdint>

// Interpolation at pixel coordinates in maps centered on blocks of size scale.
struct Interp {
    int j;
    float fx,fy;
    Interp(V pos,int n,float step){
        float x=bound((pos.x+.5f)/step-.5f,0,n-1.f), y=bound((pos.y+.5f)/step-.5f,0,n-1.f);
        int ix=min(int(x),n-2),iy=min(int(y),n-2);
        j=iy*n+ix;fx=x-ix;fy=y-iy;
    }
    template<class T>
    T get(const T *p,int n)const{
        p+=j;
        return (p[0]*(1-fx)+p[1]*fx)*(1-fy)+(p[n]*(1-fx)+p[n+1]*fx)*fy;
    }
};
struct Mi:Interp {
    Mi(V pos):Interp(pos,G,GS){}
    inline V v(const Measure&m)const{return get(m.v.data(),G);}
    inline float q(const Measure&m)const{return get(m.q.data(),G);}
};
inline V vel(V pos,const Measure&m){return Mi(pos).v(m);}
inline float dot(V a,V b){return a.x*b.x+a.y*b.y;}
inline float length(V a){return sqrt(a.sq());}
inline V perp(V a){return {-a.y,a.x};}
inline float edge(V a){return min(min(a.x,a.y),float(N-1)-max(a.x,a.y));}

const int thresholds[6]={16,74,133,160,181,219};
inline float soft(float x,int i){return bound(.5f+(x-thresholds[i]+.5f)*(i==0?.0625f:.025f));}
template<int C> struct Vec {
    float v[C];
    float operator[](int i)const{return v[i];}
    float& operator[](int i){return v[i];}
    Vec operator*(float f)const{Vec o;for(int i=0;i<C;i++)o[i]=v[i]*f;return o;}
    Vec operator+(const Vec&o)const{Vec u;for(int i=0;i<C;i++)u[i]=v[i]+o[i];return u;}
    Vec operator-(const Vec&o)const{Vec u;for(int i=0;i<C;i++)u[i]=v[i]-o[i];return u;}
    float sd()const{return sqrt(max(0.f,v[1]-v[0]*v[0]));}
};
using Stats=Vec<8>;
constexpr float sigmas[7]={.43f,1.55f,3.38f,6.85f,13.77f,27.5f,55.f};
struct Width {
    int l;
    float f;
    Width(float sig){
        l=0;while(l<5 && sig>sigmas[l+1])l++;
        f=bound((sig-sigmas[l])/(sigmas[l+1]-sigmas[l]));
    }
};
template<int C> struct Pyr {
    vector<Vec<C>> im[7];
    // Gaussian-like smooth-and-decimate
    void reduce(int l){
        constexpr float filt[]={1/96.f,5/96.f,15/96.f,27/96.f};
        int n=N>>l;
        auto &d=im[l];d.resize(n*n);
        vector<Vec<C>> tmp(n*(2*n));
        for(int i=0;i<n*2;i++){
            const auto *p=im[l-1].data()+i*2*n;
            for(int j=0;j<n;j++){
                Vec<C> v{};
                for(int k=0;k<4;k++)v=v+(p[max(0,2*j-3+k)]+p[min(2*n-1,2*j+4-k)])*filt[k];
                tmp[i*n+j]=v;
            }
        }
        for(int i=0;i<n;i++){
            for(int k=0;k<4;k++){
                const Vec<C>* a=tmp.data()+max(0,2*i-3+k)*n;
                const Vec<C>* b=tmp.data()+min(2*n-1,2*i+4-k)*n;
                for(int j=0;j<n;j++)d[i*n+j]=d[i*n+j]+(a[j]+b[j])*filt[k];
            }
        }
    }
    void init(const u8*in,int nlev=7){
        im[0].resize(S);
        for(int j=0;j<S;j++){
            float val=in[j];
            im[0][j][0]=val;
            if constexpr (C>1)im[0][j][1]=val*val;
            if constexpr (C==8)for(int h=0;h<6;h++)im[0][j][h+2]=soft(val,h);
        }
        for(int l=1;l<nlev;l++)reduce(l);
    }
    inline Vec<C> at(int l,V x)const{
        return Interp(x,N>>l,1<<l).get(im[l].data(),N>>l);
    }
    inline Vec<C> at(Width w,V x)const{return at(w.l,x)*(1-w.f)+at(w.l+1,x)*w.f;}
};
inline u8 quant(float v){return u8(bound(v+.5f,0.f,255.f));}
inline float mag(float p){return 255.f*sqrt(max(0.f,p));}
struct Add {
    u8* p;
    void num(float v,const char*key){*p++=quant(v);}
    void dif(float v,const char*key,float scale=1){num(128+v*scale,key);}
    void info(Stats z,const char*key){num(z[0],key);num(z.sd()*3,key);for(int i=2;i<8;i++)num(mag(z[i]),key);}
    void info2(Vec<2> z,const char*key){num(z[0],key);num(z.sd()*3,key);}
};
struct AddNames {
    string names;
    int n=0;
    void num(float v,const char*key){names+=string(key)+",";n++;}
    void dif(float v,const char*key,float scale=1){num(v,key);}
    void info(Stats z,const char*key){num(0,key);num(0,(string(key)+"SD").c_str());for(int i=0;i<6;i++)num(0,(string(key)+"_"+to_string(thresholds[i])).c_str());}
    void info2(Vec<2> z,const char*key){num(0,key);num(0,(string(key)+"SD").c_str());}
};
