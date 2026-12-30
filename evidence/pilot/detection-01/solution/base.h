#pragma once
#include <bits/stdc++.h>
#include <immintrin.h>
#include <omp.h>
using namespace std;
using byteu=unsigned char;
using bytes=signed char;
struct Box {
 float x,y,X,Y;
 float w() const{return X-x;}
 float h() const{return Y-y;}
 float a() const{return w()*h();}
 float cx() const{return (x+X)*.5f;}
 float cy() const{return (y+Y)*.5f;}
 float inter(const Box &b)const{return max(0.f,min(X,b.X)-max(x,b.x))*max(0.f,min(Y,b.Y)-max(y,b.y));}
 float iou(const Box &b)const{float u=inter(b);return u/(a()+b.a()-u);}
 void add(const Box &b){x=min(x,b.x);y=min(y,b.y);X=max(X,b.X);Y=max(Y,b.Y);}
 Box extend(float f)const{return {x-w()*f,y-h()*f,X+w()*f,Y+h()*f};}
 Box scale(float sx,float sy)const{return {x*sx,y*sy,X*sx,Y*sy};}
 Box clip(float W,float H)const{return {max(0.f,x),max(0.f,y),min(X,W),min(Y,H)};}
};
static inline int irnd(float x){return int(x+0.5f);}
static inline float sqr(float x){return x*x;}
static inline float dot(const float*x,const float*y,int n){
 float t=0;
 #pragma omp simd reduction(+:t)
 for(int i=0;i<n;i++)t+=x[i]*y[i];
 return t;
}
extern "C" void cblas_sgemm64_(int,int,int,int64_t,int64_t,int64_t,float,const float*,int64_t,const float*,int64_t,float,float*,int64_t);
static inline void mm(int n,int m,int k, const float*x,const float*w,float*y,bool tr=true,float beta=0){cblas_sgemm64_(101,111,tr?112:111,n,m,k,1,x,k,w,tr?k:m,beta,y,m);}
