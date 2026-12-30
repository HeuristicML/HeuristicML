#pragma once
#include <bits/stdc++.h>
#include <immintrin.h>
using namespace std;
#define EACH(i,n) for(int i=0, i##_n=(n);i<i##_n;++i)
inline float sq(float x){return x*x;}
inline float pos(float x){return max(x,0.f);}
inline float neg(float x){return min(x,0.f);}
struct Box {
 float x,y,u,v;
 float w() const {return u-x;}
 float h() const {return v-y;}
 float cx() const {return (x+u)*.5f;}
 float cy() const {return (y+v)*.5f;}
 float a() const {return w()*h();}
 float in(const Box &b) const {return pos(min(u,b.u)-max(x,b.x))*pos(min(v,b.v)-max(y,b.y));}
 float iou(const Box &b) const {float i=in(b); return i/(a()+b.a()-i);}
 Box scale(float sx,float sy) const {return {x*sx,y*sy,u*sx,v*sy};}
 Box flip(float W) const {return {W-u,y,W-x,v};}
 Box extend(float k,float W,float H) const {return {pos(x-w()*k),pos(y-h()*k),min(W,u+w()*k),min(H,v+h()*k)};}
};
struct Det:Box {float s;};
