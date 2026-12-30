#pragma once
#include "features.h"
namespace rel {
struct Shape {V g,h,gs,gu,gl;float rms,dry,lap;};
struct Z2 {
    float z,s,H,L;
    Z2(const Stats&x):z(x[0]),s(x.sd()),H(x[5]+x[6]+x[7]),L(x[2]+x[3]){}
    Z2 operator-(const Z2&y)const{Z2 o=*this;o.z-=y.z;o.s-=y.s;o.H-=y.H;o.L-=y.L;return o;}
};
inline V tensor(V a){return {a.x*a.x-a.y*a.y,2*a.x*a.y};}
inline V apply(V h,V a){return {h.x*a.x+h.y*a.y,h.y*a.x-h.x*a.y};}
static inline Shape shape(const Pyr<8>&img,V x,float sig,int level,float z,bool more=true){
    Width w(sig);
    float d=sig*1.17f;
    auto at=[&](float i,float j){V p=x+V{i,j}*d;return level<0?img.at(w,p):img.at(level,p);};
    Z2 u(at(1,0)),v(at(-1,0)),r(at(0,1)),s(at(0,-1));
    auto dx=u-v,dy=r-s;
    float xx=(u.z+v.z)*.5f-z,yy=(r.z+s.z)*.5f-z;
    float xy=0;
    if(more)xy=.5f*(at(.8f,.8f)[0]+at(-.8f,-.8f)[0]-at(-.8f,.8f)[0]-at(.8f,-.8f)[0]);
    V g=V{dx.z,dy.z}*.5f;
    V h{xx-yy,xy};
    V gs=V{dx.s,dy.s}*.5f;
    return {g,h,gs,{dx.H,dy.H},{dx.L,dy.L},sqrt((sq(xx)+sq(yy)+g.sq())*.5f),min(min(u.z,v.z),min(r.z,s.z)),(xx+yy)*.5f};
}
struct Relation {
    const Atmos &a;
    Relation(const Atmos&a):a(a){}
    template<class B>
    void build(const Lead::Sample&h,const Lead&l,B&b)const{
        V x=h.x;V v=(h.pos-x)/l.t;
        Mi o(x);V vm=o.v(a.m),vl=o.v(a.l),vs=o.v(a.s),adv=o.v(a.va),storm=o.v(a.vg),wave=o.v(a.vw),cel=o.v(a.vc);
        Shape center=shape(a.cur,x,l.sig,-1,h.z[0]);
        auto g=center.g;auto ug=unit(g,8);V H=center.h;
        b.dif(dot(ug,center.gs),"edgeSharp",4);
        b.dif(dot(unit(center.gu,.35f),center.gl),"edgex",56);
        b.num(length(center.gu)*56,"hotGrad");b.num(length(center.gl)*70,"coldGrad");
        b.dif(center.lap,"lap",4);
        b.num(length(H)*3,"ridge");b.dif(dot(tensor(ug),H),"ridgeAlong",3);
        b.num(length(center.gs)*5,"sdGrad");
        b.num(length(g)/(h.z.sd()+2)*180,"gradZ");
        b.num(length(g)*240/(h.z[0]+12),"gradFrac");
        b.dif((h.z[0]-center.dry),"dry",1.5f);
        V rel=storm-adv;
        for(V d:{rel,vm-adv,vl-vm,storm-wave,v-vs,v-cel}){
            b.dif(dot(d,ug),"dg",38);
            b.dif(dot(unit(d,.65f),g),"gProj",2.5f);
            b.dif(dot(unit(d,.65f),center.gs),"sdProj",4);
            b.dif(dot(tensor(unit(d,.55f)),H),"ridgeProj",3);
        }
        // shape relationships between inner and outer regions
        Shape last=center;V gu=unit(center.gu,.35f);
        for(int i:{2,3,4,5,6}){
            auto z=a.cur.at(i,x);auto r=shape(a.cur,x,sigmas[i],i,z[0]);
            b.dif(r.lap,"lapBig",4); b.num(r.dry,"dry");
            b.num(length(r.h)*4,"ridgeBig");b.dif(dot(unit(H,8),r.h),"hCorr",3);
            b.dif(dot(tensor(ug),r.h),"radCurv",3);
            b.num(length(r.g)*180/(z.sd()+3),"length");
            b.num(length(r.gs)*6,"sdGrad");
            b.dif(dot(unit(r.g,10),r.gs),"sharpness",4);
            b.dif(dot(ug,r.gs),"roughRad",4);
            b.dif(dot(ug,r.g),"gRad",2);
            b.dif(dot(unit(r.gl,.5f),g),"gCold",2.5f);
            b.dif(dot(unit(r.gu,.4f),g),"gHot",2.5f);
            b.dif(dot(gu,r.g),"hRad",2.5f);
            b.dif(dot(unit(r.g,7),last.g),"local",2.5f);
            b.dif(dot(unit(r.g,7),unit(rel,.45f)),"stormDir",125);
            b.dif(dot(r.g,unit(vm-vl,.45f)),"windDir",2.5f);
            last=r;
        }
        for(int j:{1,3,8}){
            V old=x-mix(vs,storm,bound((j-1)/5.f))*j;
            auto q=a.hist[j].at(l.w,old);
            auto r=shape(a.hist[j],old,l.sig,-1,q[0]);
            b.dif(dot(ug,r.g),"lagCorr",2.5f);
            b.num(length(g-r.g)*3,"lagDist");
            b.dif(length(g)-length(r.g),"evoGrad",3);
            b.dif(dot(gu,r.g),"hCorr",2.5f);
            b.dif(dot(ug,r.gs),"sdCorr",4);
            b.num(length(r.h)*4,"ridgeLag");b.dif(dot(unit(H,8),r.h),"hCorr",3);
            b.dif(dot((g-r.g),unit(rel,.5f)),"gradShift",2);
            b.dif(dot((g-r.g),unit(v,1)),"gradSpeed",2);
        }
    }
};
}
