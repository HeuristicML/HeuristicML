#pragma once
#include "refine.h"
struct Projection {
 float avg,dev,power;cx y0,y1;
 void fit(const Atom&a,const ST&x,const ST*y){
  float e=0,s=0,v=0;cx z=0,w=0;
  for(int k=a.lo;k<a.hi;k++){
   float p=norm(x[k]),b=k-a.f/df;e+=p;s+=b*p;v+=b*b*p;
   if(y){cx d=conj(x[k])*(2.f*(*y)[k]-x[k]);z+=d;w+=b*d;}
  }
  power=e;float ie=1/(e+1.e-12f);avg=s*ie;dev=sqrt(max(.001f,v*ie-avg*avg));y0=z*ie;y1=(w-z*avg)*(ie/dev);avg+=a.f/df;
 }
};
struct Detail {
 const Wave&w;const Refine&ref;const Local&out;const Local&l;
 vector<vector<Projection>> proj;
 int T;
 Detail(const Wave&w,const Refine&ref,const Local&out):w(w),ref(ref),out(out),l(ref.l),T(l.T){
  proj.resize(T);CenterFFT cf;
  for(int t=0;t<T;t++){
   auto &a=l.fr[t];ST y;if(w.ref()){ft.fft(w.a,t,y);for(int k=0;k<K;k++)y[k]*=cf.rot[k];}
   for(auto &u:a.a){Projection p;p.fit(u,ref.st[t],w.ref()?&y:nullptr);proj[t].push_back(p);}
  }
 }
 template<class Func> pair<vf,vf> synth(Func fn)const{
  vf y(w.x.size()),z(y);
  for(int t=0;t<T;t++){
   ST x;ft.fft(w.x,t,x);
   for(int j=0;j<proj[t].size();j++){
    auto &a=out.fr[t].a[j];auto &p=proj[t][j];
    cx v0=0,v1=0;fn(t,j,p,a.mask,v0,v1);
    for(int k=a.lo;k<a.hi;k++)x[k]*=(v0+v1*((k-p.avg)/p.dev));
   }
   ft.add(x,t,y,z);
  }
  for(int i=0;i<y.size();i++){float d=y[i]/z[i];y[i]=.5f*(w.x[i]+d);z[i]=.5f*(w.x[i]-d);}
  return {move(y),move(z)};
 }
};
