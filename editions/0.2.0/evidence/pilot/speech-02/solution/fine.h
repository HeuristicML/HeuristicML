#pragma once
#include "refine.h"
// Full frequency-resolution masks, with approximate complex mask regression
struct Zone {
 float y[F]={}; int k[F]={};
 Z proj[F];
};
using Zones=vector<Zone>;
void buildZones(const Clip&a,const Masks&y,Zones&u){
 VF x=recover(a,y);for(int i=0;i<a.w.len;i++)x[i]=2*x[i]-a.w.x[i];
 for(int t=0;t<a.T;t++){
  const auto &s=a.sp[t];auto &z=u[t]; Fourier::fft(x,t*H,z.proj);
  int order[K];iota(order,order+s.n,0);sort(order,order+s.n,[&](int j,int k){return s.pk[j].k<s.pk[k].k;});
  int last=-1;
  for(int i=0;i<s.n;i++){
   int k=order[i];auto&p=s.pk[k];float r=y[t].m[k];
   for(int j=last+1;j<p.l;j++){z.y[j]=last>=0?z.y[last]+(r-z.y[last])*(j-last)/(p.l-last):r;z.k[j]=-1;}
   for(int j=p.l;j<p.r;j++)z.y[j]=r,z.k[j]=k;
   last=p.r-1;
  }
  for(int j=last+1;j<F;j++){z.y[j]=last<0?0:z.y[last];z.k[j]=-1;}
 }
}
inline int fi(int j){return min(F-1,max(0,j));}
Z shiftbin[11][F];
void initfine(){for(int d=-5;d<=5;d++)for(int k=0;k<F;k++)shiftbin[d+5][k]=cis(-twopi/N*k*H*d);}
inline void projfeat(Feat &x,Z v,float m,float q){
 x(v.real(),v.imag()*q,norm(v),v.real()-m,abs(v-Z(m,0)),norm(1.f-v)/(1+norm(v)));
}
void finex(Feat&x,const Clip&a,const Zones&u,const Priors&r,const Estimate&o,int t,int k,float posi,float qi){
 auto&s=a.sp[t];auto &z=u[t];float p=s.p[k],f=k*DF;auto g=z.k[k];auto&pk=s.pk[max(g,0)];
 Z y=conj(s.z[k])/(p+1.e-13f);Z proj=z.proj[k]*posi*y;float m=z.y[k]*posi;
 x(m,k,db(p),db(p/s.E),db(s.E),p/s.top,p/pk.p,g,f-pk.f,abs(f-pk.f),pk.wid,pk.skew,pk.qual,posi*o.q[t],o.r.rms,o.coherence);
 projfeat(x,proj,m,qi);
 int j=posi<0;auto &tab=r.top[t];auto &h=tab.est[j],&b=tab.est[1-j];
 x(j?tab.sh[1]/s.E:tab.sh[0]/s.E,tab.pow/s.E,r.v[j].harm[k],r.v[1-j].harm[k]);
 float v1=dev(f,h.f>50?h.f:150),v2=dev(f,b.f>50?b.f:150),d1=abs(v1),d2=abs(v2);
 x(h.m,b.m,d1,d2,v1,v2,d1-d2,v2-v1,h.m*hit(d1/22),b.m*hit(d2/22));
 // Project the neighborhood onto this bin. m is a signed mask.
 for(int axis=0;axis<2;axis++){
  Z sum=0,diff=0,c=0,cd=0,lin=0,ld=0;
  float w=0,pm=0,abs1=0,abs2=0,dp=0,dm=0,dg=0,p2=0;
  Z longc=0,longd=0;
  for(int d=1;d<=5;d++){
   Z sc=0,sm=0,delta=0;float pos=0,neg=0;float am[2];
   for(int dir:{-1,1}){
    int i=dir*d,t2=axis?a.at(t+i):t,k2=axis?k:fi(k+i);
    const auto &q=u[t2];const auto &v=a.sp[t2];
    Z phase=axis?shiftbin[i+5][k]:Z(1,0);
    Z a1=v.z[k2]*phase*y, b1=q.proj[k2]*posi*phase*y;
    float e=norm(a1),weight=1.f/(.6f+e),l=q.y[k2]*posi;
    Z mc=b1-m*a1;
    if(d<3)x(logf(e+.001f),l,a1.real(),a1.imag()*qi,b1.real(),b1.imag()*qi,mc.imag()*qi,mc.real(),(l-m)*a1.imag()*qi);
    else if(d==3)x(l,mc.real()*weight,mc.imag()*weight*qi);
    am[(dir+1)/2]=l;
    float t0=hit(d*.62f);
    sc+=a1;sm+=mc;delta+=a1*float(dir);pos+=norm(a1+b1);neg+=norm(a1-b1);
    float r=weight*t0;
    sum+=r*a1;diff+=r*mc;c+=float(dir)*r*a1;cd+=float(dir)*r*mc;
    lin+=r*(l-m)*a1;ld+=float(dir)*r*(l-m)*a1;
    w+=e*r;pm+=e*r*l;abs1+=r*norm(a1+b1);abs2+=r*norm(a1-b1);
    dp+=dir*r*norm(a1+b1);dm+=dir*r*norm(a1-b1);dg+=dir*r*e;p2+=r*e*abs(l);
   }
   longc+=sc;longd+=sm;
   if(d<=2)x(sc.real(),sc.imag()*qi,delta.real(),delta.imag()*qi,sm.real(),sm.imag()*qi,pos,neg,(am[1]-am[0])*delta.real(),(am[1]-am[0])*delta.imag()*qi);
   if(axis&&d==3)x(longc.real(),longc.imag()*qi,longd.real(),longd.imag()*qi,norm(1.f+longc));
  }
  float dx=dp/(abs1+.025f),dy=dm/(abs2+.025f);
  x(sum.real(),sum.imag()*qi,diff.real(),diff.imag()*qi,c.real(),c.imag()*qi,cd.real(),cd.imag()*qi,lin.real(),lin.imag()*qi,ld.real(),ld.imag()*qi);
  x(w,pm/(w+.05f),p2/(w+.05f),abs1,abs2,dx,dy,dg,dx-dy,(dx-dy)*c.real(),(dx-dy)*c.imag()*qi,(dx-dy)*cd.imag()*qi);
  float u1=(v2-v1)*c.real(),u2=(v2-v1)*c.imag()*qi;
  x(u1,u2,(v1-v2)*(f-pk.f));
 }
 // Local packet centers estimated for each of the two streams.
 // Use them with complex spectrogram slopes to localize cancellations.
 struct Center {float w=0,f=0,t=0,ff=0,tt=0,ft=0;};
 Center loc[2][2]={};
 Z eval[2]={},temp[2]={},gg=0,ph=0;float en[2]={};
 for(int d=-3;d<=3;d++){
  int l=a.at(t+d);
  for(int j=max(k-4,0);j<=min(k+4,F-1);j++){
   int i=j-k;float w=sq(hit(d*.59f))*sq(hit(i*.41f));
   auto &q=u[l];auto &b=a.sp[l];float m=posi*q.y[j];Z x=b.z[j],h=posi*q.proj[j];
   float e=b.p[j];float z=real(h*conj(x));
   float e0=e+norm(h),e1=2*z;
   for(int r=0;r<2;r++)for(int o=0;o<2;o++){
    float v=r?(e0+(o?-e1:e1)):(e*sq(1+(o?-m:m)));
    float wt=w*v;
    auto&b=loc[r][o];b.w+=wt;b.f+=wt*i;b.t+=wt*d;b.ff+=wt*sq(i);b.tt+=wt*sq(d);b.ft+=wt*i*d;
   }
   if(!i){
    Z v=x*shiftbin[d+5][k]*y;
    gg+=v*(d*w);ph+=v*w;
   }
  }
 }
 Z df=(s.z[fi(k+1)]-s.z[fi(k-1)])*y;
 Z dt=(a.get(t+1).z[k]*shiftbin[6][k]-a.get(t-1).z[k]*shiftbin[4][k])*y;
 Z af=(s.z[fi(k+2)]-s.z[fi(k-2)])*y;
 for(int j=0;j<2;j++){
  auto&a=loc[j][0],&b=loc[j][1];
  for(auto&h:loc[j]){
   float w=1/(h.w+1.e-12f);h.f*=w;h.t*=w;h.ff=h.ff*w-sq(h.f);h.tt=h.tt*w-sq(h.t);h.ft=h.ft*w-h.f*h.t;
  }
  float e=a.f-b.f,r=a.t-b.t,g=e*e+1.3f*r*r;
  float m=(a.w-b.w)/(a.w+b.w+1.e-12f);
  x(m,db(a.w+b.w)-db(p),e,r,g,a.f,b.f,a.t,b.t,a.ff,b.ff,a.tt,b.tt,a.ft-b.ft);
  Z z=dt*(1.2f*r)+df*e;
  x(e*df.imag()*qi,r*dt.imag()*qi,z.imag()*qi,z.imag()*qi/(g+.2f),gg.imag()*qi*r,e*af.imag()*qi,qi*(dt.imag()*e-df.imag()*r));
  x(e*df.real(),r*dt.real(),z.real(),(df.real()-a.f-b.f)*e,(dt.real()-a.t-b.t)*r);
  float h=clip(v2,-70,70)-clip(v1,-70,70);
  x(h*e,h*df.imag()*qi,g*proj.imag()*qi);
 }

}
struct CMask {Z b[F];};
using Complex=vector<CMask>;
VF synthesis(const Clip&a,const Complex&y){
 VF x(a.w.len),weight(a.w.len);
 for(int t=0;t<a.T;t++){
  Z z[F];for(int i=0;i<F;i++)z[i]=a.sp[t].z[i]*(.5f+.5f*y[t].b[i]); Fourier::ifft(z,t*H,x,weight);
 }
 for(int i=0;i<a.w.len;i++)x[i]/=weight[i];return x;
}
RF freal,fimag;int bc=999,bi=999;float cutbin=.0012f;
Complex fine(const Clip&a,const Frames&b,const Masks&y,const Estimate&o,const Masks&R,Trainset *data,bool imag,bool ev){
 Zones u(a.T);buildZones(a,R,u);Priors r(a,b,y,o);
 Rng rng(a.w.file.index*259+17217);
 Complex z(a.T);float flip=data?orient(a,R):1;
 for(int t=0;t<a.T;t++){
  auto&s=a.sp[t];auto&v=u[t];
  Z l[F],h[F];if(data){Fourier::fft(a.w.r[0],t*H,l);Fourier::fft(a.w.r[1],t*H,h);}
  float threshold=cutbin*s.E;
  for(int i=0;i<F;i++){
   float p=s.p[i];float m=v.y[i];
   if(data){
    if(p<.00045f*s.E||!rng.prob(clip(1.6f*sqrtf(s.E),.12f,1.f)*(.045f+.85f*sqrtf(p/s.E))))continue;
   }else if(p<threshold){z[t].b[i]=m;continue;}
   float sign=sgn(m);
   float q=sgn((v.proj[i]*conj(s.z[i])).imag()*sign);
   Feat x;finex(x,a,u,r,o,t,i,sign,q);
   if(data){
    Z target=(l[i]-h[i])*conj(s.z[i])*(sign*flip/(p+1.e-12f));
    data->add(x,clip(target.real(),-1.6f,1.6f));
    data->rows[omp_get_thread_num()].y2.push_back(clip(target.imag()*q,-1.2f,1.2f));
   }else{
    float re=freal.pred(x,bc);
    float im=fimag.ok()?fimag.pred(x,bi)*q:0.f;
    z[t].b[i]=sign*Z(re,im);
   }
  }
 }
 return z;
}
