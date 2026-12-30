#include "flow.h"
#pragma once
#include "detail.h"
// local two-sinusoid fits in the analysis window. Entries are the
// real spectrum of a centered Hann window in FFT bin coordinates.
struct Lobe {
 float tab[2050];
 Lobe(){
  auto sinc=[](double x){return abs(x)<1.e-9?1.:sin(pi*x)/(pi*x);};
  for(int i=0;i<2050;i++){double f=double(i)/256*L/N;tab[i]=sinc(f)+.5*(sinc(f-1)+sinc(f+1));}
 }
 float operator()(float k)const{
  float x=min(2048.f,256.f*abs(k));int a=int(x);
  return tab[a]+(x-a)*(tab[a+1]-tab[a]);
 }
};
const Lobe lobe;
struct FitTone {
 cx y0,y1,z0,z1;
 float ea,eb,ma,mb,re,similar;
 void calc(const Atom&a,const ST&x,const Projection&p,float f1,float f2){
  float d1=f1/df,d2=f2/df;
  int lo=max(a.lo,int(p.avg)-5),hi=min(a.hi,int(p.avg)+6);
  float aa=.006f,bb=.006f,ab=0;
  cx u=0,v=0,r=0,s=0;
  for(int i=lo;i<hi;i++){
   float a=lobe(i-d1),b=lobe(i-d2);
   aa+=a*a;bb+=b*b;ab+=a*b;
   u+=x[i]*a;v+=x[i]*b;r+=x[i]*(a*(i-p.avg));s+=x[i]*(b*(i-p.avg));
  }
  float w=1.f/(aa*bb-ab*ab);
  cx g=(u*bb-v*ab)*w,h=(v*aa-u*ab)*w;
  float ie=1.f/(p.power+1.e-10f);
  similar=ab/sqrt(aa*bb);
  y0=(g*conj(u)-h*conj(v))*ie;
  y1=(g*conj(r)-h*conj(s))*(ie/p.dev);
  z0=g*(ie*sqrt(p.power));z1=h*(ie*sqrt(p.power));
  ea=norm(g)*aa*ie;eb=norm(h)*bb*ie;
  ma=ie*norm(u)/aa;mb=ie*norm(v)/bb;
  re=ie*(dot(g,u)+dot(h,v));
 }
 void feats(Feat&x,float f1,float f2,float c,float orient,float im)const{
  float a=f1-c,b=f2-c;
  x.add(a,b,abs(a),abs(b),abs(a)-abs(b),abs(a-b),(a+b)*sgn(b-a)/(abs(a-b)+2));
  x.add(ma,mb,ma-mb,re,re-max(ma,mb),similar,ea,eb,(ea-eb)/(ea+eb+.04f),min(ea,eb));
  x.add(y0.real(),im*y0.imag(),abs(y0.imag()),orient*y1.real(),abs(y1.real()),abs(y1.imag()));
 }
};
struct Fine {
 const Detail&d;const Refine&r;int T;Flow flow;
 Fine(const Detail&det):d(det),r(det.ref),T(det.T),flow(det){}
 // relative amplitude, phase, and separation of ridges before and after this frame
 void context(Feat&x,int t,int j,float orient,float im){
  auto &a=r.l.fr[t].a[j];auto &p=d.proj[t][j];auto &q=r.path.r[t];
  float f=p.avg*df,amp=sqrt(a.energy);int k=int(a.f/df+.5f);auto u=normphase(r.st[t][k]);
  float peak[2]={},sum[2]={},wt[2]={},av[2]={},ps[2]={};
  float sw=0,sy=0,sg=0,sp=0,sa=0,sep=0,dy=0,iw=0,h=0,prev=0,nxt=0,co=0;
  float ss=0,vs=0,ma=0,mb=0;
  for(int step:{1,2,3,5,8}){
   cx mod=polar(1.f,f*step*(2*pi*H/8000.f));
   float dv=0,dt=0,dd=0,del=0;
   for(int side:{-1,1}){
    int i=t+step*side;if(i<0||i>=T)continue;
    float w0=28.f+step*2+.009f*f;
    float best=0,F=0,y=0,S=0,z=0,sg0=0;
    for(auto &o:d.out.fr[i].a){
     float e=(o.f-f)/w0;if(abs(e)>3.2f)continue;
     float A=sqrt(o.energy);float wt=A*expkernel(e);
     float c=q.sg*o.mask;
     S+=wt;sg0+=wt*c;
     if(wt>best){best=wt;F=o.f;y=c;z=A;}
     float w=min(1.5f,wt/amp);
     sw+=w;sy+=w*c;sg+=w*abs(c);sep+=w*e*c;sp+=w*e;sa+=w*e*e;
     ss+=w*sq(e)*c;
     if(c>0)ma=max(ma,w*c);else mb=min(mb,w*c);
    }
    float wh=sqrt(min(2.f,best/amp));
    prev+=wh;dy+=side*wh*y;
    float ph=dot(r.st[i][k],u*(side==1?mod:conj(mod)));
    dv+=side*ph/amp;dt+=side*S/amp;del+=side*abs(r.st[i][k])/amp;
    dd+=ph/amp;co+=wh*ph/amp*y;
    for(int b:{0,1}){
     auto &v=r.path.r[i];int ib=b^(v.sg!=q.sg);
     auto &tone=v.tone[ib];float dist=abs(f-tone.f*harm(f,tone.f));
     float w=min(1.f,tone.r)*expkernel(dist/w0);
     sum[b]+=w;wt[b]+=min(1.f,tone.r);av[b]+=w*min(4.f,tone.E/amp);
    }
   }
   if(step<=2)x.add(orient*im*dv,orient*im*dt,orient*im*del,dd,abs(del),abs(dv));
   if(step==2||step==8){
    float m=sy/(sw+.01f);
    x.add(m,sy,sg,sw,orient*sep,orient*(sep-sp*m),orient*sp,sa,ss,co,orient*im*dy,prev,ma,mb);
    x.add(sum[0],sum[1],av[0],av[1],av[0]-av[1]);
   }
  }
 }
 void features(Feat&x,int t,int j,float &orient,float &im){
  auto &a=r.l.fr[t].a[j];auto &p=d.proj[t][j];auto &q=r.path.r[t];auto &z=r.st[t];
  auto &y=r.l.fr[t];int k=int(a.f/df+.5f);float s=d.out.fr[t].a[j].mask*q.sg;
  float f=p.avg*df,inv=1.f/(p.power+1.e-10f);
  float f1=q.tone[0].f,f2=q.tone[1].f;
  int u=harm(f,f1),v=harm(f,f2);float a1=f1*u,a2=f2*v;
  orient=sgn(a1-a2);
  float mm3=0,mm4=0;cx jump=0,bend=0;
  for(int i=a.lo;i<a.hi;i++){
   float e=(i-p.avg)/p.dev;
   mm3+=norm(z[i])*e*e*e;mm4+=norm(z[i])*sq(sq(e));
   if(i+1<a.hi){cx q=conj(z[i])*z[i+1];jump+=q;bend+=q*(i+.5f-p.avg);}
  }
  mm3*=inv;mm4*=inv;bend*=inv;jump*=inv;im=sgn(jump.imag())*orient;
  x.n=0;
  x.add(f,k,a.energy,a.energy/(y.E+1.e-9),p.dev,abs(p.dev-0.74f),mm3,mm4,p.avg-a.f/df);
  x.add(jump.real(),abs(jump.imag()),abs(jump),bend.real(),abs(bend.imag()),orient*im*bend.imag());
  x.add(s,abs(s),a.mask,abs(a.mask),q.co,q.raw*q.sg,s-a.mask,y.h,y.g,y.E,r.lam);
  x.add(u,v,q.tone[0].f,q.tone[1].f);
  for(int b:{0,1}){
   auto &tone=q.tone[b];
   float pitch=b?y.q:y.p;
   x.add(tone.r,tone.sd,tone.E,tone.v,abs(tone.v),abs(tone.f-pitch),q.pitch[b].e);
   // Predicted phase of each possible partial, independent of its observed phase
   int n=harm(a.f,pitch);Vote h=n<=NH?r.hm[t][b].v[n]:Vote();cx vote=h.z*conj(normphase(z[k]))*(1.f/(h.w+.3f));
   x.add(vote.real(),im*vote.imag(),abs(vote),h.w);
  }
  x.add(abs(q.tone[0].r-q.tone[1].r),min(q.tone[0].r,q.tone[1].r),q.tone[0].E-q.tone[1].E);
  FitTone fit;fit.calc(a,z,p,a1,a2);fit.feats(x,a1,a2,f,orient,im);
  float b1=harm(f,y.p)*y.p,b2=harm(f,y.q)*y.q;
  fit.calc(a,z,p,b1,b2);fit.feats(x,b1,b2,f,orient,im);
  float ar=1-s*s;
  x.add(ar*min(2.f,abs(a1-a2)/40.f),ar*abs(jump.imag())/(abs(a1-a2)+6),orient*mm3,orient*(p.avg-a.f/df));
  context(x,t,j,orient,im);
  r.music.features(x,q,t,a.f,normphase(z[k]),.5f*lg(a.energy),im);
  flow.feats(x,t,a.f,z[k],im,q.sg<0);
 }
 bool use(int t,int j){auto &a=r.l.fr[t].a[j];return a.energy>1.e-5f+.00035f*r.l.fr[t].E && a.f<3000;}
 void samples(Data&data,vf&img,vf&slope,Rng&rng,int step){
  Feat x;int sign=r.align();
  for(int t=0;t<T;t++)if(rng(step)==0){
   for(int j=0;j<d.proj[t].size();j++)if(use(t,j)){
    auto &p=d.proj[t][j];float s=r.path.r[t].sg*sign;
    if(rng.fr()>min(1.f,.15f+3.f*sqrt(p.power/(r.l.fr[t].E+.06f))))continue;
    float o,h;features(x,t,j,o,h);
    data.add(x,s*cl(p.y0.real(),-1.4f,1.4f),min(1.75f,sqrt(p.power)));
    img.push_back(h*s*cl(p.y0.imag(),-1.1f,1.1f));slope.push_back(o*s*cl(p.y1.real(),-.82f,.82f));
   }
  }
 }
 struct Out {float x,y,im,sl;};
 vector<vector<Out>> pred;
 void apply(const Forest&real,const Forest&imag,const Forest&slope){
  pred.resize(T);Feat x;
  for(int t=0;t<T;t++)for(int j=0;j<d.proj[t].size();j++){
   float y=d.out.fr[t].a[j].mask;Out a{y,y,0,0};
   if(use(t,j)){
    float o,h;features(x,t,j,o,h);float s=r.path.r[t].sg;
    a.y=s*real(x);a.im=h*s*imag(x);a.sl=o*s*slope(x);
   }
   pred[t].push_back(a);
  }
 }
 pair<vf,vf> render(float mix,float scale,float maxv,float f1,float f2){
  return d.synth([&](int t,int j,const Projection&p,float s,cx&v0,cx&v1){
   auto a=pred[t][j];float x=a.x+mix*(a.y-a.x);
   v0=cx(cl(x*scale,-maxv,maxv),a.im*f1);v1=cx(a.sl*f2,0);
  });
 }
};
