#pragma once
#include "detail.h"
// Demodulate whole harmonic series with a common phase trajectory.
// For each voice, re-estimate the inter-frame cycle increments using
// phase-locking across its harmonics, then transport the complex envelopes.
const int FlowN=14;
struct Trace {
 cx obs={},mix={},left={},right={},longer={},shorter={},mixed={};
 float weight=0,support=0,look=0,past=0,energy=0;
};
struct FlowFrame {
 float f=0,m=0,ifreq=0,rel=0,du=0;
 Trace line[FlowN+1];
};
struct Flow {
 int T;
 vector<array<FlowFrame,2>> data;
 Flow(const Detail&d):T(d.T),data(T){
  for(int i=0;i<T;i++)for(int b:{0,1}){
   auto &pr=d.ref.path.r[i];auto &s=data[i][b];int side=b^(pr.sg<0);
   auto &pitch=pr.pitch[side];auto &tone=pr.tone[side];float conf=min(tone.r*.4f,1.f);
   float p=tone.f;
   if(pitch.conf>.4f&&abs(pitch.f-p)<.08f*p)p+=.36f*pitch.conf*(pitch.f-p);
   s.f=p;s.m=conf;s.du=tone.v;
   for(int h=1;h<=FlowN;h++){
    float f=h*p;if(f>3920)break;
    auto &q=s.line[h];float x=f/df;
    int k=int(x);float a=x-k;
    float u=(1-a)*(1+.6f*a*(1-a)),v=a*(1+.6f*a*(1-a));
    q.mix=u*d.ref.st[i][k]+v*d.ref.st[i][k+1];
    float m=0,r=0;
    for(auto &z:d.out.fr[i].a){if(k>=z.lo&&k<z.hi){m=z.mask*(b?-1:1);r=expkernel((z.f-f)/(13+.008f*f));break;}}
    q.weight=.5f*(1.f+m);q.obs=q.mix*(q.weight*(.6f+.4f*r));
   }
  }
  for(int b:{0,1}){
   // Use differences of partial phases for the phase advance, regularized
   // toward the coarse estimate where partials are unreliable.
   vector<cx> base(T,cx(1,0));
   float unit=2*pi*H/8000.f;
   for(int i=1;i<T;i++){
    auto &a=data[i-1][b];auto &s=data[i][b];
    float p=(a.f+s.f)*.5f;
    float sum=0,freq=0,ss=0;
    if(abs(a.f-s.f)<.15f*p){
     cx step=polar(1.f,-p*unit),z=1;
     for(int h=1;h<=FlowN;h++){
      z*=step;
      auto x=a.line[h].obs,y=s.line[h].obs;cx u=y*conj(x)*z;
      float dif=atan2f(u.imag(),u.real()+1.e-12f)/(unit*h);
      float wt=sqrt(abs(u))*min(4,h)*expkernel(dif/(.012f*p+3.5f/h));
      sum+=wt;freq+=wt*dif;ss+=wt*dif*dif;
     }
    }
    float v=p+freq/(sum+.2f);s.ifreq=v;s.rel=sum;
    base[i]=normphase(base[i-1]*polar(1.f,unit*v));
   }
   for(int i=0;i<T;i++){
    auto &q=data[i][b];
    for(int side:{-1,1}){
     float cont=1.f;
     for(int r=1;r<=10;r++){
      int j=i+r*side;if(j<0||j>=T)break;
      auto &s=data[j][b];
      cont*=expkernel((s.f-data[j-side][b].f)/(.108f*s.f+1));
      if(cont<.015f)break;
      float w=cont*(.35f+.65f*s.m);
      cx shift=base[i]*conj(base[j]),rot=1;
      for(int h=1;h<=FlowN;h++){
       auto &y=s.line[h];auto &x=q.line[h];rot*=shift;
       float aa=w*expkernel(r*(.16f+.025f*h));cx v=y.obs*rot;
       x.longer+=v*aa;x.mixed+=y.mix*rot*aa;
       x.support+=aa*abs(y.obs);x.energy+=aa*abs(y.mix);
       if(r<=3)x.shorter+=v*w;
       if(side>0){x.left+=v*aa;x.past+=aa;}
       else{x.right+=v*aa;x.look+=aa;}
      }
     }
    }
   }
  }
 }
 void feats(Feat&x,int t,float f,cx center,float im,int which)const{
  cx sh[2]={},lo[2]={},mi[2]={};float wt[2]={},en[2]={};
  for(int b:{0,1}){
   auto &q=data[t][b^which];int h=harm(f,q.f);float d=f-q.f*h;
   auto &a=q.line[h<=FlowN?h:0];
   cx norm=conj(center)*(1.f/(std::norm(center)+1.e-9f));
   cx p=a.longer*(1.f/(a.past+a.look+.1f))*norm;
   cx r=a.shorter*(1.f/6.f)*norm;
   cx y=a.mixed*(1.f/(a.past+a.look+.1f))*norm;
   cx u=a.left*norm*(1.f/(a.past+.05f)),v=a.right*norm*(1.f/(a.look+.05f));
   float act=abs(a.longer)/(a.support+1.e-6f);
   float mp=abs(a.mixed)/(a.energy+1.e-6f);
   x.add(act,mp,a.support/(a.energy+1.e-6f),a.weight,abs(d),q.rel,q.ifreq-q.f);
   x.add(p.real(),p.imag()*im,r.real(),r.imag()*im,y.real(),y.imag()*im,abs(p),abs(y));
   x.add(min(u.real(),v.real()),max(u.real(),v.real()),dot(u,v),min(im*u.imag(),im*v.imag()),max(im*u.imag(),im*v.imag()));
   x.add(p.real()/(abs(p)+.02f),p.imag()*im/(abs(p)+.02f));
   float k=h<=FlowN?expkernel(d/(17+.01f*f)):0;
   sh[b]=r*k;lo[b]=p*k;mi[b]=y*k;wt[b]=k*act;en[b]=mp*k;
  }
  x.add((lo[0]-lo[1]).real(),(lo[0]-lo[1]).imag()*im,(mi[0]-mi[1]).real(),(mi[0]-mi[1]).imag()*im,(sh[0]-sh[1]).real(),(sh[0]-sh[1]).imag()*im,wt[0]-wt[1],en[0]-en[1]);
  x.add((lo[0]+lo[1]).real(),abs(lo[0]+lo[1]),(lo[0]+lo[1]).imag()*im);
 }
};
