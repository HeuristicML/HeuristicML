#pragma once
#include "refine.h"
struct Aff {
 static constexpr int dims=6;
 float d[dims]={};
 void calc(const Voice&x,const Voice&c,const Voice&l,const Voice&g){
  int ends[5]={0,SR,S0,S2,SV};
  Voice v=x;v.add(c,-1);
  for(int q=0;q<4;q++)d[q]=dot(v.v+ends[q],l.v+ends[q],ends[q+1]-ends[q]);
  d[4]=dot(v.v,g.v,SV);v=x;v.add(model.mu,-1);d[5]=dot(v.v,g.v,SV);
 }
 void add(const Aff&v,float w){for(int i=0;i<dims;i++)d[i]+=v.d[i]*w;}
 void scale(float w){for(float&f:d)f*=w;}
};
struct Cond {
 Aff orig,diff,c[5];float aux[9]={};
};
// Learn whether short objects match the two voice profiles in this particular
// utterance. Compute the profiles excluding the immediate temporal neighborhood.
vector<Cond> conditioning(const Clip&a,const Track&b,const Frames&f,const Masks&y,const Scene&s,const Graph&M,const Neighbors&D,const Estimate&o,const Masks&R,const Priors&r){
 vector<Cond> w(a.T);int n=s.n();
 vector<Proj> pr(n);VF val(n),val1(n),g(n),h(n),st(n);
 for(int i=0;i<n;i++){
  pr[i].calc(s,i);auto&k=s.k[i];float p=o.r.prob[i];
  val[i]=k.wgt*p*(.55f+.45f*abs(p));val1[i]=abs(val[i]);
  float sum=0,wt=0,bq=0,wt2=0;
  for(int j=0;j<n;j++)if(i!=j&&abs(s.k[i].t-s.k[j].t)>20){
   auto&v=s.k[j];float m=M(i,j),u=o.r.prob[j];
   sum+=m*u*v.wgt;wt+=v.wgt;bq+=m*m*u*v.wgt*sgn(m);wt2+=m*m*v.wgt;
  }
  g[i]=sum/(wt+.01f);h[i]=bq/(wt2+1);st[i]=wt2/(wt+.01f);
 }
 for(int t=0;t<a.T;t++){
  Cond&z=w[t];Voice u,v;float wt=0,local=0;
  auto&sp=a.sp[t];auto&sal=a.sal[t];
  float best=0;
  for(int i=0;i<n;i++){
   int d=abs(t-s.k[i].t);
   if(d>=19){
    u.add(pr[i].pr3,val[i]);v.add(pr[i].pr4,val[i]);wt+=val1[i];
   }else{
    float m=D(t,s.k[i].t),q=s.k[i].wgt*sq(m)*hit(d/7.f);
    float p=o.r.prob[i];local+=q;
    z.aux[0]+=q*m*g[i];z.aux[1]+=q*m*h[i];z.aux[2]+=q*st[i];z.aux[3]+=q*m*p;
    if(q>best){best=q;z.aux[4]=m*g[i];z.aux[5]=m*h[i];z.aux[6]=st[i];z.aux[7]=m*p;}
   }
  }
  for(int i=0;i<4;i++)z.aux[i]/=local+.004f;
  z.aux[8]=local;
  u.scale(1/(wt+.01f));v.scale(1/(wt+.01f));
  auto test=[&](const Mask&q,float f0,int mode){
   Frame x;if(!mode)x=f[t];else{x.get(a,q,t);if(mode>1)x.a[0].f=f0;}
   Voice voice;voice.spectrum(sp,q,x);voice.extra(sp,q,b.pk[t],x.a[0].f);
   Aff out;out.calc(voice,s.center,u,v);return out;
  };
  z.orig=test(y[t],0,0);
  auto pos=test(R[t],0,1);auto m=R[t];for(float&f:m.m)f=-f;
  auto neg=test(m,0,1);
  z.diff=pos;z.diff.add(neg,-1);
  for(int i=0;i<min(5,sal.nc);i++){
   Mask q;float f0=sal.c[i].f;
   for(int j=0;j<sp.n;j++)q.m[j]=2*hit(.62f*hd(sp.pk[j].f,f0))-1;
   z.c[i]=test(q,f0,2);
  }
 }
 return w;
}
void polishfeat(Feat&x,const Clip&a,const Track&b,const Masks&y,const Estimate&o,const Masks&R,const Priors&r,const vector<Cond>&v,int t,int k){
 auto &z=v[t];auto &s=a.sp[t];auto &w=a.sal[t];auto&p=s.pk[k];auto&tr=b.pk[t][k];
 float m=R[t].m[k],sg=sgn(m);
 x(abs(m),k,p.f,p.wid,p.skew,p.qual,db(p.p),p.p/s.E,p.p/s.top,db(s.E),s.top/s.E,tr.dt,tr.fm,tr.f0,tr.score,tr.cl);
 x(sg*y[t].m[k],sg*o.q[t],sg*o.q[t]*y[t].m[k],sg*o.pure[t],sg*o.weak[t],o.coherence,o.uncert,o.r.rms,o.alt.rms,sg*o.balance,sg*o.power);
 for(int i=0;i<9;i++)x(z.aux[i]*((i%4==2||i==8)?1:sg));
 for(int i=0;i<Aff::dims;i++)x(z.orig.d[i]*sg,z.diff.d[i],z.orig.d[i]*sg*y[t].m[k]);
 // time-pool voice evidence for the moving peak or harmonic object
 Aff ps,qs,ss,ag,mg;
 float sum=0,tw=0,pw=0,aw=0;
 float hi=0,lo=0,mm=0,hc=0,neg=0,cont=0;
 for(int dt=-::R;dt<=::R;dt++){
  int l=a.at(t+dt);auto &u=tr.span[::R+dt];int i=u.k;
  auto &sc=a.sal[l];auto &c=v[l];float f=a.sp[l].pk[i].f;
  float wt=u.conf*hit(dt*.208f);float n=R[l].m[i]*sg;
  int j=0;float mx=-1,pj=0,pn=0,d=0;
  for(int b=0;b<min(5,sc.nc);b++){
   auto &g=sc.c[b];float mm=hit(.65f*hd(f,g.f))*g.p;
   if(mm>mx)mx=mm,j=b;
   auto &h=r.top[l].h[b];float val=hit(.65f*hd(f,g.f));
   pj=max(pj,val*h.val[sg<0]);pn=max(pn,val*h.val[sg>0]);
  }
  if(!dt){
   x(pj,pn,pj-pn,mx,sc.c[j].p,hd(f,sc.c[j].f));for(float z:c.c[j].d)x(z*sg);
  }
  float ww=wt*(mx+.05f);
  ps.add(c.c[j],sg*ww);pw+=ww;
  qs.add(c.orig,y[l].m[i]*sg*wt);
  ss.add(c.diff,wt);tw+=wt;
  if(dt){
   hi=max(hi,n*u.conf);lo=min(lo,n*u.conf);mm+=n*wt;hc+=abs(n)*wt;
   if(n<0)neg+=wt;cont+=wt*(pj-pn);
   if(abs(dt)<=2)x(n,u.gain,u.conf,n*u.conf);
  }
 }
 for(int j=0;j<Aff::dims;j++)x(ps.d[j]/(pw+.015f),qs.d[j]/tw,ss.d[j]/tw);
 x(tw,pw,hi,lo,mm/(tw-.9f),mm/(hc+.04f),hc,neg,cont);
 // updated smooth envelope models
 float l=0,e=0,d=0,p1=0,p2=0,s1=0,s2=0,s3=0,c1=0,c2=0;
 for(int h=0;h<=10;h++){
  for(int dt=-h;dt<=h;dt+=(h>0?2*h:1)){
   int u=a.at(t+dt);auto&sp=a.sp[u];
   for(int i=0;i<sp.n;i++)if(dt||i!=k){
    auto&q=sp.pk[i];float a=sg*R[u].m[i],w=hit(dt/5.f);
    l+=w*q.a*a;e+=w*q.a;d+=w*q.a*abs(a);p1+=w*q.p;p2+=w*q.p*a;
    float b=w*hit((p.f-q.f)/(100+.04f*p.f));
    s1+=b*q.a;s2+=b*q.a*a;s3+=b*q.a*abs(a);c1+=b*q.p;c2+=b*q.p*a;
   }
  }
  if(!h||h==3||h==10)x(l/(e+.0001f),l/(d+.001f),p2/(p1+.0001f),s2/(s1+.0001f),s2/(s3+.001f),c2/(c1+.0001f),db(s1),db(e));
 }
 speakerfeat(x,r,p,sg<0);
}
RF fpol;int bz=999;int kz=18;
Masks polish(const Clip&a,const Track&b,const Frames&f,const Masks&y,const Scene&s,const Graph&M,const Neighbors&D,const Estimate&o,const Masks&R,Trainset*data){
 Priors r(a,f,y,o);auto v=conditioning(a,b,f,y,s,M,D,o,R,r);Masks Y=R;
 float flip=orient(a,R);Rng rng(a.w.file.index*77+341);
 for(int t=0;t<a.T;t++){
  auto &sp=a.sp[t];
  for(int k=0;k<min(kz,sp.n);k++){
   auto&p=sp.pk[k];if(data&&!rng.prob((.042f+1.52f*sqrtf(p.p/sp.top))*clip(1.35f*sqrtf(sp.E),.18f,1.f)))continue;
   Feat x;polishfeat(x,a,b,y,o,R,r,v,t,k);float sg=sgn(R[t].m[k]);
   if(data){
    float v=clip(p.lab*p.weight/(.66f*p.p+.34f*p.weight+1.e-12f),-1.33f,1.33f);
    data->add(x,sg*v*flip);
   }else Y[t].m[k]=sg*fpol.pred(x,bz);
  }
 }
 return Y;
}
