#pragma once
#include "solve.h"
struct Estimate {
 Sol r,alt,v;
 VF q,weak,pure;
 float balance=0,power=0,coherence=0,uncert=0;
 Estimate(const Scene&s,const Graph&M,const Neighbors&D){
  r=solve(s,M,D,{3.2f,.064f,6.05f});
  alt=solve(s,M,D,{.3f,.05f,5.f});
  v=solve(s,M,D,{20.f,.125f,4.f});
  q=expand(s,r,D,3.3f);weak=expand(s,alt,D,3.3f);pure=expand(s,v,D,3.3f);
  for(VF*x:{&weak,&pure})if(dot(x->data(),q.data(),q.size())<0)for(float&f:*x)f=-f;
  float w=0,e=0;
  for(auto&a:s.k){int t=a.t;balance+=q[t]*a.wgt;power+=q[t]*a.e;coherence+=abs(q[t])*a.wgt;uncert+=abs(weak[t]-pure[t])*a.wgt;e+=a.e;w+=a.wgt;}
  balance/=w;power/=e;coherence/=w;uncert/=w;
 }
};
struct Candidate {
 float raw[2]={},prior[2]={},cont[2]={},val[2]={};
};
struct PointPitch {
 float f=0,m=0,alt=0;
};
struct Priors {
 struct FrameP{
  Candidate h[NC];PointPitch est[2];
  float e[2]={},sh[2]={},pre[2]={},harm[2]={};
  float pow=0;
 };
 vector<FrameP> top;
 struct Spk{
  float spec[F]={},amp[F]={},cnt[F]={},f0[NG]={},harm[F]={};
  float e=0,s=0,tot=0,f=0,sd=0;
 } v[2];
 Masks mask;
 Priors(const Clip&a,const Frames&b,const Masks&y,const Estimate&o):top(a.T),mask(y){
  for(int t=0;t<a.T;t++){
   auto &s=a.sp[t];auto &p=a.sal[t];auto &r=top[t];float q=o.q[t];
   for(int i=0;i<s.n;i++){
    float u=(mask[t].m[i]*=q);
    auto &h=s.pk[i];int k=h.k;
    float w=h.p;
    for(int j=0;j<2;j++){
     float m=j?-u:u;float g=pos(m);
     float pl=.5f+.5f*m,sh=sq(pl)/(sq(pl)+sq(1-pl));
     r.e[j]+=w*sh;r.sh[j]+=w*g;r.pre[j]+=h.a*g;
     float z=g*(.4f+.6f*g);
     auto &l=v[j];l.spec[k]+=z*w;l.amp[k]+=z*h.a;l.cnt[k]+=z*sqrtf(h.a);l.e+=z*w;
     r.pow+=z*w;
    }
   }
   for(int j=0;j<2;j++){
    float u=j?-q:q;
    auto &z=b[t];auto &d=v[j];
    d.s+=pos(u)*sqrtf(s.E);
    float x=clip(.5f+.62f*u);
    for(int k=0;k<p.nc;k++){
     auto &c=p.c[k];auto &h=r.h[k];
     float w0=z.a[0].cand[k],w1=z.a[1].cand[k]*clip(z.a[1].e/(.17f*s.E+.01f));
     h.raw[j]=x*w0+(1-x)*w1;
     float g=sq(h.raw[j])*sqrtf(s.E);
     d.f0[c.g]+=g;d.tot+=g;d.f+=g*logf(c.f);d.sd+=g*sq(logf(c.f));
    }
   }
  }
  for(auto&d:v){
   d.f/=d.tot+.0001f;d.sd=sqrtf(pos(d.sd/(d.tot+.0001f)-sq(d.f)));
   float pdf[NG]={};
   for(int k=0;k<NG;k++)if(d.f0[k]>0){
    for(int i=0;i<F;i++)d.harm[i]+=hit(.47f*hd(DF*i,grid[k]))*d.f0[k];
    for(int i=0;i<NG;i++)pdf[i]+=d.f0[k]*sq(hit((i-k)/17.f));
   }
   for(int k=0;k<F;k++)d.harm[k]/=d.tot+.01f;
   for(int k=0;k<NG;k++)d.f0[k]=pdf[k]/(d.tot+.01f);
  }
  for(int t=0;t<a.T;t++){
   auto &p=a.sal[t];auto &r=top[t];
   for(int k=0;k<p.nc;k++){
    auto &c=p.c[k];auto &h=r.h[k];float w=0;
    for(int l=max(0,t-7);l<=min(a.T-1,t+7);l++)if(l!=t){
     auto&u=a.sal[l];float b[2]={};int dt=abs(t-l);
     for(int i=0;i<u.nc;i++){
      int dis=abs(u.c[i].g-c.g);if(dis>14+4*dt)continue;
      float m=hit(dis/(4.8f+2.f*dt));
      for(int j=0;j<2;j++)b[j]=max(b[j],m*top[l].h[i].raw[j]);
     }
     float wt=hit(dt/4.f);w+=wt;for(int j=0;j<2;j++)h.cont[j]+=b[j]*wt;
    }
    for(int j=0;j<2;j++){
     h.cont[j]/=w+1.e-6f;h.prior[j]=v[j].f0[c.g];
     h.val[j]=(.5f*h.raw[j]+.28f*c.p+.22f*h.cont[j])*(.33f+.35f*h.prior[j]+1.42f*h.cont[j]);
     auto&b=r.est[j];if(h.val[j]>b.m){b.alt=b.m;b.m=h.val[j];b.f=c.f;}else b.alt=max(b.alt,h.val[j]);
    }
   }
  }
 }
};
// Continuity of signed evidence along a spectral ridge
void followfeat(Feat&x,const Clip&a,const Track&b,const Masks&y,const Neighbors&D,const Estimate&o,int t,int k,float sign){
 auto&m=b.pk[t][k];
 float tot=0,sa=0,sm=0,s2=0,wt=0,lo=1,hi=-1,avg=0,ld=0,md=0,cen=0;
 for(int d=1;d<=R;d++){
  for(int l:{-d,d}){
   auto &u=m.span[R+l];float c=u.conf;
   int v=a.at(t+l);float q=sign*o.q[v],m=y[v].m[u.k],p=q*m;
   if(d==1)x(c,u.df,u.gain,p,m,q,D(t,v),u.k);
   float w=c*clip(1+.026f*u.gain,.04f,1.6f);
   tot+=w;sa+=w*p;sm+=w*abs(p);s2+=w*sq(p);wt+=w*abs(q);
   lo=min(lo,p*c);hi=max(hi,p*c);
   float g=w*sqrtf(a.sp[v].pk[u.k].p);avg+=g*p;ld+=g;
   md+=w*m*D(t,v);cen+=w*abs(m);
  }
  if(d==1||d==3||d==6)x(tot,sa/(tot+.03f),sa/(sm+.06f),sm/(tot+.05f),sa/(wt+.05f),lo,hi,avg/(ld+.004f),md/(tot+.04f),md/(cen+.04f));
 }
}
void alignfeat(Feat&x,const Clip&a,const Track&b,const Priors&r,int t,int k,int plus){
 const auto&p=a.sp[t].pk[k];const auto&z=a.sal[t];const auto&u=r.top[t];
 float weight[2]={},best[2]={},sum[2]={},base[2]={},cont[2]={},prior[2]={},maxrel[2]={},ss[2]={};
 float other=0,w=0,ba=0,bc=0;int idx=0;
 for(int i=0;i<z.nc;i++){
  auto &c=z.c[i];auto &v=u.h[i];float h=hit(.75f*hd(p.f,c.f));
  if(h*c.p>ba)ba=h*c.p,idx=i;
  for(int j=0;j<2;j++){
   float val=v.val[j]*h;
   weight[j]+=v.val[j];best[j]=max(best[j],val);sum[j]+=val;
   base[j]=max(base[j],h*v.raw[j]);cont[j]=max(cont[j],h*v.cont[j]);prior[j]+=h*v.prior[j]*c.p;
   maxrel[j]=max(maxrel[j],val-h*v.val[1-j]);ss[j]+=h*v.cont[j];
  }
 }
 int neg=1-plus;auto&c=z.c[idx];auto&d=u.h[idx];
 x(c.f,c.p,c.pred,c.e,ba,hd(p.f,c.f),p.f/c.f,d.cont[plus]-d.cont[neg],d.raw[plus]-d.raw[neg],d.prior[plus]-d.prior[neg]);
 for(int j:{plus,neg}){
  const auto&v=u.est[j];float f0=v.f>50?v.f:150;
  x(d.prior[j],d.raw[j],d.cont[j],d.val[j],v.f,v.m,v.alt,hd(p.f,f0),p.f/f0,
   weight[j],best[j],sum[j],sum[j]/(weight[j]+.04f),base[j],cont[j],prior[j],maxrel[j],ss[j]);
 }
 x(best[plus]-best[neg],sum[plus]-sum[neg],base[plus]-base[neg],cont[plus]-cont[neg],prior[plus]-prior[neg],ss[plus]-ss[neg]);
 // Does the moving peak follow either estimated pitch contour?
 auto &m=b.pk[t][k];float sc=0,v0=0,v1=0,q0=0,q1=0,x0=0,x1=0;
 for(int dt=-R;dt<=R;dt++)if(dt){
  auto &s=m.span[dt+R];int u=a.at(t+dt);auto &h=a.sal[u];auto &v=r.top[u];float maxv[2]={},maxq[2]={};
  for(int i=0;i<min(h.nc,6);i++){
   float w=hit(.8f*hd(p.f+s.df,h.c[i].f));
   for(int j=0;j<2;j++){maxv[j]=max(maxv[j],w*v.h[i].val[j]);maxq[j]=max(maxq[j],w*v.h[i].raw[j]);}
  }
  float w=s.conf*hit(dt*.3f);sc+=w;
  v0+=w*maxv[plus];v1+=w*maxv[neg];q0+=w*maxq[plus];q1+=w*maxq[neg];x0=max(x0,w*maxv[plus]);x1=max(x1,w*maxv[neg]);
 }
 x(v0/(sc+.05f),v1/(sc+.05f),(v0-v1)/(v0+v1+.05f),q0,q1,(q0-q1)/(q0+q1+.05f),x0,x1,x0-x1);
}
void speakerfeat(Feat&x,const Priors&r,const Peak&p,int plus){
 int k=p.k;auto &a=r.v[plus];auto&b=r.v[1-plus];
 x(a.harm[k],b.harm[k],a.harm[k]-b.harm[k],a.f-b.f,a.f,b.f,a.sd,b.sd);
 for(int span:{1,8,24}){
  float u=0,v=0,g=0,h=0,d=0,e=0;
  for(int i=max(0,k-span);i<=min(F-1,k+span);i++){
   u+=a.spec[i];v+=b.spec[i];g+=a.amp[i];h+=b.amp[i];d+=a.cnt[i];e+=b.cnt[i];
  }
  x((u-v)/(u+v+.003f),(g-h)/(g+h+.02f),(d-e)/(d+e+.1f),db(u)-db(a.e)-db(v)+db(b.e),db(u+v),db(d+e));
 }
}
void activityfeat(Feat&x,const Clip&a,const Frames&b,const Masks&y,const Priors&r,const Estimate&o,int t,int k,int plus){
 const auto&s=a.sp[t];auto &v=s.pk[k];float m=y[t].m[k];
 float near=0,all=0,tot=0,b0=0,b1=0,s0=0,s1=0,e=0,broad=0,unc=0,mark=0;
 for(int i=0;i<s.n;i++)if(k!=i){
  auto&p=s.pk[i];float h=hit((p.f-v.f)/240.f);float g=hit((p.f-v.f)/740.f);
  float u=y[t].m[i];near+=h*p.p*u;all+=h*p.p;tot+=u*p.p;e+=p.p;
  b0+=g*p.a*u;b1+=g*p.a;s0+=p.a*u;s1+=p.a;unc+=p.p*(1-abs(u));mark+=p.p*abs(u);
 }
 x(near/(all+.0001f),tot/(e+.0001f),db(all),db(e),b0/(b1+.03f),s0/(s1+.03f),unc/(e+.0001f),mark/s.E);
 auto &u=r.top[t];x(u.e[plus]/s.E,u.sh[plus]/s.E,u.sh[1-plus]/s.E,db(u.e[plus]),db(u.e[1-plus]),u.pow/s.E);
 float aa=0,bb=0,ax=0,bx=0,ap=0,bp=0,em=0,pm=0,weight=0;
 for(int l=1;l<=14;l++){
  for(int dt:{-l,l}){
   int i=a.at(t+dt);auto &z=r.top[i];float a1=z.sh[plus],b1=z.sh[1-plus];
   aa+=a1;bb+=b1;ax=max(ax,a1);bx=max(bx,b1);ap+=z.est[plus].m;bp+=z.est[1-plus].m;
   float h=hit(dt/5.f);
   for(int j=0;j<a.sp[i].n;j++){
    auto&p=a.sp[i].pk[j];float w=h*hit((p.f-v.f)/128.f)*p.a;
    pm+=w*r.mask[i].m[j]*(plus?-1:1);weight+=w;
   }
  }
  if(l==3||l==14)x(db(aa),db(bb),db(ax),db(bx),db(aa)-db(bb),ap,bp,pm/(weight+.001f));
 }
}
void refinefeat(Feat&x,const Clip&a,const Track&b,const Frames&f,const Masks&y,const Neighbors&D,const Estimate&o,const Priors&r,int t,int k){
 auto &s=a.sp[t];auto&p=s.pk[k];auto&m=b.pk[t][k];auto &g=f[t];
 float q=o.q[t],h=sgn(q),u=y[t].m[k];int j=h<0;
 x(k,db(p.p),p.p/s.E,db(s.E),p.p/s.top,p.f,p.wid,p.skew,p.qual,m.dt,m.fm,m.f0,m.score,m.cl,p.f/m.f0,hd(p.f,m.f0),s.pk[0].f,abs(p.f-s.pk[0].f));
 x(u,abs(q),abs(q)*u,h*o.pure[t],h*o.weak[t],abs(q-o.weak[t]),abs(q-o.pure[t]),o.r.rms,o.alt.rms,o.coherence,o.uncert,h*o.power,h*o.balance);
 x(g.P,g.Pr,g.a[0].p,g.a[0].f,g.a[0].alt,g.a[1].f,g.a[1].q,hd(p.f,g.a[0].f),hd(p.f,g.a[1].f));
 float c=0,d=0,l=0,w=0;
 for(int i=max(0,t-10);i<=min(a.T-1,t+10);i++)if(i!=t){
  float m=D(t,i),v=o.q[i]*h;c+=m*v;d+=abs(m);l+=v;w+=abs(v);
 }
 x(c,d,c/(d+.1f),l/(w+.1f));
 followfeat(x,a,b,y,D,o,t,k,h);alignfeat(x,a,b,r,t,k,j);speakerfeat(x,r,p,j);activityfeat(x,a,f,y,r,o,t,k,j);
}
RF fref;int br=999,kr=20;
float orient(const Clip&a,const Masks&y){
 double flip=0;
 for(int t=0;t<a.T;t++)for(int k=0;k<a.sp[t].n;k++){auto&p=a.sp[t].pk[k];flip+=p.weight*p.lab*y[t].m[k];}
 return sgn(flip);
}
Masks refine(const Clip&a,const Track&b,const Frames&f,const Masks&y,const Neighbors&D,const Estimate&o,Trainset*data,bool ev){
 Priors r(a,f,y,o);Masks ret=r.mask;
 float flip=orient(a,r.mask);Rng rng(a.w.file.index*17+919);
 for(int t=0;t<a.T;t++){
  auto &s=a.sp[t];float h=sgn(o.q[t]);
  for(int k=0;k<min(kr,s.n);k++){
   auto&p=s.pk[k];if(data&&!rng.prob((.065f+1.5f*sqrtf(p.p/s.top))*clip(1.35f*sqrtf(s.E),.18f,1.f)))continue;
   Feat x;refinefeat(x,a,b,f,y,D,o,r,t,k);
   if(data){
    float v=clip(p.lab*p.weight/(.52f*p.p+.48f*p.weight+1.e-12f),-1.25f,1.25f);
    data->add(x,h*v*flip);
   }else ret[t].m[k]=h*fref.pred(x,br);
  }
 }
 return ret;
}
