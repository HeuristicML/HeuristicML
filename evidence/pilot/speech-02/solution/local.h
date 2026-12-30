#pragma once
#include "pitch.h"
const int R=6;
struct Motion {
 struct Jump{int k;float c;};
 Jump step[2];
 struct Follow {int k;float conf,df,gain,turn;};
 Follow span[R*2+1];
 float dt,fm,stb,f0,score,cl;
};
inline float pcost(const Peak&p,const Peak&q,int dt){
 float dx=(p.f-q.f)/(28+.014f*p.f);
 float c=real(p.ph*conj(q.ph)*cis(pi*dt*H/8000*(p.f+q.f)));
 return 1/(1+.42f*sq(dx)+.62f*(1-c)+.065f*sq(1-mn(p.p,q.p)));
}
struct Track {
 vector<array<Motion,K>> pk;
 Track(const Clip&a){
  pk.resize(a.T);
  for(int t=0;t<a.T;t++){
   auto &sp=a.sp[t];
   for(int i=0;i<sp.n;i++){
    auto &p=sp.pk[i];auto&u=pk[t][i];int k=p.k;
    Z z0=sp.z[k],l=k==0?conj(sp.z[1]):sp.z[k-1],r=k==F-1?conj(sp.z[k-1]):sp.z[k+1];
    Z v=unit((l*conj(z0)+z0*conj(r)));
    u.dt=imag(v);u.fm=imag(unit(l*r*conj(z0*z0)));
    u.stb=p.wid;
    float e=0,sc=-1;
    for(int j=0;j<a.sal[t].nc;j++){
     auto &h=a.sal[t].c[j];float s=h.p*hit(hd(p.f,h.f)*.64f);
     e+=s;if(s>sc)sc=s,u.f0=h.f;
    }
    u.score=sc;u.cl=sc/(e+.003f);
    for(int d:{-1,1}){
     float b=-1;int m=0; auto &z=a.get(t+d);
     for(int j=0;j<z.n;j++){
      auto&q=z.pk[j];if(abs(p.f-q.f)>95+.03f*p.f&&b>.14f)continue;
      float s=pcost(p,q,d)*clip(q.a/(.22f*p.a+1.e-9f),.12f,1);
      if(s>b){b=s;m=j;}
     }
     u.step[(d+1)/2]={m,b};
    }
   }
  }
  for(int t=0;t<a.T;t++){
   auto &sp=a.sp[t];
   for(int i=0;i<sp.n;i++){
    auto &p=sp.pk[i];auto &u=pk[t][i];u.span[R]={i,1,0,0,0};
    for(int d:{-1,1}){
     int j=i;float prob=1;
     for(int l=1;l<=R;l++){
      auto w=pk[a.at(t+(l-1)*d)][j].step[(d+1)/2];prob*=w.c;j=w.k;
      auto &q=a.get(t+l*d).pk[j];
      float da=clip(db(q.p)-db(p.p),-34,30);
      u.span[R+l*d]={j,prob,q.f-p.f,da,0};
     }
    }
   }
  }
 }
};
// Compare two peaks for coherence over time and membership of same harmonic series.
inline void mpeak(Feat &x,const Clip&a,const Track&b,int t,int j){
 auto &s=a.sp[t];auto&p=s.pk[j];auto&m=b.pk[t][j];
 x(p.f,db(p.p),p.p/s.E,p.wid,p.skew,p.qual,m.dt,m.fm,m.stb,m.f0,m.score,m.cl,p.f/m.f0,hd(p.f,m.f0));
 for(int l:{1,3,6}){
  auto &u=m.span[R-l],&v=m.span[R+l];
  x(u.conf+v.conf,min(u.conf,v.conf),min(u.gain,v.gain),max(u.gain,v.gain),abs(v.df-u.df),abs(v.df+u.df));
 }
}
inline void nearbyMatch(Feat &x,const Clip&a,const Track&b,int t,int j){
 auto &s=a.sp[t];auto&p=s.pk[0],&q=s.pk[j];auto&m=b.pk[t][0],&n=b.pk[t][j];
 x(abs(m.dt-n.dt),abs(m.fm-n.fm),abs(m.stb-n.stb),q.f/(p.f+.1f),abs(p.f-q.f),hd(q.f,max(50.f,p.f)),hd(p.f,max(50.f,q.f)),abs(m.f0-n.f0),abs(q.f/n.f0-p.f/m.f0));
 for(int dl:{1,3,6}){
  float cc=0,cmin=0,diff=0,total=0,mag=0,al=0,dp=0,fd=0,mo=0,it=0;
  for(int h=1;h<=dl;h++)for(int d:{-h,h}){
   auto &u=m.span[R+d],&v=n.span[R+d];
   float w=u.conf*v.conf;
   const auto &z=a.pit(t+d);
   float gf=u.df/(p.f+30)-v.df/(q.f+30);
   float da=u.gain-18*(1-u.conf),db=v.gain-18*(1-v.conf);
   cc+=w; cmin+=abs(u.conf-v.conf);diff+=abs(da-db);total+=abs(da)+abs(db);
   mag+=(da*db)/(40+.5f*(sq(da)+sq(db)));
   al+=w*abs(gf);dp+=w*abs(u.gain-v.gain);
   fd+=w*(abs(u.df)/(p.f+30)+abs(v.df)/(q.f+30));
   mo+=w*expf(-sq(gf*50));it+=w*(u.k==v.k);
  }
  x(cc,cmin,diff,diff/(total+.01f),mag,al/(cc+.01f),al/(fd+.0001f),dp/(cc+.01f),mo,it);
 }
}
void samepitch(Feat&x,const Clip&a,const Track&tr,int t,int k){
 auto&m=tr.pk[t][0],&n=tr.pk[t][k];auto&sp=a.sp[t];auto& p=sp.pk[0],&q=sp.pk[k];
 auto&s=a.sal[t];
 float best=0,one=0,two=0,sum=0,dis=0,none=0,p1=0,p2=0,dist=0;int h=0,g=0;
 for(int i=0;i<s.nc;i++){
  auto &c=s.c[i];float d=hd(p.f,c.f),e=hd(q.f,c.f),u=hit(.68f*d),v=hit(.68f*e);
  if(i<3)x(c.f,c.p,c.pred,c.s,c.e,d,e,u+v,u-v,u*v,abs(dev(p.f,c.f)),abs(dev(q.f,c.f)),p.f/c.f,q.f/c.f);
  float w=c.p*u*v;
  if(w>best){best=w;h=i;}
  one=max(one,c.p*pos(u-v));two=max(two,c.p*pos(v-u));
  sum+=w;dis+=c.p*abs(u-v);none+=c.p*(1-u)*(1-v);
  p1=max(p1,c.p*u);p2=max(p2,c.p*v);
 }
 for(int i=s.nc;i<3;i++)x(0,0,0,0,0,20,20,0,0,0,400,400,0,0);
 const auto &c=s.c[h];
 x(best,one,two,best-two,best-one,min(one,two),best-min(one,two),sum,dis,none,p1,p2,sum/(dis+.04f),best/(one+two+.02f),c.f,c.p,c.s,hd(p.f,c.f),hd(q.f,c.f),abs(dev(p.f,c.f)-dev(q.f,c.f)));
 // maximum alignment on fine pitch grid
 float both=-1,bf=-1,bs=-1,sm=-1;
 for(int j=0;j<NG;j++){
  float f=grid[j],u=match(p.f,f),v=match(q.f,f),w=u*v*(s.s[j]+.27f);
  if(w>both)both=w,bf=f,bs=s.s[j];sm=max(sm,u*v);
 }
 x(both,bf,bs,both/(.5f+bs),sm);
 for(int dt:{1,4}){
  float sb=0,sd=0,sa=0,ss=0,sc=0,pr=0,pq=0,q1=0,q2=0,b1=0,b2=0,q3=0;
  for(int j=1;j<=dt;j++)for(int l:{-j,j}){
   auto&z=a.pit(t+l);auto&u=m.span[R+l];auto&v=n.span[R+l];float w=u.conf*v.conf;
   float bj=0,oj=0,tj=0;
   for(int i=0;i<min(5,z.nc);i++){
    auto &r=z.c[i];float d=hit(.64f*hd(p.f+u.df,r.f)),e=hit(.64f*hd(q.f+v.df,r.f));
    float b=r.p*d*e;
    sb+=w*b; sd+=r.p*w*abs(d-e);sa+=w*r.p;
    bj=max(bj,b); oj=max(oj,r.p*pos(d-e));tj=max(tj,r.p*pos(e-d));
    pr=max(pr,r.p*d*u.conf);pq=max(pq,r.p*e*v.conf);
   }
   sc+=w;ss+=w*bj;q1+=w*oj;q2+=w*tj;b1=max(b1,w*bj);b2=max(b2,w*tj);q3+=w*min(oj,tj);
  }
  x(sb,sd,sb/(sd+.05f),sb/(sa+.05f),ss/(sc+.05f),pr,pq,q1,q2,q3,b1,b2,b1-b2);
 }
}
void maskfeat(Feat &x,const Clip&a,const Track&b,int t,int k){
 auto &s=a.sp[t];auto&p=s.pk[0],&q=s.pk[k];
 x(k,q.p/p.p,db(s.E),s.n,a.sal[t].sm,(s.n>1?s.pk[1].p/p.p:0));
 mpeak(x,a,b,t,0);mpeak(x,a,b,t,k);
 nearbyMatch(x,a,b,t,k);samepitch(x,a,b,t,k);
 float hi=0,mid=0,lo=0,nearp=0,nearq=0,oc=0,op=0,mp=0;
 for(int j=0;j<s.n;j++){
  auto &v=s.pk[j];(v.f>1850?hi:v.f>950?mid:lo)+=v.p;
  if(j&&j!=k){nearp+=v.p*hit((v.f-p.f)/180);nearq+=v.p*hit((v.f-q.f)/180);}
  auto&m=b.pk[t][j];float d=m.score;oc+=d*v.p;mp=max(mp,d*v.p);op+=v.p*pos(d-a.sal[t].c[0].p*match(v.f,a.sal[t].c[0].f));
 }
 x(hi/s.E,mid/s.E,lo/s.E,nearp/s.E,nearq/s.E,oc/s.E,mp/s.E,op/s.E);
}
struct Mask{float m[K];};
using Masks=vector<Mask>;
RF fmask;int bm=999;int km=18;
Masks masks(Clip &a,const Track &tr,Trainset*data=nullptr,bool ev=false){
 Masks y(a.T); Rng rng(a.w.file.index*517UL+313);
 for(int t=0;t<a.T;t++){
  auto &s=a.sp[t];float corr=0,diff=0,mse=0;float sh=s.pk[0].lab<0?-1:1;
  auto &r=y[t];r.m[0]=1;
  for(int k=1;k<s.n;k++){
   auto&p=s.pk[k];float u=p.p/s.top;
   if(data&&!rng.prob((.115f+sqrtf(u)*1.25f)*clip(1.8f*sqrtf(s.E),.1f,1.f)))continue;
   Feat x;
   if(data||k<km)maskfeat(x,a,tr,t,k);
   if(data)data->add(x,p.lab*sh);
   else r.m[k]=k<km?fmask.pred(x,bm):.2f;
  }
  
 }
 return y;
}
// invert masks with mixture consistency, centered STFT
VF recover(const Clip&a,const Masks&y){
 VF x(a.w.len),weight(a.w.len);
 for(int t=0;t<a.T;t++){
  const auto &s=a.sp[t];int order[K];iota(order,order+s.n,0);sort(order,order+s.n,[&](int j,int k){return s.pk[j].k<s.pk[k].k;});
  float m[F];int last=-1;
  for(int i=0;i<s.n;i++){
   auto&p=s.pk[order[i]];float r=.5f+.5f*y[t].m[order[i]];
   if(p.l>last+1){for(int j=last+1;j<p.l;j++)m[j]=last>=0?m[last]+(r-m[last])*(j-last)/(p.l-last):r;}
   for(int j=p.l;j<p.r;j++)m[j]=r;last=p.r-1;
  }
  for(int j=last+1;j<F;j++)m[j]=last<0?.5f:m[last];
  Z z[F];for(int i=0;i<F;i++)z[i]=s.z[i]*m[i]; Fourier::ifft(z,t*H,x,weight);
 }
 for(int i=0;i<a.w.len;i++)x[i]/=weight[i];return x;
}
