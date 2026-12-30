#pragma once
#include "tracking.h"
// Statistics of the provisional grouping used to condition the Wiener mask.
static inline float rel(float a,float b,float eps=.001f){return (a-b)/(a+b+eps);}
static inline float dir(float a){return a>=0.f?1.f:-1.f;}
static inline float soft(float a){return clip(.5f+.6f*a);}
struct Profile {
 float w=.00001f,y=0,v=0,power=0,loud=0;
 float density[NP]={},spec[BANDS]={},freq[BANDS]={};
 float g=0,sd=0;
 void finish(){
  g=y/w;sd=sqrtf(clip(v/w-sq(g),0,1.e6f)+64);
  for(auto &x:density)x/=w;
  for(auto &x:spec)x/=(loud+.00001f);
  for(auto &x:freq)x/=power+.00001f;
 }
 void peak(const Peak&q,float p){
  float u=q.amp*q.prob*sq(p);
  w+=u;y+=u*q.g;v+=u*sq(q.g);
  for(int j=max(0,int(q.g)-65);j<=min(NP-1,int(q.g)+65);j++)density[j]+=u*closeness((j-q.g)/14);
  float ep=sq(q.amp)*p;
  power+=ep;int b=int(q.f*(BANDS/4000.f));
  for(int k=max(0,b-1);k<=min(b+1,BANDS-1);k++)freq[k]+=(b==k?ep:.4f*ep);
 }
 void voice(const Voice&v,float p){
  float u=v.amplitude*p;loud+=u;
  for(int j=0;j<BANDS;j++)spec[j]+=v.spec[j]*u;
 }
};
struct Track {
 float e=0,a=0,ps=0,g=0,best=0,conf=0;float grid[NP]={};
 void add(const Peak&q,float r){
  e+=r*sq(q.amp);a+=r*q.amp;
  float w=q.amp*sq(q.prob*r);ps+=w;
  for(int j=max(0,int(q.g)-24);j<=min(NP-1,int(q.g)+24);j++)grid[j]+=w*closeness((j-q.g)/6);
 }
};
struct Trackpair {Track s[2];};
struct MaskFeatures {
 const Mix &m;const Local &l;const Orient &o;const vector<float>&x;
 float ev;
 Notes notes;
 Profile pf[2];vector<Trackpair> tracks;
 Vec prototype[VS]={};float pcm[VS]={},pcc[VS]={};
 MaskFeatures(Mix &mi,const Local &lo,const Orient&orient,const vector<float>&ori,float eig):m(mi),l(lo),o(orient),x(ori),ev(eig){
  anchor_masks(mi,l,x);
  tracks.resize(m.T);
  for(auto p:m.nodes)for(int k=0;k<2;k++){
   float prob=soft(p->mask*(1-2*k));
   pf[k].peak(*p,prob);tracks[p->t].s[k].add(*p,prob);
  }
  float weight=0;
  for(int t=0;t<m.T;t++){
   float u=x[t];
   for(int k=0;k<2;k++){
    float a=soft(u*(1-2*k));
    pf[k].voice(o.vv[t].v,a);pf[k].voice(o.vv[t].w,(1-a)*o.vv[t].w.quality*.45f);
    auto&r=tracks[t].s[k];
    float total=0;
    for(int j=max(0,t-2);j<=min(t+2,m.T-1);j++)total+=tracks[j].s[k].ps/(1.f+sq(j-t));
    for(int i=0;i<NP;i++){
     float sum=0;
     for(int j=max(0,t-2);j<=min(t+2,m.T-1);j++)sum+=tracks[j].s[k].grid[i]/(1.f+sq(j-t));
     if(sum>r.best){r.best=sum;r.g=i;}
    }
    r.conf=r.best/(total+.04f);
   }
   float w=awt(l.anchor[t]);weight+=w;
   for(int k=0;k<VS;k++){
    auto &p=o.sp[k].a[t];
    shift(prototype[k],p.x,w*clip(u,-1,1));pcm[k]+=w*u*p.pca;
   }
  }
  for(auto &p:pf)p.finish();
  for(int k=0;k<VS;k++){
   float h=length(prototype[k]);pcc[k]=h/(weight+.001f);
   for(auto&v:prototype[k])v/=h;
  }
 }
 float guess(const Peak&q)const{
  if(q.index>=0)return q.mask;
  auto&s=tracks[q.t].s;
  float z[2];
  for(int k=0;k<2;k++){
   float d=harmonic_delta(q.f,pitchhz(s[k].g));
   z[k]=(.1f+sqrtf(s[k].a))*(.15f+s[k].conf*closeness(d/hsig(q.f)));
  }
  return rel(z[0],z[1]);
 }
 void features(Feat&z,const Peak&q,float sign)const{
  int t=q.t;int j=sign<0;auto &v=o.vv[t];auto &f=m.frames[t];
  z.add(guess(q)*sign);z.add(q.index>=0);
  z.pos(q.f,600);z.pos(q.rank,4);z.add(q.logamp,-8,1);z.add(q.amp/(sqrtf(f.power)+.0001f));
  z.pos(f.power,1);z.pos(q.sharp,.65f);z.pos(abs(q.shift),.4);z.pos(abs(q.chirp),.25);
  z.add(q.prob);z.add(q.g,0,NP);z.pos(q.order,3);z.add(q.prob2);z.add(q.conf,0,1.4);
  z.add(q.otherprob);z.pos(abs(q.otherg-q.g),16);z.pos(q.ene,.45);z.pos(q.otherene,.45);
  z.add(v.clarity);z.add(v.v.quality);z.add(v.w.quality);
  z.pos(abs(q.g-v.v.g),18);z.pos(abs(q.g-v.w.g),18);
  z.add(ev,.3,1);z.add(x[t]*sign,-1.8,1.8);
  float w=.0001f,c=0,c2=0,cw=.001f,near=0,maxe=0,best=0;
  float yes=0,no=0,mx=0,mn=0,xc=0;
  for(int b=max(t-CS,0);b<=min(t+CS,m.T-1);b++)if(l.anchor[b]){
   float r=l.corr(b,&q),p=x[b]*r*sign;
   if(b==t)near=p;
   float u=awt(l.anchor[b]);w+=u;c+=p*u;c2+=p*p*u;
   cw+=u*abs(r);xc+=u*abs(x[b]);mx=max(mx,p);mn=min(mn,p);yes+=u*max(p,0.f);no+=u*max(-p,0.f);
   if(abs(r)*u>maxe)maxe=abs(r)*u,best=p;
  }
  z.add(near,-1,1.6);z.add(best,-1.5,1.6);z.add(l.corr(t,&q),-1,1);
  z.add(c/w,-1,1.5);z.add(c/cw,-1.5,1.5);z.add(clip(c2/w-sq(c/w),0,2),0,.6);
  z.add(mx,0,1.6);z.add(-mn,0,1.6);z.add(yes/w,0,1.5);z.add(no/w);z.add(xc/w,0,1.5);z.add(cw/w);
  auto &p=pf[j];auto&r=pf[1-j];
  float delta=fabs(q.g-p.g),delta2=fabs(q.g-r.g);int band=min(BANDS-1,int(q.f*BANDS/4000));
  z.add(rel(p.power,r.power),-1,1);z.add(rel(p.w,r.w),-1,1);
  z.pos(abs(p.g-r.g),50);z.pos(p.sd,25);z.pos(r.sd,25);
  z.pos(delta,16);z.pos(delta2,16);z.sym(delta-delta2,22);z.sym(delta/p.sd-delta2/r.sd,1);
  z.add(p.density[int(q.g)]);z.add(r.density[int(q.g)]);z.add(rel(p.density[int(q.g)],r.density[int(q.g)],.05),-1,1);
  z.add(rel(p.density[int(q.g2)],r.density[int(q.g2)],.05),-1,1);
  z.add(rel(p.freq[band],r.freq[band]),-1,1);z.sym(p.spec[band]-r.spec[band],1);
  z.add(rel(p.density[int(q.otherg)],r.density[int(q.otherg)],.05),-1,1);
  z.add(rel(p.density[int(v.v.g)],r.density[int(v.v.g)],.05),-1,1);
  z.add(rel(p.density[int(v.w.g)],r.density[int(v.w.g)],.05),-1,1);
  for(int k=0;k<VS;k++){
   auto &b=o.sp[k].a[t];z.sym(inner(b.smooth,prototype[k])*sign,.5);z.sym(inner(b.x,prototype[k])*sign,.5);
   z.sym(b.pca*dir(pcm[k])*sign,.5);z.pos(pcc[k],.5);
  }
  float ph[2];
  for(int k=0;k<2;k++){
   auto &tr=tracks[t].s[j^k];float hz=pitchhz(tr.g);
   float d=harmonic_delta(q.f,hz);
   ph[k]=tr.conf*closeness(d/hsig(q.f));
   z.add(tr.conf);z.pos(tr.best,1);z.pos(tr.ps,.7);z.pos(tr.a,1);
   z.pos(d,14);z.pos(d/hsig(q.f),2);z.pos(fabs(q.g-tr.g),9);z.add(ph[k]);
  }
  z.add(ph[0]-ph[1],-1,1);
  for(int radius:{0,2,7,17}){
   float a=0,b=0;
   for(int i=max(t-radius,0);i<=min(t+radius,m.T-1);i++){
    auto &s=tracks[i].s;a+=s[j].a;b+=s[1-j].a;
   }
   z.add(rel(a,b),-1,1);
  }
  float sw[6]={},vot[6]={},match=0,ns=0;
  for(int i=max(t-5,0);i<=min(m.T-1,t+5);i++){
   float dt=abs(i-t);
   for(auto&o:m.frames[i].p){if(o.index<0)break;if(&q==&o)continue;
    float a=closeness((o.f-q.f)/22.f),b=closeness((o.g-q.g)/(5+dt*3)),c=closeness((o.g-q.g)/23);
    float wt=o.amp/(1+.3f*dt*dt);
    float arr[6]={a,b,c,b*o.prob,closeness((o.f-q.f)/240),a*(dt<=1)};
    for(int k=0;k<6;k++){sw[k]+=wt*arr[k];vot[k]+=wt*arr[k]*sign*o.mask;}
    if(a*wt>match){match=a*wt;ns=o.mask*sign;}
   }
  }
  for(int k=0;k<6;k++){z.add(vot[k]/(sw[k]+.025f),-1,1);z.pos(sw[k],.5);}
  z.add(ns,-1,1);z.pos(match,.2);
  notes.features(z,m,q,sign);detail(z,q,sign);
 }
 TemporalFit tracked;
 float sepdir[2]={},emdir[2]={};
 // initialize harmonic evidence and align an alternative assignment to the signed partition
 void refine(const RF&rf){
  notes.analyze(m,l,o,x,rf);tracked.setup(notes.harm);
  for(int k=0;k<2;k++)for(int t=0;t<m.T;t++){
   auto&r=o.sep[k].row[t];float a=x[t]*awt(l.anchor[t]);
   sepdir[k]+=r.pca*a;emdir[k]+=r.em*a;
  }
 }
 void detail(Feat&z,const Peak&q,float sign)const{
  int t=q.t,u=sign<0;auto&f=m.frames[t];
  float sw=0,cs=0;
  for(int it=max(0,t-RR);it<=min(m.T-1,t+RR);it++)if(it!=t){
   float c=o.cont.rel(it,t);cs+=sign*x[it]*c*abs(c);sw+=sq(c);
  }
  z.add(cs/(sw+.02f),-1.5,1.5);z.pos(sw,6);
  float c0=l.corr(t,&q);
  for(int k=0;k<2;k++){
   auto&r=o.sep[k].row[t];float a=r.pca*dir(sepdir[k])*sign,b=r.em*dir(emdir[k])*sign;
   z.sym(a,.7);z.sym(b,.7);z.sym(b*c0,.45);z.pos(r.len,.8);
  }
  // Relative projection energy and in-phase components over the peak
  float pk[2]={},ph[2]={},ex=1.e-10f;
  for(int k=q.l;k<=q.r;k++){
   ex+=norm(f.X[k]);
   for(int j=0;j<2;j++){
    C h=tracked.fit[t].part[j^u][k];pk[j]+=norm(h);ph[j]+=dot(h,f.X[k]);
   }
  }
  for(int j=0;j<2;j++){
   z.pos(pk[j]/ex,.6);z.add(ph[j]/ex,-.25,1.3);
  }
  z.add(rel(pk[0],pk[1],.003f*ex),-1,1);z.add((ph[0]-ph[1])/ex,-1.4,1.4);
  float pw[2]={},wresp[2]={},ps[2]={},motion[2]={};
  for(int k=0;k<2;k++){
   int i=k^u;auto &h=notes.harm[t].s[i];int n=max(1,ir(q.f/h.hz));
   float fd=n*h.hz-q.f;
   z.sym(fd,18);z.pos(abs(fd),12);
   z.sym(q.chirp*h.slope*n,1);z.sym(q.shift*fd,6);
   z.pos(abs(fd-q.shift*h.slope*n*.55f),13);
   float a=0,b=0,mismatch=0,ma=0,mb=0;
   for(int it=max(0,t-4);it<=min(m.T-1,t+4);it++)if(it!=t){
    auto &r=notes.harm[it].s[i];float dt=abs(it-t),close=closeness((r.g-h.g)/(4+dt*3));
    float g=r.p/(1+.2f*dt*dt);
    if(n>0&&n<=(int)r.lines.size()){
     auto&ln=r.lines[n-1];float e=mag(ln.coef),f=ln.hz;
     float hit=g*closeness((f-q.f)/(hsig(q.f)+dt*(.009f*q.f+2)));
     a+=hit;b+=e*hit;
     pw[k]+=g*close*e;
     ma+=g*close;
     mismatch+=g*close*abs(fd-(ln.hz-q.f)/(1+.4f*dt));
    }
    float u=closeness(harmonic_delta(q.f,r.hz)/(hsig(q.f)+dt*4));
    wresp[k]+=g*u;mb+=g;ps[k]+=g*closeness((q.g-r.g)/(5+dt*4));
   }
   motion[k]=b;
   z.pos(ma,2);z.pos(mb,2);z.pos(a,1);z.pos(mismatch/(ma+.01f),10);
   z.add(wresp[k]/(mb+.04f));z.add(ps[k]/(mb+.04f));
  }
  z.add(rel(wresp[0],wresp[1],.05f),-1,1);z.add(rel(ps[0],ps[1],.04f),-1,1);
  z.add(rel(pw[0],pw[1],.02f),-1,1);z.add(rel(motion[0],motion[1],.01f),-1,1);
  // Presence of reliable pitch/energy on either side
  for(int d:{-1,1}){
   float e[2]={},wt[2]={},time[2]={},per[2]={};
   for(int dt=1;dt<=12;dt++){
    int it=t+d*dt;if(it<0||it>=m.T)break;
    for(int j=0;j<2;j++){
     int k=j^u;
     auto&r=tracks[it].s[k];float a=notes.harm[it].s[k].p;
     wt[j]+=a;per[j]+=r.ps;
     if(time[j]==0&&r.ps>.28f&&a>.58f)time[j]=1.f/(dt+.5f);
     e[j]+=sqrt(r.e);
    }
   }
   z.add(rel(e[0],e[1],.1),-1,1);z.add(rel(wt[0],wt[1],1),-1,1);
   z.add(rel(per[0],per[1],.1),-1,1);z.add(rel(time[0],time[1],.03f),-1,1);
  }
 }
 int truth()const{
  float w=0;for(auto p:m.nodes)w+=sq(p->amp)*p->target*p->mask;
  return w<0?-1:1;
 }
 Data train(RNG&rng,int n)const{
  Data d;int align=truth();float keep=float(n)/(m.T*10);
  for(auto &f:m.frames)for(auto &q:f.p){
   if(uni(rng)>keep*clip(q.amp*5.2f,.035f,1.6f))continue;
   Feat z;float sign=dir(guess(q));features(z,q,sign);
   d.add(z,sign*align*q.raw);
  }
  return d;
 }
 void predict(Mix &mi,const RF&rf,float boost=1.f)const{
  for(auto &f:mi.frames)for(auto&q:f.p){
   if(q.index<0&&q.amp<.012f){q.vote=guess(q);continue;}
   Feat z;float sign=dir(guess(q));features(z,q,sign);
   q.vote=clip(rf.pred(z)*boost,-1.07,1.07)*sign;
  }
  for(auto&f:mi.frames)for(auto&q:f.p)q.mask=q.vote;
 }
};
static vector<float> reconstruct(const Mix&m,float width=12.f){
 vector<float> y(m.x.size()),weights(y.size(),0.f);
 for(int t=0;t<m.T;t++){
  auto&f=m.frames[t];C out[K];float a[K]={},b[K]={};
  for(auto&q:f.p){
   for(int k=max(0,q.k-20);k<=min(K-1,q.k+20);k++){
    float w=closeness((q.f-k*df)/width)*q.w;
    a[k]+=w;b[k]+=w*q.mask;
   }
  }
  for(int k=0;k<K;k++)out[k]=f.X[k]*(.5f+.5f*b[k]/(a[k]+.00005f));
  inverse(out,t,m.rms,y);
  for(int j=max(0,L/2-t*H);j<min(L,(int)y.size()+L/2-t*H);j++)weights[t*H-L/2+j]+=sq(win[j]);
 }
 for(int i=0;i<(int)y.size();i++)y[i]/=weights[i];
 return y;
}
