#pragma once
#include "global.h"
struct PitchLabel {
 float g=0,power=0,voiced=0;
 void analyze(const Frame&f,bool pos){
  Spectrum s;C a[K];for(int i=0;i<K;i++)a[i]=pos?f.S[i]:f.X[i]-f.S[i];
  s.findpeaks(a,0);s.pitchscore();g=s.best;power=s.power;
  float h=s.score[int(g)].power/(power+.0000001f);
  voiced=clip((h-.15f)/.45f)*clip(power/(.012f+.027f*f.power));
 }
};
struct LabelPair {
 PitchLabel p[2];
 void analyze(const Frame&f,const Peak*a){for(int j=0;j<2;j++)p[j].analyze(f,a?((a->target>0)^j):j==0);}
};
struct CandidateF0 {
 float g=0;int rank=0;float u[2]={};
};
struct Candidates {
 vector<CandidateF0> p;
 void generate(const Mix&m,const View&v){
  int t=v.t;float w[NP]={};
  auto add=[&](float g,float a,float sd){for(int k=max(0,int(g)-12);k<=min(int(g)+12,NP-1);k++)w[k]+=a*closeness((k-g)/sd);};
  add(v.v.g,v.v.quality,3.f);add(v.w.g,v.w.quality,3.f);
  for(int j=max(0,t-2);j<=min(m.T-1,t+2);j++){
   int d=abs(t-j);
   for(auto &q:m.frames[j].p){
    if(q.index<0)break;
    float a=(q.w+.06f)/(1+3.f*d*d);
    add(q.g,a*q.prob,d?3.5f:2.f);add(q.g2,a*q.prob2*.8f,3.f);
   }
  }
  vector<pair<float,int>> z;
  for(int k=0;k<NP;k++)if(w[k]>.0025f&&(k==0||w[k]>w[k-1])&&(k==NP-1||w[k]>=w[k+1]))z.emplace_back(w[k],k);
  sort(z.begin(),z.end(),greater<>());
  p.reserve(11);
  for(auto [u,k]:z){
   if(p.size()>=11)break;
   bool keep=true;for(auto &r:p)if(abs(r.g-k)<=3.f)keep=false;
   if(keep)p.push_back({float(k),int(p.size())});
  }
 }
 void features(Feat&z,const CandidateF0&c,int side,const Mix&m,const Local&l,const View&v)const{
  int t=v.t;auto &f=m.frames[t];float hz=pitchhz(c.g);auto &q=v.v;auto&r=v.w;float hz0=pitchhz(q.g);
  z.add(side);z.pos(c.rank,3);z.add(c.g,0,NP);z.pos(f.power,.6);z.add(v.clarity);
  z.pos(abs(q.g-c.g),9);z.pos(abs(r.g-c.g),9);z.pos(abs(q.g-r.g),25);
  z.add(q.quality);z.add(r.quality);z.pos(q.weight,2);z.pos(r.weight,.5);
  z.pos(q.amplitude,.6);z.pos(r.amplitude,.25);z.add(r.amplitude/(r.amplitude+q.amplitude+.0001f));
  z.add(q.clarity);z.add(r.clarity);z.pos(q.pitchvar,3);z.pos(r.pitchvar,3);
  auto a=l.anchor[t];
  z.pos(a?abs(a->g-c.g):0,8);z.pos(a?harmonic_delta(a->f,hz):0,12);z.add(a?a->prob:0);
  z.add(a?a->amp/sqrt(f.power+.00001f):0);
  z.pos(min(fabs(c.g-q.g-NOCT),fabs(c.g-q.g+NOCT)),7);
  float sum=0,nn=0,pow=0,res=0,respow=0,lo=0,ev=0,top=0,first=0,second=0,alt=0;
  for(auto &p:f.p){
   int h=ir(p.f/hz);if(!h)continue;
   float d=abs(p.f-h*hz);float u=closeness(d/min(hsig(p.f)*.8f,hz/11));float v=p.w*u;
   sum+=v;nn+=u;pow+=u*sq(p.amp);if(h%2==0)ev+=v;
   if(h<=5){lo+=v;if(h==1)first+=v;if(h==2)second+=v;}
   float other=1-closeness(harmonic_delta(p.f,hz0)/hsig(p.f));
   res+=other*v;respow+=other*u*sq(p.amp);alt+=other*p.w;
   top=max(top,p.amp*u);
  }
  z.add(sum/(f.sw+.0001f));z.pos(nn,6);z.add(pow/(f.power+.0001f));z.pos(res,1);
  z.add(respow/(pow+.00001f));z.add(res/(sum+.0001f));z.add(res/(alt+.0001f));
  z.add(lo/(sum+.0001f));z.add(ev/(sum+.0001f));z.pos(top,.35);z.pos(first,.25);z.pos(second,.25);
  // Measure support by peaks in this and neighboring frames, with or
  // without conditioning on the anchor identity.
  for(int d:{0,1,2}){
   float whole=0,pr=0,to=0,ab=0,notm=0,y=0,hi=0,best=0,mx=0,sec=0,margin=0,min1=0,max1=0;
   for(int j=t-d;j<=t+d;j+=max(1,2*d))if(j>=0&&j<m.T){
    float each=0;
    for(auto &p:m.frames[j].p){
     if(p.index<0)break;
     float u=closeness((p.g-c.g)/(4+3*d));
     float q=p.prob*u;
     float b=p.amp*q;
     float re=l.corr(t,&p)*(1-2*side);
     whole+=p.amp;to+=p.amp*re;pr+=b;ab+=b*re;
     float wt=b*max(0.f,re);y+=wt;each+=wt;hi=max(hi,q*max(0.f,re));best=max(best,q);
     if(wt>mx){mx=wt;margin=abs(p.g-c.g);}
     sec+=p.amp*p.prob2*closeness((p.g2-c.g)/(5+3*d));
     notm+=max(0.f,re)*p.amp*(1-u)*p.prob;
    }
    if(j==t-d)min1=each;else max1=each;
   }
   z.pos(pr,.4);z.add(pr/(whole+.001f));z.add(ab/(pr+.001f),-1,1);z.pos(y,.4);z.pos(notm,.3);
   z.add(y/(notm+y+.01f));z.add(hi);z.add(best);z.pos(sec,.2);z.pos(mx,.3);
   if(d==0)z.pos(margin,5);else z.pos(min(min1,max1),.4);
  }
 }
 void process(const Mix&m,const Local&l,const View&v,const RF&rf,Data*d=nullptr,const LabelPair*y=nullptr){
  generate(m,v);
  for(auto &c:p)for(int k=0;k<2;k++){
   Feat z;features(z,c,k,m,l,v);
   if(d){auto &b=y->p[k];d->add(z,b.voiced*closeness((c.g-b.g)/5.5f));}
   else c.u[k]=rf.pred(z);
  }
 }
};
static Data sampletones(Mix&m,Local&l,RNG&rng,int nsamp){
 Data d;
 for(int t=0;t<m.T;t++)if(int(rng()%m.T)<nsamp){
  View v;v.analyze(m,l,t);LabelPair y;y.analyze(m.frames[t],l.anchor[t]);
  Candidates p;p.process(m,l,v,{},&d,&y);
 }
 return d;
}
