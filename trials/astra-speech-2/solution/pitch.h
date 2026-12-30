#pragma once
#include "sig.h"
struct Candidate {
 int h,g;float score,fit,d;
};
static void pitch_features(Feat&z,const Peak&q,const vector<Frame>&frames,const Candidate& c,float alt,float high,float high2){
 const Frame&f=frames[q.t];
 const int i=c.g; const Tune &s=f.score[i];
 float a=f.sw+1.e-6f, b=f.power+1.e-10f,p=s.sal+1.e-6f;
 z.add(i,0,NP);z.pos(c.h-1,4);z.pos(q.f,600);
 z.add(q.logamp,-7,2);z.pos(q.rank,3); z.add(q.amp/sqrt(b)); z.pos(a,4);
 z.add(q.sharp,0,1.4);z.pos(fabs(q.shift),.5);z.pos(fabs(q.chirp),.3);
 z.sym(c.d,1);z.pos(fabs(c.d),1);
 z.pos(s.sal,2);z.pos(s.n,5);
 z.add(s.sal/a);z.add(s.power/b);z.add((s.sal-q.w)/a,-.25,1);
 z.add(s.even/p);z.add(s.low/p);z.add(s.prim/p,0,.75);z.add(s.second/p,0,.75);
 z.pos(s.prim,.2);z.pos(s.second,.2);z.add(s.low/a);
 z.add(c.fit/(f.hi+1.e-6f));z.add(c.score/(f.hi+1.e-6f));z.add(alt/(f.hi+1.e-6f));
 z.sym((c.score-alt)/(f.hi+1.e-6f),.2);
 z.add(i+NOCT<NP? f.score[i+NOCT].fit/(s.fit+.001f):0,0,2);
 z.add(i>=NOCT? f.score[i-NOCT].fit/(s.fit+.001f):0,0,2);
 z.add(fabs(i-f.best),0,100);z.pos(fabs(i-f.best),6);
 z.add(high);z.add(high2);
 // Support from other sinusoidal peaks, e.g. with shared frequency modulation
 float rm=0,cm=0,mx=0,mn=0,cn=0;
 float hz=pitchhz(i);
 for(int j=0;j<min((int)f.p.size(),16);j++)if(j!=q.rank){
  auto&r=f.p[j];int k=ir(r.f/hz); if(k==0)continue;
  float delta=r.f-k*hz;float u=r.w*closeness(delta/hsig(r.f));
  float dv=(r.shift-q.shift),dc=(q.f*r.chirp-r.f*q.chirp)/(r.f+q.f);
  rm+=u*closeness(dv*2.5f);cm+=u*closeness(dc*10);
  mx=max(mx,u); mn+=u*closeness(delta/(2.f+.004f*r.f));
  if(k==c.h-1||k==c.h+1)cn+=u;
 }
 z.pos(mx,.25);z.add(rm/a);z.add(cm/a);z.add(mn/a);z.pos(cn,.3);
}
static int pitch_candidates(const Peak&q,const Frame&f,Candidate *cand){
 int n=0;
 float sig=hsig(q.f),grid=pitchg(q.f);int width=ir((1.5f*1.44f*NOCT*sig)/q.f);
 for(int h=max(1,int(q.f/430));h<=min(60,(int)(q.f/55.f)+1);h++){
  float g=grid-NOCT*log2f(h);
  int a=max(ir(g)-width,0), b=min(ir(g)+width,NP-1);
  if(a>b)continue;
  float best=-1;int r=a;
  for(int i=a;i<=b;i++){
   float d=(g-i)*(.6931f/NOCT)*q.f/sig;
   float val=f.score[i].fit*closeness(d*.48f);
   if(val>best)best=val,r=i;
  }
  float diff=(q.f-pitchhz(r)*h)/sig;
  cand[n++]={h,r,best,f.score[r].fit,diff};
 }
 return n;
}
static void pitch_process(Peak&q,const vector<Frame>&fr,const RF&forest,Data*data=nullptr){
 Candidate cand[64];int nc=pitch_candidates(q,fr[q.t],cand);
 float best=-1,second=0;
 for(int j=0;j<nc;j++)if(cand[j].score>best)second=max(0.f,best),best=cand[j].score;else second=max(second,cand[j].score);
 for(int j=0;j<nc;j++){
  Candidate &c=cand[j]; float alt=c.score==best?second:best;
  float a=0,b=0;
  for(int t=max(q.t-3,0);t<=min(q.t+3,int(fr.size())-1);t++)if(t!=q.t){
   int w=abs(t-q.t)*3+1;
   float val=0;for(int i=max(0,c.g-w);i<=min(NP-1,c.g+w);i++)val=max(val,fr[t].score[i].fit);
   if(t<q.t)a+=val/(fr[t].hi+1.e-6f);else b+=val/(fr[t].hi+1.e-6f);
  }
  Feat z; pitch_features(z,q,fr,c,alt,max(a,b)/3,min(a,b)/3);
  if(data)data->add(z,q.actual==c.h?1.f:0.f);
  else{
   float prob=forest.pred(z);
   if(prob>q.prob){q.prob2=q.prob;q.g2=q.g;q.g=c.g;q.prob=prob;q.order=c.h;}
   else if(prob>q.prob2){q.prob2=prob;q.g2=c.g;}
   q.conf+=prob;
  }
 }
}
static Data pitch_train(Mix&m,RNG &rng,int limit){
 Data d;
 for(int s=0;s<limit;s++){
  auto&f=m.frames[rng()%m.T];if(f.p.empty())continue;
  float r=uni(rng);int j=int(r*r*11);
  if(j<(int)f.p.size())pitch_process(f.p[j],m.frames,{},&d);
 }
 return d;
}
static const int nkeep=opt("NKEEP",9);
static void analyze_pitch(Mix&m,const RF&forest){
 for(auto&f:m.frames){
  for(auto&q:f.p){
   if(q.rank>=nkeep || (q.amp<.022f&&q.rank>2))break;
   pitch_process(q,m.frames,forest);
   q.index=m.nodes.size();m.nodes.push_back(&q);
  }
 }
}
