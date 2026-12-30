#pragma once
#include "pitch.h"
struct PitchStats {
 float mean,sd,centr,leftp,rightp,balance;
 float accum[NP]={};
};
static PitchStats describe(Mix&m){
 PitchStats s={};
 float w=1.e-6f;
 for(auto q:m.nodes){
  float wt=q->amp*q->prob*q->prob;
  s.accum[int(q->g)]+=wt;w+=wt;
 }
 for(int i=0;i<NP;i++){s.accum[i]/=w;s.mean+=s.accum[i]*i;}
 float left=0,a=0,best=0;
 for(int i=0;i<NP;i++){
  s.sd+=s.accum[i]*sq(i-s.mean);
  left+=s.accum[i];a+=s.accum[i]*i;
  s.accum[i]=left;
  if(left<.12f||left>.88f)continue;
  float gain=sq(a-left*s.mean)/(left*(1-left));
  if(gain>best){best=gain;s.leftp=a/left;s.rightp=(s.mean-a)/(1-left);s.balance=left;}
 }
 s.sd=sqrt(1+s.sd);s.centr=(s.leftp+s.rightp)*.5f;
 // Local hypothesis strength and competing pitch
 for(auto q:m.nodes){
  float near=0,other=0,balt=0;
  for(auto&r:m.frames[q->t].p){
   if(r.index<0)break;
   float a=closeness((q->g-r.g)/9);
   near+=sq(r.amp)*a;other+=sq(r.amp)*(1-a);
   float u=r.amp*(1-a)*r.prob;
   if(u>balt){q->otherg=r.g;q->otherprob=(1-a)*r.prob;balt=u;}
  }
  q->ene=sqrt(near);q->otherene=sqrt(other);
 }
 return s;
}
static void pair_features(Feat&z,const Peak&q,const Peak&r,const PitchStats&s){
 // q louder than r
 int dt=abs(q.t-r.t);
 float d=fabs(q.g-r.g),dfreq=fabs(q.f-r.f);
 z.pos(dt,6);z.pos(dt,1.5);
 z.pos(d,20);z.pos(d,4);z.pos(d,60);
 z.pos(dfreq,160);z.pos(dfreq,25);z.pos(fabs(q.logamp-r.logamp),2);
 z.add(q.prob);z.add(r.prob);z.add(q.conf,0,1.4);z.add(r.conf,0,1.4);
 z.add(q.g,0,NP);z.add(r.g,0,NP);
 z.add(min(q.g,r.g),0,NP);z.add(max(q.g,r.g),0,NP);
 z.pos(q.f,600);z.pos(r.f,600);z.pos(q.order,3);z.pos(r.order,3);
 z.add(q.logamp,-7,2);z.add(r.logamp,-7,2);z.pos(q.rank,3);z.pos(r.rank,4);
 z.add(q.sharp,0,1.4);z.add(r.sharp,0,1.4);z.pos(fabs(q.chirp),.2);z.pos(fabs(r.chirp),.2);
 z.pos(fabs(q.shift-r.shift),.4);z.pos(fabs(q.chirp-r.chirp),.2);
 z.pos(fabs((q.f*r.chirp-r.f*q.chirp)/(q.f+r.f)),.1);
 z.pos(fabs(q.f*r.order-r.f*q.order)/(q.order+r.order+.5f),10);
 z.add(q.prob2);z.add(r.prob2);
 z.pos(fabs(q.g-r.g2),18);z.pos(fabs(q.g2-r.g),18);z.pos(fabs(q.g2-r.g2),18);
 z.pos(q.ene,.5);z.pos(r.ene,.5);z.pos(q.otherene,.5);z.pos(r.otherene,.5);
 z.add(q.ene/(q.otherene+q.ene+1.e-7f));z.add(r.ene/(r.otherene+r.ene+1.e-7f));
 z.pos(fabs(q.ene-r.ene),.25);
 z.add(q.otherprob);z.add(r.otherprob);
 z.pos(fabs(q.otherg-r.g),22);z.pos(fabs(r.otherg-q.g),22);z.pos(fabs(q.otherg-r.otherg),22);
 z.pos(fabs(q.otherg-q.g),22);z.pos(fabs(r.otherg-r.g),22);
 z.sym(q.g-q.otherg,20);z.sym(r.g-r.otherg,20);
 z.sym((q.g-q.otherg)*(r.g-r.otherg),1000);
 // distribution of f0 in the utterance
 z.add(s.mean,30,230);z.add(s.sd,0,80);z.add(s.centr,30,230);
 z.add(s.balance,.1,.9);z.add(s.rightp-s.leftp,0,155);
 z.pos(d/s.sd,.8);z.sym(q.g-s.mean,25);z.sym(r.g-s.mean,25);
 z.sym((q.g-s.mean)*(r.g-s.mean),600);z.sym((q.g-s.centr)*(r.g-s.centr),600);
 z.sym((q.g-s.centr)*(r.g-s.centr)/sq(s.sd),.6);
 z.add(s.accum[int(q.g)]);z.add(s.accum[int(r.g)]);z.add(fabs(s.accum[int(q.g)]-s.accum[int(r.g)]));
 z.add(fabs(.5f*(s.accum[int(q.g)]+s.accum[int(r.g)])-.5f),0,.5);
 float cr=closeness((q.g-r.g)/21)*q.prob*r.prob;
 z.add(cr);z.add(closeness((q.g-r.g2)/21)*q.prob*r.prob2+closeness((q.g2-r.g)/21)*q.prob2*r.prob);
}
struct Edge {int i,j;float wt,val;};
