#pragma once
#include "dynamic.h"
// Windowed chirps at integer-Hz offsets, indexed by change of frequency per hop.
struct AtomTable {
 static constexpr int STEPS=43,WIDTH=100;
 C z[STEPS][WIDTH];
 void init(){
  for(int h=0;h<STEPS;h++)for(int f=0;f<WIDTH;f++){
   C a=0;
   for(int i=0;i<=L/2;i++){
    float phi=pi*h*i*i/(sr*H);
    float b=win[L/2-i]*cosf(2*pi*f*i/sr)*(i>0?2:1);
    a+=b*C(cosf(phi),sinf(phi));
   }
   z[h][f]=a*(2.f/L);
  }
 }
 inline C at(float h,float freq)const{
  int d=ir(fabs(freq));if(d>=WIDTH)return 0;
  C v=z[min(STEPS-1,ir(fabs(h)))][d];return h<0?conj(v):v;
 }
};
static AtomTable atoms;
struct Line {
 int order;
 float hz,slope;
 int lo,hi;
 float norm2=0;
 C v[32],dot=0,coef=0;
 void analyze(const Frame&f,int h,float fr,float d){
  order=h;hz=fr*h;slope=d*h;
  lo=max(0,int(hz/df)-12);hi=min(K-1,int(hz/df)+13);
  for(int k=lo;k<=hi;k++){
   C b=atoms.at(slope,hz-k*df);
   v[k-lo]=b;dot+=conj(b)*f.X[k];norm2+=norm(b);
  }
 }
 void fit(const vector<Line>&others,float ridge,float ridge2){
  // For each line use the nearest opposite atom as a nuisance term,
  // and a 2x2 Hermitian ridge solve.
  float distance=60.f;const Line*q=nullptr;
  for(auto&other:others)if(abs(other.hz-hz)<distance)distance=abs(other.hz-hz),q=&other;
  float a=norm2+ridge;
  coef=dot/a;
  if(q){
   C c=0;for(int k=max(lo,q->lo);k<=min(hi,q->hi);k++)c+=conj(v[k-lo])*q->v[k-q->lo];
   float b=q->norm2+ridge2;
   coef=(b*dot-c*q->dot)/(a*b-norm(c));
  }
 }
};
struct Harmonic {
 float g=-1,dg=0,p=0,s=0,hz=60,slope=0;
 float ridge=0;
 C spec[K]={};
 vector<Line> lines;
 void tune(const Frame&f,const ToneTrack&v,const ToneTrack&other){
  g=v.g;dg=v.slope;p=v.prob;
  if(g<0)return;
  float h=pitchhz(g),h2=pitchhz(other.g);
  // Estimate a small common mistuning from harmonic peaks with little competition.
  float w=.16f,a=0;
  for(auto &q:f.p){
   int k=ir(q.f/h);if(k==0||k>14)continue;
   float y=(q.f-k*h)/(.7f*hsig(q.f));
   float clash=other.prob*closeness(harmonic_delta(q.f,h2)/hsig(q.f));
   float u=q.w*closeness(y)*(1-.84f*clash)*(1+2*q.prob*closeness((q.g-g)/5));
   float d=(q.f-k*h)/(k*h);
   a+=u*d;w+=u;
  }
  hz=h*(1+clip(a/w,-.012,.012));s=w;
  slope=hz*(.693147f*dg/NOCT);
 }
 void project(const Frame&f){
  if(g<0||p<.018f)return;
  int n=min(42,int(4020/hz));lines.resize(n);
  for(int i=0;i<n;i++)lines[i].analyze(f,i+1,hz,slope);
  ridge=.16f+.38f*(1-p)/(p+.04f);
 }
 void estimate(const Harmonic&other){
  for(auto &r:lines){
   r.fit(other.lines,ridge,other.ridge);
   for(int k=r.lo;k<=r.hi;k++)spec[k]+=r.coef*r.v[k-r.lo];
  }
 }
};
struct HarmPair {Harmonic s[2];};
struct Notes {
 Chain chain;
 vector<HarmPair> harm;
 void analyze(const Mix&m,const Local&l,const Orient&o,const vector<float>&x,const RF&rf){
  chain.guess(m,l,o,rf);chain.solve(o,x,.78f,.7f);harm.resize(m.T);
  for(int t=0;t<m.T;t++){
   auto&s=harm[t].s;auto&f=m.frames[t];auto&seq=chain.seq[t];
   for(int k=0;k<2;k++){s[k].tune(f,seq.track[k],seq.track[1-k]);s[k].project(f);}
   for(int k=0;k<2;k++)s[k].estimate(s[1-k]);
  }
 }
 void features(Feat&z,const Mix&m,const Peak&q,float sign)const{
  auto&u=chain.seq[q.t];auto&s=harm[q.t].s;auto&f=m.frames[q.t];
  z.add(u.sign*sign,-1,1);
  int ic=sign<0;
  float w[2]={},ps[2]={},ph[2]={},ds[2]={},b=.0000001f,num[2]={},a2[2]={},f0[2]={};
  for(int i=q.l;i<=q.r;i++)b+=norm(f.X[i]);
  for(int k=0;k<2;k++){
   int j=k^ic;auto&tr=s[j];auto&v=u.track[j];
   z.add(tr.p);z.add(v.total);z.add(v.expl,0,4);z.pos(tr.s,.8);
   float d=harmonic_delta(q.f,tr.hz);
   float r=closeness(d/hsig(q.f));
   ds[k]=d;w[k]=tr.p*r;f0[k]=tr.hz;
   z.pos(d,8);z.pos(d/hsig(q.f),1);z.add(w[k]);z.pos(abs(q.g-v.g),6);
   z.pos(ir(q.f/tr.hz),4);z.pos(abs(tr.dg),3);
   for(int i=q.l;i<=q.r;i++){
    auto a=tr.spec[i];ps[k]+=norm(a);ph[k]+=dot(a,f.X[i]);
   }
   z.pos(ps[k]/b,.5);z.add(ph[k]/b,-.28,1.3);
   for(int t=max(0,q.t-2);t<=min(m.T-1,q.t+2);t++)if(t!=q.t){
    auto&other=harm[t].s[j];
    int n=ir(q.f/tr.hz);
    if(n>0&&n<=(int)other.lines.size()){
     float prob=other.p*closeness((tr.g-other.g)/12);
     a2[k]+=prob;num[k]+=prob*mag(other.lines[n-1].coef);
    }
   }
   z.pos(num[k],.2);z.pos(num[k]/(q.amp+.0001f),1);
  }
  z.sym(ds[0]-ds[1],18);z.add((w[0]-w[1])/(w[0]+w[1]+.04f),-1,1);
  z.add((ps[0]-ps[1])/(ps[0]+ps[1]+.01f*b),-1,1);
  z.add((ph[0]-ph[1])/b,-1.32f,1.32f);
  z.add((num[0]-num[1])/(num[0]+num[1]+.015f),-1,1);
  z.pos(abs(f0[0]-f0[1]),28);
  float a=u.primary[0].g,h=u.primary[1].g;
  z.add(u.primary[0].prob);z.add(u.primary[1].prob);z.pos(abs(q.g-a),8);z.pos(abs(q.g-h),8);
 }
};
