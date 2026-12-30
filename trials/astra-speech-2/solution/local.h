#pragma once
#include "pair.h"
constexpr int CS=3;
struct Neighbor {
 Peak *pk=nullptr;
 float f=0,amp=0,pa=0,delta=0,match=0;
};
struct Path {
 array<Neighbor,2*CS+1> nb;
 float gmean=0,gconf=0,maxamp=0,pr=0;
 void make(Mix&m,Peak*p){
  float w=0,a=0,b=0;
  for(int j=-CS;j<=CS;j++){
   int t=p->t+j;
   if(t<0||t>=m.T)continue;
   auto &f=m.frames[t];auto &q=nb[j+CS];
   float sig=(11+.009f*p->f)*(1+.35f*abs(j));
   for(auto &r:f.p){
    float v=closeness((p->f-r.f)/sig);
    if(v>q.match){q.match=v;q.pk=&r;}
    if(r.index>=0){
     float u=r.prob*r.amp*closeness((r.g-p->g)/(5+4*abs(j)));
     w+=u;a+=u*r.g;b+=u*sq(r.g-p->g);
    }
   }
   if(q.pk==nullptr)continue;
   q.f=q.pk->f;q.amp=q.pk->amp*q.match;q.pa=q.pk->prob*min(1.f,q.match*1.8f);
   q.delta=q.f-p->f;maxamp=max(maxamp,q.amp);pr+=q.pa;
  }
  gmean=(a+.001f*p->g)/(w+.001f);gconf=w/(sqrt(b*w)+w+.1f);
 }
};
static float harmonic_delta(float hz,float f){return fabs(hz-ir(hz/f)*f);}
static void local_features(Feat&z,const Peak&q,const Peak&r,const PitchStats&s,const vector<Path>&path){
 pair_features(z,q,r,s);
 int dt=r.t-q.t;
 float fq=pitchhz(q.g),fr=pitchhz(r.g);
 float delta=harmonic_delta(q.f,fr),delta2=harmonic_delta(r.f,fq);
 z.pos(delta/hsig(q.f),2);z.pos(delta2/hsig(r.f),2);z.pos(delta/fr,.12);z.pos(delta2/fq,.12);
 z.pos(min(delta/hsig(q.f),delta2/hsig(r.f)),2);
 z.pos(fabs(q.f-r.f)/min(fq,fr),.8);
 z.pos(fabs(q.f-r.f)/max(fq,fr),.8);
 z.pos(fabs(q.f/max(q.order,1)-r.f/max(r.order,1)),5);
 z.add(q.f>=r.f);z.pos(fabs(q.sharp-r.sharp),.3);
 z.sym(q.shift*dt,.4);z.sym(r.shift*dt,.4);z.sym((q.shift-r.shift)*dt,.6);
 z.sym(q.chirp*r.chirp,.03);z.sym(q.shift*r.shift,.08);
 auto&a=path[q.index];auto&b=path[r.index];
 z.pos(fabs(a.gmean-b.gmean),10);z.pos(fabs(a.gmean-q.g),3);z.pos(fabs(b.gmean-r.g),3);
 z.add(a.gconf);z.add(b.gconf);z.add(a.pr,0,7);z.add(b.pr,0,7);
 z.pos(a.maxamp,.5);z.pos(b.maxamp,.5);z.add(q.amp/(a.maxamp+.0001f));z.add(r.amp/(b.maxamp+.0001f));
 auto&x=a.nb[dt+CS];auto&y=b.nb[-dt+CS];
 z.add(x.pk==&r||y.pk==&q);
 z.add(x.match);z.add(y.match);z.pos(x.amp,.3);z.pos(y.amp,.3);
 z.pos(fabs(x.f-r.f),16);z.pos(fabs(y.f-q.f),16);
 z.pos(harmonic_delta(x.f,fr)/hsig(x.f),2);z.pos(harmonic_delta(y.f,fq)/hsig(y.f),2);
 z.pos(fabs((x.pk?x.pk->g:0.f)-r.g),10);z.pos(fabs((y.pk?y.pk->g:0.f)-q.g),10);
 // similarity of local amplitude contours and motion of spectral lines
 float g1=0,g2=0,s1=0,s2=0,s3=0,s4=0,s5=0,u=0,c=0,cw=0,uv=0;
 for(int i=max(0,dt);i<=min(2*CS,dt+2*CS);i++){
  auto &aa=a.nb[i];auto &bb=b.nb[i-dt];
  if(!aa.pk||!bb.pk)continue;
  float w=aa.amp*bb.amp;
  s1+=sq(aa.amp);s2+=sq(bb.amp);s3+=w;
  float d=(aa.f*bb.pk->order-bb.f*aa.pk->order)/(aa.pk->order+bb.pk->order+.01f);
  g1+=w*aa.pa*bb.pa*closeness((aa.pk->g-bb.pk->g)/8);
  g2+=w*closeness(d/4.f);
  s4+=w*closeness((aa.pk->shift-bb.pk->shift)/.35f);
  s5+=w*closeness((aa.pk->chirp-bb.pk->chirp)/.22f);
  float d2=(aa.delta*r.f-bb.delta*q.f)/(q.f+r.f);
  u+=w*closeness(d2/3);
  if(i>max(0,dt)){
   auto &ap=a.nb[i-1];auto &bp=b.nb[i-dt-1];
   if(!ap.pk||!bp.pk)continue;
   float wt=sqrtf(w*ap.amp*bp.amp);
   float d1=(aa.delta-ap.delta)*r.f,d3=(bb.delta-bp.delta)*q.f;
   c+=wt*closeness((d1-d3)/((q.f+r.f)*3));cw+=wt;
   uv+=wt*sq((d1-d3)/(q.f+r.f));
  }
 }
 s3+=1.e-9f;z.add(s3/(sqrtf(s1*s2)+1.e-7f));z.add(g1/s3);z.add(g2/s3);z.add(s4/s3);z.add(s5/s3);z.add(u/s3);
 z.add(c/(cw+1.e-8f));z.pos(uv/(cw+.00001f),20);
}
struct Local {
 PitchStats ps;
 vector<array<float,CS*2+1>> link;
 vector<Peak*> anchor;
 float corr(int t,const Peak*p)const{
  if(p->index<0||abs(p->t-t)>CS)return 0;
  return link[p->index][t-p->t+CS];
 }
 void init(Mix&m){
  ps=describe(m);anchor.resize(m.T);
  for(int t=0;t<m.T;t++)if(!m.frames[t].p.empty())anchor[t]=&m.frames[t].p[0];
  link.resize(m.nodes.size());
 }
 void analyze(Mix&m,const RF&forest,Data*d=nullptr,RNG*rng=nullptr,int limit=0){
  init(m);
  vector<Path> paths(m.nodes.size());for(auto q:m.nodes)paths[q->index].make(m,q);
  for(auto q:m.nodes){
   auto &l=link[q->index];
   for(int t=max(0,q->t-CS);t<=min(m.T-1,q->t+CS);t++){
    auto a=anchor[t];if(!a)continue;
    if(d){
     float r=limit/(m.T*7.f*7)*(1.f+.2f*(3-abs(t-q->t)))*(q->rank>3?.65f:1.25f);
     if(uni(*rng)>r)continue;
    }
    Feat z;local_features(z,*a,*q,ps,paths);
    if(d)d->add(z,(a->target>0?1:-1)*q->target);
    else l[t-q->t+CS]=forest.pred(z);
   }
  }
 }
};
