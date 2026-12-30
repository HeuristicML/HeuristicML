#pragma once
#include "tone.h"
struct Option {float g,prob;};
struct VoiceState {
 int rev;
 array<float,2> g;
 float em=0,fwd=0,bwd=0,post=0;
 float pitch(int k)const{return g[k^rev];}
};
static float contcost(float g,float h){
 if(g<0||h<0)return g==h?1.f:.48f;
 return .117f+1.27f*closeness((g-h)/6.2f);
}
struct ToneTrack {
 float g=-1,prob=0,total=0,expl=0,slope=0;
};
// Joint finite state: an orientation and two pitch hypotheses, including
// the possibility of no pitch on either side. Forward and backward tables
// both include the emission, so account for this when taking marginals.
struct States {
 vector<VoiceState> st;
 vector<Option> hyp[2];
 float oriented=0;
 float sign=0;
 ToneTrack track[2],primary[2];
 void init(const Candidates&can,float x,float sweight){
  for(int side=0;side<2;side++){
   auto &h=hyp[side];
   float sum=0;
   for(auto &c:can.p){if(c.u[side]>.009f)h.push_back({c.g,c.u[side]});sum+=c.u[side];}
   sort(h.begin(),h.end(),[](auto&a,auto&b){return a.prob>b.prob;});
   if(h.size()>3)h.resize(3);
   if(!h.empty())primary[side]={h[0].g,h[0].prob,sum};
   h.push_back({-1,max(.028f,1-sum)});
  }
  for(int k=0;k<2;k++){
   float prior=expf(x*(1-2*k)*sweight);
   for(auto&a:hyp[0])for(auto &b:hyp[1]){
    float wt=a.prob*b.prob*prior;
    if(a.g>=0&&b.g==a.g)wt*=.19f;
    st.push_back({k,{a.g,b.g},wt});
   }
  }
 }
 void update(const States&last,float same,bool forward){
  float s=0;
  for(auto&a:st){
   float p=0;
   if(&last==this)p=1;
   else for(auto&b:last.st){
    float w=contcost(a.g[0],b.pitch(a.rev))*contcost(a.g[1],b.pitch(1-a.rev));
    w*=a.rev==b.rev?same:1-same;
    p+=w*(forward?b.fwd:b.bwd);
   }
   (forward?a.fwd:a.bwd)=p*a.em;s+=p*a.em;
  }
  s=1.f/(s+1.e-15f);
  for(auto&a:st)(forward?a.fwd:a.bwd)*=s;
 }
 void posterior(){
  float w=0;
  for(auto&a:st){a.post=a.bwd*a.fwd/a.em;w+=a.post;}
  for(auto&a:st){a.post/=w+1.e-15f;sign+=a.post*(1-2*a.rev);}
  oriented=max(sign,-sign);
  for(int k=0;k<2;k++){
   auto&t=track[k];float z[NP]={};
   for(auto&a:st){
    float g=a.pitch(k);if(g<0)continue;
    t.total+=a.post;z[int(g)]+=a.post;
   }
   for(int i=0;i<NP;i++)if(z[i]>t.prob)t.g=i,t.prob=z[i];
  }
 }
};
struct Chain {
 vector<Candidates> can;
 vector<States> seq;
 void guess(const Mix&m,const Local&l,const Orient&o,const RF&rf){
  can.resize(m.T);for(int i=0;i<m.T;i++)can[i].process(m,l,o.vv[i],rf);
 }
 void solve(const Orient&o,const vector<float>&x,float sw=opt("SIGN",.85f),float smth=opt("SMOOTH",1.f)){
  int n=x.size();seq.clear();seq.resize(n);vector<float>same(n,.5f);
  for(int i=0;i<n;i++){
   if(i>0){auto r=o.near.data[i][R-1];
    float d=clip(r.rel*1.08f,-.994f,.994f);
    same[i]=1.f/(1+powf((1-d)/(1+d),smth));
   }
   seq[i].init(can[i],clip(x[i],-1.8,1.8),sw);seq[i].update(seq[max(0,i-1)],same[i],true);
  }
  for(int i=n-1;i>=0;i--){seq[i].update(seq[min(n-1,i+1)],same[min(n-1,i+1)],false);seq[i].posterior();}
  for(int i=0;i<n;i++)for(int k=0;k<2;k++){
   auto&v=seq[i].track[k];float a=0,b=.4f;
   for(int j=max(0,i-2);j<=min(n-1,i+2);j++)if(j!=i){
    auto&r=seq[j].track[k];float dt=j-i,d=r.g-v.g;
    float w=r.prob*closeness(d/(9+2*abs(dt)));a+=w*d/dt;b+=w;
   }
   v.slope=a/b;v.expl=b;
  }
 }
};
