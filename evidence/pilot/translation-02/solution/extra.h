#pragma once
#include "perm.h"
struct Compatibility{
 vector<pair<int,float>> names;
 float operator()(int y)const{
  for(auto [a,b]:names)if(a==y)return b;
  return 0;
 }
};
using Ctx=vector<Compatibility>;
unordered_map<u64,Ctx> comp;
void loadctx(const VV&seq,string file){
 ifstream in(file,ios::binary);assert(in);
 for(auto&x:seq){Ctx v(x.size());for(auto&p:v){int n;in.read((char*)&n,4);p.names.resize(n);in.read((char*)p.names.data(),8*n);assert(in);}comp[seqkey(x)]=move(v);}
}
void addctx(Feats&f,int a,int b,const Phrase&p,const Ctx&ctx){
 for(int i=a;i<b;i++){
  int mask=p.link[i-a];auto&c=ctx[i];
  if(!mask){f[CTX0]+=c(0);continue;}
  float t=0;int num=0;
  while(mask){int j=__builtin_ctz(mask);t+=c(p.words[j]);mask&=mask-1;num++;}
  f[CTX]+=t/(.5f+.5f*num);
 }
}
using Presence=vector<pair<int,float>>;
unordered_map<u64,Presence> glx;
void loadmass(const VV&seq,string file){
 ifstream in(file,ios::binary);assert(in);
 for(auto&x:seq){int n;in.read((char*)&n,4);Presence v(n);in.read((char*)v.data(),8*n);assert(in);glx[seqkey(x)]=move(v);}
}
float probOf(const Presence&v,int y,int vocab){
 if(y>=vocab)return .65f;
 auto it=lower_bound(v.begin(),v.end(),make_pair(y,-1.f));
 if(it==v.end()||it->first!=y)return .012f;
 return it->second;
}
