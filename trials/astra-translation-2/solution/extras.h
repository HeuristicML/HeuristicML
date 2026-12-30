#pragma once
#include "decoder.h"

// Additional generative and count features for n-best rescoring.
namespace Extra {
struct Bilingual {
 bool firstsrc=false,classes=false,reverse=false;
 Dict<int> ids;
 LM model;
 struct Unit{int id,order;};
 template<class Links>
 void convert(const VI&x,const VI&y,const Links&a,VI&v,bool fit){
  if(reverse){v.assign(y.rbegin(),y.rend());return;}
  auto&f=firstsrc?x:y;auto&e=firstsrc?y:x;int n=f.size();
  v.assign(n,-1);
  for(auto [i,j]:a){int u=firstsrc?i:j,d=firstsrc?j:i;if(v[u]<0||d<v[u])v[u]=d;}
  auto&fc=firstsrc?sx.c:ty.c;auto&ec=firstsrc?ty.c:sx.c;
  for(int i=0;i<n;i++){
   int w=f[i],b=v[i]<0?0:e[v[i]];
   if(classes){w=fc[w];b=ec[b];}
   u64 h=ij(w,b);
   if(fit){int &t=ids[h];if(!t)t=ids.n+WBase;v[i]=t;}
   else v[i]=ids.at(h,Unk);
  }
 }
 void run(vector<List>&r,int f,int order,float bias){
  firstsrc=f==Bis||f==Bcs;classes=f==Bc||f==Bcs;reverse=f==Reverse;
  {
   vector<VI> seqs(train.size());
   for(int i=0;i<train.size();i++)convert(train[i].x,train[i].y,train[i].a,seqs[i],true);
   model.build(order,nullptr,&seqs,reverse?tgt.size():int(ids.n)+WBase+1);
  }
  #pragma omp parallel
  {
   unique_ptr<Decode::Cache> c(new Decode::Cache);VI u;
   #pragma omp for schedule(dynamic,8)
   for(int i=0;i<r.size();i++)for(auto&h:r[i]){
    convert(query[i].x,h.y,h.links,u,false);
    int s=model.begin();float score=0;
    for(int w:u)score+=c->advance(s,w,model)-(reverse?0:model.first[w].l);
    score+=c->advance(s,Eos,model);
    h.f[f]=score-bias*(int)u.size()-(reverse?h.f[Lm]:0);
   }
  }
  tick(names[f]);
 }
};
void basic(const VI&x,List&v){
 // Precompute sparse sentence-specific lexical association matrices.
 Dict<int> yi;VI words;
 for(auto&h:v)for(int y:h.y){int&id=yi[y];if(!id){id=words.size()+1;words.push_back(y);}}
 int n=x.size(),m=words.size();VF ef(m*n),fe(m*n),xi(n),yj(m);
 for(int i=0;i<n;i++){
  auto z=lex.counts.at(ij(x[i],0));xi[i]=z.fe;
  for(int j=0;j<m;j++){
   auto a=lex.counts.at(ij(x[i],words[j]));ef[j*n+i]=a.ef;fe[j*n+i]=a.fe;
   if(!i)yj[j]=lex.counts.at(words[j]).ef;
  }
 }
 for(auto&h:v){
  int l=h.y.size();VI dx(n),dy(l);for(auto a:h.links){dx[a.x]++;dy[a.y]++;}
  h.f[Del]=count(dx.begin(),dx.end(),0);h.f[Ins]=count(dy.begin(),dy.end(),0);
  float shape=0,extra=0;
  for(auto z:h.plan){int s=z.j-z.i,t=z.end-z.start;
   shape+=abs(t-s);extra+=logf(min(3000,(int)z.count)+.5f);
  }
  h.f[Shape]=shape;h.f[ExtraS]=extra;
  VF ax=xi;float sy=0;
  for(int y:h.y){int j=yi.at(y)-1;float a=yj[j];
   for(int i=0;i<n;i++){a+=ef[j*n+i];ax[i]+=fe[j*n+i];}
   sy+=logf(a+1.e-5f)+1.4f;
  }
  float sx=0;for(float f:ax)sx+=logf(f+1.e-5f);
  h.f[ALeft]=sx;h.f[ARight]=sy;
 }
}
void run(vector<List>&r){
 if(cfg.I("basic")){
  #pragma omp parallel for schedule(dynamic,8)
  for(int i=0;i<r.size();i++)basic(query[i].x,r[i]);
  tick("basic");
 }
 int o=cfg.I("bgram",4);
 if(cfg.I("reverse"))Bilingual().run(r,Reverse,5,0);
 if(cfg.I("bilm")&1)Bilingual().run(r,Bi,o,1.25f);
 if(cfg.I("bilm")&2)Bilingual().run(r,Bc,o,1.6f);
 if(cfg.I("bilm")&4)Bilingual().run(r,Bis,o,0);
 if(cfg.I("bilm")&8)Bilingual().run(r,Bcs,o,0);
}
}
