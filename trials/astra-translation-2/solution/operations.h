#pragma once
#include "decoder.h"
namespace Ops {
struct Convert {
 Dict<int> ids;
 int mode;
 bool srcside,operation,reverse,xc,yc;
 static constexpr int Base=12;
 Convert(int mode):mode(mode){
  srcside=mode==RevO||mode==RevC||mode==WXS||mode==WYS||mode==AlignY||mode==Bws;
  operation=mode>=Osm&&mode<=RevC;
  reverse=mode==Bw||mode==Bws;
  xc=mode==OsmC||mode==RevC||mode==WY||mode==WYS||reverse;
  yc=mode==OsmC||mode==RevC||mode==WX||mode==WXS||reverse;
 }
 template<class A> void convert(const VI&x,const VI&y,const A&links,bool fitting,VI&out){
  auto put=[&](int u,int v){ // first side: at output position; second: aligned predictor
   int a=srcside?u:v,b=srcside?v:u;
   if(xc)a=sx.c[a];
   if(yc)b=ty.c[b];
   u64 h=ij(a+1,b+1);int t;
   if(fitting){auto&q=ids[h];if(!q)q=ids.n+Base;t=q;}else t=ids.at(h,Unk);
   out.push_back(t);
  };
  auto&f=srcside?x:y;auto&e=srcside?y:x;
  int n=f.size(),m=e.size();
  VI other(n,-1),aligned(m,0);
  for(auto [i,j]:links){int u=srcside?i:j,v=srcside?j:i;if(other[u]<0||v<other[u])other[u]=v;aligned[v]=1;}
  out.clear();if(!operation){
   for(int i=0;i<n;i++)put(mode==AlignX||mode==AlignY?0:f[i],other[i]<0?0:e[other[i]]);
   if(reverse)std::reverse(out.begin(),out.end());
   return;
  }
  VI seen(m,0),a;
  int last=-1;
  for(int j=0;j<m&&!aligned[j];j++){put(0,e[j]);last=j;seen[j]=true;}
  for(int i=0;i<n;i++){
   if(other[i]<0){put(f[i],0);continue;}
   a.clear();a.push_back(other[i]);
   if(links.size()>0)for(auto [u,v]:links){int t=srcside?u:v,w=srcside?v:u;if(t==i&&w!=other[i])a.push_back(w);}
   for(int j:a){
    if(!seen[j]){
     if(j>last+1){bool gap=false;for(int k=last+1;k<j;k++)gap|=!seen[k];out.push_back(gap?4:5);}
     if(j<=last)out.push_back(last-j<=1?6:last-j<=3?7:8);
     last=j;seen[j]=true;
    }else out.push_back(9);
    put(f[i],e[j]);
    for(int k=j+1;k<m&&!aligned[k]&&!seen[k];k++){put(0,e[k]);last=k;seen[k]=true;}
   }
  }
 }
 void run(vector<List>&v){
  LM lang;int order=cfg.I("oporder",4);
  {vector<VI>seq(train.size());for(int i=0;i<train.size();i++)convert(train[i].x,train[i].y,train[i].a,true,seq[i]);
   lang.build(order,nullptr,&seq,ids.n+Base+1);
  }
  #pragma omp parallel
  {
   VI u;unique_ptr<Decode::Cache>cache(new Decode::Cache);
   #pragma omp for schedule(dynamic,2)
   for(int i=0;i<v.size();i++)for(auto&h:v[i]){
    convert(query[i].x,h.y,h.links,false,u);int s=lang.begin();float f=0;
    for(int w:u){f+=cache->advance(s,w,lang);if(w>=Base||w==Unk)f-=lang.first[w].l;}
    f+=cache->advance(s,Eos,lang);h.f[mode]=f-1.6f*h.y.size();
   }
  }
  tick(names[mode]);
 }
};
void run(vector<List>&v){int bits=cfg.I("ops",0);for(int i=Osm;i<=Bws;i++)if(bits&(1<<(i-Osm)))Convert(i).run(v);}
}
