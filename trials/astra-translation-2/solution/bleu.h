#pragma once
#include "features.h"
struct Counts {
 int ref=0,len=0,match[4]={},total[4]={};
 void add(const Counts&b,int s=1){ref+=s*b.ref;len+=s*b.len;
  for(int k=0;k<4;k++){match[k]+=s*b.match[k];total[k]+=s*b.total[k];}}
 double bleu() const{
  if(!len||!total[3])return 0.;
  double p=1;for(int i=0;i<4;i++)p*=double(match[i])/total[i];
  return 100*sqrt(sqrt(p))*(len>=ref?1.:exp(1.-double(ref)/len));
 }
 void show(const char *label="")const{
  fprintf(stderr,"[%.2f] %s BLEU %.4f, precisions",now(),label,bleu());
  for(int i=0;i<4;i++)fprintf(stderr," %.2f",100.*match[i]/total[i]);
  fprintf(stderr," lenratio %.4f (%d/%d)\n",double(len)/ref,len,ref);
 }
};
struct Metric {
 struct Stat{int n=0;u32 id=0,c=0;};
 Dict<Stat> gram;int len;u32 seq=0;
 template<typename Fn>void grams(const VI&y,Fn v){
  for(int a=0;a<y.size();a++){
   u64 h=0;for(int i=a;i<min((int)y.size(),a+4);i++)v(h=step(h,y[i]),i-a);
  }
 }
 Metric(const VI&ref){len=ref.size();gram.alloc(len*4);grams(ref,[&](u64 h,int){++gram[h].n;});}
 Counts score(const VI&y){
  Counts c;c.ref=len;c.len=y.size();seq++;
  for(int k=0;k<4;k++)c.total[k]=max(0,c.len-k);
  grams(y,[&](u64 h,int k){auto p=gram.get(h);if(!p)return;
   if(p->id!=seq){p->id=seq;p->c=0;}if(++p->c<=p->n)++c.match[k];});
  return c;
 }
};
struct Step {
 uint16_t i,j,start,end,count;
};
struct Point{uint16_t x,y;};
struct Hypo { VI y;vector<Step> plan;vector<Point> links;Fea f={};u64 key=0;Counts c;};
using List=vector<Hypo>;
int winner(const List&v,const Fea&w){float score=-1e30f;int i0=0;
 for(int i=0;i<(int)v.size();i++){float x=dot(w,v[i].f); if(x>score){score=x;i0=i;}}
 return i0;
}
