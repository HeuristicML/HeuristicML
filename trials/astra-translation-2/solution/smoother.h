#pragma once
#include "analogy.h"
#include "phrase.h"
namespace Rare {
void smooth(){
 Model m;m.infer();
 Dict<float>prob;VF best(src.size());
 for(auto&e:m.pred){prob[ij(e.x,e.y)]=e.p;best[e.x]=max(best[e.x],e.p);}
 VI used(table.tr.size());
 for(auto&p:query)for(int i=0;i<p.x.size();i++){
  u64 h=0;
  for(int j=i;j<min((int)p.x.size(),i+table.maxx);j++){
   h=step(h,p.x[j]);int id=table.xids.at(h);if(!id||used[id])continue;used[id]=1;
   for(auto&o:table.tr[id].opts)for(auto [u,v]:o.a){
    int x=p.x[i+u],y=o.y[v];auto r=prob.get(ij(x,y));if(!r)continue;
    auto l=lex.counts.at(ij(x,y));
    if(l.c)o.f[Rconf]+=logf((*r+.015f)/(l.c/max(1.f,lex.cx[x]-lex.counts.at(ij(x,0)).c)+.015f));
    o.f[Spelling]+=logf((*r+.012f)/(best[x]+.012f));
   }
  }
 }
 int n=0;float cutoff=cfg.F("acut",.037);
 for(auto&e:m.pred){
  int x=e.x,y=e.y;if(e.p<cutoff||src.f[x]>150)continue;
  int id=table.xids.at(x);if(!id)continue;
  auto&q=table.tr[id];bool found=false;
  for(auto&o:q.opts)if(o.y.size()==1&&o.y[0]==y)found=true;
  if(found)continue;
  auto z=lex.counts.at(ij(x,y));float fx=max(1,src.f[x]);
  Opt o;o.y={y};o.a={{0,0}};o.f[Synth]=1;
  float py=clamp(z.c?z.ef:e.p,.001f,1.f);
  float px=clamp(z.c?z.fe:(e.p*fx/max(1,tgt.f[y])),.0001f,1.f);
  o.f[Pef]=o.f[Lef]=logf(py);o.f[Pfe]=o.f[Lfe]=logf(px);
  o.f[PP]=1;o.f[WP]=1;o.f[Rconf]=z.c?logf((e.p+.015f)/(z.ef+.015f)):0;
  o.f[Spelling]=logf((e.p+.012f)/(best[x]+.012f));
  for(int k=0;k<3;k++)o.b[k]=o.d[k]=logf(k==0?.7f:k==1?.08f:.22f);
  q.opts.push_back(move(o));n++;
 }
 fprintf(stderr,"[%.2f] %d additional lexical options\n",now(),n);
}
}
