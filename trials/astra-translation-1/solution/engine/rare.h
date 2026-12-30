#pragma once
#include "table.h"
#include "morph.h"
// Transfer lexical statistics among automatically proposed variants
inline void rare_words(const Corpus& c,const Bitext& a,const Morph& morph,Table& table){
 int V=c.str.size();
 Flat<U> counts(1<<18);
 for(U l=0;l<a.size();l++)for(auto [i,j]:a[l])if(i>=0&&j>=0)counts[pairKey(c.src[l][i],c.tgt[l][j])]++;
 vector<vector<pair<U,U>>> tr(V);
 for(auto& x:counts.a)if(x.k)tr[x.k>>32].emplace_back(U(x.k),x.v);
 int nf=0,ns=0;
 float k=1.25f,boost=.8f;
 for(U w=4;w<(U)V;w++){
  U idx=table.idx.get(extend(0,w));
  if(!idx||c.fc[w]==0||c.fc[w]>60)continue;
  auto& opts=table.dict[idx];auto& self=tr[w];
  bool fallback=opts.size()==1&&opts[0].len==1&&opts[0].t[0]==w&&opts[0].base[LEXEF]==0&&opts[0].base[EF]==0;
  if(counts.get(pairKey(w,w))*3>=c.fc[w])continue;
  map<U,double> mass;
  double z=0,peak=0;
  for(auto [v,p]:morph.family[w]){
   if(p<.25f||!c.fc[v]||c.fc[v]>3000)continue;
   double lambda=sqrt(min(20u,c.fc[v]))*p*p;
   peak=max(peak,double(p)*min(1.,.28*sqrt(c.fc[v])+.55));
   z+=lambda;
   for(auto [y,m]:tr[v])if(c.ec[y]<5000){
    mass[y]+=lambda*m/c.fc[v];
   }
  }
  if(fallback)for(auto [y,m]:self)mass.try_emplace(y,0);
  if(fallback&&(self.size()||peak>.45)){
   if(!c.ec[w])opts.clear();
   nf++;
  }
  int change=0;
  for(auto [y,b]:mass){
   double q=k*peak*peak*b/max(z,1.0);
   float m=counts.get(pairKey(w,y));
   if(!m&&q<.09)continue;
   bool used=false;
   for(auto& p:opts)if(p.len==1&&p.t[0]==y){
    used=true;
    p.base[LEXEF]+=boost*log(1+q/(m+.2)),p.base[LEXFE]+=boost*log(1+q/(m+.2));
   }
   if(used)continue;
   if(!fallback&&(m>0||c.fc[w]>10||q<.18||c.ec[y]>1200))continue;
   double n=m+q,fr=min(1.,n/c.fc[w]),er=min(1.,n/c.ec[y]);
   Option p;p.ali=1;p.len=1;p.t[0]=y;
   p.b=p.f={log(.76f),log(.1f),log(.14f)};
   p.base[WORD]=p.base[PHRASE]=p.base[SINGLE]=1;
   p.base[LEXEF]=log(fr);p.base[LEXFE]=log(er);
   p.base[EF]=log(.58*fr);p.base[FE]=log(.58*er);
   opts.push_back(p);change++;
  }
  if(opts.empty()){
   Option p;p.ali=1;p.len=1;p.t[0]=w;
   p.b=p.f={log(.76f),log(.1f),log(.14f)};
   p.base[WORD]=p.base[PHRASE]=1;
   opts.push_back(p);
  }
  ns+=change;
 }
 msg()<<"rare: fallback "<<nf<<" new "<<ns<<"\n";
}
