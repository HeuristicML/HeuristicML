#pragma once
#include "decoder.h"
namespace Topics {
struct Model {
 Dict<int> xy,yy;
 VI cx,cy;
 vector<VI>doc,post;
 VF length;
 void build(){
  xy.alloc(18000000);yy.alloc(8000000);cx.resize(src.size());cy.resize(tgt.size());
  post.resize(src.size());doc.resize(train.size());
  for(int i=0;i<train.size();i++){
   auto&p=train[i];auto &y=doc[i];
   VI x=p.x;y=p.y;
   auto uniq=[](VI&a){sort(a.begin(),a.end());a.erase(unique(a.begin(),a.end()),a.end());};uniq(x);uniq(y);
   for(int a:x){post[a].push_back(i);cx[a]++;for(int b:y)xy[ij(a,b)]++;}
   for(int b:y){cy[b]++;for(int c:y)if(c<b)yy[ij(c,b)]++;}
   length.push_back(powf((x.size()+4.f)/20.f,-.55f));
  }
  fprintf(stderr,"[%.2f] sentence associations %zu + %zu\n",now(),xy.n,yy.n);
 }
 float lift(float f,float g,int c)const{
  float base=f*g/train.size();
  return logf(1+(c-base)/(base+1.0f+.005f*(f+g)));
 }
 void score(int id,List&v)const{
  auto&x=query[id].x;
  VI y;Dict<int>mid;
  for(auto&h:v)for(int z:h.y){auto&i=mid[z];if(!i){i=y.size()+1;y.push_back(z);}}
  int m=y.size(),n=x.size();
  VF co(m*n),self(m*m),topic(m),tr(m),ng(m);
  for(int b=0;b<m;b++){
   int t=y[b];float best=0,mx=0,top=0;
   for(int a=0;a<n;a++){
    int f=x[a],c=xy.at(ij(f,t));float p=lift(cx[f],cy[t],c);
    top+=p;best=max(best,p);
    co[a*m+b]=logf((c+10.f*max(1,cx[f])/train.size())/(cy[t]+10.f));
    mx=max(mx,(c+10.f*max(1,cy[t])/train.size())/(cx[f]+10.f));
   }
   topic[b]=(top-best)/sqrtf(max(n,1));tr[b]=logf(mx+1.e-7f)+1.5f;
   for(int z=0;z<b;z++){
    int a=min(t,y[z]),d=max(t,y[z]);int c=yy.at(ij(a,d));
    self[b*m+z]=self[z*m+b]=lift(cy[a],cy[d],c);
   }
  }
  // Inverted-file retrieval of training neighbours by content word overlap.
  VF sim(train.size());
  for(int a:x)if(cx[a]&&cx[a]<train.size()*.15f){float weight=logf(float(train.size())/cx[a])-.9f;
   for(int t:post[a])sim[t]+=weight;
  }
  vector<pair<float,int>>best;for(int i=0;i<sim.size();i++)if(sim[i])best.emplace_back(sim[i]*length[i],i);
  if(best.size()>96){nth_element(best.begin(),best.begin()+96,best.end(),greater<pair<float,int>>());best.resize(96);}
  float sum=0;for(auto[score,i]:best){float s=score*score;sum+=s;
   for(int t:doc[i])if(int k=mid.at(t))ng[k-1]+=s;
  }
  for(int b=0;b<m;b++)ng[b]=logf((ng[b]/(sum+1.e-6f)+.008f)/(.008f+float(cy[y[b]])/train.size()));
  for(auto&h:v){
   VI u;for(int a:h.y)u.push_back(mid.at(a)-1);
   int k=u.size();float b=0,c=0,z=0,r=0,s=0;
   VF rev(n,-15);
   for(int i=0;i<k;i++){
    int a=u[i];b+=topic[a];r+=ng[a];z+=tr[a];
    for(int j=0;j<n;j++)rev[j]=max(rev[j],co[j*m+a]);
    for(int j=0;j<i;j++){
     if(a==u[j])s+=min(8.f,logf(160000.f/(cy[y[a]]+1.f)));
     else if(i-j>2)c+=self[u[j]*m+a];
    }
   }
   h.f[CocPhrase]=z;h.f[CocWord]=accumulate(rev.begin(),rev.end(),0.f);
   h.f[CocTopic]=b;h.f[CocSelf]=c/sqrtf((float)max(k,1));h.f[Repeat]=s;h.f[MatchKnn]=r;
  }
 }
 void run(vector<List>&r){
  build();
  #pragma omp parallel for schedule(dynamic,3)
  for(int i=0;i<r.size();i++)score(i,r[i]);
  tick("topic scores");
 }
};
}
