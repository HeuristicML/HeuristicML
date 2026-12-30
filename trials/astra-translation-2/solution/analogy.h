#pragma once
#include "common.h"
#include "morph.h"
#include "forest.h"
// Lexical smoothing for low frequencies. Learn regular correspondences of
// suffix edits from pairs of bilingual links. On simulated sparse queries,
// learn the reliability of lexical candidates with a bagged classifier.
namespace Rare {
constexpr int D=58;
using Row=Bag::Row<D>;
struct LinkStat {int y,c;float q;};
struct Rule {
 struct Edit {string from,to;float weight;};
 vector<Edit> v;
 float n=0,mass=0;
 void add(string z,string y,float val){
  mass+=val;
  for(auto&e:v)if(e.from==z&&e.to==y){e.weight+=val;return;}
  v.push_back({move(z),move(y),val});
 }
};
struct Transfer {
 float sum=0,mx=0,un=0,ct=0,count=0,sim=0,agree=0,wt=0,d=0,g=0,rel=0;
 void add(int n,float prob,float support,float rarity,int dist,float similarity,float factor){
  float h=support*prob*factor;
  if(h>mx){mx=h;ct=n;agree=prob;wt=factor;d=dist;g=support;rel=rarity;}
  sum+=h;count++;un+=prob;sim=max(sim,similarity*prob);
 }
};
struct Candidate {
 Transfer agg[2];int y,c=0;float q=0,mx=0,tp=0,p=0;
};
struct Evidence {
 VI f,g,nullX,nullY;
 vector<vector<LinkStat>> trans;
 Morph dict;
 unordered_map<string,Rule> edits;
 Dict<int> endings;VI xc,yc;int total=0;
 static int suff(const string&s){int a=0;for(int i=max(0,(int)s.size()-2);i<(int)s.size();i++)a=a*256+(unsigned char)s[i];return a;}
 void count(int skip){
  f.resize(src.size());g.resize(tgt.size());nullX=f;nullY=g;trans.resize(f.size());
  xc.resize(65536);yc.resize(65536);
  vector<VI>matches(f.size());
  for(int t=0;t<train.size();t++)if(t%4!=skip){auto&p=train[t];
   VI cx(p.x.size()),cy(p.y.size());
   for(auto[i,j]:p.a){
    int x=p.x[i],y=p.y[j];matches[x].push_back(y);cx[i]++;cy[j]++;
    int a=suff(src.s[x]),b=suff(tgt.s[y]);endings[ij(a,b)]++;xc[a]++;yc[b]++;total++;
   }
   for(int i=0;i<cx.size();i++){f[p.x[i]]++;if(!cx[i])nullX[p.x[i]]++;}
   for(int j=0;j<cy.size();j++){g[p.y[j]]++;if(!cy[j])nullY[p.y[j]]++;}
  }
  for(int x=WBase;x<ssize(f);x++)if(f[x]){
   auto&v=matches[x];sort(v.begin(),v.end());float sum=0;
   for(int j=0,k;j<(int)v.size();j=k){k=j+1;while(k<v.size()&&v[k]==v[j])k++;
    int y=v[j];float p=(k-j)*(.1f+min(1.f,sqrtf((f[x]+2.f)/max(1,g[y]))));
    trans[x].push_back({y,k-j,p});sum+=p;
   }
   for(auto&t:trans[x])t.q/=sum;
   auto&a=trans[x];sort(a.begin(),a.end(),[](auto&l,auto&r){return l.q>r.q;});
   if(a.size()>16)a.resize(16);
   const string&s=src.s[x];for(int j=max(3,int(s.size())-5);j<=s.size();j++)if(!Morph::mid(s,j))dict.byprefix[s.substr(0,j)].push_back(x);
  }
 }
 void rules(){
  for(int x=WBase;x<f.size();x++)if(!trans[x].empty()){
   dict.neighbors(src.s[x],[&](int u,int,int,const string&k){
    if(trans[u].empty())return;
    auto&r=edits[k];r.n++;
    for(auto a:trans[x]){
     if(a.q<.07f)break;
     for(auto b:trans[u]){
      if(b.q<.07f)break;
      if(a.y==b.y){r.add("","",a.q*b.q);continue;}
      auto&y=tgt.s[a.y];auto&z=tgt.s[b.y];int h=Morph::prefix(y,z);
      if(h>=3&&h>=.5f*max(y.size(),z.size())&&!Morph::mid(y,h)&&z.size()-h<=4&&y.size()-h<=4)
       r.add(z.substr(h),y.substr(h),a.q*b.q);
     }
    }
   });
  }
  for(auto&[k,r]:edits){
   auto&v=r.v;sort(v.begin(),v.end(),[](auto&a,auto&b){return a.weight>b.weight;});
   if(v.size()>12)v.resize(12);
  }
 }
 vector<Candidate> candidates(int x)const{
  vector<Candidate>v;v.reserve(40);
  auto candidate=[&](int y)->Candidate&{for(auto&a:v)if(a.y==y)return a;v.push_back({{},y});return v.back();};
  for(auto a:trans[x]){auto &z=candidate(a.y);z.c=a.c;z.q=a.q;}
  const string&s=src.s[x];int n=s.size();
  if(g[copy_id[x]]||!f[x])candidate(copy_id[x]);
  for(int j=n;j>=max(3,n-5);j--)if(!Morph::mid(s,j)){
   auto p=dict.byprefix.find(s.substr(0,j));if(p==dict.byprefix.end())continue;
   for(int u:p->second){
    if(x==u||trans[u].empty())continue;
    const string&t=src.s[u];int m=t.size();if(j<n&&j<m&&s[j]==t[j])continue;
    int d=n+m-2*j;if(d>8)continue;
    string k=s.substr(j);k+='\0';k+=t.substr(j);
    auto it=edits.find(k);if(it==edits.end()||it->second.mass<.24f)continue;
    auto&r=it->second;float agree=(r.mass+.05f)/(r.n+5);
    if(agree<.02f)continue;
    float sim=float(j)/max(n,m);
    float a=agree*(.25f+.75f*sim)*powf(min(50,f[u]),.25f)*powf(r.mass,.12f);
    for(auto b:trans[u]){
     if(b.q<.06f)break;
     auto&z=tgt.s[b.y];
     candidate(b.y).agg[0].add(f[u],b.q,a,r.n,d,sim,1);
     for(auto&e:r.v){
      if(e.weight<.8f)break;
      if(e.from==e.to||!z.ends_with(e.from))continue;
      int y=tgt.find(z.substr(0,z.size()-e.from.size())+e.to);if(!y||!g[y])continue;
      candidate(y).agg[1].add(f[u],b.q,a,r.n,d,sim,e.weight/(r.mass+.5f));
     }
    }
   }
  }
  float high=0,sum=0;
  for(auto&a:v){float q=0;for(auto&z:a.agg)q+=z.sum;sum+=q;high=max(high,q);}
  for(auto&a:v){a.tp=sum;a.mx=high;}
  return v;
 }
 static int lcs(const string&s,const string&t){
  VI dp(t.size()+1);
  for(auto a:s){int v=0;for(int j=0;j<t.size();j++){int diag=v;v=dp[j+1];dp[j+1]=a==t[j]?diag+1:max(v,dp[j]);}}
  return dp.back();
 }
 void features(Row&r,int x,const Candidate&a)const{
  int y=a.y;auto&s=src.s[x];auto&t=tgt.s[y];int k=0;
  auto put=[&](float v){r[k++]=int(clamp(v,0.f,255.f));};
  auto cf=[&](float v){put(19*logf(1+v));};auto pr=[&](float p){put(252*sqrtf(max(0.f,p)));};
  float fx=f[x],fy=g[y],c=a.c;cf(fx);cf(fy);cf(c);pr(a.q);
  pr(c/(fx+.01f));pr(c/(fy+.01f));pr(nullX[x]/(.01f+fx));pr(nullY[y]/(.01f+fy));
  cf(fx/(fy+.001f));cf(fy/(fx+.001f));cf(trans[x].size());
  pr(trans[x].empty()?0:trans[x][0].q);pr(trans[x].empty()?0:trans[x][0].y==y);
  put(s.size());put(t.size());put(128+int(s.size())-int(t.size()));int l=Morph::prefix(s,t);put(l);pr(l/float(max(s.size(),t.size())));
  int u=lcs(s,t);put(u);pr(u/float(max(s.size(),t.size())));pr(u/float(min(s.size(),t.size())));
  int h=0;while(h<min(s.size(),t.size())&&s[s.size()-1-h]==t[t.size()-1-h])h++;put(h);
  pr(s==t);pr(t[0]==s[0]);pr(t.back()==s.back());
  int e=suff(s),z=suff(t);float trig=endings.at(ij(e,z));cf(trig);cf(xc[e]);cf(yc[z]);cf((trig+.1f)*total/(1.f+xc[e])/(1.f+yc[z]));
  for(auto&b:a.agg){
   cf(60*b.sum);cf(60*b.mx);cf(b.ct);pr(b.agree);pr(b.wt);cf(b.count);pr(b.sim);put(b.d);cf(b.rel);cf(b.g*60);
   pr(b.sum/(.001f+a.tp));pr(b.sum/(.001f+a.mx));cf(b.un);
  }
  cf(a.tp*10);cf(a.mx*10);pr((a.agg[0].sum+a.agg[1].sum)/(.001f+a.tp));
 }
};
struct Pred {int x,y;float p;};
struct Model {
 Bag::Forest forest;vector<Pred> pred;
 void fit(){
  Evidence m;m.count(0);m.rules();tick("discovered analogy rules");
  vector<VI> label(src.size());
  for(int t=0;t<train.size();t+=4)for(auto[i,j]:train[t].a)label[train[t].x[i]].push_back(train[t].y[j]);
  vector<Bag::Sample<D>> pool;mt19937 g(111);
  for(int x=WBase;x<src.size();x++)if(!label[x].empty()&&m.f[x]<=400){
   auto v=m.candidates(x);
   for(auto&a:v){
    if(!a.c&&a.agg[0].mx<.002f&&a.agg[1].mx<.002f&&copy_id[x]!=a.y)continue;
    Row r={};m.features(r,x,a);
    for(int k=0;k<min(4,(int)label[x].size());k++){
     int y=label[x][g()%label[x].size()];pool.push_back({r,Bag::Val(a.y==y)});
    }
   }
  }
  Bag::Params p;p.ntrees=42;p.sample=min(240000,(int)pool.size());p.leaf=18;p.mtry=9;p.depth=18;p.read("a");
  array<bool,D>cat={};forest.train(pool,p,cat,2323);
 }
 void infer(){
  fit();Evidence m;m.count(-1);m.rules();VI used(src.size());for(auto&p:query)for(int x:p.x)used[x]++;
  vector<vector<Pred>>d(src.size());
  #pragma omp parallel for schedule(dynamic,64)
  for(int x=WBase;x<src.size();x++)if(used[x]&&m.f[x]<=400){
   auto v=m.candidates(x);Row r={};
   for(auto&a:v){m.features(r,x,a);a.p=forest.score(r.data());
    if(a.p>.003f||a.c||copy_id[x]==a.y)d[x].push_back({x,a.y,a.p});
   }
  }
  for(auto&v:d)pred.insert(pred.end(),v.begin(),v.end());
  fprintf(stderr,"[%.2f] %zu lexical predictions\n",now(),pred.size());
 }
};
}
