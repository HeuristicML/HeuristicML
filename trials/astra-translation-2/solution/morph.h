#pragma once
#include "common.h"

// Discover word-family and segmentation cues using the initial bitext alignment.
// The forms, suffix correspondences, and connecting strings are all corpus based.
struct Morph {
 struct Rel {float sum=0,n=0;};
 struct Assoc {int w;float p;};
 const int ns;
 vector<vector<Assoc>> trans;
 unordered_map<string,VI> byprefix;
 unordered_map<string,Rel> suff,bridges;
 VF cf;
 Morph():ns(src.size()),trans(ns),cf(ns){}
 static int prefix(const string&s,const string&t){int j=0;while(j<s.size()&&j<t.size()&&s[j]==t[j])j++;return j;}
 // Work with UTF-8 spellings, never splitting inside a code point
 static bool mid(const string&s,int i){return i<s.size()&&((s[i]&0xc0)==0x80);}
 void observe(){
  vector<VI> tg(ns);
  for(auto&p:train)for(auto[i,j]:p.a)tg[p.x[i]].push_back(p.y[j]);
  for(int x=WBase;x<ns;x++)if(src.f[x]){
   auto&v=tg[x];sort(v.begin(),v.end());vector<pair<float,int>> scores;
   for(int j=0,e;j<(int)v.size();j=e){
    int y=v[j];e=j+1;while(e<(int)v.size()&&v[e]==y)e++;
    float d=min(1.,sqrt(60./tgt.f[y]));
    float a=(e-j)*(.09f+.91f*d);scores.emplace_back(a,y);
   }
   sort(scores.rbegin(),scores.rend());
   if(scores.size()>8)scores.resize(8);
   float z=.05f;for(auto[h,y]:scores)z+=h;
   for(auto[h,y]:scores)trans[x].push_back({y,h/z});
   auto&s=src.s[x];int n=s.size();
   for(int j=max(3,n-5);j<=n;j++)if(!mid(s,j))byprefix[s.substr(0,j)].push_back(x);
   cf[x]=min(1.f,z/(src.f[x]+.04f));
  }
 }
 template<typename F>void neighbors(const string&s,F visit){
  int n=s.size();
  for(int j=n;j>=max(3,n-5);j--)if(!mid(s,j)){
   auto u=byprefix.find(s.substr(0,j));if(u==byprefix.end())continue;
   for(int y:u->second){const string&t=src.s[y];int m=t.size();if((j<n&&j<m&&s[j]==t[j])||(j==n&&j==m))continue;
    if(n+m-2*j>8)continue;
    string k=s.substr(j);k+='\0';k+=t.substr(j);
    visit(y,j,n+m-2*j,k);
   }
  }
 }
 static bool like(int y,int z){
  if(y==z)return true;
  const string&s=tgt.s[y],&t=tgt.s[z];int l=prefix(s,t);
  return l>=3&&l>=.60f*max(s.size(),t.size());
 }
 float overlap(int x,int u){float z=0;for(auto a:trans[x])for(auto b:trans[u])if(like(a.w,b.w))z+=a.p*b.p;return min(z,1.f);}
 struct Variant {int y=0;float score=0;};
 Variant variant(const string&s){
  Variant best;
  neighbors(s,[&](int y,int l,int d,const string&k){if(!trans[y].size())return;
   auto it=suff.find(k);Rel r=it==suff.end()?Rel{}:it->second;
   float rel=(r.sum+.5f/(d+1))/(r.n+3);
   float fit=min(1.f,(l-2)*.3f)*min(1.f,(l+1.f)/(d+2));
   float score=fit*(rel+.04f)*powf(1+r.sum,.20f)*powf(d+.2f,-.38f)*
    powf(min(250,src.f[y])+1,.14f)*(.35f+.65f*cf[y]);
   if(score>best.score)best={y,score};
  });
  return best;
 }
 template<typename F>void parts(const string&s,F visit,bool fuzzy=false){
  int n=s.size();
  for(int l=3;l<=n-3;l++)if(!mid(s,l)){
   int u=src.find(s.substr(0,l));if(u<=0||!src.f[u])continue;
   for(int r=l;r<=min(l+3,n-3);r++)if(!mid(s,r)){
    string end=s.substr(r);int v=src.find(end);float conf=1;
    if(v<=0||!src.f[v]){
     if(!fuzzy)continue;
     auto z=variant(end);if(z.score<.5f)continue;
     conf=min(.32f,.08f*z.score);v=z.y;
    }
    visit(u,v,s.substr(l,r-l),conf);
   }
  }
 }
 void fit(){
  observe();
  for(int x=WBase;x<ns;x++)if(src.f[x]){
   neighbors(src.s[x],[&](int y,int,int,const string&k){
    auto&r=suff[k];r.n++;r.sum+=overlap(x,y);
   });
   parts(src.s[x],[&](int u,int v,const string&b,float){auto&r=bridges[b];r.n++;
    r.sum+=max(overlap(u,x),overlap(v,x));
   });
  }
  fprintf(stderr,"[%.2f] families %zu bridges %zu\n",now(),suff.size(),bridges.size());
 }
 struct Split {int u=0,v=0;float score=0;};
 Split split(int x,bool fuzzy=false){
  const string&s=src.s[x];int n=s.size();Split best;
  if(n<7)return best;
  parts(s,[&](int u,int v,const string&b,float conf){
   auto it=bridges.find(b);Rel r=it==bridges.end()?Rel{}:it->second;
   int a=src.s[u].size(),d=src.s[v].size();
   float join=b.empty()?1.f:(.10f*min(1.f,(1+r.sum)/120.f)+.011f)*
    (.25f+min(1.f,(1+r.sum)/(3+r.n)*4));
   // Lexical coherence and the productivity of the parts disfavor
   // accidental splits involving short, frequent function words.
   auto part=[&](int w,int a){return powf(min(src.f[w],5000),.26f)*(.08f+cf[w])*min(1.f,.36f*(a-2));};
   float score=part(u,a)*part(v,d)*sqrtf(join)*conf*min(1.f,.21f*(n-6));
   if(score>best.score)best={u,v,score};
  },fuzzy);
  return best;
 }
 // Propose weak lexical prior links from inflectional siblings.
 void propose(Dict<float>&links){
  for(int x=WBase;x<ns;x++)if(src.f[x]>0&&src.f[x]<300){
   auto v=variant(src.s[x]);int u=v.y;if(v.score<.3f)continue;
   float wt=min(1.f,v.score*.7f);
   for(auto a:trans[u])if(a.p>.05)
    links[ij(x,a.w)]=wt*a.p;
  }
 }
 void apply(Dict<float>*links=nullptr){
  vector<VI> mapping(ns);int splits=0,related=0;
  fit();if(links)propose(*links);
 float thr=cfg.F("split",1),vth=cfg.F("var",.35f),sth=cfg.F("sth",.16f);
  for(int x=WBase;x<ns;x++){
   auto&res=mapping[x];int f=src.f[x];int y=copy_id[x];
   if(f>50||(!f&&tgt.f[y]))continue;
   if(f){
    bool cog=false;for(auto a:trans[x])if(like(y,a.w)&&a.p>.4f)cog=true;
    if(cog)continue;
    auto sp=split(x);
    if(!sp.u)continue;
    float agree=overlap(x,sp.u)+overlap(x,sp.v);
    if(sp.score*(.5f+agree*2.4f)>thr*(f+.5f)){
     res={sp.u,sp.v};splits+=f;
    }
   }else{
    auto sp=split(x,true);auto z=variant(src.s[x]);
    if(z.score>=vth&&z.score>sp.score*.84f){res={z.y};related++;}
    else if(sp.score>=sth)res={sp.u,sp.v};
   }
  }
  auto replace=[&](VI&v){VI w;for(int x:v){if(mapping[x].empty())w.push_back(x);else for(int u:mapping[x])w.push_back(u);}v.swap(w);};
  fill(src.f.begin(),src.f.end(),0);
  for(auto&p:train){p.a.clear();replace(p.x);src.count(p.x);}
  int unknown=0,total=0;for(auto&p:query){replace(p.x);for(int x:p.x){total++;unknown+=!src.f[x];}}
  fprintf(stderr,"[%.2f] split %d training tokens; backed off %d new types; %d/%d unseen\n",now(),splits,related,unknown,total);
 }
};
