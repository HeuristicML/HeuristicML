#include "cloze.h"
#include "joint.h"
namespace {
#include "forest.h"
// Source and target neighborhoods surrounding each word link. For unmatched
// words, project to the gap immediately before the next aligned neighbor.
struct Cues {
 Str fs,es,cf,ce;
 bool rev,group;
 Cues(const Corpus& c,const Str& cf,const Str& ce,int mode):cf(cf),ce(ce),rev(mode&1),group(mode&2){
  auto rank=[](const Str& freq){
   Str a(freq.size()),r(freq.size());iota(a.begin(),a.end(),0);
   sort(a.begin(),a.end(),[&](U x,U y){return freq[x]>freq[y];});
   r[BOS]=BOS;r[EOS]=EOS;
   for(U j=0;j<NC-4;j++)r[a[j]]=j+4;
   return r;
  };
  fs=rank(c.fc);es=rank(c.ec);
 }
 void cues(Rec& r,int offset,const Str& x,int l,int u,const Str& f,const Str& c)const{
  auto at=[&](int i){return i<0?BOS:i>=(int)x.size()?EOS:x[i];};
  for(int j:{l-1,u,l-2,u+1}){
   r.x[offset++]=f[at(j)];r.x[offset++]=c[at(j)];
  }
  r.x[offset++]=c[at(l-3)];r.x[offset++]=c[at(u+2)];
 }
 template<class Fn>
 void visit(const Str& x,const Str& y,const Alignment& a,Fn add)const{
  auto emit=[&](int i,int j,int b,int d){
   U p=b==i?0:x[i],q=d==j?0:y[j];
   U s=rev?q:p,t=rev?p:q;
   if(group){s=rev?ce[q]:cf[p];t=rev?cf[p]:ce[q];}
   Rec r;r.label=t;
   cues(r,0,x,i,b,fs,cf);
   cues(r,10,y,j,d,es,ce);
   r.x[20]=group?(rev?es[q]:fs[p]):min(i,16);
   r.x[21]=min(int(x.size())-b,16);
   add(s,r);
  };
  int m=x.size(),n=y.size();
  vector<int> f(m,-1),e(n,-1);
  for(auto [i,j]:a)if(i>=0&&j>=0){
   f[i]=j;e[j]=i;
   emit(i,j,i+1,j+1);
  }
  for(int i=m-1,j=n;i>=0;i--){if(f[i]>=0)j=f[i];else emit(i,j,i+1,j);}
  for(int j=n-1,i=m;j>=0;j--){if(e[j]>=0)i=e[j];else emit(i,j,i,j+1);}
 }
};
inline L rkey(U w,const Rec& r){
 L h=pairKey(w,r.label);
 for(int i=0;i<F;i+=2)h=extend(h,(r.x[i]<<16)|r.x[i+1]);
 return h;
}
}
void cloze(const Corpus& c,const Bitext& align,vector<List>& ls,const Str& cf,const Str& ce,int mode,int feature){
 int V=c.str.size(),T=28;
 Cues cues(c,cf,ce,mode);
 vector<vector<Rec>> tr(V),queries(V);vector<Str> ref(V);
 for(U i=0;i<c.src.size();i++)cues.visit(c.src[i],c.tgt[i],align[i],[&](U w,Rec r){tr[w].push_back(r);});
 // Deduplicate repeated queries in the same n-best list before training
 // each forest. A query includes the label, for looking up the probability;
 // the trees predict the distribution using the context only.
 U count=0;vector<vector<Str>> hits(ls.size());
 Events ev;
 for(U l=0;l<ls.size();l++){
  Flat<U> keys(600);hits[l].resize(ls[l].size());
  U j=0;
  for(auto& h:ls[l]){
   ev.read(h);
   auto& v=hits[l][j++];v.reserve(c.test[l].size()+5);
   cues.visit(c.test[l],h.out,ev.links,[&](U w,Rec r){
    if(tr[w].size()<100)return;
    U& a=keys[rkey(w,r)];
    if(!a){a=++count;ref[w].push_back(a);queries[w].push_back(r);}
    v.push_back(a);
   });
  }
 }
 vector<U> tasks;
 for(int i=0;i<V;i++)if(ref[i].size())tasks.push_back(i);
 sort(tasks.begin(),tasks.end(),[&](U x,U y){return tr[x].size()>tr[y].size();});
 msg()<<"bilingual cloze "<<mode<<" tasks "<<tasks.size()<<" queries "<<count<<"\n";
 vector<pair<float,bool>> value(count+1);
 #pragma omp parallel for schedule(dynamic,1)
 for(U j=0;j<tasks.size();j++){
  U w=tasks[j];auto& rows=tr[w];auto& test=queries[w];
  map<U,int> d;for(auto& r:rows)d[r.label]++;
  vector<pair<int,U>> cnt;for(auto [y,n]:d)cnt.emplace_back(n,y);
  sort(cnt.rbegin(),cnt.rend());
  if(cnt.size()<=1||cnt[0].first+6>=(int)rows.size())continue;
  Flat<U> id(K);
  for(int k=1;k<=min(K-1,(int)cnt.size());k++){
   auto [n,y]=cnt[k-1];
   if(n<3)break;
   id[y+1]=k;
  }
  Prob p={};
  for(auto& r:rows){r.label=id.get(r.label+1);p[r.label]++;}
  for(auto& v:p)v/=rows.size();
  Learner learner;learner.rng.seed(U(mix(w+185)));learner.minleaf=10;
  vector<Prob> out;learner.run(rows,test,out,p,T);
  for(U i=0;i<out.size();i++){
   U y=test[i].label,k=id.get(y+1);
   if(p[k])value[ref[w][i]]={logf(.94f*out[i][k]/p[k]+.06f),!w||!y};
  }
 }
 for(U l=0;l<ls.size();l++)for(U i=0;i<ls[l].size();i++){
  float z[2]={};
  for(auto id:hits[l][i]){auto [s,kind]=value[id];z[kind]+=s;}
  auto& f=ls[l][i].features;f[feature]=z[0];f[feature+1]=z[1];
 }
 msg()<<"bilingual cloze done\n";
}
