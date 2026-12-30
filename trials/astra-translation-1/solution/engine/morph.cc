#include "morph.h"
namespace {
// UTF-8 prefix length, in bytes
inline int prefix(const string& x,const string& y){
 int n=min(x.size(),y.size()),i=0;
 while(i<n&&x[i]==y[i])i++;
 while(i>0&&i<int(x.size())&&(x[i]&192)==128)--i;
 return i;
}
inline float ortho(const string& x,const string& y){
 if(x==y)return 1;
 int n=prefix(x,y);float m=max(x.size(),y.size());
 if(n<3||n<m*.50)return 0;
 return min(1.,2.6*(n/m-.45));
}
U lookup(const Corpus& c,const string& w){
 auto it=c.idx.find(w);return it==c.idx.end()?0:it->second;
}
// Distribution of aligned words and similarity between distributions
struct Evidence {
 const Corpus& c;
 vector<vector<pair<U,float>>> lex;
 vector<Str> sentences;
 Flat<U> cnt;
 Evidence(const Corpus& c,const Bitext& a):c(c),lex(c.str.size()),sentences(c.str.size()){
  cnt.init(1<<19);
  for(U l=0;l<a.size();l++){
   for(auto [i,j]:a[l])if(i>=0&&j>=0)cnt[pairKey(c.src[l][i],c.tgt[l][j])]++;
   for(U w:c.src[l])sentences[w].push_back(l);
  }
  for(auto& h:cnt.a)if(h.k){
   U w=h.k>>32,e=h.k;
   if(c.ec[e]>15000)continue;
   lex[w].push_back({e,min(1.f,float(h.v)/c.fc[w])});
  }
  for(auto& v:lex)if(v.size()>10){
   nth_element(v.begin(),v.begin()+10,v.end(),[](auto a,auto b){return a.second>b.second;});v.resize(10);
  }
 }
 float similar(U v,U w)const{
  double z=0;
  for(auto [e,p]:lex[v])for(auto [f,q]:lex[w])z+=p*q*ortho(c.str[e],c.str[f]);
  return min(1.,z*2);
 }
 float support(U w,U part)const{
  double z=0;
  for(U l:sentences[w]){
   double best=0;
   for(auto [e,p]:lex[part])for(U f:c.tgt[l])if(c.ec[f]<5000)
    best=max(best,sqrt(double(p))*ortho(c.str[e],c.str[f]));
   z+=best;
  }
  return z/max(1u,c.fc[w]);
 }
};
// Estimate productive suffix correspondences using aligned translations
struct Patterns {
 const Evidence& e;
 struct Stats {float match=0,n=0;};
 using Key=pair<string,string>;
 map<Key,Stats> source,target;
 unordered_map<string,Str> stems;
 const Corpus& c;
 Patterns(const Evidence& ev):e(ev),c(e.c){
  for(U w=4;w<c.str.size();w++)if(c.fc[w]||c.ec[w]){
   auto& x=c.str[w];
   for(int n=max(3,int(x.size())-4);n<=int(x.size());n++)stems[x.substr(0,n)].push_back(w);
  }
  for(U w=4;w<c.str.size();w++)if(c.fc[w]){
   pairs(w,[&](U v,Key k,int n){
    if(c.fc[v]&&w!=v){
     auto& a=source[k];a.n++;a.match+=e.similar(w,v);
    }
    if(c.ec[v]){
     auto& a=target[k];a.n++;a.match+=min(1.,2.*e.cnt.get(pairKey(w,v))/c.fc[w]);
    }
   });
  }
  msg()<<"suffix patterns "<<source.size()<<" source, "<<target.size()<<" target\n";
 }
 template<class Fn>
 void pairs(U w,Fn fn)const{
  auto& x=c.str[w];
  for(int n=max(3,int(x.size())-4);n<=int(x.size());n++){
   auto it=stems.find(x.substr(0,n));if(it==stems.end())continue;
   for(U v:it->second){
    auto& y=c.str[v];if(prefix(x,y)!=n||n<int(y.size())-4)continue;
    fn(v,{x.substr(n),y.substr(n)},n);
   }
  }
 }
 // scores in [0,1]
 void candidates(U w,vector<pair<U,float>>& fam,U& copy,float& cp)const{
  if(!c.fc[w]&&c.ec[w])copy=w,cp=1;
  pairs(w,[&](U v,const Key& k,int n){
   if(v==w)return;
   int d=max(k.first.size(),k.second.size());
   double length=min(1.,.66+.08*(n-3));
   double dist=exp(-.45*max(0,d*2-n)-.12*(int(k.first.size()+k.second.size())-2));
   auto score=[&](const auto& p){
    auto it=p.find(k);
    double a=.008;
    if(it!=p.end())a+=(it->second.match+.02)/(it->second.n+5);
    return length*dist*min(1.,a*2+min(.18,max(0.,(n-5)*.045)));
   };
   if(c.fc[v])fam.emplace_back(v,score(source));
   if(c.ec[v]&&!c.fc[w]){
    float z=score(target)*(c.ec[v]>1000?.55:1.);
    if(z>cp)cp=z,copy=v;
   }
  });
  sort(fam.begin(),fam.end(),[&](auto a,auto b){
   auto order=[&](auto f){return f.second*min(1.3,log(1.+c.fc[f.first])*.17+.58);};
   return order(a)>order(b);
  });
  if(fam.size()>8)fam.resize(8);
 }
};
struct Splitter {
 const Corpus& c;const Evidence& evidence;
 unordered_map<string,float> connect;
 Splitter(const Corpus& c,const Evidence& evidence):c(c),evidence(evidence){
  double z=0;
  for(U w=4;w<c.str.size();w++)if(c.fc[w]){
   auto& x=c.str[w];
   for(int j=3;j<=int(x.size())-3;j++){
    if(!c.fc[lookup(c,x.substr(0,j))])continue;
    for(int m=0;m<=2&&j+m<=int(x.size())-3;m++){
     if(c.fc[lookup(c,x.substr(j+m))])++connect[x.substr(j,m)],++z;
    }
   }
  }
  for(auto& [h,p]:connect)p=log(max(.001,p/z));
 }
 struct Split {float score=BAD;Str parts;};
 Split search(U w,bool check){
  auto& x=c.str[w];int n=x.size();Split best;
  // enumerate 2/3-part compositions
  auto value=[&](U v){
   if(!v||!c.fc[v])return BAD;
   int len=c.str[v].size();
   float score=log(min(300u,c.fc[v])+1.)-2*max(4-len,0);
   if(c.fc[v]>700)score-=1.3*log(c.fc[v]/700.);
   if(len>6)score+=min(1.,(len-6)*.22);
   return score;
  };
  auto link=[&](string s){auto it=connect.find(s);return it==connect.end()?-5.f:it->second;};
  auto factor=[&](U v){if(!check)return 0.f;return evidence.support(w,v);};
  for(int j=3;j<=n-3;j++){
   U l=lookup(c,x.substr(0,j)); if(!c.fc[l])continue;
   float ls=value(l),ev=factor(l);
   for(int m=0;m<=2&&j+m<=n-3;m++){
    int pos=j+m;float gap=link(x.substr(j,m));
    U r=lookup(c,x.substr(pos));
    if(c.fc[r]){
     float z=(ls+value(r))*.5f+gap*.50f+5*(ev+factor(r));
     if(z>best.score)best={z,{l,r}};
    }
    if(n<12||gap<-5)continue;
    for(int k=pos+3;k<=n-3;k++){
     U mid=lookup(c,x.substr(pos,k-pos));if(!c.fc[mid])continue;
     for(int h=0;h<=1&&k+h<=n-3;h++){
      U v=lookup(c,x.substr(k+h));if(!c.fc[v])continue;
      float z=(ls+value(mid)+value(v))/3+(gap+link(x.substr(k,h)))*.5f-1+3*(ev+factor(mid)+factor(v));
      if(z>best.score)best={z,{l,mid,v}};
     }
    }
   }
  }
  return best;
 }
};
}
void Morph::learn(const Corpus& c,const Bitext& a){
 Evidence e(c,a);Patterns p(e);Splitter split(c,e);
 int V=c.str.size();form.resize(V);target.resize(V);family.resize(V);
 float th=1.25f,sth=.26f;
 int maxn=10;
 vector<bool> test(V);for(auto& s:c.test)for(U w:s)test[w]=true;
 int types=0,tokens=0,cp=0,spl=0,rep=0,oov=0;
 for(U w=4;w<(U)V;w++){
  if(!c.fc[w]&&!test[w])continue;
  U cpword=0;float cog=0;
  if(c.fc[w]<100)p.candidates(w,family[w],cpword,cog);
  if(int(c.fc[w])>maxn)continue;
  if(c.fc[w]==0)oov++;
  if(c.fc[w]&&e.cnt.get(pairKey(w,w))*3>=c.fc[w])continue;
  auto& fam=family[w];float st=fam.empty()?0:fam[0].second;
  float keep=0;
  if(!c.fc[w]){
   if(st>sth)keep=1.5+3*st;
   if(cog>.3)keep=max(keep,2+4*cog);
  }
  auto s=split.search(w,c.fc[w]>0);
  float needed=c.fc[w]?(5.8+.7*log(c.fc[w])):th;
  if(s.score>max(needed,keep)){
   form[w]=s.parts;
   if(c.fc[w])types++,tokens+=c.fc[w];else spl++;
   continue;
  }
  if(c.fc[w])continue;
  if(cog>max(.26f,.88f*st)){
   target[w]=cpword;cp++;
  }else if(st>sth){form[w]={fam[0].first};rep++;}
 }
 msg()<<"decompose "<<types<<"/"<<tokens<<" tokens; query OOV "<<oov<<" types: split "<<spl<<", cognate "<<cp<<", related "<<rep<<"\n";
}
void Morph::apply(Corpus& c){
 auto run=[&](Text& t){for(auto& s:t){Str u;for(U w:s){auto& x=form[w];if(x.empty())u.push_back(w);else u.insert(u.end(),x.begin(),x.end());}s.swap(u);}};
 run(c.test);
 run(c.src);
 c.counts();
}

namespace {
// Recovery for rare long words and embedded known stems
struct Similar {
 const Corpus& c;
 unordered_map<string,Str> prefix;
 unordered_map<L,Str> tri;
 Similar(const Corpus& c):c(c){
  for(U w=4;w<c.str.size();w++)if(c.fc[w]||c.ec[w]){
   auto& s=c.str[w];int n=s.size();
   if(c.fc[w])for(int i=max(4,n-2);i<n;i++)prefix[s.substr(0,i)].push_back(w);
   for(int i=0;i+3<=n;i++)tri[hash<string_view>()(string_view(s).substr(i,3))].push_back(w);
  }
 }
 struct Hit{U w;float val;};
 Hit part(const string& s)const{
  U w=lookup(c,s);float best=-1e3;U v=0;
  auto eval=[&](U word,float penalty){
   if(c.fc[word]){
    int n=c.str[word].size();
    float z=min(2.,.55*log(c.fc[word]+1.))+.65*min(9,n)-penalty;
    if(c.fc[word]>700)z-=log(c.fc[word]/700.)*1.5;
    if(n<4)z-=1.7;
    if(z>best)best=z,v=word;
   }
  };
  eval(w,0);
  for(int k=0;k<=2&&k+4<=int(s.size());k++){
   auto x=s.substr(0,s.size()-k);
   if(k)eval(lookup(c,x),1.5+.58*k);
   auto it=prefix.find(x);
   if(it!=prefix.end())for(U a:it->second)eval(a,1.45+.52*(k+c.str[a].size()-x.size()));
  }
  return {v,best};
 }
 int distance(const string& x,const string& y)const{
  int m=x.size(),n=y.size();
  vector<int> f(n+1);iota(f.begin(),f.end(),0);
  for(int i=0;i<m;i++){
   int z=f[0]++;
   for(int j=0;j<n;j++){
    int v=min({z+(x[i]!=y[j]),f[j]+1,f[j+1]+1});z=f[j+1];f[j+1]=v;
   }
  }
  return f[n];
 }
 Hit neighbor(U w,bool cross)const{
  auto& s=c.str[w];int n=s.size();
  Hit best{0,0};if(n<6)return best;
  unordered_map<U,int> candidates;
  for(int i=0;i+3<=n;i++){
   auto it=tri.find(hash<string_view>()(string_view(s).substr(i,3)));if(it==tri.end())continue;
   for(U v:it->second)if((cross?c.ec[v]:c.fc[v])&&abs(n-int(c.str[v].size()))<=3)candidates[v]++;
  }
  for(auto [v,m]:candidates)if(m>=max(2,(n-2)/3)){
   int count=cross?c.ec[v]:c.fc[v],d=distance(s,c.str[v]);
   if(d>3||4*d>n+1)continue;
   float z=1.f-2.5f*d/n+.018f*min(4.f,logf(count+.5));
   if(z>best.val)best={v,z};
  }
  return best;
 }
};
}
void Morph::complete(const Corpus& c){
 Similar sim(c);
 int nests=0,cut=0,partial=0,changed=0,copies=0;
 vector<bool> seen(c.str.size());
 for(auto& line:c.test)for(U w:line){
  if(c.fc[w]||seen[w])continue;
  seen[w]=true;
  auto& s=c.str[w];int n=s.size();
  if(c.ec[w]&&!target[w]&&n<8){target[w]=w;form[w].clear();copies++;}
  if(target[w])continue;
  if(form[w].size()==1&&form[form[w][0]].size()>=2){form[w]=form[form[w][0]];nests++;continue;}
  if(form[w].size()>=2)continue;
  float strength=family[w].empty()?0.f:family[w][0].second;
  {
   if(form[w].size()&&((n<=4&&strength<.85)||(n<=6&&strength<.58))){form[w].clear();copies++;}
   if(!form[w].empty()&&strength>.62)continue;
   float best=6.55+max(0.f,strength-.2f)*5;
   Str parts;
   if(n>=8)for(int i=3;i<=n-3;i++){
    auto left=sim.part(s.substr(0,i));
    for(int gap=0;gap<=2&&i+gap<=n-3;gap++){
     auto right=sim.part(s.substr(i+gap));
     bool join=gap==1&&!isalnum((unsigned char)s[i])&&(s[i]&128)==0;
     float z=left.val+right.val-gap*.85f+(join?3.7:0);
     if(z>best){parts={left.w,right.w};best=z;}
    }
   }
   if(!parts.empty()){
    Str out;for(U a:parts){if(form[a].empty())out.push_back(a);else out.insert(out.end(),form[a].begin(),form[a].end());}
    form[w]=out;cut++;continue;
   }
  }
  {
   auto near=sim.neighbor(w,false),cog=sim.neighbor(w,true);
   float old=form[w].empty()?0.f:strength;
   if(cog.val>max({near.val,.51f,old*1.3f})){
    target[w]=cog.w;form[w].clear();changed++;continue;
   }
   if(near.val>max(.45f,.13f+old)){
    if(form[near.w].empty())form[w]={near.w};else form[w]=form[near.w];
    changed++;continue;
   }
  }
  if(form[w].empty()&&n>=10){
   U best=0;float z=5.35;
   for(int j=5;j<=n-3;j++)for(int i:{0,n-j}){
    U u=lookup(c,s.substr(i,j));if(!c.fc[u])continue;
    float v=.65*j+.46*min(5.,log(1.+c.fc[u]));
    if(v>z&&c.fc[u]<3000)best=u,z=v;
   }
   if(best){form[w]=form[best].empty()?Str{best}:form[best];partial++;}
  }
 }
 msg()<<"oov nested "<<nests<<" additional cuts "<<cut<<" partial "<<partial<<" nearest "<<changed<<" copied "<<copies<<"\n";
}
