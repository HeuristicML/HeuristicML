#pragma once
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
using u64=uint64_t;
using u32=uint32_t;
using VI=vector<int>;
using VF=vector<float>;
using Link=pair<int,int>;

// Helpers used throughout. All word, phrase and model indices start at run time.
static double t0=omp_get_wtime();
double now(){return omp_get_wtime()-t0;}
void tick(const char*s){fprintf(stderr,"[%7.2f] %s\n",now(),s);}
struct Args {
 map<string,string> m;
 void parse(int argc,char** argv) {for(int i=1;i<argc;i++){
  string a=argv[i]; int j=a.find('='); m[a.substr(0,j)]=j>=0?a.substr(j+1):"1";
 }}
 string S(string k,string d="")const{return m.count(k)?m.at(k):d;}
 int I(string k,int d=0){return stoi(S(k,to_string(d)));}
 float F(string k,float d){return m.count(k)?stof(m.at(k)):d;}
};
Args cfg;
inline u64 mix(u64 x){x^=x>>32; x*=0xd6e8feb86659fd93ULL; x^=x>>32; x*=0xd6e8feb86659fd93ULL; x^=x>>32; return x;}
inline u64 ij(int a,int b){return (u64(u32(a))<<32)+u32(b);}
const u64 hp=11995408973635179863ULL;
inline u64 step(u64 h,u64 x){return h*hp+x;}
inline u64 hseq(const int*s,int n){u64 h=0;for(int i=0;i<n;i++)h=step(h,s[i]);return h;}
inline u64 hseq(const VI&s){return hseq(s.data(),s.size());}

// Simple resizable table with linear probing. Use nonzero keys.
template<class T> struct Dict {
 struct Item {u64 k;T v;};
 vector<Item> tab; u64 n=0, mask=0;
 void clear(){vector<Item>().swap(tab); n=mask=0;}
 void alloc(size_t need){
  size_t m=16;while(m*0.70<need)m*=2;
  if(m<=tab.size())return;
  vector<Item> tmp;tmp.swap(tab);tab.resize(m);mask=m-1;
  for(auto &p:tmp)if(p.k){u64 j=mix(p.k)&mask;while(tab[j].k)j=(j+1)&mask;tab[j]=move(p);}
 }
 const T*get(u64 k)const{
  if(!mask)return nullptr;
  u64 j=mix(k)&mask;
  while(tab[j].k!=k){if(!tab[j].k)return nullptr;j=(j+1)&mask;}
  return &tab[j].v;
 }
 T*get(u64 k){return const_cast<T*>(static_cast<const Dict*>(this)->get(k));}
 T at(u64 k,T d={})const{auto p=get(k);return p?*p:d;}
 T&operator[](u64 k){
  if(n*10>=mask*7)alloc(n+1);
  u64 j=mix(k)&mask;
  while(tab[j].k&&tab[j].k!=k)j=(j+1)&mask;
  if(!tab[j].k){tab[j].k=k;n++;}
  return tab[j].v;
 }
};

const int Null=0, Bos=1, Eos=2, Unk=3, WBase=4;
struct Vocab {
 unordered_map<string,int> idmap;
 vector<string>s; VI f;
 Vocab(){s.resize(WBase);f.resize(WBase);}
 int size()const{return s.size();}
 int id(const string&w){auto it=idmap.find(w); if(it!=idmap.end())return it->second;
  int i=s.size();idmap[w]=i;s.push_back(w);f.push_back(0);return i;}
 int find(const string&w)const{auto it=idmap.find(w);return it!=idmap.end()?it->second:0;}
 void count(const VI&a){for(int w:a)++f[w];}
 VI parse(const string&line){istringstream in(line);string t; VI v;while(in>>t)v.push_back(id(t));return v;}
};
Vocab src,tgt;
struct Pair {VI x,y; vector<Link>a;};
vector<Pair> train, query;
int ntune=0,nval=0;
VI copy_id;
void load_data(){
 string train_dir="/data/train",dev_dir="/data/dev";
 auto read=[&](string dir,bool labels){vector<Pair>vec;
  ifstream a(dir+"/source.de"); ifstream b;
  if(!a)throw runtime_error("source.de");
  if(labels)b.open(dir+"/reference.en");
  string x,y;
  while(getline(a,x)){
   Pair p;p.x=src.parse(x);if(labels){if(!getline(b,y))throw runtime_error("reference.en");p.y=tgt.parse(y);}
   vec.push_back(move(p));
  }return vec;
 };
 train=read(train_dir,true);
 ntune=cfg.I("tune");nval=cfg.I("val");
 if(ntune+nval>0){
  vector<Pair>d=read(dev_dir,true);
  if(cfg.I("shuffle",1)){mt19937 gen(51379);shuffle(d.begin(),d.end(),gen);}
  int start=cfg.I("offset");
  for(int i=0;i<(int)d.size();i++){
   if(i>=start&&i<start+ntune+nval)query.push_back(move(d[i]));

  }
  if((int)query.size()!=ntune+nval)throw runtime_error("dev size");
 }
 if(cfg.I("test")){
  string dir=getenv("TEST_DIR")?getenv("TEST_DIR"):"/data/test";
  auto v=read(dir,false); query.insert(query.end(),make_move_iterator(v.begin()),make_move_iterator(v.end()));
 }
 for(auto&p:train){src.count(p.x);tgt.count(p.y);}
 copy_id.resize(src.size()); for(int i=WBase;i<src.size();i++)copy_id[i]=tgt.id(src.s[i]);
 fprintf(stderr,"training %zu, queries %zu (tune %d eval %d) src %d tgt %d\n",train.size(),query.size(),ntune,nval,src.size(),tgt.size());
}
