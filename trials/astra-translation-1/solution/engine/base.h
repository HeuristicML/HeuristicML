#pragma once
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
using U = uint32_t;
using L = uint64_t;
using Str = vector<U>;
using Text = vector<Str>;
constexpr U NIL=0, BOS=1, EOS=2, UNK=3;
constexpr int MAXPH=7;
constexpr float BAD=-1e10;
inline double start_time = omp_get_wtime();
inline double seconds(){ return omp_get_wtime()-start_time; }
inline ostream& msg(){return cerr<<'['<<fixed<<setprecision(2)<<seconds()<<"] ";}
inline L pairKey(U a,U b){return (L(a)<<32)|b;}
// finalizer from splitmix64
inline L mix(L x){x=(x^(x>>30))*0xbf58476d1ce4e5b9ULL; x=(x^(x>>27))*0x94d049bb133111ebULL; return x^(x>>31);}
struct Hash{size_t operator()(L x) const{return mix(x);}};
inline L extend(L x,U w){return x*0xfb21bca7a0454a13ULL+w+0x8d71;}
inline L hashstr(const U* w,int n){L h=0;for(int i=0;i<n;i++)h=extend(h,w[i]);return h;}
inline L hashstr(const Str& s){return hashstr(s.data(),s.size());}
// small open-addressed table; zero reserved as key
inline size_t p2ceil(size_t n){size_t sz=8;while(sz<n)sz*=2;return sz;}
template<class T> struct Flat {
 struct Slot {L k=0; T v={};};
 vector<Slot> a;
 L mask=0,sz=0;
 Flat(size_t n=0){init(n);}
 void init(size_t n){sz=0;mask=p2ceil(n*3/2)-1;a.assign(mask+1,Slot());}
 void release(){vector<Slot>().swap(a);mask=sz=0;}
 void grow(){auto old=move(a);init(mask+1);for(auto& s:old)if(s.k)(*this)[s.k]=move(s.v);}
 const T* find(L k) const {
  L i=mix(k)&mask;
  while(a[i].k){if(a[i].k==k)return &a[i].v;i=(i+1)&mask;}
  return nullptr;
 }
 T get(L k,T d=T())const{auto p=find(k);return p?*p:d;}
 T& operator[](L k){
  if(sz*4>=mask*3) grow();
  L i=mix(k)&mask;
  while(a[i].k && a[i].k!=k)i=(i+1)&mask;
  if(!a[i].k){a[i].k=k;++sz;}
  return a[i].v;
 }
};
// Shared vocabulary, particularly useful for tokens common to both sides.
struct Corpus {
 unordered_map<string,U> idx;
 vector<string> str;
 Text src,tgt,test;
 vector<U> fc,ec;
 Corpus():str(4){}
 U id(const string& s){auto [it,neww]=idx.emplace(s,str.size());if(neww)str.push_back(s);return it->second;}
 void read(Text& dest,string path){
  ifstream in(path);if(!in)throw runtime_error("file missing "+path);
  for(string line;getline(in,line);){
   istringstream is(line); Str s;
   for(string w;is>>w;) s.push_back(id(w));
   dest.push_back(move(s));
  }
 }
 void counts(){
  fc.assign(str.size(),0);ec=fc;
  for(auto& s:src)for(U w:s)fc[w]++;
  for(auto& s:tgt)for(U w:s)ec[w]++;
 }
 void load(string testdir,bool adddev){
  read(src,"/data/train/source.de");read(tgt,"/data/train/reference.en");
  if(adddev){read(src,"/data/dev/source.de");read(tgt,"/data/dev/reference.en");}
  read(test,testdir+"/source.de");
  counts();
  msg()<<"parallel: "<<src.size()<<", query: "<<test.size()<<", vocab "<<str.size()<<"\n";
 }
};
struct Post {float f,e;}; // f: for each source position, e: for each target position
using Posts = vector<vector<Post>>;
Posts hmm(const Corpus& c);
struct Link {int i,j;}; // set i or j to -1 for NULL
using Alignment=vector<Link>;
using Bitext=vector<Alignment>;
Bitext symmetrize(const Corpus& c,const Posts& p);
