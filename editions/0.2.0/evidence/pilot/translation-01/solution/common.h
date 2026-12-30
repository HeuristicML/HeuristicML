#pragma once
#include<bits/stdc++.h>
#include<omp.h>
using namespace std;
using U=uint64_t;
using V=vector<int>;
using F=vector<float>;
inline U mix(U x) { x ^= x>>32; x*=0xd6e8feb86659fd93ull; x ^= x>>32; x*=0xd6e8feb86659fd93ull; x ^= x>>32; return x; }
struct Hasher{size_t operator()(U x)const{return mix(x);}};
inline U pairid(int a,int b){return (U(a)<<32)+unsigned(b);}
inline U append(U h,int w){return h*11995408973635179863ull+(unsigned)w;}
static const double ts=omp_get_wtime();
double tmnow(){return omp_get_wtime()-ts;}
void tick(string msg=""){cerr<<"["<<fixed<<setprecision(2)<<tmnow()<<"] "<<msg<<"\n";}
struct Dict{
 unordered_map<string,int> index;
 vector<string> names;
 V freq;
 int add(const string& w,int n=0){auto [p,b]=index.emplace(w,names.size()); if(b){names.push_back(w);freq.push_back(n);}else freq[p->second]+=n;return p->second;}
 int find(const string& w)const{auto p=index.find(w);return p==index.end()?0:p->second;}
 int size()const{return names.size();}
 Dict(){ add("<null>");add("<s>");add("</s>");add("<unk>"); }
 unordered_map<string,vector<string>> norm;
 void setnorm(){ifstream f("normalize.map");string l,k,v;while(getline(f,l)){istringstream is(l);is>>k;while(is>>v)norm[k].push_back(v);}}
 void read(vector<V>& v,string name,int freqadd=1){ifstream fi(name);if(!fi){cerr<<"could not read "<<name<<endl;abort();}string line,w;while(getline(fi,line)){V a;istringstream is(line);while(is>>w){auto it=norm.find(w);if(it!=norm.end()){for(auto&x:it->second)a.push_back(add(x,freqadd));}else a.push_back(add(w,freqadd));}v.push_back(move(a));}}
};
const int NU=0,BOS=1,EOS=2,UNK=3;
Dict src,tgt;
vector<V> de,en;
void readtrain(bool plus=false){if(getenv("SEG"))src.setnorm();src.read(de,"/data/train/source.de");tgt.read(en,"/data/train/reference.en");if(plus){src.read(de,"/data/dev/source.de");tgt.read(en,"/data/dev/reference.en");}assert(de.size()==en.size());}
template<class T> void dump(FILE*f,const T& x){fwrite(&x,sizeof(T),1,f);}
template<class T> void load(FILE*f,T& x){if(!fread(&x,sizeof(T),1,f))abort();}
template<class T> void dump(FILE*f,const vector<T>& v){dump(f,int(v.size()));fwrite(v.data(),sizeof(T),v.size(),f);}
template<class T> void load(FILE*f,vector<T>& v){int n;load(f,n);v.resize(n);if(n&&fread(v.data(),sizeof(T),n,f)!=n)abort();}
