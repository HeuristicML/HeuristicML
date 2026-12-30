#pragma once
#include <bits/stdc++.h>
#include <omp.h>
using namespace std;
using u64 = uint64_t;
using u32 = uint32_t;
using VI = vector<int>;
using VV = vector<VI>;
double stime=omp_get_wtime();
double stamp(){return omp_get_wtime()-stime;}
template<class... T> void msg(T...ts){cerr<<'['<<fixed<<setprecision(2)<<stamp()<<"] ";((cerr<<ts<<' '),...);cerr<<endl;}
vector<string> split(string const& str){istringstream in(str);vector<string> v;string s;while(in>>s)v.push_back(s);return v;}
struct Vocab{
 vector<string> word; unordered_map<string,int> ids;
 VI cnt;
 int add(string const& s){auto p=ids.emplace(s,word.size()); if(p.second) word.push_back(s),cnt.push_back(0); return p.first->second;}
 Vocab(){add("<unk>");add("<s>");add("</s>");}
 VV load(string filename,bool count=false){ifstream f(filename); if(!f)throw runtime_error(filename);string s; VV ret;while(getline(f,s)){VI seq;for(auto &w:split(s)){int i=add(w);seq.push_back(i);if(count)cnt[i]++;}ret.emplace_back(move(seq));}return ret;}
 int n()const{return word.size();}
};
const char *enfile="/data/train/reference.en";
inline u64 mix(u64 x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
