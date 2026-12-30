#pragma once
#include "defs.h"
// Project the alignment to a permutation of source positions. Unaligned
// words are inserted to minimize the number of gratuitous inversions.
inline VI project(const vector<Span>&pos){
 int n=pos.size();VI a;
 auto midpoint=[&](int i){return pos[i].a+pos[i].b;};
 for(int i=0;i<n;i++)if(pos[i].b>=0)a.push_back(i);
 if((int)a.size()>=2)sort(a.begin(),a.end(),[&](int i,int j){return midpoint(i)==midpoint(j)?i<j:midpoint(i)<midpoint(j);});
 if((int)a.size()!=n){
  for(int i=0;i<n;i++)if(pos[i].b<0){
   int idx=0,m=a.size(),low=INT_MAX,c=0;
   for(int j=0;j<=m;j++){
    int v=4*c-((!j?0:a[j-1]+1)==i)-(j<m&&a[j]==i+1);
    if(v<low)idx=j,low=v;
    if(j<m)c+=a[j]<i?-1:1;
   }
   a.insert(a.begin()+idx,i);
  }
 }
 return a;
}
struct RoScores{
 int n;
 vector<float> f;
 const float* get(int i,int j)const{return f.data()+((i+1)*(n+1)+j)*2;}
 float inv(int i,int j)const{return get(i,j)[1]+1.1f;}
 float arc(int i,int j)const{return get(i,j)[0];}
 void addinv(Feats&v,int i,int j)const{v[INV]+=inv(i,j);v[ICNT]+=1;}
 void addarc(Feats&v,int i,int j)const{
  if(j==i+1)return;
  v[JMP]++;v[BRK]+=arc(i,i+1);v[ARC]+=arc(i,j)+1.45f;
 }
};
unordered_map<u64,RoScores> rodata;
u64 seqkey(VI const&x){u64 h=0;for(int a:x)h=fold(h,a);return h;}
void loadro(const VV&seq,string file){
 ifstream in(file,ios::binary);assert(in);
 for(auto&x:seq){RoScores v;v.n=x.size();v.f.resize(2*(v.n+1)*(v.n+1));in.read((char*)v.f.data(),4*v.f.size());assert(in);rodata[seqkey(x)]=move(v);}
}
