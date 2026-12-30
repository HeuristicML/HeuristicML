#pragma once
#include "lm.h"
const int L=8;
struct Sent {
 int n,m;
 const V &s,&t;
 struct Range {int lo=999,hi=-1;void add(int i){lo=min(lo,i);hi=max(hi,i);}explicit operator bool()const{return hi>=0;}};
 vector<Range> a,b;
 vector<pair<int,int>> links;
 vector<uint8_t> data;
 Sent(int id):s(de[id]),t(en[id]),n(de[id].size()),m(en[id].size()),a(n),b(m){}
 void link(int i,int j){a[i].add(j);b[j].add(i);links.emplace_back(i,j);}
 void align(){
   vector<tuple<float,int,int>> cand;
   const uint8_t *p=data.data();
   for(int i=0;i<n;i++)for(int j=0;j<m;j++,p+=2){
     int x=max(p[0],p[1]),y=min(p[0],p[1]);if(x<90)continue;
     cand.emplace_back((x+1.32f*y)/255,i,j);
   }
   sort(cand.rbegin(),cand.rend());
   for(auto [v,i,j]:cand){
     if(!a[i]&&!b[j]){if(v>=.77f)link(i,j);}
     else if(!a[i]||!b[j]){
       int d=a[i]?max(j-a[i].hi,a[i].lo-j):max(i-b[j].hi,b[j].lo-i);
       if(v>=1.34f||(d<=1&&v>=.73f)||(d<=2&&v>=.972f))link(i,j);
     }
   }
 }
};
vector<Sent> aligned(){
 FILE*f=fopen("al.bin","rb");vector<Sent> v;v.reserve(de.size());
 for(int i=0;i<de.size();i++){v.emplace_back(i);load(f,v.back().data);}
 fclose(f);
 #pragma omp parallel for
 for(int i=0;i<v.size();i++)v[i].align();
 return v;
}
struct Lex {float e,f;};
struct LexTable {
 vector<U> keys; vector<Lex> vals;
 V counts;
 int mask;
 void init(int b){mask=(1<<b)-1;keys.resize(mask+1);vals.resize(mask+1);}
 Lex &get(int i,int j){
   U key=pairid(i,j);int k=mix(key)&mask;while(keys[k]&&keys[k]!=key)k=(k+1)&mask;
   keys[k]=key;return vals[k];
 }
 Lex at(int i,int j)const{
   U key=pairid(i,j);int k=mix(key)&mask;while(keys[k]&&keys[k]!=key)k=(k+1)&mask;
   return vals[k];
 }
 void train(const vector<Sent>& v){
   init(23);int links=0;
   for(auto&q:v){
     int k=0;
     for(int i=0;i<q.n;i++){
       float df=0;
       for(int j=0;j<q.m;j++,k+=2){int x=q.data[k],y=q.data[k+1];df+=y;
         if(max(x,y)<34)continue;
         auto&l=get(q.s[i],q.t[j]);l.e+=x*.00125f+y*.00025f;l.f+=y*.00125f+x*.00025f;
       }
       Lex&x=get(q.s[i],0);float add=(!q.a[i]?.68f:0.f)+.32f*max(0.f,1-df/255);
       x.e+=add;x.f+=add;
     }
     for(int j=0;j<q.m;j++){
       int z=0;for(int i=0;i<q.n;i++)z+=q.data[2*(i*q.m+j)];
       auto&x=get(0,q.t[j]);float add=(!q.b[j]?.68f:0.f)+.32f*max(0.f,1-z/255.f);x.e+=add;x.f+=add;
     }
     for(auto [i,j]:q.links){auto&x=get(q.s[i],q.t[j]);x.e+=.66f;x.f+=.66f;links++;}
   }
   vector<double> den(src.size()),ren(tgt.size());int count=0;
   for(int k=0;k<=mask;k++)if(keys[k]){int i=keys[k]>>32,j=keys[k];den[i]+=vals[k].e;ren[j]+=vals[k].f;count++;}
   for(int k=0;k<=mask;k++)if(keys[k]){int i=keys[k]>>32,j=keys[k];vals[k].e/=(den[i]+.27);vals[k].f/=(ren[j]+.27);}
   cerr<<"words: "<<count<<" links "<<links<<" unaligned "<<den[0]<<" "<<ren[0]<<endl;
 }
};
struct PairEntry {
 int p[L]; // English words
 int len,count;
 float dir,inv,ld,li;
 float ori[6];
 U links;
};
void readin(vector<V>&in,string path){src.read(in,path+"/source.de",0);}
