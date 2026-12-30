#pragma once
#include "phrase.h"
#include "tags.h"
namespace Reorder {
// Learn which pairs of German positions ought to be inverted, conditional on the source sentence.
const int O_DIST=16,FT=66;
using Byte=uint8_t;
struct Token {
 Byte tag=0,cat=0,word=0,suff=0,other=0;
 Byte left=0,right=0,across=0,beyond=0,unalign=0;
 bool punc=false;
};
struct Instance {
 Byte x[FT];
 Byte y;
};
struct Sequence {
 struct Word {
   Token v;
   int begin,end;
   int np;
 };
 vector<Word> w;
 int n;
 Sequence(const V& v,const vector<Token>& vocab,int id=-1):w(v.size()+4),n(v.size()){
   auto&tags=id<0?Tags::queryTags[-1-id]:Tags::trainTags[id];
   int l=2,num=0;
   for(int k=0;k<=n+3;k++){
     auto&z=w[k];z.v=vocab[k<2?BOS:k>=n+2?EOS:v[k-2]];z.v.tag=k<2?BOS:k>=n+2?EOS:tags[k-2];z.begin=l;z.np=num;
     if(z.v.punc&&k>=2){l=k+1;num++;}
   }
   int r=n+1;
   for(int k=n+1;k>=2;k--){w[k].end=r;if(w[k].v.punc)r=k-1;}
 }
 inline Instance get(int i,int j)const{
   i+=2;j+=2;auto&t=w[i];auto&u=w[j];Instance a;
   Byte*p=a.x;
   for(int k:{i,j}){
     auto&x=w[k];auto&v=x.v;
     for(int q=k-2;q<=k+2;q++)*p++=w[q].v.cat;
     for(int q=k-1;q<=k+1;q++)*p++=w[q].v.word;
     *p++=v.suff;*p++=v.other;
     *p++=v.left;*p++=v.right;*p++=v.across;*p++=v.beyond;*p++=v.unalign;
     *p++=w[k-1].v.left;*p++=w[k+1].v.right;
     *p++=min(k-x.begin,11);*p++=min(x.end-k,11);
   }
   *p++=min(17,j-i);*p++=min(4,u.np-t.np);
   *p++=min(10,i-2);*p++=min(10,n+1-j);
   int b=t.begin,e=u.end;
   *p++=w[b].v.cat;*p++=w[b+1].v.cat;*p++=w[b].v.word;*p++=w[b-1].v.cat;
   *p++=w[e].v.cat;*p++=w[e-1].v.cat;*p++=w[e].v.word;
   *p++=max(w[b].v.right,w[b+1].v.right);
   *p++=max(w[e].v.across,w[e-1].v.across);
   *p++=w[j-1].v.across;
   for(int m:{i,j})for(int d=m-2;d<=m+2;d++)*p++=w[d].v.tag;
   for(int m:{b,b+1,e-1,e})*p++=w[m].v.tag;
   assert(p==a.x+FT);a.y=0;return a;
 }
};
struct Node {
  U bits[4]={};
  int ch=0,ft=0;
  float prob;
  bool side(int z)const{return (bits[z>>6]>>(z&63))&1;}
};
struct Tree {
 vector<Node> nodes;
 float classify(const Instance&a)const{
   int id=0;
   while(nodes[id].ch){auto &x=nodes[id];id=x.ch+x.side(a.x[x.ft]);}
   return nodes[id].prob;
 }
};
struct Forest {
  vector<Tree> trees;vector<Token> vocab;
  float prob(const Instance&a)const{float v=0;for(auto&t:trees)v+=t.classify(a);return v/trees.size();}
  void save(){FILE*f=fopen("order.bin","wb");dump(f,vocab);dump(f,int(trees.size()));for(auto&t:trees)dump(f,t.nodes);fclose(f);}
  void read(){FILE*f=fopen("order.bin","rb");load(f,vocab);int n;load(f,n);trees.resize(n);for(auto&t:trees)load(f,t.nodes);fclose(f);vocab.resize(src.size(),vocab[UNK]);}
} forest;
struct Predictions {
  struct Value {float odds,unit;};
  vector<vector<Value>> mat;
  void init(const V&srcw,int sid){
    int n=srcw.size();mat.assign(n,vector<Value>(n));Sequence seq(srcw,forest.vocab,-1-sid);
    for(int i=0;i<n;i++)for(int j=i+1;j<min(n,i+21);j++){
      float p=forest.prob(seq.get(i,j));
      float v=clamp(logf((p+.008f)/(1.008f-p)),-4.3f,3.2f);
      float l=1.f/sqrtf(.66f+.34f*(j-i));
      mat[i][j]={(v+.86f)*l,l};
    }
  }
  Value internal(int i,int j,const PairEntry *p)const{
    int mid[L]={},ct[L]={};Value x={};
    U links=p->links;while(links){int bit=__builtin_ctzll(links);links&=links-1;mid[bit%L]+=bit/L;ct[bit%L]++;}
    for(int a=i;a<j;a++)for(int b=a+1;b<j;b++)if(mid[a-i]*ct[b-i]>mid[b-i]*ct[a-i]){auto y=mat[a][b];x.odds+=y.odds;x.unit+=y.unit;}
    return x;
  }
  inline Value external(int i,int j,int pos,unsigned mask)const{
    Value x={};for(int a=pos;a<i;a++)if(!(mask>>(a-pos)&1))for(int b=i;b<j;b++){auto y=mat[a][b];x.odds+=y.odds;x.unit+=y.unit;}return x;
  }
};
}
