#pragma once
#include "base.h"
inline float flog(float a){
  u32 i=bit_cast<u32>(a);
  int e=int(i>>23)-127;
  float t=bit_cast<float>((i&8388607)|0x3f800000)-1.f;
  return e*.69314718f+t*(.993f+t*(-.433f+t*.134f));
}
float odds(float a,float b,float prior){return flog(a+prior)-flog(b+prior);}
// Online prefix trie shared by folded spelling, capitalization,
// document frequency and decaying lexical caches.
struct Lex {
  struct Node {
    u32 child[2];
    int n,capital,inlink,df,docCount,lastDoc,lastPos;
    float cache1,cache2;
  };
  static constexpr int cap=14000000;
  Node *node=zeros<Node>(cap);
  int count=1,doc=1,pos=1;
  int at=1,len=0,capital=0,inlink=0;
  bool link=false;
  void start(const u8 *data,int p,int bracket){
    if(p>=6 && data[p-1]=='>' && !memcmp(data+p-6,"<page>",6))++doc;
    pos=p+1;link=bracket==LNK;
  }
  inline float fast(int age){return age>14000?0.f:exp2f(-age*(1.f/740));}
  inline float slow(int age){return age>240000?0.f:exp2f(-age*(1.f/12700));}
  inline void predict(int n,float* x){
    for(int j=0;j<10;j++)x[j]=0;
    if(!at||n>=52||n==1||(!len&&!n))return;
    const Node &a=node[node[at].child[1]],&b=node[node[at].child[0]];
    if(!a.n&&!b.n)return;
    int c=len?capital:(n>=27),l=len?inlink:link;
    int ca=c?a.capital:a.n-a.capital,cb=c?b.capital:b.n-b.capital;
    int da=a.lastDoc==doc?a.docCount:0,db=b.lastDoc==doc?b.docCount:0;
    int pa=pos-a.lastPos,pb=pos-b.lastPos;
    x[0]=odds(a.n,b.n,.3f);
    x[1]=odds(ca,cb,.35f);
    x[2]=odds(da,db,.3f);
    x[3]=odds(a.cache1*fast(pa),b.cache1*fast(pb),.32f);
    x[4]=odds(a.cache2*slow(pa),b.cache2*slow(pb),.45f);
    x[5]=odds(a.df,b.df,.25f);
    x[6]=odds(l?a.inlink:a.n-a.inlink,l?b.inlink:b.n-b.inlink,.4f);
    x[7]=odds(min(12000,b.lastPos?pb:12000),min(12000,a.lastPos?pa:12000),40.f);
    x[8]=odds(c?a.n-a.capital:a.capital,c?b.n-b.capital:b.capital,.8f);
    x[9]=da||db?x[2]:x[1];
  }
  void add(int c){
    if(!letter(c)&&len==0)return;
    if(!len){capital=upper(c);inlink=link;}
    const auto& p=tree.path[c];
    for(int i=0;i<p.n&&at;i++){
      if(i==1)continue;
      int y=p.y[i];u32 &z=node[at].child[y];
      if(!z&&count+1<cap)z=++count;
      at=z;
      if(!at)break;
      Node &a=node[at];int age=pos-a.lastPos;
      a.n++;a.capital+=capital;a.inlink+=inlink;
      if(a.lastDoc!=doc){a.lastDoc=doc;a.docCount=0;a.df++;}
      a.docCount++;a.lastPos=pos;
      a.cache1=a.cache1*fast(age)+1;
      a.cache2=a.cache2*slow(age)+1;
      if(!i&&!y)break;
    }
    if(letter(c))len++;
    else {at=1;len=0;}
  }
  int saved;
  inline void begin(){saved=at;}
  inline void step(int nodeId,int y){if(nodeId<52&&nodeId!=1&&at)at=node[at].child[y];}
  inline void end(int c){at=saved;add(c);}
};
