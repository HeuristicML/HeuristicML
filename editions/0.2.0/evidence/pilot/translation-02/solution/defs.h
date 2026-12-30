#pragma once
#include "base.h"
#include "lm.h"
const int P=7;
inline u64 fold(u64 a,int b){return (a*0x1d8e4e27c47d124fULL)^(mix(b+98372));}
inline u64 keypair(int x,int y){return ((u64)x<<32)+(u32)y;}
struct Map{
 vector<u64> keys;VI values;
 int n=0,m=0;
 Map(int size=16){init(size);}
 void init(int size){m=32;while(m<size)m*=2;keys.assign(m,0);values.assign(m,0);n=0;}
 int find(u64 k)const{int pos=mix(k)&(m-1);while(keys[pos]&&keys[pos]!=k)pos=(pos+1)&(m-1);return pos;}
 void grow(){Map a(m*2);for(int i=0;i<m;i++)if(keys[i])a[keys[i]]=values[i];*this=move(a);}
 int get(u64 k)const{return values[find(k)];}
 int&operator[](u64 k){if(n*10>m*7)grow();int p=find(k);if(!keys[p])keys[p]=k,n++;return values[p];}
};

enum Feature{LMW,LMC,UNIG,T_F,T_R,LEX_F,LEX_R,PHRASES,SINGLE,WORDS,UN_X,UN_Y,OR_B,OR_F,DIST,BRK,ARC,JMP,INV,ICNT,CTX,CTX0,CLBND,WRBND,GLOB,GINS,BI,BIC,PRES,PNUL,DEL,LEXBACK,REV,KB1,KBH,SL1,SLH,PR1,PRH,COV,KNOWN,REPEAT,BIGREP,NF};
using Feats=array<float,NF>;
Feats defwt={1,.75,-.02,.842,.485,.788,.818,1.08,-2.45,4.65,-.785,.16,.298,.442,.032,.395,.53,1.405,.654,1.005,1.53,2.06,.384,.562,.163,.653,.163,.137,.29,.754,-2.70,-2.10};
inline float dot(const Feats&a,const Feats&b){float s=0;for(int i=0;i<NF;i++)s+=a[i]*b[i];return s;}
void addf(Feats&a,const Feats&b,float m=1){for(int i=0;i<NF;i++)a[i]+=m*b[i];}
struct Phrase{
 int len;int words[P];uint8_t link[P]; // target word masks by source token
 int count;
 int from,to;
 int pairs[P],group[P];
 Feats f;
 float back[4],fwd[4];
};
struct Pair{int d,e;};
using Alignment=vector<Pair>;
struct Corpus{
 Vocab de,en;
 VV tx,ty,dev,test;
 int dsize,esize;
 VI dc,ec;
 LM wl,cl;
 vector<Alignment> al;
 void load(){
  tx=de.load("train.d",true);ty=en.load(enfile,true);dsize=de.n();esize=en.n();
  dev=de.load("dev.d");test=de.load("test.d");
  ifstream d("de.cls"),e("en.cls");dc.resize(de.n());ec.resize(esize);
  for(int i=0;i<dsize;i++)d>>dc[i];for(int i=0;i<esize;i++)e>>ec[i];
  ifstream a("align");string s;while(getline(a,s)){
   al.emplace_back();istringstream in(s);int i,j;char c;while(in>>i>>c>>j)al.back().push_back({i,j});
  }
  assert(al.size()==tx.size()&&al.size()==ty.size());
  msg("read",tx.size(),dsize,esize);
 }
 VV klass(const VV&data)const{VV z=data;for(auto&s:z)for(int&w:s)w=w<(int)ec.size()?ec[w]:0;return z;}
 void models(bool val=false){
  #pragma omp parallel sections
  {
   #pragma omp section
   wl.train(ty,esize,5,val);
   #pragma omp section
   cl.train(klass(ty),1+*max_element(ec.begin(),ec.end()),6,val);
  }
  if(val){Vocab tmp=en;VV trg=tmp.load("/data/dev/reference.en");wl.eval(trg);cl.eval(klass(trg));}
  msg("LM built");
 }
};
struct Span{
 int a=999999,b=-1;
 void add(int p){a=min(a,p);b=max(b,p);}
};
