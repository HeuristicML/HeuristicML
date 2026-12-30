#pragma once
#include "order.h"
#include "ctx.h"
#include "joint.h"
// features shared by the decoder and line-search optimizer
enum { LMw, LMc, Trans, Inv, LexT, LexI, WP, PP, Jump, Prev, Next, Del, Single, Rare, OrderEx, Cross, OrderIn, CT, Near, Far, NullS, Jlex, Jtag, Qual, NullT, Omit, Weak, NF };
struct Fea {
 float x[NF]={};
 float dot(const Fea&b)const{float z=0;for(int i=0;i<NF;i++)z+=x[i]*b.x[i];return z;}
 Fea& operator+=(const Fea&b){for(int i=0;i<NF;i++)x[i]+=b.x[i];return *this;}
 void show(ostream&os=cerr)const{for(auto v:x)os<<v<<" ";os<<endl;}
};
Fea W={{1,.40f,.95f,.91f,.58f,.48f,4.15f,1.34f,.028f,.26f,.24f,-2.58f,-1.38f,.17f,1.26f,.19f,.48f,1.28f,.46f,.53f,.56f,.235f,.19f,.40f,.33f,.40f,-.85f}};
void setwts(string fname){if(fname!="-"){ifstream fi(fname);for(auto&v:W.x)if(!(fi>>v))break;}W.show();}
struct Model {
 LM lm,clm;
 unordered_map<U,vector<PairEntry>,Hasher> rows;
 vector<V> text;
 V copy;
 F rare;
 void init(string path){
  readtrain();readin(text,path);copy.resize(src.size());
  for(int i=4;i<src.size();i++){
   string w=src.names[i];
   if(w.size()&&isdigit((unsigned char)w[0]))for(char&c:w)if(c=='.')c=',';else if(c==',')c='.';
   copy[i]=tgt.add(w);
  }
  readclasses();lm.read("wlm");clm.read("clm");
  rare.resize(tgt.size());for(int i=4;i<tgt.size();i++)rare[i]=logf(3275730.f/(tgt.freq[i]+1.f));
  rows.reserve(320000);
  FILE*f=fopen("pt","rb");U k;while(load(f,k),k){auto&v=rows[k];load(f,v);}fclose(f);
  Joint::db.loadDB();Reorder::forest.read();LexCtx::allocate(text);LexCtx::process(false);tick("model ready");
 }
} model;
struct Context {
 Cache word,cls,blm,bclm;
 int steps=0;
 void init(){word.init(model.lm);cls.init(model.clm);blm.init(Joint::db.lex);bclm.init(Joint::db.tag);}
};
struct Action {
 int start,end,len,rank=255;
 const PairEntry *entry;
 Fea f;
 Joint::Events events;
 U h=0,scale=1;
 float base,est;
 void prepare(int i,int j,const PairEntry*p){
   start=i;end=j;entry=p;len=p->len;
   f.x[Trans]=p->dir;f.x[Inv]=p->inv;f.x[LexT]=p->ld;f.x[LexI]=p->li;
   f.x[WP]=len;f.x[PP]=1;f.x[Del]=len==0;f.x[Single]=p->count<2;
   for(int k=0;k<len;k++){int w=p->p[k];h=append(h,w);scale=append(scale,0);f.x[Rare]+=model.rare[w]-6;}
 }
 void joint(const V&s){
   events.init(entry,start,s);
   f.x[Qual]=events.reliability;f.x[NullT]=events.unaligned;
   f.x[Weak]=1.f/sqrtf(entry->count);
 }
 void setcontext(const vector<LexCtx::Prediction>& pred){
   for(int i=start;i<end;i++){
     LexCtx::Sc v{};int count=0;auto&z=pred[i];
     for(int j=0;j<len;j++)if(entry->links>>(8*j+i-start)&1){
        auto p=z.get(entry->p[j]);v.forest+=p.forest;v.near+=p.near;v.far+=p.far;count++;
     }
     if(!count){f.x[Omit]++;v=z.get(0);count=1;if(z.pnull>0)f.x[NullS]+=logf((z.pnull+.01f)/.25f);}
     f.x[CT]+=v.forest/count;f.x[Near]+=v.near/count;f.x[Far]+=v.far/count;
   }
 }
 inline void lm(int&q,int&r,Context&c,float&lx,float&cx,bool finish=false)const{
   lx=cx=0;
   for(int i=0;i<len;i++){int w=entry->p[i];lx+=c.word.step(q,w);cx+=c.cls.step(r,ec[w])+eadd[w];}
   if(finish){lx+=c.word.step(q,EOS);cx+=c.cls.step(r,EOS);}
 }
 inline void bilingual(int&a,int&b,Context&c,float&l,float&x,bool done=false)const{
   l=events.base;x=events.basec;
   for(int i=0;i<len;i++){l+=c.blm.step(a,events.x[i]);x+=c.bclm.step(b,events.y[i]);}
   if(done){l+=c.blm.step(a,EOS);x+=c.bclm.step(b,EOS);}
 }
 void estimate(Context&c){
   int q=0,r=0;float l,x;lm(q,r,c,l,x);
   base=f.dot(W);
   est=base+W.x[LMw]*l+W.x[LMc]*x;q=r=0;bilingual(q,r,c,l,x);est+=W.x[Jlex]*l+W.x[Jtag]*x;
 }
};
