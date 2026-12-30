#pragma once
#include "decode.h"
// Bilingual n-gram model on generation events and movements of a cursor
// in the source. Mode can use words, classes, or a factored representation.
struct Events {
 vector<int> head,next,val,mark;
 Str target;
 template<typename Fn>
 void run(const Str& s,const Str& t,const Alignment& a,int ops,Fn emit){
  int m=s.size(),n=t.size();mark.assign(m,0);head.assign(n,-1);next.clear();val.clear();
  // For each output word, a sorted list of aligned source positions
  for(auto [i,j]:a)if(i>=0&&j>=0){
   mark[i]=1;
   int* z=&head[j];while(*z!=-1&&val[*z]<i)z=&next[*z];
   int q=*z;*z=val.size();val.push_back(i);next.push_back(q);
  }
  int cursor=0,last=0;
  auto step=[&](int i,U e){
   if(mark[i]==2){
    emit(s[i],e);return;
   }
   if(ops){
    if(i>cursor){
     if(cursor<last){emit(1,1);cursor=last;}
     if(i>cursor)emit(1,2);
    }
    if(i<cursor)emit(1,3);
   }
   last=max(last,i+1);cursor=i+1;mark[i]=2;
   emit(s[i],e);
  };
  for(int j=0;j<n;j++){
   if(head[j]<0){emit(0,t[j]);continue;}
   for(int q=head[j];q>=0;q=next[q]){
    int i=val[q],k=i;
    while(k>0&&!mark[k-1])--k;
    for(;k<i;k++)step(k,0);
    step(i,t[j]);
   }
  }
  for(int i=0;i<m;i++)if(mark[i]==0)step(i,0);
 }
 Alignment links;
 void read(const Result& r){
  links.clear();
  for(auto piece:r.pieces){
   for(L mask=piece.links;mask;mask&=mask-1){
    int b=__builtin_ctzll(mask);links.push_back({piece.a+b/8,piece.l+b%8});
   }
  }
 }
};
struct Joint {
 Str f,e;
 Flat<U> id;
 LM lm;int ops;
 L key(U i,U j)const{return i==1?pairKey(1,j):pairKey(f.empty()?i:f[i],e.empty()?j:e[j]);}
 void train(const Corpus& c,const Bitext& a,int order,int moves){
  Text text(c.tgt.size());ops=moves;
  id.init(1<<18);U next=4;
  Events ev;for(U i=0;i<text.size();i++){
   ev.run(c.src[i],c.tgt[i],a[i],ops,[&](U x,U y){
    L h=key(x,y);U& j=id[h];if(!j)j=next++;text[i].push_back(j);
   });
  }
  msg()<<"joint types "<<next<<"\n";
  lm.build(text,next,order);
 }
 void apply(const Corpus& c,vector<List>& ls,int feature)const{
  #pragma omp parallel
  {
   Events ev;
   LMCache cache={};
   #pragma omp for schedule(dynamic,8)
   for(U i=0;i<ls.size();i++){
    for(auto& r:ls[i]){
     ev.read(r);float z=0,u=0;U s=lm.start;int n=0,move=0;
     ev.run(c.test[i],r.out,ev.links,ops,[&](U x,U y){
      U a=id.get(key(x,y),UNK);
      z+=cache.step(lm,s,a);u+=lm.uni[a].score;
      if(x==1)move++;else n++;
     });
     z+=cache.step(lm,s,EOS);
     r.features[feature]=z-u;
     r.features[feature+1]=u+7.5*n+3.0*move;
     r.features[EVT]=n;
     if(ops)r.features[MOVE]=-move;
    }
   }
  }
 }
};

