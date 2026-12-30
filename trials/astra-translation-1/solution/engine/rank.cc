#include "rank.h"
#include "joint.h"
#include "cloze.h"
#include "config.h"
#include "more.h"
namespace {
// How well can the whole input account for the proposed output words?
// Sum the expected lexical counts, correcting for local context, and
// discount support for each repetition beyond the first.
void lexical_coverage(const Decoder& d,const Bitext& a,vector<List>& ls){
 auto& c=d.c;
 Flat<U> dc(1<<18);
 for(U l=0;l<a.size();l++)for(auto [i,j]:a[l])if(i>=0&&j>=0)dc[pairKey(c.src[l][i],c.tgt[l][j])]++;
 #pragma omp parallel for schedule(dynamic,16)
 for(U l=0;l<ls.size();l++){
  struct Stats {float lex;U id;int n;};
  Flat<Stats> pred(100);
  auto& src=c.test[l];
  for(U i=0;i<ls[l].size();i++){
   auto& r=ls[l][i];auto& f=r.features;
   for(U w:r.out){
    if(!pred.find(w)){
     double z=0;
     for(U u=0;u<src.size();u++){
      U x=src[u];
      float p=dc.get(pairKey(x,w))/(.3f+c.fc[x]);
      if(!c.fc[x]&&x==w)p=.8;
      p*=exp(d.t.ctx.get(l,u,x,w));
      z+=min(1.f,p);
     }
     pred[w]={float(z),~0u,0};
    }
    auto& t=pred[w];
    if(t.id!=i)t.id=i,t.n=0;
    float q=t.n++;
    f[LDW]+=clamp(t.lex-q,0.f,1.f);
    f[LDLG]+=logf(.06f+clamp(t.lex/(q+1),0.f,1.f));
    f[DREP]-=q;
   }
  }
 }
}
void extra_lms(const Corpus& c,const Str& small,const LM& opp,vector<List>& ls){
 ClassLM compact;compact.build(c,small,6);
 #pragma omp parallel
 {
  LMCache reverse_cache={},compact_cache={};
  #pragma omp for schedule(dynamic,16)
  for(auto& row:ls)for(auto& r:row){
   auto& x=r.out;U s=opp.start,t=compact.lm.start;
   float z=0,uni=0,h=0;
   for(int j=0;j<(int)x.size();j++){
    U w=x[x.size()-1-j];
    z+=reverse_cache.step(opp,s,w);uni+=opp.uni[w].score;
    h+=compact_cache.step(compact.lm,t,compact.id[x[j]])+compact.emit[x[j]];
   }
   r.features[RLM]=z+reverse_cache.step(opp,s,EOS);
   r.features[UNI]=uni;
   r.features[CL2]=h+compact_cache.step(compact.lm,t,EOS);
  }
 }
}
}
KLists rerank(const Decoder& d,const Bitext& a,const Str& cf,const Str& small,
              const LM& opposite,vector<List>& lists,bool reverse_pass){
 auto& c=d.c;
 extra_lms(c,small,opposite,lists);
 // Resolve joint events again, now with full alignments available across
 // phrase boundaries, then evaluate models not used for beam search.
 d.joint[0].apply(c,lists,JWT);
 d.joint[1].apply(c,lists,JCL);
 cloze(c,a,lists,cf,d.clm.id,1,RZ);
 cloze(c,a,lists,cf,d.clm.id,2,CCZ);
 lexical_coverage(d,a,lists);
 more_features(d,a,lists);
 auto& w=reverse_pass?weights::backward:weights::forward;
 KLists res(lists.size());
 for(U i=0;i<lists.size();i++){
  for(auto& h:lists[i]){
   if(reverse_pass)reverse(h.out.begin(),h.out.end());
   res[i].push_back({move(h.out),w.dot(h.features)});
  }
 }
 return res;
}
