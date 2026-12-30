// Dual-direction statistical MT. Build all data-dependent models from
// parallel text. German = source (f), English = target (e).
#include "rank.h"
#include "class.h"
#include "rare.h"
#include "joint.h"
#include "length.h"
#include "config.h"
#include <sys/resource.h>

namespace {
void memory(){
 struct rusage ru;
 getrusage(RUSAGE_SELF,&ru);
 msg()<<"peak memory "<<ru.ru_maxrss/1024<<" MB\n";
}
void flip(Corpus& c,Bitext& a){
 for(U i=0;i<a.size();i++)for(auto& link:a[i]){
  if(link.i>=0)link.i=int(c.src[i].size())-link.i-1;
  if(link.j>=0)link.j=int(c.tgt[i].size())-link.j-1;
 }
 for(auto t:{&c.test,&c.src,&c.tgt})for(auto& s:*t)reverse(s.begin(),s.end());
}
struct Classes {
 Str de,en,small;
 explicit Classes(const Corpus& c):de(exchange(c.src,c.fc,160)),
    en(exchange(c.tgt,c.ec,160)),small(exchange(c.tgt,c.ec,60)){}
};
KLists pass(const Corpus& c,const Morph& morph,const Classes& cl,const Bitext& a,
            const LM& lm,const LM& opp,bool backwards){
 msg()<<"training "<<(backwards?"right-to-left":"left-to-right")<<" translator\n";
 Table t;
 t.ord=ordering(c,a,cl.de);
 t.ctx.fit(c,a,cl.de);
 t.build(c,a);
 rare_words(c,a,morph,t);
 for(U w=4;w<c.str.size();w++)if(morph.target[w]){
  auto& opts=t.dict[t.idx.get(extend(0,w))];
  if(opts.size()==1)opts[0].t[0]=morph.target[w];
 }
 ClassLM clm,aux;
 clm.build(c,cl.en,6);
 aux.build(c,exchange(c.tgt,c.ec,backwards?360:440),5);
 Joint joint[2];
 joint[1].f=cl.de;joint[1].e=cl.en;
 for(auto& j:joint)j.train(c,a,5,1);
 // Precompute decoder heuristic components shared by occurrences of a
 // phrase (without its context), then apply source-dependent corrections
 // inside the per-sentence search.
 #pragma omp parallel for schedule(dynamic,64)
 for(U i=1;i<t.dict.size();i++)for(auto& p:t.dict[i]){
  U x=0,y=0;
  for(U j=0;j<p.len;j++){
   U w=p.t[j];
   p.lm+=lm.step(x,w);
   p.clm+=clm.lm.step(y,clm.id[w])+clm.emit[w];
  }
 }
 Settings settings;
 Decoder d{c,t,lm,clm,{},joint,&aux};
 d.select(weights::search,settings.limit);
 vector<List> lists(c.test.size());
 msg()<<"translating, beam="<<settings.beam<<"\n";
 #pragma omp parallel
 {
  Decoder::start_thread();
  #pragma omp for schedule(dynamic,4)
  for(U i=0;i<c.test.size();i++){
   lists[i]=d.run(i,weights::search,settings);
  }
 }
 msg()<<"scoring candidates\n";
 auto out=rerank(d,a,cl.de,cl.small,opp,lists,backwards);
 memory();
 return out;
}
}
int main(){
 string input=getenv("TEST_DIR")?getenv("TEST_DIR"):"/data/test";
 Corpus c;
 // Development evaluation keeps the entire development bitext out of
 // the model training. Include it as additional bitext in the final fit.
 bool adddev=!(input=="/data/dev"||input=="/data/dev/");
 c.load(input,adddev);
 auto predicted=estimated_lengths(c);
 double expected=accumulate(predicted.begin(),predicted.end(),0.0);
 Morph morph;
 {
  // Preliminary alignments are only for learning word-internal structure.
  auto a=symmetrize(c,hmm(c));
  morph.learn(c,a);
  morph.complete(c);
  morph.apply(c);
 }
 Classes cl(c);
 Bitext fwd,bwd;
 {
  auto base=hmm(c);
  {
   Posts post=base;
   refine(c,morph,cl.de,cl.en,post,false);
   fwd=symmetrize(c,post);
  }
  // A second alignment sample, with slightly different priors.
  refine(c,morph,cl.de,cl.en,base,true);
  bwd=symmetrize(c,base);
 }
 LM left,right;
 left.build(c.tgt,c.str.size(),5);
 {
  Text reversed=c.tgt;
  for(auto& s:reversed)reverse(s.begin(),s.end());
  right.build(reversed,c.str.size(),5);
 }
 auto a=pass(c,morph,cl,fwd,left,right,false);
 flip(c,bwd);
 auto b=pass(c,morph,cl,bwd,right,left,true);
 auto predictions=combine(a,b,expected);
 ofstream out("/output/predictions.en");
 size_t size=0;
 for(auto& s:predictions){
  if(s.empty())s.push_back(max_element(c.ec.begin(),c.ec.end())-c.ec.begin());
  size+=s.size();
  for(U i=0;i<s.size();i++){if(i)out<<' ';out<<c.str[s[i]];}
  out<<'\n';
 }
 msg()<<"wrote "<<predictions.size()<<" translations ("<<size<<" tokens)\n";
 return out?0:1;
}
