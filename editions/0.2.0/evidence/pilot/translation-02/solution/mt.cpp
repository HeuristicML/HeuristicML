#include "accuracy.h"

using precision::Estimator;
int pretime;
// Use small search widths for first-pass tuning; keep a time margin for
// translation even if the machine is slower than in development.
int elapsed(){return pretime+int(stamp());}

void loadSourceData(const VV&input,string prefix){
 loadmass(input,prefix+".mass");
 loadctx(input,prefix+".ctx");
 loadro(input,prefix+".ro");
}

Feats combination(const Feats&a,const Feats&b,float lambda){
 Feats f{};addf(f,a,1-lambda);addf(f,b,lambda);return f;
}
// Calibration of the target token bias on the dev n-best lists.
void lengthCalibration(Mert&m,Feats&w){
 auto s=m.eval(w);
 if(s.ratio()>=.995&&s.ratio()<=1.002)return;
 float l=w[WORDS]-.9f,r=w[WORDS]+.9f;
 for(int step=0;step<12;step++){
  w[WORDS]=.5f*(l+r);
  if(m.eval(w).ratio()>.9985)r=w[WORDS];else l=w[WORDS];
 }
}
Feats firstPass(Corpus&z,PhraseTable&pt,const Data&t,Feats w,int steps){
 Config cfg;cfg.beam=70;cfg.limit=25;cfg.dist=10;cfg.nbest=90;
 Lists lists(t.x.size());Mert m(w,lists);m.reg=.017f;
 Feats average{};float count=0;
 for(int it=0;it<steps;it++){
  evaluate(z,pt,t,w,cfg,&lists,"tune.out");
  Feats u=sweep(m,w,it,3);
  addf(average,u,it+1);count+=it+1;
  w=combination(w,u,.73f);
  putw(w,"first.w");
  if(elapsed()>1940)break;
 }
 if(count){
  for(auto&v:average)v/=count;
  w=combination(m.center,average,.78f);
  lengthCalibration(m,w);
 }
 putw(w,"first.w");return w;
}
Feats refine(const Lists&sets,Feats w){
 Feats init=scale;
 Feats p=w;p[PR1]=1.25;p[PRH]=6;p[WORDS]+=1.13;p[REV]=.06;
 p[COV]=.10;p[KNOWN]=.08;p[REPEAT]=.1;p[BIGREP]=.76;
 Mert m(p,sets);m.reg=.015;
 scale={};scale[WORDS]=1.4;scale[PR1]=3;scale[PRH]=5;
 scale[REV]=.35;scale[KB1]=scale[KBH]=scale[SL1]=scale[SLH]=1.1;
 scale[COV]=.65;scale[KNOWN]=.55;scale[REPEAT]=1.4;scale[BIGREP]=1.5;
 auto u=m.run(p,121,18,8);
 for(int j=0;j<REV;j++)scale[j]=init[j]*.55f;
 auto v=sweep(m,u,3,4);
 auto res=combination(combination(p,u,.52f),v,.68f);
 lengthCalibration(m,res);
 auto fit=m.eval(res);
 msg("Reranker on tuning lists",fit.bleu(),100*fit.ratio());
 putw(res,"second.w");scale=init;return res;
}

VI choose(const Corpus&z,const PhraseTable&pt,const Estimator&match,const VI&x,Decoder&dec,AuxScore&aux,const Feats&finalw,bool rerank){
 if(x.empty())return {};
 if(!rerank)return dec.best(x);
 dec.search(x);
 vector<Path> paths;dec.kbest(paths);
 Consensus post;post.prepare(dec,paths);match.predict(pt,x,post,paths);
 Coverage cov(z,pt,x);
 float best=-1e30f;int id=0;
 for(int i=0;i<(int)paths.size();i++){
  auto&p=paths[i];if(p.words.empty())continue;
  post.score(p);aux.score(x,p);cov.add(p);
  float score=dot(finalw,p.f);if(score>best)best=score,id=i;
 }
 return move(paths[id].words);
}
void translate(const Corpus&z,const PhraseTable&pt,const Estimator&match,Feats model,Feats finalw,bool rerank){
 const VV&x=z.test;int N=x.size();
 VV out(N);double start=stamp();
 Config cfg;cfg.beam=236;cfg.dist=14;cfg.limit=42;cfg.nbest=560;
 if(elapsed()>2150){cfg.beam=148;cfg.nbest=380;cfg.limit=32;cfg.dist=11;}
 if(elapsed()>2480){cfg.beam=80;cfg.nbest=220;cfg.limit=26;cfg.dist=10;}
 for(int l=0;l<N;l+=480){
  int r=min(l+480,N);
  if(elapsed()>3000){cfg.beam=38;cfg.limit=14;cfg.dist=7;rerank=false;}
  else if(l&&elapsed()+(stamp()-start)*(N-l)/l>3140){
   cfg.beam=max(54,int(cfg.beam*.72));cfg.limit=max(20,int(cfg.limit*.82));
   cfg.nbest=max(105,int(cfg.nbest*.7));cfg.dist=max(8,cfg.dist-1);
  }
  if(!rerank)cfg.nbest=1;
  #pragma omp parallel
  {
   Decoder dec(z,pt,cfg,model);AuxScore aux(z,pt.aux);
   #pragma omp for schedule(dynamic,2)
   for(int i=l;i<r;i++)out[i]=choose(z,pt,match,x[i],dec,aux,finalw,rerank);
  }
  msg("test sentences",r,"beam",cfg.beam);
 }
 ofstream predictions("/output/predictions.en");int words=0;
 for(int i=0;i<N;i++){
  if(out[i].empty()){
   if(!x[i].empty())predictions<<z.de.word[x[i][0]];
   else predictions<<z.en.word[max_element(z.en.cnt.begin(),z.en.cnt.end())-z.en.cnt.begin()];
  }else for(int j=0;j<(int)out[i].size();j++)predictions<<(j?" ":"")<<z.en.word[out[i][j]];
  words+=out[i].size();predictions<<'\n';
 }
 msg("translated",N,words,"total seconds",elapsed());
}
int main(int argc,char**argv){
 pretime=argc>1?atoi(argv[1]):0;
 Corpus z;z.load();
 loadSourceData(z.dev,"dev");loadSourceData(z.test,"test");
 z.models();PhraseTable pt;pt.init(z);pt.backoff(z);
 int ndev=argc>2?atoi(argv[2]):(int)z.dev.size();
 int ntune=min(ndev/2,3100);
 // The precision predictor and ranking-weight optimizer use disjoint dev subsets.
 Data t(z,0,ntune),classify(z,ntune,ndev-ntune);
 Feats model=firstPass(z,pt,t,defwt,elapsed()<1650?3:0),finalw=model;
 Estimator match(z);bool use=elapsed()<2100;
 if(use){
  Config cfg;cfg.beam=158;cfg.limit=34;cfg.dist=12;cfg.nbest=400;
  if(elapsed()>1650){cfg.beam=94;cfg.limit=26;cfg.dist=10;cfg.nbest=230;}
  match.train(z,pt,classify,model,cfg,32);
  Lists sets;nbestLists(z,pt,pt.aux,t,model,cfg,sets,"rerank.out",nullptr,&match);
  finalw=refine(sets,model);
 }
 translate(z,pt,match,model,finalw,use);
}
