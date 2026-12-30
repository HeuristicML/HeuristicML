#pragma once
#include "coverage.h"
#include "forest.h"
namespace precision {
using forest::Row;
struct Word{
 int y,d,pos,rank;
 const Option*t;
 float m,lex,rev,cx,p,pr,pm,fp,ip,freq,len,src,srcf,lab,plm,cls,clp,copy;
};
struct Info{
 const Corpus&z;
 Map ngram;
 VI tag;
 float tot;
 Info(const Corpus&z):z(z){
  ngram.init(1<<23);
  for(auto&v:z.ty)for(int i=0;i<(int)v.size();i++){
   u64 h=0;for(int j=i;j<min((int)v.size(),i+4);j++){
    h=fold(h,v[j]);ngram[h]++;
   }
  }
  tag.resize(z.en.n());VI a(z.esize);iota(a.begin(),a.end(),0);
  sort(a.begin(),a.end(),[&](int i,int j){return z.en.cnt[i]>z.en.cnt[j];});
  for(int i=0;i<220;i++)tag[a[i]]=i+1;
  tot=accumulate(z.en.cnt.begin(),z.en.cnt.end(),0.);
 }
};
struct Support{float maxp=-15,maxr=-15,maxc=-15;};
// A single example predicts the clipped unigram or higher-order
// n-gram precision contribution. The inputs combine lexical, contextual,
// phrasal and target LM statistics with posterior confidence estimates.
struct Sentence{
 const Info&info;const Corpus&z;const PhraseTable&pt;const Counts&freq;const VI&x;
 int n;
 const Ctx&cx;const Presence&pres;
 unordered_map<int,Support> sup;
 vector<Word> words;
 vector<array<int,4>> sub;
 Sentence(const Info&info,const PhraseTable&pt,const VI&x):info(info),z(info.z),pt(pt),freq(pt.count),x(x),n(x.size()),cx(comp.at(seqkey(x))),pres(glx.at(seqkey(x))){}
 Support support(int y){
  auto v=sup.emplace(y,Support{});Support&t=v.first->second;
  if(v.second&&y<(int)freq.ce.size())for(int i=0;i<n;i++){
   int a=x[i];float c=freq.pairs.get(keypair(a,y));
   if(!c)continue;
   float l=logf(c/freq.cd[a]),r=logf(c/freq.ce[y]);
   t.maxp=max(t.maxp,l);t.maxr=max(t.maxr,r);t.maxc=max(t.maxc,l+cx[i](y));
  }
  return t;
 }
 void prepare(const Path&v){
  words.clear();int idx=0;int lm=LM::begin,cl=lm;
  for(auto*p:v.steps){
   auto&t=*p->opt;auto&ph=*t.p;
   for(int j=0;j<ph.len;j++){
    Word w{};w.y=ph.words[j];w.t=&t;w.rank=idx;w.pos=-1;int y=w.y;
    w.lex=w.rev=-15;
    for(int i=t.a;i<t.b;i++)if(ph.link[i-t.a]&(1<<j)){
     int a=x[i];float c=freq.pairs.get(keypair(a,y));
     float lp=c?logf(c/freq.cd[a]):-14;
     if(lp>w.lex){
      w.d=a;w.pos=i;w.lex=lp;w.rev=c?logf(c/freq.ce[y]):-14;
      w.cx=cx[i](y);w.copy=z.de.word[a]==z.en.word[y];
      w.srcf=log1pf(z.de.cnt[a]);w.lab=log1pf(c);
     }
    }
    w.m=probOf(pres,y,z.esize);
    Support s=support(y);w.p=s.maxp;w.pr=s.maxr;w.pm=s.maxc;
    w.fp=t.f[T_F];w.ip=t.f[T_R];w.freq=log1pf(ph.count);w.len=ph.len;w.src=t.b-t.a;
    auto r=z.wl.step(lm,y);w.plm=r.lm;lm=r.state;
    int c=z.ec[y];auto a=z.cl.step(cl,c);w.cls=a.lm;cl=a.state;w.clp=z.cl.step(0,c).lm;
    words.push_back(w);
   }
   idx++;
  }
 }
 void features(const Path&v,int i,int l,int q,Consensus&post,Row&row,int rank,float gap,VI*cats){
  int f=0;
  auto num=[&](float x){row.x[f++]=uint8_t(max(0,min(255,(int)roundf(x))));if(cats)cats->push_back(0);};
  auto cat=[&](int x){row.x[f++]=x;if(cats)cats->push_back(1);};
  auto prob=[&](int r,int k){return post.grams[r].mass[k]/post.sum[k];};
  int end=i+l,m=v.words.size();auto&first=words[i];auto&last=words[end];
  num(l);num(n);num(m);num(min(i,20));num(min(m-end-1,20));num(120*m/n);num(rank);num(gap*17);
  for(int k=0;k<2;k++){
   float mn=1,mx=0,s=0,prod=1,pp=prob(q,k);
   num(pp*255);num(-15*logf(.00001f+pp));
   for(int j=i;j<=end;j++){float p=prob(sub[j][0],k);mn=min(mn,p);mx=max(mx,p);s+=p;prod*=p;}
   num(mn*255);num(mx*255);num(s*255/(l+1));num(prod*255);
   num(128+140*(pp-prod));
   num(l?prob(sub[i][l-1],k)*255:0);num(l?prob(sub[i+1][l-1],k)*255:0);
  }
  cat(z.ec[first.y]);cat(z.ec[last.y]);cat(info.tag[first.y]);cat(info.tag[last.y]);cat(z.dc[first.d]);cat(z.dc[last.d]);
  float inv=1.f/(l+1);
  auto agg=[&](float Word::*p,float factor,float shift=0.f){
   float s=0,lo=1e6,hi=-1e6;
   for(int j=i;j<=end;j++){float a=words[j].*p;s+=a;lo=min(lo,a);hi=max(hi,a);}
   num(factor*s*inv+shift);num(factor*lo+shift);num(factor*hi+shift);
  };
  agg(&Word::m,255);
  agg(&Word::lex,-18);agg(&Word::rev,-18);agg(&Word::cx,38,100);agg(&Word::p,-18);agg(&Word::pr,-18);agg(&Word::pm,-18,48);
  agg(&Word::fp,-20);agg(&Word::ip,-20);agg(&Word::freq,18);agg(&Word::plm,-18);agg(&Word::cls,-24);
  agg(&Word::srcf,18);agg(&Word::lab,18);agg(&Word::len,8);agg(&Word::src,8);
  int un=0,cp=0,a=n,b=-1,numinv=0,prev=-1,t=0;
  float uni=0,mini=1e6,maxi=0,lm=0,ll=0;
  int st=0;u64 h=0;
  for(int j=i;j<=end;j++){
   auto&w=words[j];int p=w.pos;
   if(p<0)un++;else{if(prev>p)numinv++;prev=p;a=min(a,p);b=max(b,p);}
   cp+=w.copy;
   float zc=log1pf(z.en.cnt[w.y]);uni+=zc;mini=min(mini,zc);maxi=max(maxi,zc);
   auto r=z.wl.step(st,w.y);st=r.state;lm+=r.lm;ll=r.lm;h=fold(h,w.y);
   t+=w.t->f[UN_Y];
  }
  num(un);num(cp);num(numinv);num(last.rank-first.rank);num(t);
  num(uni*18*inv);num(mini*18);num(maxi*18);num(-18*lm*inv);num(-18*ll);num(18*log1pf(info.ngram.get(h)));
  num(b>=0?b-a:55);num(b>=0?a:255);num(b>=0?n-b-1:255);
  float direct=-14,reverse=-14,count=0;
  if(b>=0&&b-a<P){
   u64 hs=0;for(int j=a;j<=b;j++)hs=fold(hs,x[j]);int d=pt.source.get(hs);
   for(auto&ph:pt.trans[d])if(ph.len==l+1&&equal(ph.words,ph.words+l+1,v.words.data()+i)){
    direct=ph.f[T_F];reverse=ph.f[T_R];count=ph.count;break;
   }
  }
  num(-18*direct);num(-18*reverse);num(18*log1pf(count));
  if(cats)assert(f<=forest::MAXF);
 }
 void work(Consensus&post,vector<Path>&paths,vector<Row>*data,VI*scheme,const forest::Forest*model){
  int rank=0;
  for(auto&v:paths){
   int m=v.words.size();sub.resize(m);bool ready=false;
   post.visit(v.words,[&](int i,int l,int q){sub[i][l]=q;});
   for(int i=0;i<m;i++)for(int j=0;j<min(m-i,4);j++){
    int q=sub[i][j];auto&r=post.grams[q];
    if(r.guess<0){
     if(!ready)prepare(v),ready=true;
     Row row{};features(v,i,j,q,post,row,rank,paths[0].score-v.score,scheme&&scheme->empty()?scheme:nullptr);
     if(data){row.y=r.match;data->push_back(row);r.guess=0;}
     else r.guess=model->predict(row);
    }
    if(!data){
     const float weights[]={1,.21,.3,.49};
     v.f[j?PRH:PR1]+=weights[j]*(r.guess-(j?.24f:.47f));
    }
   }
   rank++;
  }
 }
};
struct Estimator{
 Info info;forest::Forest rf;
 Estimator(const Corpus&z):info(z){}
 void train(Corpus&z,PhraseTable&pt,const Data&set,Feats w,Config cfg,int trees=22){
  int N=set.x.size();vector<vector<Row>> rows(N);VI scheme;
  #pragma omp parallel
  {
   Decoder d(z,pt,cfg,w);vector<Path>paths;
   #pragma omp for schedule(dynamic,4)
   for(int i=0;i<N;i++){
    auto&x=set.x[i];d.search(x);d.kbest(paths);
    Consensus pos;pos.prepare(d,paths);
    pos.visit(set.ref[i],[&](int,int,int q){pos.grams[q].match=1;});
    Sentence s(info,pt,x);s.work(pos,paths,&rows[i],i==0?&scheme:nullptr,nullptr);
    if(i%600==599)msg("training precision",i+1);
   }
  }
  vector<Row>all;int size=0;for(auto&r:rows)size+=r.size();all.reserve(size);
  for(auto&r:rows){all.insert(all.end(),r.begin(),r.end());vector<Row>().swap(r);}
  msg("ngram samples",size,scheme.size());rf.fit(all,scheme,6573,trees,1250000,16);
 }
 void predict(const PhraseTable&pt,const VI&x,Consensus&post,vector<Path>&paths)const{
  Sentence s(info,pt,x);s.work(post,paths,nullptr,nullptr,&rf);
 }
};
}

void nbestLists(Corpus&z,PhraseTable&pt,Secondary&aux,const Data&data,Feats w,Config cfg,Lists&dst,string file,vector<VV>*outputs=nullptr,precision::Estimator*match=nullptr){
 int N=data.x.size();dst.resize(N);if(outputs)outputs->resize(N);
 long cnt=0;Stat total;VV out(N);
 #pragma omp parallel reduction(+:cnt)
 {
  Decoder d(z,pt,cfg,w);vector<Path> paths;AuxScore more(z,aux);
  #pragma omp for schedule(dynamic,3)
  for(int i=0;i<N;i++){
   auto&x=data.x[i];d.search(x);d.kbest(paths);Ref ref(data.ref[i]);
   Consensus post;post.prepare(d,paths);if(match)match->predict(pt,x,post,paths);
   Coverage cov(z,pt,x);
   out[i]=paths[0].words;cnt+=paths.size();dst[i].reserve(paths.size());
   for(auto&p:paths){
    post.score(p);more.score(x,p);cov.add(p);
    dst[i].push_back({p.f,ref.eval(p.words)});
    if(outputs)(*outputs)[i].emplace_back(move(p.words));
   }
   if(i%500==499)msg(file,i+1);
  }
 }
 ofstream dest(file);
 for(int j=0;j<N;j++){
  total.add(dst[j][0].stat);auto &v=out[j];for(int i=0;i<(int)v.size();i++)dest<<(i?" ":"")<<z.en.word[v[i]];dest<<'\n';
 }
 msg(file,N,"BLEU",total.bleu(),"ratio%",total.ratio()*100,"nb",cnt);
}
