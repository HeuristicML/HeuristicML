#pragma once
#include "decoder.h"
struct Stat{
 int hit[4]{},len[4]{},ref=0;
 void add(const Stat&s,int d=1){for(int i=0;i<4;i++){hit[i]+=d*s.hit[i];len[i]+=d*s.len[i];}ref+=s.ref*d;}
 double ratio()const{return double(len[0])/ref;}
 double bp()const{return min(0.,1.-double(ref)/len[0]);}
 double bleu()const{
  if(hit[3]==0)return 0.;
  double prod=double(hit[0])*hit[1]*hit[2]*hit[3]/(double(len[0])*len[1]*len[2]*len[3]);
  return 100*exp(bp())*sqrt(sqrt(prod));
 }
};
struct Ref{
 int n;
 unordered_map<u64,int> keys;
 VI cnt,tmp;
 Ref(const VI&s){n=s.size();for(int i=0;i<n;i++){
  u64 h=0;for(int j=i;j<min(n,i+4);j++){
   h=fold(h,s[j]);auto p=keys.emplace(h,cnt.size());if(p.second)cnt.push_back(0);cnt[p.first->second]++;
  }
 }}
 Stat eval(const VI&s){Stat v;v.ref=n;tmp=cnt;int m=s.size();
  for(int i=0;i<4;i++)v.len[i]=max(0,m-i);
  for(int i=0;i<m;i++){
   u64 h=0;for(int j=i;j<min(m,i+4);j++){
    h=fold(h,s[j]);auto p=keys.find(h);if(p==keys.end())break;
    if(tmp[p->second]-->0)v.hit[j-i]++;
   }
  }return v;
 }
};
struct Sample{
 Feats f;
 Stat stat;
};
using Lists=vector<vector<Sample>>;
struct Data{
 VV x,ref;
 Data(const Corpus&z,int b,int n){
  Vocab e=z.en;ref=e.load("/data/dev/reference.en"); // additional OOVs are distinct
  int m=min((int)z.dev.size(),b+n);
  ref=VV(ref.begin()+b,ref.begin()+m);x=VV(z.dev.begin()+b,z.dev.begin()+m);
 }
};
Feats low={1,0,-1.3,.05,-.4,0,-.1,-4,-4,0,-3,-3,-.2,-.2,.0,-.5,-.1,-3,-.3,-2,-.3,-.5,-1,-1,-1,-1,-.4,-.4,-1,-1,-8,-8,-.4,-4,-4,-4,-4,-4,-4,-1,-1.5,-2,-1};
Feats high={1,1.5,.4,3,2,2,2,2,1.5,10,3,3,2.5,2.5,.8,2,2,3,1.5,2,3,3,2,2,1.5,2,1.5,1.5,3,3,4,2,1.4,6,6,6,6,16,20,3,3,4,6};
Feats scale={0,.35,.4,.65,.5,.4,.4,1.5,1.2,2,1.5,1.5,.6,.6,.25,.45,.45,1.0,.35,.8,.8,.8,.5,.5,.3,.5,.32,.32,.95,.95,2.,1.8};
struct Mert{
 Feats center;
 float reg=.009f;
 const Lists&lists;
 Mert(const Feats&init,const Lists&lists):center(init),lists(lists){}
 float l2(Feats w)const{
  float s=0;for(int j=0;j<NF;j++)if(scale[j]>0){float a=(w[j]-center[j])/scale[j];s+=a*a;}return s;
 }
 double quality(Stat const&s)const{return s.bleu()-1.4*abs(1.001-s.ratio());}
 Stat eval(Feats w)const{
  Stat total;for(auto&v:lists){int best=0;float mx=-1e30;for(int i=0;i<(int)v.size();i++){float s=dot(v[i].f,w);if(s>mx)mx=s,best=i;}
   total.add(v[best].stat);
  }return total;
 }
 // Upper envelope of affine scores per sentence, then global direct BLEU line search
 double search(const Feats&w,const Feats&dir,float&step)const{
  float a=-1e20,b=1e20;
  for(int j=0;j<NF;j++)if(dir[j]){
   float lo=(low[j]-w[j])/dir[j],hi=(high[j]-w[j])/dir[j];
   if(lo>hi)swap(lo,hi);
   a=max(a,lo);b=min(b,hi);
  }
  if(b-a<1e-6||b>1e8)return -1e30;
  struct Event{float x;const Stat*o,*p;bool operator<(const Event&q)const{return x<q.x;}};
  vector<Event>ev;ev.reserve(lists.size()*3);Stat total;
  vector<double>v,s;
  for(auto&list:lists){
   int n=list.size();v.resize(n);s.resize(n);int k=0;double mx=-1e40;
   for(int i=0;i<n;i++){
    v[i]=dot(w,list[i].f);s[i]=dot(dir,list[i].f);double h=v[i]+s[i]*a;
    if(h>mx)mx=h,k=i;
   }
   total.add(list[k].stat);float prev=a;
   while(true){
    int m=-1;double t=b;
    double sk=s[k],vk=v[k];
    for(int i=0;i<n;i++)if(s[i]>sk+1e-8){
     double u=(vk-v[i])/(s[i]-sk);
     if(u<t)t=u,m=i;
    }
    if(m==-1)break;
    prev=max(prev,(float)t);ev.push_back({prev,&list[k].stat,&list[m].stat});k=m;
   }
  }
  sort(ev.begin(),ev.end());double best=-1e100;float last=a;
  for(int i=0;i<=(int)ev.size();i++){
   float now=i<(int)ev.size()?ev[i].x:b;
   if(now-last>1e-6){
    float d=.5f*(last+now);if(last<=0&&now>=0)d=0;
    Feats z=w;addf(z,dir,d);
    double val=quality(total)-reg*l2(z);
    if(val>best)best=val,step=d;
   }
   if(i<(int)ev.size())total.add(*ev[i].o,-1),total.add(*ev[i].p);
   last=now;
  }
  return best;
 }
 Feats run(Feats w,int it,int rounds=12,int random=5){
  mt19937 rng(743+it);
  double cur=quality(eval(w))-reg*l2(w);
  for(int r=0;r<rounds;r++){
   vector<Feats>dirs;
   for(int j=0;j<NF;j++)if(scale[j]>0){dirs.emplace_back();dirs.back()[j]=1;}
   // change several weights jointly; directions accounting for length correlation
   for(int j:{LMC,UNIG,LEX_F})if(scale[j]>0&&scale[WORDS]>0){Feats f{};f[j]=1;f[WORDS]=(j==LMC?2.8f:(j==UNIG?5.7f:3.6f));dirs.push_back(f);}
   for(int k=0;k<random;k++){
    normal_distribution<float>g;Feats d{};
    for(int j=0;j<NF;j++)if(rng()%10<6)d[j]=scale[j]*g(rng);
    if(scale[WORDS]>0)d[WORDS]+=(d[LMC]*2.8f+d[UNIG]*5.6f+d[LEX_F]*3.5f);
    dirs.push_back(d);
   }
   int n=dirs.size();vector<double>values(n);vector<float>steps(n);
   #pragma omp parallel for schedule(dynamic)
   for(int j=0;j<n;j++)values[j]=search(w,dirs[j],steps[j]);
   int best=max_element(values.begin(),values.end())-values.begin();
   if(values[best]<=cur+.0005)break;
   addf(w,dirs[best],steps[best]);cur=values[best];
  }
  auto z=eval(w);msg("MERT BLEU",z.bleu(),"length %",z.ratio()*100,"regularization",l2(w)*reg);
  return w;
 }
};
void putw(Feats w,string filename){
 ofstream f(filename);cerr<<setprecision(3);for(float v:w)cerr<<v<<' ',f<<v<<' ';f<<endl;cerr<<endl;
}
Stat evaluate(Corpus&z,PhraseTable&pt,const Data&data,Feats w,Config cfg,Lists*lists=nullptr,string file="val.out"){
 int N=data.x.size();VV out(N);vector<Stat>stats(N);long cnt=0;
 #pragma omp parallel reduction(+:cnt)
 {
  Decoder d(z,pt,cfg,w);vector<Path> paths;
  #pragma omp for schedule(dynamic,3)
  for(int i=0;i<N;i++){
   Ref ref(data.ref[i]);
   if(lists){
    d.search(data.x[i]);d.kbest(paths);
    for(auto&p:paths)(*lists)[i].push_back({p.f,ref.eval(p.words)});
    out[i]=paths[0].words;cnt+=paths.size();
   }else out[i]=d.best(data.x[i]);
   stats[i]=ref.eval(out[i]);
  }
 }
 Stat s;ofstream dest(file);
 for(int j=0;j<N;j++){
  s.add(stats[j]);auto &v=out[j];for(int i=0;i<(int)v.size();i++)dest<<(i?" ":"")<<z.en.word[v[i]];dest<<'\n';
 }
 msg(file,N,"BLEU",s.bleu(),"ratio%",s.ratio()*100,"hits",s.hit[3],"nb",cnt);
 return s;
}
// Random restarts of direct line searches. Include length-compensated
// directions and average the solutions to regularize the tuning.
Feats sweep(Mert&m,Feats w,int it,int k=4){
 mt19937 rng(137+it*19);
 vector<Feats> results;
 Feats best=w;double mx=-1e30;
 for(int j=0;j<k;j++){
  Feats from=j%3==1?m.center:w;
  if(j){
   normal_distribution<float>g(0,.47f);Feats d{};
   for(int i=1;i<NF;i++)d[i]=g(rng)*scale[i];
   d[WORDS]+=d[UNIG]*5.5+d[LMC]*2.8+d[LEX_F]*3.4;
   for(int i=1;i<NF;i++)from[i]=clamp(from[i]+d[i],low[i],high[i]);
  }
  Feats u=m.run(from,it*10+j,15,10);
  results.push_back(u);auto s=m.eval(u);double q=m.quality(s)-m.reg*m.l2(u);
  if(q>mx)mx=q,best=u;
 }
 Feats mean{};for(auto&v:results)addf(mean,v,.7f/k);addf(mean,best,.3f);
 mean=m.run(mean,it*100,5,5);return mean;
}
