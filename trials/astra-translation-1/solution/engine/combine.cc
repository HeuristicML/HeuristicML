#include "combine.h"
namespace {
// N-best system combination. Use the union as the candidate set. Estimate
// tail probabilities for reference n-gram counts from each of two posteriors
// and reward n-gram agreement. Also use calibrated adjustments including
// the score deficit in the best supporting system.
struct Gram {
 int last=-1,n=0;
 float mass[2]={},peak[2]={};
};
struct Choice {
 int model=0,hit=0;
 float top=BAD,prob=0,sum=0;
};
struct Blend {
 static constexpr float beta=.36f;
 Flat<Gram> grams{1500};
 Flat<U> ids{600};
 vector<Choice> info;
 vector<Translation> list;
 int tick=0;
 template<class Fn>void each(const Str& s,Fn fn){
  tick++;
  for(int i=0;i<int(s.size());i++){
   L h=0;
   for(int j=i;j<min(i+4,int(s.size()));j++){
    h=extend(h,s[j]);Gram& entry=grams[h];
    if(entry.last!=tick)entry.last=tick,entry.n=0;
    int n=entry.n++;
    // The nth occurrence only counts when the reference also has n or more.
    fn(n?grams[extend(h,n+0xf11abc00)]:entry,j-i);
   }
  }
 }
 void add(vector<Translation>& data,int k){
  float mx=BAD;
  for(auto& a:data)mx=max(mx,a.score);
  float z=0;
  for(auto& a:data)z+=expf(beta*(a.score-mx));
  for(auto& a:data){
   float gap=a.score-mx,rel=expf(max(-50.f,beta*gap)),mass=rel/z;
   auto& line=a.words;
   each(line,[&](Gram& g,int order){g.mass[k]+=mass;g.peak[k]=max(g.peak[k],rel);});
   U& id=ids[hashstr(line)];
   if(!id){
    id=info.size()+1;info.emplace_back();list.push_back({move(line),0});
   }
   Choice& c=info[id-1];c.hit++;c.prob+=mass;c.sum+=rel;
   if(gap>c.top)c.model=k,c.top=gap;
  }
 }
 void score(){
  for(U j=0;j<info.size();j++){
   auto& r=list[j];auto& t=info[j];
   double s=.45*t.top-.098*logf(t.sum)/beta+.169*logf(t.prob)/beta
            -.824*t.hit-.04*(t.model==0)-1.975*r.words.size();
   each(r.words,[&](Gram& g,int order){
    float a=g.mass[0],b=g.mass[1],p=.5f*(a+b);
    float best=.5f*(g.peak[0]+g.peak[1]);
    constexpr float reward[4]={-.535f,.346f,.591f,.366f};
    s+=reward[order]*p+.25*(
     1.065*best-.099*(p-g.mass[t.model])-.553*log(.05+p)
     -.174*min(a,b)+.094*max(a,b)+1.484*p*p);
   });
   r.score=s;
  }
 }
};
}
Text combine(KLists& left,KLists& right,double estimated){
 int n=left.size();
 #pragma omp parallel for schedule(dynamic,4)
 for(int i=0;i<n;i++){
  Blend b;
  b.add(left[i],0);b.add(right[i],1);
  b.score();
  left[i]=move(b.list);vector<Translation>().swap(right[i]);
 }
 // Limit drift in the corpus-wide output length. Compare a few discrete
 // word penalties only if the length is off with respect to a model fit
 // on the parallel data. No references to the query set are needed.
 Str selected(n);
 double best=1e30;
 for(double adjustment:{0.,-.035,.035,-.07,.07,-.105,.105,-.14,.14}){
  Str bestrow(n);
  size_t total=0;
  for(int i=0;i<n;i++){
   auto& r=left[i];int b=0;double score=BAD;
   for(U j=0;j<r.size();j++){
    double z=r[j].score+adjustment*r[j].words.size();
    if(z>score)score=z,b=j;
   }
   bestrow[i]=b;total+=r[b].words.size();
  }
  double loss=abs(double(total)-.994*estimated)+abs(adjustment)*.016*estimated;
  if(loss<best)best=loss,selected=move(bestrow);
  if(best<.002*estimated)break;
 }
 Text out(n);
 for(int i=0;i<n;i++)out[i]=move(left[i][selected[i]].words);
 return out;
}
