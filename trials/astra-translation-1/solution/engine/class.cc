#include "class.h"
namespace {
struct Cluster {
 struct Neighbors {Str left,right;int loop=0;};
 int k;
 Str cls,words;
 vector<Neighbors> adj;
 vector<int> a,tot;
 vector<double> nl;
 const Str& freq;
 mt19937 rng;
 Cluster(const Text& text,const Str& count,int nc):k(nc+4),cls(count.size()),adj(count.size()),a(k*k),tot(k),freq(count),rng(271828){
  cls[BOS]=BOS;cls[EOS]=EOS;cls[UNK]=UNK;
  for(U w=4;w<count.size();w++)if(count[w])words.push_back(w);
  sort(words.begin(),words.end(),[&](U x,U y){return freq[x]>freq[y];});
  for(U i=0;i<words.size();i++){
   U w=words[i];cls[w]=4+min(i,U(nc)-1);
   tot[cls[w]]+=freq[w];
  }
  int N=0;
  auto add=[&](U x,U y){
   if(x!=y){adj[x].right.push_back(y);adj[y].left.push_back(x);}else adj[x].loop++;
   a[cls[x]*k+cls[y]]++;N++;
  };
  for(auto& s:text){U x=BOS;for(U y:s){add(x,y);x=y;}add(x,EOS);}
  nl.resize(N+1);
  for(int j=1;j<=N;j++)nl[j]=j*log(double(j));
 }
 // One discrete relocation at a time. Remove all bigrams incident on
 // the word, tabulate the change for every destination, and re-insert it
 // where the class-class mutual information is maximal. A loop is only
 // inserted once; left and right counts are otherwise disjoint.
 void optimize(int iters){
  vector<int> left(k),right(k),l,r;
  vector<double> score(k);
  double last=1e100;
  for(int it=0;it<iters;it++){
   if(it>0)shuffle(words.begin(),words.end(),rng);
   int change=0;
   for(U w:words){
    auto& e=adj[w];int n=freq[w],prev=cls[w];
    for(U x:e.left)if(!left[cls[x]]++)l.push_back(cls[x]);
    for(U x:e.right)if(!right[cls[x]]++)r.push_back(cls[x]);
    for(int j:l)a[k*j+prev]-=left[j];
    for(int j:r)a[k*prev+j]-=right[j];
    a[(k+1)*prev]-=e.loop;
    tot[prev]-=n;
    for(int c=4;c<k;c++)score[c]=2.*(nl[tot[c]]-nl[tot[c]+n]);
    for(int j:l){
     int d=left[j];const int* row=a.data()+k*j;
     for(int c=4;c<k;c++)score[c]+=nl[row[c]+d]-nl[row[c]];
    }
    for(int j:r){
     int d=right[j];
     for(int c=4;c<k;c++){
      int x=a[k*c+j]+(c==j?left[c]:0);
      score[c]+=nl[x+d]-nl[x];
     }
    }
    if(e.loop)for(int c=4;c<k;c++){
     int x=a[(k+1)*c]+left[c]+right[c];score[c]+=nl[x+e.loop]-nl[x];
    }
    int best=prev;
    for(int c=4;c<k;c++)if(score[c]>score[best]+1.e-7)best=c;
    cls[w]=best;tot[best]+=n;
    for(int j:l)a[k*j+best]+=left[j],left[j]=0;
    for(int j:r)a[k*best+j]+=right[j],right[j]=0;
    a[(k+1)*best]+=e.loop;
    l.clear();r.clear();
    if(best!=prev)change++;
   }
   double cost=0;
   for(int z:tot)cost+=2*nl[z];
   for(int z:a)cost-=nl[z];
   if(it%4==0||it+1==iters)msg()<<"class "<<it<<" changes "<<change<<" cost "<<cost<<"\n";
   if(cost>=last-1.)break;
   last=cost;
  }
 }
};
}
Str exchange(const Text& text,const Str& count,int k,int iters){
 Cluster m(text,count,k);
 m.optimize(iters);
 return move(m.cls);
}
