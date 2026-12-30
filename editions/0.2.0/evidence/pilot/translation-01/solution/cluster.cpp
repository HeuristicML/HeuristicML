#include "common.h"
// Word class induction by exchange optimization of a bigram model
struct Exchange {
 int N,C;
 V unig,cls,order;
 using Neigh=vector<pair<int,int>>;
 vector<Neigh> prev,next;
 vector<V> row,col;
 V counts,self;
 vector<double> table;
 void change(int w,int c,int m){
   for(auto [v,k]:prev[w]){row[cls[v]][c]+=m*k;col[c][cls[v]]+=m*k;}
   for(auto [v,k]:next[w]){col[cls[v]][c]+=m*k;row[c][cls[v]]+=m*k;}
   counts[c]+=m*unig[w];row[c][c]+=m*self[w];col[c][c]+=m*self[w];
 }
 Neigh compress(const Neigh& a,V&vec){
   Neigh p;for(auto [v,k]:a)if(!(vec[cls[v]]+=k,k!=vec[cls[v]]))p.emplace_back(cls[v],0);
   for(auto& x:p)x.second=vec[x.first];return p;
 }
 bool reassign(int w){
   int old=cls[w],best=old;
   change(w,old,-1);
   V b(C),a(C); Neigh before=compress(prev[w],b),after=compress(next[w],a);
   double high=-1e30;
   int u=unig[w];
   for(int i=4;i<C;i++){
      double score=2*(table[counts[i]+8]-table[counts[i]+u+8]);
      int *r=col[i].data(),*s=row[i].data();
      for(auto [j,k]:before) score+=table[r[j]+k]-table[r[j]];
      for(auto [j,k]:after) score+=table[s[j]+k]-table[s[j]];
      if(self[w]||a[i]&&b[i])score+=table[r[i]+a[i]+b[i]+self[w]]+table[r[i]]-table[r[i]+a[i]]-table[r[i]+b[i]];
      if(i==old)score+=.00001;
      if(score>high){high=score;best=i;}
   }
   cls[w]=best;change(w,best,+1);return best!=old;
 }
 V train(const vector<V>& text,const Dict& dict,int num,int seed,string name){
   C=num+4;N=dict.size();unig=dict.freq;cls.resize(N);iota(cls.begin(),cls.end(),0);order.resize(N-4);iota(order.begin(),order.end(),4);
   sort(order.begin(),order.end(),[&](int i,int j){return unig[i]>unig[j];});
   table.resize(accumulate(unig.begin(),unig.end(),0)+100);int x=0;for(double&v:table){double f=x++ +.04;v=f*log(f);}
   row.assign(C,V(C));col=row;counts.resize(C);prev.resize(N);next.resize(N);self.resize(N);
   vector<U> big;for(auto&line:text){int p=BOS;for(int w:line){big.push_back(pairid(p,w));p=w;}big.push_back(pairid(p,EOS));}
   sort(big.begin(),big.end());for(int i=0,j;i<big.size();i=j){j=i+1;while(j<big.size()&&big[j]==big[i])j++;int u=big[i]>>32,v=big[i];if(u==v)self[u]=j-i;else {next[u].emplace_back(v,j-i);prev[v].emplace_back(u,j-i);}}
   mt19937 rg(seed);int k=4;
   for(int w:order)cls[w]=(k<C-1?k++:C-1);
   for(int v=1;v<N;v++){int c=cls[v];counts[c]+=unig[v];row[c][c]+=self[v];col[c][c]+=self[v];for(auto [w,t]:next[v]){row[c][cls[w]]+=t;col[cls[w]][c]+=t;}}
   for(int it=0;it<17;it++){
     int changes=0;V o=order;if(it>0)shuffle(o.begin(),o.end(),rg);
     for(int w:o)changes+=reassign(w);
     if(changes<100)break;
   }
   ofstream detail(name+".txt");for(int i=4;i<C;i++){detail<<i<<" "<<counts[i];int k=0;for(int w:order)if(cls[w]==i&&k++<15)detail<<" "<<dict.names[w];detail<<"\n";}
   tick(name);return cls;
 }
};
int main(){
 readtrain();
 #pragma omp parallel sections num_threads(2)
 {
  #pragma omp section
  {V c=Exchange().train(en,tgt,145,123,"en");FILE*f=fopen("enc","wb");dump(f,c);fclose(f);}
  #pragma omp section
  {V c=Exchange().train(de,src,126,456,"de");FILE*f=fopen("dec","wb");dump(f,c);fclose(f);}
 }
}
